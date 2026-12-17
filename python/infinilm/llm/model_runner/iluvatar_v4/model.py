"""Tensor-parallel V4 Flash runner. Each rank owns eight query heads and 1/8 of each expert."""

import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

from . import ops, weights
from .attention import Cache, frequencies


class Runner:
    def __init__(self, root, rank, batch=16, layers=43, mtp=0):
        cfg = weights.validate(root)

        if rank == 0:
            print(
                f"Routed expert weights=int4 activations=int8 draft={mtp}",
                flush=True,
            )
        self.mtp = mtp
        self.rank = rank
        self.g = weights.globals_for_model(
            root, rank if dist.is_initialized() else None
        )
        self.tables = [frequencies(False), frequencies(True)]
        self.layers = []
        index_stream = torch.cuda.Stream()
        self.graphs = {}
        self.shared_stream = torch.cuda.Stream()
        self.positions = torch.arange(8200, device="cuda")
        start = time.monotonic()
        for i, r in enumerate(cfg["compress_ratios"][:layers]):
            self.layers.append(
                (
                    weights.layer(root, i, rank),
                    Cache(r, batch, 8 if mtp else 0),
                )
            )
            self.layers[-1][1].index_stream = index_stream
            if rank == 0 and (i % 5 == 0 or i + 1 == layers):
                print(
                    f"Loaded {i + 1}/{layers} layers in {time.monotonic() - start:.2f}s",
                    flush=True,
                )

        if mtp:
            if mtp != 1:
                raise ValueError("Only native one-step MTP is supported")
            self.proposer = [
                (weights.layer(root, 0, rank, draft=True), Cache(0, batch, 8))
            ]

    def forward(self, tokens, pos, prefill, offset=0, hidden=None):
        b, s = tokens.shape
        ids = tokens.flatten()
        draft = hidden is not None
        g = self.g
        x = F.embedding(ids, g["embed.weight"])
        if draft:
            w = self.proposer[0][0]
            e = ops.linear(ops.norm(x, w["enorm.weight"]), w["e_proj"])
            h = ops.linear(
                ops.norm(hidden.reshape(-1, 4096), w["hnorm.weight"]), w["h_proj"]
            )
            x = h.view(-1, 4, 4096) + e.unsqueeze(1)
        else:
            x = x[:, None].expand(-1, 4, -1).contiguous()
        layers = self.proposer if draft else self.layers
        aux = []
        table = self.tables[0] if draft else None
        if not prefill:
            coeffs = [t.index_select(0, pos) for t in self.tables]
            if not self.mtp:
                coeffs = [c.expand(b, -1, -1).contiguous() for c in coeffs]
        expert_fn = ops.experts
        for i, (w, cache) in enumerate(layers):
            z, h = ops.pre(x, w["attn"])
            y = cache.forward(
                z,
                w,
                table if draft else self.tables[int(i >= 2)],
                pos,
                prefill,
                offset,
                b,
                s,
                None if prefill else coeffs[int(i >= 2 and not draft)],
            )
            if dist.is_initialized():
                dist.all_reduce(y)
            x = ops.post(x, h, y)
            z, h = ops.pre(x, w["ffn"])
            # Run the shared expert while the main stream routes tokens.
            stream = self.shared_stream
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                shared = ops.linear(
                    ops.activate(ops.linear(z, w["shared"])), w["shared_down"]
                )
            chosen, prob = ops.route(z, w["gate"], w["route"], ids, i < 3 and not draft)
            # Shard the shared intermediate with the same TP partition as
            # the routed experts, folding its partial sum into the reduction.
            y = expert_fn(z, chosen, prob, w["up"], w["down"], shared, stream)
            if dist.is_initialized():
                dist.all_reduce(y)
            x = ops.post(x, h, y)
        if self.mtp and not draft:
            aux = x.view(b, s, 4, 4096)[:, -128:]
        if prefill:
            x = x[s - 1 :: s]
        if draft:
            g = layers[-1][0]
        x = x.float()
        flat = x.flatten(1)
        a = F.linear(flat, g["hc_head_fn"]) * torch.rsqrt(
            flat.square().mean(1, True) + 1e-6
        )
        mix = torch.sigmoid(a * g["hc_head_scale"] + g["hc_head_base"]) + 1e-6
        hidden = (x * mix[:, :, None]).sum(1).bfloat16()
        logits = F.linear(
            ops.norm(hidden, g["norm.weight"]),
            self.g["head.weight"],
        )
        if draft:
            return self.greedy(logits).view(b, s)
        result = self.greedy(logits)
        if self.mtp:
            return result.view(b, -1), aux
        return result

    def greedy(self, logits):
        b = len(logits)
        if not dist.is_initialized():
            return logits.argmax(-1, keepdim=True)
        # Only the local maximum and its global token ID cross the interconnect.
        values, indices = logits.max(dim=1)
        local = torch.stack(
            (values.float(), (indices + self.rank * logits.size(1)).float())
        )
        gathered = local.new_empty((16, b))
        dist.all_gather_into_tensor(gathered, local)
        best = gathered[0::2].argmax(0, keepdim=True)
        return gathered[1::2].gather(0, best).T.long()

    def prefill(self, ids):
        # Keep the query and MoE workspace bounded even at 16 x 4096.
        step = max(1, 8192 // ids.size(1))
        chunks = [
            self.forward(ids[i : i + step], self.positions[: ids.size(1)], True, i)
            for i in range(0, len(ids), step)
        ]
        if self.mtp:
            return tuple(torch.cat(items) for items in zip(*chunks))
        return torch.cat(chunks)

    def decode(self, ids, pos, graph, step=None):
        phase = None
        if step is not None:
            phase = 128 if (step + 1) % 128 == 0 else 4 if (step + 1) % 4 == 0 else 0
        key = (len(ids), self.layers[-1][1].short, phase)
        if not graph or key not in self.graphs:
            for _, cache in self.layers:
                cache.deferred = phase is not None
                cache.closing = phase is not None and phase >= cache.r
        if not graph:
            return self.forward(ids, pos, False)
        if key not in self.graphs:
            token = ids.clone()
            position = pos.clone()
            for _ in range(2):
                self.forward(token, position, False)
            capture = torch.cuda.CUDAGraph()
            with torch.cuda.graph(capture, stream=torch.cuda.current_stream()):
                output = self.forward(token, position, False)
            self.graphs[key] = (capture, token, position, output)
            if self.rank == 0:
                print(
                    f"Captured decode Graph batch={key[0]} short={key[1]} phase={phase}",
                    flush=True,
                )
        capture, token, position, output = self.graphs[key]
        token.copy_(ids)
        position.copy_(pos)
        capture.replay()
        return output

    def start_mtp(self, ids):
        first, hidden = self.prefill(ids)
        b, s = ids.shape
        # MTP at position p consumes the hidden state of p and token p+1.
        suffix = torch.cat((ids[:, 1:], first), 1)[:, -hidden.size(1) :].contiguous()
        positions = self.positions[s - suffix.size(1) : s].repeat(b)
        proposal = self.forward(suffix, positions, False, hidden=hidden)
        return torch.cat((first, proposal[:, -1:]), 1), ids.new_full((b,), s)

    def verify(self, pair, start):
        pos = torch.stack((start, start + 1), 1).flatten()
        target, h = self.forward(pair, pos, False)
        accepted = (pair[:, 1] == target[:, 0]).long()
        # A rejected speculative slot is outside the live window and is
        # overwritten at the next step. Compression only reads causal slots.
        proposals = self.forward(target, pos, False, hidden=h)
        next_pair = torch.stack(
            [x.gather(1, accepted[:, None]).flatten() for x in (target, proposals)], 1
        )
        return (
            next_pair,
            (start + accepted + 1).clamp_max(8191),
            torch.cat(((accepted + 1)[:, None], target), 1),
        )

    def mtp_step(self, pair, start, graph=True):
        if not graph:
            return self.verify(pair, start)
        key = (len(pair), self.layers[-1][1].short, "mtp")
        if key not in self.graphs:
            a, p = pair.clone(), start.clone()
            for _ in range(2):
                self.verify(a, p)
            capture = torch.cuda.CUDAGraph()
            with torch.cuda.graph(capture, stream=torch.cuda.current_stream()):
                output = self.verify(a, p)
            self.graphs[key] = (capture, a, p, output)
            if not self.rank:
                print("Captured native MTP Graph", key, flush=True)
        capture, a, p, output = self.graphs[key]
        a.copy_(pair)
        p.copy_(start)
        capture.replay()
        return output
