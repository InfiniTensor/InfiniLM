"""Tensor-parallel V4 Flash runner. Each rank owns eight query heads and 1/8 of each expert."""

import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

from . import fused_experts, ops, weights
from .attention import Cache, frequencies


class Runner:
    def __init__(self, root, rank, batch=16, layers=43, mtp=0):
        cfg = weights.validate(root)
        self.packed = cfg["expert_dtype"] == "int4"
        if rank == 0:
            print(
                f"Routed expert weights={cfg['expert_dtype']} activations=int8 draft={mtp}",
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
                    weights.layer(root, i, rank, packed=self.packed),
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
            from .dspark import Draft

            self.draft = Draft(root, rank, batch, cfg)

    def forward(self, tokens, pos, prefill, offset=0, draft=False):
        b, s = tokens.shape
        ids = tokens.flatten()
        g = self.g
        embedding = (
            self.draft.layers[0][0]["draft_embed"]
            if draft and self.packed
            else g["embed.weight"]
        )
        x = F.embedding(ids, embedding)[:, None].expand(-1, 4, -1).contiguous()
        layers = self.draft.layers if draft else self.layers
        aux = []
        table = self.tables[0] if draft else None
        if not prefill:
            coeffs = [t.index_select(0, pos) for t in self.tables]
            if not self.mtp:
                coeffs = [c.expand(b, -1, -1).contiguous() for c in coeffs]
        # Keep the original INT8 rounding path for small batches. A
        # different expert kernel can change DSpark proposal acceptance.
        fused_int8 = not prefill and b >= 8 and len(ids) <= 80
        expert_fn = fused_experts.experts if self.packed or fused_int8 else ops.experts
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
            y = expert_fn(z, chosen, prob, w["up"], w["down"])
            if dist.is_initialized():
                dist.all_reduce(y)
            torch.cuda.current_stream().wait_stream(stream)
            x = ops.post(x, h, y + shared)
            if self.mtp and not draft and i >= 40:
                tail = (
                    x.view(b, s, 4, 4096)[:, -128:]
                    if prefill
                    else x.view(b, s, 4, 4096)
                )
                aux.append(tail.mean(2))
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
            g["draft_head"] if draft and self.packed else self.g["head.weight"],
        )
        if draft:
            return logits.view(b, s, -1)
        result = self.greedy(logits)
        if self.mtp:
            return result.view(b, -1), torch.cat(aux, dim=-1)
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

    def decode(self, ids, pos, graph):
        if not graph:
            return self.forward(ids, pos, False)
        key = (len(ids), self.layers[-1][1].short)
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
                    f"Captured decode Graph batch={key[0]} short={key[1]}", flush=True
                )
        capture, token, position, output = self.graphs[key]
        token.copy_(ids)
        position.copy_(pos)
        capture.replay()
        return output
