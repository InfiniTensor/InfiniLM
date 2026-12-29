"""Static VideoNSA inference for one image per request on MLU590."""

import json
from pathlib import Path
from types import MethodType

import torch
import torch_mlu  # noqa: F401
import torch_mlu_ops as tmo
from safetensors import safe_open
from torch.nn import functional as F
from transformers import AutoProcessor, Qwen2_5_VLConfig
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    Qwen2_5_VisionTransformerPretrainedModel,
    apply_rotary_pos_emb_vision,
)

from .batched import batched
from .sparse import sparse_prefill


def _vision_attention(self, hidden_states, cu_seqlens, position_embeddings, **kwargs):
    # Pack independent image windows into a single varlen call.
    q, k, v = (
        self.qkv(hidden_states)
        .view(len(hidden_states), 3, self.num_heads, -1)
        .unbind(1)
    )
    q, k = apply_rotary_pos_emb_vision(q, k, *position_embeddings)
    cu = cu_seqlens.int().contiguous()
    size = int((cu[1:] - cu[:-1]).max().item())
    o = torch.empty_like(q, memory_format=torch.contiguous_format)
    tmo.flash_attention(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        o,
        cu,
        cu,
        None,
        None,
        size,
        size,
        self.scaling,
        False,
        compute_dtype=torch.float32,
        out_dtype=q.dtype,
    )
    return self.proj(o.flatten(1))


class Lookup:
    """Per-request draft tokens from the longest recent suffix, no cross-request state."""

    widths = (12, 8, 6, 4, 3, 2, 1)

    def __init__(self, ids):
        self.history = []
        self.seen = {}
        for token in ids:
            self.push(token)

    def push(self, token):
        x = self.history
        for w in self.widths:
            if len(x) >= w:
                self.seen[tuple(x[-w:])] = len(x)
        x.append(token)

    def propose(self, k):
        x = self.history
        for w in self.widths:
            j = self.seen.get(tuple(x[-w:]))
            if j is not None:
                period = len(x) - j
                return [x[-1]] + [x[j + i % period] for i in range(k - 1)]
        return [x[-1]] * k


class VideoGraph:
    """Single-owner static batches, BF16 TP1. Inputs include expanded image placeholders."""

    @torch.inference_mode()
    def __init__(self, model, *, prompt_lookup=True):
        self.prompt_lookup = prompt_lookup
        path = Path(model)
        self.processor = AutoProcessor.from_pretrained(path)
        cfg = Qwen2_5_VLConfig.from_pretrained(path)
        text = cfg.text_config
        if (
            cfg.architectures != ["VideoNSAForConditionalGeneration"]
            or cfg.image_token_id != 151655
            or (
                text.num_hidden_layers,
                text.hidden_size,
                text.num_attention_heads,
                text.num_key_value_heads,
            )
            != (28, 3584, 28, 4)
        ):
            raise ValueError("Expected the 28-layer Enxin VideoNSA checkpoint")
        cfg.vision_config._attn_implementation = "sdpa"
        with torch.device("meta"):
            self.vision = Qwen2_5_VisionTransformerPretrainedModel(cfg.vision_config)
        w = {}
        for file in sorted(
            set(
                json.loads((path / "model.safetensors.index.json").read_text())[
                    "weight_map"
                ].values()
            )
        ):
            with safe_open(path / file, framework="pt", device="cpu") as f:
                for key in f.keys():
                    w[key] = f.get_tensor(key).to("mlu", dtype=torch.bfloat16)
        self.vision.load_state_dict(
            {k[7:]: v for k, v in w.items() if k.startswith("visual.")}, assign=True
        )
        r = self.vision.rotary_pos_emb
        r.inv_freq = (
            1.0 / (r.theta ** (torch.arange(0, r.dim, 2, dtype=torch.float) / r.dim))
        ).to("mlu")
        self.vision.eval()
        for layer in self.vision.blocks:
            layer.attn.forward = MethodType(_vision_attention, layer.attn)
        self.embed, self.norm, self.head = [
            w[k + ".weight"] for k in ["model.embed_tokens", "model.norm", "lm_head"]
        ]
        self.layers = []
        for i in range(28):
            p = f"model.layers.{i}."

            def get(k, s="weight"):
                return w[p + k + "." + s]

            def att(k, s="weight"):
                return get("self_attn." + k, s)

            self.layers.append(
                (
                    get("input_layernorm"),
                    *[
                        torch.cat([att(k + "_proj", s) for k in "qkv"])
                        for s in ["weight", "bias"]
                    ],
                    att("o_proj"),
                    *[att("g_proj_" + j, s) for j in "12" for s in ["weight", "bias"]],
                    get("post_attention_layernorm"),
                    torch.cat([get("mlp." + k + "_proj") for k in ["gate", "up"]]),
                    get("mlp.down_proj"),
                )
            )
        self.stream = torch.mlu.Stream()
        self.shape = None
        torch.mlu.synchronize()

    def _forward(self, h, pos, slots, decode=False):
        c, s = pos

        def rotate(x):
            a, d = x.float().chunk(2, -1)
            return torch.cat((a * c - d * s, d * c + a * s), -1).bfloat16()

        def norm(x, w):
            return tmo.fused_rms_norm(x, None, w, None, None, 1e-6, False)

        for i, (nw, qkv, bias, ow, g1, b1, g2, b2, n2, up, down) in enumerate(
            self.layers
        ):
            x = norm(h, nw)
            q, k, v = F.linear(x, qkv, bias).reshape(-1, 36, 128).split([28, 4, 4], 1)
            q, k, v = rotate(q), rotate(k), v.contiguous()
            kc, vc = self.cache[i]
            tmo.reshape_paged_cache(k, v, kc, vc, slots)
            o = torch.empty_like(q)
            if decode:
                tmo.single_query_cached_kv_attn(
                    q[:, None],
                    kc,
                    vc,
                    o[:, None],
                    self.table,
                    self.lens,
                    None,
                    None,
                    None,
                    self.cap,
                    -1,
                    -1,
                    128**-0.5,
                    out_dtype=q.dtype,
                    compute_dtype=torch.float32,
                )
            else:
                t = self.length
                dense = q * (~self.mask).to(q.dtype)[:, None, None]
                tmo.flash_attention(
                    dense,
                    k,
                    v,
                    o,
                    self.cu,
                    self.cu,
                    None,
                    None,
                    t,
                    t,
                    128**-0.5,
                    True,
                    out_dtype=q.dtype,
                    compute_dtype=torch.float32,
                )
                gates = F.linear(F.gelu(F.linear(x, g1, b1)), g2, b2)
                if t <= 2048:
                    o.add_(batched(q, k, v, gates, self.mask, self.cu, t))
                for a in range(0, len(x) if t > 2048 else 0, t):
                    r = slice(a, a + t)
                    o[r].add_(sparse_prefill(q[r], k[r], v[r], gates[r], self.mask[r]))
            h = h + F.linear(o.flatten(1), ow)
            h = h + F.linear(tmo.active(F.linear(norm(h, n2), up), "silu", True), down)
        if not decode:
            h = h.view(-1, self.length, 3584)[:, -1].contiguous()
        (self.token_k if decode else self.token).copy_(
            F.linear(norm(h, self.norm), self.head).argmax(-1)
        )

    def _step(self):
        self._forward(F.embedding(self.token_k, self.embed), self.pos, self.slot, True)
        self.slot.add_(1)
        self.lens.add_(1)

    def _prepare(self, b, t, n):
        if self.shape == (b, t, n):
            return
        self.shape = None
        self.graph = None
        self.plans = {}
        self.batch, self.length = b, t
        k = self.width = 4 if n >= 512 and self.prompt_lookup else 1
        blocks = (t + n + k + 63) // 64
        self.cap = blocks * 64
        self.cache = torch.empty(
            (28, 2, b * blocks, 4, 64, 128), device="mlu", dtype=torch.bfloat16
        )
        self.table = torch.arange(b * blocks, dtype=torch.int32, device="mlu").reshape(
            b, blocks
        )
        self.base = self.table[:, 0].contiguous() * 64
        self.cu = torch.arange(b + 1, dtype=torch.int32, device="mlu") * t
        self.full_table = self.table
        self.inc = torch.arange(k, device="mlu")
        self.token = torch.zeros(b, dtype=torch.long, device="mlu")
        self.plans = {}
        for size in sorted({b, 1, 4} if k > 1 and b >= 4 else {b}):
            self.table = self.full_table[:size].repeat_interleave(k, 0)
            self.lens = torch.ones(size * k, device="mlu", dtype=torch.int32)
            self.slot = self.base[:size].repeat_interleave(k) + self.inc.int().repeat(
                size
            )
            self.pos = torch.zeros(2, size * k, 1, 64, device="mlu")
            self.token_k = (
                self.token if k == 1 else self.token[:size].repeat_interleave(k)
            )
            self._step()
            self.stream.synchronize()
            graph = torch.mlu.MLUGraph()
            with torch.mlu.graph(graph, stream=self.stream):
                self._step()
            self.graph = graph
            self.plans[size] = (
                graph,
                self.token_k,
                self.pos,
                self.slot,
                self.lens,
                self.table,
            )
        self.shape = (b, t, n)

    def generate(self, ids, images, n):
        """Return exactly n greedy output IDs per row. No prefix or EOS reuse."""
        return self._run(ids, images, n, None)

    def score_history(self, ids, images, history):
        """Diagnostic only. Predict each next token given the supplied past."""
        if len(history) != len(ids) or not history:
            raise ValueError("Expected one history per prompt")
        n = len(history[0])
        if n == 0 or any(
            len(row) != n or min(row) < 0 or max(row) >= len(self.embed)
            for row in history
        ):
            raise ValueError("Invalid continuation IDs")
        return self._run(ids, images, n, history)

    @torch.inference_mode()
    def _run(self, ids, images, n, history):
        if not 1 <= len(ids) <= 16 or len(images) != len(ids) or n < 1:
            raise ValueError(
                "Expected 1 to 16 requests with one image each and positive output length"
            )
        b, t = len(ids), len(ids[0])
        if (
            not t
            or t > 65536
            or t + n > 128000
            or any(
                len(row) != t or min(row) < 0 or max(row) >= len(self.embed)
                for row in ids
            )
        ):
            raise ValueError("Invalid rectangular input or context length")
        if history is not None and self.prompt_lookup:
            raise ValueError("Use prompt_lookup=False for diagnostics")
        self.steps = n - 1
        with torch.mlu.stream(self.stream):
            self._prepare(b, t, n)
            data = self.processor.image_processor(images=images, return_tensors="pt")
            grid = data.image_grid_thw
            if not (grid == grid[0]).all() or grid[0, 0] != 1:
                raise ValueError("Expected same image dimensions")
            rows, cols = grid[0, 1:].tolist()
            rows, cols = rows // 2, cols // 2
            count = rows * cols
            a = ids[0].index(151655)
            if any(
                row.count(151655) != count or row[a : a + count] != [151655] * count
                for row in ids
            ):
                raise ValueError("Invalid image tokens")
            vis = self.vision(
                data.pixel_values.to("mlu", dtype=torch.bfloat16),
                grid_thw=grid.to("mlu"),
            ).pooler_output
            h = F.embedding(torch.tensor(ids, device="mlu"), self.embed)
            h[:, a : a + count] = vis.view(b, count, -1)
            positions = torch.arange(t + n + self.width).repeat(3, 1)
            positions[0, a : a + count] = a
            positions[1, a : a + count] = a + torch.arange(count) // cols
            positions[2, a : a + count] = a + torch.arange(count) % cols
            positions[:, a + count :] += max(rows, cols) - count
            # A position on the temporal/height/width diagonal is text in the reference.
            self.mask = (
                (positions[:, :t] != positions[0:1, :t]).any(0).repeat(b).to("mlu")
            )
            rate = 1e6 ** (-torch.arange(64).float() / 64)
            freq = torch.cat(
                [x[:, None] * y for x, y in zip(positions, rate.split([16, 24, 24]))], 1
            )
            rope = torch.stack([freq.cos(), freq.sin()]).to("mlu")
            slots = (
                self.base[:, None] + torch.arange(t, dtype=torch.int32, device="mlu")
            ).flatten()
            self._forward(
                h.view(-1, 3584), rope[:, :t].repeat(1, b, 1).unsqueeze(2), slots
            )
            if self.width > 1:
                return self._lookup(ids, n, rope)
            self.slot.copy_(self.base + t)
            self.lens.fill_(t + 1)
            out = torch.empty(n, b, dtype=torch.long, device="mlu")
            out[0].copy_(self.token)
            previous = (
                None
                if history is None
                else torch.tensor(
                    history, device="mlu", dtype=torch.long
                ).T.contiguous()
            )
            for j in range(1, n):
                if previous is not None and j:
                    self.token.copy_(previous[j - 1])
                self.pos.copy_(rope[:, t + j - 1 : t + j, None])
                self.graph.replay()
                out[j].copy_(self.token)
            return out.T.contiguous().cpu().tolist()

    def _lookup(self, ids, n, rope):
        k = self.width
        b, t = self.batch, self.length
        rows = [Lookup(row) for row in ids]
        for row, y in zip(rows, self.token.cpu().tolist()):
            row.push(y)
        count = 0
        while True:
            active = [i for i, row in enumerate(rows) if len(row.history) < t + n]
            if not active:
                break
            size = next(size for size in self.plans if size >= len(active))
            group = (
                active + [i for i in range(b) if i not in active][: size - len(active)]
            )
            graph, tokens, pos, slot, lens, table = self.plans[size]
            drafts = [rows[i].propose(k) for i in group]
            offsets = [min(t + n - 1, len(rows[i].history) - 1) for i in group]
            data = torch.tensor(
                [x + [offset, i] for x, offset, i in zip(drafts, offsets, group)],
                device="mlu",
            )
            tokens.copy_(data[:, :k].flatten())
            # Verify one committed token and up to k-1 guesses. Every query has
            # its own causal cache bound. Rejected KV is overwritten next step.
            ix = (data[:, k : k + 1] + self.inc).flatten()
            pos.copy_(rope.index_select(1, ix).unsqueeze(2))
            req = data[:, -1].repeat_interleave(k)
            table.copy_(self.full_table.index_select(0, req))
            slot.copy_(self.base.index_select(0, req) + ix)
            lens.copy_(ix + 1)
            graph.replay()
            count += 1
            predictions = tokens.view(size, k).cpu().tolist()
            # Commit the matching prefix and the model prediction at first mismatch.
            for index, draft, preds in zip(active, drafts, predictions):
                row = rows[index]
                for i, p in enumerate(preds):
                    if len(row.history) >= t + n:
                        break
                    row.push(p)
                    if i == k - 1 or draft[i + 1] != p:
                        break
        self.steps = count
        return [r.history[t:] for r in rows]
