"""Extension for stock vLLM-MLU without a registered VideoNSA model. TP1 only."""

import types

import nsa_vendor
from torch import nn
from vllm.forward_context import get_forward_context
from vllm_mlu.model_executor.models.qwen2_5_vl import (
    MLUQwen2_5_VLForConditionalGeneration,
)


def mixed(self, positions, hidden_states, smooth_quant_scale=None):
    ctx = get_forward_context().attn_metadata
    meta = ctx.get(self.attn.layer_name) if isinstance(ctx, dict) else None
    if meta is None or meta.max_query_len <= 1:
        return self.original(positions, hidden_states)
    qkv, _ = self.qkv_proj(hidden_states)
    q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
    q, k = self.rotary_emb(positions, q, k)
    assert positions.ndim == 2 and positions.shape[0] == 3
    mask = (positions[0] != positions[1]) | (positions[0] != positions[2])
    dense = self.attn((q * (~mask).to(q.dtype)[:, None]).contiguous(), k, v)
    gw = (
        self.g_proj_1.weight,
        self.g_proj_1.bias,
        self.g_proj_2.weight,
        self.g_proj_2.bias,
    )
    if self.layer == 0:
        spans = meta.query_start_loc.cpu().tolist()
        lens = meta.seq_lens.cpu().tolist()
        counts = mask.int().cumsum(0).cpu().tolist()
        print(
            "NSA_PREFILL",
            spans,
            lens,
            [
                counts[t - 1] - (counts[s - 1] if s else 0)
                for s, t in zip(spans, spans[1:])
            ],
            flush=True,
        )
        if any(
            t - s != length for s, t, length in zip(spans, spans[1:], lens) if t - s > 1
        ):
            raise ValueError("Need full multimodal prefill")
        meta.nsa_spans = spans
    spans = meta.nsa_spans
    for s, t in zip(spans, spans[1:]):
        if t - s <= 1:
            continue
        sparse = nsa_vendor.nsa_vendor(
            q[s:t].reshape(-1, 28, 128),
            k[s:t].reshape(-1, 4, 128),
            v[s:t].reshape(-1, 4, 128),
            hidden_states[s:t],
            mask[s:t],
            gw,
            128**-0.5,
        )
        dense[s:t].add_(sparse.reshape(t - s, -1))
    return self.o_proj(dense)[0]


class VideoNSAForConditionalGeneration(MLUQwen2_5_VLForConditionalGeneration):
    def __init__(self, *, vllm_config, prefix=""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        for i, layer in enumerate(self.language_model.model.layers):
            a = layer.self_attn
            a.g_proj_1 = nn.Linear(3584, 3584)
            a.g_proj_2 = nn.Linear(3584, 84)
            a.original = a.forward
            a.layer = i
            a.forward = types.MethodType(mixed, a)
        assert i == 27

    def load_weights(self, weights):
        loaded = super().load_weights(weights)
        assert len([n for n in loaded if ".g_proj_" in n]) == 112
        print("VIDEO_WEIGHTS", len(loaded), flush=True)
        return loaded
