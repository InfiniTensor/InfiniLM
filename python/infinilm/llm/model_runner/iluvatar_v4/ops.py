"""CoreX device operators. The runner owns all model state and scheduling."""

import ctypes
import os
from functools import lru_cache

import torch
from vllm_iluvatar.custom_kernels import (
    argsort_bincount_with_inv_pos,
    cutlass_scaled_mm,
    dsv4_bf16f32_gemm,
    expand_moe_input,
    flash_mla_sparse,
    mhc_post,
    mhc_pre_after_bf16f32_gemm,
    moe_sum,
    rms_norm,
    silu_and_mul_packed,
    silu_and_mul_with_clamp_quant,
    topk_softplus_sqrt,
    w4a8_group_gemm,
)
from vllm_iluvatar.custom_kernels import (
    dynamic_scaled_int8_quant as quantize,
)


def norm(x, weight=None):
    if weight is None:
        weight = x.new_ones(x.size(-1))
    y = torch.empty_like(x)
    rms_norm.rms_norm(y, x.contiguous(), weight, 1.0e-6)
    return y


def linear(x, pair):
    w, s = pair
    if isinstance(x, tuple):
        a, scale = x
    else:
        a = x.new_empty(x.shape, dtype=torch.int8)
        scale = x.new_empty((len(x), 1), dtype=torch.float32)
        quantize.dynamic_scaled_int8_quant(a, x.contiguous(), scale, None)
    y = a.new_empty((len(a), len(w)), dtype=torch.bfloat16)
    cutlass_scaled_mm.cutlass_scaled_mm(y, a, w.T, scale.view(-1, 1), s.view(-1, 1))
    return y


def activate(x):
    return silu_and_mul_with_clamp_quant.silu_and_mul_with_clamp_quant(x, 10.0)


def pre(x, weights):
    fn, scale, base, gamma = weights
    n = len(x)
    a = fn.new_empty((n, 4))
    c = fn.new_empty((n, 16))
    y = x.new_empty((n, 4096))
    parts = fn.new_empty((16, n, 24))
    dsv4_bf16f32_gemm.dsv4_bf16f32_gemm(parts, x.view(n, 16, -1), fn)
    mhc_pre_after_bf16f32_gemm.mhc_pre_after_bf16f32_gemm(
        x, parts, scale, base, a, c, y, 1.0e-6, 1.0e-6, 1.0e-6, 2.0, 20
    )
    return norm(y, gamma), (a, c)


@lru_cache(maxsize=1)
def _post_kernel():
    fn = ctypes.CDLL(os.environ["INFINILM_DSV4_LIB"]).dsv4_mhc_post
    fn.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
    return fn


def post(x, h, y):
    a, c = h
    out = torch.empty_like(x)
    if not os.environ.get("INFINILM_DSV4_LIB"):
        mhc_post.mhc_post(c.view(-1, 4, 4), x, a, y, out, 4, 4096)
    else:
        args = (x, y, a, c, out)
        assert all(t.is_contiguous() and t.device == x.device for t in args)
        assert x.shape == (len(x), 4, 4096) and x.dtype == y.dtype == torch.bfloat16
        assert (
            y.shape == (len(x), 4096)
            and a.shape == (len(x), 4)
            and c.shape == (len(x), 16)
        )
        assert a.dtype == c.dtype == torch.float32
        rc = _post_kernel()(
            *(t.data_ptr() for t in args),
            len(x),
            4,
            4096,
            2,
            torch.cuda.current_stream().cuda_stream,
        )
        if rc:
            raise RuntimeError(f"dsv4_mhc_post failed ({rc})")
    return out


def route(x, weight, bias, ids, hashed):
    logits = torch.nn.functional.linear(x, weight).float()
    if hashed:
        chosen = bias.index_select(0, ids)
        raw = torch.nn.functional.softplus(logits.gather(1, chosen)).sqrt_()
        return chosen.int(), raw * (1.5 / raw.sum(1, True))
    prob = logits.new_empty((len(x), 6))
    chosen = prob.new_empty(prob.shape, dtype=torch.int32)
    topk_softplus_sqrt.topk_softplus_sqrt(
        prob, chosen, torch.empty_like(chosen), logits, True, 1.5, bias
    )
    return chosen, prob


def experts(x, ids, prob, up, down, shared=None, stream=None):
    n, k = ids.shape
    decode = n <= 64
    counts, order, inv = argsort_bincount_with_inv_pos.argsort_bincount_with_inv_pos(
        ids, 256, is_decode=decode
    )
    a, scale = expand_moe_input.expand_moe_input(
        x, order, k, format="packed" if decode else "quant", inv_pos=inv
    )
    pair = x.new_empty((n * k, 512))
    out = x.new_empty((n * k, 4096))
    w4a8_group_gemm.w4a8_group_gemm(
        pair, a, up[0], scale, up[1], counts, None, None, True, decode
    )
    a, scale = silu_and_mul_packed.silu_and_mul_packed(
        pair, format="packed" if decode else "quant"
    )
    w4a8_group_gemm.w4a8_group_gemm(
        out, a, down[0], scale, down[1], counts, order, None, False, decode
    )
    y = torch.empty_like(x)
    if stream is not None:
        torch.cuda.current_stream().wait_stream(stream)
    moe_sum.moe_sum(out.view(n, k, -1), y, prob, extra_residual=shared)
    return y


def flash_mla_sparse_fwd(q, kv, indices, scale, attn_sink, lengths):
    return flash_mla_sparse.flash_mla_sparse(q, kv, indices, scale, attn_sink, lengths)


@lru_cache(maxsize=1)
def _selector():
    fn = ctypes.CDLL(os.environ["INFINILM_DSV4_LIB"]).dsv4_select
    fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
    return fn


def select_keys(rows, pos):
    if not os.getenv("INFINILM_DSV4_LIB"):
        return None
    assert rows.is_contiguous() and pos.is_contiguous() and rows.device == pos.device
    assert rows.dtype == torch.float32 and rows.shape[1] == 2048
    assert pos.dtype == torch.long and pos.numel() in (1, len(rows))
    out = rows.new_empty((len(rows), 512), dtype=torch.int32)
    rc = _selector()(
        rows.data_ptr(),
        pos.data_ptr(),
        out.data_ptr(),
        len(rows),
        int(pos.numel() != 1),
        torch.cuda.current_stream().cuda_stream,
    )
    if rc:
        raise RuntimeError(f"dsv4_select failed ({rc})")
    return out
