"""Private X203 kernels for DeepSeek V4 Flash. No inference framework dependency."""

import hcoplib._C  # noqa: F401 -- register quantization and normalization kernels
import hcoplib._moe_C  # noqa: F401 -- register expert alignment and reduction
import hcoplib.op
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from hcoplib.triton_fused_moe import sgl_invoke_fused_moe_kernel
from hctlassEx import HcPrenormGEMM, ScaledGEMM

gemm = ScaledGEMM()
prenorm = HcPrenormGEMM()


def quant(x):
    x = x.contiguous()
    a = torch.empty_like(x, dtype=torch.int8)
    s = x.new_empty((len(x), 1), dtype=torch.float32)
    torch.ops._C.dynamic_scaled_int8_quant(a, x, s, None)
    return a, s


def linear(x, weight):
    w, scale = weight
    a, s = quant(x)
    y = x.new_empty((len(x), len(w)))
    gemm([len(x), len(w), w.size(1)], a, w.T, y, s, scale.T, None)
    return y


def norm(x, weight=None):
    x = x.contiguous()
    y = torch.empty_like(x)
    torch.ops._C.rms_norm(y, x, weight, 1e-6)
    return y


def activate(x):
    y = x.new_empty((len(x), x.size(1) // 2))
    torch.ops._C.silu_and_mul_with_clamp(y, x, 10.0)
    return y


def experts(x, ids, prob, up, down):
    ids = ids.int().contiguous()
    m, k = ids.shape
    tile = 16 if m < 512 else (64 if m >= 4096 else 32)
    length = min(m * k * tile, m * k + 256 * (tile - 1))
    order = ids.new_empty(length)
    groups = ids.new_empty((length + tile - 1) // tile)
    count = ids.new_empty(1)
    torch.ops._moe_C.moe_align_block_size(ids, 256, tile, order, groups, count, None)
    cfg = dict(
        BLOCK_SIZE_M=tile,
        BLOCK_SIZE_N=128,
        BLOCK_SIZE_K=64,
        GROUP_SIZE_M=1,
        num_warps=4,
        num_stages=2,
    )

    def project(t, pair, last):
        w, scale = pair
        a, s = quant(t)
        y = t.new_empty((m, k, w.size(1)))
        if m <= 16:
            cfg.update(
                BLOCK_SIZE_N=128 if last else 64,
                BLOCK_SIZE_K=64 if last else 256,
                GROUP_SIZE_M=64 if last else (16 if m <= 4 else 1),
                num_warps=2 if last and m <= 4 else 4,
                num_stages=4 if last and m <= 4 else 3,
                pipeline="cpasync",
                scenario="unroll" if not last and m <= 4 else "",
            )
        elif m <= 256:
            cfg.update(
                BLOCK_SIZE_N=128 if last else 64,
                BLOCK_SIZE_K=64 if last else (128 if m <= 64 else 256),
                GROUP_SIZE_M=64 if last else 1,
                num_stages=4 if last else 3,
                pipeline="cpasync" if last or m > 64 else "basic",
                scenario="unroll" if last or 64 < m <= 96 else "",
            )
        sgl_invoke_fused_moe_kernel(
            a,
            w,
            None,
            y,
            s,
            scale,
            None,
            prob,
            ids,
            order,
            groups,
            count,
            last,
            1 if last else k,
            cfg,
            tl.bfloat16,
            False,
            True,
            False,
            False,
            True,
        )
        return y

    mid = activate(project(x, up, False).flatten(0, 1))
    out = project(mid, down, True)
    result = torch.empty_like(x)
    torch.ops._moe_C.moe_sum(out, result)
    return result


def route(x, weight, bias, ids, hashed):
    if len(x) <= 128 and not hashed:
        return fast_gate(x, weight, bias)
    logits = torch.mm(x, weight.T, out_dtype=torch.float32)
    if hashed:
        chosen = bias.index_select(0, ids)
        raw = F.softplus(logits.gather(1, chosen)).sqrt_()
        return chosen, raw * (1.5 / raw.sum(1, True))
    prob = logits.new_empty((len(x), 6))
    chosen = prob.new_empty(prob.shape, dtype=torch.int32)
    torch.ops._moe_C.topk_softplus_sqrt(
        prob,
        chosen,
        torch.empty_like(chosen),
        logits,
        True,
        1.5,
        bias,
        None,
        None,
        None,
    )
    return chosen, prob


@triton.jit
def _post4(X, A, C, Y, Output, Block: tl.constexpr):
    row = tl.program_id(0)
    j = tl.program_id(1) * Block + tl.arange(0, Block)
    base = row * 16384 + j
    x0 = tl.load(X + base).to(tl.float32)
    x1 = tl.load(X + base + 4096).to(tl.float32)
    x2 = tl.load(X + base + 8192).to(tl.float32)
    x3 = tl.load(X + base + 12288).to(tl.float32)
    y = tl.load(Y + row * 4096 + j).to(tl.float32)
    for i in tl.static_range(4):
        h = C + row * 16 + i
        a = x0 * tl.load(h) + x1 * tl.load(h + 4)
        b = x2 * tl.load(h + 8) + x3 * tl.load(h + 12)
        tl.store(Output + base + i * 4096, a + b + tl.load(A + row * 4 + i) * y)


def post(x, h, y):
    block = 512
    out = torch.empty_like(x)
    _post4[(len(x), 4096 // block)](x, h[0], h[1], y, out, block, num_warps=2)
    return out


def pre(x, weights):
    k = 64 if len(x) <= 256 else 16
    fn, scale, base, gamma = weights
    n = len(x)
    parts = fn.new_empty((k, n, 24))
    squares = fn.new_empty((k, n))
    prenorm([n, 24, 16384], x.flatten(1), fn, parts, squares, k)
    # Store the post coefficients contiguously in 20 floats per row.
    a = fn.new_empty((n, 4))
    c = fn.new_empty((n, 16))
    y = x.new_empty((n, 4096))
    hcoplib.op.mhc_pre_big_fuse_out(
        parts, squares, scale, base, x, a, c, y, 1e-6, 1e-6, 1e-6, 2.0, 20, k
    )
    return norm(y, gamma), (a, c)


@triton.jit
def _gate_mm(
    X, W, Out, M: tl.constexpr, Split: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr
):
    i = tl.program_id(0)
    j = tl.program_id(1)
    part = tl.program_id(2)
    m = i * 16 + tl.arange(0, 16)
    n = j * BN + tl.arange(0, BN)
    acc = tl.full((16, BN), 0.0, tl.float32)
    for k in range(0, 4096 // Split, BK):
        d = part * (4096 // Split) + k + tl.arange(0, BK)
        x = tl.load(X + m[:, None] * 4096 + d[None, :], m[:, None] < M, 0.0)
        v = tl.load(W + n[:, None] * 4096 + d[None, :])
        acc += tl.dot(x, tl.trans(v))
    tl.store(
        Out + ((m[:, None] * Split + part) * 256 + n[None, :]), acc, m[:, None] < M
    )


@triton.jit
def _gate_topk(Partial, Bias, Chosen, Weights, Split: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, 256)
    k = tl.arange(0, Split)
    a = tl.load(Partial + (row * Split + k[:, None]) * 256 + j[None, :])
    x = tl.sum(a, 0)
    raw = tl.sqrt(tl.maximum(x, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(x))))
    val = raw + tl.load(Bias + j)
    total = 0.0
    probs = tl.full((8,), 0.0, tl.float32)
    idx = tl.arange(0, 8)
    for u in tl.static_range(6):
        best = tl.argmax(val, 0)
        p = tl.sum(tl.where(j == best, raw, 0.0), 0)
        total += p
        probs = tl.where(idx == u, p, probs)
        tl.store(Chosen + row * 6 + u, best)
        val = tl.where(j == best, -float("inf"), val)
    tl.store(Weights + row * 6 + idx, probs * 1.5 / total, idx < 6)


def fast_gate(x, w, bias, split=16, bk=64, bn=32, nw=2):
    m = len(x)
    partial = x.new_empty((m, split, 256), dtype=torch.float32)
    ids = x.new_empty((m, 6), dtype=torch.int32)
    weights = x.new_empty((m, 6), dtype=torch.float32)
    _gate_mm[(triton.cdiv(m, 16), 256 // bn, split)](
        x, w, partial, m, split, bk, bn, num_warps=nw, num_stages=1
    )
    _gate_topk[(m,)](partial, bias, ids, weights, split, num_warps=1)
    return ids, weights
