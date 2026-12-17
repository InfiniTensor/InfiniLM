"""DeepSeek 0731 DSpark prediction and exact greedy block verification.

The target window and compressor rings have eight additional slots. A draft
can therefore be overwritten after rejection without evicting live context.
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from . import ops
from .attention import project_heads, project_qkv, rank_keys, rotate


@triton.jit
def _reduce(
    State,
    Ape,
    Pos,
    Out,
    D: tl.constexpr,
    R: tl.constexpr,
    Span: tl.constexpr,
    W: tl.constexpr,
    S: tl.constexpr,
    Block: tl.constexpr,
):
    row = tl.program_id(0)
    p = tl.load(Pos + row).to(tl.int32)
    if (p + 1) % R != 0:
        return
    j = tl.program_id(1) * Block + tl.arange(0, Block)
    i = tl.arange(0, Span)
    step = p + 1 - Span + i
    ch = j[None, :] + (i[:, None] // R) * D
    idx = ((row // S) * (Span + 8) + (step + Span + 8) % (Span + 8))[:, None] * (
        2 * W
    ) + ch
    value = tl.load(State + idx)
    score = tl.load(State + idx + W) + tl.load(Ape + (i % R)[:, None] * W + ch)
    score = tl.where(step[:, None] >= 0, score, -float("inf"))
    prob = tl.exp(score - tl.max(score, 0)[None, :])
    tl.store(Out + row * D + j, tl.sum(prob * value, 0) / tl.sum(prob, 0))


@triton.jit
def _compact(
    Out,
    Gamma,
    Table,
    Pos,
    Buf,
    Stride: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    S: tl.constexpr,
):
    row = tl.program_id(0)
    p = tl.load(Pos + row).to(tl.int32)
    if (p + 1) % R != 0:
        return
    j = tl.arange(0, D)
    v = tl.load(Out + row * D + j).to(tl.float32)
    inv = tl.rsqrt(tl.sum(v * v, 0) / D + 1e-6)
    a = (v * inv * tl.load(Gamma + j)).to(tl.bfloat16).to(tl.float32)
    u = (
        (
            tl.load(Out + row * D + (j ^ 1)).to(tl.float32)
            * inv
            * tl.load(Gamma + (j ^ 1))
        )
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    cs = Table + (p + 1 - R) * 64 + (j // 2 * 2) % 64
    rotated = a * tl.load(cs) + u * tl.load(cs + 1) * tl.where(j % 2 == 0, -1.0, 1.0)
    tl.store(
        Buf + (row // S) * Stride + (p // R) * D + j, tl.where(j < D - 64, a, rotated)
    )


@triton.jit
def _save(
    X,
    Pos,
    Buf,
    Count,
    Stride: tl.constexpr,
    Slots: tl.constexpr,
    D: tl.constexpr,
    S: tl.constexpr,
    Valid: tl.constexpr,
):
    row = tl.program_id(0)
    if Valid:
        if row % S >= tl.load(Count + row // S):
            return
    p = tl.load(Pos + row).to(tl.int32)
    j = tl.arange(0, D)
    tl.store(Buf + (row // S) * Stride + (p % Slots) * D + j, tl.load(X + row * D + j))


def save(x, pos, buf, s, slots, count=None):
    _save[(len(x),)](
        x, pos, buf, count, buf.stride(0), slots, x.size(-1), s, count is not None
    )


def append(c, x, w, table, pos, s, d):
    weight, ape, gamma = w
    raw = F.linear(x, weight)
    state = c.state[d]
    save(raw, pos, state, s, state.size(1))
    out = x.new_empty((len(x), d))
    block = 16 if c.r == 128 else 64
    _reduce[(len(x), d // block)](
        state, ape, pos, out, d, c.r, state.size(1) - 8, raw.size(1) // 2, s, block
    )
    buf = c.keys if d == 128 else c.kv[:, c.window :]
    _compact[(len(x),)](out, gamma, table, pos, buf, buf.stride(0), d, c.r, s)


@triton.jit
def _softmax(
    Scores,
    Sink,
    Pos,
    Prob,
    R: tl.constexpr,
    S: tl.constexpr,
    N: tl.constexpr,
    Block: tl.constexpr,
):
    row = tl.program_id(0)
    p = tl.load(Pos + row // 8).to(tl.int32)
    j = tl.arange(0, Block)
    if R < 0:
        # Noncausal draft. The final S slots contain the entire proposal block.
        start = p - (row // 8) % S
        valid = (j >= 136) | (((start + 135 - j) % 136) < tl.minimum(128, start))
    else:
        valid = (j < 136) & (((p + 136 - j) % 136) < tl.minimum(128, p + 1))
        if R > 0:
            valid = valid | ((j >= 136) & (j < 136 + (p + 1) // R))
    score = (
        tl.load(Scores + row * N + j, valid & (j < N), -float("inf")).to(tl.float32)
        * 0.04419417382415922
    )
    sink = tl.load(Sink + row % 8)
    high = tl.maximum(sink, tl.max(score, 0))
    u = tl.exp(score - high)
    tl.store(Prob + row * N + j, u / (tl.sum(u, 0) + tl.exp(sink - high)), j < N)


def index(c, x, qr, w, cs, pos, b, s):
    q = rotate(ops.linear(qr, w["iq"]).view(-1, 64, 128), cs)
    weight = F.linear(x, w["iw"])
    return rank_keys(q, c.keys[:b], weight, pos, b, s)


def block_attention(c, x, w, table, pos, b, s, cs=None):
    kv = c.kv[:b]
    if cs is None:
        cs = table.index_select(0, pos)
    if c.r < 0:
        a, k = ops.linear(x, w["qkv"]).split([1024, 512], 1)
        qr = ops.norm(a, w["qn"])
    else:
        qr = project_qkv(x, w, cs, pos, kv, 136, s, False)
    sparse = c.r == 4 and not c.short
    if sparse:
        current = torch.cuda.current_stream()
        c.index_stream.wait_stream(current)
        with torch.cuda.stream(c.index_stream):
            append(c, x, w["index"], table, pos, s, 128)
            chosen = index(c, x, qr, w, cs, pos, b, s)
    q = project_heads(qr, w, cs)
    if c.r < 0:
        k = rotate(ops.norm(k, w["kn"]), cs)
        values = torch.cat((kv, k.view(b, s, 512)), dim=1)
    else:
        if c.r:
            append(c, x, w["compress"], table, pos, s, 512)
        if sparse:
            current.wait_stream(c.index_stream)
            # All queries in a block share KV. Scatter probabilities once
            # instead of copying hundreds of 512-wide vectors per query.
            y = sparse_attention(q, kv, chosen, pos, w["sink"], b, s)
            out = F.linear(rotate(y, cs, True).view(-1, 4096), w["oa"])
            return ops.linear(out, w["ob"])
        else:
            values = kv[:, :648]
    n = values.size(1)
    scores = torch.bmm(q.view(len(values), -1, 512), values.transpose(1, 2))
    prob = torch.empty_like(scores)
    _softmax[(b * s * 8,)](
        scores, w["sink"], pos, prob, c.r, s, n, triton.next_power_of_2(n)
    )
    y = torch.bmm(prob, values).view(-1, 8, 512)
    out = F.linear(rotate(y, cs, True).view(-1, 4096), w["oa"])
    return ops.linear(out, w["ob"])


class DraftWindow:
    r = -1

    def __init__(self, batch):
        self.kv = torch.zeros((batch, 136, 512), device="cuda", dtype=torch.bfloat16)

    def forward(self, x, w, table, pos, prefill, offset, b, s, cs=None):
        return block_attention(self, x, w, table, pos, b, s, cs)


def accepted(draft, verified):
    # Include the target correction (or the bonus token if every proposal matched).
    return (draft == verified[:, :-1]).int().cumprod(1).sum(1) + 1
