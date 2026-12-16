"""Static-batch sliding window and compressed KV for X203."""

import math

import torch
import torch.distributed as dist
import torch.nn.functional as F
import triton
import triton.language as tl

from .ops import flash_mla_sparse_fwd, linear, norm


@triton.jit
def _rope(X, CS, Heads: tl.constexpr, D: tl.constexpr, Sign: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 32)
    tail = X + row * D + D - 64 + col * 2
    coef = CS + (row // Heads) * 64 + col * 2
    c = tl.load(coef)
    s = tl.load(coef + 1) * Sign
    a = tl.load(tail).to(tl.float32)
    b = tl.load(tail + 1).to(tl.float32)
    tl.store(tail, a * c - b * s)
    tl.store(tail + 1, b * c + a * s)


@triton.jit
def _save_state(Raw, State, Position, Width: tl.constexpr, Span: tl.constexpr):
    b = tl.program_id(0)
    j = tl.arange(0, Width)
    t = tl.load(Position) % Span
    tl.store(State + (b * Span + t) * Width + j, tl.load(Raw + b * Width + j))


@triton.jit
def _pool(
    State,
    Ape,
    Position,
    Out,
    D: tl.constexpr,
    R: tl.constexpr,
    Span: tl.constexpr,
    W: tl.constexpr,
    Block: tl.constexpr,
):
    p = tl.load(Position).to(tl.int32)
    if (p + 1) % R != 0:
        return
    b = tl.program_id(0)
    j = tl.program_id(1) * Block + tl.arange(0, Block)
    i = tl.arange(0, Span)
    step = p + 1 - Span + i
    channel = j[None, :] + (i[:, None] // R) * D
    idx = (b * Span + ((step + Span) % Span))[:, None] * (2 * W) + channel
    val = tl.load(State + idx)
    score = tl.load(State + idx + W) + tl.load(Ape + (i % R)[:, None] * W + channel)
    score = tl.where(step[:, None] >= 0, score, -float("inf"))
    prob = tl.exp(score - tl.max(score, 0)[None, :])
    tl.store(Out + b * D + j, tl.sum(val * prob, 0) / tl.sum(prob, 0))


@triton.jit
def _store_compact(
    Out,
    Gamma,
    Table,
    Position,
    Cache,
    Stride: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
):
    p = tl.load(Position).to(tl.int32)
    if (p + 1) % R != 0:
        return
    b = tl.program_id(0)
    j = tl.arange(0, D)
    v = tl.load(Out + b * D + j).to(tl.float32)
    inv = tl.rsqrt(tl.sum(v * v, 0) / D + 1e-6)
    a = (v * inv * tl.load(Gamma + j)).to(tl.bfloat16).to(tl.float32)
    other = j ^ 1
    u = (
        (tl.load(Out + b * D + other).to(tl.float32) * inv * tl.load(Gamma + other))
        .to(tl.bfloat16)
        .to(tl.float32)
    )
    cs = Table + (p + 1 - R) * 64 + ((j % 64) // 2) * 2
    rotated = a * tl.load(cs) + u * tl.load(cs + 1) * tl.where(j % 2 == 0, -1.0, 1.0)
    tl.store(Cache + b * Stride + (p // R) * D + j, tl.where(j < D - 64, a, rotated))


def store_group(x, weight, state, pos, ape, gamma, table, cache, r, d):
    b = len(x)
    raw = F.linear(x, weight)
    span = state.size(1)
    out = x.new_empty((b, d))
    _save_state[(b,)](raw, state, pos, raw.size(1), span)
    block = 16 if r == 128 else 64
    _pool[(b, d // block)](state, ape, pos, out, d, r, span, raw.size(1) // 2, block)
    _store_compact[(b,)](out, gamma, table, pos, cache, cache.stride(0), d, r)


def frequencies(compressed):
    base = 160000 if compressed else 10000
    i = torch.arange(32, dtype=torch.float32, device="cuda")
    freq = base ** (-i / 32)
    if compressed:

        def cutoff(r):
            return 32 * math.log(65536 / (2 * math.pi * r)) / math.log(base)

        lo, hi = math.floor(cutoff(32)), math.ceil(cutoff(1))
        freq *= 1 - (15 / 16) * ((i - lo) / (hi - lo)).clamp(0, 1)
    a = torch.outer(torch.arange(8200, device="cuda"), freq)
    return torch.stack((a.cos(), a.sin()), -1)


def rotate(x, cs, inverse=False):
    if x.is_contiguous() and cs.is_contiguous():
        _rope[(x.numel() // x.size(-1),)](
            x,
            cs,
            x.numel() // (len(x) * x.size(-1)),
            x.size(-1),
            -1 if inverse else 1,
            num_warps=1,
        )
        return x
    t = x[..., -64:].reshape(len(x), -1, 32, 2).float()
    a, b = t.unbind(-1)
    c, s = cs[:, None].unbind(-1)
    if inverse:
        s = -s
    x[..., -64:].copy_(
        torch.stack((a * c - b * s, b * c + a * s), -1).reshape_as(x[..., -64:])
    )
    return x


@triton.jit
def _prob(
    Scores,
    Sink,
    Position,
    Out,
    R: tl.constexpr,
    Width: tl.constexpr,
    Block: tl.constexpr,
):
    row = tl.program_id(0)
    p = tl.load(Position).to(tl.int32) + 1
    i = tl.arange(0, Block)
    valid = i < tl.minimum(p, 128)
    if R > 0:
        valid = valid | ((i >= 128) & (i < 128 + p // R))
    val = (
        tl.load(Scores + row * Width + i, valid & (i < Width), -float("inf")).to(
            tl.float32
        )
        * 0.04419417382415922
    )
    sink = tl.load(Sink + row % 8)
    high = tl.maximum(sink, tl.max(val, 0))
    u = tl.exp(val - high)
    tl.store(Out + row * Width + i, u / (tl.sum(u, 0) + tl.exp(sink - high)), i < Width)


def direct_attention(q, kv, pos, sink, r):
    logits = torch.bmm(q, kv.transpose(1, 2))
    probs = torch.empty_like(logits)
    n = kv.size(1)
    _prob[(len(q) * 8,)](logits, sink, pos, probs, r, n, triton.next_power_of_2(n))
    return torch.bmm(probs, kv)


class Cache:
    def __init__(self, ratio, batch, slack=0):
        self.slack = slack
        self.window = 128 + slack
        self.r = ratio
        self.short = False
        self.index_stream = None
        self.stride = self.window + ((8192 + slack) // ratio if ratio else 0)
        self.kv = torch.zeros(
            batch, self.stride, 512, device="cuda", dtype=torch.bfloat16
        )
        # Single-token decode consumes compressor projections only when a
        # full group closes. Retain inputs until then. Speculative decode
        # keeps its separate causal rollback state.
        self.staged = None
        self.deferred = False
        self.closing = False
        if ratio and not slack:
            self.staged = self.kv.new_empty((batch, ratio, 4096))
        self.state = {}
        if ratio:
            for d in [512, 128] if ratio == 4 else [512]:
                span = 8 if ratio == 4 else ratio
                self.state[d] = torch.zeros(
                    batch,
                    span + slack,
                    2 * d * (2 if ratio == 4 else 1),
                    device="cuda",
                    dtype=torch.float32,
                )
        if ratio == 4:
            self.keys = torch.zeros(
                batch, 2048 + slack // 4, 128, device="cuda", dtype=torch.bfloat16
            )

    def compress(self, x, w, table, pos, d, prefill, offset, b, s):
        r = self.r
        weight, ape, gamma = w
        state = self.state[d][offset : offset + b]
        buf = (self.keys if d == 128 else self.kv[:, self.window :])[
            offset : offset + b
        ]
        span = state.size(1)
        if not prefill:
            if not self.deferred:
                store_group(x, weight, state, pos, ape, gamma, table, buf, r, d)
            elif self.closing:
                projected = F.linear(self.staged[:b].view(b * r, 4096), weight)
                width = projected.size(1)
                _write_group[(b * r,)](projected, state, pos, r, width, span)
                out = x.new_empty((b, d))
                block = 16 if r == 128 else 64
                _pool[(b, d // block)](
                    state, ape, pos, out, d, r, span, width // 2, block
                )
                _store_compact[(b,)](out, gamma, table, pos, buf, buf.stride(0), d, r)
            return None
        raw = F.linear(x, weight).float().view(b, s, -1)
        state.zero_()
        n = min(s, span)
        state.index_copy_(1, pos[-n:] % span, raw[:, -n:])
        length = s // r
        if not length:
            return buf[:, :0]
        v, g = raw[:, : length * r].reshape(b, length, r, -1).chunk(2, -1)
        g = g + ape
        if r == 4:

            def overlap(t, pad):
                old = F.pad(t[:, :-1, :, :d], (0, 0, 0, 0, 1, 0), value=pad)
                return torch.cat((old, t[:, :, :, d:]), 2)

            v, g = overlap(v, 0), overlap(g, -torch.inf)
        starts = pos[: length * r : r]
        reduced = (v * g.softmax(2)).sum(2).to(x.dtype)
        packed = norm(reduced.view(-1, d), gamma).view(b, -1, d)
        rotate(packed.transpose(0, 1), table.index_select(0, starts))
        buf[:, :length].copy_(packed)
        return packed

    def select(self, x, qr, w, cs, pos, offset, b, s, limit):
        keys = self.keys[offset : offset + b, :limit]
        q = rotate(linear(qr, w["iq"]).view(-1, 64, 128), cs)
        weights = F.linear(x, w["iw"]).view(b, s, 64, 1)
        if s == 1 and limit == 2048:
            return rank_keys(q, keys, weights, pos, b, 1).view(b, 1, 512)
        selected = []
        for j in range(0, s, 128):
            part = q.view(b, s, 64, 128)[:, j : j + 128]
            logits = torch.bmm(part.flatten(1, 2), keys.transpose(1, 2)).view(
                b, -1, 64, limit
            )
            score = logits.new_empty((b, part.size(1), limit), dtype=torch.float32)
            _head_reduce[(b * part.size(1), triton.cdiv(limit, 32))](
                logits, weights[:, j : j + 128].contiguous(), score, limit, 32
            )
            lengths = ((pos[j : j + 128] + 1) // 4).int().repeat(b)
            if s == 1:
                rows = score.view(b, limit)
                chosen = rows.new_empty((b, 512), dtype=torch.int32)
                torch.ops._C.top_k_per_row_decode(
                    rows, 1, lengths, chosen, b, limit, 1, 512
                )
                return chosen[:, None]
            else:
                rows = score.view(-1, limit)
                chosen = rows.new_empty((len(rows), 512), dtype=torch.int32)
                torch.ops._C.top_k_per_row_prefill(
                    rows,
                    torch.zeros_like(lengths),
                    lengths,
                    chosen,
                    len(rows),
                    limit,
                    1,
                    512,
                )
                selected.append(chosen.view(b, -1, 512))
        return torch.cat(selected, 1)

    def prefill_indices(self, x, qr, w, cs, pos, offset, b, s, limit):
        # C4 covers every valid group through token 2047. Only score the suffix.
        prefix = 2048
        all_keys = torch.arange(512, device=x.device, dtype=torch.int32)
        head = all_keys.expand(b, prefix, 512)
        width = s - prefix
        world = dist.get_world_size() if dist.is_initialized() else 1
        if width % world or width < world * 128:
            world = 1
        chunk = width // world
        start = prefix + (dist.get_rank() if world > 1 else 0) * chunk

        def local(t):
            return (
                t.view(b, s, -1)[:, start : start + chunk]
                .reshape(b * chunk, -1)
                .contiguous()
            )

        # Keep keys replicated. Only query projection, scores and selection are partitioned.
        local_cs = (
            cs.view(b, s, 32, 2)[:, start : start + chunk]
            .reshape(b * chunk, 32, 2)
            .contiguous()
        )
        tail = self.select(
            local(x),
            local(qr),
            w,
            local_cs,
            pos[start : start + chunk],
            offset,
            b,
            chunk,
            limit,
        )
        if world > 1:
            rows = tail.transpose(0, 1).contiguous()
            result = rows.new_empty((width, b, 512))
            dist.all_gather_into_tensor(result, rows)
            tail = result.transpose(0, 1)
        return torch.cat((head, tail), dim=1)

    def forward(self, x, w, table, pos, prefill, offset, b, s, cs=None):
        kv = self.kv[offset : offset + b]
        if self.staged is not None:
            if prefill:
                n = s % self.r
                if n:
                    self.staged[offset : offset + b, :n].copy_(x.view(b, s, -1)[:, -n:])
            elif self.deferred:
                _stage[(b, 8)](x.contiguous(), self.staged, pos, self.r)
        if not prefill and self.slack:
            from .verify import block_attention

            return block_attention(self, x, w, table, pos, b, s, cs)
        if cs is None:
            cs = table.index_select(0, pos).repeat(b, 1, 1)
        if prefill:
            a, k = linear(x, w["qkv"]).split([1024, 512], 1)
            qr = norm(a, w["qn"])
        else:
            qr = project_qkv(x, w, cs, pos, kv, 128, 1, True)
        # On TP8 the extra stream synchronization dominates small batches.
        # At 16 requests there is enough work to overlap the index lookup.
        parallel = (
            not prefill
            and b >= 16
            and self.r == 4
            and not self.short
            and self.index_stream is not None
        )
        if parallel:
            current = torch.cuda.current_stream()
            self.index_stream.wait_stream(current)
            with torch.cuda.stream(self.index_stream):
                self.compress(x, w["index"], table, pos, 128, False, offset, b, s)
                picks = self.select(x, qr, w, cs, pos, offset, b, s, 2048)[:, 0]
        if not prefill:
            q = project_heads(qr, w, cs)
            if self.r:
                self.compress(x, w["compress"], table, pos, 512, False, offset, b, s)
            if self.r == 4 and not self.short:
                if parallel:
                    current.wait_stream(self.index_stream)
                else:
                    self.compress(x, w["index"], table, pos, 128, False, offset, b, s)
                    picks = self.select(x, qr, w, cs, pos, offset, b, s, 2048)[:, 0]
                values = gather_keys(kv, picks, pos)
            else:
                values = kv[:, :640]
            y = direct_attention(q, values, pos, w["sink"], self.r)
            out = linear(rotate(y, cs, True).view(-1, 4096), w["oa"])
            return linear(out, w["ob"])
        q = rotate(norm(linear(qr, w["qb"]).view(-1, 512)).view(-1, 8, 512), cs)
        k = rotate(norm(k, w["kn"]), cs).view(b, s, 512)
        n = min(128, s)
        kv.index_copy_(1, pos[-n:] % self.window, k[:, -n:])
        picks = None
        memory = k
        if self.r:
            compressed = self.compress(
                x, w["compress"], table, pos, 512, True, offset, b, s
            )
            limit = s // self.r
            if limit:
                memory = torch.cat((k, compressed), 1)
            if self.r == 4 and not self.short:
                self.compress(x, w["index"], table, pos, 128, True, offset, b, s)
                if limit > 512:
                    picks = self.prefill_indices(
                        x, qr, w, cs, pos, offset, b, s, limit
                    ).contiguous()
        width = 128 + 128 * triton.cdiv(min(512, memory.size(1) - s), 128)
        indices = torch.empty((b * s, 1, width), dtype=torch.int32, device=x.device)
        lengths = torch.empty(b * s, dtype=torch.int32, device=x.device)
        _prefill_rows[(b * s,)](
            picks,
            indices,
            lengths,
            s,
            memory.size(1),
            self.r,
            width,
            triton.next_power_of_2(width),
        )
        y = flash_mla_sparse_fwd(
            q, memory.reshape(-1, 1, 512), indices, 512**-0.5, w["sink"], lengths
        )[0]
        out = linear(rotate(y, cs, True).view(-1, 4096), w["oa"])
        return linear(out, w["ob"])


@triton.jit
def _head_reduce(Logits, Weight, Out, Limit: tl.constexpr, Block: tl.constexpr):
    row = tl.program_id(0)
    j = tl.program_id(1) * Block + tl.arange(0, Block)
    h = tl.arange(0, 64)
    raw = tl.load(
        Logits + (row * 64 + h[:, None]) * Limit + j[None, :], j[None, :] < Limit, 0.0
    )
    coeff = tl.load(Weight + row * 64 + h)
    val = (tl.maximum(raw, 0.0) * coeff[:, None]).to(tl.bfloat16)
    tl.store(Out + row * Limit + j, tl.sum(val.to(tl.float32), 0), j < Limit)


@triton.jit
def _gather_kv(KV, Picks, Gathered, Position, Stride: tl.constexpr):
    b = tl.program_id(0)
    i = tl.program_id(1)
    j = tl.arange(0, 512)
    slot = i
    if i >= 128:
        n = (tl.load(Position).to(tl.int32) + 1) // 4
        key = tl.load(Picks + b * 512 + i - 128)
        slot = tl.where(n < 512, i, 128 + key)
    t = tl.load(KV + b * Stride + slot * 512 + j)
    tl.store(Gathered + (b * 640 + i) * 512 + j, t)


def gather_keys(kv, picks, pos):
    out = kv.new_empty((len(kv), 640, 512))
    _gather_kv[(len(kv), 640)](kv, picks, out, pos, kv.stride(0))
    return out


@triton.jit
def _qkv_store(
    X,
    Qn,
    Kn,
    CS,
    Pos,
    Q,
    KV,
    Stride: tl.constexpr,
    Window: tl.constexpr,
    S: tl.constexpr,
    Shared: tl.constexpr,
    Round: tl.constexpr,
):
    row = tl.program_id(0)
    j = tl.arange(0, 1024)
    q = tl.load(X + row * 1536 + j).to(tl.float32)
    q = q * tl.rsqrt(tl.sum(q * q, 0) / 1024 + 1e-6)
    if Round:
        q = q.to(tl.bfloat16).to(tl.float32)
    tl.store(Q + row * 1024 + j, q * tl.load(Qn + j))
    t = tl.arange(0, 256)
    k = X + row * 1536 + 1024
    a = tl.load(k + t * 2).to(tl.float32)
    d = tl.load(k + t * 2 + 1).to(tl.float32)
    inv = tl.rsqrt(tl.sum(a * a + d * d, 0) / 512 + 1e-6)
    a = a * inv
    d = d * inv
    if Round:
        a = a.to(tl.bfloat16).to(tl.float32)
        d = d.to(tl.bfloat16).to(tl.float32)
    a = (a * tl.load(Kn + 2 * t)).to(tl.bfloat16).to(tl.float32)
    d = (d * tl.load(Kn + 2 * t + 1)).to(tl.bfloat16).to(tl.float32)
    c = tl.load(CS + row * 64 + (t % 32) * 2)
    sn = tl.load(CS + row * 64 + (t % 32) * 2 + 1)
    if Shared:
        pos = tl.load(Pos)
    else:
        pos = tl.load(Pos + row)
    target = KV + (row // S) * Stride + (pos % Window) * 512 + t * 2
    tl.store(target, tl.where(t < 224, a, a * c - d * sn))
    tl.store(target + 1, tl.where(t < 224, d, d * c + a * sn))


@triton.jit
def _q_norm_rotate(X, CS):
    i = tl.program_id(0)
    t = tl.arange(0, 256)
    a = tl.load(X + i * 512 + 2 * t).to(tl.float32)
    d = tl.load(X + i * 512 + 2 * t + 1).to(tl.float32)
    inv = tl.rsqrt(tl.sum(a * a + d * d, 0) / 512 + 1e-6)
    a = (a * inv).to(tl.bfloat16).to(tl.float32)
    d = (d * inv).to(tl.bfloat16).to(tl.float32)
    c = tl.load(CS + i // 8 * 64 + (t % 32) * 2)
    sn = tl.load(CS + i // 8 * 64 + (t % 32) * 2 + 1)
    tl.store(X + i * 512 + 2 * t, tl.where(t < 224, a, a * c - d * sn))
    tl.store(X + i * 512 + 2 * t + 1, tl.where(t < 224, d, d * c + a * sn))


def project_qkv(x, w, cs, pos, kv, window, s, shared, rounding=False):
    qkv = linear(x, w["qkv"])
    qr = x.new_empty((len(x), 1024))
    _qkv_store[(len(x),)](
        qkv,
        w["qn"],
        w["kn"],
        cs,
        pos,
        qr,
        kv,
        kv.stride(0),
        window,
        s,
        shared,
        rounding,
        num_warps=2,
    )
    return qr


def project_heads(qr, w, cs):
    q = linear(qr, w["qb"]).view(-1, 8, 512)
    _q_norm_rotate[(len(q) * 8,)](q, cs, num_warps=1)
    return q


@triton.jit
def _index_score(
    Query, Keys, Weights, Out, Stride: tl.constexpr, S: tl.constexpr, BK: tl.constexpr
):
    row = tl.program_id(0)
    j = tl.program_id(1) * BK + tl.arange(0, BK)
    h = tl.arange(0, 64)
    d = tl.arange(0, 128)
    q = tl.load(Query + (row * 64 + h[:, None]) * 128 + d[None, :])
    k = tl.load(Keys + (row // S) * Stride + j[:, None] * 128 + d[None, :])
    a = tl.dot(q, tl.trans(k)).to(tl.bfloat16).to(tl.float32)
    w = tl.load(Weights + row * 64 + h).to(tl.float32)
    v = (tl.maximum(a, 0.0) * w[:, None]).to(tl.bfloat16)
    tl.store(Out + row * 2048 + j, tl.sum(v.to(tl.float32), 0))


def index_score(q, keys, weight, s, bk=128, nw=4):
    rows = q.new_empty((len(q), 2048), dtype=torch.float32)
    _index_score[(len(q), 2048 // bk)](
        q, keys, weight, rows, keys.stride(0), s, bk, num_warps=nw
    )
    return rows


def rank_keys(q, keys, weight, pos, b, s):
    rows = index_score(q, keys, weight, s)
    from .ops import select_keys

    chosen = select_keys(rows, pos)
    if chosen is not None:
        return chosen
    lens = ((pos + 1) // 4).int().clamp_max_(2048)
    if len(lens) == 1:
        lens = lens.expand(b).contiguous()
    # The vendor row kernel serializes small decode batches. Mask future
    # compressor slots on device, then select without paying for sorted order.
    valid = torch.arange(2048, device=rows.device) < lens[:, None]
    return rows.masked_fill_(~valid, -torch.inf).topk(512, sorted=False).indices.int()


@triton.jit
def _stage(X, Stage, Pos, R: tl.constexpr):
    b = tl.program_id(0)
    col = tl.program_id(1) * 512 + tl.arange(0, 512)
    t = tl.load(Pos).to(tl.int32) % R
    tl.store(Stage + (b * R + t) * 4096 + col, tl.load(X + b * 4096 + col))


@triton.jit
def _write_group(
    X, State, Pos, R: tl.constexpr, Width: tl.constexpr, Span: tl.constexpr
):
    row = tl.program_id(0)
    col = tl.arange(0, Width)
    start = (tl.load(Pos).to(tl.int32) + 1 - R) % Span
    dest = (row // R) * Span + start + row % R
    tl.store(State + dest * Width + col, tl.load(X + row * Width + col))


@triton.jit
def _prefill_rows(
    Picks,
    Indices,
    Lengths,
    S,
    Stride,
    R: tl.constexpr,
    Width: tl.constexpr,
    Block: tl.constexpr,
):
    # Pack the causal compressed prefix and local window in one write.
    # Entries outside the valid range are never consumed by FlashMLA.
    row = tl.program_id(0)
    p = row % S
    j = tl.arange(0, Block)
    base = (row // S) * Stride
    n = 0
    if R > 0:
        n = tl.minimum((p + 1) // R, 512)
    group = n - 1 - j
    if Picks is not None:
        top = tl.load(Picks + row * 512 + j, (j < n) & (p >= 2048), 0)
        group = tl.where(p >= 2048, top, group)
    length = n + tl.minimum(128, p + 1)
    key = tl.where(j < n, S + group, p + n - j)
    tl.store(Indices + row * Width + j, tl.where(j < length, base + key, -1), j < Width)
    tl.store(Lengths + row, length)
