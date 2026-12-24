"""Metric-4 baseline (2026-10-14): VideoNSA's NSA part built from the PLATFORM'S DEFAULT OPERATORS on MLU
("form A" of reports/VIDEONSA_METRIC04_SURVEY_20261014.md): no NSA-specific kernel is written.

Same semantics as nsa_semantics.nsa_padded (see that file for the author's file:line), executed as
  gates            torch linear / gelu / sigmoid (bf16, as the author's module runs in the model dtype)
  mean pooling     torch reshape + sum (fp32 accumulate, cast back to bf16 like fla mean_pooling)
  compression      CMP_IMPL "tmo" (default): torch_mlu_ops.single_query_cached_kv_attn, one row per query token,
                   the compressed K/V as a page-size-1 cache, row t's block table = blocks t//64 .. C-1 (the author's
                   "c >= t // 64" mask), return_lse; "torch": chunked einsum + masked softmax
  index path       importance = sum over the 16-head group of exp(scale*q.k_cmp - lse) (fp32 torch matmul, chunked),
                   current block 1.0 per head; top-32 by TOPK_IMPL "bitonic" (default: the author's kernel network,
                   nsa_semantics.bitonic_topk, so ties fall the same way) or "torch" (torch.topk; same sets on rows
                   without ties) or "torch2" (torch.topk after importance_torch2, fewer passes); then per KV head a block table with the current block last, and per-row lengths
  selection        torch_mlu_ops.single_query_cached_kv_attn, one call per KV head (4), one row per query token,
                   the (vision-only) K/V of this prefill laid out as 64-token pages (page = NSA block), 16 query heads
                   per call, context = 64*(n-1) + (t%64 + 1) when the current block is selected, else 64*n
  sliding window   torch_mlu_ops.flash_attention(causal, window_size_left=255), 64 query heads over 4 KV heads
  combine          torch (fp32), heads averaged 0.5*(o64[:28] + o64[28:56]) as the author does
Every step can be timed with MLU events (timers dict); nsa_vendor_parts() returns intermediates for testing.
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F

import nsa_semantics as S

CMP_IMPL = os.environ.get("VIDEONSA_CMP_IMPL", "tmo")
TOPK_IMPL = os.environ.get("VIDEONSA_TOPK_IMPL", "bitonic")
WIN_IMPL = os.environ.get("VIDEONSA_WIN_IMPL", "tmo_fa")
# Index step (added 2026-10-14 for the metric-4 candidate): "" = the baseline (select_blocks_dev with TOPK_IMPL,
# then block_tables); "infiniops" = the project operator infini.ops.nsa_select_block_tables (TAG site given by
# VIDEONSA_IOPS_SITE), which writes the tables and lengths directly; calls outside its family (more than 1024
# compressed blocks) take the baseline path and are counted in INDEX_FALLBACKS.
INDEX_IMPL = os.environ.get("VIDEONSA_INDEX_IMPL", "")
INDEX_FALLBACKS = [0]
_IOPS = []


def _iops():
    if not _IOPS:
        import sys
        site = os.environ.get("VIDEONSA_IOPS_SITE", "")
        if site and site not in sys.path:
            sys.path.insert(0, site)
        import infini.ops as m
        _IOPS.append(m)
    return _IOPS[0]


def index_tables_iops(q64, kc, lse, scale):
    t = q64.shape[0]
    tables = torch.empty(S.NKV, t, S.SEL, dtype=torch.int32, device=q64.device)
    ctx = torch.empty(S.NKV, t, dtype=torch.int32, device=q64.device)
    _iops().nsa_select_block_tables(q64.contiguous(), kc.contiguous(), lse.contiguous(), float(scale), tables, ctx,
                                    stream=torch.mlu.current_stream().mlu_stream, implementation_index=0)
    return tables, ctx


class _Timer:
    def __init__(self, timers, name):
        self.timers, self.name = timers, name

    def __enter__(self):
        if self.timers is not None:
            self.s = torch.mlu.Event(enable_timing=True)
            self.e = torch.mlu.Event(enable_timing=True)
            self.s.record()
        return self

    def __exit__(self, *a):
        if self.timers is not None:
            self.e.record()
            self.timers.setdefault(self.name, []).append((self.s, self.e))


def _tmo():
    if "infinicore" in __import__("sys").modules:
        from infinicore import mlu_ops as tmo
    else:
        import torch_mlu_ops as tmo
    return tmo


def gates_bf16(h, w1, b1, w2, b2, is_vis):
    t = h.shape[0]
    g = F.linear(F.gelu(F.linear(h, w1, b1)), w2, b2).view(t, S.NH, 3) / S.GATE_T
    g = g * is_vis.to(g.dtype)[:, None, None]
    g = torch.sigmoid(g)
    return g[..., 0], g[..., 1], g[..., 2]


def mean_pool_bf16(x, bs=S.BLOCK):
    return S.mean_pool(x.float(), bs).to(x.dtype)


def compression_tmo(q64, kc, vc, scale, bs=S.BLOCK):
    tmo = _tmo()
    t = q64.shape[0]
    c = kc.shape[0]
    dev = q64.device
    cur = torch.arange(t, device=dev, dtype=torch.int32) // bs
    table = (cur[:, None] + torch.arange(c, device=dev, dtype=torch.int32)[None, :]).clamp(max=c - 1).contiguous()
    ctx = (c - cur).to(torch.int32).contiguous()
    out = torch.empty(t, 1, q64.shape[1], q64.shape[2], dtype=q64.dtype, device=dev)
    res = tmo.single_query_cached_kv_attn(q64.view(t, 1, q64.shape[1], q64.shape[2]).contiguous(),
                                          kc.unsqueeze(2).contiguous(), vc.unsqueeze(2).contiguous(), out, table, ctx,
                                          None, None, None, c, -1, -1, scale, return_lse=True,
                                          out_dtype=q64.dtype, compute_dtype=torch.float)
    lse = res[1] if isinstance(res, tuple) else None
    return out.view(t, q64.shape[1], q64.shape[2]), lse.reshape(t, q64.shape[1]).float()


def compression_torch(q64, kc, vc, scale, bs=S.BLOCK, rows=4096):
    t = q64.shape[0]
    outs, lses = [], []
    for r0 in range(0, t, rows):
        r1 = min(t, r0 + rows)
        qq = q64[r0:r1].float()
        hq, c = q64.shape[1], kc.shape[0]
        g = hq // kc.shape[1]
        s = torch.einsum("thd,chd->thc", qq, kc.float().repeat_interleave(g, 1)) * scale
        cur = torch.arange(r0, r1, device=q64.device) // bs
        allowed = torch.arange(c, device=q64.device)[None, :] >= cur[:, None]
        s = s.masked_fill(~allowed[:, None, :], float("-inf"))
        lse = torch.logsumexp(s, -1)
        o = torch.einsum("thc,chd->thd", torch.exp(s - lse[..., None]), vc.float().repeat_interleave(g, 1))
        outs.append(o.to(q64.dtype))
        lses.append(lse)
    return torch.cat(outs), torch.cat(lses)


def importance_torch2(q64c, kc, lse_c, scale, bs=S.BLOCK, t0=0):
    """Same values as nsa_semantics.topk_scores, organised for fewer passes (added 2026-10-14 for the baseline's
    "fastest per shape" choice): one fp32 bmm per KV head without expanding K to 64 heads, in-place mask / scale /
    subtract / exp, sum over the 16 heads, the current block set to 16 (= 16 x 1.0)."""
    r, hq, d = q64c.shape
    c, hk, _ = kc.shape
    g = hq // hk
    dev = q64c.device
    qg = q64c.view(r, hk, g, d).permute(1, 0, 2, 3).reshape(hk, r * g, d).float()
    s = torch.bmm(qg, kc.permute(1, 2, 0).float()).view(hk, r, g, c)
    cur = (t0 + torch.arange(r, device=dev)) // bs
    blk = torch.arange(c, device=dev)
    past = blk[None, :] < cur[:, None]
    s.mul_(scale).sub_(lse_c.view(r, hk, g).permute(1, 0, 2).unsqueeze(-1))
    s.masked_fill_(~past[None, :, None, :], float("-inf")).exp_()
    imp = s.sum(2)
    imp.masked_fill_((blk[None, :] == cur[:, None])[None], float(g))
    ids = torch.where(blk[None, :] <= cur[:, None], blk[None, :] + 1, torch.zeros_like(blk[None, :]))
    return imp.permute(1, 0, 2), ids.to(torch.int32)[:, None, :].expand(r, hk, c)


def select_blocks_dev(q64, kc, lse, scale, bs=S.BLOCK, sel=S.SEL, rows=2048, impl=None):
    impl = impl or TOPK_IMPL
    t = q64.shape[0]
    hk = kc.shape[1]
    out = torch.empty(t, hk, sel, dtype=torch.long, device=q64.device)
    for r0 in range(0, t, rows):
        r1 = min(t, r0 + rows)
        if impl == "torch2":
            imp, ids = importance_torch2(q64[r0:r1], kc, lse[r0:r1], scale, bs, t0=r0)
        else:
            imp, ids = S.topk_scores(q64[r0:r1].float(), kc.float(), lse[r0:r1], scale, bs, t0=r0)
        c = imp.shape[-1]
        if impl == "bitonic":
            cur = (torch.arange(r0, r1, device=q64.device) // bs).repeat_interleave(hk)
            o = S.bitonic_topk(imp.reshape(-1, c), ids.reshape(-1, c), cur, sel).view(r1 - r0, hk, sel)
        else:
            kk = min(sel, c)
            v_, i_ = torch.topk(imp, kk, dim=-1)
            valid = torch.gather(ids, -1, i_) > 0
            o = torch.where(valid, i_, torch.full_like(i_, -1))
            if kk < sel:
                o = torch.cat([o, torch.full((r1 - r0, hk, sel - kk), -1, dtype=o.dtype, device=o.device)], -1)
        out[r0:r1] = o
    return out


def block_tables(sel_ids, bs=S.BLOCK):
    """[T, NKV, S] ids (-1 = none) -> tables [NKV, T, S] int32 (current block last), ctx [NKV, T] int32."""
    t, hk, s_ = sel_ids.shape
    cur = (torch.arange(t, device=sel_ids.device) // bs)[:, None, None]
    valid = sel_ids >= 0
    is_cur = sel_ids == cur
    key = torch.where(~valid, 2, torch.where(is_cur, 1, 0))
    order = torch.sort(key, dim=-1, stable=True).indices
    ordered = torch.gather(sel_ids, -1, order).clamp(min=0)
    nvalid = valid.sum(-1)
    cur_sel = is_cur.any(-1)
    tpos = torch.arange(t, device=sel_ids.device)[:, None]
    ctx = bs * (nvalid - cur_sel.long()) + torch.where(cur_sel, tpos % bs + 1, torch.zeros_like(tpos))
    return ordered.permute(1, 0, 2).to(torch.int32).contiguous(), ctx.permute(1, 0).to(torch.int32).contiguous()


def selection_tmo(q64, k, v, tables, ctx, scale, bs=S.BLOCK):
    tmo = _tmo()
    t, hq, d = q64.shape
    hk = k.shape[1]
    g = hq // hk
    c = (t + bs - 1) // bs
    pad = c * bs - t
    kp = F.pad(k, (0, 0, 0, 0, 0, pad)) if pad else k
    vp = F.pad(v, (0, 0, 0, 0, 0, pad)) if pad else v
    out = torch.empty(t, hq, d, dtype=q64.dtype, device=q64.device)
    maxctx = int(tables.shape[-1]) * bs
    for gi in range(hk):
        kc_ = kp[:, gi].reshape(c, bs, d).unsqueeze(1).contiguous()          # [C, 1, bs, D]
        vc_ = vp[:, gi].reshape(c, bs, d).unsqueeze(1).contiguous()
        qg = q64[:, gi * g:(gi + 1) * g].reshape(t, 1, g, d).contiguous()
        og = torch.empty(t, 1, g, d, dtype=q64.dtype, device=q64.device)
        tmo.single_query_cached_kv_attn(qg, kc_, vc_, og, tables[gi], ctx[gi], None, None, None, maxctx, -1, -1,
                                        scale, out_dtype=q64.dtype, compute_dtype=torch.float)
        out[:, gi * g:(gi + 1) * g] = og.view(t, g, d)
    return out


SELECTION_COUNTS = {'batched_calls': 0, 'original_calls': 0}

def selection_tmo_batched(q64, k, v, tables, ctx, scale, bs=S.BLOCK):
    """Same FP32-compute vendor operator; merge KV-head groups into its batch axis.

    Each head owns a disjoint C-page range. Both table offsets and KV pages
    use that same ordering. Current-block lengths, query order within each
    group, scale and precision are unchanged. No buffer/stream caching.
    """
    t, hq, d = q64.shape
    hk = k.shape[1]
    g = hq // hk
    c = (t + bs - 1) // bs
    pad = c * bs - t
    kp = F.pad(k, (0, 0, 0, 0, 0, pad)) if pad else k
    vp = F.pad(v, (0, 0, 0, 0, 0, pad)) if pad else v
    kc = kp.permute(1, 0, 2).contiguous().view(hk * c, 1, bs, d)
    vc = vp.permute(1, 0, 2).contiguous().view(hk * c, 1, bs, d)
    qg = q64.reshape(t, hk, g, d).permute(1, 0, 2, 3).contiguous().view(hk * t, 1, g, d)
    offsets = torch.arange(hk, dtype=torch.int32, device=q64.device)[:, None, None] * c
    bt = (tables + offsets).contiguous().view(hk * t, tables.shape[-1])
    lengths = ctx.contiguous().view(hk * t)
    og = torch.empty_like(qg)
    _tmo().single_query_cached_kv_attn(qg, kc, vc, og, bt, lengths,
        None, None, None, int(tables.shape[-1]) * bs, -1, -1, scale,
        out_dtype=q64.dtype, compute_dtype=torch.float)
    SELECTION_COUNTS['batched_calls'] += 1
    return og.view(hk, t, g, d).permute(1, 0, 2, 3).contiguous().view(t, hq, d)


def selection_dispatch(q64, k, v, tables, ctx, scale):
    # Longer contexts retain the unchanged stage-one path. This bounded
    # candidate covers 4K and the existing short synthetic-video model tests.
    if INDEX_IMPL == 'infiniops' and q64.shape[0] <= 8192:
        return selection_tmo_batched(q64, k, v, tables, ctx, scale)
    SELECTION_COUNTS['original_calls'] += 1
    return selection_tmo(q64, k, v, tables, ctx, scale)


def window_tmo_fa(q64, k, v, scale, w=S.WINDOW):
    tmo = _tmo()
    t = q64.shape[0]
    cu = torch.tensor([0, t], dtype=torch.int32, device=q64.device)
    out = torch.empty_like(q64)
    tmo.flash_attention(q64.contiguous(), k.contiguous(), v.contiguous(), out, cu, cu, None, None, t, t, scale, True,
                        window_size_left=w - 1, window_size_right=-1, compute_dtype=torch.float,
                        out_dtype=q64.dtype)
    return out


def nsa_vendor_parts(q, k, v, h, is_vis, gw, scale, timers=None, sel_override=None):
    """q [T, NH, D] bf16 (after M-RoPE, NOT yet vision-masked), k/v [T, NKV, D], h [T, hidden], is_vis [T] bool,
    gw = (w1, b1, w2, b2) -> (nsa [T, NH, D] bf16, parts)."""
    tm = lambda n: _Timer(timers, n)  # noqa: E731
    with tm("gates"):
        g_cmp, g_slc, g_swa = gates_bf16(h, *gw, is_vis)
        m = is_vis.to(q.dtype)[:, None, None]
        qv, kv_, vv = q * m, k * m, v * m
        q64 = S.pad64(qv)
    with tm("pool"):
        kc, vc = mean_pool_bf16(kv_), mean_pool_bf16(vv)
    with tm("cmp_attn"):
        o_cmp, lse = (compression_tmo if CMP_IMPL == "tmo" else compression_torch)(q64, kc, vc, scale)
    use_iops = INDEX_IMPL == "infiniops" and sel_override is None and kc.shape[0] <= 1024
    if INDEX_IMPL == "infiniops" and not use_iops:
        INDEX_FALLBACKS[0] += 1
    if use_iops:
        with tm("importance_topk"):
            tables, ctx = index_tables_iops(q64, kc, lse, scale)
        with tm("block_table"):
            sel = None
    else:
        with tm("importance_topk"):
            sel = select_blocks_dev(q64, kc, lse, scale) if sel_override is None else sel_override
        with tm("block_table"):
            tables, ctx = block_tables(sel)
    with tm("slc_attn"):
        o_slc = selection_dispatch(q64, kv_, vv, tables, ctx, scale)
    with tm("win_attn"):
        o_swd = window_tmo_fa(q64, kv_, vv, scale)
    with tm("combine"):
        if INDEX_IMPL == 'infiniops':
            from nsa_combine import fused_combine
            nsa = fused_combine(o_cmp, o_slc, o_swd, g_cmp, g_slc, g_swa)
        else:
            gc, gs, gw_ = (S.pad64(x).float() for x in (g_cmp, g_slc, g_swa))
            o64 = gc[..., None] * o_cmp.float() + gs[..., None] * o_slc.float() + gw_[..., None] * o_swd.float()
            nsa = (0.5 * (o64[:, :S.NH] + o64[:, S.NH:2 * S.NH])).to(q.dtype)
    return nsa, {"q64": q64, "kc": kc, "vc": vc, "o_cmp": o_cmp, "lse": lse, "sel": sel, "o_slc": o_slc,
                 "o_swd": o_swd, "gates": (g_cmp, g_slc, g_swa), "tables": tables, "ctx": ctx}


def nsa_vendor(q, k, v, h, is_vis, gw, scale, timers=None):
    return nsa_vendor_parts(q, k, v, h, is_vis, gw, scale, timers)[0]
