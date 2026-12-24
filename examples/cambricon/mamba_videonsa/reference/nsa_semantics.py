"""Metric-4 baseline (2026-10-14): VideoNSA's mixed NSA attention -- an independent float32 PyTorch reference.

Written by this project from reading the author's repository (github.com/Espere-1119-Song/VideoNSA, commit
7924369879b3bd9cda4bbddce9e3ef796ab8a157, cloned read-only to _external/VideoNSA; the repository declares no
licence, so NO code is copied here -- only the semantics are re-implemented).  The semantics are those of the
author's EVALUATION path (lmms-eval, attn_implementation=flash_attention_2, scrips/eval.sh), file:line in that
commit:

  attention class   lmms-eval/lmms_eval/models/qwen25_vl/modeling_qwen2_5_vl.py:969-1264  Qwen2_5_VLMixNSA
                    (registered for "flash_attention_2" at :1269; built per decoder layer at :1284)
  defaults          block_size=64 (:976, not in any config); block_counts=32, window_size=256 come from the
                    text config defaults lmms-eval/lmms_eval/models/qwen25_vl/configuration_qwen2_5_vl.py:218-219
                    (the checkpoint's config.json has neither key); gate_temperature=0.3 (:1009)
  token types       :1015-1040  a token is TEXT iff its three M-RoPE position ids are equal (t == h == w),
                    otherwise VISION (so a few video tokens on the t==h==w diagonal count as text)
  dispatch          :1103-1110  no vision token in the call -> plain dense causal attention (this is every decode
                    step and every text-only prompt); all tokens vision -> NSA only (:1226-1264);
                    otherwise :1112-1193  NSA(vision-only q/k/v) + dense(text-only q, full k/v)
  gates             :1121-1127  g = sigmoid(mask_vision * (g_proj_2(gelu(g_proj_1(h))).view(T, 28, 3) / 0.3)),
                    layout [head, branch], branch order (compression, selection, sliding window); text rows get
                    sigmoid(0) = 0.5
  head padding      :1132-1147  q and gates padded to 64 heads as [q(28), q(28), zeros(8)]; the fla kernels then
                    group heads by 64/4 = 16, so padded head h uses KV head h // 16 (NOT the model's h // 7);
                    :1158-1160 output head j = 0.5 * (o[j] + o[28 + j])
  dense part        :1162-1191  q zeroed on vision rows, k/v NOT zeroed, standard causal GQA (h // 7); for a zeroed
                    query row this is the plain mean of v[0..t]
  nsa_func          ms-swift/nsa/nsa.py:17-125
    compression     :47 fla mean_pooling over 64-token blocks (the last, partial block is divided by its own length:
                    lmms-eval/fla/ops/utils/pooling.py:56); nsa.py:56-58 flex-attention mask
                    q_idx <= (kv_idx + 1) * 64 - 1, i.e. query t sees compressed blocks c >= t // 64 (the current
                    block and every LATER one -- the author's comment calls it "bidirectional"; the causal variant
                    is commented out at :60-63); ms-swift/nsa/compression.py: flex_attention(enable_gqa, return_lse)
    selection index :73-81 -> lmms-eval/fla/ops/nsa/parallel.py:39-158 parallel_nsa_kernel_topk with the
                    compression lse: for query t, KV head g: score(c) = sum over the 16 heads of the group of
                    1.0 if c == t // 64, exp(scale*q.k_cmp[c] - lse) if c < t // 64, 0 (and invalid) if c > t // 64;
                    top-32 by the kernel's chunked bitonic network (lmms-eval/fla/ops/nsa/utils.py), ids - 1
    selection attn  :90-92 -> ms-swift/nsa/selection.py:437-452 (two-pass) -> fla ParallelNSAFunction ->
                    lmms-eval/fla/ops/nsa/parallel.py:172-256: attend to the tokens of the selected blocks whose
                    block start is in [0, t], token-causal
    sliding window  :95-99 flash_attn_func(causal=True, window_size=(255, 0)): tokens t-255 .. t
    combine         :100 o = g_cmp*o_cmp + g_slc*o_slc + g_swa*o_swd

Everything here runs in float32 on whatever device the tensors are on; shapes are one sequence (no batch dim).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

BLOCK = 64
SEL = 32
WINDOW = 256
HPAD = 64
GATE_T = 0.3
NH, NKV, HD = 28, 4, 128


def vision_mask(pos3: torch.Tensor) -> torch.Tensor:
    """pos3 [3, T] M-RoPE position ids -> bool [T], True = vision (not all three equal)."""
    return ~((pos3[0] == pos3[1]) & (pos3[1] == pos3[2]))


def gates(h, w1, b1, w2, b2, is_vis):
    """h [T, hidden] (the attention input) -> three [T, NH] gates."""
    t = h.shape[0]
    g = F.linear(F.gelu(F.linear(h, w1, b1)), w2, b2).view(t, NH, 3) / GATE_T
    g = g * is_vis.to(g.dtype)[:, None, None]
    g = torch.sigmoid(g)
    return g[..., 0], g[..., 1], g[..., 2]


def pad64(x: torch.Tensor) -> torch.Tensor:
    """[T, NH, ...] -> [T, 64, ...] = [x, x, zeros(8)]."""
    z = x.new_zeros((x.shape[0], HPAD - 2 * NH) + tuple(x.shape[2:]))
    return torch.cat([x, x, z], 1)


def mean_pool(x: torch.Tensor, bs: int = BLOCK) -> torch.Tensor:
    """[T, H, D] -> [C, H, D]: mean over each bs-token block, the last block over its actual length."""
    t = x.shape[0]
    c = math.ceil(t / bs)
    pad = c * bs - t
    xp = F.pad(x, (0, 0, 0, 0, 0, pad)) if pad else x
    s = xp.reshape(c, bs, *x.shape[1:]).sum(1)
    cnt = torch.full((c,), float(bs), dtype=x.dtype, device=x.device)
    cnt[-1] = float(t - (c - 1) * bs)
    return s / cnt.view(c, *([1] * (x.dim() - 1)))


def compression_attn(q64, kc, vc, scale, bs: int = BLOCK):
    """q64 [T, 64, D]; kc/vc [C, NKV, D] -> (o [T, 64, D], lse [T, 64]) with the 'c >= t // bs' mask."""
    t, hq, _ = q64.shape
    c = kc.shape[0]
    g = hq // kc.shape[1]
    kce = kc.repeat_interleave(g, dim=1)
    vce = vc.repeat_interleave(g, dim=1)
    s = torch.einsum("thd,chd->thc", q64, kce) * scale
    allowed = torch.arange(c, device=q64.device)[None, :] >= (torch.arange(t, device=q64.device) // bs)[:, None]
    s = s.masked_fill(~allowed[:, None, :], float("-inf"))
    lse = torch.logsumexp(s, -1)
    p = torch.exp(s - lse[..., None])
    return torch.einsum("thc,chd->thd", p, vce), lse


def topk_scores(q64, kc, lse, scale, bs: int = BLOCK, t0: int = 0):
    """-> (importance [T, NKV, C] float32, ids [T, NKV, C] int32 = block+1 or 0) as parallel_nsa_kernel_topk.
    t0: absolute position of the first row (for row-chunked callers)."""
    t, hq, _ = q64.shape
    c, hk, _ = kc.shape
    g = hq // hk
    cur = (t0 + torch.arange(t, device=q64.device)) // bs                         # [T]
    blk = torch.arange(c, device=q64.device)
    s = torch.einsum("thd,chd->thc", q64 * scale, kc.repeat_interleave(g, dim=1))  # [T, 64, C]
    past = blk[None, :] < cur[:, None]                                             # [T, C]
    p = torch.where(past[:, None, :], torch.exp(s - lse[..., None]), torch.zeros_like(s))
    p = torch.where((blk[None, :] == cur[:, None])[:, None, :], torch.ones_like(p), p)
    imp = p.view(t, hk, g, c).sum(2)
    ids = torch.where(blk[None, :] <= cur[:, None], blk[None, :] + 1, torch.zeros_like(blk[None, :]))
    return imp.float(), ids.to(torch.int32)[:, None, :].expand(t, hk, c).contiguous()


# ---------------------------------------------------------------- bitonic network (same comparisons as the kernel)
def _cas(x, ids, flip, i: int, n: int):
    r, nn_ = x.shape
    a, b = 2 ** i, 2 ** (n - i - 1)
    y, yi = x.view(r, a, 2, b), ids.view(r, a, 2, b)
    left = y[:, :, 0:1, :].expand(r, a, 2, b).reshape(r, nn_)
    right = y[:, :, 1:2, :].expand(r, a, 2, b).reshape(r, nn_)
    lid = yi[:, :, 0:1, :].expand(r, a, 2, b).reshape(r, nn_)
    rid = yi[:, :, 1:2, :].expand(r, a, 2, b).reshape(r, nn_)
    is_left = ((torch.arange(nn_, device=x.device) // b) % 2 == 0)[None, :]
    cond = (left > right) != flip
    other = torch.where(is_left, right, left)
    other_id = torch.where(is_left, rid, lid)
    return torch.where(cond, other, x), torch.where(cond, other_id, ids)


def _merge(x, ids, stage: int, order, n: int):
    nn_ = x.shape[1]
    if order == 2:
        flip = (((torch.arange(nn_, device=x.device) // (2 ** stage)) % 2) == 1)[None, :]
    else:
        flip = torch.tensor(bool(order), device=x.device)
    for i in range(stage):
        x, ids = _cas(x, ids, flip, i + (n - stage), n)
    return x, ids


def bitonic_topk(imp, ids, cur, sel: int = SEL, bc: int = BLOCK):
    """imp/ids [R, C] (rows = query x KV head), cur [R] current block -> [R, sel] block ids (-1 = none), following
    the kernel's chunk loop (chunks of bc blocks up to the current block, top half kept between chunks)."""
    r, c = imp.shape
    n = int(math.log2(bc))
    nchunks = cur // bc + 1                                                     # [R]
    half = (torch.arange(bc, device=imp.device) < bc // 2)[None, :]
    bi = torch.full((r, bc), -1.0, dtype=torch.float32, device=imp.device)
    oi = torch.zeros((r, bc), dtype=torch.int32, device=imp.device)
    for k in range(int(nchunks.max().item())):
        cols = k * bc + torch.arange(bc, device=imp.device)
        inside = cols < c
        cc = cols.clamp(max=c - 1)
        x = torch.where(inside[None, :], imp[:, cc], torch.zeros(1, dtype=imp.dtype, device=imp.device))
        xi = torch.where(inside[None, :], ids[:, cc], torch.zeros(1, dtype=ids.dtype, device=imp.device))
        for st in range(1, n):
            x, xi = _merge(x, xi, st, 2, n)
        if k == 0:
            x, xi = _merge(x, xi, n, True, n)
        else:
            x, xi = _merge(x, xi, n, False, n)
            x = torch.where(half, bi, x)
            xi = torch.where(half, oi, xi)
            x, xi = _merge(x, xi, n, True, n)
        act = (nchunks > k)[:, None]
        bi = torch.where(act, x, bi)
        oi = torch.where(act, xi, oi)
    return (oi[:, :sel] - 1).long()


def select_blocks(q64, kc, lse, scale, bs: int = BLOCK, sel: int = SEL):
    """-> [T, NKV, sel] selected block ids (-1 = none)."""
    imp, ids = topk_scores(q64, kc, lse, scale, bs)
    t, hk, c = imp.shape
    cur = (torch.arange(t, device=q64.device) // bs).repeat_interleave(hk)
    out = bitonic_topk(imp.reshape(t * hk, c), ids.reshape(t * hk, c), cur, sel)
    return out.view(t, hk, sel)


def selection_attn(q64, k, v, sel_ids, scale, bs: int = BLOCK, rows: int = 64):
    """q64 [T, 64, D]; k/v [T, NKV, D]; sel_ids [T, NKV, S] -> [T, 64, D]."""
    t, hq, d = q64.shape
    hk = k.shape[1]
    g = hq // hk
    s_ = sel_ids.shape[-1]
    out = torch.zeros_like(q64)
    tpos = torch.arange(t, device=q64.device)
    ar = torch.arange(bs, device=q64.device)
    gidx = torch.arange(hk, device=q64.device)[None, :, None]
    for r0 in range(0, t, rows):
        r1 = min(t, r0 + rows)
        sb = sel_ids[r0:r1]                                                     # [R, hk, S]
        tok = sb[..., None] * bs + ar                                           # [R, hk, S, bs]
        valid = (sb[..., None] >= 0) & (sb[..., None] * bs <= tpos[r0:r1, None, None, None]) \
            & (tok <= tpos[r0:r1, None, None, None]) & (tok < t)
        tok = tok.clamp(0, t - 1).reshape(r1 - r0, hk, s_ * bs)
        valid = valid.reshape(r1 - r0, hk, s_ * bs)
        kg, vg = k[tok, gidx], v[tok, gidx]                                     # [R, hk, L, D]
        qg = q64[r0:r1].view(r1 - r0, hk, g, d)
        sc = torch.einsum("rgqd,rgld->rgql", qg, kg) * scale
        sc = sc.masked_fill(~valid[:, :, None, :], float("-inf"))
        p = torch.softmax(sc, -1)
        out[r0:r1] = torch.einsum("rgql,rgld->rgqd", p, vg).reshape(r1 - r0, hq, d)
    return out


def window_attn(q64, k, v, scale, w: int = WINDOW, rows: int = 256):
    """causal sliding window of w tokens (t-w+1 .. t) -> [T, 64, D]."""
    t, hq, d = q64.shape
    hk = k.shape[1]
    g = hq // hk
    out = torch.zeros_like(q64)
    ar = torch.arange(w, device=q64.device)
    for r0 in range(0, t, rows):
        r1 = min(t, r0 + rows)
        tp = torch.arange(r0, r1, device=q64.device)
        idx = tp[:, None] - (w - 1) + ar[None, :]                               # [R, w]
        valid = idx >= 0
        idx = idx.clamp(min=0)
        kg, vg = k[idx], v[idx]                                                 # [R, w, hk, D]
        qg = q64[r0:r1].view(r1 - r0, hk, g, d)
        sc = torch.einsum("rgqd,rlgd->rgql", qg, kg) * scale
        sc = sc.masked_fill(~valid[:, None, None, :], float("-inf"))
        p = torch.softmax(sc, -1)
        out[r0:r1] = torch.einsum("rgql,rlgd->rgqd", p, vg).reshape(r1 - r0, hq, d)
    return out


def dense_causal(q, k, v, scale, rows: int = 256):
    """standard causal GQA attention (head h -> KV head h // (H / Hk)); rows whose q is exactly zero get the plain
    mean of v[0..t] (identical to softmax of zeros), computed by cumulative sum."""
    t, hq, d = q.shape
    hk = k.shape[1]
    g = hq // hk
    out = torch.empty_like(q)
    zero_row = (q == 0).all(-1).all(-1)                                         # [T]
    if zero_row.any():
        cm = torch.cumsum(v, 0) / torch.arange(1, t + 1, device=v.device, dtype=v.dtype)[:, None, None]
        out[zero_row] = cm[zero_row].repeat_interleave(g, dim=1)
    nz = torch.nonzero(~zero_row).flatten()
    ke, ve = k.repeat_interleave(g, dim=1), v.repeat_interleave(g, dim=1)        # [T, hq, D]
    for i0 in range(0, nz.numel(), rows):
        rr = nz[i0:i0 + rows]
        sc = torch.einsum("rhd,thd->rht", q[rr], ke) * scale
        causal = torch.arange(t, device=q.device)[None, :] <= rr[:, None]
        sc = sc.masked_fill(~causal[:, None, :], float("-inf"))
        out[rr] = torch.einsum("rht,thd->rhd", torch.softmax(sc, -1), ve)
    return out


def nsa_padded(q, k, v, g_cmp, g_slc, g_swa, scale, return_parts: bool = False):
    """nsa_func on the 64-head padding: q [T, NH, D] (already vision-only), k/v [T, NKV, D] (vision-only),
    gates [T, NH] -> [T, NH, D] = 0.5 * (o64[:, :NH] + o64[:, NH:2NH])."""
    q64 = pad64(q)
    gc, gs, gw = pad64(g_cmp), pad64(g_slc), pad64(g_swa)
    gc[:, 2 * NH:] = 0
    gs[:, 2 * NH:] = 0
    gw[:, 2 * NH:] = 0
    kc, vc = mean_pool(k), mean_pool(v)
    o_cmp, lse = compression_attn(q64, kc, vc, scale)
    sel = select_blocks(q64, kc, lse, scale)
    o_slc = selection_attn(q64, k, v, sel, scale)
    o_swd = window_attn(q64, k, v, scale)
    o64 = gc[..., None] * o_cmp + gs[..., None] * o_slc + gw[..., None] * o_swd
    out = 0.5 * (o64[:, :NH] + o64[:, NH:2 * NH])
    if return_parts:
        return out, {"q64": q64, "kc": kc, "vc": vc, "o_cmp": o_cmp, "lse": lse, "sel": sel, "o_slc": o_slc,
                     "o_swd": o_swd, "o64": o64}
    return out


def videonsa_attention(q, k, v, h, is_vis, gw, scale=None, return_parts: bool = False):
    """The mixed attention of one sequence (prefill): q [T, NH, D], k/v [T, NKV, D] after M-RoPE, h [T, hidden] the
    attention input, is_vis [T] bool, gw = (w1, b1, w2, b2) -> [T, NH, D] (before o_proj)."""
    if scale is None:
        scale = q.shape[-1] ** -0.5
    if not bool(is_vis.any()):
        out = dense_causal(q, k, v, scale)
        return (out, {"path": "dense"}) if return_parts else out
    m = is_vis.to(q.dtype)
    qv, kv_, vv = q * m[:, None, None], k * m[:, None, None], v * m[:, None, None]
    g_cmp, g_slc, g_swa = gates(h, *gw, is_vis)
    res = nsa_padded(qv, kv_, vv, g_cmp, g_slc, g_swa, scale, return_parts)
    nsa, parts = (res if return_parts else (res, {}))
    if bool(is_vis.all()):
        out = nsa
        parts["path"] = "nsa_only"
    else:
        qt = q * (~is_vis).to(q.dtype)[:, None, None]
        dense = dense_causal(qt, k, v, scale)
        out = nsa + dense
        parts["path"] = "mixed"
        parts["dense"] = dense
    parts["nsa"] = nsa
    parts["gates"] = (g_cmp, g_slc, g_swa)
    return (out, parts) if return_parts else out
