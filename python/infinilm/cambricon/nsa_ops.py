"""Bindings to the bundled VideoNSA BANG kernels. See examples/cambricon/mamba_videonsa."""

import ctypes
from pathlib import Path

import torch
from torch.nn import functional as F

_SO_PATH = (
    Path(__file__).resolve().parents[3]
    / "examples/cambricon/mamba_videonsa/libvideonsa.so"
)
_LIB = ctypes.CDLL(str(_SO_PATH))

_qpack = _LIB.pack_query
_qpack.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2
_qpack.restype = ctypes.c_int

_pack_exact = _LIB.pack_exact
_pack_exact.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3
_pack_exact.restype = ctypes.c_int

_mean_pages = _LIB.mean_pages
_mean_pages.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int]
_mean_pages.restype = ctypes.c_int

_LIB.cambricon_nsa_combine.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 2
_LIB.cambricon_nsa_combine.restype = ctypes.c_int

_GEOMETRY = {}
_STREAM_POOLS = {}


def _masks(device, t0: int, r: int, c: int):
    key = (device, t0, r, c)
    cached = _GEOMETRY.get(key)
    if cached is None:
        cur = (t0 + torch.arange(r, device=device)) // 64
        blk = torch.arange(c, device=device)
        cached = (blk[None, :] > cur[:, None], blk[None, :] == cur[:, None])
        _GEOMETRY[key] = cached
    return cached


def nsa_select_block_tables(
    q, k, lse, scale: float, tables, ctx, stream=None, implementation_index: int = 0
):
    t, h, d = q.shape
    c, hk, _ = k.shape
    assert h == 64 and hk == 4 and d == 128 and c >= 32 and implementation_index == 0
    if stream is None:
        stream = torch.mlu.current_stream(q.device).mlu_stream
    ks = k.permute(1, 2, 0).float()
    rows = 512 if c <= 64 else 2048
    for first in range(0, t, rows):
        n = min(rows, t - first)
        cut = min(c, ((first + n + 1023) // 1024) * 16)
        dest = torch.empty((hk, n, 16, d), device=q.device, dtype=torch.float32)
        if _qpack(stream, q.data_ptr(), dest.data_ptr(), first, n):
            raise RuntimeError("libvideonsa.so pack_query launch failed")
        query = dest.view(hk, n * 16, d)
        work = torch.bmm(query, ks[:, :, :cut]).view(hk, n, 16, cut)
        work.mul_(scale).sub_(
            lse[first : first + n].view(n, hk, 16).permute(1, 0, 2).unsqueeze(-1)
        ).exp_()
        # Omitted columns are strictly in the future. Pad after the FP32 head reduction.
        imp = work.sum(2)
        if cut < c:
            imp = F.pad(imp, (0, c - cut), value=0.0)
        future, current = _masks(q.device, first, n, c)
        imp.masked_fill_(future[None], 0.0).masked_fill_(current[None], 16.0)
        ids = torch.topk(imp.permute(1, 0, 2), 32, dim=-1).indices.contiguous()
        if _pack_exact(
            stream, ids.data_ptr(), tables.data_ptr(), ctx.data_ptr(), first, n, t
        ):
            raise RuntimeError("libvideonsa.so pack_exact launch failed")
    return tables, ctx


def nsa_parallel_selection(q, k, v, table, ctx, scale: float, concurrent: bool = True):
    import torch_mlu_ops as tmo

    t, h, d = q.shape
    hk = k.shape[1]
    g = h // hk
    c = (t + 63) // 64
    pad = c * 64 - t
    kp = F.pad(k, (0, 0, 0, 0, 0, pad)) if pad else k
    vp = F.pad(v, (0, 0, 0, 0, 0, pad)) if pad else v
    kc = kp.permute(1, 0, 2).contiguous().view(hk, c, 1, 64, d)
    vc = vp.permute(1, 0, 2).contiguous().view(hk, c, 1, 64, d)
    qs = q.view(t, hk, g, d).permute(1, 0, 2, 3).contiguous().view(hk, t, 1, g, d)
    os_buf = torch.empty_like(qs)
    parent = torch.mlu.current_stream(q.device)
    if concurrent:
        key = (q.device.index, parent.mlu_stream)
        if key not in _STREAM_POOLS:
            _STREAM_POOLS[key] = [torch.mlu.Stream(device=q.device) for _ in range(hk)]
        streams = _STREAM_POOLS[key]
    for head in range(hk):
        st = streams[head] if concurrent else parent
        if concurrent:
            st.wait_stream(parent)
        with torch.mlu.stream(st):
            tmo.single_query_cached_kv_attn(
                qs[head],
                kc[head],
                vc[head],
                os_buf[head],
                table[head],
                ctx[head],
                None,
                None,
                None,
                64 * table.size(-1),
                -1,
                -1,
                scale,
                out_dtype=q.dtype,
                compute_dtype=torch.float,
            )
    if concurrent:
        for st in streams:
            parent.wait_stream(st)
    return os_buf.view(hk, t, g, d).permute(1, 0, 2, 3).contiguous().view(t, h, d)
