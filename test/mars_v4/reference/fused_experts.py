"""X203 fused INT4 and INT8 experts with per-token INT8 inputs."""

import torch
from hctlassEx import FusedMoeGEMM

from .ops import activate, quant

_gemm = FusedMoeGEMM()


def experts(x, ids, prob, up, down):
    ids = ids.int().contiguous()
    m, k = ids.shape
    layouts = {}

    def project(t, pair, last):
        a, scale = quant(t)
        packed, sw = pair
        int4 = packed.dtype == torch.int32
        w = packed.view(dtype=torch.quint4x2) if int4 else packed
        e, n, words = packed.shape
        d = words * 8 if int4 else words
        y = x.new_empty((m * k, n))
        top = 1 if last else k
        tile = _gemm.get_kernel_m(a, w, y, e, len(a), n, d, top)
        if tile <= 0:
            raise RuntimeError("No X203 kernel for routed experts")
        # Token-expert pairs have the same flattened order in both GEMMs.
        if tile not in layouts:
            size = min(m * k * tile, m * k + e * (tile - 1))
            order = ids.new_empty(size)
            groups = ids.new_empty((size + tile - 1) // tile)
            count = ids.new_empty(1)
            torch.ops._moe_C.moe_align_block_size(
                ids, e, tile, order, groups, count, None
            )
            layouts[tile] = order, groups, count
        order, groups, count = layouts[tile]
        _gemm(
            len(a),
            n,
            d,
            e,
            len(order),
            top,
            a,
            w,
            y,
            scale,
            sw,
            None,
            prob,
            order,
            groups,
            count,
            last,
        )
        return y

    mid = activate(project(x, up, False))
    out = project(mid, down, True)
    result = torch.empty_like(x)
    torch.ops._moe_C.moe_sum(out.view(m, k, -1), result)
    return result
