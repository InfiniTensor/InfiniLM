import torch
import torch_mlu_ops as tmo

from . import nsa_ops as native


def batched(q, k, v, logits, vision, cu, t):
    """At most 32 pages per request. All causal pages are selected."""
    total = len(q)
    b = total // t
    pages = (t + 63) // 64
    assert pages <= 32
    mask = vision.to(q.dtype).view(total, 1, 1)
    gates = torch.sigmoid((logits.view(total, 28, 3) / 0.3) * mask)
    q, k, v = q * mask, k * mask, v * mask
    q64 = torch.cat((q, q, q.new_zeros((total, 8, 128))), dim=1)

    def pool(x):
        padded = torch.nn.functional.pad(x.view(b, t, -1), (0, 0, 0, pages * 64 - t))
        return (
            (padded.view(b, pages, 64, 512).sum(2, dtype=torch.float32) / cnt)
            .bfloat16()
            .view(-1, 4, 1, 128)
        )

    idx = torch.arange(pages, device=q.device, dtype=torch.int32)
    cnt = (t - idx * 64).clamp_max(64).float().view(1, -1, 1)
    kc, vc = pool(k), pool(v)
    cur = torch.arange(t, device=q.device, dtype=torch.int32) // 64
    table = (cur[:, None] + idx).clamp_max(pages - 1)
    offsets = torch.arange(b, device=q.device, dtype=torch.int32) * pages
    table = (table + offsets[:, None, None]).view(total, pages)
    lens = (pages - cur).repeat(b)
    comp = torch.empty_like(q64)
    scale = 128**-0.5
    tmo.single_query_cached_kv_attn(
        q64.unsqueeze(1),
        kc,
        vc,
        comp.unsqueeze(1),
        table,
        lens,
        None,
        None,
        None,
        pages,
        -1,
        -1,
        scale,
        out_dtype=q.dtype,
        compute_dtype=torch.float32,
    )

    def attend(left):
        out = torch.empty_like(q64)
        tmo.flash_attention(
            q64,
            k,
            v,
            out,
            cu,
            cu,
            None,
            None,
            t,
            t,
            scale,
            True,
            window_size_left=left,
            window_size_right=-1,
            compute_dtype=torch.float32,
            out_dtype=q.dtype,
        )
        return out

    selected, window = attend(-1), attend(255)
    out = torch.empty_like(q)
    parts = [g.contiguous() for g in gates.unbind(-1)]
    args = [x.data_ptr() for x in (comp, selected, window, *parts, out)]
    if native._LIB.cambricon_nsa_combine(
        torch.mlu.current_stream().mlu_stream, *args, total, 64
    ):
        raise RuntimeError("NSA combine failed")
    return out
