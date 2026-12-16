"""Prefill equal-length requests in slices, then decode all rows together."""

import os

import numpy as np
import torch
from asr_device import backend
from infinilm import _core as core
from infinilm.infer_engine import _PagedDecodeMetadataBuffers


def packed(engine, x, ids, limit, budget, shared=0, stop=False):
    b, n, d = x.shape
    pages = (n + limit + 255) // 256
    stride = pages * 256
    tables = np.arange(b * pages, dtype=np.int32).reshape(b, pages)
    assert 0 <= shared < n
    if shared:
        tables[:, : shared // 256] = tables[0, : shared // 256]
    step = max(1, budget // (n - shared))
    batch = core.from_numpy(tables)
    first = []
    kwargs = dict(temperature=1.0, top_k=1, top_p=1.0)
    backend.current_stream().synchronize()

    def prefill(start, stop, begin, end):
        width = end - begin
        h = x[start:stop, begin:end].contiguous()
        backend.current_stream().synchronize()
        size = h.shape[0]
        prompt = core.from_blob(
            h.data_ptr(),
            [1, size * width, d],
            dtype=core.bfloat16,
            device=core.device(os.getenv("ASR_DEVICE", "cuda"), 0),
            owner=h,
        )
        pos = np.arange(begin, end, dtype=np.int64)
        slots = (
            np.arange(start, start + size, dtype=np.int64)[:, None] * stride + pos
        ).reshape(-1)
        offsets = core.from_numpy(np.arange(size + 1, dtype=np.int32) * width)
        token = engine(
            core.from_numpy(
                np.tile(np.array(ids[begin:end], dtype=np.int64), (1, size))
            ),
            pixel_values=[prompt],
            position_ids=core.from_numpy(np.tile(pos, size)),
            slot_mapping=core.from_numpy(slots),
            input_offsets=offsets,
            cu_seqlens=core.from_numpy(np.arange(size + 1, dtype=np.int32) * end),
            block_tables=core.from_numpy(tables[start : start + size]),
            past_kv_lengths=core.from_numpy(np.full(size, begin, dtype=np.int32)),
            total_kv_lengths=core.from_numpy(np.full(size, end, dtype=np.int32)),
            **kwargs,
        )
        return token.to_numpy().copy().reshape(-1)

    if shared:
        policy = os.getenv("ASR_FIRST")
        # A separate long prefill keeps all suffixes in one aligned batch
        # for the 3584-wide FireRed decoder on Mars.
        separate = d == 3584 and b >= 16 and shared >= 2048
        if policy == "1" or (policy == "mars" and not separate):
            first.append(prefill(0, 1, 0, n))
        else:
            prefill(0, 1, 0, shared)
        # Full pages are read-only aliases. Copy just the tail of the final
        # partial page so appending a request cannot affect another request.
        full, tail = divmod(shared, 256)
        if tail:
            for layer in engine.get_kv_cache()[0]:
                shape = tuple(layer.shape)
                if (
                    shape[0] != 2
                    or shape[2] != 256
                    or not layer.is_contiguous()
                    or layer.dtype != core.bfloat16
                ):
                    raise ValueError("Expected contiguous BF16 paged KV cache")

                if os.getenv("ASR_DEVICE") == "ascend":
                    from asr_device import copy_prefix_tail

                    copy_prefix_tail(layer, pages, b, full, tail)
                    continue

                class CacheView:
                    __cuda_array_interface__ = dict(
                        shape=shape,
                        typestr="<i2",
                        data=(layer.data_ptr(), False),
                        version=2,
                    )

                cache = torch.as_tensor(CacheView(), device="cuda")
                assert cache.data_ptr() == layer.data_ptr()
                cache[:, pages + full : b * pages : pages, :tail].copy_(
                    cache[:, full : full + 1, :tail]
                )
            backend.current_stream().synchronize()
    for start in range(len(first), b, step):
        first.append(prefill(start, start + step, shared, n))
    merged = np.concatenate(first)
    token = core.from_numpy(merged)
    out = [merged]
    meta = _PagedDecodeMetadataBuffers(b, stride)
    done = np.zeros(b, dtype=bool)
    for i in range(1, limit):
        if stop:
            done |= (out[-1] == 151643) | (out[-1] == 151645)
            if done.all():
                break
        pos, slot, past, total, cu, offsets = meta.update(n + i - 1)
        token = engine(
            token.view([1, b]),
            position_ids=pos,
            slot_mapping=slot,
            past_kv_lengths=past,
            total_kv_lengths=total,
            cu_seqlens=cu,
            input_offsets=offsets,
            block_tables=batch,
            **kwargs,
        )
        out.append(token.to_numpy().copy().reshape(-1))
    return np.stack(out, axis=1).tolist()
