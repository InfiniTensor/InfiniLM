"""Device selection for the ASR torch frontend."""

import os

import torch

ASCEND = os.getenv("ASR_DEVICE") in ("ascend", "npu")
if ASCEND:
    import torch_npu  # noqa: F401

DEVICE = "npu" if ASCEND else "cuda"
backend = torch.npu if ASCEND else torch.cuda


def copy_prefix_tail(layer, pages, batch, full, tail):
    """Copy the partial BF16 page on the caller's NPU stream."""
    import ctypes
    import math

    shape = tuple(layer.shape)
    if batch * pages > shape[1] or not 0 <= full < pages or not 0 < tail < shape[2]:
        raise ValueError("Invalid KV page range")
    runtime = ctypes.CDLL("libascendcl.so")
    copy = runtime.aclrtMemcpyAsync
    copy.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    copy.restype = ctypes.c_int
    stream = backend.current_stream().npu_stream
    row_bytes = math.prod(shape[3:]) * 2
    size = tail * row_bytes
    page_bytes = shape[2] * row_bytes
    device_to_device = 3
    for side in range(2):
        src = layer.data_ptr() + (side * shape[1] + full) * page_bytes
        for i in range(1, batch):
            dst = src + i * pages * page_bytes
            status = copy(dst, size, src, size, device_to_device, stream)
            if status:
                raise RuntimeError(f"Ascend KV page copy failed with status {status}")
