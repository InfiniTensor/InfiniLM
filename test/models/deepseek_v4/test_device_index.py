"""Direct stable selection and causal masking on the optional Iluvatar kernels."""

import ctypes
import os

import pytest


def test_device_index_blocks():
    lib = os.environ.get("INFINILM_KERNEL_LIB")
    if not lib:
        pytest.skip("requires the optional DeepSeek V4 kernel library")
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires an Iluvatar device")
    launch = ctypes.CDLL(lib).dsv4_select_index_bf16
    ptr = ctypes.c_void_p
    launch.argtypes = [ptr] * 4 + [ctypes.c_int] * 4 + [ptr]
    launch.restype = ctypes.c_int

    topk, base = 512, 4416
    positions = torch.tensor([2051, 2, 2050, 16383, 3, 2052], dtype=torch.int64)
    scores = torch.randint(
        -5, 3, (len(positions), 4096), generator=torch.Generator().manual_seed(7)
    )
    scores = scores.to(torch.bfloat16)
    scores[0, ::2] = -0.0
    scores[0, 1::2] = 0.0
    expected = torch.zeros((len(positions), topk), dtype=torch.int32)
    for row, pos in enumerate(positions.tolist()):
        n = (pos + 1) // 4
        scores[row, n:] = float("nan")
        order = torch.argsort(scores[row, :n].float(), descending=True, stable=True)
        expected[row, :n] = order[:topk].sort().values + base

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x, pos = scores.cuda(), positions.cuda()
        ids = torch.empty_like(expected, device="cuda")
        error = torch.zeros(1, dtype=torch.int32, device="cuda")

        def select():
            rc = launch(
                x.data_ptr(),
                pos.data_ptr(),
                ids.data_ptr(),
                error.data_ptr(),
                *x.shape,
                topk,
                base,
                stream.cuda_stream,
            )
            assert rc == 0

        select()
        assert error.item() == 0
        assert torch.equal(ids.cpu(), expected)
        x[0, 0] = float("inf")
        select()
        assert error.item() == 1
