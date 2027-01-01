"""Check BF16 decode against FP32 arithmetic under graph replay."""
import ctypes as ct
from pathlib import Path

import torch

torch.manual_seed(1007)
lib = ct.CDLL(str(Path("bw_scan.so").resolve()))
p, n = ct.c_void_p, ct.c_int
lib.bw_add_norm.argtypes = [p, n, n, p, p, p, p, p, ct.c_float]
lib.bw_dt4.argtypes = [p, p, p, p, n]
stream = torch.cuda.Stream()
st = stream.cuda_stream
bf = torch.bfloat16


def rand(*shape, dtype=bf):
    return torch.randn(*shape, device="cuda", dtype=dtype)


with torch.cuda.stream(stream), torch.inference_mode():
    x = rand(4, 160)
    w = rand(4096, 128)
    y = rand(4, 4096)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        assert not lib.bw_dt4(st, x.data_ptr(), w.data_ptr(), y.data_ptr(), 0)
    for _ in range(32):
        x.normal_()
        x[:, 128:] = float("nan")
        w.normal_(std=128 ** -0.5)
        g.replay()
        ref = x[:, :128].float() @ w.float().T
        torch.testing.assert_close(y.float(), ref, rtol=.005, atol=.0001)
    print("DT4_OK 32 graph replays, NaN padding")
    for rows in (1, 4, 16):
        for first in (True, False):
            prev = rand(rows, 2048, dtype=bf if first else torch.float32)
            delta = rand(rows, 2048)
            weight = rand(2048)
            residual = torch.empty_like(prev, dtype=torch.float32)
            out = torch.empty_like(delta)
            args = [t.data_ptr() for t in (prev, delta, weight, residual, out)]
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                assert not lib.bw_add_norm(st, first, rows, *args, 1e-5)
            for _ in range(32):
                prev.normal_()
                delta.normal_()
                weight.normal_()
                g.replay()
                ref = prev.float() + delta.float()
                assert torch.equal(residual, ref)
                low = ref.bfloat16().float()
                scale = torch.rsqrt(low.square().mean(-1, keepdim=True) + 1e-5)
                gold = (low * scale).bfloat16() * weight
                torch.testing.assert_close(out.float(), gold.float(), rtol=.016, atol=.0001)
            print("NORM_OK 32 replays, FP32 exact", rows, first)
