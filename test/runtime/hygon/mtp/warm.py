import ctypes as c

hip = c.CDLL("libamdhip64.so")
blas = c.CDLL("librocblas.so")
for rank in range(8):
    assert hip.hipSetDevice(rank) == 0
    if hasattr(c.CDLL(None), "init_infini_kernels"):
        count = c.CDLL(None).init_infini_kernels()
        print("Preloaded Infini kernels", rank, count, flush=True)
        assert count > 0
    blas.rocblas_initialize()
    h = c.c_void_p()
    assert blas.rocblas_create_handle(c.byref(h)) == 0
    assert blas.rocblas_destroy_handle(h) == 0
    print("BLAS initialized", rank, flush=True)
assert hip.hipSetDevice(0) == 0
import torch  # noqa: E402 - initialize rocBLAS before loading torch

for rank in range(8):
    with torch.cuda.device(rank):
        for dtype in (torch.float32, torch.int64, torch.int32, torch.bfloat16):
            for n in (1, 5, 16, 4096):
                a = torch.empty((n, 8), device="cuda", dtype=dtype)
                a.fill_(1)
                a.fill_(0)
                a[1:, 1:].fill_(1)
                if dtype in (torch.float32, torch.bfloat16):
                    z = a * a
                    z = a.sum(-1)
                    z = a.to(torch.float32).to(torch.bfloat16)
                    z = torch.cat([a, a], dim=-1)
                    z = torch.argmax(a, dim=-1)
        torch.cuda.synchronize()
        print("Torch ready", rank, flush=True)
del a, z
torch.cuda.empty_cache()
torch.cuda.set_device(0)
