import ctypes as c

import torch

fn = c.CDLL("/tmp/asr-test.so").check
fn.argtypes = [c.c_void_p] * 10 + [c.c_int, c.c_int]
torch.manual_seed(41)
for n, d in [(1, 6144), (257, 6144), (512, 18944)]:

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    x, w, a, k, v = (
        rand(n, 128),
        rand(128),
        rand(n, 2 * d),
        rand(n, 4, 128),
        rand(n, 4, 128),
    )
    y = torch.empty_like(x)
    out = torch.empty_like(a[:, :d]).contiguous()
    kc, vc = [
        torch.zeros((512, 4, 128), device="cuda", dtype=x.dtype) for _ in range(2)
    ]
    slots = torch.randperm(512, device="cuda")[:n]
    slots[::17] = -1
    args = [z.data_ptr() for z in (x, w, y, a, out, k, v, kc, vc, slots)]
    torch.cuda.synchronize()
    assert fn(*args, n, d - 1) == -1
    assert fn(*args, n, d) == 0
    torch.testing.assert_close(
        y,
        (
            x.float()
            * w.float()
            * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
        ).bfloat16(),
        rtol=0.01,
        atol=0.001,
    )
    torch.testing.assert_close(
        out,
        (torch.nn.functional.silu(a[:, :d].float()) * a[:, d:].float()).bfloat16(),
        rtol=0.01,
        atol=0.001,
    )
    valid = slots >= 0
    for src, dst in [(k, kc), (v, vc)]:
        ref = torch.zeros_like(dst)
        ref[slots[valid]] = src[valid]
        assert torch.equal(ref, dst)
    print("PASS", n, d)

bias = c.CDLL("/tmp/asr-test.so").bias
bias.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_int]
for n in [1, 8, 4096]:
    x, b = rand(n, 4608), rand(4608)
    ref = x + b
    torch.cuda.synchronize()
    assert bias(x.data_ptr(), b.data_ptr(), n, 4608) == 0
    assert torch.equal(x, ref)
    print("PASS bias", n)
