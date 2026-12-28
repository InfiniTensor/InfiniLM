"""Opt-in numerical test for the Hygon V2 provider. Run on one idle GPU."""

import ctypes as c

import torch

Int = c.c_int
Ptr = c.c_void_p


class Layout(c.Structure):
    _fields_ = [(name, Int) for name in ("rows", "width", "topk", "experts", "world")]


class Buffers(c.Structure):
    _fields_ = [
        (name, Ptr)
        for name in ("cursor", "labels", "inverse", "x", "up", "act", "ones")
    ]


class Provider(c.Structure):
    _fields_ = [
        ("count", c.CFUNCTYPE(Int, Layout, Ptr, Ptr, Ptr)),
        (
            "run",
            c.CFUNCTYPE(
                Int, Layout, Int, Int, Int, Int, Ptr, Ptr, Ptr, Ptr, Buffers, Ptr, Ptr
            ),
        ),
    ]


def check(ops, n, h, mid):
    k, e, world, rank = 8, 4, 2, 1
    bf = torch.bfloat16

    def alloc(*shape, dtype=bf):
        return torch.empty(shape, dtype=dtype, device="cuda")

    def ints(*shape):
        return alloc(*shape, dtype=torch.int32)

    def rand(*shape):
        return alloc(*shape).normal_(std=0.04)

    x = rand(n, h)
    a = rand(e, 2 * mid, h)
    b = rand(e, h, mid)
    # Expert 1 is empty, 0 spans multiple tiles, 2 and 3 see partial tiles.
    ids = ints(n, k).fill_(-1)
    ids[:, 0] = 0
    ids[::2, 1] = 2
    ids[::4, 2] = 3
    w = alloc(n, k, dtype=torch.float32).uniform_()
    counts = [n, 0, (n + 1) // 2, (n + 3) // 4]
    m = sum((v + 255) // 256 * 256 for v in counts)
    packet = ints(n, h // 2 + 2 * k)
    packet[:, :k] = ids
    packet[:, k : 2 * k] = w.view(torch.int32)
    packet[:, 2 * k :] = x.view(torch.int32)
    stream = torch.cuda.current_stream().cuda_stream
    table = ints(world, 2 * world + 1 + e * world).zero_()
    layout = Layout(n, h, k, e, world)
    hist = table[0, 2 * world + 1 :]
    global_ids = (ids + rank * e).masked_fill_(ids < 0, -1)
    status = ops.count(layout, global_ids.data_ptr(), hist.data_ptr(), stream)
    assert status == 0 and hist.tolist() == [0] * e + counts
    workspace = [
        ints(e),
        ints(m),
        ints(n, k),
        alloc(m, h),
        alloc(m, 2 * mid),
        alloc(m, mid),
        alloc(max(m, e * max(2 * mid, h)) + 64, dtype=torch.float32),
    ]
    result = alloc(n, h)
    buffers = Buffers(*(x.data_ptr() for x in workspace))
    status = ops.run(
        layout,
        rank,
        n,
        m,
        mid,
        table.data_ptr(),
        packet.data_ptr(),
        a.data_ptr(),
        b.data_ptr(),
        buffers,
        result.data_ptr(),
        stream,
    )
    assert status == 0
    ref = torch.zeros_like(x, dtype=torch.float32)
    for expert in (0, 2, 3):
        r, j = torch.where(ids == expert)
        gate, up = (x[r] @ a[expert].T).float().chunk(2, -1)
        down = (torch.nn.functional.silu(gate) * up).to(bf) @ b[expert].T
        ref[r] += w[r, j, None] * down.float()
    delta = (result.float() - ref).abs()
    print(
        "rows",
        n,
        "padded",
        m,
        "max",
        delta.max().item(),
        "rms",
        delta.square().mean().sqrt().item(),
    )
    torch.testing.assert_close(result.float(), ref, atol=0.004, rtol=0.02)


if __name__ == "__main__":
    import deepgemm  # noqa: F401 -- initialize assembly path after torch

    torch.manual_seed(302)
    lib = c.CDLL("libinfinilm_v2_grouped_hygon.so")
    lib.infinilm_grouped_v1.restype = c.POINTER(Provider)
    with torch.cuda.stream(torch.cuda.Stream()):
        for rows in (1, 256, 513):
            check(lib.infinilm_grouped_v1().contents, rows, 2048, 768)
