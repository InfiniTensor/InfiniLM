"""Compare paged Ascend decode against FP32 attention on uneven page maps."""

import ctypes
import sys

import torch
import torch_npu  # noqa: F401
from infinilm import _core  # noqa: F401  Load the same InfiniOps as the model.

run = ctypes.CDLL(sys.argv[1]).check_kv
run.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 8
torch.manual_seed(41)


def check(b, h, kv, width, shared):
    def random(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device="npu")

    q = random(b, 1, h, 128)
    k = random(b * width, 256, kv, 128)
    v = random(*k.shape)
    table = torch.randperm(b * width, dtype=torch.int32).reshape(b, width)
    table[:, :shared] = table[0, :shared].clone()
    lens = torch.arange(b, dtype=torch.int32) * 31 % 251 + 1 + (width - 1) * 256
    if not shared:
        lens[0] = 17
    lengths, pages = lens.npu(), table.npu()
    out = torch.empty_like(q)
    scratch = torch.empty(32 << 20, dtype=torch.uint8, device="npu")
    args = [t.data_ptr() for t in (q, k, v, lengths, pages, out, scratch)]
    assert run(b, h, kv, width, *args, torch.npu.current_stream().npu_stream) == 0
    answer = out.cpu().float()
    q, k, v = q.cpu().float(), k.cpu().float(), v.cpu().float()
    worst = 0.0
    for i in range(b):
        keys, values = [
            x[table[i].long()].flatten(0, 1)[: lens[i]].transpose(0, 1) for x in (k, v)
        ]
        z = q[i].reshape(kv, h // kv, 128)
        probs = (z @ keys.transpose(-2, -1) / (128**0.5)).softmax(-1)
        ref = (probs @ values).reshape(1, h, 128)
        torch.testing.assert_close(answer[i], ref, atol=0.006, rtol=0.02)
        worst = max(worst, (answer[i] - ref).abs().max().item())
    print("KV_PASS", b, h, kv, width, shared, worst)


for size in (1, 4, 8, 16, 32, 64):
    for heads, groups in ((16, 8), (28, 4)):
        for prefix in (0, 1, 4):
            check(size, heads, groups, 5, prefix)

# Long-context replay with almost the entire history on shared pages.
for heads, groups in ((16, 8), (28, 4)):
    for prefix in (0, 15):
        check(32, heads, groups, 17, prefix)

for size in (4, 8, 16):
    for prefix in (0, 15):
        check(size, 28, 4, 17, prefix)
