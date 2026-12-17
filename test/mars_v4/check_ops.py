import torch
import torch.nn.functional as F
from flash_mla import flash_mla_sparse_fwd
from infinilm.llm.model_runner.mars_v4 import fused_experts
from infinilm.llm.model_runner.mars_v4.ops import (
    activate,
    experts,
    linear,
    norm,
    post,
    pre,
    quant,
)

torch.manual_seed(0)
torch.set_default_device("cuda")
torch.set_default_dtype(torch.bfloat16)


def check(a, b):
    print(
        a.shape,
        (a.float() - b.float()).abs().max().item(),
        F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item(),
        flush=True,
    )
    assert (
        F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()
        > 0.999
    )


def rand(*shape):
    return torch.randint(-100, 100, shape, dtype=torch.int8), torch.full(
        (*shape[:-1], 1), 0.0002, dtype=torch.float
    )


x = torch.randn(4, 4096)
w = rand(1024, 4096)
a, s = quant(x)
check(linear(x, w), F.linear(a.float() * s, w[0].float() * w[1]))
check(norm(x), F.rms_norm(x, (4096,), eps=1e-6))
r = torch.randn(4, 4, 4096)
y, h = pre(
    r,
    [
        torch.randn(24, 16384, dtype=torch.float) * 0.001,
        torch.ones(3, dtype=torch.float),
        torch.zeros(24, dtype=torch.float),
        torch.ones(4096),
    ],
)
check(
    post(r, h, y),
    torch.einsum("bij,bik->bjk", h[1].view(4, 4, 4), r.float())
    + h[0][:, :, None] * y[:, None, :].float(),
)
q = torch.randn(4, 64, 512)
kv = torch.randn(128, 1, 512)
idx = torch.arange(128, dtype=torch.int32).repeat(4, 1, 1)
sink = torch.zeros(64, dtype=torch.float)
res = flash_mla_sparse_fwd(
    q,
    kv,
    idx,
    512**-0.5,
    attn_sink=sink,
    topk_length=torch.full((4,), 128, dtype=torch.int32),
)[0]
check(
    res,
    F.pad(q.float() @ kv[:, 0].float().T * 512**-0.5, (0, 1)).softmax(-1)[:, :, :-1]
    @ kv[:, 0].float(),
)
ids = torch.arange(24).reshape(4, 6)
prob = torch.ones(4, 6, dtype=torch.float) / 6
up = rand(256, 512, 4096)
down = rand(256, 4096, 256)
out = experts(x, ids, prob, up, down)
ref = []
for i in range(24):
    t = linear(x, (up[0][i], up[1][i]))
    ref.append(linear(activate(t), (down[0][i], down[1][i]))[i // 6])
check(out, torch.stack(ref).view(4, 6, -1).mean(1))


# The INT8 fused path is selected by flattened token count at graph capture.
for rows in (8, 16, 20, 64, 80):
    inputs = torch.randn(rows, 4096)
    chosen = torch.randint(0, 256, (rows, 6), dtype=torch.int32)
    scores = torch.rand(rows, 6, dtype=torch.float).softmax(-1)
    args = inputs, chosen, scores, up, down
    check(fused_experts.experts(*args), experts(*args))
