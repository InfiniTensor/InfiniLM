"""Validate real sparse attention against the reference for short and long inputs."""

import os

import torch
import torch.nn.functional as F
import torch_mlu  # noqa: F401


def check():
    os.environ["VIDEONSA_TOPK_IMPL"] = "torch2"
    os.environ["VIDEONSA_INDEX_IMPL"] = ""
    from cambricon.batched import batched
    from cambricon.sparse import sparse_prefill
    from nsa_vendor import nsa_vendor

    torch.manual_seed(123)

    def rand(*shape):
        return torch.randn(shape, device="mlu", dtype=torch.bfloat16)

    gates = (rand(3584, 3584) / 60, rand(3584), rand(84, 3584) / 60, rand(84))
    for t in (362, 1258, 4330):
        b = 2
        q = rand(t * b, 28, 128)
        k, v = rand(t * b, 4, 128), rand(t * b, 4, 128)
        x = rand(b * t, 3584)
        mask = torch.zeros(b, t, dtype=torch.bool, device="mlu")
        mask[:, 16:249] = True
        mask = mask.flatten()
        cu = torch.arange(b + 1, dtype=torch.int32, device="mlu") * t
        logits = F.linear(F.gelu(F.linear(x, *gates[:2])), *gates[2:])
        rows = [slice(i * t, (i + 1) * t) for i in range(b)]
        ref = torch.cat(
            [
                nsa_vendor(q[r], k[r], v[r], x[r], mask[r], gates, 128**-0.5)
                for r in rows
            ]
        )
        if t <= 2048:
            actual = batched(q, k, v, logits, mask, cu, t)
        else:
            actual = torch.cat(
                [sparse_prefill(q[r], k[r], v[r], logits[r], mask[r]) for r in rows]
            )
        diff = (actual.float() - ref.float()).abs()
        print(
            t, "max_abs", diff.max().item(), "mean_abs", diff.mean().item(), flush=True
        )
        torch.testing.assert_close(actual, ref, atol=0.02, rtol=0.02)


if __name__ == "__main__":
    check()
