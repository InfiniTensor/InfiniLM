"""Check C4 suffix selection and the tensor-parallel row order on one card."""

import os
from unittest.mock import patch

import torch
from infinilm.llm.model_runner.mars_v4 import weights
from reference import attention


@torch.inference_mode()
def check():
    torch.manual_seed(19)
    batch = 2
    width = 4096
    cfg = weights.layer(os.environ["M"], 2, 0)
    cache = attention.Cache(4, batch)
    cache.keys.normal_()
    cs = attention.frequencies(True)[:width].repeat(batch, 1, 1)
    x = torch.randn(batch * width, 4096, device="cuda", dtype=torch.bfloat16)
    qr = torch.randn(batch * width, 1024, device="cuda", dtype=torch.bfloat16)
    pos = torch.arange(width, device="cuda")
    args = (x, qr, cfg, cs, pos, 0, batch, width, width // 4)
    original = cache.prefill_indices(*args)
    shards = []

    def gather(out, local):
        shards.append(local)
        if len(shards) == 8:
            out.copy_(torch.cat(shards))
        else:
            out.zero_()

    with (
        patch.object(attention.dist, "is_initialized", return_value=True),
        patch.object(attention.dist, "get_world_size", return_value=8),
        patch.object(attention.dist, "all_gather_into_tensor", side_effect=gather),
    ):
        for rank in range(8):
            with patch.object(attention.dist, "get_rank", return_value=rank):
                actual = cache.prefill_indices(*args)
    assert torch.equal(original[:, :2048], actual[:, :2048])
    assert torch.all(actual[:, 2048:] >= 0)
    assert torch.all(actual[:, 2048:] < (pos[2048:, None] + 1) // 4)

    def membership(y):
        mask = torch.zeros(batch, 2048, 1024, dtype=torch.bool, device="cuda")
        return mask.scatter_(2, y[:, 2048:].long(), True)

    matched = (membership(actual) & membership(original)).sum(-1).float() / 512
    print("C4 membership overlap", matched.mean().item(), matched.min().item())
    assert matched.mean().item() > 0.999


if __name__ == "__main__":
    check()
