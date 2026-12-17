"""Verify ragged rollback, rejection and causal masks against full prefill."""

import os

import torch
from infinilm.llm.model_runner.mars_v4 import weights
from reference import attention, dspark


def check_lengths():
    targets = torch.arange(25).reshape(5, 5)
    draft = targets[:, :4].clone()
    for i in range(4):
        draft[i, i] = -1
    assert dspark.accepted(draft, targets).tolist() == [1, 2, 3, 4, 5]


@torch.inference_mode()
def check_window(layer, ratio, start):
    b = 2
    n = 5
    length = start + 2 * n
    w = weights.layer(os.environ["M"], layer, 0)
    table = attention.frequencies(layer >= 2)
    x = torch.randn(b, length, 4096, device="cuda", dtype=torch.bfloat16)
    cache = attention.Cache(ratio, b, 8)
    cache.short = length <= 2048
    cache.index_stream = torch.cuda.Stream()

    def prefill(size):
        data = x[:, :size].reshape(-1, 4096)
        pos = torch.arange(size, device=x.device)
        return cache.forward(data, w, table, pos, True, 0, b, size).view(b, size, -1)

    reference = prefill(length)
    prefill(start)
    rows = torch.arange(b, device=x.device)[:, None]
    positions = torch.arange(n, device=x.device)[None, :]
    # Leave one accepted position on row zero and four on row one.
    counts = torch.tensor([1, 4], device=x.device)[:, None]
    pos = start + positions.expand(b, n)
    block = x[rows, pos].clone()
    block[positions.expand_as(pos) >= counts] = 3.0
    cache.forward(block.flatten(0, 1), w, table, pos.flatten(), False, 0, b, n)
    pos = start + counts + positions
    actual = cache.forward(
        x[rows, pos].flatten(0, 1), w, table, pos.flatten(), False, 0, b, n
    )
    cos = torch.nn.functional.cosine_similarity(
        reference[rows, pos].flatten(0, 1).float(), actual.float()
    )
    print(layer, start, cos.min().item(), flush=True)
    assert cos.min() > 0.999


if __name__ == "__main__":
    torch.manual_seed(35)
    check_lengths()
    for compressed in (False, True):
        table = attention.frequencies(compressed)
        last_block = table.index_select(
            0, torch.arange(8191, 8199, device=table.device)
        )
        assert torch.isfinite(last_block).all()
    for case in [(0, 0, 126), (3, 128, 126), (2, 4, 126), (2, 4, 2046), (2, 4, 4093)]:
        check_window(*case)
