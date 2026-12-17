import os

import torch
from infinilm.llm.model_runner.mars_v4 import weights
from reference import attention

torch.manual_seed(23)
root = os.environ["M"]
weights.validate(root)
for i, start in [(2, 126), (3, 126), (0, 126), (2, 2054)]:
    end_pos = start + 6
    print("loading", i)
    w = weights.layer(root, i, 0)
    r = {2: 4, 3: 128, 0: 0}[i]
    cache = attention.Cache(r, 2)
    if start > 2048:
        cache.index_stream = torch.cuda.Stream()
    t = attention.frequencies(i > 0)
    x = torch.randn(2, end_pos, 4096, device="cuda", dtype=torch.bfloat16)

    def run(start, end, cache=cache, w=w):
        p = torch.arange(start, end, device="cuda")
        y = cache.forward(
            x[:, start:end].reshape(-1, 4096), w, t, p, start == 0, 0, 2, end - start
        )
        return y.view(2, -1, 4096)

    expected = run(0, end_pos)
    run(0, start)
    for j in range(start, end_pos):
        actual = run(j, j + 1)
        print(
            i,
            j,
            torch.nn.functional.cosine_similarity(
                expected[:, j].float(), actual[:, 0].float()
            ).tolist(),
            actual.float().abs().max().item(),
        )
        assert (
            torch.nn.functional.cosine_similarity(
                expected[:, j].float(), actual[:, 0].float()
            ).min()
            > 0.999
        )
    del w, cache
