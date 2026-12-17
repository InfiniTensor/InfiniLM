"""Run on one idle X203 with M pointing to the 0731 W4A8 checkpoint."""

import os

import torch
import torch.nn.functional as F
from infinilm.llm.model_runner.mars_v4 import weights
from reference import fused_experts, ops


def reference(pair, expert):
    packed, scale = pair
    shifts = torch.arange(0, 32, 4, device=packed.device)
    unsigned = ((packed[expert, ..., None] >> shifts) & 15).flatten(1)
    return ((unsigned ^ 8) - 8).to(torch.int8), scale[expert].T.contiguous()


@torch.inference_mode()
def check():
    root = os.environ["M"]
    assert weights.validate(root)["expert_dtype"] == "int4"
    torch.manual_seed(17)
    for rank in range(8):
        layer = weights.layer(root, 2, rank)
        up, down = layer["up"], layer["down"]
        x = torch.randn(4, 4096, device="cuda", dtype=torch.bfloat16)
        ids = torch.arange(24, device="cuda", dtype=torch.int32).view(4, 6)
        p = torch.rand(4, 6, device="cuda").softmax(-1)
        fused_experts.experts(x, ids, p, up, down)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            result = fused_experts.experts(x, ids, p, up, down)
        ids.add_(232)
        x.normal_()
        graph.replay()
        torch.testing.assert_close(
            result, fused_experts.experts(x, ids, p, up, down), rtol=0, atol=0
        )
        parts = []
        for i in range(24):
            expert = 232 + i
            y = ops.activate(ops.linear(x, reference(up, expert)))
            parts.append(ops.linear(y, reference(down, expert))[i // 6])
        expected = (torch.stack(parts).view(4, 6, -1).float() * p[:, :, None]).sum(1)
        cosine = F.cosine_similarity(result.float(), expected, dim=1).min().item()
        print("shard", rank, "min_cosine", cosine, flush=True)
        assert cosine > 0.999
        del graph, layer, up, down


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        check()
