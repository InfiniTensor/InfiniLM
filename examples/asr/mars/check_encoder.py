"""Compare the equal-length FireRed encoder against its original graph."""

import os
from unittest.mock import patch

import torch
from fenc import FEncoder


@torch.inference_mode()
def main():
    assert os.environ["ASR_DEVICE"] == "mars"
    torch.manual_seed(0)
    # Only select the original PyTorch implementation. Both run on Mars.
    with patch.dict(os.environ, ASR_DEVICE="cuda"):
        reference = FEncoder()
    optimized = FEncoder()
    for frames in (100, 101, 398, 599, 1198, 1199, 1200):
        x = torch.randn(2, frames, 80, device="cuda", dtype=torch.bfloat16)
        a = reference.project(x).float()
        b = optimized.project(x).float()
        assert a.shape == b.shape
        score = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0)
        print(frames, a.shape, (a - b).abs().max().item(), score.item())
        assert score.item() > 0.999


if __name__ == "__main__":
    main()
