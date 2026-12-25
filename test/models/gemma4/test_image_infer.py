import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_raw_config, resolve_model_dir  # noqa: E402


@pytest.mark.parametrize("variant", ("E2B", "E4B", "31B"))
@pytest.mark.parametrize(
    "case",
    (
        (
            "single-image",
            "Describe the main subject of this image in one sentence.",
            ("GEMMA4_IMAGE_PATH",),
        ),
        (
            "two-images",
            "Compare the two images. Name one visible detail in each image in order.",
            ("GEMMA4_IMAGE_PATH", "GEMMA4_SECOND_IMAGE_PATH"),
        ),
    ),
    ids=("single-image", "two-images"),
)
def test_gemma4_image_infer_alignment(variant, case, check_gemma4_generation):
    model_dir = resolve_model_dir(variant)
    if model_dir is not None:
        cfg = load_raw_config(model_dir)
        assert cfg.get("vision_config") is not None
        assert isinstance(cfg["image_token_id"], int)
    check_gemma4_generation(variant, "image", (case,))
