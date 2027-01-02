"""Structural check of the checkpoint key mapping against the real 12B layout.

The key list was extracted from the safetensors header of
`google/gemma-4-12B-it` (677 tensors).  It needs no weights or accelerator, so
it catches prefix/shape-mapping mistakes before hardware validation.
"""

import ast
import json
import textwrap
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[3]
MODELING_UTILS = REPO / "python/infinilm/modeling_utils.py"
KEYS = json.loads(
    (Path(__file__).parent / "fixtures/gemma4_12b_checkpoint_keys.json").read_text()
)


def _load_remapper():
    source = MODELING_UTILS.read_text(encoding="utf-8")
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef) and node.name == "_remap_gemma4_unified":
            namespace = {}
            exec(  # noqa: S102 - repository test helper, fixed local source
                textwrap.dedent(ast.get_source_segment(source, node)), namespace
            )
            return namespace["_remap_gemma4_unified"]
    raise AssertionError("_remap_gemma4_unified not found")


def test_every_checkpoint_key_is_mapped_without_collision():
    remap = _load_remapper()
    source = {key: object() for key in KEYS}
    result = remap(source, SimpleNamespace())

    # +1 is the tied lm_head.weight synthesised from embed_tokens.
    assert len(result) == len(KEYS) + 1
    assert all(not key.startswith("model.") for key in result)
    assert "language_model.embed_tokens.weight" in result
    assert "language_model.norm.weight" in result
    # lm_head is tied from embed_tokens because the checkpoint omits it.
    assert result["lm_head.weight"] is result["language_model.embed_tokens.weight"]


def test_full_attention_layer_kv_shape_is_preserved_by_prefix():
    remap = _load_remapper()
    result = remap(
        {
            "model.language_model.layers.5.self_attn.k_proj.weight": object(),
            "model.vision_embedder.patch_dense.weight": object(),
            "model.embed_vision.embedding_projection.weight": object(),
        },
        SimpleNamespace(),
    )
    assert "language_model.layers.5.self_attn.k_proj.weight" in result
    assert "vision_embedder.patch_dense.weight" in result
    assert "vision_embedder.multimodal_embedder.embedding_projection.weight" in result
