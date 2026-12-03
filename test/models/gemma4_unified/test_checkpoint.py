import ast
import textwrap
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[3]
MODELING_UTILS = REPO / "python/infinilm/modeling_utils.py"


def _load_remapper():
    """Load the pure remap function without importing the native extension."""
    source = MODELING_UTILS.read_text(encoding="utf-8")
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_remap_gemma4_unified":
            namespace = {}
            exec(  # noqa: S102 - repository test helper, fixed local source
                textwrap.dedent(ast.get_source_segment(source, node)),
                namespace,
            )
            return namespace["_remap_gemma4_unified"]
    raise AssertionError("_remap_gemma4_unified not found")


def test_remap_prefixes_and_tied_lm_head():
    remap = _load_remapper()
    source = {
        "model.language_model.model.embed_tokens.weight": object(),
        "model.language_model.model.layers.0.self_attn.q_proj.weight": object(),
        "model.language_model.model.layers.0.layer_scalar": object(),
        "model.language_model.model.norm.weight": object(),
        "model.vision_embedder.patch_dense.weight": object(),
        "model.embed_vision.embedding_projection.weight": object(),
        "model.embed_vision.multimodal_embedder.embedding_projection.weight": object(),
        "model.embed_audio.embedding_projection.weight": object(),
    }
    result = remap(source, SimpleNamespace())
    assert "language_model.embed_tokens.weight" in result
    assert "language_model.layers.0.self_attn.q_proj.weight" in result
    assert "language_model.layers.0.layer_scalar" in result
    assert "language_model.norm.weight" in result
    assert "vision_embedder.patch_dense.weight" in result
    assert "vision_embedder.multimodal_embedder.embedding_projection.weight" in result
    assert "embed_audio.embedding_projection.weight" in result
    assert result["lm_head.weight"] is result["language_model.embed_tokens.weight"]
    assert all(not key.startswith("model.") for key in result)


def test_remap_flattens_factorized_position_table():
    remap = _load_remapper()

    class FakeTensor:
        ndim = 3
        shape = (1120, 2, 3840)

        def view(self, shape):
            return ("flattened", shape)

    result = remap(
        {"model.vision_embedder.pos_embedding": FakeTensor()}, SimpleNamespace()
    )
    assert result["vision_embedder.pos_embedding"] == ("flattened", [2240, 3840])
