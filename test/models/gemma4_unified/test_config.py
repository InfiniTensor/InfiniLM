import ast
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PROCESSOR = REPO / "python/infinilm/processors/processor.py"


def test_gemma4_unified_processor_is_registered():
    tree = ast.parse(PROCESSOR.read_text(encoding="utf-8"))
    mappings = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "_BUILTIN_PROCESSORS"
            for target in node.targets
        ):
            mappings = ast.literal_eval(node.value)
    assert mappings["gemma4_unified"] == (
        "gemma4_unified_processor",
        "Gemma4UnifiedProcessor",
    )


def test_model_type_is_not_rewritten_by_processor_factory():
    init_source = (REPO / "python/infinilm/processors/__init__.py").read_text(
        encoding="utf-8"
    )
    assert "gemma4_unified" in init_source
    assert '"qwen3_5", "qwen3_5_moe", "gemma4_unified"' in init_source
