"""Public API. Resolve scheduler classes only after checkpoint selection."""

from importlib import import_module

_checkpoint_profile = ""


def configure_checkpoint(model_path):
    """Select the Python scheduler before importing engine classes on a multi-layout SDK."""
    import os
    import sys

    from ._checkpoint import checkpoint_layout

    global _checkpoint_profile
    layout = checkpoint_layout(model_path)
    loaded = sys.modules.get(f"{__name__}._v4_profile")
    if loaded is not None and loaded.PROFILE != layout:
        raise RuntimeError(
            "Configure the checkpoint before importing InfiniLM engine classes"
        )
    _checkpoint_profile = layout
    # Spawned workers import their scheduler before creating an engine.
    if layout:
        os.environ["INFINILM_CHECKPOINT_PATH"] = os.path.abspath(model_path)
    else:
        os.environ.pop("INFINILM_CHECKPOINT_PATH", None)


def __getattr__(name):
    if name in {"_core", "base_config", "cache", "distributed", "llm"}:
        result = import_module(f".{name}", __name__)
    elif name in __all__:
        result = getattr(import_module(".llm", __name__), name)
    else:
        raise AttributeError(name)
    globals()[name] = result
    return result


__all__ = [
    "configure_checkpoint",
    "distributed",
    "cache",
    "llm",
    "base_config",
    # LLM classes
    "LLM",
    "AsyncLLMEngine",
    "SamplingParams",
    "RequestOutput",
    "TokenOutput",
]
