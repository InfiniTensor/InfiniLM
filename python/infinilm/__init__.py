# Load torch first so libtorch_python is present before native libraries that
# link against flash-attn on MetaX; otherwise interpreter shutdown can double-free.
try:
    import torch as _torch  # noqa: F401
except ImportError:
    pass

from . import _core as _core
from . import base_config, cache, distributed, llm
from .llm import (
    LLM,
    AsyncLLMEngine,
    RequestOutput,
    SamplingParams,
    TokenOutput,
)

__all__ = [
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
