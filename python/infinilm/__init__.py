import os as _os

# Prevent OpenMP worker spin-wait from starving GPU submission threads when
# multimodal CPU preprocessing temporarily uses multi-threaded PyTorch ops.
_os.environ.setdefault("GOMP_SPINCOUNT", "0")
_os.environ.setdefault("KMP_BLOCKTIME", "0")
_os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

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
