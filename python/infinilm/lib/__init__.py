# Compatibility facade for the one top-level private native module.
import sys

import _infinilm

from infinilm._v4_profile import PROFILE

_native_profile = getattr(_infinilm, "_v4_profile", "")
if PROFILE != _native_profile:
    raise RuntimeError(
        f"InfiniLM checkpoint profile {PROFILE!r} differs from native build "
        f"{_native_profile!r}. Use scripts/deepseek_v4_profile.py CHECKPOINT "
        "--run for both the build and the server."
    )

sys.modules[__name__ + "._infinilm"] = _infinilm

__all__ = ["_infinilm"]
