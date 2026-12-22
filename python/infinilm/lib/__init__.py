# Compatibility facade for the one top-level private native module.
import sys

from infinilm._v4_profile import PROFILE

if PROFILE == "dspark":
    import torch  # noqa: F401

import _infinilm

sys.modules[__name__ + "._infinilm"] = _infinilm

__all__ = ["_infinilm"]
