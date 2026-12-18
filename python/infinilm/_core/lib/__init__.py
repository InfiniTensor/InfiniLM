# Compatibility facade: all native types are registered once by the LM module.
import os
import sys

# Initialize Torch before loading the linked HPCC providers so that
# provider registrations are destroyed before the Torch runtime exits.
if os.environ.get("INFINILM_V4_PROFILE") == "dspark":
    import torch  # noqa: F401

from _infinilm import _core as _infinicore

sys.modules[__name__ + "._infinicore"] = _infinicore

__all__ = ["_infinicore"]
