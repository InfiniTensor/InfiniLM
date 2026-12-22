# Compatibility facade: all native types are registered once by the LM module.
import sys

from infinilm._v4_profile import PROFILE

# Initialize Torch before loading the linked HPCC providers so that
# provider registrations are destroyed before the Torch runtime exits.
if PROFILE == "dspark":
    import torch  # noqa: F401

from _infinilm import _core as _infinicore

sys.modules[__name__ + "._infinicore"] = _infinicore

__all__ = ["_infinicore"]
