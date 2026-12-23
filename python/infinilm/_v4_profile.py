"""Resolve the Python scheduler before importing engine classes."""

import os

from . import _checkpoint_profile
from ._checkpoint import checkpoint_layout

PROFILE = _checkpoint_profile
if not PROFILE:
    checkpoint = os.environ.get("INFINILM_CHECKPOINT_PATH")
    if checkpoint:
        PROFILE = checkpoint_layout(checkpoint)
