"""The native graph and Python scheduler must share one checkpoint profile."""

import os

PROFILE = os.environ.get("INFINILM_V4_PROFILE", "")
if PROFILE not in {
    "",
    "block_fp8",
    "channel_int8",
    "full_int8",
    "dynamic_offset",
    "packed_int4",
    "dspark",
}:
    raise ValueError(f"Unknown DeepSeek V4 profile: {PROFILE}")
