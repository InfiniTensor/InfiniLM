from infinilm._v4_profile import PROFILE

if PROFILE in ("channel_int8", "packed_int4"):
    from .deepseek_v4_mtp_runner_channel_int8 import (
        DeepSeekV4MTPRunner as DeepSeekV4MTPRunner,
    )
if PROFILE == "dynamic_offset":
    from .deepseek_v4_mtp_runner_dynamic_offset import (
        DeepseekV4MtpRunner as DeepseekV4MtpRunner,
    )
