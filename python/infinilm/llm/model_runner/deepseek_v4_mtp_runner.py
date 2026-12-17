from infinilm._v4_profile import PROFILE

if PROFILE == "channel_int8":
    from .deepseek_v4_mtp_runner_channel_int8 import *
if PROFILE == "dynamic_offset":
    from .deepseek_v4_mtp_runner_dynamic_offset import *
