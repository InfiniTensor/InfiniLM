"""Load providers before InfiniLM initializes Hygon devices."""
import ctypes
import os
import sysconfig
from pathlib import Path

import torch

base = Path(__file__).resolve().parent
lib = Path(sysconfig.get_path("platlib")) / "vllm"
for name in ("_C_stable_libtorch", "_moe_C_stable_libtorch"):
    torch.ops.load_library(str(next(lib.glob(name + ".*.so"))))

def load(name):
    return ctypes.CDLL(str(base / (name + ".so")), mode=ctypes.RTLD_GLOBAL)

bridge = load("bridge")
providers = {
    "BW_MOE": "bw_small" if os.getenv("BW_SMALL") == "1" else "bw_moe",
    "BW_GROUP": "group",
    "BW_SCAN": "bw_scan",
    "BW_STAGE": "bw_stage",
    "BW_PAGE": "bw_page",
    "BW_QK": "bw_qrope",
    "BW_PLAN": "plan",
    "BW_GREEDY4": "bw_point4",
    "BW_FM_PAD5": "pad5",
    "BW_FROT7": "frot7",
}
loaded = {flag: load(name) for flag, name in providers.items() if os.getenv(flag)}
if os.getenv("BW_PM") == "1":
    pack = load("bw_pack8")
print("BW_LOADED", base, sorted(loaded), flush=True)
