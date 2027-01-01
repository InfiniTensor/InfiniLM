#!/usr/bin/env bash
# Read-only preflight. Run after sourcing env.sh.
set -eo pipefail
: "${BW:?Source examples/hygon_bw1000/env.sh first}"
for tool in git cmake ninja xmake hipcc g++ rocm-smi vllm python; do command -v "$tool"; done
for node in /dev/kfd /dev/mkfd /dev/dri; do
  [[ -r "$node" ]] || { echo "Missing device $node" >&2; exit 1; }
done
for path in "$BW_WORK" "$SOURCE_MODELS" "$BW_INPUTS" "$BW_ASSETS" "$INFINI_ROOT"; do
  [[ "$path" = /* ]] || { echo "Use absolute paths: $path" >&2; exit 1; }
done
uname -r
if [[ -r /sys/module/hycu/version ]]; then cat /sys/module/hycu/version; fi
df -h /dev/shm /tmp "$BW_REPO"
rocm-smi --showmeminfo vram
python - <<'PY'
import os, sys, socket
from importlib.metadata import version
from pathlib import Path

if sys.version_info[:2] != (3, 12):
    raise SystemExit("Use Python 3.12 with the HCU wheels")
for row in (Path(os.environ["BW"]) / "requirements-hcu.txt").read_text().splitlines():
    if not row or row.startswith("#"):
        continue
    name, expected = row.split("==")
    installed = version(name)
    print(name, installed)
    if installed != expected:
        print("Reference version differs:", name, expected, file=sys.stderr)
for port in (21928, 21929):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
import torch
if not torch.compiled_with_cxx11_abi() or torch.cuda.device_count() != 8:
    raise SystemExit("Expected C++11 ABI 1 and eight visible devices")
for i in range(8):
    props = torch.cuda.get_device_properties(i)
    print(i, props)
    if not getattr(props, "gcnArchName", "").startswith("gfx936"):
        raise SystemExit("Expected gfx936")
from vllm import ModelRegistry
if "VideoNSAForConditionalGeneration" not in ModelRegistry.get_supported_archs():
    raise SystemExit("Install the matching native VideoNSA registration for vLLM")
PY
# Use the same extension paths and import order as bw_load.py in a fresh process.
python - <<'PY'
from pathlib import Path
import sysconfig
import torch
base = Path(sysconfig.get_path("platlib")) / "vllm"
for name in ("_C_stable_libtorch", "_moe_C_stable_libtorch"):
    path, = base.glob(name + ".*.so")
    torch.ops.load_library(str(path))
    print("Loaded", path)
PY
echo "Environment checks complete"
