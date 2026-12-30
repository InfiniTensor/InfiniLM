#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONPATH="$root/scripts:${PYTHONPATH:-}"
# CoreX's Triton backend otherwise falls back to a non-existent host SDK path.
export TRITON_LIBDEVICE_PATH="${TRITON_LIBDEVICE_PATH:-/usr/local/corex-4.5.0/nvvm/libdevice/libdevice.compute_bi.10.bc}"
export TRITON_LIBCUDA_PATH="${TRITON_LIBCUDA_PATH:-/usr/local/corex-4.5.0}"
exec python3 "$root/scripts/vllm_iluvatar_compat.py" "$@"
