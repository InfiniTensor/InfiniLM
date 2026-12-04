#!/usr/bin/env bash
set -euo pipefail
source_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
out_dir="${1:-$source_dir/build}"
neuware_home="${NEUWARE_HOME:-/usr/local/neuware}"
compiler="${CNCC:-$neuware_home/bin/cncc}"
mkdir -p -- "$out_dir"
"$compiler" -O3 --bang-mlu-arch=mtp_613 -fPIC -shared -std=c++17 \
    -I"$neuware_home/include" -L"$neuware_home/lib64" \
    "$source_dir/kernels/m10_qdq_kernels_v5.mlu" -lcnrt \
    -o "$out_dir/libm10_qdq_v5.so"
