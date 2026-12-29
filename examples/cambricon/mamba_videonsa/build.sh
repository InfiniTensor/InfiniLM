#!/bin/bash
set -eu
cd "$(dirname "$0")"
neuware=${NEUWARE_HOME:-/usr/local/neuware}
for k in mamba state videonsa;do
 "$neuware/bin/cncc" -O3 --bang-mlu-arch="${CAMBRICON_ARCH:-mtp_592}" -fPIC -shared -std=c++17 -I"$neuware/include" "kernels/$k.mlu" -L"$neuware/lib64" -lcnrt -o "lib$k.so"
done
