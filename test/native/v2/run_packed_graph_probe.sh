#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
so=(python/infinilm/v2/_native_v2*.so)
: "${INFINI_ROOT:?set the installed SDK prefix}"
c++ -std=c++17 -O2 -fPIC -shared -Wno-deprecated-declarations -DUSE_INFINIRT_GRAPH -I"${CUDA_HOME:-/usr/local/cuda}/include" \
    $(python -m pybind11 --includes) -Icsrc -I"$INFINI_ROOT/include" -I"$INFINI_ROOT/include/infiniccl" \
    -Ithird_party/json/single_include -Ithird_party/spdlog/include \
    test/native/v2/packed_graph_probe.cpp "${so[0]}" -Lbuild/linux/x86_64/release \
    -linfinilm_runtime -L"$INFINI_ROOT/lib" -linfinirt -linfiniops -o "$tmp/_packed_graph_probe.so"
runner=()
if [[ ${PACKED_PROBE_MEMCHECK:-0} == 1 ]]; then
    runner=(compute-sanitizer --tool memcheck --error-exitcode 42)
fi
PYTHONPATH="$tmp:${PYTHONPATH:-}" "${runner[@]}" python test/native/v2/packed_graph_probe.py "$@"
