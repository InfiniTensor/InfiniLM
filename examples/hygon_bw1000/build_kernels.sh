#!/usr/bin/env bash
# Build the opt-in Hygon extension for the active InfiniLM installation.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
root=${INFINI_ROOT:?Set INFINI_ROOT to the installed Hygon SDK}
dest="$root/lib/infinilm_bw1000"
mkdir -p "$dest"
build=$(mktemp -d "${TMPDIR:-/tmp}/bw-kernel-XXXXXXXX")
trap 'rm -rf -- "$build"' EXIT
cd "$src/kernels"
torch=$(python -c 'import sysconfig;print(sysconfig.get_path("platlib")+"/torch")')
dtk=${DTK_ROOT:-/opt/dtk}
common=(-std=c++17 -shared -fPIC)
host=(-D__HIP_PLATFORM_AMD__ "-I$dtk/include" "-I$dtk/hip/include")
jobs=()
hip() {
  hipcc -O3 "${common[@]}" --offload-arch=gfx936 "$1.hip" -o "$build/$2.so" &
  jobs+=($!)
}
hip scan bw_scan
hip experts bw_moe
hip route128 bw_small
hip stage bw_stage
hip page bw_page
hip qrope bw_qrope
hip point4 bw_point4
hip pad5 pad5
hip pack8 bw_pack8
hip frot7 frot7
g++ -O3 "${common[@]}" "${host[@]}" plan.cpp -L"$dtk/lib" -lrocblas -lamdhip64 -o "$build/plan.so"
g++ -O2 "${common[@]}" -DWITH_HYGON=1 -DWITH_CPU=1 -DINFINI_OPS_USE_OPERATOR_CALL_INSTANTIATIONS=1 \
  -I"$root/include" group.cpp -L"$root/lib" -linfiniops -linfinirt -o "$build/group.so"
g++ -O2 "${common[@]}" "${host[@]}" -D_GLIBCXX_USE_CXX11_ABI=1 -I"$torch/include" \
  bridge.cpp -L"$torch/lib" -L"$dtk/lib" -ltorch_hip -ltorch_cpu -lc10_hip -lc10 -lamdhip64 -o "$build/bridge.so"
for job in "${jobs[@]}";do wait "$job";done
install -m 755 "$build"/*.so "$dest/"
install -m 644 "$src"/{bw_load,verify8}.py "$src"/profiles/*.{plan,cfg} "$dest/"
echo KERNELS_INSTALLED
