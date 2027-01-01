#!/usr/bin/env bash
# Run in a DTK shell with an empty installation prefix. Each CCL variant has
# its own SONAME search directory. Only the matching profile selects it.
set -eo pipefail
src=$(dirname "$(realpath "$0")")
LM=$(realpath "$src/../..")
root=$(realpath -m "${1:?Specify an empty installation directory}")
mkdir -p "$root"
if [[ -n "$(ls -A "$root")" ]]; then echo "Nonempty prefix: $root" >&2; exit 2; fi
export DTK_ROOT=${DTK_ROOT:-/opt/dtk} HYGON_ARCH=gfx936 INFINILM_CXX11_ABI=1
export INFINI_ROOT="$root" INFINI_RT_ROOT="$root" PYTHONDONTWRITEBYTECODE=1
export LD_LIBRARY_PATH="$root/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$LM/python"
core="$LM/third_party/InfiniCore"
OP="$core/submodules/InfiniOps"
CCL="$core/submodules/InfiniCCL"
jobs=${BUILD_JOBS:-16}
mkdir "$root/build"
cd "$root/build"
base=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_LIBDIR=lib -DAUTO_DETECT_DEVICES=OFF
      -DWITH_HYGON=ON -DHYGON_ARCH=gfx936 -DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=1)
cmake -S "$core/submodules/InfiniRT" -B rt "${base[@]}" -DCMAKE_INSTALL_PREFIX="$root" -DWITH_CPU=ON
cmake --build rt -j "$jobs"
cmake --install rt
for profile in off fm9g qwen3; do
  dest="$root/$profile"
  if [[ "$profile" == off ]]; then dest="$root"; fi
  cmake -S "$CCL" -B "$profile" "${base[@]}" -DCMAKE_INSTALL_PREFIX="$dest" \
    -DAUTO_DETECT_BACKENDS=OFF -DWITH_NCCL=ON -DWITH_OMPI=OFF -DBUILD_EXAMPLES=OFF \
    -DCMAKE_CXX_COMPILER="$DTK_ROOT/bin/hipcc" -DDTK_ROOT="$DTK_ROOT" -DINFINICCL_BW1000_PROFILE="$profile"
  cmake --build "$profile" -j "$jobs"
  cmake --install "$profile"
done
cmake -S "$OP" -B ops "${base[@]}" -DCMAKE_INSTALL_PREFIX="$root" -DWITH_CPU=ON -DWITH_TORCH=ON -DWITH_LINKED=ON \
  -DINFINI_OPS_OPS="$OP/scripts/configs/ops_hygon_infinilm_multimodel.json" -DINFINI_RT_ROOT="$root" \
  -DINFINI_OPS_TORCH_COMPILE_JOBS=10 -DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON="$LM/third_party/json" \
  -DINFINIOPS_FETCH_HYGON_FLASHMLA=OFF -DINFINIOPS_HYGON_FLASHMLA_ROOT="$OP/third_party/flashmla_hygon"
cmake --build ops --target infiniops -j "$jobs"
cmake --install ops
cd "$LM"
xmake f -y -m release --cxx11-abi=1
xmake build -r -j "$jobs" _infinilm
xmake install infinilm_runtime
xmake install _infinilm
cp -a python "$root/python"
cp "$root"/lib/libinfini{ops,rt,ccl}.so "$root/python/infinilm/_lib/"
bash "$src/build_kernels.sh"
echo "Installed BW1000 service in $root"
