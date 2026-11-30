#!/usr/bin/env bash
# Build the current checkout and its pinned SDK with the SM80 CPU/CUDA/Torch profile.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd -P)
cd "$repo"
build=$(realpath -m "${BUILD_DIR:?Set BUILD_DIR to an empty build directory outside the checkout.}")
export INFINI_ROOT="$build/prefix"
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$CUDA_HOME/bin:$PATH"
export XMAKE_GLOBALDIR="$build/xmake" XMAKE_ROOT=y
py=$(command -v python)
export INFINILM_CXX11_ABI
INFINILM_CXX11_ABI=$("$py" -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')
export TORCH_LIB
TORCH_LIB=$("$py" -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).parent / "lib")')
nccl=$("$py" -c 'from importlib.util import find_spec; print(next(iter(find_spec("nvidia.nccl").submodule_search_locations)))')
export LD_LIBRARY_PATH="$INFINI_ROOT/lib:$CUDA_HOME/lib64:$nccl/lib:$TORCH_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYBIND11_INCLUDE=${PYBIND11_INCLUDE:-$("$py" -c 'import pybind11; print(pybind11.get_include())')}
export PYTHON_INCLUDE_DIR
PYTHON_INCLUDE_DIR=$("$py" -c 'import sysconfig; print(sysconfig.get_path("include"))')
part="$repo/third_party/InfiniCore/submodules"
mkdir -p "$INFINI_ROOT/lib"
sampling=$("$py" -c 'from importlib.metadata import distribution; print(distribution("flashinfer-jit-cache").locate_file("flashinfer_jit_cache/jit_cache/sampling/sampling.so"))')
tvm_ffi=$("$py" -c 'from importlib.metadata import distribution; print(distribution("apache-tvm-ffi").locate_file("tvm_ffi/lib/libtvm_ffi.so"))')
install -m 644 "$sampling" "$tvm_ffi" "$INFINI_ROOT/lib/"
"$py" examples/bounded_hash/cuda_profile.py "$part/InfiniOps" "$build/operators.json"
component() {
    local name=$1
    shift
    cmake -S "$part/$name" -B "$build/$name" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="$INFINI_ROOT" -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCMAKE_CUDA_ARCHITECTURES=80 \
        -DCMAKE_CXX_FLAGS="-D_GLIBCXX_USE_CXX11_ABI=$INFINILM_CXX11_ABI" \
        -DCMAKE_CUDA_FLAGS="-D_GLIBCXX_USE_CXX11_ABI=$INFINILM_CXX11_ABI" -DAUTO_DETECT_DEVICES=OFF -DWITH_NVIDIA=ON "$@"
    cmake --build "$build/$name" --parallel "${JOBS:-12}"
    cmake --install "$build/$name"
}
component InfiniRT -DWITH_CPU=ON
component InfiniCCL -DAUTO_DETECT_BACKENDS=OFF -DWITH_NCCL=ON -DCUDAToolkit_ROOT="$CUDA_HOME" \
    -DNCCL_INC="$nccl/include" -DNCCL_LIB="$nccl/lib/libnccl.so.2"
component InfiniOps -DAUTO_DETECT_BACKENDS=OFF -DWITH_CPU=ON -DWITH_TORCH=ON -DWITH_LINKED=ON \
    -DINFINI_RT_ROOT="$INFINI_ROOT" -DPython_EXECUTABLE="$py" -DINFINI_OPS_OPS="$build/operators.json" \
    -DBUILD_NVIDIA_FLASH_INFERENCE=ON -DBUILD_NVIDIA_W4_MARLIN=ON \
    -DFETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON="$repo/third_party/json" "$@"
xmake f -y -m release --cxx11-abi="$INFINILM_CXX11_ABI"
xmake build -j "${JOBS:-12}" _infinilm
xmake install infinilm_runtime
xmake install _infinilm
cp "$INFINI_ROOT"/lib/{libinfinirt,libinfiniops,libinfiniccl,sampling,libtvm_ffi}.so python/infinilm/_lib/
