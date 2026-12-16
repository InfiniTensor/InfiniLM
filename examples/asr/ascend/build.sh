#!/usr/bin/env bash
set -eo pipefail
N=$(cd "$(dirname "$0")/../../.." && pwd)
S=$N/third_party/InfiniCore/submodules
O=$S/InfiniOps
: "${INFINI_ROOT:?}"
: "${BUILD_DIR:?}"
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"
F=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$INFINI_ROOT" -DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=0 -DWITH_ASCEND=ON)
cmake -S "$S/InfiniRT" -B rt "${F[@]}" -DWITH_CPU=ON -DINFINI_RT_BUILD_TESTING=OFF
cmake --build rt -j16 --target install
cmake -S "$S/InfiniCCL" -B ccl "${F[@]}" -DWITH_HCCL=ON -DAUTO_DETECT_DEVICES=OFF -DWITH_OMPI=OFF -DWITH_MPICH=OFF -DINFINI_RT_ROOT="$INFINI_ROOT"
cmake --build ccl --target install -j16
cmake -S "$O" -B ops "${F[@]}" -DBUILD_ASCEND_CUSTOM=ON -DWITH_CPU=OFF -DWITH_TORCH=OFF -DWITH_LINKED=OFF -DGENERATE_OPERATOR_CALL_INSTANTIATIONS=ON -DGENERATE_PYTHON_BINDINGS=OFF -DINFINI_OPS_OPS="$O/scripts/configs/ops_ascend_asr.json" -DINFINI_RT_ROOT="$INFINI_ROOT"
cmake --build ops -j16 --target infiniops
cmake --install ops
cd "$N"
xmake f -y -m release --cxx11-abi=0
xmake -j16 _infinilm
