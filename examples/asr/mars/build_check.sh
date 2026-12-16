#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HPCC_PATH=/opt/hpcc-3.9.0 INFINI_ROOT=$PWD/prefix XMAKE_ROOT=y INFINILM_CXX11_ABI=0 PYBIND11_INCLUDE=/opt/conda/lib/python3.10/site-packages/pybind11/include PYTHON_INCLUDE_DIR=/opt/conda/include/python3.10
export PATH=/opt/pepe-tools/cmake-3.31.6-linux-x86_64/bin:/opt/pepe-tools/src:/opt/conda/bin:$HPCC_PATH/bin:$HPCC_PATH/htgpu_llvm/bin:/usr/bin:/bin
export LD_LIBRARY_PATH=$INFINI_ROOT/lib:$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib:/opt/conda/lib/python3.10/site-packages/torch/lib:/opt/htdriver/lib:$HPCC_PATH/ompi/lib:$HPCC_PATH/ucx/lib:$HPCC_PATH/htshmem/lib
export LIBRARY_PATH=$HPCC_PATH/lib HPCC_CLANG_PATH=$HPCC_PATH/htgpu_llvm/bin CUCC_PATH=$HPCC_PATH/tools/cu-bridge CUDA_PATH=$HPCC_PATH/tools/cu-bridge
S=$PWD/lm/third_party/InfiniCore/submodules
O=$S/InfiniOps
cp lm/examples/asr/mars/kv_check.cpp .
$O/scripts/htcc_wrapper.sh -O2 -std=c++17 -D_GLIBCXX_USE_CXX11_ABI=0 -DWITH_MARS=1 -fPIC -shared -I$INFINI_ROOT/include -I$O/src -I$S/../third_party/json/include -I$HPCC_PATH/include -I$HPCC_PATH/tools/cu-bridge/include -L$INFINI_ROOT/lib -L$HPCC_PATH/lib kv_check.cpp -linfiniops -linfinirt -lruntime_cu -o kv_check.so
