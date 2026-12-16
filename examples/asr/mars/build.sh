#!/usr/bin/env bash
set -ex
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HPCC_PATH=/opt/hpcc-3.9.0 INFINI_ROOT=$PWD/prefix XMAKE_ROOT=y INFINILM_CXX11_ABI=0 PYBIND11_INCLUDE=/opt/conda/lib/python3.10/site-packages/pybind11/include PYTHON_INCLUDE_DIR=/opt/conda/include/python3.10
export PATH=/opt/pepe-tools/cmake-3.31.6-linux-x86_64/bin:/opt/pepe-tools/src:/opt/conda/bin:$HPCC_PATH/bin:$HPCC_PATH/htgpu_llvm/bin:/usr/bin:/bin
export LD_LIBRARY_PATH=$INFINI_ROOT/lib:$HPCC_PATH/lib:$HPCC_PATH/htgpu_llvm/lib:/opt/conda/lib/python3.10/site-packages/torch/lib:/opt/htdriver/lib:$HPCC_PATH/ompi/lib:$HPCC_PATH/ucx/lib:$HPCC_PATH/htshmem/lib
export LIBRARY_PATH=$HPCC_PATH/lib HPCC_CLANG_PATH=$HPCC_PATH/htgpu_llvm/bin CUCC_PATH=$HPCC_PATH/tools/cu-bridge CUDA_PATH=$HPCC_PATH/tools/cu-bridge
S=$PWD/lm/third_party/InfiniCore/submodules
O=$S/InfiniOps
F="-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=$INFINI_ROOT -DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=0"
if [[ $1 == rt ]];then
cmake -S $S/InfiniRT -B rt $F -DWITH_MARS=ON -DWITH_CPU=ON -DINFINI_RT_BUILD_TESTING=OFF
cmake --build rt -j24 --target install
fi
if [[ $1 == rt || $1 == ops ]];then
cmake -S $O -B ops $F -DCMAKE_C_COMPILER=$O/scripts/htcc_wrapper.sh -DCMAKE_CXX_COMPILER=$O/scripts/htcc_wrapper.sh -DCMAKE_SHARED_LINKER_FLAGS=-lruntime_cu -DCMAKE_EXE_LINKER_FLAGS=-lruntime_cu -DWITH_MARS=ON -DWITH_CPU=OFF -DWITH_TORCH=ON -DWITH_LINKED=OFF -DGENERATE_OPERATOR_CALL_INSTANTIATIONS=ON -DGENERATE_PYTHON_BINDINGS=OFF -DINFINI_OPS_OPS=$O/scripts/configs/infiniops_ops_mars_llama.json -DINFINI_OPS_TORCH_OPS=argmax -DPython_EXECUTABLE=/opt/conda/bin/python -DINFINI_RT_ROOT=$INFINI_ROOT
cmake --build ops --target infiniops -j32
cmake --install ops
fi
if [[ $1 != lm ]];then
cmake -S $S/InfiniCCL -B ccl $F -DAUTO_DETECT_DEVICES=OFF -DWITH_OMPI=OFF -DWITH_MPICH=OFF -DINFINI_RT_ROOT=$INFINI_ROOT
cmake --build ccl --target install -j24
fi
cd lm
export XMAKE_PROGRAM_FILE=/opt/pepe-tools/src/xmake HOME=/root
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/opt/conda/lib
/opt/pepe-tools/src/xmake f -y -m release --cxx11-abi=0
/opt/pepe-tools/src/xmake -j32 _infinilm
