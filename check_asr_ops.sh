#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")"
source env.sh
nvcc --options-file /tmp/asr61/InfiniOps/src/CMakeFiles/infiniops.dir/includes_CUDA.rsp -DWITH_NVIDIA=1 -DWITH_CPU=1 -D_GLIBCXX_USE_CXX11_ABI=0 -arch=sm_80 -std=c++17 -O3 --shared -Xcompiler=-fPIC examples/asr/ops_test.cu -o /tmp/asr-test.so -L/tmp/asr61/lib -linfiniops -linfinirt
python examples/asr/check_ops.py
