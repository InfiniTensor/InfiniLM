#!/usr/bin/env bash
# Run from a CoreX container with eight visible BI-V150 devices.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONPATH="$root/python/infinilm/llm/model_runner:${PYTHONPATH:-}"
export NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0 NCCL_IB_DISABLE=1
export NCCL_P2P_LEVEL=SYS
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
: "${CUDA_HOME:?Set CUDA_HOME to the CoreX SDK directory}"
PYTHON=${PYTHON:-python3}
ILUVATAR_ARCH=${ILUVATAR_ARCH:-ivcore11}
# The specialized runner imports vllm_iluvatar custom kernels directly.  The
# vLLM platform plugin recursively imports its logger during vLLM startup in
# this environment, so leave automatic plugin discovery disabled by default.
export VLLM_PLUGINS="${VLLM_PLUGINS-}"
build=$(mktemp -d)
trap 'rm -f "$build/libdsv4_kernels.so"; rmdir "$build"' EXIT
export INFINILM_DSV4_LIB="$build/libdsv4_kernels.so"
"$CUDA_HOME/bin/clang++" -O3 --cuda-gpu-arch="$ILUVATAR_ARCH" --cuda-path="$CUDA_HOME" -x ivcore \
    -std=c++17 -fPIC -shared "$root/csrc/models/deepseek_v4/iluvatar/deepseek_v4_kernels.cu" \
    "$root/csrc/models/deepseek_v4/iluvatar/select.cu" \
    -L"$CUDA_HOME/lib64" -lcudart -o "$INFINILM_DSV4_LIB"
"$PYTHON" -m torch.distributed.run --standalone --nproc-per-node=8 --module iluvatar_v4.serve "$@"
