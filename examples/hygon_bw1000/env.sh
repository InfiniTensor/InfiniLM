#!/usr/bin/env bash
# Source from Bash before building or running either service.
export BW="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export BW_REPO="$(cd "$BW/../.." && pwd)"
export BW_WORK="${BW_WORK:-$(dirname "$BW_REPO")/bw1000-work}"
export SOURCE_MODELS="${SOURCE_MODELS:-/models}"
export BW_INPUTS="${BW_INPUTS:-/inputs}"
export INFINI_ROOT="${INFINI_ROOT:-$BW_WORK/install}"
export INFINI_RT_ROOT="$INFINI_ROOT"
export BW_ASSETS="${BW_ASSETS:-$BW_WORK/prepared}"
export MODEL_ROOT="$BW_ASSETS/models" DS_ROOT="$BW_ASSETS/models"
export BUS_JPEG="${BUS_JPEG:-$BW_INPUTS/bus.jpg}"
export DS_ENCODER="${DS_ENCODER:-$BW_INPUTS/encoding_dsv4.py}"
export CORPUS="${CORPUS:-$BW_WORK/wikitext-2-raw-test.txt}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-$BW_WORK/vllm-cache}"
unset CC PYTHONPATH ROCR_VISIBLE_DEVICES INFINICCL_TP8 INFINILM_CHECKPOINT_PATH INFINILM_STEP_TIMERS
export DTK_ROOT="${DTK_ROOT:-/opt/dtk}"
source "$DTK_ROOT/env.sh" || return 1
export ROCM_PATH="$DTK_ROOT" CUDA_HOME="$DTK_ROOT/cuda/cuda"
export HYGON_ARCH=gfx936 INFINILM_CXX11_ABI=1
export PATH="$HOME/.local/bin:$DTK_ROOT/bin:$CUDA_HOME/bin:$PATH"
export CPLUS_INCLUDE_PATH="$CUDA_HOME/include:$DTK_ROOT/include"
export LIBRARY_PATH="$CUDA_HOME/lib64:$DTK_ROOT/lib"
SITE=$(python -c 'import sysconfig; print(sysconfig.get_path("platlib"))') || return 1
export LD_LIBRARY_PATH="$SITE/torch/lib:$SITE:$CUDA_HOME/lib64:$DTK_ROOT/lib:$DTK_ROOT/rccl/lib:$DTK_ROOT/hip/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
PYBIND11_INCLUDE=$(python -c 'import pybind11; print(pybind11.get_include())') || return 1
PYTHON_INCLUDE_DIR=$(python -c 'import sysconfig; print(sysconfig.get_path("include"))') || return 1
export PYBIND11_INCLUDE PYTHON_INCLUDE_DIR
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4
if [[ $(id -u) == 0 ]]; then export XMAKE_ROOT=y; fi
ulimit -c 0
