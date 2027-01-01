#!/usr/bin/env bash
# Start one W8A8 checkpoint using the default communication library.
set -eo pipefail
src=$(cd "$(dirname "$0")" && pwd)
cd "${INFINI_ROOT:?Set INFINI_ROOT to the installation prefix}"
export INFINI_RT_ROOT="$INFINI_ROOT" INFINILM_CXX11_ABI=1
export PYTHONPATH="$INFINI_ROOT/python" LD_LIBRARY_PATH="$INFINI_ROOT/lib:${LD_LIBRARY_PATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4
unset ROCR_VISIBLE_DEVICES INFINICCL_TP8 INFINILM_CHECKPOINT_PATH BW_LOAD
export INFINILM_GRAPH_BATCH_SIZES=1 INFINILM_MAX_NUM_BATCHED_TOKENS=1024
export INFINICORE_GRAPH_DEBUG=1 INFINILM_LOG_GRAPH_LOOKUP=1
port=${2:-21929}
tp=8
batch=1
extra=(--attn flash-attn --max-new-tokens 256 --max-cache-len 2048)
case "${1:?Specify fm8, q2358 or ds}" in
  fm8)
    model="${MODEL_ROOT:?}/FM9G_80B_SFT_MHA_qwen2_w8a8"
    tp=4
    export ROCBLAS_DEVICE_MEMORY_SIZE=67108864
    extra+=(--num-blocks 12 --block-size 512) ;;
  q2358)
    model="${MODEL_ROOT:?}/Qwen3-235B-A22B-Channel-INT8-w8a8"
    extra+=(--num-blocks 16 --block-size 256) ;;
  ds)
    model="${DS_ROOT:-${MODEL_ROOT:?}}/hygon_DeepSeek-V4-Flash-Channel-INT8-w8a8"
    test -r "$model/encoding/encoding_dsv4.py" || { echo "Missing DeepSeek encoder in $model" >&2; exit 1; }
    source "$src/../hygon_v4/graph_16x128.bash"
    unset INFINILM_GRAPH_BATCH_SIZES
    export INFINILM_DSV4_GRAPH_PLAN_LOG=1
    batch=16
    extra=(--num-blocks 512 --max-new-tokens 4096) ;;
  *) echo "Unknown W8A8 key: $1" >&2; exit 2 ;;
esac
export HIP_VISIBLE_DEVICES=$(seq -s, 0 $((tp-1)))
exec python -u python/infinilm/server/inference_server.py \
  --device hygon --model="$model" --tp "$tp" --moe-ep-backend disabled \
  --host 127.0.0.1 --port "$port" --max-batch-size "$batch" \
  --enable-paged-attn --enable-graph --disable-prefix-caching "${extra[@]}"
