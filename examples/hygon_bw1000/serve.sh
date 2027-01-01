#!/usr/bin/env bash
set -eo pipefail
k=${1:?Specify model key}
port=${2:-21929}
M=${MODEL_ROOT:-/data-aisoft/mechdancer/models}
cd "${INFINI_ROOT:?Set installation prefix}"
providers=$INFINI_ROOT/lib/infinilm_bw1000
export INFINI_RT_ROOT="$INFINI_ROOT" BW_LOAD=1 BW_SERIAL_POOL=1 BW_POINT=01
export PYTHONPATH="$providers:$INFINI_ROOT/python" LD_LIBRARY_PATH="$INFINI_ROOT/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset INFINILM_LOG_GRAPH_LOOKUP
export INFINILM_GRAPH_BATCH_SIZES=$(seq -s, 1 16)
export INFINILM_MAX_NUM_BATCHED_TOKENS=4096
tp=8; blocks=576; block=256; maxlen=8448; attn=(--attn flash-attn); extra=(); prefix=(--disable-prefix-caching)
case "$k" in
 mamba) model="$M/state-spaces_mamba-1.4B";tp=1;;
 videonsa) model="$M/Enxin_VideoNSA";tp=1; maxlen=16384; export INFINILM_MAX_NUM_BATCHED_TOKENS=16384 INFINILM_VIDEONSA_IMAGE_FLASH=1;extra+=(--image-max-pixels 602112);;
 qwen3-30b) model="$M/Qwen3-30B-A3B-Instruct-2507";prefix=();;
 fm9g) model="$M/FM9G_80B_SFT_MHA_qwen2";maxlen=8192;blocks=196;block=512;export INFINILM_GRAPH_MAX_BLOCKS_PER_REQUEST=16 INFINILM_GRAPH_BATCH_SIZES=1,4,8,12,16;prefix=();extra+=(--chunked-prefill-size 4096); export ROCBLAS_DEVICE_MEMORY_SIZE=67108864;;
 qwen3-235b) model="$M/Qwen3-235B-A22B-Instruct-2507";blocks=136;export INFINILM_GRAPH_MAX_BLOCKS_PER_REQUEST=33 INFINILM_GRAPH_BATCH_SIZES=1,4,16 ROCBLAS_DEVICE_MEMORY_SIZE=67108864;prefix=();
 ;;
 *) exit 2;;
esac

if [[ "$tp" == 8 ]];then
  export INFINICCL_TP8=ordered
  profile=qwen3
  if [[ "$k" == fm9g ]];then profile=fm9g;fi
  test -s "$INFINI_ROOT/$profile/lib/libinfiniccl.so"
  export LD_LIBRARY_PATH="$INFINI_ROOT/$profile/lib:$LD_LIBRARY_PATH"
fi
case "$k" in
  fm9g) ;;
  qwen3-*) export INFINILM_GRAPH_MAX_BLOCKS_PER_REQUEST=33 BW_MOE=1;;
  mamba) export BW_SCAN=1;;
  videonsa) export INFINILM_GRAPH_MAX_BLOCKS_PER_REQUEST=64;;
esac
source "$providers/$k.cfg"
export HIP_VISIBLE_DEVICES=$(seq -s, 0 $((tp-1)))
if [[ -n "${BW_RUN_DIR:-}" ]];then
  echo "$model" > "$BW_RUN_DIR/path"
  echo "$port" > "$BW_RUN_DIR/port"
  echo $$ > "$BW_RUN_DIR/pid"
fi
date -Is
echo "BATCHES=$INFINILM_GRAPH_BATCH_SIZES BUDGET=$INFINILM_MAX_NUM_BATCHED_TOKENS GRAPH_WIDTH=$INFINILM_GRAPH_MAX_BLOCKS_PER_REQUEST DEVICES=$HIP_VISIBLE_DEVICES"
set -x
exec python -u python/infinilm/server/inference_server.py --device hygon --model="$model" --tp "$tp" --moe-ep-backend disabled --host 127.0.0.1 --port "$port" --max-batch-size 16 --max-new-tokens 4096 --max-cache-len "$maxlen" --enable-paged-attn "${attn[@]}" --enable-graph "${prefix[@]}" --num-blocks "$blocks" --block-size "$block" "${extra[@]}"
