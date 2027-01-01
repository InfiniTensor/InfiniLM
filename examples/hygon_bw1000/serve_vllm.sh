#!/usr/bin/env bash
set -eo pipefail
: "${BW_ASSETS:?Source env.sh and prepare models first}" "${MODEL_ROOT:?}" "${1:?Specify a profile}"
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
tp=8 maxlen=8448
extra=()
case "$1" in
  fm9g)
    model="$BW_ASSETS/fm9g"
    served=fm9g-80b
    maxlen=8192
    gmu=0.90
    extra=(--dtype bfloat16 --tokenizer "$BW_ASSETS/fm9g-tokenizer") ;;
  qwen3-30b)
    model="$MODEL_ROOT/Qwen3-30B-A3B-Instruct-2507"
    served=qwen3-30b-a3b-instruct
    gmu=0.92
    extra=(--dtype bfloat16) ;;
  qwen3-235b)
    model="$MODEL_ROOT/Qwen3-235B-A22B-Instruct-2507"
    served=qwen3-235b-a22b
    gmu=0.95
    extra=(--dtype bfloat16 --max-num-batched-tokens 2048) ;;
  mamba)
    model="$MODEL_ROOT/state-spaces_mamba-1.4B"
    served=mamba-1.4b
    tp=1
    gmu=0.40
    extra=(--no-enable-prefix-caching) ;;
  videonsa)
    model="$BW_ASSETS/videonsa"
    served=enxin-videonsa
    tp=1
    maxlen=16384
    gmu=0.60
    extra=(--max-num-batched-tokens 16384 --no-enable-chunked-prefill
           --no-enable-prefix-caching --chat-template "$model/chat_template.jinja") ;;
  *) echo "Unknown vLLM profile: $1" >&2; exit 2 ;;
esac
export HIP_VISIBLE_DEVICES=$(seq -s, 0 $((tp-1)))
exec vllm serve "$model" --served-model-name "$served" \
  --tensor-parallel-size "$tp" --max-model-len "$maxlen" \
  --max-num-seqs 16 --gpu-memory-utilization "$gmu" \
  --host 127.0.0.1 --port "${2:-21928}" "${extra[@]}"
