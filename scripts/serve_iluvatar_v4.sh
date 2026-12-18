#!/usr/bin/env bash
# Run from a CoreX container with eight visible BI-V150 devices.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
profile=$(python3 "$root/scripts/deepseek_v4_profile.py" "${1:?Pass a model directory}")
[[ $profile == packed_int4 ]] || { echo "Expected a packed INT4 checkpoint" >&2; exit 2; }
export INFINILM_V4_PROFILE=$profile
export PYTHONPATH="$root/python:${PYTHONPATH:-}"
export INFINILM_MAX_NUM_BATCHED_TOKENS="${INFINILM_MAX_NUM_BATCHED_TOKENS:-4096}"
model=$1
shift
for option in "$@"; do
    if [[ $option == --enable-deepseek-v4-mtp ]]; then
        export INFINILM_MTP_GRAPH_C8=1 INFINILM_MTP_GRAPH_C3_DRAFT_PACKED=1
        export INFINILM_MTP_GRAPH_PACKED_SHARED_EXPERT_CONSTANTS=1
    fi
done
exec python3 -u "$root/python/infinilm/server/inference_server.py" \
    --model="$model" --device=iluvatar --moe-ep-backend=disabled \
    --tp=8 --pp=1 --ep=1 --disable-prefix-caching --backend=infinilm --attn=paged-attn --enable-paged-attn \
    --block-size=256 --num-blocks="${V4_BLOCKS:-64}" --max-cache-len=8192 \
    --max-batch-size=16 --max-new-tokens=4096 --weight-load-mode=async \
    --ignore-eos --enable-graph --host=127.0.0.1 "$@"
