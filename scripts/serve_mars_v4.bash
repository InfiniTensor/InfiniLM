#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export INFINILM_NATIVE_DIR=${INFINILM_NATIVE_DIR:-/opt/infinilm/python}
export PYTHONPATH="$PWD/python:$INFINILM_NATIVE_DIR:$INFINILM_NATIVE_DIR/infinilm/_lib"
export OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export CC=/usr/bin/gcc CXX=/usr/bin/g++ COMPILER_PATH=/usr/bin
export V4_LOGS=${V4_LOGS:-/tmp/infinilm-mars-v4-$$}
mkdir -p "$V4_LOGS"
export V4_MODEL=${V4_MODEL:-/models/metax-tech/DeepSeek-V4-Flash-0731-W8A8}
export INFINILM_CHECKPOINT_PATH="$V4_MODEL"
profile=$(python3 scripts/deepseek_v4_profile.py "$V4_MODEL") || exit 2
[ "$profile" = dspark ] || { echo "Expected a DSpark checkpoint" >&2; exit 2; }
export V4_PORT=${V4_PORT:-18223}
export V4_MTP=${V4_MTP:-0}
export V4_EAGER=${V4_EAGER:-}
export GRAPH_FLAG=--enable-graph
if [ -n "$V4_EAGER" ]; then export GRAPH_FLAG=; fi
echo "Worker logs in $V4_LOGS"
exec pepe '
site="$ROOT/opt/conda/lib/python3.10/site-packages"
echo $$ >"$V4_LOGS/0.pid"
exec "$ROOT/lib64/ld-linux-x86-64.so.2" --library-path "$LIBS:$site:$site/hcoplib:$INFINILM_NATIVE_DIR/infinilm/_lib" "$ROOT/opt/conda/bin/python" -u "$PWD/python/infinilm/server/inference_server.py" --model "$V4_MODEL" --port "$V4_PORT" --host 127.0.0.1 --tp 8 --device mars --enable-paged-attn --disable-prefix-caching --max-batch-size 16 --block-size 256 --num-blocks 512 --max-cache-len 8192 --temperature 0 $GRAPH_FLAG >"$V4_LOGS/0.log" 2>&1
'
