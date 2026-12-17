#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/python:${INFINILM_NATIVE_DIR:-/opt/infinilm/python}"
export MASTER_ADDR=127.0.0.1 MASTER_PORT=${MASTER_PORT:-29325} WORLD_SIZE=8
export OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
export CC=/usr/bin/gcc CXX=/usr/bin/g++ COMPILER_PATH=/usr/bin
export V4_LOGS=${V4_LOGS:-/tmp/infinilm-mars-v4-$$}
mkdir -p "$V4_LOGS"
export V4_MODEL=${V4_MODEL:-/models/metax-tech/DeepSeek-V4-Flash-0731-W8A8}
profile=$(python3 scripts/deepseek_v4_profile.py "$V4_MODEL") || exit 2
[ "$profile" = dspark ] || { echo "Expected a DSpark checkpoint" >&2; exit 2; }
export INFINILM_V4_PROFILE=$profile
export V4_PORT=${V4_PORT:-18223}
export V4_MTP=${V4_MTP:-0}
export V4_EAGER=${V4_EAGER:-}
echo "Worker logs in $V4_LOGS"
exec pepe '
pids=()
cleanup() {
    for pid in "${pids[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
    wait
}
trap cleanup EXIT
trap "exit 143" TERM INT
for i in {0..7}; do
    export RANK=$i LOCAL_RANK=$i
    "$ROOT/lib64/ld-linux-x86-64.so.2" --library-path "$LIBS" "$ROOT/opt/conda/bin/python" -u -m infinilm.llm.model_runner.mars_v4.serve "$V4_MODEL" --port "$V4_PORT" --mtp "$V4_MTP" ${V4_EAGER:+--eager} >"$V4_LOGS/$i.log" 2>&1 &
    pids+=($!)
    echo $! >"$V4_LOGS/$i.pid"
done
wait -n
'
