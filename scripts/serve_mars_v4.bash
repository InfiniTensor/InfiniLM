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
profile=$(python3 scripts/deepseek_v4_profile.py "$V4_MODEL") || exit 2
[ "$profile" = dspark ] || { echo "Expected a DSpark checkpoint" >&2; exit 2; }
export INFINILM_V4_PROFILE=$profile
export V4_PORT=${V4_PORT:-18223}
export V4_MTP=${V4_MTP:-0}
export V4_EAGER=${V4_EAGER:-}
echo "Worker logs in $V4_LOGS"
if ! command -v pepe >/dev/null || [ "${MARS_DIRECT_PYTHON:-0}" = 1 ]; then
    site=$(python3 -c "import sysconfig; print(sysconfig.get_path('platlib'))")
    export LD_LIBRARY_PATH="$INFINILM_NATIVE_DIR/infinilm/_lib:$site:$site/hcoplib:$site/torch/lib:${LD_LIBRARY_PATH:-}"
    echo $ >"$V4_LOGS/0.pid"
    exec python3 -u -m infinilm.llm.model_runner.mars_v4.serve "$V4_MODEL" \
        --port "$V4_PORT" --mtp "$V4_MTP" ${V4_EAGER:+--eager} >"$V4_LOGS/0.log" 2>&1
fi
exec pepe '
site="$ROOT/opt/conda/lib/python3.10/site-packages"
echo $$ >"$V4_LOGS/0.pid"
exec "$ROOT/lib64/ld-linux-x86-64.so.2" --library-path "$LIBS:$site:$site/hcoplib:$INFINILM_NATIVE_DIR/infinilm/_lib" "$ROOT/opt/conda/bin/python" -u -m infinilm.llm.model_runner.mars_v4.serve "$V4_MODEL" --port "$V4_PORT" --mtp "$V4_MTP" ${V4_EAGER:+--eager} >"$V4_LOGS/0.log" 2>&1
'
