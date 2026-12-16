#!/bin/bash
# Run inside pepe from a fresh process. The local weight cache is optional.
set -eo pipefail
cd "$(dirname "$0")"
source env.sh
case "$2" in q|f) ;; *) echo 'expected q or f' >&2; exit 2;; esac
case "$1" in
  vbench)
    if [[ $2 = f ]]; then export PYTHONPATH=$PWD/examples/asr/compat:$PYTHONPATH; fi
    ;;
  native|service|probe)
    default=/tmp/asr-compact
    export ASR_CHUNK=${ASR_CHUNK:-32768} ASR_FIRST=${ASR_FIRST:-1} INFINIOPS_ASR_LT=${INFINIOPS_ASR_LT:-1}
    if [[ $1 = native ]]; then export ASR_ENC_GRAPH=${ASR_ENC_GRAPH:-1}; fi
    prefix=${ASR_PREFIX:-$default}
    test -f "$prefix/infinilm/_lib/libinfiniops.so"
    export PYTHONPATH=$prefix:$PYTHONPATH LD_LIBRARY_PATH=$prefix/infinilm/_lib:$LD_LIBRARY_PATH
    export INFINILM_GRAPH_MAX_BLOCKS_PER_REQUEST=17
    ;;
  *) echo 'expected native, service, probe or vbench' >&2; exit 2;;
esac
program=$1
shift
exec python -u "examples/asr/$program.py" "$@"
