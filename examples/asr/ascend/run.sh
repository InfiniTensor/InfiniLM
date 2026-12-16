#!/usr/bin/env bash
set -eo pipefail
source "$(dirname "$0")/runtime.sh"
mkdir -p final
m=${1:?q or f}
[[ $m == q || $m == f ]]
case "$2" in
  service)
    unset ASR_ENC_GRAPH ASR_SHARE INFINIOPS_ASCEND_ASR_FAI
    INFINILM_GRAPH_BATCH_SIZES=1,2,4,8,16 python "$E/mars/check_service.py" "$m" >"final/$m-http.log" 2>&1
    INFINILM_GRAPH_BATCH_SIZES=1,2,4,8 python "$E/check_batch.py" "$m" >"final/$m-batch.log" 2>&1
    ;;
  matrix)
    export ASR_SHARE=${3:?0 or 1}
    [[ $ASR_SHARE == 0 || $ASR_SHARE == 1 ]]
    log=final/$m-$ASR_SHARE
    (
      if [[ $m == f ]]; then export PYTHONPATH=$G/compat:$PYTHONPATH; fi
      python "$E/vbench.py" "$m" meeting
    ) >"$log-v.log" 2>&1
    unset INFINIOPS_ASCEND_ASR_FAI
    if [[ $m == f && $ASR_SHARE == 1 ]]; then export INFINIOPS_ASCEND_ASR_FAI=1; fi
    ASR_ENC_GRAPH=1 python "$E/native.py" "$m" meeting >"$log-i.log" 2>&1
    python "$E/mars/compare.py" "$log-v.log" "$log-i.log" "$log.csv"
    ;;
  *) exit 2 ;;
esac
