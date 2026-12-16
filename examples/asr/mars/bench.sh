#!/usr/bin/env bash
# Run serially on one idle card, inside pepe (bash, not sh).
set -eo pipefail
source "$ASR_WORK/lm/examples/asr/mars/runtime.sh"
out=${ASR_RESULTS:-$ASR_WORK/logs}
mkdir -p "$out"
export ASR_FULL_GRID=${ASR_FULL_GRID:-1}
export ASR_REPEATS=${ASR_REPEATS:-5}
model=$1
layout=${ASR_TRANSPOSE:-}
[[ $model == q || $model == f ]]
for mode in 0 1; do
    export ASR_SHARE=$mode
    if [[ $model == f ]]; then export ASR_TRANSPOSE=${layout:-$((1-mode))}; fi
    tag=$out/$model-$mode
    echo "$(date -Is) $tag vLLM"
    python "$E/vbench.py" "$model" meeting > "$tag-v.log" 2>&1
    echo "$(date -Is) $tag InfiniLM"
    INFINIOPS_MARS_CASCADE=$mode ASR_ENC_GRAPH=1 python "$E/native.py" "$model" meeting > "$tag-i.log" 2>&1
    python "$E/mars/compare.py" "$tag-v.log" "$tag-i.log" "$tag.csv"
    count=12
    if [[ $ASR_FULL_GRID == 1 ]]; then count=35; fi
    [[ $(wc -l < "$tag.csv") == $((count+1)) ]]
done
unset ASR_SHARE
if [[ $model == f ]]; then export ASR_TRANSPOSE=${layout:-1}; fi
echo "$(date -Is) HTTP tests"
python "$E/mars/check_service.py" "$model" > "$out/$model-http.log" 2>&1
python "$E/check_batch.py" "$model" > "$out/$model-batch.log" 2>&1
