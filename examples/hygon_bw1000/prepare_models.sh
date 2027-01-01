#!/usr/bin/env bash
set -eo pipefail
: "${BW:?Source examples/hygon_bw1000/env.sh first}"
exec python -u "$BW/prepare_models.py" "$@"
