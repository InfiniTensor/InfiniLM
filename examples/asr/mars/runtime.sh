# Source inside pepe. ASR_WORK contains lm, weights, deps and runtime.
: "${ASR_WORK:?Set ASR_WORK to the absolute staging workspace on the host}"
export CC=/usr/bin/gcc CXX=/usr/bin/g++ PATH=/usr/bin:/bin:$PATH
E=$ASR_WORK/lm/examples/asr
export PYTHONPATH=$ASR_WORK/deps:$ASR_WORK/runtime/python:$E:${PYTHONPATH:-}
export ASR_DEVICE=mars ASR_MODEL_ROOT=$ASR_WORK/weights/models
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export INFINILM_GRAPH_MAX_BLOCKS_PER_REQUEST=17
export ASR_FIRST=${ASR_FIRST:-mars} ASR_CHUNK=${ASR_CHUNK:-32768}
export ASR_NO_TRACE=${ASR_NO_TRACE:-1}
cd "$ASR_WORK/weights" || return 1
