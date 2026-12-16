# Source in a CANN container. Select a free card with ASCEND_RT_VISIBLE_DEVICES.
: "${ASR_WORK:?}" "${ASCEND_RT_VISIBLE_DEVICES:?}"
source /usr/local/Ascend/cann/set_env.sh
export INFINI_ROOT=$ASR_WORK/prefix BUILD_DIR=$ASR_WORK/build
export INFINILM_CXX11_ABI=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTHON_INCLUDE_DIR=$(python -c 'import sysconfig; print(sysconfig.get_path("include"))')
export PYBIND11_INCLUDE=$(python -m pybind11 --includes | awk '{print substr($NF,3)}')
N=$ASR_WORK/lm
E=$N/examples/asr
G=$E/ascend
D=$N/build/linux/arm64/release
export PYTHONPATH=$D:$N/python:$ASR_WORK/deps:$E:$PYTHONPATH
torchdir=$(python -c 'import importlib.util as u; print(next(iter(u.find_spec("torch").submodule_search_locations)))')
export LD_LIBRARY_PATH=$D:$INFINI_ROOT/lib:/usr/local/Ascend/nnal/atb/latest/atb/cxx_abi_1/lib:$torchdir/lib:$LD_LIBRARY_PATH
export ASR_NO_TRACE=1 ASR_DEVICE=ascend ASR_FULL_GRID=1 ASR_REPEATS=5
export VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HUB_OFFLINE=1
export INFINILM_GRAPH_MAX_BLOCKS_PER_REQUEST=17 ASR_FIRST=1 ASR_CHUNK=32768
export ASR_WEIGHT_ROOT=$ASR_WORK/limited ASR_TRANSPOSE=1
unset INFINIOPS_ASCEND_ASR_FAI ASR_SHARE ASR_ENC_GRAPH ASR_EAGER
export INFINILM_GRAPH_BATCH_SIZES=1,2,4,8,16,32,64
cd "$ASR_WORK"
