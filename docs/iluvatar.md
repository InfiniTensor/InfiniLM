# 天数 ivcore11 构建

本分支使用 InfiniCore 内置的运行时、通信库和算子，依赖 ABI 0 的 CoreX PyTorch 和 ixformer。在子模块中执行 xmake 时用 `-P .` 指定项目目录，避免选中外层 InfiniLM。

在已安装 CoreX 5.0、Open MPI、xmake 和 Python 依赖的 Bash 环境中执行。若 CoreX 安装在其他目录，请先设置 `CUDA_HOME`。各分支使用独立的终端和安装目录。

```bash
git clone -b optimize-iluvatar-inference https://github.com/InfiniTensor/InfiniLM.git InfiniLM-iluvatar
cd InfiniLM-iluvatar
git submodule update --init third_party/InfiniCore third_party/json third_party/spdlog
git -C third_party/InfiniCore submodule update --init third_party/spdlog
```

## 安装 InfiniCore

```bash
export CUDA_HOME=${CUDA_HOME:-/usr/local/corex}
export PATH="$CUDA_HOME/bin:/usr/local/openmpi/bin:$PATH"
export INFINI_ROOT="$PWD/build/iluvatar/sdk"
pkg=$(python3 -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
export LD_LIBRARY_PATH="$INFINI_ROOT/lib:$pkg/torch/lib:$CUDA_HOME/lib64:/usr/local/iluvatar/lib64:/usr/local/openmpi/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export INFINILM_CXX11_ABI=0
export INFINICORE_IXFORMER_SO="$pkg/ixformer/libixformer.so"
test -r "$INFINICORE_IXFORMER_SO"
export LD_LIBRARY_PATH="$pkg/ixformer:$LD_LIBRARY_PATH"
python3 -c 'import torch; assert not torch._C._GLIBCXX_USE_CXX11_ABI'
(
    cd third_party/InfiniCore
    xmake f -P . -y -m release --iluvatar-gpu=y --iluvatar-arch=ivcore11 --cuda="$CUDA_HOME" \
        --cu="$CUDA_HOME/bin/clang++" --culd="$CUDA_HOME/bin/clang++" --cu-ccbin=/usr/bin/g++ \
        --aten=y --use-vendor-ops=y --ccl=y --graph=y --omp=n
    xmake build -P . -j "${JOBS:-4}" infinicore_cpp_api
    for target in infinicore_cpp_api infinirt infiniop infiniccl; do
        xmake install -P . -o "$INFINI_ROOT" "$target"
    done
    xmake build -P . -j "${JOBS:-4}" _infinicore
    xmake install -P . _infinicore
)
```

## 编译 InfiniLM 并检查 Python 扩展

```bash
xmake f -y -m release --cxx11-abi=0 --ivcore11-gate-decode=y
xmake build -j "${JOBS:-4}" _infinilm
xmake install _infinilm
xmake build dsv4_kernels
xmake install dsv4_kernels
export PYTHONPATH="$PWD/python:$PWD/third_party/InfiniCore/python"
python3 -c 'from infinicore.lib import _infinicore; from infinilm.lib import _infinilm; print(_infinicore.__file__, _infinilm.__file__)'
```
