# 天数 ivcore11 构建

本分支通过 InfiniCore 固定 InfiniRT、InfiniCCL 和 InfiniOps 的版本。三个库安装到同一个目录，InfiniLM 使用 ABI 1，DeepSeek V4 的 ATen 库单独匹配 PyTorch 的 ABI。

在已安装 CoreX 5.0、Open MPI、CMake、Ninja、xmake 和 Python 依赖的 Bash 环境中执行。若 CoreX 安装在其他目录，请先设置 `CUDA_HOME`。各分支使用独立的终端和安装目录。

```bash
git clone -b support-iluvatar-inference https://github.com/InfiniTensor/InfiniLM.git InfiniLM
cd InfiniLM
git submodule update --init third_party/InfiniCore third_party/json third_party/spdlog
git -C third_party/InfiniCore submodule update --init submodules/InfiniRT submodules/InfiniCCL submodules/InfiniOps
```

## 安装 InfiniRT、InfiniCCL 和 InfiniOps

```bash
export CUDA_HOME=${CUDA_HOME:-/usr/local/corex}
export PATH="$CUDA_HOME/bin:/usr/local/openmpi/bin:$PATH"
export INFINI_ROOT="$PWD/build/iluvatar/sdk"
pkg=$(python3 -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
export LD_LIBRARY_PATH="$INFINI_ROOT/lib:$pkg/torch/lib:$CUDA_HOME/lib64:/usr/local/iluvatar/lib64:/usr/local/openmpi/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export INFINI_RT_ROOT="$INFINI_ROOT"
export CMAKE_PREFIX_PATH="$INFINI_ROOT:$CUDA_HOME:/usr/local/openmpi"
src=third_party/InfiniCore/submodules
common=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$INFINI_ROOT"
        -DWITH_ILUVATAR=ON -DILUVATAR_ARCH=ivcore11)
cuda=(-DCMAKE_CUDA_ARCHITECTURES=OFF -DCMAKE_CUDA_COMPILER_FORCED=ON)
build_sdk() {
    local name=$1
    shift
    cmake -S "$src/$name" -B "build/iluvatar/$name" "${common[@]}" "$@"
    cmake --build "build/iluvatar/$name" -j "${JOBS:-4}"
    cmake --install "build/iluvatar/$name"
}
build_sdk InfiniRT "${cuda[@]}" -DWITH_CPU=ON
build_sdk InfiniCCL "${cuda[@]}" -DCMAKE_CXX_COMPILER="$CUDA_HOME/bin/clang++" \
    -DWITH_NCCL=ON -DBUILD_EXAMPLES=OFF

# 补齐 InfiniLM 编译时引用的算子接口。
extra=(
    causal_conv1d chunk_gated_delta_rule clover_block_conv1d clover_coreset
    clover_live_mask clover_local_memory clover_mask_routes clover_merge_moe
    deepseek_moe fused_gated_delta_net_gating fused_qk_norm fused_qk_rms_norm layer_norm
    mamba_selective_scan matmul_weight_nz moe_append_shared_route moe_fused_gate pad
    per_tensor_dequant_i8
    per_tensor_quant_i8 quick_gelu recurrent_gated_delta_rule sum take topk_sigmoid
    rms_norm_gate_mul top_k_top_p_sampling_from_logits topk_softmax_shared_route
    trans_matmul_weight_nz tril triu upsample_bicubic2d upsample_bilinear2d
    w4_marlin_gemm w4_marlin_repack w4_marlin_parameters
)
# The pinned InfiniOps source declares the Mamba and causal-conv interfaces,
# but older snapshots omit their Iluvatar provider specializations.
bash scripts/prepare_iluvatar_infiniops.sh
build_sdk InfiniOps -DWITH_CPU=ON -DCMAKE_CXX_COMPILER=g++ \
    -DINFINI_RT_ROOT="$INFINI_ROOT" -DINFINI_OPS_EXTRA_INTERFACES="$(IFS=';'; echo "${extra[*]}")"
```

## 编译 InfiniLM 并检查 Python 扩展

```bash
export INFINILM_CXX11_ABI=1
export INFINILM_DSV4_ROOT="$PWD/build/iluvatar/aten"
cmake -S csrc/models/deepseek_v4/aten -B "$INFINILM_DSV4_ROOT" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DTORCH_ROOT="$pkg/torch" -DCOREX_ROOT="$CUDA_HOME" \
    -DTORCH_CXX11_ABI="$(python3 -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')"
cmake --build "$INFINILM_DSV4_ROOT" -j "${JOBS:-4}"
export LD_LIBRARY_PATH="$INFINILM_DSV4_ROOT:$LD_LIBRARY_PATH"
xmake f -y -m release --cxx11-abi=1
xmake build -j "${JOBS:-4}" _infinilm
xmake install infinilm_runtime
xmake install _infinilm
export PYTHONPATH="$PWD/python"
python3 -c 'from infinilm.lib import _infinilm; print(_infinilm.__file__)'
```
