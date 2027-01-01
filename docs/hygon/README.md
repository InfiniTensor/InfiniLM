# 海光 BW1000 部署与验证

本指南从空目录构建一套 InfiniLM，依次运行 5 个 BF16 服务和 3 个 W8A8 服务。所有服务只监听本机。建议先完成一次对话检查，再根据目的选择后续测试。

| 目标 | 入口 | 范围 |
|---|---|---|
| 重新部署并验证可用性 | 本页第 1 至 5 节 | 加载、健康检查、模型 ID、逐条回复、服务退出、显存释放 |
| 复现功能检查和 W8A8 PPL | [多模型功能与精度验证](bw1000-multimodel-validation.md) | 历史六模型、W8A8、DeepSeek-V4、逐词续写与评分 |
| 复现吞吐 | [五模型优化与性能对比](bw1000-five-models.md) | 五个 BF16 模型，25 组主测和 5 组短请求复测 |

## 1. 环境与输入

实测为一台 8 卡 BW1000（每卡约 64 GiB），Linux x86-64、gfx936、DTK 26.10、Python 3.12.12、PyTorch 2.11.0 HCU（C++11 ABI 1）、Transformers 5.23.0、tokenizers 0.23.3、vLLM HCU `0.28.1+das.29071fe.dtk2610`。构建使用 GCC 11.4、CMake 3.29、Ninja、xmake、hipcc 和 pybind11。

- 进入已安装上述组件且可访问 8 张卡的容器。使用 Bash 和独立的可写工作目录。五模型路径会加载 vLLM HCU 提供的部分算子，运行 InfiniLM 时也需要匹配的扩展。不要把旧版 InfiniLM 或旧安装前缀加入库搜索路径。
- `MODEL_ROOT` 下按下表存放已授权的模型目录。权重、编码文件和图片均需自行挂载。VideoNSA 只测文本和单张图片。DeepSeek 需要与权重匹配且来源可信的 `encoding/encoding_dsv4.py`，服务会加载这份 Python 文件。
- 一键串行检查要求 `rocm-smi --showmeminfo vram` 报告 8 张卡均空闲（本脚本按每张卡使用不超过 128 MiB 判断），本机端口 21929 空闲。单独手动启动时按下表使用对应卡数。

| 参数 | 权重目录 | TP | 主要配置 |
|---|---|---:|---|
| `fm9g` | `FM9G_80B_SFT_MHA_qwen2` | 8 | BF16，FM9G 通信库 |
| `qwen3-30b` | `Qwen3-30B-A3B-Instruct-2507` | 8 | BF16，64-token 页 |
| `qwen3-235b` | `Qwen3-235B-A22B-Instruct-2507` | 8 | BF16，分块预填充 |
| `mamba` | `state-spaces_mamba-1.4B` | 1 | BF16，循环状态，续写接口 |
| `videonsa` | `Enxin_VideoNSA` | 1 | BF16，文本与单图 |
| `fm8` | `FM9G_80B_SFT_MHA_qwen2_w8a8` | 4 | W8A8，FlashAttention |
| `q2358` | `Qwen3-235B-A22B-Channel-INT8-w8a8` | 8 | W8A8，EP 关闭 |
| `ds` | `hygon_DeepSeek-V4-Flash-Channel-INT8-w8a8` | 8 | W8A8，原生分页 MLA，FlashMLA，关闭 MTP |

## 2. 获取源码和固定依赖

在空目录中执行下列命令，之后均从 InfiniLM 根目录运行。复现本文服务检查时使用包含本指南及两个新启动与检查脚本的提交。下方记录的 `29ffcdcc` 是本轮构建的推理源码基线。若需重建历史版本，请先看[版本对照](bw1000-multimodel-validation.md#历史版本与复现范围)。

```bash
git clone --single-branch --branch feat-hygon/deepseek https://github.com/InfiniTensor/InfiniLM.git InfiniLM
cd InfiniLM
git rev-parse HEAD
```

不便直连 GitHub 时，可使用已同步、可信且包含完整子模块的 Git 工作树作为对象缓存。用下面的命令**替代**上方克隆步骤，先将 `GIT_CACHE` 设为该工作树的绝对路径。`--no-local` 将对象重新传输到新目录，不复制原目录工作文件。对照远端分支核验提交后再构建。

```bash
git clone --no-local --single-branch --branch feat-hygon/deepseek "${GIT_CACHE:?}" InfiniLM
cd InfiniLM
git remote set-url origin https://github.com/InfiniTensor/InfiniLM.git
git rev-parse HEAD
```

两种路径接下来执行相同命令。直连时保持 `GIT_CACHE` 未设置。缓存方式仅在本次命令中将已知上游 URL 指向对应的本地 Git 仓库。InfiniOps 将 FlashMLA 设为 `update = none`，所以要显式指定 `--checkout`。`ops-transformer` 是其他平台的可选项，可以保持未初始化。

```bash
set -eo pipefail
if [[ -n "${GIT_CACHE:-}" ]]; then
  paths=(third_party/{InfiniCore,json,spdlog} third_party/InfiniCore/submodules/{InfiniCCL,InfiniRT,InfiniOps})
  op=third_party/InfiniCore/submodules/InfiniOps
  paths+=("$op/.ci" "$op/third_party/flashmla_hygon" "$op/third_party/flashmla_hygon/csrc/hytlass")
  mirror=(-c protocol.file.allow=always)
  for path in "${paths[@]}"; do
    url=$(git -C "$GIT_CACHE/$path" remote get-url origin)
    mirror+=(-c "url.file://$GIT_CACHE/$path.insteadOf=$url")
  done
fi
git "${mirror[@]}" submodule update --init --recursive --jobs 5
OP="$PWD/third_party/InfiniCore/submodules/InfiniOps"
git "${mirror[@]}" -C "$OP" submodule update --init --checkout third_party/flashmla_hygon
git "${mirror[@]}" -C "$OP/third_party/flashmla_hygon" submodule update --init --checkout csrc/hytlass
git submodule status --recursive
git submodule foreach --quiet --recursive 'test "$(git rev-parse HEAD)" = "$sha1"'
test -f "$OP/third_party/flashmla_hygon/csrc/hytlass/CMakeLists.txt"
git status --short
```

检查最后一条命令没有工作区变更。本轮锁定 InfiniCore `447e94bf`、InfiniRT `15d12e8e`、InfiniCCL `ce361e72`、InfiniOps `45de419f`、FlashMLA `1cea2600`、hytlass `4fad709b`。以父仓库记录的 gitlink 为准，避免对子模块执行 `update --remote`。

## 3. 编译安装

保存下列环境脚本到仓库外。确认 `MODEL_ROOT` 与实际挂载位置相符。新终端均从仓库根目录执行 `source ../bw-env.sh`。安装前缀位于仓库同级目录，必须不存在或为空。重新构建时使用另一个空目录。

```bash
cat > ../bw-env.sh <<'ENV'
unset CC PYTHONPATH ROCR_VISIBLE_DEVICES INFINICCL_TP8 INFINILM_CHECKPOINT_PATH INFINILM_STEP_TIMERS
source /opt/dtk/env.sh
export DTK_ROOT=/opt/dtk ROCM_PATH=/opt/dtk CUDA_HOME=/opt/dtk/cuda/cuda
export HYGON_ARCH=gfx936 INFINILM_CXX11_ABI=1
export PATH="$HOME/.local/bin:$DTK_ROOT/bin:$CUDA_HOME/bin:$PATH"
export CPLUS_INCLUDE_PATH="$CUDA_HOME/include:$DTK_ROOT/include"
export LIBRARY_PATH="$CUDA_HOME/lib64:$DTK_ROOT/lib"
SITE=$(python -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
export LD_LIBRARY_PATH="$SITE/torch/lib:$SITE:$CUDA_HOME/lib64:$DTK_ROOT/lib:$DTK_ROOT/rccl/lib:$DTK_ROOT/hip/lib:${LD_LIBRARY_PATH:-}"
export PYBIND11_INCLUDE=$(python -c 'import pybind11; print(pybind11.get_include())')
export PYTHON_INCLUDE_DIR=$(python -c 'import sysconfig; print(sysconfig.get_path("include"))')
export INFINI_ROOT="$(dirname "$PWD")/bw1000-install"
export INFINI_RT_ROOT="$INFINI_ROOT"
export MODEL_ROOT=/data-aisoft/mechdancer/models
export BW="$PWD/examples/hygon_bw1000"
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4
if [[ $(id -u) == 0 ]]; then export XMAKE_ROOT=y; fi
ulimit -c 0
ENV
set -eo pipefail
source ../bw-env.sh
python -c 'import torch, vllm, transformers, tokenizers, pybind11; print(torch.__version__, vllm.__version__, transformers.__version__, tokenizers.__version__); assert torch.compiled_with_cxx11_abi()'
for tool in cmake ninja xmake hipcc g++; do command -v "$tool"; done
BUILD_JOBS=32 bash "$BW/install.sh" "$INFINI_ROOT"
```

[安装脚本](../../examples/hygon_bw1000/install.sh)依次编译 InfiniRT、三种 InfiniCCL、InfiniOps、InfiniLM 原生运行库和 Python 扩展，最后调用 [HIP 内核构建脚本](../../examples/hygon_bw1000/build_kernels.sh)。xmake 也在源码树的 `python/` 下写入扩展。安装成功时日志末尾有 `KERNELS_INSTALLED` 和 `Installed BW1000 service`。可按机器资源调低 `BUILD_JOBS`。

在空闲设备上运行以下检查。前两项检查贪心候选验证、分页与回退，后两项检查 Mamba 投影、残差、递归状态及回放。

```bash
set -eo pipefail
source ../bw-env.sh
python "$BW/tests/greedy.py"
python "$BW/tests/verification.py"
(
  cd "$INFINI_ROOT/lib/infinilm_bw1000"
  export HIP_VISIBLE_DEVICES=0 BW_SCAN4=1
  python "$BW/tests/mamba_decode.py"
  python "$BW/tests/trajectory.py"
)
```

## 4. 准备验证输入

把下面两处示例路径换成本机文件的绝对路径。如果 DeepSeek 目录已经包含编码文件，第二个变量可以省略。缺文件时通过独立的 `ds-view` 挂载权重链接。首次运行前确认该目录尚未被其他任务使用。

```bash
cat > ../bw-inputs.sh <<'ENV'
export BUS_JPEG=/path/to/bus.jpg
export DS_ENCODER=/path/to/encoding_dsv4.py
ds=hygon_DeepSeek-V4-Flash-Channel-INT8-w8a8
export DS_ROOT="$MODEL_ROOT"
if [[ ! -f "$MODEL_ROOT/$ds/encoding/encoding_dsv4.py" ]]; then
  test -f "${DS_ENCODER:?Set DS_ENCODER to the matching encoding_dsv4.py}"
  export DS_ROOT="$(dirname "$PWD")/ds-view"
  mkdir -p "$DS_ROOT/$ds/encoding"
  for file in "$MODEL_ROOT/$ds"/*; do
    [[ -f "$file" ]] && ln -sfn "$file" "$DS_ROOT/$ds/"
  done
  ln -sfn "$DS_ENCODER" "$DS_ROOT/$ds/encoding/encoding_dsv4.py"
fi
sha256sum "$DS_ROOT/$ds/encoding/encoding_dsv4.py" "$BUS_JPEG"
ENV
```

本轮图片 SHA-256 为 `3dd98506195e4c88400a8c546178480ca1267530b599f224ef06e0d610cfca83`，编码文件为 `bdbd57c132a1b3725042323d02b98b9d1df28e5f388f134399555d041f5055e0`。更换图片会改变图文回复。

## 5. 串行检查服务

```bash
set -eo pipefail
source ../bw-env.sh
source ../bw-inputs.sh
runs=$(mktemp -d ../bw-verify.XXXXXXXX)
echo "$runs"
python -u "$BW/smoke.py" "$runs" fm9g qwen3-30b qwen3-235b mamba videonsa fm8 q2358 ds --image "$BUS_JPEG"
```

[检查脚本](../../examples/hygon_bw1000/smoke.py)每次只启动一个服务，默认最多等待 1800 秒。依次检查 `/health`、`/v1/models`、四条请求、再次健康检查，最后向本次进程发送 SIGTERM 并等待显存释放。每个模型在 `"$runs/<参数>/"` 下保存 `server.log` 和 `talk.json`。若启动失败，先检查日志。某项失败会停止后续验证，排除问题后用新输出目录单独重跑。下面以 Qwen3-30B 为例。

```bash
source ../bw-env.sh
python -u "$BW/smoke.py" "$(mktemp -d ../bw-one.XXXXXXXX)" qwen3-30b
```

手工启动五个 BF16 服务见[优化版命令](bw1000-five-models.md#31-infinilm)。三个 W8A8 服务见[量化服务命令](bw1000-multimodel-validation.md#当前版本的-w8a8-服务)。不要在串行检查运行时另起服务。

## 6. 本轮复现记录

2027-01-01 在 bw1000-28 上从空目录重新检出。GitHub 直连克隆超时，使用本机 Git 对象缓存，通过 `--no-local` 克隆主仓库并重新检出锁定的子模块。随后从 GitHub 执行 `git fetch`，核对 `FETCH_HEAD` 与本地 `HEAD` 均为 [29ffcdcc](https://github.com/InfiniTensor/InfiniLM/commit/29ffcdcc66400093945a5c2f4228257d6b361dd4)。本次新增的检查脚本与说明不改变构建源码。使用空安装前缀，部分大权重在启动前或加载过程中预读进文件系统缓存，本轮不测加载时延。

- 重新编译并安装成功。四项回归检查均通过。Mamba 在 1、4、16 路各回放 128 步时，状态最大绝对差为 0，BF16 输出最大绝对差为 0.00048828125。
- 对照 `/proc/<pid>/maps` 检查每个服务实际加载的 InfiniRT、InfiniCCL、InfiniOps、InfiniLM 运行库和 Python 扩展，均位于本轮安装前缀。扩展 `_infinilm.cpython-312-x86_64-linux-gnu.so` 的 SHA-256 为 `38e574ee63136d9d9f6634c2c829852b8acd61ed194ab69fe0cd29a400ce6b55`。该摘要用于标识本轮制品，其他环境构建的二进制可能不同。
- 8 个服务依次通过。32 条请求均返回 HTTP 200 和非空正文，健康检查、正常退出与显存释放均通过。下表为实际回答开头，完整回复保存在各自的 `talk.json` 中。

| 参数 | 有效回复 | 示例 | 回复节选 |
|---|---:|---|---|
| `fm9g` | 4/4 | 中国首都 | 中国的首都是北京。 |
| `qwen3-30b` | 4/4 | 月相 | 月亮自己不会发光，它像一面镜子，反射太阳的光。因为月亮绕着地球转，我们从地球上看到它被照亮的部分不一样，所以月亮看起来就… |
| `qwen3-235b` | 4/4 | 月相 | 月亮自己不会发光，我们看到的是它反射的太阳光。因为月亮绕着地球转，它被太阳照亮的部分有时多、有时少，所以从地球上看起来就… |
| `mamba` | 4/4 | 英文故事 | A sailor is on a boat, and he finds a dog on the island. He … |
| `videonsa` | 4/4 | 图片 | 这张图片展示了一辆绿色和白色的公交车，上面有俄文标识，车身上写着“21”、“Солнечногорск”、“Пановс… |
| `fm8` | 4/4 | 景点追问 | 北京有许多著名的历史和文化景点。以下是其中三个著名景点： 1. 故宫 - 这是中国皇帝的皇家宫殿，拥有数百年历史，拥有宏… |
| `q2358` | 4/4 | 景点追问 | 北京的著名景点有：故宫、天安门广场、颐和园。 |
| `ds` | 4/4 | 景点追问 | 北京的著名景点包括故宫、天安门广场和长城。 |

DeepSeek 的专用解码计划记录 1 次捕获、260 次复用。三套 W8A8 权重的追问均延续了北京这一上下文，苹果题结果均为 36。最后一个服务退出后，8 张卡的显存占用均回到 2 MiB。

**结果边界。** 有效回复表示接口成功且正文非空。Mamba 的英文与中文首都续写命中 Paris 和北京，但将 17 + 25 答成 32，部分文本重复。FM9G BF16 对月相的解释存在事实错误。两项均为观察项。图片回复只检查可读性，不验证每个识别细节。本节只记录对话验证。后续全量评分与吞吐见下节，均未测流式时延。

若需排查启动失败，优先查看该模型的 `server.log`。加载大权重时可根据 `Processing: model-...` 判断进度，在慢速共享存储上可调高 `--startup-timeout`。若服务启动正常但回复检查失败，核对 `talk.json` 中的模型 ID、问题和实际回复，并确认权重及分词器与该配置匹配。

## 7. 同一安装版本的 PPL 与性能复测

- [三套 W8A8 全量 PPL](bw1000-multimodel-validation.md#w8a8-全量-ppl-复测)共 899 个窗口。FM9G 为 15.1754，Qwen3-235B 为 5.8969，DeepSeek 为 4.9118。两套 TP8 模型首窗复算的总 NLL 有波动。
- [BF16 双端性能](bw1000-five-models.md#5-性能对比)首轮 25/25 组主测逐组超过 20%，最低为 Qwen3-30B 的 16×128（+24.67%）。5 组额外短请求复测中 4 组通过，Qwen3-30B 为 +16.09%。计入追加两轮后，Qwen3-30B 的 16×128 仅 1/6 次超过 20%。其余 24 个配置在各自已测轮次都达标。
- [逐组数据](bw1000-retest-20270101.csv)保留每轮的耗时、吞吐、领先幅度、判断结果及输入 ID 摘要。完整服务日志和模型输出未纳入仓库。
