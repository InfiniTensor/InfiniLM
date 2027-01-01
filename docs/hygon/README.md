# 海光 BW1000 部署与验证

**从这里开始。** 在同一台 8 卡 BW1000 上依次运行八套服务、三套 W8A8 困惑度评分和五个 BF16 模型的双端吞吐对比。首次使用请按第 1 至 5 节顺序执行。每组计时前会用同一批输入预热。

| 文档 | 解决的问题 |
|---|---|
| [环境与输入准备](bw1000-environment.md) | 宿主机、容器、HCU 软件、VideoNSA 注册、权重和离线资源 |
| 本页 | 固定版本、编译安装、统一入口、结果文件和故障处理 |
| [功能与精度](bw1000-multimodel-validation.md) | W8A8 启动、问答检查、语料校验、PPL 计分及历史差异 |
| [五模型性能](bw1000-five-models.md) | 两端启动参数、25 组明细、短请求稳定性和适用范围 |

**验证状态。** 本次只整理代码、脚本、文档和既有数据，尚未运行新的自动化流程或在另一台服务器验收。第 6 至 8 节是 2027-01-01 在 bw1000-28 的历史实测。汇总按模型使用各自最近一次数据。Qwen3-30B 来自尾页优化后的专项复测，其余四个模型来自此前的全量对比。

| BF16 模型 | 有实测记录且全部达标的配置 | 含复测最低领先 | 数据阶段 |
|---|---:|---:|---|
| FM9G-80B | 5/5 | +27.46% | 全量 |
| Qwen3-30B-A3B | 5/5 | +62.70% | 专项 |
| Qwen3-235B-A22B | 5/5 | +28.59% | 全量 |
| Mamba-1.4B | 5/5 | +25.51% | 全量 |
| VideoNSA | 5/5 | +106.84% | 全量 |

上述 25 个配置跨两个阶段。请以目标服务器生成的 `summary.md` 判断本机结果。查看[主测数据](results/performance.csv)、[短请求数据](results/stability.csv)、[三套 W8A8 PPL](results/ppl.csv)。

## 1. 环境与输入

先按[环境文档第 1、2 节](bw1000-environment.md#1-硬件和软件基线)准备设备、授权镜像和挂载。在容器的 `/work` 下检出源码。原始权重目录放在 `SOURCE_MODELS` 下，默认 `/models`。第 4 节创建供服务读取的 `MODEL_ROOT`。权重、图片和编码文件均需单独提供。VideoNSA 仅测文本和单图。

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

在空目录中执行。以下两种检出方式任选其一。部署基线为 [901b0f4b](https://github.com/InfiniTensor/InfiniLM/commit/901b0f4b5ebf07e0e0449335b12f29510f5a7518)，其后的文档提交只更新说明和数据。下方命令在运行文件相同时保留文档提交。若分支后来有其他代码变动，则切回该代码基线，此时请在浏览器保留本指南。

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
code=901b0f4b5ebf07e0e0449335b12f29510f5a7518
# 仅文档与历史结果变化时保留检出的文档，运行文件改变时切回指定版本
if ! git diff --quiet "$code" HEAD -- . ':(exclude)docs/hygon' ':(exclude)examples/hygon_bw1000/README.md'; then
  git switch --detach "$code"
fi
git rev-parse HEAD
mirror=()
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

根据[环境文档第 3 节](bw1000-environment.md#3-依赖与-videonsa)准备依赖。打开新终端时从仓库根目录加载 [env.sh](../../examples/hygon_bw1000/env.sh)。自定义工作区、权重和输入路径应在加载前导出。使用独立的 VideoNSA 副本时须在加载后设置 PYTHONPATH。以下各节共用同一个 Bash 终端。

```bash
set -eo pipefail
cd /work/InfiniLM
source examples/hygon_bw1000/env.sh
if [[ -d "$BW_WORK/vllm-native/vllm" ]]; then export PYTHONPATH="$BW_WORK/vllm-native"; fi
bash "$BW/check_env.sh"
mkdir -p "$BW_WORK"
BUILD_JOBS=32 bash "$BW/install.sh" "$INFINI_ROOT" 2>&1 | tee "$BW_WORK/install.log"
```

[安装脚本](../../examples/hygon_bw1000/install.sh)要求安装前缀为空或不存在，依次构建 InfiniRT、默认及两个模型专用 InfiniCCL、InfiniOps、InfiniLM 运行库、Python 扩展和 [HIP 内核](../../examples/hygon_bw1000/build_kernels.sh)。安装完成时出现 `KERNELS_INSTALLED` 和 `Installed BW1000 service`。重建时改用空前缀。降低 BUILD_JOBS 可以限制部分构建的并行度。

需要单独检查贪心候选、分页回退和 Mamba 状态时，在服务启动前执行下列命令。它们独立于第 5 节的服务流程。

```bash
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

先核对[资源清单](bw1000-environment.md#4-资源清单)。准备脚本使用独立目录，已有完整视图时直接复用，切勿对重建前的旧模型链接盲目复用。以下离线示例包括完整的 vLLM 参考权重转换。

```bash
bash "$BW/prepare_models.sh"
python "$BW/prepare_wikitext.py" --source "$BW_INPUTS/wikitext-2-raw-test.txt"
```

如只需 InfiniLM，可改用 `bash "$BW/prepare_models.sh" --infini-only` 跳过 vLLM 视图。仅对话和吞吐不使用 PPL 语料。可联网的语料准备方式见[评分说明](bw1000-multimodel-validation.md#复测命令)。

## 5. 串行验收

不要同时启动手工服务。两个引擎使用同一台机器的相同设备，服务仅监听回环地址。为每次运行指定**尚不存在**的输出目录。

```bash
runs=$(mktemp -d "$BW_WORK/results.XXXXXXXX")
echo "$runs"
python -u "$BW/run_validation.py" --all --short-repeats 5 --output "$runs/full"
```

[统一入口](../../examples/hygon_bw1000/run_validation.py)依次检查八套 InfiniLM 服务、三套完整 PPL、五个 BF16 模型的双端性能。每次启动前检查空闲卡和端口，服务就绪后核对模型 ID，InfiniLM 另记录进程实际加载的库。每套服务完成后检查健康状态、退出并等待显存释放。每个性能模型先跑 vLLM，再跑 InfiniLM。默认单服务启动超时为 1800 秒，慢速文件系统可调高 `--startup-timeout`。

如需分阶段运行，可改用下列独立命令。最后一条只测 Qwen3-30B，三轮均重启两端服务。

```bash
python -u "$BW/run_validation.py" --smoke --output "$runs/smoke"
python -u "$BW/run_validation.py" --ppl --output "$runs/ppl"
python -u "$BW/run_validation.py" --performance --short-repeats 5 --output "$runs/perf"
python -u "$BW/run_validation.py" --performance --models qwen3-30b \
  --rounds 3 --short-repeats 5 --output "$runs/q30"
```

| 输出 | 含义 |
|---|---|
| `run.json`、`assets.json` | 源码、主机、扩展摘要、资源和测试计划 |
| `smoke/<key>/` | 每个服务的 server.log、libs.txt 及四条实际回答 talk.json |
| `ppl/<key>/`、`ppl.csv` | 评分日志、窗口、有效词元、NLL 和 PPL |
| `round-1/<key>/` | 双端原始响应、预热和服务日志；Qwen3-30B 另有共享前缀与编号检查 |
| `performance.csv` | 每轮 25 组主测、5 组独立短请求复测、25 次追加测量，共 55 行 |
| `stability.csv` | 上述数据中全部 16×128，每轮 35 行，含主测 |
| `summary.md` | 对话、PPL、各配置最低和中位领先幅度、缺失项及未达标记录 |

报告可用 `python "$BW/summarize.py" "$runs/full"` 从保存的原始文件重新生成，无需再次请求模型。汇总命令返回 0 表示所选检查通过，1 表示至少一项吞吐未严格超过 1.20 倍，2 表示记录不完整或无效。PPL 仅核对计分及窗口数量。服务或输入异常会中断执行，请检查 `error.txt`、`server.log`、`bench.log` 或 `score.log`，修复后使用新目录。原始输出包含主机、目录和回复信息，对外分享前请检查。

只排查单模型对话时，可在其他服务退出后执行以下命令。VideoNSA 需加 `--image "$BUS_JPEG"`。

```bash
python -u "$BW/smoke.py" "$(mktemp -d "$BW_WORK/one.XXXXXXXX")" qwen3-30b
```

## 6. 本轮复现记录

以下为历史验证记录，保留当时的构建基线和实测回答。

2027-01-01 在 bw1000-28 上从空目录重新检出。GitHub 直连克隆超时，使用本机 Git 对象缓存，通过 `--no-local` 克隆主仓库并重新检出锁定的子模块。随后从 GitHub 执行 `git fetch`，核对 `FETCH_HEAD` 与本地 `HEAD` 均为 [29ffcdcc](https://github.com/InfiniTensor/InfiniLM/commit/29ffcdcc66400093945a5c2f4228257d6b361dd4)。当时使用的检查脚本与说明不改变构建源码。使用空安装前缀，部分大权重在启动前或加载过程中预读进文件系统缓存，本轮不测加载时延。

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

## 7. 尾页优化前的 PPL 与性能复测

- [三套 W8A8 全量 PPL](bw1000-multimodel-validation.md#w8a8-全量-ppl-复测)共 899 个窗口。FM9G 为 15.1754，Qwen3-235B 为 5.8969，DeepSeek 为 4.9118。两套 TP8 模型首窗复算的总 NLL 有波动。
- [BF16 双端性能](bw1000-five-models.md#5-性能对比)首轮 25/25 组主测逐组超过 20%，最低为 Qwen3-30B 的 16×128（+24.67%）。5 组额外短请求复测中 4 组通过，Qwen3-30B 为 +16.09%。计入追加两轮后，Qwen3-30B 的 16×128 仅 1/6 次超过 20%。其余 24 个配置在各自已测轮次都达标。
- [逐组数据](bw1000-retest-20270101.csv)保留每轮的耗时、吞吐、领先幅度、判断结果及输入 ID 摘要。完整服务日志和模型输出未纳入仓库。

## 8. Qwen3-30B 短提示词优化

[专项复测](bw1000-five-models.md#6-qwen3-30b-短提示词复测)在第 7 节的安装副本上更新 Python 调度和缓存逻辑，并启用 Qwen3-30B 的短提示词尾页复用。按文档预热后，16×128 在 3 轮共 21 次测量中逐次领先 vLLM 62.70%–83.61%。其他四组 Qwen3-30B 主测也逐次超过 20%。其余模型仍引用第 7 节结果。详见[逐次数据](bw1000-qwen3-30b-tail-replay.csv)。
