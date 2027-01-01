# BW1000 五模型优化、部署与性能验收

2027-01-01 · `feat-hygon/deepseek` · Graph 解码 · BF16

**五个服务均通过对话检查。25 组主测和 5 组独立复测的输出吞吐全部超过 vLLM 的 1.20 倍。** 主测中余量最小的是 Mamba-1.4B 的 4×4096，InfiniLM 为 893.73 tok/s，vLLM 为 726.17 tok/s，领先 23.07%。

同一台 8 卡 BW1000 主机先运行 vLLM，再运行 InfiniLM。每次只启动一个服务，退出后检查显存释放。正式表格仅收录同机结果。本文使用 Instruct-2507 和下表列出的模型，其他权重及早期 W8A8 测试见[此前的多模型验证](bw1000-multimodel-validation.md)。

## 1. 五个模型分别优化了什么

| 模型与配置 | TP | 主要改动 | 服务参数 |
|---|---:|---|---|
| [FM9G-80B](../../examples/hygon_bw1000/profiles/fm9g.cfg) | 8 | 对齐 MLP 矩阵，融合旋转位置编码，重排并切分输出头，使用 FM9G 版归约 | 260 个 512-token 块，最大长度 8192，分块预填充 2048 |
| [Qwen3-30B-A3B](../../examples/hygon_bw1000/profiles/qwen3-30b.cfg) | 8 | 打包专家权重，按批量选择 MoE 内核，融合 QK 归一化与位置编码，直接使用 64-token 页 | 2304 个 64-token 块，最大长度 8448，每请求最多 132 页 |
| [Qwen3-235B-A22B](../../examples/hygon_bw1000/profiles/qwen3-235b.cfg) | 8 | 按专家分组计算，切分词嵌入与输出头，限制预填充预算以控制显存占用 | 512 个 256-token 块，最大长度 8448，分块预填充 1024 |
| [Mamba-1.4B](../../examples/hygon_bw1000/profiles/mamba.cfg) | 1 | 合并单步卷积和状态访问所需的布局处理，优化小批量时间步投影、向量化扫描，融合残差与归一化 | 最大长度 8448，BF16 计算，FP32 残差累加和 SSM 状态，关闭前缀缓存 |
| [VideoNSA](../../examples/hygon_bw1000/profiles/videonsa.cfg) | 1 | 图像注意力加速，复用解码页表，记录每条请求的页面归属，优化分组查询 | 576 个 256-token 块，最大长度 16384，图像上限 602112 像素，关闭前缀缓存 |

[服务入口](../../examples/hygon_bw1000/serve.sh)启用 Graph，最大并发 16，单请求最多生成 4096 个词元。注意力模型采用分页 KV 缓存和 FlashAttention，Mamba 使用循环状态。TP8 采用 `INFINICCL_TP8=ordered`。同一工作线程按流串行回放时可以共享注意力临时空间，不能将这一配置直接用于并发回放。

InfiniLM 负责 HTTP 服务、调度、模型执行和采样。[扩展加载器](../../examples/hygon_bw1000/bw_load.py)复用本机 vLLM HCU 的部分算子。对符合条件的贪心请求，[多词元验证](../../examples/hygon_bw1000/verify8.py)从各自历史中提出候选，再用目标模型验证。缓存复用比例与候选命中率会影响吞吐。

### 两处影响验收的调整

- Qwen3-30B 的 16×128 起初为 1617.01 对 1360.51 tok/s，只领先 18.85%。原来的 256-token 块无法缓存完整的短输入块。改为 64-token 页后，块数由 576 增至 2304，总容量仍为 147456 个词元。仅在 Hygon 的 4 个查询头、1 个 KV 头、头维度 128 且启用 `BW_SPLIT4` 的布局上开放此路径。随后重跑全部五组，16×128 提升到 1690.51 tok/s。正式表格使用这一整轮结果。
- Mamba 的 4 路解码直接读取步长 160 的投影输入中的前 128 个元素，减少数据复制。投影测试将填充区设为 NaN，连续回放 32 次。1、4、16 路分别重放 128 步时，扫描状态与未打包参考实现的最大绝对差为 0，BF16 输出最大绝对差为 0.00048828125。这些是算子检查，不能代替模型精度评测。

## 2. 编译安装

实测环境为 Linux、Hygon DTK 26.10、`gfx936`、Python 3.12、PyTorch 2.11.0 HCU、Transformers 5.23.0 和 tokenizers 0.23.3。vLLM 服务日志版本为 `0.28.1+das.29071fe.dtk2610`。先进入装有匹配 HCU 版 PyTorch 和 vLLM 的环境，准备 CMake、Ninja、xmake、G++、hipcc 和 pybind11。VideoNSA 要求 vLLM 已注册 `VideoNSAForConditionalGeneration`。

### 2.1 取出源码和固定依赖

从新的工作目录执行。已有检出可直接从仓库根目录执行子模块更新，保持 InfiniCore、InfiniRT、InfiniCCL、InfiniOps 与主仓库记录的版本一致。

```bash
git clone --branch feat-hygon/deepseek https://github.com/InfiniTensor/InfiniLM.git
cd InfiniLM
git submodule update --init --recursive
git submodule status --recursive
test -d third_party/InfiniCore/submodules/InfiniOps/third_party/flashmla_hygon/csrc
```

### 2.2 构建独立安装目录

以下命令使用 Bash。请在仓库根目录执行，安装前缀应为空。路径可按容器实际挂载点调整，服务和客户端终端需使用相同的基础环境变量。

```bash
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
export INFINI_ROOT="$HOME/bw1000-install"
export MODEL_ROOT=/data-aisoft/mechdancer/models
export BW="$PWD/examples/hygon_bw1000"
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
python -c 'import torch, vllm, transformers, tokenizers, pybind11; print(torch.__version__, vllm.__version__)'
command -v cmake ninja xmake hipcc
bash "$BW/install.sh" "$INFINI_ROOT"
```

[安装脚本](../../examples/hygon_bw1000/install.sh)先用 CMake 编译 InfiniRT、默认及两种 TP8 通信库和 InfiniOps，再用 xmake 构建并安装 InfiniLM 的运行库与 Python 扩展，最后运行 [HIP 扩展构建脚本](../../examples/hygon_bw1000/build_kernels.sh)。xmake 也会更新源码树的 Python 扩展。以 root 在容器内执行 xmake 时，按容器配置设置 `XMAKE_ROOT=y`。

### 2.3 运行回归检查

在空闲设备上执行。前两项检查贪心前缀、跨页边界和回退条件，后两项检查 Mamba 的投影、残差和状态路由。

```bash
python "$BW/tests/greedy.py"
python "$BW/tests/verification.py"
(
  cd "$INFINI_ROOT/lib/infinilm_bw1000" || exit 1
  export HIP_VISIBLE_DEVICES=0 BW_SCAN4=1
  python "$BW/tests/mamba_decode.py"
  python "$BW/tests/trajectory.py"
)
```

## 3. 启动和检查服务

### 3.1 InfiniLM

确认 `MODEL_ROOT` 下有下表对应的目录，包含模型配置、权重和 `tokenizer.json`。每次从新终端选择一条前台命令。完成测试后用 Ctrl+C 停止，执行 `rocm-smi --showmeminfo vram` 确认设备已释放，再启动下一个模型。

| 模型目录 | 启动命令 |
|---|---|
| `FM9G_80B_SFT_MHA_qwen2` | `bash "$BW/serve.sh" fm9g 21929` |
| `Qwen3-30B-A3B-Instruct-2507` | `bash "$BW/serve.sh" qwen3-30b 21929` |
| `Qwen3-235B-A22B-Instruct-2507` | `bash "$BW/serve.sh" qwen3-235b 21929` |
| `state-spaces_mamba-1.4B` | `bash "$BW/serve.sh" mamba 21929` |
| `Enxin_VideoNSA` | `bash "$BW/serve.sh" videonsa 21929` |

加载完成后在客户端终端检查服务，核对返回的模型 ID。

```bash
curl -fsS http://127.0.0.1:21929/health
curl -fsS http://127.0.0.1:21929/v1/models
```

### 3.2 vLLM 对照服务

以下函数保留对照端的显存预算、分块与缓存设置。在已加载 DTK 的 vLLM 环境中执行。FM9G 使用同一权重的分片副本及对应分词器，VideoNSA 使用已注册的模型目录和随附模板。两处路径需指向已准备好的本地文件，仓库不含权重、分词器或测试图片。

```bash
serve_vllm() (
  export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
  local tp=8 maxlen=8448 model served gmu
  local -a extra=()
  case "$1" in
    fm9g)
      model=/dev/shm/fm9g_qwen2_st
      served=fm9g-80b
      maxlen=8192
      gmu=0.90
      extra=(--dtype bfloat16 --tokenizer /dev/shm/fm9g_qwen2_st_tok) ;;
    qwen3-30b)
      model="$MODEL_ROOT/Qwen3-30B-A3B-Instruct-2507"
      served=qwen3-30b-a3b-instruct
      gmu=0.92
      extra=(--dtype bfloat16) ;;
    qwen3-235b)
      model="$MODEL_ROOT/Qwen3-235B-A22B-Instruct-2507"
      served=qwen3-235b-a22b
      gmu=0.95
      extra=(--dtype bfloat16 --max-num-batched-tokens 2048) ;;
    mamba)
      model="$MODEL_ROOT/state-spaces_mamba-1.4B"
      served=mamba-1.4b
      tp=1
      gmu=0.40
      extra=(--no-enable-prefix-caching) ;;
    videonsa)
      model=/workspace_vllm/models/Enxin_VideoNSA
      served=enxin-videonsa
      tp=1
      maxlen=16384
      gmu=0.60
      extra=(--max-num-batched-tokens 16384 --no-enable-chunked-prefill
             --no-enable-prefix-caching --chat-template "$model/chat_template.jinja") ;;
    *) return 2 ;;
  esac
  export HIP_VISIBLE_DEVICES=$(seq -s, 0 $((tp-1)))
  vllm serve "$model" --served-model-name "$served" \
    --tensor-parallel-size "$tp" --max-model-len "$maxlen" \
    --max-num-seqs 16 --gpu-memory-utilization "$gmu" \
    --host 127.0.0.1 --port 21928 "${extra[@]}"
)
serve_vllm qwen3-30b
```

最后一行可换为 `serve_vllm fm9g`、`serve_vllm qwen3-235b`、`serve_vllm mamba` 或 `serve_vllm videonsa`。客户端访问 `http://127.0.0.1:21928/v1/models` 确认服务就绪。

## 4. 正常说话验证和复测方法

[客户端](../../examples/hygon_bw1000/bench.py)从 `/v1/models` 读取服务 ID，先按[请求清单](../../examples/hygon_bw1000/requests.json)验证回答，再执行性能测试。以下以 Qwen3-30B 为例。其他模型按第 3.1 节替换 `key` 和 `dir`。两个引擎使用同一个 `tokenizer.json`，每轮使用新输出目录。在同一个客户端终端依次执行下列两段。

```bash
key=qwen3-30b
dir=Qwen3-30B-A3B-Instruct-2507
tok="$MODEL_ROOT/$dir/tokenizer.json"
runs=$(mktemp -d "$HOME/bw1000-$key.XXXXXX")
echo "$runs"
args=()
if [[ "$key" == videonsa ]]; then
  args=(--image "${BUS_JPEG:?Set BUS_JPEG to the same bus.jpg for both runs}")
fi
# 确认 vLLM 就绪后执行
python "$BW/bench.py" "$key" "$tok" "$runs/vllm" --port 21928 "${args[@]}"
```

等待上段成功结束。停止 vLLM，确认显存释放，再用第 3.1 节命令启动对应的 InfiniLM 服务。保持客户端的 `runs` 等变量不变。

```bash
python "$BW/bench.py" "$key" "$tok" "$runs/infinilm" --port 21929 "${args[@]}"
if [[ "$key" == qwen3-30b ]]; then
  python "$BW/tests/shared_prefix.py" "$runs/infinilm" --port 21929
fi
python "$BW/compare.py" "$runs/infinilm" "$runs/vllm"
```

两端的 `talk.json` 记录逐条回复。`svc-main-*.json` 和 `svc-retest-*.json` 保留用时、输入摘要和各请求输出。`perf5_results.json` 汇总每组指标。[对比脚本](../../examples/hygon_bw1000/compare.py)检查两端的对话状态、模型、批量、长度、输入摘要与吞吐计算，任一主测或复测未超过 20% 时返回非零退出码。

### 4.1 验收条件与实际回答

每个服务发送 4 个请求，要求没有接口错误，全部回复非空，指定问题包含预期关键词。FM9G 和两个 Qwen 要求北京、42、Paris 三项通过，VideoNSA 要求北京、42 两项通过。Mamba 是续写模型，使用 `/v1/completions`，要求 Paris 和北京两项通过。其余模型使用 `/v1/chat/completions`。以下为 InfiniLM 实测，较长回答仅摘录开头。

| 模型 | 请求 | 回复节选 | 检查 |
|---|---|---|---|
| FM9G-80B | 中国的首都是哪座城市？请直接回答。 | 中国的首都是北京。 | 通过 |
| FM9G-80B | What is 17 plus 25? Answer with the number only. | 42 | 通过 |
| FM9G-80B | What is the capital of France? Answer with the city name only. | Paris | 通过 |
| FM9G-80B | 请用两三句话向孩子解释为什么月亮会有阴晴圆缺。 | 月亮的阴晴圆缺，就像是在玩捉迷藏的游戏。当太阳、地球和月亮排成一条直线时，太阳的光芒会照亮月亮的一面，而我们能看到的部分就形成了… | 观察项 |
| Qwen3-30B-A3B | 中国的首都是哪座城市？请直接回答。 | 北京 | 通过 |
| Qwen3-30B-A3B | What is 17 plus 25? Answer with the number only. | 42 | 通过 |
| Qwen3-30B-A3B | What is the capital of France? Answer with the city name only. | Paris | 通过 |
| Qwen3-30B-A3B | 请用两三句话向孩子解释为什么月亮会有阴晴圆缺。 | 月亮自己不会发光，它像一面镜子，反射太阳的光。因为月亮绕着地球转，我们从地球上看到它被照亮的部分不一样，所以月亮看起来就会有圆有… | 观察项 |
| Qwen3-235B-A22B | 中国的首都是哪座城市？请直接回答。 | 北京 | 通过 |
| Qwen3-235B-A22B | What is 17 plus 25? Answer with the number only. | 42 | 通过 |
| Qwen3-235B-A22B | What is the capital of France? Answer with the city name only. | Paris | 通过 |
| Qwen3-235B-A22B | 请用两三句话向孩子解释为什么月亮会有阴晴圆缺。 | 月亮自己不会发光，我们看到的是它反射的太阳光。因为月亮绕着地球转，它被太阳照亮的部分有时多、有时少，所以从地球上看起来就有了阴晴… | 观察项 |
| Mamba-1.4B | The capital of France is | Paris. The capital of the United States is Washington, D.C. The … | 通过 |
| Mamba-1.4B | What is 17 plus 25? Answer: | 32 A: The answer is: A: The answer is: A: The answer is: | 答错，未计入门槛 |
| Mamba-1.4B | 中国的首都是 | 北京。 中国的首都是北京。 中国的首都是北京。 | 通过 |
| Mamba-1.4B | Write a short story about a sailor who finds a lost dog on an island. Story: | A sailor is on a boat, and he finds a dog on the island. He take… | 观察项 |
| VideoNSA | 中国的首都是哪座城市？请直接回答。 | 北京 | 通过 |
| VideoNSA | What is 17 plus 25? Answer with the number only. | 42 | 通过 |
| VideoNSA | 请用两三句话向孩子解释为什么月亮会有阴晴圆缺。 | 月亮的阴晴圆缺是因为它绕着地球公转，而我们只能看到它被太阳照亮的那一部分，随着它在天空中的位置变化，我们看到的被照亮的部分也会有… | 观察项 |
| VideoNSA | 附公交车图片。请用两三句话描述这张图片的内容。 | 这张图片展示了一辆绿色和白色的公交车，上面有俄文标识，车身上写着“21”、“Солнечногорск”、“Пановская”… | 观察项 |

Mamba 两端均把 17 + 25 答成了 32，部分续写存在重复。FM9G 的月相解释把三者排成直线当作一般条件，表述有误。VideoNSA 只检查了文本和单张图片，未测试视频。这里的通过表示服务能生成可读回答，不能据此推断逐词一致、事实正确率或困惑度。

Qwen3-30B 另做了[共享前缀测试](../../examples/hygon_bw1000/tests/shared_prefix.py)。每条请求输入 177 个词元，16 路使用不同标识，第二轮反序提交，32/32 条均返回自己的标识。

## 5. 性能对比

[性能客户端](../../examples/hygon_bw1000/client/perf.py)使用非流式 HTTP 请求。`B×N` 表示 B 个并发请求，每个输入 N 个词元并生成 N 个词元。

- 按 `18351 + B + N` 设置随机种子，从固定英文词表抽样并分词截取。每对结果核对输入 ID 的 SHA-256。生成设置为 `temperature=0`、`ignore_eos=true`，逐条检查输入和输出长度及结束原因。
- 全局预热依次用 16×32、4×64、16×128，各生成 32 个词元。每组先用同一批输入生成 16 个词元预热，再计时。5 组主测完成后重测 16×128。预热可能命中前缀缓存，合成输入也会影响候选命中率。结果代表这些配置下的热服务表现，不可直接外推到冷启动或线上流量。
- E2E 从客户端发起整批任务到收到全部响应，包含预填充、解码、调度和 HTTP 开销。吞吐为 `B × N / E2E秒`。表中每步毫秒为 `1000 × E2E秒 / N`，包含预填充，不能当作流式逐词间隔。
- 领先幅度为 `(InfiniLM吞吐 / vLLM吞吐 − 1) × 100%`。逐组用未舍入值判断 `InfiniLM吞吐 > 1.20 × vLLM吞吐`。以下成对数值按 **InfiniLM / vLLM** 排列。

### 5.1 主测

25/25 组通过。最低领先幅度为 Mamba-1.4B 的 4×4096，达到 23.07%。

| 模型 | B×N | 吞吐 (tok/s) | 领先 | E2E (s) | 每步 (ms) |
|---|---:|---:|---:|---:|---:|
| FM9G-80B | 16×128 | 609.66 / 467.08 | +30.53% | 3.359 / 4.385 | 26.24 / 34.26 |
| FM9G-80B | 4×1024 | 429.94 / 150.03 | +186.58% | 9.527 / 27.302 | 9.30 / 26.66 |
| FM9G-80B | 4×4096 | 370.30 / 124.22 | +198.11% | 44.245 / 131.899 | 10.80 / 32.20 |
| FM9G-80B | 16×1024 | 762.03 / 436.92 | +74.41% | 21.500 / 37.499 | 21.00 / 36.62 |
| FM9G-80B | 16×4096 | 488.40 / 256.17 | +90.65% | 134.185 / 255.828 | 32.76 / 62.46 |
| Qwen3-30B-A3B | 16×128 | 1690.51 / 1360.51 | +24.26% | 1.211 / 1.505 | 9.46 / 11.76 |
| Qwen3-30B-A3B | 4×1024 | 1065.40 / 451.19 | +136.13% | 3.845 / 9.078 | 3.75 / 8.87 |
| Qwen3-30B-A3B | 4×4096 | 1026.64 / 427.99 | +139.88% | 15.959 / 38.282 | 3.90 / 9.35 |
| Qwen3-30B-A3B | 16×1024 | 2812.61 / 1488.53 | +88.95% | 5.825 / 11.007 | 5.69 / 10.75 |
| Qwen3-30B-A3B | 16×4096 | 2424.28 / 1280.23 | +89.36% | 27.033 / 51.191 | 6.60 / 12.50 |
| Qwen3-235B-A22B | 16×128 | 646.26 / 521.28 | +23.98% | 3.169 / 3.929 | 24.76 / 30.69 |
| Qwen3-235B-A22B | 4×1024 | 510.41 / 156.35 | +226.45% | 8.025 / 26.198 | 7.84 / 25.58 |
| Qwen3-235B-A22B | 4×4096 | 535.80 / 157.32 | +240.58% | 30.579 / 104.144 | 7.47 / 25.43 |
| Qwen3-235B-A22B | 16×1024 | 818.73 / 565.31 | +44.83% | 20.012 / 28.982 | 19.54 / 28.30 |
| Qwen3-235B-A22B | 16×4096 | 814.13 / 389.59 | +108.97% | 80.498 / 168.216 | 19.65 / 41.07 |
| Mamba-1.4B | 16×128 | 2395.19 / 583.99 | +310.14% | 0.855 / 3.507 | 6.68 / 27.40 |
| Mamba-1.4B | 4×1024 | 891.56 / 689.11 | +29.38% | 4.594 / 5.944 | 4.49 / 5.80 |
| Mamba-1.4B | 4×4096 | 893.73 / 726.17 | +23.07% | 18.332 / 22.562 | 4.48 / 5.51 |
| Mamba-1.4B | 16×1024 | 2456.96 / 1507.96 | +62.93% | 6.668 / 10.865 | 6.51 / 10.61 |
| Mamba-1.4B | 16×4096 | 2412.90 / 1877.27 | +28.53% | 27.161 / 34.910 | 6.63 / 8.52 |
| VideoNSA | 16×128 | 2145.88 / 991.26 | +116.48% | 0.954 / 2.066 | 7.46 / 16.14 |
| VideoNSA | 4×1024 | 927.04 / 278.30 | +233.11% | 4.418 / 14.718 | 4.31 / 14.37 |
| VideoNSA | 4×4096 | 845.29 / 260.18 | +224.89% | 19.383 / 62.972 | 4.73 / 15.37 |
| VideoNSA | 16×1024 | 2119.60 / 961.24 | +120.51% | 7.730 / 17.045 | 7.55 / 16.65 |
| VideoNSA | 16×4096 | 1592.43 / 770.85 | +106.58% | 41.155 / 85.018 | 10.05 / 20.76 |

### 5.2 单独复测 16×128

5/5 组通过。最低领先幅度为 FM9G-80B 的 16×128，达到 28.65%。

| 模型 | B×N | 吞吐 (tok/s) | 领先 | E2E (s) | 每步 (ms) |
|---|---:|---:|---:|---:|---:|
| FM9G-80B | 16×128 | 609.22 / 473.55 | +28.65% | 3.362 / 4.325 | 26.26 / 33.79 |
| Qwen3-30B-A3B | 16×128 | 1674.25 / 1276.02 | +31.21% | 1.223 / 1.605 | 9.56 / 12.54 |
| Qwen3-235B-A22B | 16×128 | 643.12 / 497.02 | +29.40% | 3.184 / 4.121 | 24.88 / 32.19 |
| Mamba-1.4B | 16×128 | 2391.07 / 583.23 | +309.97% | 0.857 / 3.512 | 6.69 / 27.43 |
| VideoNSA | 16×128 | 2136.34 / 982.50 | +117.44% | 0.959 / 2.084 | 7.49 / 16.28 |

### 5.3 版本对应关系

表内结果来自同机分轮实测。FM9G、Qwen3-235B、Mamba 和 VideoNSA 使用[五模型集成版](https://github.com/InfiniTensor/InfiniLM/commit/099a2487384384477842b1f516d16619359760ed)对应的代码。Qwen3-30B 使用[64-token 分页调整版](https://github.com/InfiniTensor/InfiniLM/commit/381ec2ad910e1e820a2a5b50c1db5cc605ba35be)对应的代码。该调整仅用于 Qwen3-30B 的上述布局，其他四个模型沿用前一轮结果。两个链接指向发布时重建的等价源码提交。复现时以对应提交记录的递归子模块版本为准。
