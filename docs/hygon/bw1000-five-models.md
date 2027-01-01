# BW1000 五模型优化、部署与性能验收

[统一部署指南](README.md) · [功能验证与 W8A8](bw1000-multimodel-validation.md)

2027-01-01 · `feat-hygon/deepseek` · Graph 解码 · BF16

**首轮 25/25 组主测均超过 20%，计入独立复测和追加两轮后，24/25 个配置在全部已测轮次中达标。** 首轮主测最低为 Qwen3-30B 的 16×128，InfiniLM 1684.08 tok/s，vLLM 1350.84 tok/s，领先 24.67%。另测的 5 组 16×128 有 4 组通过，Qwen3-30B 为 +16.09%。该模型未通过首轮包含复测的完整脚本检查，详见[追加测量](#53-qwen3-30b-追加测量)。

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

### 早期优化记录

- Qwen3-30B 的 16×128 起初为 1617.01 对 1360.51 tok/s，只领先 18.85%。原来的 256-token 块无法缓存完整的短输入块。改为 64-token 页后，块数由 576 增至 2304，总容量仍为 147456 个词元。仅在 Hygon 的 4 个查询头、1 个 KV 头、头维度 128 且启用 `BW_SPLIT4` 的布局上开放此路径。随后重跑全部五组，16×128 提升到 1690.51 tok/s。这些数字仅用于说明此前调优过程。第 5 节使用本次干净构建的实测值。
- Mamba 的 4 路解码直接读取步长 160 的投影输入中的前 128 个元素，减少数据复制。投影测试将填充区设为 NaN，连续回放 32 次。1、4、16 路分别重放 128 步时，扫描状态与未打包参考实现的最大绝对差为 0，BF16 输出最大绝对差为 0.00048828125。这些是算子检查，不能代替模型精度评测。

## 2. 编译安装与服务自检

[统一部署指南](README.md)第 1 至 4 节提供实测环境、源码检出、FlashMLA 与 hytlass 初始化、空前缀构建、算子回归和输入准备。请先完成这些步骤。所有命令在仓库根目录执行，服务和客户端终端分别加载环境。安装时会构建默认、FM9G 和 Qwen3 三种通信库，并运行 [HIP 扩展构建脚本](../../examples/hygon_bw1000/build_kernels.sh)。

仅检查五个 BF16 服务时，请使用下面的命令，运行前关闭手动启动的服务。该命令为每个模型发送四条请求，服务退出后再加载下一个模型。复测性能时单独执行第 3、4 节。

```bash
source ../bw-env.sh
source ../bw-inputs.sh
python -u "$BW/smoke.py" "$(mktemp -d ../bw-bf16.XXXXXXXX)" fm9g qwen3-30b qwen3-235b mamba videonsa --image "$BUS_JPEG"
```
## 3. 启动和检查服务

### 3.1 InfiniLM

在服务和客户端终端分别执行 `source ../bw-env.sh` 和 `source ../bw-inputs.sh`。确认 `MODEL_ROOT` 下有下表对应的目录，包含模型配置、权重和 `tokenizer.json`。每次从新终端选择一条前台命令。完成测试后用 Ctrl+C 停止，执行 `rocm-smi --showmeminfo vram` 确认设备已释放，再启动下一个模型。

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

本轮在 bw1000-28 使用[重新编译安装的版本](README.md#6-本轮复现记录)和 [a6ead2fa](https://github.com/InfiniTensor/InfiniLM/commit/a6ead2fa5f23a32a8d77caf33d89c53c3f938ce5) 的脚本。每个模型依次运行 vLLM HCU `0.28.1+das.29071fe.dtk2610` 和 InfiniLM。两端均通过对话检查。已核验每组实际记录的输入摘要，并用同一分词器重建输入、从原始秒数复算吞吐。[CSV](bw1000-retest-20270101.csv)保留未按展示精度舍入的结果。

[性能客户端](../../examples/hygon_bw1000/client/perf.py)使用非流式 HTTP 请求。`B×N` 表示 B 个并发请求，每个输入 N 个词元并生成 N 个词元。

- 按 `18351 + B + N` 设置随机种子，从固定英文词表抽样并分词截取。每对结果核对输入 ID 的 SHA-256。生成设置为 `temperature=0`、`ignore_eos=true`，逐条检查输入和输出长度及结束原因。
- 全局预热依次用 16×32、4×64、16×128，各生成 32 个词元。每组先用同一批输入生成 16 个词元预热，再计时。5 组主测完成后重测 16×128。预热可能命中前缀缓存，合成输入也会影响候选命中率。结果代表这些配置下的热服务表现，不可直接外推到冷启动或线上流量。
- E2E 从客户端发起整批任务到收到全部响应，包含预填充、解码、调度和 HTTP 开销。吞吐为 `B × N / E2E秒`。表中每步毫秒为 `1000 × E2E秒 / N`，包含预填充，不能当作流式逐词间隔。
- 领先幅度为 `(InfiniLM吞吐 / vLLM吞吐 − 1) × 100%`。逐组用未舍入值判断 `InfiniLM吞吐 > 1.20 × vLLM吞吐`。以下成对数值按 **InfiniLM / vLLM** 排列。

### 5.1 主测

25/25 组通过。最低领先幅度为 Qwen3-30B-A3B 的 16×128，达到 24.67%。

| 模型 | B×N | 吞吐 (tok/s) | 领先 | E2E (s) | 每步 (ms) | 结果 |
|---|---:|---:|---:|---:|---:|---|
| FM9G-80B | 16×128 | 607.67 / 476.75 | +27.46% | 3.370 / 4.296 | 26.33 / 33.56 | 通过 |
| FM9G-80B | 4×1024 | 430.23 / 151.20 | +184.55% | 9.521 / 27.090 | 9.30 / 26.46 | 通过 |
| FM9G-80B | 4×4096 | 370.18 / 123.29 | +200.24% | 44.259 / 132.885 | 10.81 / 32.44 | 通过 |
| FM9G-80B | 16×1024 | 759.53 / 435.19 | +74.53% | 21.571 / 37.648 | 21.07 / 36.77 | 通过 |
| FM9G-80B | 16×4096 | 488.41 / 255.13 | +91.44% | 134.182 / 256.872 | 32.76 / 62.71 | 通过 |
| Qwen3-30B-A3B | 16×128 | 1684.08 / 1350.84 | +24.67% | 1.216 / 1.516 | 9.50 / 11.84 | 通过 |
| Qwen3-30B-A3B | 4×1024 | 1063.22 / 475.18 | +123.75% | 3.852 / 8.620 | 3.76 / 8.42 | 通过 |
| Qwen3-30B-A3B | 4×4096 | 995.01 / 455.82 | +118.29% | 16.466 / 35.944 | 4.02 / 8.78 | 通过 |
| Qwen3-30B-A3B | 16×1024 | 2796.28 / 1544.36 | +81.06% | 5.859 / 10.609 | 5.72 / 10.36 | 通过 |
| Qwen3-30B-A3B | 16×4096 | 2420.59 / 1371.43 | +76.50% | 27.074 / 47.787 | 6.61 / 11.67 | 通过 |
| Qwen3-235B-A22B | 16×128 | 652.40 / 499.59 | +30.59% | 3.139 / 4.099 | 24.52 / 32.03 | 通过 |
| Qwen3-235B-A22B | 4×1024 | 512.04 / 153.61 | +233.34% | 7.999 / 26.665 | 7.81 / 26.04 | 通过 |
| Qwen3-235B-A22B | 4×4096 | 538.28 / 150.68 | +257.24% | 30.438 / 108.734 | 7.43 / 26.55 | 通过 |
| Qwen3-235B-A22B | 16×1024 | 825.70 / 548.05 | +50.66% | 19.842 / 29.895 | 19.38 / 29.19 | 通过 |
| Qwen3-235B-A22B | 16×4096 | 820.42 / 364.04 | +125.36% | 79.881 / 180.022 | 19.50 / 43.95 | 通过 |
| Mamba-1.4B | 16×128 | 2414.39 / 582.01 | +314.84% | 0.848 / 3.519 | 6.63 / 27.49 | 通过 |
| Mamba-1.4B | 4×1024 | 901.69 / 685.99 | +31.44% | 4.543 / 5.971 | 4.44 / 5.83 | 通过 |
| Mamba-1.4B | 4×4096 | 905.84 / 721.72 | +25.51% | 18.087 / 22.701 | 4.42 / 5.54 | 通过 |
| Mamba-1.4B | 16×1024 | 2473.31 / 1502.55 | +64.61% | 6.624 / 10.904 | 6.47 / 10.65 | 通过 |
| Mamba-1.4B | 16×4096 | 2466.03 / 1868.44 | +31.98% | 26.575 / 35.075 | 6.49 / 8.56 | 通过 |
| VideoNSA | 16×128 | 2145.33 / 996.28 | +115.33% | 0.955 / 2.056 | 7.46 / 16.06 | 通过 |
| VideoNSA | 4×1024 | 933.95 / 279.14 | +234.58% | 4.386 / 14.674 | 4.28 / 14.33 | 通过 |
| VideoNSA | 4×4096 | 852.55 / 261.03 | +226.61% | 19.218 / 62.766 | 4.69 / 15.32 | 通过 |
| VideoNSA | 16×1024 | 2123.85 / 967.07 | +119.62% | 7.714 / 16.942 | 7.53 / 16.54 | 通过 |
| VideoNSA | 16×4096 | 1600.89 / 773.99 | +106.84% | 40.937 / 84.673 | 9.99 / 20.67 | 通过 |

### 5.2 单独复测 16×128

4/5 组通过。最低领先幅度为 Qwen3-30B-A3B 的 16×128，达到 16.09%。

| 模型 | B×N | 吞吐 (tok/s) | 领先 | E2E (s) | 每步 (ms) | 结果 |
|---|---:|---:|---:|---:|---:|---|
| FM9G-80B | 16×128 | 609.66 / 471.86 | +29.21% | 3.359 / 4.340 | 26.24 / 33.91 | 通过 |
| Qwen3-30B-A3B | 16×128 | 1666.14 / 1435.20 | +16.09% | 1.229 / 1.427 | 9.60 / 11.15 | **未通过** |
| Qwen3-235B-A22B | 16×128 | 650.83 / 506.12 | +28.59% | 3.147 / 4.046 | 24.58 / 31.61 | 通过 |
| Mamba-1.4B | 16×128 | 2441.98 / 581.47 | +319.96% | 0.839 / 3.522 | 6.55 / 27.52 | 通过 |
| VideoNSA | 16×128 | 2134.40 / 985.81 | +116.51% | 0.960 / 2.077 | 7.50 / 16.23 | 通过 |

### 5.3 Qwen3-30B 追加测量

首轮 16×128 从主测到复测，InfiniLM 吞吐从 1684.08 到 1666.14 tok/s，vLLM 从 1350.84 到 1435.20 tok/s。按复测基线计算，InfiniLM 需超过 1722.24 tok/s。首轮未达标，不能仅据主测宣称稳定领先 20%。

对该模型按第 3、4 节原配置另跑两轮。每轮重启双端服务、执行对话、预热、全部五项主测、短请求复测和共享前缀检查。以下按每轮各自的 vLLM 计算，包含首轮，所有轮次均保留。中位数只说明分布，不替代逐次判定。

| 轮次 | 16×128 主测吞吐 (tok/s) | 领先 | 16×128 复测吞吐 (tok/s) | 领先 | 主测达标 | 六项全过 |
|---|---:|---:|---:|---:|---:|---|
| 1 | 1684.08 / 1350.84 | +24.67% | 1666.14 / 1435.20 | +16.09% | 5/5 | 否 |
| 2 | 1692.77 / 1444.83 | +17.16% | 1685.40 / 1442.97 | +16.80% | 4/5 | 否 |
| 3 | 1668.63 / 1445.07 | +15.47% | 1664.29 / 1447.30 | +14.99% | 4/5 | 否 |

三轮 16×128 主测领先幅度的中位数为 +17.16%，独立复测为 +16.09%。六次短请求中 1/6 次超过 20%。三轮共享前缀检查均为 32/32。

以第三轮短请求复测为例，vLLM 为 1447.30 tok/s，InfiniLM 为 1664.29 tok/s。按未舍入基线计算，InfiniLM 至少需要达到 1736.76 tok/s（按两位小数），还需提升约 4.35%。三轮的 InfiniLM 短请求吞吐范围是 1664.29–1692.77 tok/s，vLLM 为 1350.84–1447.30 tok/s。本次保持原安装与参数，尚不能确认稳定达标。

### 5.4 复现边界

- 本轮五个模型均加载相同的 InfiniLM 扩展，核验了动态库路径和扩展 SHA-256。未调整调度、精度、并发或输出长度。部分模型加载使用了文件系统缓存，服务启动、加载与编译不计入吞吐。
- Qwen3-235B 对照端报告 GPU KV 容量为 96,640 个词元。16×4096 的输入加最大输出共 131,072 个词元，实测日志中出现排队。E2E 包含这段等待时间。不同引擎按本页各自配置运行，吞吐差异包含缓存、调度和算子共同影响。
- 旧版本的分轮数据可在[上次报告](https://github.com/InfiniTensor/InfiniLM/blob/a6ead2fa5f23a32a8d77caf33d89c53c3f938ce5/docs/hygon/bw1000-five-models.md)中查阅。
