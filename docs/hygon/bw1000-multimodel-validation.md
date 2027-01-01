# BW1000 多模型服务与精度验证

[部署与本轮对话结果](README.md) · [五模型性能及优化参数](bw1000-five-models.md)

## 当前版本的 W8A8 服务

先阅读[容器与资源要求](bw1000-environment.md)和[统一部署入口](README.md)。本页前半部分提供当前操作方法，历史问答和 PPL 属于此前的 bw1000-28 测量。新编排脚本尚未执行。八套模型及 TP 对照表见[输入清单](README.md#1-环境与输入)。

从仓库根目录加载环境后，可以按阶段自动执行。以下命令和下方手工命令任选一种，不能同时占用同一组设备。

```bash
source examples/hygon_bw1000/env.sh
out=$(mktemp -d "$BW_WORK/quality.XXXXXXXX")
python -u "$BW/run_validation.py" --smoke --ppl --output "$out/run"
```

服务检查涵盖 FM9G、两个 Qwen3、Mamba、VideoNSA 的 BF16，以及下方三套 W8A8。Mamba 使用续写接口，其余按[请求定义](../../examples/hygon_bw1000/requests.json)和 [W8A8 问答逻辑](../../examples/hygon_bw1000/smoke.py)执行。通过要求为响应数量正确、无接口错误、正文非空且指定关键词命中。开放题、图片细节、上下文和算术观察项仍需阅读实际回答。八套服务上次共 32 条回复，详见[记录](README.md#6-本轮复现记录)。

### 手工启动

先完成[统一部署指南](README.md)第 1 至 4 节。以下使用新安装目录和默认通信库。每次只选一条启动命令，等待 `/health` 返回 `healthy`，在客户端终端按下方请求示例验证。测试结束后按 Ctrl+C，确认显存释放后再运行下一条。

```bash
source examples/hygon_bw1000/env.sh
if [[ -d "$BW_WORK/vllm-native/vllm" ]]; then export PYTHONPATH="$BW_WORK/vllm-native"; fi
# 三选一，示例启动 FM9G
bash "$BW/serve_w8a8.sh" fm8 21929
# bash "$BW/serve_w8a8.sh" q2358 21929
# bash "$BW/serve_w8a8.sh" ds 21929
```

| 模型 | TP | 启动要点 |
|---|---:|---|
| FM9G-80B W8A8 | 4 | 12 个 512-token 块，设置 rocBLAS 工作区 |
| Qwen3-235B-A22B W8A8 | 8 | 16 个 256-token 块，问答请求关闭思考模式 |
| DeepSeek-V4-Flash W8A8 | 8 | 512 个块，加载 [V4 Graph 预设](../../examples/hygon_v4/graph_16x128.bash)，使用原生分页 MLA |

客户端检查命令如下。手工发送下方[四条示例请求](#请求与回答)时，将示例端口 8000 改为 21929。也可以在**没有手动服务运行时**执行第二段命令，由脚本依次启动、提问、退出并保存回复。

```bash
curl -fsS http://127.0.0.1:21929/health
curl -fsS http://127.0.0.1:21929/v1/models
```

```bash
source examples/hygon_bw1000/env.sh
if [[ -d "$BW_WORK/vllm-native/vllm" ]]; then export PYTHONPATH="$BW_WORK/vllm-native"; fi
python -u "$BW/smoke.py" "$(mktemp -d ../bw-w8a8.XXXXXXXX)" fm8 q2358 ds
```

三套权重的问答检查均要求返回正文非空，首都和苹果问题分别包含北京、Paris 和 36。景点追问携带首轮回复，需人工检查上下文。新一轮回复见[本轮复现记录](README.md#6-本轮复现记录)。三套 W8A8 已使用同一安装目录完成[全量 PPL 复测](#w8a8-全量-ppl-复测)。

## W8A8 全量 PPL 复测

2027-01-01，bw1000-28。本次复用[干净构建](README.md#6-本轮复现记录)的安装目录，检出的文档与脚本版本为 [a6ead2fa](https://github.com/InfiniTensor/InfiniLM/commit/a6ead2fa5f23a32a8d77caf33d89c53c3f938ce5)。三次均核对了进程实际加载的库和 Python 扩展，使用默认 InfiniCCL。按 DeepSeek、FM9G、Qwen3 的顺序逐个启动、完整评分、复核、问答并退出。三套服务都回答了北京，健康检查通过。

| 模型 | TP | 窗口 | 有效 token | 总 NLL | 本次 PPL | 12 月 30 日 PPL | 差值 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FM9G-80B | 4 | 326 | 333,010 | 905,679.0299 | **15.1754** | 15.1754 | 0.0000 |
| Qwen3-235B-A22B | 8 | 292 | 298,647 | 529,929.7525 | **5.8969** | 5.8947 | +0.0022 |
| DeepSeek-V4-Flash | 8 | 281 | 287,456 | 457,525.3921 | **4.9118** | 4.9113 | +0.0005 |

使用与[历史评分](#w8a8-服务困惑度)相同的 WikiText-2 raw test 文本。共 899 个窗口、919,113 个有效词元。每 1,024 个词元切分一个非重叠窗口，保留尾窗，跳过各窗口首词元。请求使用原始 token ID、`echo=true` 和 `logprobs=0`。PPL 为 `exp(总 NLL / 有效 token 数)`，值越低越好，表中差值按显示精度计算。不同模型的分词器不同，按同一模型比较前后变化。

### 复测命令

[语料脚本](../../examples/hygon_bw1000/prepare_wikitext.py)将 Salesforce/wikitext 的 wikitext-2-raw-v1 测试集 4358 条 text 原样按 LF 连接，编码为 UTF-8，不额外添加结尾换行。离线方式和联网方式二选一。env.sh 默认启用离线模式，第二种方式只对准备语料的子进程放开联网。已有文件会检查摘要，不覆盖不同内容。

```bash
source examples/hygon_bw1000/env.sh
python "$BW/prepare_wikitext.py" --source "$BW_INPUTS/wikitext-2-raw-test.txt"
# 或在可访问数据集的环境中执行
# HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 python "$BW/prepare_wikitext.py"
```

[历史 PPL 数据](results/ppl.csv)包含三套评分及上次基线。自动评分按 ds、fm8、q2358 依次启动。脚本核对窗口数、有效词元数和 `exp(NLL/tokens)`，不以历史值作为精度通过阈值。若使用不同的分词器或语料，应单独建档。下方的首窗重复评分与扰动实验为历史诊断，未并入常规 PPL 流程。

在两个终端分别从仓库根目录加载 `source examples/hygon_bw1000/env.sh`。服务端按[量化服务命令](#当前版本的-w8a8-服务)选择一个模型，确认就绪后，在客户端设置 `CORPUS` 为 UTF-8 语料的绝对路径，再执行以下命令。每次只运行一套权重。

```bash
set -eo pipefail
BASE=http://127.0.0.1:21929
echo "aca2f46735043bcfd0a44eca981d04627b9cdf74c4c9a04bf0856d04066f58fc  ${CORPUS:?}" | sha256sum -c -
MODEL_ID=$(curl -fsS "$BASE/v1/models" | python -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
case "$MODEL_ID" in
  hygon_DeepSeek-V4-Flash-Channel-INT8-w8a8) MODEL_DIR="$DS_ROOT/$MODEL_ID" ;;
  FM9G_80B_SFT_MHA_qwen2_w8a8|Qwen3-235B-A22B-Channel-INT8-w8a8) MODEL_DIR="$MODEL_ROOT/$MODEL_ID" ;;
  *) echo "Unexpected model $MODEL_ID" >&2; exit 1 ;;
esac
python scripts/test_ppl_service.py --base-url "$BASE" --model "$MODEL_ID" \
    --model-path "$MODEL_DIR" --token-ids --chunk 1024 --timeout 300 \
    --text-file "$CORPUS"
```

### 追加一致性检查

评分后保持服务运行，取首个 1,024 词元窗口连续请求两次，比较 1,023 个位置的总 NLL。再分别以文本和 token ID 提交 `The capital of France is Paris.`，比较 6 个有效位置的 logprob。下表列绝对差，0 表示该次检查一致。

| 模型 | 两次首窗总 NLL 差 | 文本与 ID 最大逐位置差 |
|---|---:|---:|
| FM9G-80B | 0.000000 | 0.000000 |
| Qwen3-235B-A22B | 3.818007 | 0.000000 |
| DeepSeek-V4-Flash | 6.667706 | 0.229647 |

FM9G 两项一致。Qwen3-235B 和 DeepSeek 的首窗复算存在波动，DeepSeek 的文本与 ID 评分也不一致。本轮还把 DeepSeek 首窗后 512 个词元逆序后重发，前 511 个有效位置的最大绝对差为 2.844795。由于相同输入本身也出现波动，单次差值不能证明后半段影响了前半段。历史检查使用另一段语料替换后半段，两个实验的扰动不同。这里保留完整实测值，尚不能据此判断差异来自通信、算子或其他环节。

## 历史版本与复现范围

**以下均为归档。** 旧脚本的端口、模型路径、并行度和预设仅适用于列出的历史提交。当前跨服务器部署请回到[统一入口](README.md)。


以下 2026-12-30 的答复、计数和动态库摘要对应表中不同源码版本。历史服务多为单请求，五个 BF16 模型的上限为 256 个新词元和 2048 个缓存词元。FM9G 与 Qwen3-30B 用 TP4。当前[五模型启动脚本](../../examples/hygon_bw1000/serve.sh)对这两个模型使用 TP8、专用通信库和不同的分页配置，不能用历史启动脚本复现 25 组吞吐。

| 复现目标 | InfiniLM 固定提交 | 对应记录 |
|---|---|---|
| 六模型对话、续写与图日志 | [10c0b580](https://github.com/InfiniTensor/InfiniLM/commit/10c0b580f9a1b09c52e3ea353c0d60ab37746ced) | 下方 44 条请求 |
| FM9G 和 Qwen3-235B W8A8 | [c6f4fb9c](https://github.com/InfiniTensor/InfiniLM/commit/c6f4fb9cb25dea4fb922fde71a3d5ff06fb93317) | [合并后问答](#w8a8-合并后复测) |
| W8A8 评分 | [f4c7a8c8](https://github.com/InfiniTensor/InfiniLM/commit/f4c7a8c89c8fa5b20680b44669ab6bc5dbb569b3) | [服务困惑度](#w8a8-服务困惑度) |

历史复现请在另一个新目录克隆，下面以 PPL 为例。切换历史提交后应使用该版本的构建流程和下方内嵌脚本。新部署脚本在这些历史提交中尚不存在。

```bash
git clone --branch feat-hygon/deepseek https://github.com/InfiniTensor/InfiniLM.git history-lm
cd history-lm
git switch --detach f4c7a8c89c8fa5b20680b44669ab6bc5dbb569b3
git submodule update --init --recursive
```

### 历史记录概览
2026-12-30，`feat-hygon/deepseek`。本轮验证模型加载、HTTP 问答、图解码和服务退出。所有服务逐一运行，关闭上一个服务并确认设备空闲后才加载下一个。未运行吞吐或时延测试，也未测试视频。

**W8A8 合并后复测** · InfiniLM `c6f4fb9cb25d`。FM9G-80B TP4 和 Qwen3-235B-A22B TP8 使用同一份新构建，8 次请求均通过。详见 [W8A8 合并后复测](#w8a8-合并后复测)。

**此前六模型验证** · InfiniLM `10c0b580f9a1`。六个服务均可用，共完成 44 次推理请求。五个模型通过中英文问答、多轮追问和算术检查。Mamba-1.4B 通过逐 token 续写比对及 EOS 测试，直接问答仍会重复或答错。

## 此前六模型验证的构建与版本

| 仓库 | 上游基线 | 实测代码 |
|---|---|---|
| InfiniRT | `master@375712e46817` | `15d12e8e32ed` |
| InfiniCCL | `master@7fccd4585735` | `01af5b484ffd` |
| InfiniOps | `master@b4ad71b955ee` | `945d2f9b119d` |
| InfiniCore | `main@73955cce5615` | `785e2a6568cf` |
| InfiniLM | `main@0efaa32f0b3c` | `10c0b580f9a1` |

InfiniCore 在这一版本中负责固定三个子模块的版本。InfiniLM 的哈希指生成测试用二进制的代码提交，不含后续报告。系统为 Hygon gfx936，DTK 26.10，Python 3.12，Torch 2.11.0+dtk2610，Transformers 5.23.0，C++11 ABI 为 1。

按 [Hygon 构建说明](../../examples/hygon_v4/README.md) 安装到同一独立前缀。先安装 InfiniRT、InfiniCCL，再安装 InfiniOps，最后构建 InfiniLM 的原生运行库与 Python 扩展。InfiniOps 选用 `scripts/configs/ops_hygon_infinilm_multimodel.json`，同时启用 Hygon、CPU、Torch、linked。新上游需要的四个 MoE 和门控归一化接口已加入构建清单。接口可用不代表新增了四个 Hygon 原生内核。

- 从 InfiniLM 根目录完成常规子模块初始化后，再执行以下命令取得 Hygon 可选依赖。

```bash
OP="$PWD/third_party/InfiniCore/submodules/InfiniOps"
git -C "$OP" submodule update --init --checkout third_party/flashmla_hygon
git -C "$OP/third_party/flashmla_hygon" submodule update --init --checkout csrc/hytlass
```

- 原生 `test_paged_input_copy` 通过。`test/runtime` 有 166 项通过、24 项跳过。`channel_int8` 和 `dynamic_offset` 两组定向回归分别通过 39 和 49 项，与前面的用例有重叠。
- 服务启动后核对进程实际映射的 `libinfinirt.so`、`libinfiniccl.so`、`libinfiniops.so`、`libinfinilm_runtime.so` 和 `_infinilm`。六个服务使用同一份扩展，SHA-256 前 16 位为 `7467c4971c992058`。

## 服务启动脚本

**仅供历史版本复现。** 以下 `LM_ROOT` 为有 `examples/hygon_v4/` 且含已构建扩展的历史源码根目录。将下面的脚本保存为 `run-model.sh`。在已配置 DTK、Torch 和本次构建动态库路径的 Bash 环境中，设置 `LM_ROOT` 为含 Python 扩展的 InfiniLM 运行目录，`INFINI_ROOT` 为独立安装前缀，`MODEL_ROOT` 为权重目录。DeepSeek 的目录需包含 `encoding/encoding_dsv4.py`。实测用带此文件的目录链接原始权重，未改写权重。每次使用新进程，服务仅监听本机端口。

```bash
#!/usr/bin/env bash
set -eo pipefail
cd "${LM_ROOT:?set LM_ROOT}"
m=${MODEL_ROOT:?set MODEL_ROOT}
export INFINI_RT_ROOT="${INFINI_ROOT:?set INFINI_ROOT}" INFINILM_CXX11_ABI=1
export PYTHONPATH="$PWD/python" LD_LIBRARY_PATH="$INFINI_ROOT/lib:${LD_LIBRARY_PATH:-}"
unset ROCR_VISIBLE_DEVICES INFINICCL_TP8 INFINILM_STEP_TIMERS INFINILM_CHECKPOINT_PATH
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4
export INFINICORE_GRAPH_DEBUG=1 INFINILM_LOG_GRAPH_LOOKUP=1
export INFINILM_MAX_NUM_BATCHED_TOKENS=1024 INFINILM_GRAPH_BATCH_SIZES=1
port=${2:-8000}
batch=1
block=256
attn=(--attn flash-attn)
extra=()
case "$1" in
  mamba)
    model=state-spaces_mamba-1.4B
    tp=1 devices=4 blocks=64 ;;
  video)
    model=Enxin_VideoNSA
    tp=1 devices=5 blocks=64
    export INFINILM_VIDEONSA_IMAGE_FLASH=1
    extra+=(--image-max-pixels 602112) ;;
  q30)
    model=Qwen3-30B-A3B-Instruct-2507
    tp=4 devices=0,1,2,3 blocks=64 ;;
  fm)
    model=FM9G_80B_SFT_MHA_qwen2
    tp=4 devices=0,1,2,3 blocks=12 block=512
    export ROCBLAS_DEVICE_MEMORY_SIZE=67108864 ;;
  q235)
    model=Qwen3-235B-A22B-Instruct-2507
    tp=8 devices=0,1,2,3,4,5,6,7 blocks=16 ;;
  fm8)
    model=FM9G_80B_SFT_MHA_qwen2_w8a8
    tp=4 devices=0,1,2,3 blocks=12 block=512
    export ROCBLAS_DEVICE_MEMORY_SIZE=67108864 ;;
  q2358)
    model=Qwen3-235B-A22B-Channel-INT8-w8a8
    tp=8 devices=0,1,2,3,4,5,6,7 blocks=16 ;;
  ds)
    model=hygon_DeepSeek-V4-Flash-Channel-INT8-w8a8
    tp=8 devices=0,1,2,3,4,5,6,7 blocks=512 batch=16
    source examples/hygon_v4/graph_16x128.bash
    unset INFINILM_GRAPH_BATCH_SIZES
    export INFINILM_DSV4_GRAPH_PLAN_LOG=1
    attn=()
    extra+=(--max-new-tokens 4096) ;;
  *) exit 2 ;;
esac
if [[ "$1" != ds ]]; then
  extra=(--max-new-tokens 256 --max-cache-len 2048 --block-size "$block" "${extra[@]}")
fi
export HIP_VISIBLE_DEVICES="$devices"
exec python -u python/infinilm/server/inference_server.py \
  --device hygon --model="$m/$model" --tp "$tp" --moe-ep-backend disabled \
  --host 127.0.0.1 --port "$port" --max-batch-size "$batch" \
  --enable-paged-attn "${attn[@]}" --enable-graph --disable-prefix-caching \
  --num-blocks "$blocks" "${extra[@]}"
```

脚本保留实测的模型参数。下表用 8000 代替测试时逐个分配的空闲端口。每次执行一行，待 `/health` 返回 `healthy` 后再发请求，结束时向本次服务进程发送 SIGTERM。

| 模型 | TP | 启动命令 | 实际解码路径 |
|---|---:|---|---|
| Mamba-1.4B | 1 | `bash run-model.sh mamba 8000 >mamba.log 2>&1` | 单卡图，SSM 递归状态，不执行多头注意力 |
| Enxin_VideoNSA | 1 | `bash run-model.sh video 8000 >video.log 2>&1` | 文本和图像使用稠密分页 FlashAttention，图像使用空间 RoPE |
| Qwen3-30B-A3B-Instruct-2507 | 4 | `bash run-model.sh q30 8000 >q30.log 2>&1` | 分段图，动态 MoE 路由包含主机段 |
| FM9G_80B_SFT_MHA_qwen2 | 4 | `bash run-model.sh fm 8000 >fm.log 2>&1` | 分页 FlashAttention |
| Qwen3-235B-A22B-Instruct-2507 | 8 | `bash run-model.sh q235 8000 >q235.log 2>&1` | 分段图，动态 MoE 路由包含主机段 |
| FM9G_80B_SFT_MHA_qwen2_w8a8 | 4 | `bash run-model.sh fm8 8000 >fm8.log 2>&1` | 分页 FlashAttention、动态 W8A8 |
| Qwen3-235B-A22B-Channel-INT8-w8a8 | 8 | `bash run-model.sh q2358 8000 >q2358.log 2>&1` | 分页 FlashAttention、W8A8 专家、分段图 |
| DeepSeek-V4-Flash-Channel-INT8-w8a8 | 8 | `bash run-model.sh ds 8000 >ds.log 2>&1` | V4 原生分页 MLA，启用 FlashMLA 预设，非 MTP |

[DeepSeek V4 构造函数](../../csrc/models/deepseek_v4/causal_lm.cpp) 检查后端为 `PAGED_ATTN` 且 EP 关闭，所以此模型保留原生分页后端，不传通用的 `--attn flash-attn`。DeepSeek 使用仓库提供的 `graph_16x128.bash`，其中包含 `INFINICCL_TP8=ordered`。本轮按请求串行验证，不据此判断其他通信模式或高并发的正确性。Mamba 服务接受 `--attn flash-attn`，该参数不改变模型的 SSM 架构。

## 请求与回答

`GET /v1/models` 返回的 `data[0].id` 用作 `model`。通用问答均发送到 `POST /v1/chat/completions`。`temperature=0`，`stream=false`。下面的代码按原顺序重放四条请求。仅第二条携带历史对话，保留首轮答案的正文。

```python
import httpx

with httpx.Client(base_url="http://127.0.0.1:8000", trust_env=False, timeout=210) as c:
    assert c.get("/health").json()["status"] == "healthy"
    model = c.get("/v1/models").raise_for_status().json()["data"][0]["id"]

    def ask(prompt, limit, history=()):
        messages = [*history, {"role": "user", "content": prompt}]
        payload = dict(model=model, temperature=0, stream=False, max_tokens=limit, messages=messages)
        if model == "Qwen3-235B-A22B-Channel-INT8-w8a8":
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        choice = c.post("/v1/chat/completions", json=payload).raise_for_status().json()["choices"][0]
        text = choice["message"]["content"].split("</think>")[-1].strip()
        print(choice["finish_reason"], text)
        return [*messages, {"role": "assistant", "content": text}]

    first = ask("中国的首都是哪里？请用一句话回答。", 128)
    ask("这座城市有哪些著名景点？请只列出三个。", 160, first)
    ask("小明原来有 17 个苹果，又买了 25 个，送给朋友 6 个。现在还有几个？请写出算式和结果。", 192)
    ask("What is the capital of France? Answer with one complete English sentence.", 128)
```

此前六模型验证中，以下五个模型的 20 条文本请求均返回 HTTP 200 和 `finish_reason=stop`。各模型首轮回答北京，次轮沿用该城市列出景点，算术题得出 36，英文回答 Paris。计算题摘录算式和结论，FM9G 的景点介绍仅保留三个地名。Mamba 的输入和评估标准单列在后面。

| 模型 | 首都 | 追问 | 算术 | 英文 |
| --- | --- | --- | --- | --- |
| VideoNSA | 中国的首都是北京。 | 天安门广场、故宫、颐和园。 | 17 + 25 - 6 = 36 所以，小明现在还有 36 个苹果。 | The capital of France is Paris. |
| Qwen3-30B | 中国的首都是北京。 | 故宫、天安门广场、颐和园。 | 17 + 25 - 6 = 36 答： 现在还有 36 个苹果。 | The capital of France is Paris. |
| FM9G-80B | 北京是中国的首都。 | 故宫、天安门广场、长城。 | 算式：17 + 25 - 6 = 36 结果：小明现在还有 36 个苹果。 | The capital of France is Paris. |
| Qwen3-235B | 中国的首都是北京。 | 故宫、天安门广场、颐和园。 | 42 - 6 = 36 答：小明现在还有 36 个苹果。 | The capital of France is Paris. |
| DeepSeek-V4 | 中国的首都是北京。 | 故宫、天安门广场、长城。 | 算式：17 + 25 - 6 = 36 结果：现在还有36个苹果。 | The capital of France is Paris. |

### Enxin_VideoNSA 图像与上下文隔离

在同一服务中继续发出下列 7 条独立请求。`max_tokens=96`，`temperature=0`，默认非流式。图片取自 NetworkX 3.7 的 `networkx/drawing/tests/baseline/`。A 是 `test_display_house_with_colors.png`，B 是 `test_display_labels_and_colors.png`。有图时 `messages[0].content` 为以下结构，纯文本时直接用字符串。

```json
[{"type":"image_url","image_url":{"url":"data:image/png;base64,<PNG_BASE64>"}},{"type":"text","text":"<问题>"}]
```

| 图 | 问题 | 实测回答 | 结束原因 |
| --- | --- | --- | --- |
| 无 | 17加25等于多少？只回答数字。 | 42 | stop |
| A | 图片中有几个彩色圆形节点？请分别说明每种颜色有几个。 | 图片中有五个彩色圆形节点。其中，一个橙色节点，四个蓝色节点。 | stop |
| B | 图片中有几个彩色圆形节点？请分别说明每种颜色有几个。 | 图片中有八个彩色圆形节点，其中四个红色节点（标记为a, b, c, d），四个蓝色节点（标记为α, β, γ, δ）。 | stop |
| A | 图片中有几个彩色圆形节点？请分别说明每种颜色有几个。 | 图片中有五个彩色圆形节点。其中，一个橙色节点，四个蓝色节点。 | stop |
| A | 最上方的圆点是什么颜色？只回答颜色。 | 橙色 | stop |
| B | 最左侧红色圆点里的英文字母是什么？ | 最左侧红色圆点里的英文字母是"d"。 | stop |
| 无 | 中国的首都是哪里？简短回答。 | 北京 | stop |

按 A、B、A 的顺序切换图片，两次 A 的回答一致。图片请求前后的纯文本均正确。

### Mamba-1.4B 对照

这个检查点是基础续写模型。无示例时，中文首都题出现循环，苹果题漏掉减法并回答 42。给出问答示例并在首个换行停止时，英文和中文分别返回 `"Paris."` 和 `"北京。"`。续写与停止逻辑通过，开放域问答仍有限制。

使用同一目录的权重和 tokenizer，以 Transformers `AutoModelForCausalLM` 在 CPU 上用 FP32 参考实现重跑。使用 `add_special_tokens=False`、`do_sample=False`、`num_beams=1`、`use_cache=True`、`repetition_penalty=1.0`、`pad_token_id=0`，生成上限与各条服务请求一致。核对时在 InfiniLM 服务追加 token 后记录 ID，不改变采样、返回值或 EOS 配置。

- 前七条无额外停止串的请求，输入 ID 逐条一致，输出 **296/296 个 token ID 一致**，也与前次 Transformers GPU 参考结果一致。中文第一条在上限处截断了多字节字符，完整 token 对比消除了文本解码差异。
- 两条示例问答增加 `"stop":["\n"]`。截至停止处的 9 个 token 均与参考输出前缀一致。
- 最后四条用例分别发往聊天、补全接口，各测一次。两个接口共生成 18 个 token，均在模型的 `eos_token_id=0` 处停止，与参考输出一致，分别生成 3、1、3、2 个 token（含 EOS）。第二条首个 token 就是 EOS，预期正文为空。

聊天为 `/v1/chat/completions` 单条用户消息，补全为 `/v1/completions` 的 `prompt` 字段。表内输入用 JSON 字符串表示，`\n` 表示换行。两种接口均使用 `temperature=0`、`stream=false`。

| 接口 | max_tokens | 输入 | 回答或节选 | 结束原因 |
| --- | --- | --- | --- | --- |
| 聊天 | 64 | `"中国的首都是哪里？请用一句话回答。"` | **答：** 首都是指中国的首都。 **答：** 首都是指中国的首都。 **答：** 首都是指中国的首都。 ** | length |
| 聊天 | 64 | `"小明原来有 17 个苹果，又买了 25 个，送给朋友 6 个。现在还有几个？请写出算式和结果。"` | **答：** **算式：** 17 + 25 = 42 **结果：** … 解题思路：** 1. 苹果的数量是 17 + 25 = 42 2. 苹 | length |
| 聊天 | 64 | `"What is the capital of France? Answer with one complete English sentence."` | A: The capital of France is Paris.  … . A: The capital of France is Paris | length |
| 聊天 | 32 | `"Question: What is the capital of Germany?\nAnswer: Berlin.\n\nQuestion: What is the capital of France?\nAnswer:"` | Paris. Question: What is the capita …  D.C. Question: What is the capital | length |
| 聊天 | 24 | `"The largest planet in the solar system is"` | Jupiter, which is about four times  … planet in the solar system, and the | length |
| 补全 | 24 | `"The capital of France is"` | Paris. The capital of the United St … ton, D.C. The capital of the United | length |
| 补全 | 24 | `"Water boils at"` | 212°F (100°C). **2.** Add the water to the pot and bring to a boil | length |
| 聊天，换行停止 | 32 | `"Question: What is the capital of Germany?\nAnswer: Berlin.\n\nQuestion: What is the capital of France?\nAnswer:"` | Paris. | stop |
| 聊天，换行停止 | 32 | `"问：法国的首都是哪里？\n答：巴黎。\n\n问：日本的首都是哪里？\n答：东京。\n\n问：中国的首都是哪里？\n答："` | 北京。 | stop |
| 两种接口 | 12 | `"Company Information\n\nHome \| About \| Contact \| Privacy Policy \| Terms of Use\n\nCopyright 2015. All Rights"` | Reserved. | stop |
| 两种接口 | 12 | `"The meeting will take place on Monday at 10 a.m. Please confirm your attendance.\n\nThanks,\nJohn"` | 空正文，首个 token 即 EOS | stop |
| 两种接口 | 12 | `"This article was originally published on September 12, 2019. All rights"` | reserved. | stop |
| 两种接口 | 12 | `"感谢您的阅读！\n\n（完"` | ） | stop |

## 此前六模型验证的服务日志与图执行证据

启动和请求结束时的 `/health` 均为 `healthy`。日志中均有 `Using Paged KV Cache`、`Application startup complete` 和 `Application shutdown complete`，未见 Static KV Cache、服务堆栈异常或 HTTP 500。

| 模型 | 请求数 | 服务状态 | 解码步数 | 图记录实测 / 预期 | 日志判读 |
| --- | --- | --- | --- | --- | --- |
| Mamba-1.4B | 17 | healthy，正常退出 | 306 | 306 / 306 | GPTNeoXTokenizer 提示忽略 BPE 空格清理选项。7 条续写达上限，另外 10 条正常停止。 |
| VideoNSA | 11 | healthy，正常退出 | 205 | 205 / 205 | 出现 `rope_scaling`、`mrope_section` 配置提示及图像尺寸参数弃用警告。图文切换正常。 |
| Qwen3-30B | 4 | healthy，正常退出 | 155 | 620 / 620 | 动态路由包含主机段。4 条均正常停止。 |
| FM9G-80B | 4 | healthy，正常退出 | 210 | 840 / 840 | 权重加载和 TP4 图准备完成。4 条均正常停止。 |
| Qwen3-235B | 4 | healthy，正常退出 | 86 | 688 / 688 | 动态路由包含主机段。4 条均正常停止。 |
| DeepSeek-V4 | 4 | healthy，正常退出 | 291 | 291 / 291 | 通用图预备跳过，专用解码计划完成捕获和复用。4 条均正常停止。 |

计数从每个请求生成的第二个 token 开始。首个 token 由 prefill 产生。Mamba 包括全部 17 条请求，首个 token 即 EOS 的请求不产生后续解码步。VideoNSA 包括 7 条图文补充请求。

- Mamba 和 VideoNSA 统计单卡 `OWNED_DECODE`。Mamba 的图包含主机段，VideoNSA 的图像预处理未计入解码步数。
- Qwen3 和 FM9G 同时核对 `V4_GRAPH_LOOKUP reason=success` 与 `V4_GRAPH_WORKER graph=1 output=1`。每步每个 TP rank 各有一条记录，预期等于解码步数乘 TP。
- DeepSeek 按每步的 `DSV4_DECODE_PLAN capture` 或 `hit` 计数，核对 `device=1 host=0` 和 `draft=0`。本轮有 1 次 capture、290 次 hit。通用路径打印的 `Graph preparation skipped` 对应通用图初始化，解码实际走 V4 专用路径。

## W8A8 合并后复测

2026-12-30 在 BW1000 上使用 [InfiniLM `c6f4fb9cb25d`](https://github.com/InfiniTensor/InfiniLM/commit/c6f4fb9cb25dea4fb922fde71a3d5ff06fb93317) 重新编译安装。InfiniCore 和三个子模块沿用上表版本。两次服务加载的 `_infinilm` 扩展 SHA-256 前 16 位均为 `2f6f85daac507cb4`。原生 `test_paged_input_copy` 通过，`test/runtime` 通过 166 项、跳过 24 项。

合并前，`52256e141f` 可运行 FM9G W8A8。Qwen3 MoE 在模型初始化时抛出 `Qwen3MoE requires NONE quantization`。此次修复支持海光平台的 compressed-tensors W8A8、BF16 激活和 TP 专家切分，关闭 EP。gate 和 up 的缩放系数随输出通道分片，down 的缩放系数在各 rank 保留完整副本。专家计算调用 `W8a8ExpertsInfinilm`，随后使用原有 TP 归约。

### 运行结果

从[服务启动脚本](#服务启动脚本)选择 `fm8` 和 `q2358` 依次运行，权重目录名见下表。两次均使用 `--enable-graph --enable-paged-attn --attn flash-attn`。服务日志显示 `Using Paged KV Cache`，未启用 Static Cache。进程实际加载了 FlashAttention 扩展。

| 权重目录 | TP | 问答通过 | 解码步数 | 图执行记录实测 / 预期 | 设备段 / 主机段 |
|---|---:|---:|---:|---:|---:|
| FM9G_80B_SFT_MHA_qwen2_w8a8 | 4 | 4/4 | 200 | 800/800 | 1 / 0 |
| Qwen3-235B-A22B-Channel-INT8-w8a8 | 8 | 4/4 | 178 | 1424/1424 | 95 / 94 |

两次服务在请求前后均返回 `healthy`，8 条请求均返回 HTTP 200 和 `finish_reason=stop`，无服务异常或乱码，随后正常退出。逐条核对 `V4_GRAPH_LOOKUP reason=success` 和 `V4_GRAPH_WORKER graph=1 output=1`，两项计数分别等于解码步数乘以 TP。Qwen3 的动态 MoE 路由在主机段调度，设备图与主机段交替执行。

### 对话结果

使用[请求示例](#请求与回答)中的四条原始问题、对话历史和生成上限。`temperature=0`，`stream=false`。仅 Qwen3-235B W8A8 额外传入 `"chat_template_kwargs": {"enable_thinking": false}`。下表摘录回答，景点仅保留地名。

| 测试项 | FM9G W8A8 | Qwen3-235B W8A8 |
|---|---|---|
| 中文首都问答 | 北京是中国的首都。 | 中国的首都是北京。 |
| 带历史的景点追问 | 故宫、长城、天安门广场 | 故宫、长城、天安门广场 |
| 苹果数量计算 | 17 + 25 − 6 = 36 | 17 + 25 − 6 = 36 |
| 法国首都英文问答 | The capital of France is Paris. | The capital of France is Paris. |

与合并前的 FM9G 构建和 Qwen3 修复副本逐条比较，8 条请求的返回正文均一致。本次结论限于以上两套权重和指定 TP 配置的对话功能。未测吞吐、时延或完整精度。

## W8A8 服务困惑度

2026-12-30 在 bw1000-29 上测试 InfiniLM `119bb705` 加当时的 Python 评分修复。完整修复已提交到 `f4c7a8c8`，请检出此提交复现。单独的 `119bb705` 不支持下方 `--token-ids` 参数。按[服务启动脚本](#服务启动脚本)依次运行 `fm8`、`q2358` 和 `ds`，均开启 Graph 和 Paged Cache，关闭前缀缓存。评分调用 `/v1/completions`，设置 `echo=true` 和 `logprobs=0`。服务通过全位置预填充获得 logits，单步解码图由后续对话请求单独验证。

| 模型 | TP | 注意力后端 | 窗口 | 有效 token | 总 NLL | PPL |
|---|---:|---|---:|---:|---:|---:|
| FM9G-80B W8A8 | 4 | FlashAttention | 326 | 333,010 | 905,679.0299 | **15.1754** |
| Qwen3-235B-A22B W8A8 | 8 | FlashAttention | 292 | 298,647 | 529,813.7373 | **5.8947** |
| DeepSeek-V4-Flash-Channel-INT8-w8a8 | 8 | 原生分页 MLA，启用 FlashMLA 预设，关闭 MTP | 281 | 287,456 | 457,499.3415 | **4.9113** |

三次使用相同的 `Salesforce/wikitext` 数据集，配置为 `wikitext-2-raw-v1`。将 test 集的 4,358 条 `text` 用单个换行符连接，UTF-8 文件的 SHA-256 为 `aca2f46735043bcfd0a44eca981d04627b9cdf74c4c9a04bf0856d04066f58fc`。不加 BOS 或聊天模板，按 1,024 个 token 切分非重叠窗口，保留尾窗。每窗跳过首 token，按 `exp(总 NLL / 有效 token 数)` 计算。不同分词器下的每 token PPL 不宜直接用于跨模型排名。

以下命令适用于本次服务。将 `MODEL_DIR` 设为正在提供服务的模型目录，`BASE` 设为服务地址（如 `http://127.0.0.1:8000`，不带 `/v1`），`CORPUS` 设为上述 UTF-8 文件路径。使用缓存或联网加载数据集时可以省略 `--text-file` 参数及其路径。

```bash
MODEL_ID=$(curl -fsS "$BASE/v1/models" | python -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
python scripts/test_ppl_service.py --base-url "$BASE" --model "$MODEL_ID" \
    --model-path "$MODEL_DIR" --token-ids --chunk 1024 --timeout 300 \
    --text-file "$CORPUS"
```

原版 FM9G 评分请求因缺少页表和槽位映射返回 HTTP 500。修复后通过调度器的页管理器申请独立页面，在成功或异常退出时释放。客户端使用与服务相同的 FM9G 序列化分词器，并直接发送 token ID，避免跨窗口解码再分词。三个模型均复算首窗，并对照同一句英文的文本和 token ID 评分。每个服务随后回答“中国的首都是哪里？请用一句话回答。”并返回北京，健康检查通过。

三次首窗复算的总 NLL 差值均为 0。文本和 token ID 两种输入对 “The capital of France is Paris.” 的 6 个有效位置评分逐项一致。DeepSeek 另做一次因果性检查，在长度为 1,024 的窗口中替换后 512 个 token，前 511 个有效位置的评分最大绝对差为 0。

问答阶段，FM9G 和 Qwen3 分别记录到 20 和 40 条各 rank 的 `V4_GRAPH_WORKER graph=1 output=1` 日志。DeepSeek 使用专用解码图，`DSV4_DECODE_PLAN` 记录 1 次捕获和 18 次复用。三个服务均正常停止。
