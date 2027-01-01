# BW1000 跨服务器环境与输入准备

[返回部署入口](README.md) · [服务与 PPL](bw1000-multimodel-validation.md) · [双端性能](bw1000-five-models.md)

这份清单来自 bw1000-28 的历史环境和工作目录。新脚本与下列跨机部署命令尚未在另一台机器运行。镜像、HCU 软件包、VideoNSA 原生实现、权重和测试输入需通过有权限的渠道取得，仓库不分发这些文件。

## 1. 硬件和软件基线

| 项目 | 参考环境 |
|---|---|
| 加速卡 | 8 张 BW1000，gfx936，每张约 64 GiB，TP8 需要卡间互联 |
| 宿主机 | Linux x86-64，内核 5.15.0-25-generic，hycu 6.3.30-V1.4.1a |
| 容器 | Ubuntu 22.04.5，DTK 26.10，默认路径 `/opt/dtk` |
| 编译 | GCC 11.4、CMake 3.29、Ninja、Git、xmake、hipcc、Python 开发头、pybind11 3.1.0 |
| Python | 3.12.12，Torch 2.11.0 HCU，C++11 ABI 1，Transformers 5.23.0，tokenizers 0.23.3 |
| 对照引擎 | vLLM HCU，服务日志版本 `0.28.1+das.29071fe.dtk2610`，原生 VideoNSA 注册 |
| 资源 | 可写源码、编译和缓存空间，FM9G 分片另需约 151 GiB，建议为转换单独预留 170 GiB 以上。内存需容纳映射权重、单个 20 GiB 分片副本和服务加载峰值 |
| 隔离 | 本机回环端口 21928、21929，两端串行运行，脚本要求 8 张卡使用量分别不超过 128 MiB |

原容器基于本地镜像 `pepe:migrated`，镜像 ID 为 `sha256:3a3e12a8a6a26174d7e37bd13f7ce8bb7ec6260460efca7beb49fab0736b3828`。该 ID 只标识基础镜像。容器写层中的 vLLM 修改和挂载文件需另外准备。没有可公开拉取的镜像地址记录。向环境维护方取得授权的完整镜像或同版本软件包，并核对镜像清单。宿主机驱动与设备由平台管理员配置。

## 2. 启动容器

在宿主机使用 Bash。将下列变量换成实际路径。镜像可从授权仓库使用 `docker pull 仓库地址@sha256:清单摘要` 获取，也可使用 `docker load -i /path/to/approved-image.tar` 导入。选定的镜像应含 DTK 和编译工具。参考环境使用 host IPC，需要在允许共享 IPC 的专用节点执行。工作区内保留 Git 仓库和编译结果。

```bash
set -eo pipefail
export IMAGE=pepe:migrated
export WORK=/path/to/empty-work
export WEIGHTS=/path/to/authorized-models
export INPUTS=/path/to/authorized-inputs
mkdir -p "$WORK"
docker image inspect "$IMAGE" --format '{{.Id}} {{json .RepoDigests}}'
docker run --rm -it --ipc=host \
  --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri \
  --mount "type=bind,src=$WORK,dst=/work" \
  --mount "type=bind,src=$WEIGHTS,dst=/models,readonly" \
  --mount "type=bind,src=$INPUTS,dst=/inputs,readonly" \
  -w /work "$IMAGE" bash
```

在同一个容器内完成编译和双端测试。若需第二个终端，在宿主机使用 `docker exec -it <容器名或ID> bash`，进入 `/work/InfiniLM` 并重新加载环境脚本。两端均只监听容器内的回环地址。

## 3. 依赖与 VideoNSA

完成[主仓库检出](README.md#2-获取源码和固定依赖)后再执行下方命令。若镜像已包含批准的软件栈，跳过安装。否则请在独立容器中使用覆盖 Python 3.12 和所有传递依赖的 HCU wheelhouse。先核对维护方提供的包摘要，再安装。下方清单记录直接依赖及参考环境中的发行包版本，vLLM 发行包与服务日志的版本字符串有差异。

```bash
cd /work/InfiniLM
source /opt/dtk/env.sh
python -m pip install --no-index --find-links=/inputs/wheels \
  -r examples/hygon_bw1000/requirements-hcu.txt
python -m pip check
```

五套 BF16 服务的 [bw_load.py](../../examples/hygon_bw1000/bw_load.py) 通过 PyTorch 加载 vLLM 的 `_C_stable_libtorch` 与 `_moe_C_stable_libtorch`。即使只启动 InfiniLM，也需要这两份版本和 ABI 匹配的扩展。

**VideoNSA 对照端还需原生实现。** 原环境在 `vllm/model_executor/models/` 中提供 `qwen2_5_vl_videonsa.py`、`videonsa_selection.py`，并在 `registry.py` 中注册下列两个类。前者处理原生模型和图像路径，选择算子依赖 Triton。普通 vLLM wheel 可能缺少这些改动。

| 注册类别 | 架构名称 | 实现模块 |
|---|---|---|
| 文本 | `VideoNSAForCausalLM` | `qwen2_5_vl_videonsa` |
| 多模态 | `VideoNSAForConditionalGeneration` | `qwen2_5_vl_videonsa` |

优先使用包含上述改动的授权镜像。若维护方只提供这三个文件，必须确认与当前 HCU vLLM 构建匹配，将它们放入 `/inputs/videonsa-native/`，在专用容器里复制当前 vLLM 包，安装到独立位置。以下步骤需在安装 wheel 之后执行。每次启动新终端时在加载 env.sh **之后**为 vLLM 指定该位置。InfiniLM 的服务脚本会自行重设 PYTHONPATH。

```bash
source examples/hygon_bw1000/env.sh
site=$(python -c 'import sysconfig; print(sysconfig.get_path("platlib"))')
overlay="$BW_WORK/vllm-native"
mkdir -p "$BW_WORK"
mkdir "$overlay"
cp -aL "$site/vllm" "$overlay/vllm"
for f in registry.py qwen2_5_vl_videonsa.py videonsa_selection.py; do
  install -m 644 "/inputs/videonsa-native/$f" "$overlay/vllm/model_executor/models/$f"
done
export PYTHONPATH="$overlay"
bash "$BW/check_env.sh"
```

如需使用此副本，请让当前终端保持 `export PYTHONPATH="$BW_WORK/vllm-native"`。使用 `env.sh` 时会清理旧 PYTHONPATH，因此每次加载后需重新设置。离线安装还应事先准备 xmake 依赖缓存及源码子模块。

## 4. 资源清单

将[八个模型目录](README.md#1-环境与输入)置于 `/models` 下。使用与量化格式和分词器匹配的模型快照，保留供应方的版本、分片校验清单及使用许可。历史记录未包含每个权重的完整文件摘要。准备脚本记录文件大小与配置、分词器摘要，不能替代供应方的逐文件校验。

| 文件或目录 | 用途 |
|---|---|
| `/inputs/bus.jpg` | VideoNSA 图像问答，SHA-256 为 `3dd98506195e4c88400a8c546178480ca1267530b599f224ef06e0d610cfca83` |
| `/inputs/encoding_dsv4.py` | 仅 DeepSeek 原目录缺少 `encoding/encoding_dsv4.py` 时使用。该文件会执行，必须来自可信来源，SHA-256 为 `bdbd57c132a1b3725042323d02b98b9d1df28e5f388f134399555d041f5055e0` |
| `/inputs/wikitext-2-raw-test.txt` | 精度测试的离线文本，SHA-256 为 `aca2f46735043bcfd0a44eca981d04627b9cdf74c4c9a04bf0856d04066f58fc` |
| `/inputs/wheels/`、`/inputs/videonsa-native/` | 仅在镜像缺少相应依赖时提供 |

所有资源均使用绝对路径，模型目录包含 `config.json`、`tokenizer.json` 和 `tokenizer_config.json`。FM9G BF16 需要单个 `pytorch_model.bin`，另外七套模型需要 `model.safetensors.index.json` 和列出的全部分片。VideoNSA 还需要 `chat_template.jinja`、图像处理配置及词表文件。

[模型准备脚本](../../examples/hygon_bw1000/prepare_models.py)在 `BW_ASSETS` 下生成本机视图。原始模型只读挂载，派生目录含指向原挂载的链接，跨机时应重新准备。

- FM9G 两套 Qwen2 转换在本地副本使用 8192 上下文、关闭滑动窗口并设置 LlamaTokenizerFast，保留原量化参数。BF16 使用 CPU mmap 和 weights_only 打开原权重，按层顺序以 20 GiB 为分片目标，逐张量核对形状、类型和数值。参考权重产生 8 片。单独生成不含模型 config 的分词器目录。
- VideoNSA 的 vLLM 视图复用同一份权重和模板，将顶层与 text_config 的位置编码类型设为 mrope，保留 mrope_section，设置 window_size=256 和 block_counts=32。使用已注册的原生实现。InfiniLM 仍读原始配置。
- DeepSeek 视图指向核对过的编码文件。脚本写出 `manifest.json`。已有目标目录时拒绝覆盖，可选择新的 `BW_ASSETS` 后重新加载环境。

## 5. 环境变量和排障

| 变量 | 默认值或行为 |
|---|---|
| `BW_WORK` | 仓库同级的 `bw1000-work`，保存安装、分片和 vLLM 缓存 |
| `SOURCE_MODELS`、`BW_INPUTS` | `/models`、`/inputs`，均为只读来源 |
| `INFINI_ROOT`、`BW_ASSETS` | `$BW_WORK/install`、`$BW_WORK/prepared` |
| `MODEL_ROOT`、`DS_ROOT` | env.sh 设置为 `$BW_ASSETS/models` |
| `BUS_JPEG`、`DS_ENCODER`、`CORPUS` | 可在加载环境前覆盖，默认语料写入 `$BW_WORK/wikitext-2-raw-test.txt` |
| `VLLM_CACHE_ROOT` | `$BW_WORK/vllm-cache`，建议预留数十 GiB，实际用量随模型和编译缓存而变 |

首次启动时 JIT 和大模型读盘可能较慢，可提高 `--startup-timeout`。出现未知架构时核对原生注册、PYTHONPATH 与软件版本。扩展导入失败时先核对 HCU wheel、DTK、ABI 和库路径。性能不一致时记录卡频、功耗、互联、其他负载、缓存命中率和 JIT 日志。不要将其他任务占用的 GPU 强制释放。
