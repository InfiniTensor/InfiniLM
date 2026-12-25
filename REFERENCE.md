# 参考资源说明（REFERENCE.md）

> 对应 `HONOR_CODE.md` **情况 2**：本次提交参考了外部开源参考模型实现、算子语义规范与硬件软件栈文档，以下逐项如实披露。
>
> - **小组名称**：AAA野生蒜子开发（中国科学技术大学）
> - **成员**：郑明健、张婧祎（GitHub ID：`yorha2B0826`）
> - **赛题**：2026 秋季启元人工智能大赛 — 推理引擎赛道 题目 1（`T2-1-1`，`model_type = gemma4`，覆盖 `gemma-4-E2B-it` / `E4B-it` / `31B-it` / `26B-A4B-it`）
> - **配套 PR**：
>   - `InfiniLM`：https://github.com/InfiniTensor/InfiniLM/pull/682
>   - `InfiniOps`：https://github.com/InfiniTensor/InfiniOps/pull/1115
>   - `InfiniRT`：https://github.com/InfiniTensor/InfiniRT/pull/63

---

## 参考资源 1：HuggingFace Transformers

1. **参考开源项目/资源名称**：HuggingFace `transformers`（Gemma 4 参考模型与多模态处理器）
2. **参考资源链接**：<https://github.com/huggingface/transformers>
3. **参考的具体内容**：
   - `src/transformers/models/gemma4/modeling_gemma4.py`、`configuration_gemma4.py`：核对 Gemma 4 模型结构数学定义，包括混合滑动窗口/全局注意力（`head_dim=256/512`、`attention_k_eq_v`）、KV 共享层映射（`num_kv_shared_layers`）、逐层嵌入 PLE（`embed_tokens_per_layer` / `per_layer_model_projection`）、128 专家 Top-8 稀疏 MoE 路由缩放与专家下投影缩放、2D 轴向 RoPE 视觉塔及 12 层 Conformer 音频塔的前向公式与缩放常数；
   - `src/transformers/models/gemma4/processing_gemma4.py`、`feature_extraction_gemma4.py`：核对图像 patch 切分、2D 位置坐标与空间池化规则、以及 16 kHz 单声道梅尔频谱特征提取参数。
4. **本人对参考内容的修改与优化说明**：
   - 全部核心计算均在 `InfiniLM`（`csrc/models/gemma4/*`）中以原生 C++ + `InfiniOps` GPU 算子独立重新实现，未在推理主路径调用 `transformers` 的模型前向代码；
   - 在完全保持无损 BF16 数学等价的前提下，独立实现了加载期权重合并与缩放折叠（Vision/Audio `QKV` 与 `GateUp` 合并、`attention_k_eq_v` QK 合并、`layer_scalar` / `router.scale` / `per_expert_scale` / PLE `sqrt(0.5)` 折叠）、MoE 双 RMSNorm 融合、音频冗余 `contiguous()` 消除、跨请求多模态缓存 `Tensor::empty_parameter` 持久化、以及全 4 模型单段 Decode Graph Capture；
   - 在 `python/infinilm/processors/gemma4_processor.py` 中，用 32 线程 PyTorch 多相 `conv1d`（与 `scipy.signal.resample_poly` 最大误差 `5.96e-8`）及 32 线程 `torch.fft.rfft` 重写了音频重采样与梅尔频谱前处理，大幅压缩音频预处理延迟。
5. **开源协议类型**：Apache-2.0
6. **其他补充说明**：测试阶段仅使用 `transformers` 作为参考基准进行 HF 逐字对齐核验（`E4B` 20/20、`26B-A4B` 20/20 逐字一致）。

---

## 参考资源 2：vLLM

1. **参考开源项目/资源名称**：vLLM（标准算子接口语义参考）
2. **参考资源链接**：<https://github.com/vllm-project/vllm>
3. **参考的具体内容**：
   - `gelu_tanh_and_mul`、`fused_experts(..., activation="gelu")`、`topk_softmax`、`moe_align_block_size`、`FlashAttnWithKvcache` / PagedAttention 等公开算子的输入输出张量形状与接口语义定义。
4. **本人对参考内容的修改与优化说明**：
   - 严格遵循赛题第 7.6 节要求，在 `InfiniOps` 中仅新增与 vLLM/HF 语义对齐的标准公开算子 `GeluTanhAndMul` 和 `MoeFusedDenseGelu`（契约文档见 `docs/gemma4_operator_alignment.md`），未引入任何私有非标准公共算子 API；
   - 全部 Mars / MetaX Wave64 底层 GPU 内核均为本团队独立编写与优化：包括零同步单 Wave64 保序 `uint32_t` 键值打包 `TopkSoftmax`（6.70×）、128-bit `uint4` Wave64 `Argmax`、零原子严格保序 128-Chunk 并行 `MoeAlignBlockSize`（9×–22.8×）、零屏障 `DecodeDownWave64_8x8_R4` 与全异步设备端指针表 `MoeFusedDenseGelu` Prefill（2.35×）、128-bit 通用跨步 `Copy`（5.81×）、以及 `head_dim=512` `SubWave16` 分块解码注意力核。
5. **开源协议类型**：Apache-2.0
6. **其他补充说明**：未直接复制 vLLM CUDA/HIP 源码。

---

## 参考资源 3：InfiniTensor 上游既有仓库

1. **参考开源项目/资源名称**：`InfiniTensor/InfiniLM`、`InfiniTensor/InfiniOps`、`InfiniTensor/InfiniRT`
2. **参考资源链接**：
   - <https://github.com/InfiniTensor/InfiniLM>
   - <https://github.com/InfiniTensor/InfiniOps>
   - <https://github.com/InfiniTensor/InfiniRT>
3. **参考的具体内容**：
   - `InfiniLM` 既有模型注册机制（`INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL`）、`PagedCompiler` / `RankWorker` 图捕获框架、`BasicLLMProcessor`、`LLMEngine` / `AsyncLLMEngine` 与 OpenAI 服务框架；
   - `InfiniOps` 算子注册模板、代码生成脚本（`scripts/generate_wrappers.py`）与 `mars` / `metax` 后端骨架；
   - `InfiniRT` `ReusableMemoryPool` 显存池实现（`src/reusable_memory_pool.cc`）。
4. **本人对参考内容的修改与优化说明**：
   - 在 `InfiniRT` `ReusableMemoryPool` 中新增 OOM 自动 `trim_locked_()` 重试与精准尺寸大块回退，解决 `31B` 在 64 GiB 单卡启动 OOM；
   - 在 `InfiniLM` 通用引擎中以零 Gemma 特判、全模型通用的方式新增 `b=1` Decode Graph 内捕获贪心 `Argmax`、24B 打包单次异步 H2D + 8B Pinned D2H、零分配 `from_blob` 单步解码输入、`ctypes` 标量直读、`threading.Event` 即时唤醒及非流式请求解码/队列合并；
   - 在 `InfiniOps` 中同步完善 `mars` 与 `metax` 双端 Wave64 内核与 20+ 算子 `capture_safe() = true`。
5. **开源协议类型**：Apache-2.0 / MIT（按各上游仓库 LICENSE）
6. **其他补充说明**：三个仓库的改动通过配套 PR（`InfiniRT#63`、`InfiniOps#1115`、`InfiniLM#682`）同步提交。

---

## 参考资源 4：PyTorch、SciPy、FFmpeg 及硬件软件栈

1. **参考开源项目/资源名称**：PyTorch、SciPy、FFmpeg、HPCC 3.8.2（Mars X203 软件栈，含 `hcBLAS` / `hcRuntime`）与 MetaX MACA（`mcBLAS` / `mcRuntime`）
2. **参考资源链接**：
   - PyTorch：<https://pytorch.org/>
   - SciPy：<https://scipy.org/>
   - FFmpeg：<https://ffmpeg.org/>
   - HPCC / MACA 工具链：由赛事平台硬件环境预装
3. **参考的具体内容**：
   - `hcblasGemmGroupedBatchedEx`、HPCC/MACA Wave64 shuffle 指令（`__shfl_xor_sync(UINT64_MAX, ..., 64)`）与异步流拷贝 API 规范；
   - `scipy.signal.firwin`（Kaiser 窗设计）与 `ffmpeg`（WAV/MP3 解码为 16 kHz 单声道 PCM）用于 Python 控制面音频前处理。
4. **本人对参考内容的修改与优化说明**：
   - 仅调用设备环境预装的官方运行时/BLAS API，未修改或再分发任何厂商库；所有模型张量计算均在 GPU 端通过 `InfiniOps` 完成（0 CPU 算子回退）。
5. **开源协议类型**：PyTorch BSD-3-Clause；SciPy BSD-3-Clause；FFmpeg LGPL/GPL（以系统外部命令调用，未静态链接或再分发）；厂商栈按赛事环境许可使用。
6. **其他补充说明**：无。

---

## 参考资源 5：Google Gemma 4 官方模型配置与赛事评测包

1. **参考开源项目/资源名称**：Google Gemma 4 模型系列（`google/gemma-4-E2B-it` / `E4B-it` / `31B-it` / `26B-A4B-it`）及赛事官方评测套件 `gemma4_eval_package.zip`
2. **参考资源链接**：
   - <https://huggingface.co/collections/google/gemma-4>
   - 官方赛题文档与诚信守则模板（InfiniTensor 赛事平台提供）
3. **参考的具体内容**：
   - 各模型 `config.json` 配置结构与 safetensors 权重键名映射；
   - 官方评测脚本（`verify_assets.py`、`run_text_correctness.py`、`run_image_inference.py`、`run_audio_inference.py`、`run_benchmark.py`）用于端到端验收。
4. **本人对参考内容的修改与优化说明**：未修改任何官方评测脚本或评测资产，未将模型权重或评测资产纳入 git 仓库。
5. **开源协议类型**：Gemma Terms of Use；赛事材料归主办方所有。
6. **其他补充说明**：本地归档的官方评测原始输出均严格按未修改评测包实机跑出。

---

## 独立完成声明

除上述明确列出的参考资源外，本次三个配套 PR（`InfiniLM#682`、`InfiniOps#1115`、`InfiniRT#63`）中的模型适配代码、处理器优化、通用解码图引擎优化、Wave64 GPU 算子内核、单元测试与文档均为本参赛团队 **AAA野生蒜子开发**（郑明健、张婧祎，GitHub ID：`yorha2B0826`）在比赛期间独立设计与编写，未复制其他参赛选手的代码或方案，未接受第三方代码支持。
