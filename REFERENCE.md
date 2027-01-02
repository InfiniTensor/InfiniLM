# 参考资源说明（REFERENCE.md）

> 对应 `HONOR_CODE.md` 情况 2：本次提交参考了外部开源代码、模型实现与文档，以下逐条如实披露。
> 参赛者：张乐行（GitHub ID：`bluemoon-o2`）；赛题：2026 秋季启元人工智能大赛推理引擎赛道 `model_type = gemma4_unified`（`google/gemma-4-12B-it`）。
> 本文件覆盖 `csrc/models/gemma4_unified/`、processor、checkpoint remap、测试与 InfiniCore/InfiniOps 子模块改动。

---

## 参考资源 1：HuggingFace Transformers（`gemma4_unified` 原生实现）

1. **名称**：Transformers `gemma4_unified` 模型、配置与 processor 实现
2. **链接**：<https://github.com/huggingface/transformers/tree/main/src/transformers/models/gemma4_unified>
   本地对照版本：`transformers==5.10.0` 与 `transformers==5.20.2`（模型目录 `transformers_version = 5.10.0.dev0`）。
3. **参考的具体内容**：
   - `modeling_gemma4_unified.py`：`Gemma4UnifiedConfig` 字段解析、`Gemma4UnifiedRMSNorm`、`Gemma4UnifiedTextDecoderLayer`、`Gemma4UnifiedAttention`（q/k/v norm、`attention_k_eq_v`、sliding/full 混合层、`padded`/`bidirectional` mask 构造、`apply_rotary_pos_emb` 的 staged BF16 舍入）、`Gemma4UnifiedVisionEmbedder`（LN1→Dense→LN2→pos embedding→LN3→RMSNorm→Linear）、`Gemma4UnifiedMultimodalEmbedder`（audio 无 scale RMSNorm→Linear）、`Gemma4UnifiedForConditionalGeneration.forward`（embedding 替换、tied `lm_head`、`final_logit_softcapping` 的 `tanh(x / cap) * cap`）；
   - `configuration_gemma4_unified.py`：48 层、hidden 3840、16 Q / 8 KV、sliding 256 / full 512 head_dim、1024 sliding window、p-RoPE 参数；
   - `processing_gemma4_unified.py`：image/audio placeholder 展开、patch/audio frame 裁剪、`pixel_values`/`input_features` 形状与 processor 输出格式；
   - 作为 greedy 输出正确性参考的 HF 原生实现与本地自建 20 条文本题组（非官方固定集）（`hf_ref.py`、`acceptance_text_20.py`、`test/bench/bench_gemma4_unified_cuda_bonus.py`）。
4. **本人对参考内容的修改与优化说明**：
   - 按 InfiniLM / InfiniOps 既有组件重写为 C++ 模型实现，拆分 `gemma4_unified_config`、`_text`、`_attention`、`_image_projection`、`_audio_projection`、`_for_conditional_generation` 等模块；
   - 新增 `Gemma4UnifiedProcessor` 复用 HF processor 生成的 token/媒体输入，但把 padding 裁剪与元数据准备落到 InfiniLM 的 processor 接口；
   - 新增 checkpoint remap（`_remap_gemma4_unified`）把 677 个 HF 权重键映射到 InfiniLM 命名；
   - MetaX 适配额外引入 `libmcFlashAttn` 预填充路径（见参考 5）与 InfiniOps 数值舍入对齐（见参考 4），这些不是直接复制 HF 代码。
5. **开源协议**：Apache-2.0。
6. **其他说明**：正确性验证使用的是本人本地自建的 22 题（20 条文本 + 1 条图像 + 1 条音频，`max_new_tokens=128`）及自建的 20 条文本题组，参考输出由同机 HF Transformers 生成；**这些题目不是主办方发布的官方固定评测集**。最新本地结果：Mars C550（HPCC 3.8.2.5 / Mars X203）为 **22/22**（文本 20/20、图像 1/1、音频 1/1），A100 CUDA Eager 与 CUDA Graph 均为 **22/22**，Ascend 910B2 新容器为 **22/22**（文本 20/20、图像 1/1、音频 1/1；参考为同平台 NPU HF Transformers 5.14.1 `sdpa` 输出）；旧 Ascend 容器相对 A100 reference 为 19/22（文本 17/20、图像 1/1、音频 1/1），两次参考环境不同。C500 历史记录为 18/20 文本。官方 correctness 与 benchmark 以主办方复测为准；详细日志见 `交付检查记录.md`、`验收记录-20261219/`、`验收记录-20261216/` 与 `验收记录-20261206/`。

## 参考资源 2：vLLM（Gemma 4 / Gemma 4 Unified 实现与 MetaX 后端）

1. **名称**：vLLM 上游 Gemma 4 模型实现与 MetaX 插件
2. **链接**：<https://github.com/vllm-project/vllm>；本地对照克隆 `/home/bluemoon/projects/Infini/c500-refs/vllm-metax`（MetaX 插件，非完整上游）。
3. **参考的具体内容**：
   - `vllm/model_executor/models/gemma4.py`：`Gemma4DecoderLayer`、`Gemma4Attention`、`Gemma4Model` 的算子组织与 sliding/full 层语义；
   - `vllm/model_executor/models/gemma4_unified.py`：`Gemma4UnifiedVisionEmbedder`、`Gemma4UnifiedForConditionalGeneration.hf_to_vllm_mapper`（serve 检查点 remap 命名）；
   - `vllm/model_executor/models/gemma4_mm.py`：`Gemma4MultimodalEmbedder`；
   - `vllm/v1/attention/ops/triton_attention_helpers.py` 与 `c500-refs/vllm-metax/vllm_metax/v1/attention/backends/triton_attn.py`：`mm_prefix_range` / `mm_prefix_clamp_sliding_window` 的 blockwise-bidirectional 图像 mask 语义、softcap 的 in-place 写法；
   - `docs/gemma4_unified_operator_alignment.md` 的接口/语义对照表直接引用上述符号。
4. **本人对参考内容的修改与优化说明**：
   - 未复制 vLLM Triton/CUDA kernel 源码；仅按其模型结构与 mask 语义，在 InfiniLM 现有 `AttentionLayer`、`static_attn.cpp` 与 `gemma4_unified_*` 中独立实现 C++/InfiniOps 路径；
   - 新增 `bidirectional_visual_ranges` 机制，在静态 reference-SDPA 路径构造显式 additive mask，仅支持 uncached 单条 prefill（与 vLLM 的完整 paged/flash 实现存在已知差异，见对齐文档）;
   - checkpoint remap 只参考键名对应关系，改写为 Python 实现。
5. **开源协议**：Apache-2.0。
6. **其他说明**：本地插件克隆仅用于阅读 MetaX 后端语义，不随提交分发。

## 参考资源 3：SGLang（Gemma 4 交叉核对）

1. **名称**：SGLang Gemma 4 实现与 softcap kernel
2. **链接**：<https://github.com/sgl-project/sglang>；本地对照克隆 `/home/bluemoon/projects/Infini/c500-refs/sglang`。
3. **参考的具体内容**：
   - `python/sglang/srt/models/gemma4_causal.py`：`Gemma4DecoderLayer`、`Gemma4Attention`、`Gemma4TextModel` 作为 vLLM 结构的交叉核对；
   - `python/sglang/srt/layers/logits_processor.py` / `layers/elementwise.py` 的 `fused_softcap_kernel` 与 softcap 数值稳定性写法（仅用于 `docs/gemma4_unified_operator_alignment.md` 性能讨论）。
4. **本人对参考内容的修改与优化说明**：未复制 SGLang 源码；仅交叉核对模型结构及融合 softcap 的工程参考，最终 InfiniLM 侧使用 InfiniOps 的 `Div`/`Tanh`/`Mul` 分步实现。
5. **开源协议**：Apache-2.0。
6. **其他说明**：无。

## 参考资源 4：InfiniTensor 既有仓库（InfiniLM / InfiniCore / InfiniOps / InfiniRT）

1. **名称**：InfiniTensor 推理栈既有代码与接口
2. **链接**：
   - InfiniLM：<https://github.com/InfiniTensor/InfiniLM>（本地基线 `12cc072a`）
   - InfiniCore：<https://github.com/InfiniTensor/InfiniCore>（基线 `78bdc993`，改动提交 `be51efba`、`e45d6961`）
   - InfiniOps：<https://github.com/InfiniTensor/InfiniOps>（基线 `7ccd7827`，改动提交 `31af3911`、`4f67b57b`）
   - InfiniRT：<https://github.com/InfiniTensor/InfiniRT>（子模块现有版本，未改动）
3. **参考的具体内容**：
   - InfiniLM 既有模型组织、`InfinilmModel` 生命周期、`ReplicatedLinear`/`AttentionLayer`/`AttentionBackend`/`RoPE`/`Gelu`/`Fill` 等公共组件与 `scripts/format.py`、`CONTRIBUTING.md` 规范；
   - InfiniCore/InfiniOps 既有 MetaX/CUDA 算子的接口、profile 列表（`docs/infiniops_ops_c500_gemma4.json`）与生成包装脚本；
   - `third_party/InfiniCore/submodules/InfiniOps` 的 RMSNorm、RoPE、Mul、LayerNorm、MRoPE 现有 CUDA/MetaX kernel 实现与测试结构。
4. **本人对参考内容的修改与优化说明**：
   - 在 InfiniLM 中新增 `csrc/models/gemma4_unified/`、`python/infinilm/processors/gemma4_unified_processor.py`、checkpoint remap、模型测试与 benchmark，并按仓库组织方式接入模型注册与 processor 分发；参照上游 InfiniLM PR #659（`feat/mars-llama-flash-attn`）的设备注册方式补充 `Device::Type::kMars` / `"mars"` 支持，同时保持 `kMetax`/`kNvidia`/`kAscend` 不受影响；
   - 在 InfiniOps 中修改 `src/native/cuda/ops/rms_norm/kernel.cuh`（`pow(mean,-0.5)` 与 `(x*rms)*weight` 顺序）、`src/native/cuda/ops/rotary_embedding/*`（staged 舍入并迁移至 slot 2 避免与 Torch slot 1 ODR 冲突）、`src/native/cuda/ops/softmax_infinilm/kernel.cuh` 与 `src/native/cuda/ops/softmax/kernel.h`（FP32 寄存器缓存消除 BF16 双重舍入 + 连续末维免 H2D 元数据拷贝）、`src/base/mul.h`（保留 shape/stride 元数据）、`src/base/div.h`（为已弃用 2 参重载提供默认转发体以支持 Torch slot 8）、Mars/MetaX 原生 wrapper（`argmax`/`layer_norm`/`tril`/`triu`/标量 `mul`/staged `rotary_embedding`）与 `scripts/generate_wrappers.py`，并补充 `tests/test_mul.py`、`tests/test_rotary_embedding.py`；
   - InfiniOps 新增 Ascend ACLNN provider（`Div`、`Gelu`、`LayerNorm`、`Tanh` 与按输入/输出别名分流的 staging copy），修正 `Add`/`Mul`/`Softmax` 原地语义、`Gemm` 3D batch=1 的 `aclnnBaddbmm` 分派，以及 `RotaryEmbedding` 按源 cache 去重共享展开表，避免多请求下重复分配完整 cos/sin 表耗尽 HBM；同时给 NVIDIA `mul` provider 补充 `caster.cuh` include 以支持 CUDA 12.8 构建；
   - 在新 Ascend 容器上新增 Torch slot-1 provider（`WITH_TORCH=ON`）：`ScaledDotProductAttention` 将 additive `0`/`-inf` mask 转为 HF `sdpa_mask` 的 4D 布尔 attend mask 并分派到 NPU ATen SDPA（`npu_fusion_attention_v3` / `aclnnFlashAttentionScore`），`RmsNorm` 按 HF 手写 FP32 公式逐阶段实现，`RotaryEmbedding` 按 HF 模型 dtype 分阶段舍入；并为缺少 `getStreamFromExternal` 的 torch_npu 2.10.0 增加 ACL/Torch 同步 stream guard。该组改动使 Ascend 三模态本地自建 22 题由 19/22（对比 A100 参考）提升至 22/22（对比同平台 NPU HF SDPA 参考）；
   - 在 InfiniCore 中 bump `submodules/InfiniOps` 指针并遵循其子模块提交规范。
5. **开源协议**：InfiniCore 为 MIT；InfiniOps 为 Apache-2.0；其余按各仓库 LICENSE/声明保留。
6. **其他说明**：未改动 InfiniRT/InfiniCCL；本次提交包含子模块指针改动，需配合 InfiniOps/InfiniCore 对应提交评审。

## 参考资源 5：PyTorch、MetaX MACA 栈与厂商库

1. **名称**：PyTorch、MetaX MACA / Mars HPCC 软件栈、`libmcFlashAttn`、`hcMemcpy2DAsync`、torchaudio / librosa / soundfile
2. **链接**：PyTorch <https://pytorch.org/>；MetaX MACA（`3.5.3.20`）与 Mars HPCC（`3.8.2.5`，`/opt/hpcc`、`libhcruntime.so`）均由比赛设备环境预装；torchaudio <https://github.com/pytorch/audio>；librosa <https://github.com/librosa/librosa>；soundfile <https://github.com/bastibe/python-soundfile>。
3. **参考的具体内容**：
   - PyTorch `torch.nn.functional.scaled_dot_product_attention` / MetaX 改接的 `libmcFlashAttn`（`mha_fwd`）在 HF 参考中的调用分派语义；
   - PyTorch Gemma4 RMSNorm / RoPE 的 BF16 舍入顺序（用于对齐 InfiniOps kernel）；
   - `torchaudio`/`librosa` 仅用于 processor 与 HF 参考侧的音频解码/重采样（控制面），不参与模型张量计算。
4. **本人对参考内容的修改与优化说明**：
   - 在 `csrc/layers/attention/backends/metax_flash_attn.{hpp,cpp}` 中通过 `dlopen` 动态加载设备环境自带的 `libmcFlashAttn`，按 HF SDPA 在 MetaX 栈上的分派仅在 256 维 sliding 层 prefill 使用 `mha_fwd`，decode 与 512 维 full 层保留 math SDPA；
   - 未修改或再分发厂商库；音频解码在 Python 控制面完成。
5. **开源协议**：PyTorch BSD-3-Clause；torchaudio BSD-2-Clause；librosa ISC；MetaX 组件按设备环境许可使用。
6. **其他说明**：FlashAttention 路径依赖比赛 MetaX 环境中的 `libmcFlashAttn`，其他平台需回退/另行适配。Ascend 路径使用设备环境预装的 CANN ACLNN 接口（`aclnn*` 头文件/运行时，未随仓库分发）与 `WITH_TORCH=ON` 构建的 Torch ATen provider，其适配说明与实测记录见 `docs/gemma4_unified_operator_alignment.md` 与本地 `交付检查记录.md`、`验收记录-20261219/`（旧 Ascend 19/22 记录保留在 `验收记录-20261215/`）。

## 参考资源 6：Google Gemma 4 12B 模型配置与赛题材料

1. **名称**：`google/gemma-4-12B-it` 模型卡/config/safetensors 与赛题文档、诚信守则
2. **链接**：<https://huggingface.co/google/gemma-4-12B-it>；本地赛题 `2026秋季推理赛题-gemma4_unified.md`；诚信守则模板 <https://oss.infinitensor.com/prod/courses/spring2026/HONOR_CODE.md>。
3. **参考的具体内容**：
   - 模型 `config.json`（层数、隐藏维度、RoPE、sliding window、multimodal 参数）与 safetensors 677 个权重键/形状（`test/models/gemma4_unified/fixtures/gemma4_12b_checkpoint_keys.json`）；
   - 赛题要求：分支/PR 命名、验收清单、中期交付说明、`HONOR_CODE.md` / `REFERENCE.md` 格式。
4. **本人对参考内容的修改与优化说明**：按赛题要求填写 `HONOR_CODE.md`（“春季”模板适配为秋季并署名）与本文件；模型权重未随提交分发。
5. **开源协议**：Gemma 模型按 Gemma Terms of Use；赛题/模板为赛事方材料。
6. **其他说明**：实测记录见 `交付检查记录.md`、`验收记录-20261206/`；未提交权重文件。

---

## 独立完成声明

除上述明确列出的参考资源外，本次提交的所有模型代码、processor、checkpoint remap、测试与文档均为本人（张乐行，GitHub ID：`bluemoon-o2`）在比赛期间独立编写。未复制其他参赛选手的代码或方案，未接受第三方代码支持；参考的开源实现仅在理解语义、对齐接口和核对数值行为时阅读，并已在对应位置与本文档标注。
