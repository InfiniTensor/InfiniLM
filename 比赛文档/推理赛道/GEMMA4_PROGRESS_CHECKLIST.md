# Gemma 4（题目 1）开发进度核对清单

> **分支**：`fb-0`（文档与阶段性代码备份；最终交付前需 rebase 至主办方指定最新主干并合入 `2026-fall-Mushi1212-1`）  
> **验证环境**：MoArk MetaX C500（`xcore1000`，`metax: 1`，32 GB sGPU，MACA 3.3.0，PyTorch 2.8.0 ABI=1）  
> **最后更新**：2026-12-01

---

## 一、已完成任务（✅）

### M0：环境基线、调研与架构定稿
- ✅ **官方 4 款模型配置与权重全量盘点**：拉取 `E2B-it`、`E4B-it`、`31B-it`、`26B-A4B-it` 官方 `config.json` 与 `safetensors` 元数据，定稿 `比赛文档/推理赛道/计划书/gemma4_config_and_weights_spec.md`。
- ✅ **C500 全栈编译工具链打通**：初始化 `third_party`（`InfiniCore`/`InfiniRT`/`InfiniOps`/`InfiniCCL`/`json`/`spdlog`），完成 `InfiniRT`（CPU+MetaX）、`InfiniOps`（MetaX native slot 0，`ops-config-c500.json`）、`InfiniCCL`、`infinilm_runtime`、`_infinilm` 编译与 `ldd` 零缺失校验。
- ✅ **Level 1 迷你模型真值与 10.3 标准测试集**：
  - 生成 `/data/gemma4_mini_truth/`（`e2b`、`e4b`、`31b`、`26b_a4b`）及纯 PyTorch 参考真值。
  - 落地 10.3 要求的 6 个标准测试文件：`test/models/gemma4/{test_config,test_checkpoint,test_text_infer,test_image_infer,test_audio_infer,test_moe}.py`。

### M1：纯文本主干与配置驱动核心（MetaX C500 已验证对齐）
- ✅ **统一配置驱动解析（`csrc/models/gemma4/gemma4_config.{hpp,cpp}`）**：覆盖 `layer_types`、异构 `head_dim`（256/512）、`num_global_key_value_heads`、`attention_k_eq_v`、`num_kv_shared_layers`、`use_double_wide_mlp`、PLE、MoE、Vision/Audio 开关。
- ✅ **权重契约与严格加载（`csrc/models/gemma4/gemma4_checkpoint.{hpp,cpp}`）**：覆盖 `tie_word_embeddings` 无 `lm_head.weight`、KV 共享省 K/V、`k_eq_v` 省 `v_proj`、E2B 双倍宽 MLP 与 31B/26B-A4B 无音频隔离。
- ✅ **MetaX 设备侧文本前向（`csrc/models/gemma4/gemma4_for_conditional_generation.{hpp,cpp}`）**：
  - 实现 Scaled Embedding、Hybrid Sliding/Full Attention（设备侧 `Fill`/`Triu`/`Tril`/`Add` 滑动窗口掩码）、`p-RoPE`、Unified `K=V`、KV 跨层共享、双倍宽 MLP、PLE 门控残差、`layer_scalar`、异构分层 `reset_cache` 与共享 `lm_head`。
  - **E2B / E4B / 31B 迷你模型 MetaX C500 数值对齐全部 PASS**，且 `INFINI_OPS_TRACE_CALLS=1` 审计：**470 次 MetaX slot 0 调用，0 次 CPU fallback**。

### M2 前置：Python 多模态与音频透传链路
- ✅ **音频输入加载与透传**：补齐 `python/infinilm/multimodal/multimodal.py`（含零依赖 WAV 字节解析），并在 `InfinilmModel::Input`、`RankWorker::Input`、`InferEngine` 与 `pybind11` 中新增可选 `audio_features`/`audio_bound`/`audio_req_ids`。
- ✅ **`Gemma4Processor` 实现与注册**：新增 `python/infinilm/processors/gemma4_processor.py` 并注册至 `processors/__init__.py` 与 `processor.py`，单图/多图预处理、WAV Mel 提取与 31B 拒绝音频输入单测全部 PASS。

### 10.0 赛制规范与质量门禁
- ✅ **代码结构与公共框架红线**：独立 `csrc/models/gemma4/`，`model_factory.cpp` 零改动，不修改全局 attention / KV cache 语义。
- ✅ **中文审计注释、格式化与全量回归**：已补充中文注释，通过 `python scripts/format.py --check`（`clang-format` + `ruff`）、重编 `_infinilm` 及 `test/models/gemma4/` **14/14 用例全部 PASS（0 skip）**。

---

## 二、未完成任务（❌）

### M1 增量完善
- ❌ **Decode 阶段（`seq_len == 1`）KV Cache 读写与连续生成验证**：当前已完成 Prefill 阶段全链路与单步对齐，需补齐多步自回归 decode 的 `kv_cache` 写入/读取与 `past_len` 滑动窗口偏移，并验证多步 greedy 生成与 HF 一致。
- ❌ **FP32 `final_logit_softcapping`**：当前为避免 BF16 下 `2*cap*sigmoid(2x/cap)-cap` 的抵消误差已旁路（不影响 greedy argmax），待在 `InfiniOps` 补齐 FP32 `Tanh` 后恢复完整 softcapping。

### M2：视觉与音频编码器 C++ 前向（入围必选）
- ❌ **`InfiniOps` 沐曦缺失算子补齐与《算子接口对齐表》**：补齐 `cat`、`pad`、`cast`、`sum`、`take`、`upsample_bilinear2d`、`fused_qk_rms_norm` 等沐曦 slot 0 实现（严禁 CPU fallback）。
- ❌ **`gemma4_vision` C++ 编码器与图文拼接**：实现 Patch Embedder（含 2D pos embed、`std_bias`/`std_scale`、clipped linears）、Vision Transformer（含 `use_bidirectional_attention="vision"`）及图文 embedding 占位符替换，完成 E2B/E4B/31B 单图对齐与多图不 crash 验收。
- ❌ **`gemma4_audio` C++ Conformer 编码器与音文拼接**：实现 Subsample Conv2D + 12 层 Conformer（Macaron 双 FFN + `lconv1d` + 相对位置注意力）及音文拼接，完成 E2B/E4B 音文对齐验收。

### M3–M5：加分项、真实大权重验收与最终交付
- ❌ **`gemma4_moe`（26B-A4B 可选 +20% 加分）**：接入 `moe_sum` 等算子，实现 Top-8 Router（`router.scale` + `per_expert_scale`）、3D 融合专家张量前向与双分支 LayerNorm。
- ❌ **官方全量权重（E2B / E4B / 31B / 26B-A4B）端到端验收与性能基线**：在挂载公共共享权重目录的算力节点上完成 ≥20 条 prompt 正确性验收、Benchmark（text 2048→128、image+text、audio+text）与热点调优。
- ❌ **最终 PR 合入准备**：rebase 至主办方指定最新主干、合入 `2026-fall-Mushi1212-1`、补齐 `HONOR_CODE.md`、`REFERENCE.md` 与《算子接口对齐对照表》。
