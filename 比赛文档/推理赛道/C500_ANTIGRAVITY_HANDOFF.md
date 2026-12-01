# 任务交接：沐曦 C500/C550 服务器 · InfiniLM 推理赛道（Gemma 4）开发指南

> **给接手的 Antigravity（反重力）**：你正在沐曦 MetaX（C500/C550）比赛服务器上辅助完成 **2026 秋季启元人工智能大赛 · 推理引擎赛道（题目 1：`model_type = gemma4`）**。  
> **先读本文档及同目录下的 4 份前置资料，再动手执行 Step 0 自检。**

---

## 0. 仓库内已有资料索引（必读）

本分支（`fb-0`）已同步全部前期规划与源码级盘点文档，**无需重复调研**：

| 文档 | 路径 | 用途 |
|---|---|---|
| 赛题官方规范 | `比赛文档/推理赛道/赛题详情/Gemma 4（题目 1）赛题说明与验收规范.md` | 必选/加分模型、验收标准、禁止项 |
| 六周开发规划书 | `比赛文档/推理赛道/计划书/2026_gemma_4.md` | M0–M5 里程碑、测试闭环、协作与自检清单 |
| **Config 与权重 Key 定稿规范** | `比赛文档/推理赛道/计划书/gemma4_config_and_weights_spec.md` | **已实拉 4 款官方 `config.json` 与全量 `safetensors` key/shape 矩阵（100% 零遗漏）** |
| MetaX C500 构建与运行参考 | `比赛文档/推理赛道/赛题详情/c500-basic-workflow.md` | 已验证的 C500 编译参数、ABI、MACA 避坑与推理验证命令 |

---

## 1. 不可触碰的硬性红线

1. **分支与赛道物理隔离**：
   - 推理赛道开发主干为 `2026-fall-Mushi1212-1`（功能分支按模块拆分如 `feat/gemma4-text`、`feat/gemma4-multimodal`、`feat/gemma4-moe`；`fb-0` 仅用于中转文档，**所有正式开发必须基于最新远程 `main` / `2026-fall-Mushi1212-1`**）。
   - **严禁触碰、拉取或修改 `2026-autumn-Mushi1212-1-1` 分支**（该分支属于个人独立参赛的九齿 1-1 赛道）。
2. **服务器合规红线（累计三次违规永久封禁）**：
   - 所有代码、构建产物、日志严格放在个人持久目录下，严禁跨用户读写。
   - **严禁往个人目录下载大模型权重**（E2B/E4B/31B/26B-A4B 均从公共共享目录如 `/data/shared/models` 只读加载）。
   - 编译时控制并发（如 `-j8` ~ `-j16`），严禁无合理理由持续占用 CPU > 90% 或内存 > 80% 超过 30 分钟。
3. **代码与验收红线**：
   - **统一配置驱动（Config-Driven）**：一套 `csrc/models/gemma4/` 覆盖 E2B / E4B / 31B / 26B-A4B，严禁按型号复制多套独立模型。
   - **零 Operator-Level CPU Fallback**：运行时关键张量计算（Text、Attention/Sliding/p-RoPE、PLE、Vision、Audio、MoE）必须全程驻留沐曦设备；缺算子必须显式报错，**严禁 `to_cpu()` 静默回退**。可用 `INFINI_OPS_TRACE_CALLS=1` 做自动化审计。
   - **不侵入公共框架**：不大改 `models_registry.hpp`（直接用 `INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL` 静态注册）或通用 `TextCausalLM`。
   - **算子接口对齐**：所有在 `InfiniOps` 新增/扩展的算子，接口与语义必须对齐 HuggingFace `transformers` 或 `vLLM` 之一，并同步记录《算子接口对齐表》。
   - **严禁提交编译产物与大文件**：不要把 `python/*.so`、`python/infinilm/_lib/*.so`、`prefix/`、`build/`、`.safetensors`、`.npy` 提交到 Git；提交前必须运行 `python scripts/format.py`。

---

## 2. 已完成的源码级调研结论（直接复用）

### 2.1 `gemma4` 全家族 6 个极易踩坑的架构/权重事实（详见 `gemma4_config_and_weights_spec.md`）

1. **KV 跨层共享（`num_kv_shared_layers`）**：`E2B-it` 后 20 层（L15–L34）、`E4B-it` 后 18 层（L24–L41）共享前部同类型层的 KV Cache；`31B` / `26B-A4B` 为 `0`。
2. **E2B 独有双倍宽度 MLP（`use_double_wide_mlp=true`）**：`E2B-it` 前 15 层 `mlp.gate_proj` 维度为 `6144`，后 20 个 KV-shared 层（L15–L34）翻倍为 **`12288`**。
3. **Hybrid 层几何动态切换 + Unified K=V**：
   - 全 4 款：`sliding_attention` 层 `head_dim=256`（`rope_theta=10000`，窗口 512/1024），`full_attention` 层 `global_head_dim=512`（`rope_theta=1000000`，p-RoPE `partial_rotary_factor=0.25` 即旋转 128 维）。
   - `31B` / `26B-A4B`：`num_global_key_value_heads` 独立缩小为 `4` / `2`，且 `attention_k_eq_v=true` —— **所有 `full_attention` 层权重中直接省略 `self_attn.v_proj.weight`**。
   - 因此必须重写 `Gemma4ForConditionalGeneration::reset_cache`，不能直接用假设每层几何相同的 `default_allocate_kv_cache_tensors`。
4. **无独立 `lm_head.weight` + 每层 `layer_scalar`**：全 4 款 `tie_word_embeddings=true`（共享 `model.language_model.embed_tokens.weight`），每层带 `layer_scalar`（`[1]`），输出带 `final_logit_softcapping=30.0`。
5. **Vision / Audio 权重特征**：
   - 全部 4 款 Vision 线性层统一带 `.linear.weight` 后缀；`E2B`/`E4B` 因 `use_clipped_linears=true` 额外带 `input_min/max`、`output_min/max` 4 个标量；`31B`/`26B-A4B` 因 `standardize=true` 多出 `std_bias`/`std_scale`，且 `use_bidirectional_attention="vision"`。
   - `31B` / `26B-A4B` 顶层无 `audio_config`，必须完全旁路 Audio 路径；`E2B`/`E4B` 为 12 层 Conformer（Macaron 双 FFN + `lconv1d` depthwise conv1d + 相对位置注意力）。
6. **26B-A4B MoE 权重已是 3D 融合张量**：128 个 routed experts 直接打包为 `experts.gate_up_proj` 与 `experts.down_proj`；shared expert 复用 `mlp.{gate,up,down}_proj.weight`（`intermediate_size=2112`，routed 为 `moe_intermediate_size=704`）；router 含 `proj.weight`/`scale`/`per_expert_scale`；额外多出 3 个分支 LayerNorm（`pre_feedforward_layernorm_2`、`post_feedforward_layernorm_{1,2}`）。

### 2.2 `InfiniLM` 引擎调用链与 `InfiniOps` 沐曦后端缺口清单

**引擎层必改点（Audio 当前未打通）**：
- `python/infinilm/multimodal/multimodal.py:78-79`：`resolve_multimodal_inputs` 遇到 `audio_url` 直接 `raise NotImplementedError`，需补齐音频加载。
- `csrc/models/infinilm_model.hpp:50-65`：`InfinilmModel::Input` 目前仅有视觉字段，需扩展 `audio_features` / `audio_token_ranges` 等字段，并同步更新 `csrc/pybind11/` 与 `python/infinilm/infer_engine.py`。
- `python/infinilm/processors/__init__.py`：新增并注册 `gemma4_processor.py`。
- 最佳参考模板：`csrc/models/qwen3_vl/`（多模态外层封装与嵌套 `text_config`）、`csrc/models/minicpmv/siglip_vision.{hpp,cpp}`（Vision Encoder 与占位符替换）、`csrc/layers/moe/`（MoE 复用底座）。

**`InfiniOps` 沐曦（`src/native/cuda/metax/ops/`，当前 55 个算子）核心缺口**：
1. **Sliding Window Attention（最高优先级）**：`InfiniLM/csrc/layers/` 中当前 `sliding_window` 为 0 实现；需在 Static & Paged Attention 路径补齐窗口掩码（512 / 1024），严禁退化为 Full Attention。
2. **p-RoPE**：`csrc/layers/rotary_embedding/rope.hpp` 已预留 `partial_rotary_factor`，需验证沐曦 `rotary_embedding_infinilm` 是否支持 `rotary_dim < head_dim`。
3. **QK-Norm**：`fused_qk_norm` / `fused_qk_rms_norm` 在共享 `native/cuda/ops/` 中已有实现，但 `metax/ops/` 尚未注册封装（可低成本补封装或先用两次 `rms_norm`）。
4. **Vision / Audio 辅助算子（防 CPU fallback 高危区）**：`cat`、`pad`、`cast`、`sum`、`take`、`upsample_bilinear2d` 在 `nvidia/ops/` 有，但在 `metax/ops/` **全部缺失**（其中 `sum`、`upsample_bilinear2d` 在共享 `native/cuda/ops/` 中已有）。
5. **MoE（26B-A4B 加分项）**：`metax/ops/` 目前仅有 `topk_softmax` + `moe_fused_dense`，缺少 `moe_sum`（共享 `ops/` 已有，metax 未接入）、`moe_align_block_size`、`moe_fused_gate`、`grouped_topk`。

---

## 3. 沐曦 C500 环境构建关键约束（摘自 `c500-basic-workflow.md`）

在 C500 上编译 `InfiniRT` / `InfiniOps` / `InfiniCCL` / `InfiniLM` 时，**务必遵守以下已验证约束**：

- **C++11 ABI 必须对齐容器 PyTorch**（参考环境为 `PyTorch 2.8.0+metax3.5.3.9`，`_GLIBCXX_USE_CXX11_ABI=1`，用 `python -c "import torch; print(torch._C._GLIBCXX_USE_CXX11_ABI)"` 现场核实）。
- **InfiniRT 必须同时开启 CPU + MetaX**（`-DWITH_CPU=ON -DWITH_METAX=ON`），否则 `from_list()` 会报 `device index is unavailable`。
- **MACA 3.5.x + `mxcc` 编译约束**：同一编译单元不能混用 native MetaX device header 与 Torch linked-provider header（会报 `Unexpected branch` 或 `__hneg` 缺失）。新增/启用算子时走 **native slot 0**，将 linked-only provider 保持 `public_api_only`。
- **重编顺序**：修改 `InfiniRT` 或 `InfiniOps` 后，必须重新 install `infinilm_runtime` 再 build/install `_infinilm`。
- **零 CPU Fallback 验证手段**：运行时设置 `INFINI_OPS_TRACE_CALLS=1`，核对所有计算算子均命中 MetaX slot 0。

---

## 4. 接手后分步执行路线（按顺序推进）

### Step 0：环境与共享模型自检（首轮必做）
1. 执行 `mx-smi`、`/opt/maca/bin/__metaxgpu_arch`、`df -h`，确认可用 GPU、显存、个人工作目录及 PyTorch ABI。
2. 检查公共模型共享目录（如 `/data/shared/models` 或主办方指定路径）中 `gemma-4-E2B-it`、`gemma-4-E4B-it`、`gemma-4-31B-it`、`gemma-4-26B-A4B-it` 与基线模型的挂载路径。
3. 按 `c500-basic-workflow.md` 在个人目录跑通一次现有基线模型的 C500 编译与 `INFINI_OPS_TRACE_CALLS=1` 推理验证，确认工具链全通。

### Step 1：搭建 Level 1 迷你模型真值对齐与审计框架
1. 基于 `gemma4_config_and_weights_spec.md`，编写 4 套缩微配置（保留全部特性开关：Sliding/Full、p-RoPE、Unified K=V、KV Sharing、Double-Wide MLP、PLE、Vision、Audio、MoE，缩减层数与 hidden）。
2. 在 C500 环境下用 HF `transformers` 导出迷你模型各层 hidden states 与 logits 真值脚本，并建立 `test/models/gemma4/` 自动化单测与 `device_type` / `INFINI_OPS_TRACE_CALLS=1` 零 CPU fallback 检查。

### Step 2：纯文本主干闭环（M1，保核心）
1. 补齐沐曦文本链路缺失算子（Sliding Window Attention、p-RoPE 验证/补齐、QK-Norm），同步更新《算子接口对齐表》。
2. 实现 `gemma4_config`、`gemma4_checkpoint`（严格校验零缺失/零多余 key）、`gemma4_attention`、`gemma4_text` 与 `reset_cache`（支持 Hybrid 几何与 KV Sharing）。
3. 先过 Level 1 迷你逐层对齐，再加载公共目录全量 **E2B / E4B / 31B** 权重，完成 ≥ 20 条固定 prompt greedy 与 HF 对齐 + 零 CPU fallback 验收。

### Step 3：视觉与音频多模态全通（M2，达成入围基线）
1. 补齐 `metax/ops/` 缺失的辅助算子（`cat`/`pad`/`cast`/`sum`/`upsample_bilinear2d` 等）及音频透传链路（`multimodal.py`、`InfinilmModel::Input`、`pybind11`、`gemma4_processor.py`）。
2. 实现 `gemma4_vision`（含 `.linear.weight`、clipped linears、standardize、2D pos embed、vision 双向注意力）并验收 **E2B / E4B / 31B** 单图对齐、多图不 crash。
3. 实现 `gemma4_audio`（12 层 Conformer）并验收 **E2B / E4B** 音文对齐，确认 **31B** 严格不触碰任何 audio 路径，且已有 InfiniLM 模型零回归。

### Step 4：MoE 加分（+20%）、性能调优与最终交付（M3–M5）
1. 接入 `moe_sum` 等算子，实现 `gemma4_moe`（128 routed 3D 融合张量 + 1 shared + Top-8 + 双分支 Norm），验收 **26B-A4B** 正确性与零 CPU fallback。
2. 按 `2026_gemma_4.md` 第 5.2 节固化沐曦端到端 Benchmark（text 2048→128、image+text、audio+text；1 warmup + 3 runs 中位数，波动 < 10%）并做热点调优。
3. 提交前执行 `python scripts/format.py`，rebase 至主办方指定主干，补齐 `HONOR_CODE.md`、`REFERENCE.md`、《算子接口对齐表》与验收日志。
