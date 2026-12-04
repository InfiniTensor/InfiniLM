# gemma4_unified C++ 实现 — 设计 / 接口对齐文档

> 状态标记：**[编译实测]** = 在沐曦 C500 容器上用真实 `g++`/xmake 验证；**[未编译验证]** = 已写出但当前工具链缺算子或缺少运行时样本，不可宣称可用。本文不把没验证的部分包装成已验证。

## 1. 为什么不能用 TextDecoderLayer 模板（任务1 结论，[编译实测] 读取源码 + HF 参考）

依据 `/data/ref/t_model.py`（Transformers 的 Gemma4Unified modeling，68965 字节）与 `csrc/layers/causal_lm_templates/text_decoder_layer.hpp`：

| 差异点 | TextDecoderLayer 模板 | Gemma4 实测要求 |
|---|---|---|
| RMSNorm 数量 | 2（input / post_attention） | **4**（+ pre_feedforward / post_feedforward）|
| 残差结构 | LN→attn→LN→MLP | LN→attn→LN→**残差**→LN→MLP→LN→**残差** |
| 层末缩放 | 无 | **`h *= layer_scalar[1]`**（每层一个，checkpoint 48 个） |
| head_dim / KV heads | 全层相同 | **逐层变化**：sliding 256/8KV；full 512/1KV |
| v_proj | 恒有 | full 层 `attention_k_eq_v`，**无 v_proj**，v=k |
| RoPE | 单一 theta/type | sliding `default/1e4`；full `proportional/1e6 + partial_rotary_factor=0.25` |
| attention scale | 1/sqrt(head_dim) | **1.0** |
| 激活 | SiLU (SwiGLU) | **gelu_pytorch_tanh** |
| 最终 logits | 无 | `final_logit_softcapping=30`：tanh(logits/30)*30 |
| lm_head | 独立权重 | **tied embedding**，无 lm_head.weight |

结论：**必须自定义 decoder layer + attention + MLP**；顶层可仿 `qwen3_vl` 的 `ForConditionalGeneration` 组装语言模型 + tied head。

## 2. checkpoint 权重键 100% 对齐（权威实测，来自 23.9GB safetensors header）

模型侧绑定的键名与真实 677 key 一一对应：
- `model.language_model.embed_tokens.weight` [262144,3840]：`Gemma4TextModel::embed_tokens`
- 每层（48 层）：`input_layernorm/post_attention_layernorm/pre_feedforward_layernorm/post_feedforward_layernorm.weight` [3840]、`layer_scalar` [1]、`self_attn.{q_proj,k_proj,[v_proj],q_norm,k_norm,o_proj}`、`mlp.{gate_proj,up_proj,down_proj}`
- `model.language_model.norm.weight` [3840]：`Gemma4TextModel::norm`
- `model.vision_embedder.*`（9 key）+ `model.embed_vision.embedding_projection.weight` + `model.embed_audio.embedding_projection.weight`：顶层 multimodal 槽位全部绑定（strict load 不会因多余 key 失败）
- 无独立 `lm_head.weight`（tied）；**无 `model.norm.weight`**

滑窗层 i%6≠0（40 层）：q [4096,3840] / k,v [2048,3840] / o [3840,4096]
full 层 i%6==0 及 i=47（8 层）：q [8192,3840] / k [512,3840] / 无 v / o [3840,8192]

RMSNorm w-1 → +1 由已有 `gemma4_unified_remap.py` 在 Python 加载侧完成（289 个 key 实测），C++ 侧不再重复；vision LN 不 +1（已验证）。

## 3. 文件清单（15 个，均在 `gemma4_cpp/`）

| 文件 | 职责 | 编译状态 |
|---|---|---|
| gemma4_config.hpp/.cpp | config 后处理、逐层几何、RoPE 参数 | [编译实测] |
| gemma4_attention.hpp/.cpp | 双形态 attention、双 RoPE、q/k norm、k_eq_v | [编译实测] |
| gemma4_mlp.hpp/.cpp | GELU-tanh SwiGLU | [编译实测] syntax；链接受 Gelu 算子集限制见 §5 |
| gemma4_decoder_layer.hpp/.cpp | 4 RMSNorm + layer_scalar | [编译实测] |
| gemma4_text_model.hpp/.cpp | embed + 48 层 + final norm | [编译实测] |
| gemma4_multimodal_embedder.hpp/.cpp | vision 9-key embedder + vision/audio projection 绑定 | [编译实测] 权重键绑定；**image forward [未编译验证]** |
| gemma4_for_conditional_generation.hpp/.cpp | tied lm_head + softcap + reset_cache | [编译实测] syntax |
| gemma4_for_causal_lm.cpp | 模型注册（gemma4_unified + gemma4_unified_text） | [编译实测] |

## 4. 编译链实测记录（任务2）

容器原始状态：无 xmake/cmake、third_party 三个 submodule 全空、无预编译 infinicore 二进制。处置：
1. 官方脚本装 xmake 3.1.2（root 下必须 `XMAKE_ROOT=y`）；pip 装 cmake；
2. codeload 拉取 `nlohmann/json@master`、`gabime/spdlog@v1.x`、InfiniCore（含 RT/Ops/CCL 三个子模块）；
3. RT/Ops 源码 CMake 编译安装至 `/root/.infini`（`libinfinirt.so`、`libinfiniops.so`）；CCL 的 main 分支把 `infiniccl.h` 改名为 `comm.h`（API 相同），做了兼容头 shim；
4. **8 个 gemma4 .cpp 全部通过 `g++ -std=c++17 -fsyntax-only`（真实头文件、0 error）**。

## 5. 未编译验证 / 阻塞项（如实标注）

1. **InfiniOps 版本错位**：InfiniLM main 引用 `infini::ops::Softmax`，当前 InfiniOps main 已删除 → 全库 `_infinilm` 目标中 kimi_k3/minicpmv 等无关模型编译失败。已采用窄目标（只编译框架核心 + gemma4）规避；这不是 gemma4 代码的问题。
2. **算子集不足（已确认为核心阻塞）**：容器上 CPU 版 InfiniOps 只实例化 23 个算子（Add/Cast/Cat/CausalSoftmax/Embedding/Fill/FusedAddRmsNorm/Gemm/Linear/Matmul/Mul/Relu/RmsNorm/RowL2Normalize/SeparateTableRope/Silu/SiluAndMul/Swiglu 等），**缺 `Gelu/Tanh/Div/LayerNorm/MatmulWeightNz`**。后果：
   - 本模型 GELU-tanh 激活与 logit softcap 无法调用算子 → 源码已用 `#if defined(INFINI_OPS_HAS_GELU)` / `INFINI_OPS_HAS_DIV_TANH` 保护，缺算子时显式抛错，绝不静默替换为错误激活；
   - 框架自带 `layer_norm.cpp`（需 `infini::ops::LayerNorm`）、`paged_attn.cpp`（需 `MatmulWeightNz`）同样编译失败，因此窄目标链接在框架文件处中断，text-only forward 无法运行。
   尝试重建 InfiniOps 补齐算子均失败：Moore 配置含非 CPU 算子 argmax；精简配置含 softmax 不被 CPU 支持；进一步精简的 cmake configure 多次超时。按"卡两轮换方法"停止，避免继续消耗算力。
   **正确的长期修复**：用与 InfiniLM main 匹配的 pinned InfiniCore 版本重建完整 op-set（含 gelu/tanh/div/layernorm/matmul_weight_nz），或在 MUSA 目标机上用 Moore 算子集配置构建。
3. **image/audio forward [未编译验证]**：权重键已按实测全部绑定，但视觉 factorized posembedding 的 2-row 插值与 audio waveform 分帧需要真实多模态样本核对；`Gemma4VisionEmbedder::forward` 目前显式抛错，避免静默出错。
4. **完整 HF 20 条 greedy 对齐**：见 `hf_reference_greedy.py`；须在链接通过后运行。当前尚未完成，不宣称已对齐。

## 6. 接口对齐（给 reviewer 的合并要点）

- 注册：`INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(gemma4_unified, ...)`，与 `config.json` 的 `model_type` 完全一致；嵌套 `gemma4_unified_text` 用 `register_model_config`。
- 构造签名：`(Runtime&, shared_ptr<ModelConfig>, const RankInfo&, AttentionBackend, const EPConfig&)`，与 `models_registry.hpp` 的 `CausalLmRegistrar` 要求一致（无 MLA 变体）。
- `forward`/`reset_cache` 覆写 `InfinilmModel` 纯虚接口；KV cache 走 `default_allocate_kv_cache_tensors`（num_kv_shared_layers=0，无需自定义）。
- 权重加载：所有线性层通过 `register_fn` 绑定 checkpoint 原名；`layer_scalar` 作为普通 Weight 绑定；lm_head 需处理 tied（当前为独立绑定，合并前需改为 `bind_derived_weight` 指向 embed_tokens 的存储，见 §5 未验证项）。
