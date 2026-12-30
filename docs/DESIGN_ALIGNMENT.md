# gemma4_unified C++ 实现 — 设计 / 接口对齐文档（2026-12-25 更新）

> 状态标记：**[C550 实测]** = 在沐曦 C550（Mars X203，aarch64 飞腾，Kylin V11，HPCC 3.8.2.5）上用真实 12B 权重验证过；
> **[CUDA 实测]** = RTX 5090；**[昇腾 实测]** = 910B2。未验证的部分如实标注，不包装成已验证。

## 1. 为什么不能用 TextDecoderLayer 模板

依据 Transformers 的 Gemma4Unified modeling 与 `csrc/layers/causal_lm_templates/text_decoder_layer.hpp`：

| 差异点 | TextDecoderLayer 模板 | Gemma4 实测要求 |
|---|---|---|
| RMSNorm 数量 | 2（input / post_attention） | **4**（+ pre_feedforward / post_feedforward）|
| 残差结构 | LN→attn→LN→MLP | LN→attn→LN→**残差**→LN→MLP→LN→**残差** |
| 层末缩放 | 无 | **`h *= layer_scalar[1]`**（每层一个，checkpoint 48 个） |
| head_dim / KV heads | 全层相同 | **逐层变化**：sliding 256/8KV；full 512/1KV |
| v_proj | 恒有 | full 层 `attention_k_eq_v`，**无 v_proj**，v=k |
| RoPE | 单一 theta/type | sliding `default/1e4`；full `proportional/1e6`；**两种层都旋转完整 head_dim**（256 / 512） |
| attention scale | 1/sqrt(head_dim) | **1.0**（q_norm 已归一化） |
| 激活 | SiLU (SwiGLU) | **gelu_pytorch_tanh**（`Gelu` approximate="tanh"，再乘 up） |
| 最终 logits | 无 | `final_logit_softcapping=30`：tanh(logits/30)*30 |
| lm_head | 独立权重 | **tied embedding**（checkpoint 无 lm_head.weight） |

结论：必须自定义 decoder layer + attention + MLP；顶层仿 `qwen3_vl` 的 `ForConditionalGeneration` 组装语言模型 + head。

## 2. checkpoint 权重键 100% 对齐（真实 23.9 GB safetensors，677 key）

- `model.language_model.embed_tokens.weight` [262144,3840]
- 每层（48）：4 个 RMSNorm weight [3840]、`layer_scalar` [1]、`self_attn.{q_proj,k_proj,[v_proj],q_norm,k_norm,o_proj}`、`mlp.{gate_proj,up_proj,down_proj}`
- `model.language_model.norm.weight` [3840]
- `model.vision_embedder.*`（9 key）+ `model.embed_vision.embedding_projection.weight` + `model.embed_audio.embedding_projection.weight`
- 无 `lm_head.weight`（tied）、无 `model.norm.weight`

滑窗层（40 层）：q [4096,3840] / k,v [2048,3840] / o [3840,4096]；full 层（8 层，i%6==0 与 i=47）：q [8192,3840] / k [512,3840] / 无 v / o [3840,8192]。

加载侧 remap（`python/infinilm/modeling_utils.py::_remap_gemma4_unified`；独立可单测版 `python/infinilm/gemma4_unified_remap.py`）：
- **RMSNorm 权重原样使用**（Gemma4UnifiedRMSNorm 直接乘 weight，没有 Gemma-3 的 +1 偏移）；v_norm / embedding_pre_projection_norm 是 scale-free norm。
- **embed_tokens 在加载时乘 √hidden_size**（61.9677…）；**tied lm_head 用未缩放的 embed 原值**。C++ 侧为独立可选权重 `lm_head.weight`（`mark_weight_optional`），加载时写入未缩放 embed —— 不与 embed_tokens 共享存储（共享会在 load 时让未缩放 head 覆盖预缩放的 embedding 表，C550 实测 greedy 对齐会从 615/640 掉到 178/640）。
- lm_head.weight 的权重由 remap 产生，strict load 不报 missing/unexpected（677/677）。

## 3. 文件清单（`csrc/models/gemma4_unified/`）

| 文件 | 职责 |
|---|---|
| gemma4_config.hpp/.cpp | config 后处理、逐层几何、RoPE 参数 |
| gemma4_attention.hpp/.cpp | 逐层 attention（自定义 Gemm/Softmax 路径）、双 RoPE、q/k/v norm、k_eq_v、KV-cache decode、sliding window、mask 合并 |
| gemma4_mlp.hpp/.cpp | gate/up fused linear + Gelu(tanh) + Mul + down |
| gemma4_decoder_layer.hpp/.cpp | 4 RMSNorm + 2 残差 Add + layer_scalar |
| gemma4_text_model.hpp/.cpp | embed + 48 层 + final norm（含 layer probe 诊断钩子） |
| gemma4_multimodal_embedder.hpp/.cpp | encoder-free vision 9-key embedder + vision/audio projection（RMSNorm → Linear）、image patch / audio frame 投影 |
| gemma4_for_conditional_generation.hpp/.cpp | gemma4_unified 顶层：lm_head（独立可选权重）+ softcap + kv cache 分配（逐层几何） |
| gemma4_for_causal_lm.cpp | 模型注册（gemma4_unified + gemma4_unified_text） |
| DESIGN_ALIGNMENT.md / hf_reference_greedy.py | 本文档 + HF 参考脚本 |

编译期不再依赖私有 `-D` 宏：custom attention、`Gelu`/`Div`/`Tanh`/`LayerNorm` 无条件调用（pinned InfiniOps 提供原生 provider；`INFINI_OPS_HAS_*`/`GEMMA4_*` 这些宏在默认 xmake 构建里并未定义，曾导致 MLP/softcap 运行时抛错）。

## 4. 实测记录（2026-12-25 状态）

**C550 Mars（赛题硬要求）** — 真实 12B 权重：
- 文本：同后端 HF golden（20 prompt × 32 token，greedy）**615/640 = 96.1%** 匹配；无 cache 611/640。
- 官方口径 2048 in / 128 out：**26.5 tok/s**（prefill 0.47 s，decode 4.36 s，总 4.83 s；多次测量 4.4–6.3 s，±15%，decode 已是 host-submit bound）。
  演进：无 cache 1.62 tok/s → KV-cache decode 20.6 → 去 per-op syncStream 26.5；之后 decode 去 2 次多余 contiguous 拷贝 + Q/K RoPE 合成 1 次 fused RotaryEmbedding（输出逐位一致）。
- 三模态（真实权重）：text / image / audio 的 logits finite=PASS（`/data/merged_mars_{text,image,audio}.log`）；无 operator-level CPU fallback（14 个算子全部 `NATIVE_FIRST`；Mars LayerNorm/Div/Tanh/Matmul/Cat 由 InfiniOps PR#1094 提供）。
- 其他口径：prefill512 2.95×、prefill2048 1.003×（vs HF）、decode16 6.63×（mask 合并后）。

**CUDA（RTX 5090）**：同后端 HF golden 531/640 = 83.0%（残余来自 bf16 GEMM 累加顺序；逐层 hidden 与 HF 对齐 mean|d_std|=0.0681，非实现缺陷）。

**昇腾 910B2**：gemma4 端到端跑通（logits max 14.7328 与 HF-CUDA 完全一致、top1 同 236772）；prefill2048 6923 tok/s。注意：昇腾路线跑的是 torch_npu 版 HF 模型（C++ InfiniLM 路径未在该平台适配）；Div/Tanh/Gelu/Silu 在昇腾 InfiniOps 仍 torch fallback。

## 5. 已知限制 / 未覆盖

1. **image+text、audio+text 目前只做了 finite PASS 验证**，尚未做与 HF 参考的逐 token 对齐（tied 权重键值已对齐到 677/677）。
2. decode 性能已是 host 提交开销主导：`submit<Gemm>` 单次 host 约 58 µs（hcblas 调用），其余 op ~10 µs；要再大幅提速需框架级图捕获（要求 attention 静态形状）或 InfiniOps 侧的更低开销调度——未做。
3. `python/infinilm/gemma4_unified_remap.py` 为独立可单测模块，主加载路径使用 `modeling_utils::_remap_gemma4_unified`（两者语义一致：embed 加载时 ×√hidden）。
4. 未实现 Paged Attention / 多卡 TP>1 的 gemma4_unified（文本/多模态单卡路径验收范围内）。

## 6. 接口对齐（给 reviewer 的合并要点）

- 注册：`INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(gemma4_unified, ...)`，与 config.json 的 `model_type` 一致；嵌套 `gemma4_unified_text` 用 `register_model_config`。
- 构造签名 `(Runtime&, shared_ptr<ModelConfig>, const RankInfo&, AttentionBackend, const EPConfig&)`；`forward`/`reset_cache` 覆写 `InfinilmModel` 虚接口。
- KV cache：`reset_cache` 按逐层几何（sliding 256/8KV，full 512/1KV）分配静态 cache；prefill 写入、decode 只算 cache 前缀；sliding 层取缓存最后 W=1024 个 key 作为窗（等价窗口 mask）。
- 权重加载：线性层通过 `register_fn` 绑定 checkpoint 原名；`layer_scalar` 绑定为普通 Weight；lm_head 通过 `mark_weight_optional("weight")` 允许 tied 无 key，并由 remap 提供未缩放 embed。
- 新增/修改的算子接口与 Transformers/vLLM 语义对齐：仅使用已有 InfiniOps 基础 op（Gemm/Matmul、Softmax、RMSNorm、RoPE、Add、Mul、Gelu、Tanh、Div、LayerNorm、Embedding、Copy）；未发明新算子接口。
