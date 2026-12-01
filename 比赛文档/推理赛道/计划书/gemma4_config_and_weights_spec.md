# Gemma 4 全家族 `config.json` 字段差异表与权重 Key 映射规范（定稿）

> **数据来源**：2026-11-29 实拉 HuggingFace 官方 4 款仓库的 `config.json`、`processor_config.json`、`tokenizer_config.json`、`generation_config.json`，以及 `31B-it` / `26B-A4B-it` 的 `model.safetensors.index.json` 和 `E2B-it` / `E4B-it` 的 `model.safetensors` 完整二进制 Header（原始文件缓存在 `/home/cc/models/gemma4_configs/`）。
> **适用模块**：`csrc/models/gemma4/gemma4_config.{hpp,cpp}`、`gemma4_checkpoint.cpp`、`gemma4_attention.{hpp,cpp}`、`gemma4_text.{hpp,cpp}`、`gemma4_vision.{hpp,cpp}`、`gemma4_audio.{hpp,cpp}`、`gemma4_moe.{hpp,cpp}`。

---

## 一、`gemma4_config` 全量字段差异矩阵

### 1.1 顶层共享字段（4 款完全一致）

| 字段 | 值（全 4 款一致） | 说明 |
|---|---|---|
| `model_type` | `"gemma4"` | `INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL` 注册键 |
| `architectures` | `["Gemma4ForConditionalGeneration"]` | 统一条件生成类 |
| `dtype` | `"bfloat16"` | 全家族默认 BF16 |
| `tie_word_embeddings` | `true` | **无独立 `lm_head.weight`**，共享 `model.language_model.embed_tokens.weight` |
| `vision_soft_tokens_per_image` | `280` | 图像默认输出软 token 数 |
| 特殊 Token ID | `eos_token_id=[1, 106]`, `boi_token_id=255999`, `boa_token_id=256000`, `image_token_id=258880`, `audio_token_id=258881`, `eoi_token_id=258882`, `eoa_token_id=258883`, `video_token_id=258884` | 占位符与多模态边界 token 全家族一致 |

---

### 1.2 `text_config` 差异表（核心配置驱动开关）

> **共同常量（4 款一致）**：`model_type="gemma4_text"`、`vocab_size=262144`、`vocab_size_per_layer_input=262144`、`head_dim=256`（sliding 层）、`global_head_dim=512`（full 层）、`hidden_activation="gelu_pytorch_tanh"`、`rms_norm_eps=1e-6`、`final_logit_softcapping=30.0`、`attention_bias=false`、`tie_word_embeddings=true`。
> **`rope_parameters`（4 款一致）**：
> - `sliding_attention`: `{"rope_type": "default", "rope_theta": 10000.0}`（全 `head_dim=256` 旋转）
> - `full_attention`: `{"rope_type": "proportional", "rope_theta": 1000000.0, "partial_rotary_factor": 0.25}`（`global_head_dim=512` 中仅旋转 25% = 128 维，即 p-RoPE）

| 字段 | `E2B-it` | `E4B-it` | `31B-it` | `26B-A4B-it` | 架构 / 实现影响 |
|---|---:|---:|---:|---:|---|
| `num_hidden_layers` | `35` | `42` | `60` | `30` | 总层数 |
| `hidden_size` | `1536` | `2560` | `5376` | `2816` | 语言主干隐藏维 |
| `intermediate_size` | `6144` | `10240` | `21504` | `2112` | Dense FFN（26B-A4B 中为 shared expert 维度） |
| `num_attention_heads` | `8` | `8` | `32` | `16` | Q head 数 |
| `num_key_value_heads` | `1` | `2` | `16` | `8` | Sliding 层 KV head 数 |
| `num_global_key_value_heads` | `null`（同上=1） | `null`（同上=2） | **`4`** | **`2`** | **Full 层 KV head 数独立缩小！** |
| `attention_k_eq_v` | `false` | `false` | **`true`** | **`true`** | **Full 层 Unified K=V（无 `v_proj.weight`）** |
| `sliding_window` | `512` | `512` | `1024` | `1024` | Sliding 层窗口大小 |
| `layer_types` 分布 | 28 sliding / 7 full<br>（每 5 层 1 个 full，首 full=L4） | 35 sliding / 7 full<br>（每 6 层 1 个 full，首 full=L5） | 50 sliding / 10 full<br>（每 6 层 1 个 full，首 full=L5） | 25 sliding / 5 full<br>（每 6 层 1 个 full，首 full=L5） | **必须按 `layer_types[i]` 逐层决定 `head_dim`（256/512）、KV head 数、RoPE 类型、是否省略 `v_proj`** |
| `max_position_embeddings` | `131072` | `131072` | `262144` | `262144` | 上下文长度 |
| **`num_kv_shared_layers`** | **`20`**（L15–L34） | **`18`**（L24–L41） | `0` | `0` | **重要发现：E2B/E4B 后部层跨层共享 KV Cache！** |
| **`use_double_wide_mlp`** | **`true`** | `false` | `false` | `false` | **重要发现：E2B 后 20 个 KV-shared 层（L15–L34）的 MLP `intermediate_size` 翻倍为 `12288`！** |
| `hidden_size_per_layer_input` | **`256`** | **`256`** | `0` | `0` | **PLE 开关**：`> 0` 启用 Per-Layer Embeddings |
| `use_bidirectional_attention` | `null` | `null` | **`"vision"`** | **`"vision"`** | 31B/26B-A4B 对图像 token 区间启用双向注意力 |
| `enable_moe_block` | `false` | `false` | `false` | **`true`** | **MoE 开关** |
| `num_experts` / `top_k_experts` / `moe_intermediate_size` | `null` / `null` / 缺失 | `null` / `null` / 缺失 | `null` / `null` / 缺失 | **`128` / `8` / `704`** | 26B-A4B 路由专家（128 选 8，每专家维 704）+ 1 个共享 MLP（维 2112） |

---

### 1.3 `vision_config` 差异表（4 款全有，分「E 系列」与「大杯系列」两档）

> **共同常量**：`model_type="gemma4_vision"`、`patch_size=16`、`pooling_kernel_size=3`、`default_output_length=280`、`position_embedding_size=10240`、`hidden_activation="gelu_pytorch_tanh"`、`rms_norm_eps=1e-6`、`rope_parameters={"rope_type": "default", "rope_theta": 100.0}`。

| 字段 | `E2B-it` & `E4B-it` | `31B-it` & `26B-A4B-it` | 实现影响 |
|---|---:|---:|---|
| `num_hidden_layers` | `16` | `27` | Vision Transformer 层数 |
| `hidden_size` | `768` | `1152` | Vision 隐藏维 |
| `intermediate_size` | `3072` | `4304` | Vision MLP 维 |
| `num_attention_heads` / `num_key_value_heads` | `12` / `12` | `16` / `16` | MHA |
| `head_dim` / `global_head_dim` | `64` / `64` | `72` / `72` | Head 维度 |
| **`use_clipped_linears`** | **`true`** | `false` | E2B/E4B 每个线性层携带 `input_min/max`、`output_min/max` 裁剪标量 |
| **`standardize`** | `false` | **`true`** | 31B/26B-A4B 输出层带 `std_bias`、`std_scale` 标准化参数 |

---

### 1.4 `audio_config` 差异表（仅 E2B / E4B，两款配置完全一致）

- **31B-it / 26B-A4B-it**：顶层**不存在 `audio_config` 键**，C++ 构造时必须完全旁路 `audio_tower` 与 `embed_audio`。
- **E2B-it / E4B-it**（完全一致）：
  - `model_type="gemma4_audio"`，12 层 Conformer，`hidden_size=1024`，`num_attention_heads=8`，`hidden_act="silu"`，`rms_norm_eps=1e-6`
  - 子采样卷积：`subsampling_conv_channels=[128, 32]`（2 层 3×3 Conv2D + Norm + Linear）
  - Conformer 卷积与注意力：`conv_kernel_size=5`（depthwise conv1d），`attention_chunk_size=12`，`attention_context_left=13`，`attention_context_right=0`，`attention_logit_cap=50.0`，`residual_weight=0.5`
  - 输出与裁剪：`output_proj_dims=1536`，`use_clipped_linears=true`

---

## 二、全量权重 Key 映射规范（`gemma4_checkpoint.cpp` 定稿依据）

实测总 Tensor 数量：`E2B-it = 2,011`、`E4B-it = 2,130`、`31B-it = 1,188`、`26B-A4B-it = 1,013`（归类后共 **146 条**模板模式，**100% 零遗漏**）。

### 2.1 语言主干 (`model.language_model.*`)

| 权重 Key 模板 | E2B | E4B | 31B | 26B-A4B | 启用条件与 Shape 规律 |
|---|---:|---:|---:|---:|---|
| `model.language_model.embed_tokens.weight` | 1 | 1 | 1 | 1 | `[262144, hidden]`，**同时作为 `lm_head` 权重** |
| `model.language_model.norm.weight` | 1 | 1 | 1 | 1 | `[hidden]` |
| `...layers.{L}.layer_scalar` | 35 | 42 | 60 | 30 | `[1]`，每层输出标量缩放 |
| `...layers.{L}.input_layernorm.weight` | 35 | 42 | 60 | 30 | `[hidden]` |
| `...layers.{L}.post_attention_layernorm.weight` | 35 | 42 | 60 | 30 | `[hidden]` |
| `...layers.{L}.pre_feedforward_layernorm.weight` | 35 | 42 | 60 | 30 | `[hidden]` |
| `...layers.{L}.post_feedforward_layernorm.weight` | 35 | 42 | 60 | 30 | `[hidden]` |
| `...layers.{L}.self_attn.{q,k}_norm.weight` | 35 | 42 | 60 | 30 | Sliding 层 `[256]`；Full 层 `[512]` |
| `...layers.{L}.self_attn.q_proj.weight` | 35 | 42 | 60 | 30 | `[num_q * dim_L, hidden]`（`dim_L` 为 256 或 512） |
| `...layers.{L}.self_attn.k_proj.weight` | 35 | 42 | 60 | 30 | `[num_kv_L * dim_L, hidden]`（Full 层用 `num_global_kv_heads`） |
| `...layers.{L}.self_attn.v_proj.weight` | 35 | 42 | **50** | **25** | **`attention_k_eq_v=true` 时，所有 `full_attention` 层缺失此 key（100% 精确对应）** |
| `...layers.{L}.self_attn.o_proj.weight` | 35 | 42 | 60 | 30 | `[hidden, num_q * dim_L]` |
| `...layers.{L}.mlp.{gate,up}_proj.weight` | 35 | 42 | 60 | 30 | `[mid_L, hidden]`；**E2B L15–L34 的 `mid_L = 2 * intermediate_size = 12288`** |
| `...layers.{L}.mlp.down_proj.weight` | 35 | 42 | 60 | 30 | `[hidden, mid_L]`（26B-A4B 中为 shared expert） |

### 2.2 PLE 专属权重（条件：`hidden_size_per_layer_input > 0`，仅 E2B / E4B）

| 权重 Key 模板 | E2B / E4B 数量 | Shape（以 E2B 为例） |
|---|---:|---|
| `model.language_model.embed_tokens_per_layer.weight` | 1 | `[262144, num_layers * 256]`（E2B: `[262144, 8960]`） |
| `model.language_model.per_layer_model_projection.weight` | 1 | `[num_layers * 256, hidden]` |
| `model.language_model.per_layer_projection_norm.weight` | 1 | `[256]` |
| `...layers.{L}.per_layer_input_gate.weight` | 35 / 42 | `[256, hidden]` |
| `...layers.{L}.per_layer_projection.weight` | 35 / 42 | `[hidden, 256]` |
| `...layers.{L}.post_per_layer_input_norm.weight` | 35 / 42 | `[hidden]` |

### 2.3 MoE 专属权重（条件：`enable_moe_block == true`，仅 26B-A4B）

| 权重 Key 模板 | 数量 | 说明 |
|---|---:|---|
| `...layers.{L}.router.proj.weight` | 30 | Top-8 路由投影 |
| `...layers.{L}.router.scale` | 30 | Router 输入缩放 |
| `...layers.{L}.router.per_expert_scale` | 30 | 每专家输出缩放 |
| `...layers.{L}.experts.gate_up_proj` | 30 | **128 个专家已打包为单个 3D 融合张量（非按 0..127 分散）** |
| `...layers.{L}.experts.down_proj` | 30 | **128 个专家已打包为单个 3D 融合张量** |
| `...layers.{L}.pre_feedforward_layernorm_2.weight` | 30 | MoE 分支前置 Norm |
| `...layers.{L}.post_feedforward_layernorm_1.weight` | 30 | Shared Dense FFN 分支后置 Norm |
| `...layers.{L}.post_feedforward_layernorm_2.weight` | 30 | MoE 分支后置 Norm |

### 2.4 Vision Tower & Projection（全 4 款均有）

| 权重 Key 模板 | E2B/E4B | 31B/26B-A4B | 说明 |
|---|---:|---:|---|
| `model.embed_vision.embedding_projection.weight` | 1 | 1 | `[text_hidden, vision_hidden]` |
| `model.vision_tower.patch_embedder.input_proj.weight` | 1 | 1 | `[vision_hidden, 3 * 16 * 16]` |
| `model.vision_tower.patch_embedder.position_embedding_table` | 1 | 1 | `[2, 10240, vision_hidden]`（2D 坐标表） |
| `model.vision_tower.std_bias` / `std_scale` | **0** | **1** | 仅 `standardize == true` 时存在 |
| `model.vision_tower.encoder.layers.{L}.{input,post_attention,pre_feedforward,post_feedforward}_layernorm.weight` | 16 | 27 | 4 个 Norm |
| `model.vision_tower.encoder.layers.{L}.self_attn.{q,k}_norm.weight` | 16 | 27 | QK-Norm |
| `model.vision_tower.encoder.layers.{L}.{self_attn.{q,k,v,o}_proj,mlp.{gate,up,down}_proj}.linear.weight` | 16 | 27 | **注意：全部 4 款均带 `.linear.weight` 后缀！** |
| `...{q,k,v,o,gate,up,down}_proj.{input_min,input_max,output_min,output_max}` | **16** | **0** | 仅 `use_clipped_linears == true` 时存在（标量 `[]`） |

### 2.5 Audio Tower & Projection（条件：存在 `audio_config`，仅 E2B / E4B）

| 权重 Key 模板 | 数量 | Shape（E2B/E4B） |
|---|---:|---|
| `model.embed_audio.embedding_projection.weight` | 1 | `[text_hidden, 1536]`（E2B: `[1536,1536]`，E4B: `[2560,1536]`） |
| `model.audio_tower.subsample_conv_projection.layer{0,1}.{conv,norm}.weight` | 1 | L0: `[128,1,3,3]` / `[128]`；L1: `[32,128,3,3]` / `[32]` |
| `model.audio_tower.subsample_conv_projection.input_proj_linear.weight` | 1 | `[1024, 1024]` |
| `model.audio_tower.output_proj.{weight,bias}` | 1 | `[1536, 1024]` / `[1536]` |
| `model.audio_tower.layers.{L}.feed_forward{1,2}.{pre,post}_layer_norm.weight` | 12 | `[1024]`（Macaron 双 FFN） |
| `model.audio_tower.layers.{L}.feed_forward{1,2}.ffw_layer_{1,2}.{linear.weight, input_min/max, output_min/max}` | 12 | `[4096,1024]` & `[1024,4096]` + 裁剪标量 |
| `model.audio_tower.layers.{L}.lconv1d.{pre_layer_norm,conv_norm,depthwise_conv1d}.weight` | 12 | depthwise `[1024, 1, 5]` |
| `model.audio_tower.layers.{L}.lconv1d.linear_{start,end}.{linear.weight, input_min/max, output_min/max}` | 12 | `[2048,1024]` & `[1024,1024]` + 裁剪标量 |
| `model.audio_tower.layers.{L}.{norm_pre_attn,norm_post_attn,norm_out}.weight` | 12 | `[1024]` |
| `model.audio_tower.layers.{L}.self_attn.{q,k,v}_proj.{linear.weight, input_min/max, output_min/max}` & `post.*` | 12 | `[1024, 1024]` + 裁剪标量 |
| `model.audio_tower.layers.{L}.self_attn.{relative_k_proj.weight, per_dim_scale}` | 12 | `[1024, 1024]` & `[128]` |

---

## 三、对 M0/M1 开发的 5 条关键避坑提醒

1. **严格校验 `gemma4_checkpoint.cpp` 的预期 key 集合**：加载后必须根据上述配置开关动态生成精确的预期 key 列表（特别注意 `attention_k_eq_v` 省去的 `v_proj`、`use_clipped_linears` 的 4 个标量、`standardize` 的 `std_bias/std_scale`、无 `lm_head.weight`），实现零缺失、零多余 key。
2. **E2B/E4B 的 `num_kv_shared_layers`（20 / 18）不可忽略**：后部层直接复用前面同类型层的 KV Cache，既影响 `reset_cache` 分配的层数，也影响 forward 时的 KV 索引。
3. **E2B 独有的 `use_double_wide_mlp=true`**：构建第 `i` 层 MLP 时，当 `use_double_wide_mlp && i >= (num_hidden_layers - num_kv_shared_layers)` 时必须将 `intermediate_size` 乘以 2（`6144 -> 12288`），否则加载 E2B 权重会立刻 shape mismatch。
4. **Vision 线性层统一带 `.linear.weight`**：即使 31B/26B-A4B 的 `use_clipped_linears=false`，权重名依然是 `*.linear.weight`，切勿写死成 `*.weight`。
5. **26B-A4B 的 MoE 专家已是融合 3D 张量**：`experts.gate_up_proj` 与 `experts.down_proj` 不需要做 128 路拼接，直接按融合 3D 张量加载并切分/传给 `fused_moe` 即可。
