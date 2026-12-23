# Gemma 4 Operator Alignment Specification (InfiniOps & InfiniLM)

This document records the alignment between every newly introduced or extended
`InfiniOps` operator used by `InfiniLM`'s `gemma4` implementation and its
reference implementation in **HuggingFace Transformers** and **vLLM** (contest
requirement Section 7.6).

All Gemma 4 operators operate in **lossless BF16/FP16/FP32** precision (FP32
accumulation for reductions, normalizations, RoPE, Softmax, and GELU/GLU/Tanh
nonlinearities). No lossy weight quantization or KV-cache quantization is used.

---

## 1. New Public Operators Added to `InfiniOps`

### 1.1 `infini::ops::GeluTanhAndMul`

- **InfiniOps Base Header**: `InfiniOps/src/base/gelu_tanh_and_mul.h`
- **InfiniOps Native Implementations**:
  - Shared CUDA-family kernel: `InfiniOps/src/native/cuda/ops/gelu_tanh_and_mul/kernel.h`
  - Backend specializations: `nvidia`, `metax`, `mars`, `hygon` (`capture_safe() = true`)
- **Reference Framework Alignment**:
  - **vLLM**: `vllm/model_executor/layers/activation.py` (`GeluAndMul`, `approximate="tanh"`) and `csrc/activation_kernels.cu` (`gelu_tanh_and_mul`, exposed as `vllm._custom_ops.gelu_tanh_and_mul`)
  - **HuggingFace Transformers**: `transformers/models/gemma4/modeling_gemma4.py` (`Gemma4TextMLP.forward` / `Gemma4VisionMLP.forward`: `act_fn(gate_proj(x)) * up_proj(x)` with `hidden_activation = "gelu_pytorch_tanh"`)
- **Inputs & Overloads**:
  1. **Fused 1-input overload**: `input` of shape `[..., 2 * D]`, dtype `BF16` / `FP16` / `FP32`
  2. **Binary 2-input overload**: `gate` of shape `[..., D]`, `up` of shape `[..., D]`, matching dtype `BF16` / `FP16` / `FP32`
- **Output**:
  - `out` of shape `[..., D]`, matching input dtype and device
- **Mathematical Semantics**:
  $$\text{GeLU}_{\text{tanh}}(x) = \frac{1}{2} x \left(1 + \tanh\left(\sqrt{\frac{2}{\pi}} \left(x + 0.044715\, x^3\right)\right)\right)$$
  $$\text{out}[..., i] = \text{GeLU}_{\text{tanh}}(\text{gate}[..., i]) \cdot \text{up}[..., i]$$
  All intermediate arithmetic is computed in FP32 and cast back to output dtype.
- **Semantic Differences vs Reference**: None. Uses identical `sqrt(2/pi) = 0.7978845608f` and `0.044715f` constants as PyTorch `F.gelu(..., approximate="tanh")` and vLLM `gelu_tanh_and_mul`.

---

### 1.2 `infini::ops::MoeFusedDenseGelu`

- **InfiniOps Base Header**: `InfiniOps/src/base/moe_fused_dense_gelu.h`
- **InfiniOps Native Implementations**:
  - Shared CUDA-family kernel: `InfiniOps/src/native/cuda/ops/moe_fused_dense_gelu/kernel.h` and `kernel.cuh` (128-bit `uint4` vectorized BF16 decode fast path for `num_tokens <= 16` with Wave64 sub-warp width-32 reduction and minimal `pairs * intermediate_size * dtype_size` workspace; aligned per-expert BLAS GEMM buckets for prefill `num_tokens > 16`)
  - Backend specializations: `metax`, `mars` (`capture_safe() = true` on decode fast path, mirrors `infini::ops::MoeFusedDense` for SiLU)
  - Unit tests: `InfiniOps/tests/test_gelu_tanh_and_mul.py`, `InfiniOps/tests/test_moe_fused_dense_gelu.py`
- **Reference Framework Alignment**:
  - **vLLM**: `vllm/model_executor/layers/fused_moe/fused_moe.py` (`fused_experts` with `activation="gelu"`) and `vllm/model_executor/models/gemma4.py` (`Gemma4MoE`)
  - **HuggingFace Transformers**: `transformers/models/gemma4/modeling_gemma4.py` (`Gemma4TextExperts.forward`: per-expert gated MLP using `gelu_pytorch_tanh` followed by weighted top-k reduction)
- **Inputs**:
  - `hidden`: `[N, H]`, `BF16` / `FP16`
  - `w13`: `[E, 2 * M, H]`, `BF16` / `FP16` (concatenated `[gate_proj; up_proj]` per expert)
  - `w2`: `[E, H, M]`, `BF16` / `FP16` (`down_proj` per expert)
  - `weights`: `[N, K]`, `FP32` (router top-k weights)
  - `ids`: `[N, K]`, `INT32` (router top-k expert indices)
  - `sorted`, `experts`, `total`: block-aligned token permutation buffers from `MoeAlignBlockSize` (`INT32`)
  - `block_size`: `size_t` alignment block size
  - `bias1`, `bias2`: optional `[E, 2 * M]` / `[E, H]` biases
- **Output**:
  - `output`: `[N, H]`, matching `hidden` dtype and device
- **Mathematical Semantics**:
  For each token $n \in [0, N)$ and routed expert $e = \text{ids}[n, k]$ with weight $w = \text{weights}[n, k]$:
  $$g, u = \text{split}(\text{hidden}[n] W_{13}[e]^T + b_1[e]), \quad h = \text{GeLU}_{\text{tanh}}(g) \odot u$$
  $$\text{output}[n] = \sum_{k=0}^{K-1} w_{n,k} \left(h_{n,k} W_2[e]^T + b_2[e]\right)$$
- **Semantic Differences vs Reference**: None. Matches `MoeFusedDense` contract identically while replacing SiLU gating with `gelu_pytorch_tanh` required by Gemma 4 MoE (`gemma-4-26B-A4B-it`).

---

## 2. Extended / Native Backend Providers for Existing `InfiniOps` Operators

These existing `InfiniOps` public operators required native backend coverage or
head-dimension extensions to satisfy Gemma 4's architecture (full-attention
`head_dim = 512`, QK RMSNorm, logit softcapping `tanh`, audio/vision `clamp` and
`glu`) with **0 operator-level CPU fallbacks** and full **Graph Capture**
support on MetaX C550 and Mars X203:

| InfiniOps Public Operator | Reference (Transformers / vLLM) | Extension / Backend Coverage | Input / Output Contract | Semantic Diffs |
| :--- | :--- | :--- | :--- | :--- |
| `FlashAttnVarlenFunc` | `vllm/vllm_flash_attn/flash_attn_interface.py::flash_attn_varlen_func` | Raised MHA `head_dim` cap from `256` to `512` on `metax` and `mars` (`src/base/flash_attn_varlen_func.h`); guarded Mars `hpcc_flash_attn` (`head_dim <= 256`) so `head_dim=512` uses linked FA / native fallback. | `q: [T, Hq, D]`, `k,v: [T, Hkv, D]` (`D <= 512`), `cu_seqlens_{q,k}: [B+1]`, `out: [T, Hq, D]`, `BF16/FP16`. | None. Supports causal, sliding-window, and bidirectional (vision) attention. |
| `FlashAttnWithKvcache` | `vllm/vllm_flash_attn/flash_attn_interface.py::flash_attn_with_kvcache` | Raised MHA `head_dim` cap to `512` on `metax` and `mars` (`src/base/flash_attn_with_kvcache.h`); added Mars Wave64 `SubWave16` native kernel (`head_dim <= 512`, `capture_safe=true`) while preserving upstream `hpcc_flash_attn` as fallback. | `q: [B, Sq, Hq, D]`, paged `k_cache, v_cache: [Nb, Bs, Hkv, D]`, `cache_seqlens: [B]`, `block_table: [B, Mb]`, `out: [B, Sq, Hq, D]`. | None. Supports GQA, `sliding_window`, `softcap`, and `head_dim=512` (Gemma 4 full-attention layers). |
| `FusedQkRmsNorm` | `transformers/models/gemma4/modeling_gemma4.py::Gemma4TextAttention` (`q_norm` + `k_norm`) | Added `metax` and `mars` Wave64 single-read kernels (`dim in {128,256,512}` + fallback, `capture_safe=true`), alongside Wave64 decode kernels and `capture_safe=true` on `metax` for `RmsNorm`, `FusedAddRmsNorm`, `RotaryEmbedding`, `Embedding`, `Add`, `ReshapeAndCacheFlash`, and `Gemm` (`Wave64GemvW3R1Bf16Kernel` / `Wave256SubWave32K256Bf16Kernel`). | `q: [T, Hq, D]`, `k: [T, Hkv, D]`, `qw, kw: [D]`, `eps: float` -> `qo, ko`. | None. FP32 variance accumulation, exact RMSNorm with per-head-dim weights. |
| `Tanh` | `transformers/models/gemma4/modeling_gemma4.py` (logit softcapping `cap * tanh(logits / cap)`) | Added native vectorized `metax` and `mars` providers (`capture_safe=true`). | `input: [...]` -> `out: [...]` (`BF16/FP16/FP32`, contiguous & strided). | None. FP32 `tanhf` evaluation. |
| `Clamp` | `transformers/models/gemma4/modeling_gemma4.py` (`Gemma4ClippableLinear` in vision & audio encoders) | Added native vectorized `metax` and `mars` scalar-bound providers (`capture_safe=true`). | `input: [...]`, `min/max: optional<double>` -> `out: [...]` (`BF16/FP16/FP32`). | None. Matches `torch.clamp` for scalar bounds. |
| `Glu` | `transformers/models/gemma4/modeling_gemma4.py` (`Gemma4AudioConformerLightConv1d` / `F.glu(..., dim=-1)`) | Added native vectorized `metax` and `mars` last-dim providers (`capture_safe=true`). | `input: [..., 2*D]`, `dim=-1` -> `out: [..., D]` (`BF16/FP16/FP32`). | None. `a * sigmoid(b)` in FP32, matching `torch.nn.functional.glu`. |
| `MoeAlignBlockSize` | `vllm/_custom_ops.moe_align_block_size` | Added `metax` specialization wrapping shared CUDA `CudaMoeAlignBlockSize` (`capture_safe=true`). | `topk_ids: [N, K]`, `num_experts`, `block_size` -> `sorted`, `experts`, `total`. | None. |

---

## 3. InfiniLM Gemma 4 Architecture Coverage

All Gemma 4 model configurations are parsed strictly from `config.json`
(`model_type == "gemma4"`) in `csrc/models/gemma4/gemma4_config.{hpp,cpp}` with
no hardcoded model names or variant branches in common framework code:

- **Hybrid Sliding-Window + Full Attention**: Per-layer `head_dim` (`256` sliding / `512` full), `num_key_value_heads` / `num_global_key_value_heads`, `sliding_window`, `layer_types`, and `attention_k_eq_v` (sharing K/V projections on full-attention layers when `has_v_proj == false`).
- **KV-Shared Layers**: `num_kv_shared_layers` mapped cleanly to producer layers (`kv_producer_layer`), skipping redundant KV projection and KV-cache allocation.
- **Per-Layer Embeddings (PLE)**: `hidden_size_per_layer_input > 0` activates fused `per_layer_model_projection`, per-layer gated residual injection, and input token embedding scaling (E2B / E4B).
- **Sparse MoE**: `enable_moe_block == true` activates parallel dense MLP + routed `num_experts` / `top_k_experts` MoE branch via `TopkSoftmax` + `MoeAlignBlockSize` + `MoeFusedDenseGelu` (26B-A4B-it).
- **Vision Encoder**: `vision_config` activates 2D-RoPE patch ViT with `FlashAttnVarlenFunc` bidirectional attention, `pooling_kernel_size` spatial pooling, and multimodal projector (E2B / E4B / 31B / 26B-A4B).
- **Audio Encoder**: `audio_config` activates 2D subsampling conv + Conformer blocks with chunked local attention, `Glu` + depthwise Conv1D, and multimodal projector (E2B / E4B; automatically disabled when `audio_config` is absent as on 31B / 26B-A4B).
