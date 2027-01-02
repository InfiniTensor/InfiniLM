# Gemma 4 Unified — operator / semantics alignment

`model_type = gemma4_unified` (`google/gemma-4-12B-it`). This document records
the upstream reference used for every newly introduced operator or structure
and the mapping to InfiniLM / InfiniOps primitives. The main reference is
**vLLM**; SGLang is used as a cross-check where vLLM wraps another module.

## Reference sources

| Component | Framework | File / symbol |
| --- | --- | --- |
| Text backbone | vLLM | `vllm/model_executor/models/gemma4.py` — `Gemma4DecoderLayer`, `Gemma4Attention`, `Gemma4Model` |
| Text backbone (cross-check) | SGLang | `python/sglang/srt/models/gemma4_causal.py` — `Gemma4DecoderLayer`, `Gemma4Attention`, `Gemma4TextModel` |
| Unified vision embedder | vLLM | `vllm/model_executor/models/gemma4_unified.py` — `Gemma4UnifiedVisionEmbedder` |
| Unified vision / audio embedder (HF) | Transformers | `src/transformers/models/gemma4_unified/modeling_gemma4_unified.py` — `Gemma4UnifiedVisionEmbedder`, `Gemma4UnifiedMultimodalEmbedder` |
| Multimodal embedder | vLLM | `vllm/model_executor/models/gemma4_mm.py` — `Gemma4MultimodalEmbedder` |
| Config | Transformers | `src/transformers/models/gemma4_unified/configuration_gemma4_unified.py` — `Gemma4UnifiedConfig`, `Gemma4UnifiedTextConfig`, `Gemma4UnifiedVisionConfig`, `Gemma4UnifiedAudioConfig` |
| Processor | Transformers | `src/transformers/models/gemma4_unified/processing_gemma4_unified.py` — `Gemma4UnifiedProcessor` |

## Interface / semantics table

| Operator / structure | Reference signature | InfiniLM implementation | Input dtype / shape | Output dtype / shape | Semantic notes / differences |
| --- | --- | --- | --- | --- | --- |
| Gemma RMSNorm | HF computes `x.float() * pow(mean(x.float()²)+eps, -0.5) * w.float()` then casts back (`w` initialised to ones) | `gemma4_unified_norm.cpp::Gemma4RMSNorm` | model dtype, `(*, D)` | same shape | Gemma 4 multiplies by the checkpoint weight directly (unlike Gemma 2/3's `1+w`); one `infini::ops::RmsNorm`. Its MetaX kernel now follows HF's `pow(-0.5)` and multiply order. `with_scale=false` (V-norm, multimodal pre-norm) binds no checkpoint weight and uses an all-ones device tensor. |
| GQA attention with Q/K norms | vLLM `Gemma4Attention.forward(positions, hidden_states)` | `gemma4_unified_attention.cpp::Gemma4UnifiedAttention::forward` | `positions [B,S]`, `hidden [B,S,H]` (static) or `[S,H]` (paged) | `[B,S,H]` / `[S,H]` | scaling = 1.0 (not `1/sqrt(D)`); Q/K norm with learnable weight, V norm without. Sliding layers: `head_dim=256`, `num_kv_heads=8`. Full layers: `head_dim=512`, `num_kv_heads=1` (`attention_k_eq_v=true`, `num_global_key_value_heads=1`). |
| Sliding-window attention | vLLM `Attention(per_layer_sliding_window=...)` | `AttentionLayer` with `window_size={sliding_window-1,0}` | as above | as above | HF window is inclusive; InfiniLM uses a causal left window of `window-1`, matching `mistral_for_causal_lm.cpp`'s normalization. Full layers use `{-1,-1}`. |
| p-RoPE / proportional RoPE | vLLM `Gemma4RotaryEmbedding` + HF `apply_rotary_pos_emb` (`rope_type="proportional"`, `partial_rotary_factor=0.25`, `rope_theta=1e6`) | `get_rope(..., rotary_dim=head_dim, rope_angles=partial*head_dim/2, theta, GPT_NEOX)` | q/k `[T,heads,D]` | in-place | Neox pairs dim `i` with `i+head_dim/2`, so the rotation extent is the **full** `head_dim`; only the first `rope_angles` pairs carry a frequency, the rest are identity (zero freq → cos=1, sin=0). Full layers: head_dim 512, rope_angles 64 (=128 rotated dims), theta 1e6. Sliding: head_dim 256, rope_angles 128, theta 1e4. `RoPE` gained a defaulted `rope_angles` argument so other models are unchanged. `test_rope_math.py` checks HF equivalence. |
| Unified K/V representation | vLLM `qkv_proj` split into Q/K/V with per-tensor normalization | separate `ReplicatedLinear`s + per-head norms | `hidden [T,H]` | Q/K/V `[T,heads,D]` / `[T,kv_heads,D]` | Split exposures keep HF checkpoint names (`q_proj`, `k_proj`, `v_proj`); no private fused semantics. Sliding layers bind all three; `attention_k_eq_v` full layers bind q/k only. |
| Decoder residual pattern | HF `Gemma4UnifiedTextDecoderLayer.forward` | `gemma4_unified_text.cpp::Gemma4UnifiedDecoderLayer::forward` | `hidden [B,S,H]` | `[B,S,H]` | `norm→attn→norm→+residual→norm→MLP→norm→+residual→*layer_scalar`. No Llama-style fused add-and-norm. |
| MLP / activation | HF `Gemma4UnifiedTextMLP`: `down_proj(act(gate_proj(x)) * up_proj(x))` | `ReplicatedLinear` ×3 + `infini::ops::Gelu("tanh")` + `Mul` | `[T,H]` | `[T,H]` | `hidden_activation = gelu_pytorch_tanh`. |
| Encoder-free image projection | HF `Gemma4UnifiedVisionEmbedder`: `LN1→Dense→LN2→+posemb→LN3→RMSNorm→Linear` | `gemma4_unified_image_projection.cpp` | `pixel_values [P,6912]`, flat position indices `[P,2]` int64 | `[P,3840]` | Factorized 2D table flattened to `[2*mm_posemb_size,3840]`; x/y index columns are split with `narrow` and looked up with two `infini::ops::Embedding` calls plus `Add` (the generic `Sum` kernel is not available on MetaX). Padding patches are stripped by the processor, so no host-side tensor arithmetic in inference. |
| Encoder-free audio projection | HF `Gemma4UnifiedMultimodalEmbedder`: `RMSNorm(no scale)→Linear` | `gemma4_unified_audio_projection.cpp` | `input_features [T,640]` | `[T,3840]` | Raw waveform frames, no mel/conformer/speech tokenizer. |
| Embedding insertion | HF `Gemma4UnifiedModel.forward` scatters projected features at placeholder mask | `gemma4_unified_for_conditional_generation.cpp::replace_multimodal_embeds` | projected `[N,H]`, spans `[start,end)` | in-place on `inputs_embeds` | Device `copy_from` into the placeholder span; spans come from processor metadata (control plane). |
| k_eq_v full layers | HF `value_states = v_proj(x) if v_proj is not None else key_states` (pre k-norm), then `v_norm` | `gemma4_unified_attention.cpp::forward` | raw K `[T,1,512]` | V `[T,1,512]` | Full layers ship no `v_proj`/`v_norm` weight; V is the scale-less V-norm of the **raw** K projection (before k-norm/RoPE). |
| Final logit softcapping | HF `logits = tanh(logits / cap) * cap` | `gemma4_unified_for_conditional_generation.cpp::forward` | `[T,V]` | `[T,V]` | Applies staged `Div(logits, cap)`, `Tanh`, `Mul(logits, cap)` in model dtype for greedy and sampled modes alike, matching HF's per-stage BF16 rounding including tie cases. |
| Checkpoint remap | vLLM `Gemma4UnifiedForConditionalGeneration.hf_to_vllm_mapper` | `python/infinilm/modeling_utils.py::_remap_gemma4_unified` | HF state dict | InfiniLM state dict | Maps `model.vision_embedder.*` (patch projection) and `model.embed_vision.embedding_projection.*` (final projection) to the `vision_embedder.*` tree, `model.embed_audio.*` to `embed_audio.*`, flattens `pos_embedding`, ties `lm_head`. |

## Deliberate differences / open items

1. **Bidirectional image attention.** HF builds a custom causal mask with
   blockwise-bidirectional attention over each image group and applies it to
   full-attention layers (`use_bidirectional_attention="vision"`). The static
   reference-SDPA path now carries `bidirectional_visual_ranges` and zeroes the
   additive mask inside each image span; this currently requires an uncached
   single prefill and is not yet wired into the paged or flash-attention
   backends. The image block also overrides the sliding band rather than
   clamping it to the sliding window as vLLM does; image spans within the
   1024-token window are unaffected. It does **not** change the public operator
   interface described above.
2. **Tensor / pipeline parallelism.** The current wrapper requires PP=1 and
   TP=1. The 12B single-device target does not require TP; per-layer geometry
   and norms are nevertheless config-driven so TP can be added without changing
   checkpoint naming.
3. **Projection fusions.** vLLM/SGLang may fuse QKV or gate/up projections.
   InfiniLM keeps HF-named separate linears so the released checkpoint maps
   one-to-one; no private fused operator is introduced.

## Checkpoint verification

The 677 tensor names, dtypes and shapes were verified directly against the
safetensors header of `google/gemma-4-12B-it`. A structural test
(`test/models/gemma4_unified/test_checkpoint_mapping.py`) replays all keys
through `_remap_gemma4_unified` and asserts that none are dropped or collided,
without needing the 24 GB weights or an accelerator.

## No CPU fallback

All tensor computation above is submitted through `infinilm::execution::submit`
to the accelerator selected by the Runtime. The only host-side operations are
config parsing, tokenizer / processor preprocessing, checkpoint key mapping,
and copying small `[start,end)` metadata tensors to host for bounds validation
(`memcpyD2H`), all of which the competition spec permits as control plane.

## Ascend 910B2 support

`gemma4_unified` runs on Ascend through a mix of native InfiniOps ACLNN
providers and Torch ATen slot-1 providers compiled with `WITH_TORCH=ON` (no
CPU fallback). The runtime operator profile is
`docs/infiniops_ops_ascend_gemma4.json`, which selects slot 1 for
`rms_norm`, `rotary_embedding`, and `scaled_dot_product_attention`.

| Area | Ascend behavior |
| --- | --- |
| Attention | `gemma4_unified_attention.cpp` sets `fuse_static_prefill=false` and `use_reference_sdpa=true` on Ascend, so prefill/decode use the common reference-SDPA path with explicit causal/sliding/visual additive masks. InfiniOps slot-1 `ScaledDotProductAttention` converts the additive `0`/`-inf` mask to the 4D boolean attend mask used by HF Transformers 5.x `sdpa_mask`, then calls ATen SDPA on NPU (`npu_fusion_attention_v3` / `aclnnFlashAttentionScore`) with the same KV-head expansion and `enable_gqa` semantics as HF. |
| Reference Torch providers | `RmsNorm` slot 1 reproduces HF `Gemma4UnifiedRMSNorm` stage-by-stage in FP32 (`float()` cast, `pow(2)`, `mean(-1)`, `+eps`, `pow(-0.5)`, `*weight.float()`, cast back) and copies into the output tensor. `RotaryEmbedding` slot 1 applies HF's staged model-dtype rounding (`cos`/`sin` cast to model dtype, each product rounded before add/sub). `scaled_dot_product_attention`, `rms_norm`, and `rotary_embedding` slot 1 are all built with Torch support. |
| Stream synchronization | Unpatched torch_npu 2.10.0 lacks `c10_npu::getStreamFromExternal`; CMake falls back to a compile-time synchronized stream guard that waits on InfiniRT's ACL stream before an ATen provider call and drains Torch's current NPU stream after it, keeping InfiniRT and ATen tensors coherent. |
| Missing native ops | Added Ascend ACLNN providers for `Div` (tensor + scalar, with rounding mode), `Gelu` (`tanh` approximation), `LayerNorm`, and `Tanh`; scalar `Mul`/`Div` are used by the staged logit softcap `Div -> Tanh -> Mul`. |
| In-place / aliasing safety | `Add`, `Mul`, `Softmax`, `Tanh`, `Gelu`, `Div` and `LayerNorm` stage inputs into the workspace pool via ACLNN `aclnnInplaceCopy` when input/output storage aliases, avoiding CANN aliasing corruption. |
| Batched GEMM | 3D `Gemm` with batch=1 (full-attention layers use `num_kv_heads=1`) dispatches to `aclnnBaddbmm`; only 2D GEMMs use `aclnnAddmm`. |
| RoPE tables | The expanded `[max_seq_len, head_dim]` cos/sin device tables are cached per source `cos_sin_cache` pointer/shape/dtype and shared across operator cache entries (q/k, sliding/full, every sequence length), preventing HBM exhaustion under multi-request runs. Allocation/copy failures raise instead of silently continuing. |
| CUDA 12.8 build | NVIDIA `Mul` provider includes `caster.cuh` directly; this fixes the standalone header build used by the A100 CUDA 12.8 toolchain and does not change CUDA behavior. |
| Environment & media | New Ascend 910B2 container: openEuler 24.03 aarch64, CANN 9.0.0, Python 3.11.15, `torch 2.10.0+cpu` + `torch_npu 2.10.0`, Transformers 5.14.1. Model `model.safetensors` sha256 `5a84cb313260ac447237b890387116dfa8682e49a6b44bc585ae8353abbff18d`; config sha256 `478c46e8d2c52d5c2d85bf67e3b3e8c90e7c9d91086cee27e3c267907e936bd9`; image sha256 `54c02a526f46f1548775a770dac59ec19e0ede487ca738bcb23cd2b45b6b31fa`; audio `edge_cornucopia.wav` sha256 `4c345ed1d24cee386f8442e92258164a8bab4db3e4440cd4bf823549ee004e97`. Reference: same-platform NPU HF Transformers 5.14.1 default SDPA (`resolved_attn_implementation: top=sdpa, text=sdpa`). |
| Evidence | Ascend 910B2 self-built local 22-case run vs same-platform NPU HF SDPA reference: **22/22 exact** (text **20/20**, image **1/1**, audio **1/1**; `max_new_tokens=128`, greedy; **not the organizer's official fixed set**). The earlier 19/22 run compared against the A100 reference and had three text near-ties (cases 13/15/16). Trace audit over text/image/audio (2 generated tokens each): **9,099 traced op calls, all `ascend`, 0 `cpu`** (forward calls 2,882 / 2,944 / 2,885 plus 388 initialization calls). A100 CUDA self-built local 22-case run: 22/22 (text 20/20, image 1/1, audio 1/1) in both Eager and CUDA Graph; trace audit: 7779 calls Eager / 5765 calls Graph, all `nvidia`, 0 `cpu`. |

## Mars C550 (HPCC 3.8.2.5 / Mars X203) support and performance

The Moark C550 container exposes a **Mars X203** accelerator (64 GiB HBM,
`htcore1002`, HPCC 3.8.2.5 SDK under `/opt/hpcc`) on aarch64 Kylin V11. In
InfiniRT/InfiniOps/InfiniLM this backend is registered as `Device::Type::kMars`
(`"mars"`), alongside `kMetax` (`"metax"`). The operator profile is
`docs/infiniops_ops_mars_gemma4.json`.

| Area | Mars C550 behavior |
| --- | --- |
| Device registration | Registered `kMars` / `"mars"` across C++ runtime bindings, `RoPE` packed cache, `RMSNorm`, `base_config.py`, `model_runner.py`, and `xmake.lua` (matching upstream InfiniLM PR #659). |
| Native Mars ops | Added Mars wrappers for `Argmax`, `LayerNorm`, `Tril`, `Triu`, scalar `Mul`, and staged BF16 `RotaryEmbedding` (slot 2). Fixed `Div` base header so deprecated 2-arg overloads forward to the 3/4-arg overloads (making generated Torch slot-8 `Div` concrete). |
| RoPE slot-2 ODR fix | Moved native staged-rounding `RotaryEmbedding` from slot 1 to **slot 2** across Mars, MetaX, and NVIDIA, avoiding an ODR/symbol collision with `src/torch/ops/rotary_embedding/rotary_embedding.cc`'s explicit slot-1 instantiation (`WITH_TORCH=1`), and fused Q+K RoPE into a single kernel launch per layer. |
| Softmax FP32 accuracy & zero-H2D fast path | Fixed `SoftmaxInfinilmKernel` to hold `exp(x - max)` in FP32 registers (`dim_size <= 4 * block_size`) before dividing by `sum_value` and casting to BF16 (eliminating intermediate BF16 double-rounding), and bypassed host-to-device metadata copies in `CudaSoftmax` for contiguous last-dimension tensors. |
| Mars SDPA numerical alignment | Mars PyTorch routes BF16/FP16 `F.scaled_dot_product_attention` with `head_dim <= 256` through `flash_attn_2_cuda.mha_fwd`; InfiniOps `ScaledDotProductAttention` now calls `mha_fwd` directly on Mars for the same flash-eligible inputs (preserving mask/scale/causal semantics), while `head_dim > 256` layers keep ATen math SDPA. This removes the per-layer divergence that previously limited the self-built local 22-case run to 19/22. CMake locates `flash_attn_2_cuda` via `importlib`, links it with RPATH, and links `Python::Python`; `python/infinilm/__init__.py` imports `torch` before the extension to avoid an exit-time SIGABRT double free when the flash-attn DSO loads first. |
| Mars RMSNorm reduction order | `rms_norm/kernel.cuh` reproduces PyTorch HPCC `ReduceContinuousKernel` launch geometry and vectorized `__fadd_rn` reduction order for `dim > 128 && dim % 4 == 0`, making RMSNorm output bit-exact to PyTorch (prompt prefill through all 48 layers, final norm and logits has `neq=0` vs HF). |
| Single-token decode & prefill fast paths | The non-bit-exact native GQA decode path (`Gemm(Q,K^T) -> Softmax -> Gemm(P,V)`) was removed so decode uses the same flash/math SDPA numerics as HF. For `batch=1, seq=1` GQA decode, `static_attn.cpp` skips KV-head expansion copies via SDPA `enable_gqa`. Prefill keeps exact SDPA with `hcMemcpy2DAsync` KV expansion, and `Gemma4UnifiedDecoderLayer` reuses intermediate buffers in-place for `Add`/`Gelu`/`Mul`. |
| Correctness & trace audit | 12B `model.safetensors` loads cleanly (677 remapped keys). Self-built local 22-case greedy vs HF Transformers 5.20.2 (`torch 2.10.0+mars3.8.2.2`, `torchaudio`, `max_new_tokens=128`; **not the organizer's official fixed set**): **22/22 exact** (text **20/20**, image **1/1**, audio **1/1**). Trace audit across text/image/audio (2 generated tokens each): **7,631 traced op calls — `mars=7631`, `cpu=0`** (zero operator-level CPU fallback; per case 2522 / 2584 / 2525). |
| §15.2 3-modality performance (1 warmup + 3 measured, median, `ignore_eos=True`) | Exact 22/22 path, relative to the 2026-12-16 baseline: **text 2013→128**: 14.73 → **22.88 tok/s** (5.594 s, 1.55x); **image+text→128** (278→128): 17.10 → **23.83 tok/s** (5.372 s, 1.39x); **audio+text→128** (223→128): 15.35 → **23.11 tok/s** (5.538 s, 1.51x); **3-modality average**: 15.73 → **23.27 tok/s (1.48x)**. The earlier 37.14 tok/s Opt3 result used the non-exact native GQA decode path and was superseded. Peak VRAM measured for the same configuration: **30,200 MiB** (29.5 GiB / 63.6 GiB). |
| Model & regression tests | Full `pytest test/models/gemma4_unified/ -v` on C550 with real 12B model + image + audio: **15 passed, 0 skipped** (latest clean-build run). InfiniLM runtime/service/scripts suite on C550: **304/305 passed** (sole fail is CPU `cast` pruned in the minimal Gemma4 operator profile). |

## NVIDIA CUDA (A100-PCIE-40GB) support and optimization

`gemma4_unified` runs on NVIDIA CUDA (`Device::Type::kNvidia`, `"cuda"`) with
native InfiniOps CUDA kernels, Ampere Tensor Core GQA FlashDecoding, and full
CUDA Graph capture (`enable_graph=True`). The operator profile is
`docs/infiniops_ops_cuda_gemma4.json`.

| Area | NVIDIA A100 behavior |
| --- | --- |
| cuBLAS GEMM & workspace | `NvidiaGemmHandle` allocates a persistent 32 MiB device workspace with `CUBLAS_DEFAULT_MATH` (`cublas.h` sets `capture_safe() = true`), sustaining **1,174 GB/s** (75.5% of A100-PCIE-40GB HBM roofline) across all 337 decoder GEMMs with bit-for-bit parity against PyTorch `F.linear`. |
| Bit-exact BF16 RMSNorm | Custom `Bf16RmsNorm` (`nvidia/ops/rms_norm/kernel.h`, `uint2` register-cached loads + explicit `__fmul_rn`/`__fadd_rn` tree reduction) matches PyTorch RMSNorm with `0` diffs across all hidden/head dimensions (`256/512/3840`) and supports CUDA Graph capture. |
| Ampere Tensor Core Split-K GQA Decode | New native `FlashAttnWithKvcache` impl 2 (`nvidia/ops/flash_attn_with_kvcache/gqa_decode.{h,cu}`) uses `mma.sync.aligned.m16n8k16` with templated `kQTile` (`2` for sliding, `8` for full), 32-row streaming `V` staging (`ld.global.cs.v4.u32`), and single-split Tile-128 base-2 softmax + `MemoryEfficientAttentionNormalize` epilogue for `active_len <= 512` (**0 / 6,096 layer diffs** across all 128 audio decode steps against PyTorch `fmha_cutlassF_bf16_aligned_32x128_gmem_sm80`), switching cleanly to 32-token Split-K across all 108 SMs for `active_len > 512`. `static_attn.cpp` routes NVIDIA single-token decode to this path with zero-copy `query->squeeze(2)->contiguous(runtime)` (eliminating 48 `Copy` kernels/token). |
| Native capture-safe elementwise ops | Added native CUDA `Div` (scalar) and `Tanh` operators and `uint4` (`vec8` BF16) fast paths for `Add`, `Mul` (including broadcast device scalar), `Gelu("tanh")`, `Copy`, `Div`, and `Tanh`, all `capture_safe() = true` and bit-exact to PyTorch (`0 / 262,144` step-1 logit diffs). Combined with fused slot-2 Q+K `RotaryEmbedding` and per-layer `head_dim` support in `static_batching_compiler.cpp`, CUDA Graph capture covers the entire decode step. |
| RoPE frequency table bit-exactness | `csrc/utils/sleef_powf.hpp` provides a scalar `powf_u10` matching PyTorch CPU vectorized pow (SLEEF `powf_u10`), used by `rope.cpp` for base `inv_freq` generation. This resolves the 1-ULP difference at `full_attention_inv_freq[29]` / `sliding_inv_freq[111]` from glibc `powf`; full and sliding tables match PyTorch bit-for-bit. |
| Correctness & trace audit | Self-built local 22-case greedy vs HF Transformers 5.14.1 (`torch 2.8.0+cu128`, `a100_ref.jsonl`): **22/22 exact** in **both** Eager (`enable_graph=False`) and CUDA Graph (`enable_graph=True`) — **text 20/20**, **image 1/1**, **audio 1/1**. Trace audit over text/image/audio (2 generated tokens each): Eager **7,779 traced op calls (`nvidia=7779`, `cpu=0`)**, CUDA Graph **5,765 calls (`nvidia=5765`, `cpu=0`)** (zero operator-level CPU fallback). |
| A100-PCIE-40GB performance (`google/gemma-4-12B-it`) | Text 2048→128 (median of 3): baseline Eager **29.84 tok/s** warmed → current commit Eager **38.22 tok/s** warmed / **CUDA Graph 40.84 tok/s warmed** (3.134 s, **+36.9%**). Fresh runs: **37.36 tok/s** CUDA Graph (**+36.8%**). 3-modality fresh E2E (`max_cache_len=2560`, `ignore_eos=True`, CUDA Graph): text 2048→128 **36.88 tok/s**, image+text **30.52 tok/s**, audio+text **33.71 tok/s**. |

## Performance methodology and microbenchmarks

Guiding rule (from the local DiffusionGemma walkthrough): optimise **large-tensor
read/write passes** and **kernel-launch count**, not the milliseconds of an
isolated operator. At `V = 262144` a single bf16 logits tensor is ~512 KB per
row; one extra full pass is a real bandwidth cost. Always re-profile after
removing the largest bottleneck, and compare at a fixed decoder-call count.

Already applied:

* **Softcap in place.** The path reuses the `lm_head` output buffer and keeps
  HF's BF16 rounding stages through `Div` / `Tanh` / `Mul` with scalar
  arguments, with no logits-sized temporaries. It runs for greedy and sampled
  modes alike, so BF16 ties resolve exactly as in HF.
  `test/models/gemma4_unified/test_softcap_math.py` checks the staged BF16
  arithmetic against HF without hardware.
* **MetaX prefill attention.** On the MetaX stack the 256-dim sliding layers
  use the vendor `libmcFlashAttn` `mha_fwd` kernel for uncached prefill, while
  decode and 512-dim full layers use math SDPA, matching HF's SDPA dispatch on
  the same stack.
* **Per-layer KV geometry.** Sliding layers use `8 × 256`, full layers
  `1 × 512`; the cache is allocated per layer rather than with one global
  `head_dim`, avoiding per-layer reshape/copy work.

Microbenchmarks to run on the C500/C550 container (hardware not yet available):

| Bench | Shape / config | Measure | Goal |
| --- | --- | --- | --- |
| softcap in-place vs out-of-place | `[1, 262144]` bf16 | latency + allocator peak | 3 passes, 0 logits-sized temporaries |
| sliding vs full attention layer | same token budget, `8×256` vs `1×512` | per-layer latency | confirm k_eq_v full layer is not slower |
| KV cache allocator | 48 layers, mixed geometry | allocation time + memory | no cross-layer reshape/copy |
| greedy vs sampled end-to-end | fixed 16 decoder calls | tok/s | quantify softcap cost on sampling only |

A host-proxy microbenchmark (`test/bench/bench_gemma4_unified_softcap.py`,
torch bf16 on a local CUDA GPU, `V = 262144`, **not** a MetaX measurement)
already ran with the earlier sigmoid-based approximation: an in-place path adds
**zero** logits-sized temporaries (peak 0.5 MB, just the `lm_head` output)
versus 1 MB for vLLM's `div_.tanh_().mul_` and 1.5 MB for the naive
out-of-place form. The shipped path now uses the three native staged ops
(`Div` / `Tanh` / `Mul`); its pass-count/allocation cost should be re-measured
on MetaX with `INFINILM_TRACE_CALLS=1`.

Report both sides with identical decoder-call counts; do not compare a path
that skips layers against one that runs them.

## MetaX C500 reference implementations (downloaded locally)

Cloned for reference under `c500-refs/vllm-metax` and `c500-refs/sglang`
(not part of the InfiniLM change set). They are hardware plugins rather than a
full vendored upstream, so no `gemma4` model file ships in them; the relevant
parts are the MetaX attention backend and the logits/softcap kernels.

### Softcap: one fused pass is the industry pattern

* `sglang/.../srt/layers/logits_processor.py::fused_softcap_kernel` — in-place,
  one Triton program per chunk, `tanh(z) = (e^{2z}−1)/(e^{2z}+1)`, fp32 math.
* `sglang/.../srt/layers/elementwise.py::fused_softcap_kernel` — the same
  formula, autotuned over `BLOCK_SIZE` / `num_warps`.
* `vllm/v1/attention/ops/triton_attention_helpers.py::apply_softcap` uses the
  numerically safer `x·(1 − 2/(e^{2y}+1))` form to avoid `inf/inf` poisoning.
* `vllm-metax/vllm_metax/v1/attention/backends/triton_attn.py` passes
  `softcap=self.logits_soft_cap` straight into `unified_attention`, i.e. the
  cap is fused into the attention kernel where an attention softcap exists;
  the final-logit cap still goes through the logits processor.

The benchmark above now includes `sglang_fused_triton`: **9.65 us / 0.5 MB**,
versus **17.92 us / 0.5 MB** for the shipped four-pass device-op sequence (and
15.05 us / 1 MB for vLLM-style). The ~1.9x gap is the cost of not having a
fused `tanh`/`softcap` primitive in the C500 InfiniOps profile (`Mul`,
`Sigmoid`, `Add` only). A single custom InfiniOps softcap kernel would close
it; it is deferred because it needs the MACA toolchain and hardware to write
and validate safely.

A greedy-only skip was considered and rejected: `rank_worker.cpp` builds
`model_args` before sampling params are evaluated, and the fast path is a
captured CUDA graph, so a per-call `apply_softcap` flag cannot change a baked
graph without a second graph variant.

### Gemma4 blockwise-bidirectional image mask (static path implemented)

`vllm-metax/vllm_metax/v1/attention/backends/triton_attn.py` forwards
`mm_prefix_range` and `mm_prefix_clamp_sliding_window` into
`unified_attention`; `vllm/.../triton_attention_helpers.py` defines the exact
mask (`compute_kv_seq_mask`, `compute_tile_loop_bounds`):

```
base     = causal(key <= query) AND sliding_window(q - k < window)
mm_mask  = (q in [range_start, range_end]) AND (k in [range_start, range_end])
if clamp: mm_mask &= (q - k < window)     # Gemma4 sliding layers
mask     = base OR mm_mask
```

This is HF's `(causal OR blockwise) AND sliding_window` for image spans.
`Gemma4Attention` sets `mm_prefix_clamp_sliding_window=self.is_sliding`, so
the image block cannot exceed the 1024 window; full layers use the unclamped
form. InfiniLM's static reference-SDPA path now builds this explicit mask from
`forward_context.attn_metadata.bidirectional_visual_ranges` (image spans
supplied by the model wrapper) and invalidates the mask inside each span; it
currently supports uncached single prefill and leaves the paged/flash backends
to be wired. The sliding-window clamp is not yet applied to the image block.
No operator-level CPU fallback is involved.

## CUDA optional bonus validation

For a single large ModelScope checkpoint file, `ms download` defaults to one
range stream. The installed SDK supports up to 16 parallel range streams; use
this when fetching the 23.9 GB safetensors checkpoint:

```bash
MODELSCOPE_DOWNLOAD_PARALLELS=16 \
MODELSCOPE_PARALLEL_DOWNLOAD_THRESHOLD_MB=500 \
ms download --model google/gemma-4-12B-it --local_dir /models/gemma-4-12B-it
```

The model implementation uses the selected InfiniCore provider and has no
Gemma-specific CUDA fork. Build the pinned InfiniRT and InfiniOps stack with
`WITH_NVIDIA=ON` and `WITH_CPU=ON` to support the runtime and CPU checkpoint
preparation, install InfiniLM against that prefix, and run:

```bash
export INFINI_ROOT=/path/to/infini-cuda-prefix
export CUDA_HOME=/usr/local/cuda
export LD_LIBRARY_PATH="$INFINI_ROOT/lib:$INFINI_ROOT/lib64:${LD_LIBRARY_PATH:-}"
xmake f -y -m release --cxx11-abi=1 --gemma4-cuda-bonus=y
xmake build -j8 _infinilm
xmake install infinilm_runtime
xmake install _infinilm

GEMMA4_UNIFIED_MODEL=/models/gemma-4-12B-it \
GEMMA4_UNIFIED_IMAGE=/data/gemma4_test.png \
GEMMA4_UNIFIED_AUDIO=/data/gemma4_test.wav \
CUDA_VISIBLE_DEVICES=0 \
python test/bench/bench_gemma4_unified_cuda_bonus.py
```

The `gemma4-cuda-bonus` xmake profile includes the shared runtime and Gemma 4
model sources, avoiding unrelated platform-specific model operators in this
CUDA target. The default profile still builds the full model registry.

The runner asks Transformers and InfiniLM for greedy completions on the same
20 text prompts, one image, and one audio clip, then compares the decoded
outputs exactly. It loads the reference and candidate models sequentially to
fit a 12B model on a 32 GiB GPU. The InfiniLM run explicitly selects
`device="cuda"`, which maps to InfiniCore's `nvidia` device registry; tensor
work is dispatched through the NVIDIA runtime and operator provider. The runner
uses the static KV cache expected by Gemma4's default attention backend, capped
at 2048 tokens for the short benchmark prompts on the 32 GiB GPU used here.
Processor work and small media-span bounds checks remain on the host as
permitted control-plane work. If the candidate run needs a retry, pass
`--reference-results <previous-results.jsonl>` to reuse the saved Transformers
outputs. Pass the released text inputs with `--prompts` (one JSON string per
line), and the fixed media and questions with `--image`, `--audio`,
`--image-prompt` and `--audio-prompt`. Set `--max-cache-len` large enough for
the longest encoded prompt plus the generation budget.

On NVIDIA, the default Gemma 4 static prefill uses the unfused CUDA attention
path. It reduces greedy output mismatches on the repository's BF16 comparison.
The model config option `fuse_static_prefill` enables the fused prefill where
supported. Both settings use the existing static cache decode path, and the
image spans use the local bidirectional mask in either setting.

This Gemma 4 implementation uses one GPU (TP=1). To audit operator placement,
run the same command with `INFINI_OPS_TRACE_CALLS=1` and capture stderr. Check
the `device_type` of every operator entry between each pair of
`GEMMA4_FORWARD_BEGIN` and `GEMMA4_FORWARD_END` markers. Checkpoint loading
precedes those markers.
