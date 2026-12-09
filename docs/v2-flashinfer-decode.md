# V2 native FlashInfer decode (optional)

The default backend is unchanged. The optional provider replaces only the decode attention calculation in the V2 flash-attn path. KV append, prefill, mixed extend and the entire legacy engine are unchanged. There is no Python callback on a forward or graph replay.

## Build and enable

The first qualified artifact is the FlashInfer **0.7.1** SM80 CUDA-core paged decode module: BF16 Q/K/V/output, int32 page indices, equal QK/V head size 128, NHD layout and global attention. Build the module once using FlashInfer's normal offline JIT, on a machine with the matching compute capability, compiler and CUDA runtime. Its filename starts with `batch_decode_with_kv_cache_dtype_q_bf16_dtype_kv_bf16`; use the variant without positional encoding, sliding window or logits cap. This integration is not a general ABI promise for other releases.

In the FlashInfer build environment (TVM FFI 0.1.11):

```bash
export CUDA_HOME=/usr/local/cuda INFINI_ROOT=$HOME/.infini
bash "$OPS/providers/flashinfer/build_provider.sh" "$JIT_MODULE" "$DEST"
```

Then rebuild/install InfiniLM's `_native_v2` using that Infini root. If adding the optional header to an existing build, force a rebuild of the device-resource-cache translation unit. The build still works without the header; requesting the provider then gives an error. At runtime:

```bash
export INFINILM_V2_FLASHINFER_PROVIDER="$DEST/libinfini_flashinfer_decode.so"
export INFINILM_V2_FLASHINFER_MODULE=$(find "$DEST" -maxdepth 1 -name 'batch_decode*.so' -print -quit)
# Optional: one line per retired slot with plan count, uploads and device bytes.
export INFINIOPS_FLASHINFER_STATS=1
python -m infinilm.v2.server.inference_server --model-path "$MODEL" --attention-backend flash-attn --enable-graph
```

Unset the two paths for the original V2 FA path. Use the qualified artifact and matching libcudart/TVM FFI; the adapter links a packaged copy of TVM FFI, not PyTorch. Refuse incompatible profiles instead of interpreting FP16 or another head dimension as BF16/D128. TP ranks have independent resources. Multi-GPU performance and non-SM80 modules require separate qualification.

## Ownership and invalidation

- A rank thread owns the module and its slots. A slot is keyed by row count, page size, table capacity and graph/eager mode. One slot supports one homogeneous attention group. It retains checked host planner inputs, device plan workspace, and metadata buffers; CUDA graph addresses stay stable.
- Before a decode forward or replay, read the scheduler's CPU snapshot. Check page IDs against physical pool capacity. Update last-page lengths once. Compare physical page IDs and page offsets by value, not by tensor pointer or shape.
- New page IDs without a change in per-row page counts require an upload, **not** a new plan. Changed offsets require one new plan shared by the layers. The adapter checks that its captured launch description is unchanged before replay. Never replan or allocate inside graph capture.
- Two pinned upload slots protect staging memory while a previous upload is in flight. Planner scratch is separately fenced on a replan. Launches use the rank's own stream. There is no per-layer host synchronize.
- The first implementation still compacts and checks the CPU page map once per step. Metadata change flags from the scheduler and cross-bucket scratch sharing are possible follow-ups, not assumed invariants.

For a numerical regression independent of token trajectories, compile the provider's `test_decode.cpp` against `libinfini_flashinfer_decode` and libcudart. It checks same-size row replacement and ragged page-count changes on an already captured graph against known page values.
