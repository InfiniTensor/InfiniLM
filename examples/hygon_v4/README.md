# Hygon graph inference on gfx936

## Build the pinned stack

Use the component revisions in `third_party/InfiniCore`. Build InfiniRT and
InfiniCCL into a common prefix before configuring InfiniOps. For the optional
TP8 peer path, configure InfiniCCL with `hipcc`, `-DWITH_HYGON=ON`,
`-DWITH_NCCL=ON` and `-DHYGON_ARCH=gfx936`.

For a build that supports both DeepSeek V4 W8A8 and the multimodel graph
examples, select the combined operator profile from the repository root.

```bash
ops="$PWD/third_party/InfiniCore/submodules/InfiniOps"
profile="$ops/scripts/configs/ops_hygon_infinilm_multimodel.json"
```

Set `-DINFINI_OPS_OPS="$profile"` when configuring InfiniOps with the Hygon,
CPU, Torch and linked backends. Initialize the pinned `third_party/flashmla_hygon`
and its `csrc/hytlass` submodule in InfiniOps. The combined profile includes
the PA28 paged FlashAttention and Mamba scan implementations. Build the
`infiniops` target and install into the same prefix. Set both `INFINI_ROOT` and
`INFINI_RT_ROOT` to that prefix when building InfiniLM. Match the C++ ABI to
the Torch installation.

## Service profiles

- DeepSeek V4 Channel INT8 on TP8 can use `source examples/hygon_v4/graph_16x128.bash`
  in a dedicated service shell. This profile targets Graph without MTP and
  enables ordered TP8. Only use it for non-overlapping operations on each
  communicator. The short prefill path requires 16 fresh 128-token requests.
  The shared expert storage fix also works with the standard transport.
- Qwen3 MoE uses segmented decode graphs with a host call for dynamic expert
  routing. FM9G on Qwen2 uses TP barriers during graph creation. For the 80B
  checkpoint, the validated setup used `ROCBLAS_DEVICE_MEMORY_SIZE=67108864`,
  TP4, a single request and 12 cache blocks of 512 tokens.
- Mamba and VideoNSA use per-worker decode graphs on Hygon TP1 and PP1 for
  batches up to 16. Select `--enable-graph --enable-paged-attn --attn flash-attn`.
  Mamba uses its recurrent state instead of attention. For VideoNSA text
  and images, set `INFINILM_VIDEONSA_IMAGE_FLASH=1` before starting the
  service. This selects dense paged attention with spatial RoPE for images.
  Video input is outside this path.
