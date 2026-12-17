# DeepSeek V4 Flash

Use the InfiniCore revision pinned in this checkout together with its pinned
InfiniOps, InfiniRT and InfiniCCL revisions. Build for the local SDK in a clean
build directory. Native graphs are specialized at build time. Use a separate
build directory and installation for each layout. The two DSpark quantizations
share one build.

## Select a layout from the checkpoint

Run this in the InfiniLM checkout before configuring the native build and
before starting Python workers. MODEL is the directory containing config.json,
a safetensors index and the weight shards.

~~~bash
set -e
profile=$(python3 scripts/deepseek_v4_profile.py "$MODEL")
export INFINILM_V4_PROFILE="$profile"
~~~

Alternatively, prefix each build or launch command with the detector. For
example, in an environment configured with the matching InfiniCore installation:

~~~bash
python3 scripts/deepseek_v4_profile.py "$MODEL" --run xmake
python3 scripts/deepseek_v4_profile.py "$MODEL" --run python3 -c 'import infinilm'
~~~

The detector reads JSON and selected tensor headers without loading tensor
data or running checkpoint code. It checks the 43-layer, 4096-wide model,
draft layers and quantization metadata. Paths and device names do not select
the layout. A missing shard, unsupported packing or conflicting native
extension should be fixed before serving. Reconfigure and rebuild when
switching layouts. Leave INFINILM_V4_PROFILE unset for a standard build.

| Layout | Distinguishing weights | Runner or configuration |
| --- | --- | --- |
| packed_int4 | I8 expert storage with half-width rows and row-vector scales | [Standalone TP8 runner](iluvatar-v4.md) |
| block_fp8 | E4M3 experts with 128 by 128 scale blocks | InfiniOps scripts/configs/ops_deepseek_v4_block_fp8.json |
| full_int8 | Per-channel INT8 experts and quantized wo_a | examples/cambricon_v4.py |
| channel_int8 | Per-channel INT8 experts and BF16 wo_a | test/runtime/hygon/mtp |
| dynamic_offset | Dynamic INT8 with separate scales and offsets | InfiniOps scripts/configs/ops_ascend_deepseek_v4_w8a8.json |
| dspark | Three draft layers with INT8 or INT32-packed INT4 experts | [DSpark TP8 runner](mars-v4-flash.md) |

The SDK, device runtime, collectives and kernel libraries still have to match
the hardware. The standalone packed runner builds its own kernels and bypasses
the generic native extension. The DSpark runner uses its own equal-length
queue. Their serving limits are documented separately.

## Validation

Run `python3 -m pytest --noconftest test/runtime/test_deepseek_v4_profile.py`
without accelerator dependencies. For hardware comparisons use identical
checkpoints, parallelism, prompts, sampling and output lengths for both
engines. With graphs enabled, run MTP off and on separately for 4 requests
of 1024 and 4096 tokens and 16 requests of 128, 1024 and 4096 tokens. Input
and output lengths are equal in each case. Count completed output tokens
over wall time including prefill. Check completion counts, text quality and
actual speculative activity separately from throughput.
