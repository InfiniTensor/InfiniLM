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
| packed_int4 | I8 expert storage with half-width rows and row-vector scales | [Native packed TP8 runner](iluvatar-v4.md) |
| block_fp8 | E4M3 experts with 128 by 128 scale blocks | InfiniOps scripts/configs/ops_deepseek_v4_block_fp8.json |
| full_int8 | Per-channel INT8 experts and quantized wo_a | examples/cambricon_v4.py |
| channel_int8 | Per-channel INT8 experts and BF16 wo_a | examples/hygon_v4 and InfiniOps scripts/configs/infiniops_ops_hygon_deepseek_v4.json |
| dynamic_offset | Dynamic INT8 with separate scales and offsets | InfiniOps scripts/configs/ops_ascend_deepseek_v4_w8a8.json |
| dspark | Three draft layers with INT8 or INT32-packed INT4 experts | [DSpark TP8 runner](mars-v4-flash.md) |

The SDK, device runtime, collectives and kernel libraries still have to match
the hardware. The packed INT4 and per-channel INT8 profiles share the native NextN implementation. The DSpark runner uses its own equal-length
queue. Their serving limits are documented separately.

Use the standard `xmake.lua` for every layout. For a provisioned Python
environment, set `PYBIND11_INCLUDE` and `PYTHON_INCLUDE_DIR` to the
matching header directories. Keep the selected `INFINILM_V4_PROFILE`
consistent when configuring, building and running. The Ascend selection
includes declarations for the other models built by the shared extension.

```bash
xmake f -y -m release
xmake build _infinilm
xmake install infinilm_runtime
xmake install _infinilm
```

For Hygon TP8, use `scripts/configs/infiniops_ops_hygon_deepseek_v4.json`
from InfiniOps to build the SDK. The launcher environment and engine factory
are in `examples/hygon_v4/`. Source `deployment.bash` and put that directory
on `PYTHONPATH` before importing `engine`.

## Native decoder

All six checkpoint profiles use
`csrc/models/deepseek_v4/deepseek_v4_decoder.hpp`. The stack passes each
layer's hidden states to the next. Within a layer the attention and MoE
branches each prepare mHC coefficients, compute, then apply the post step.
The post callback may fuse a collective without materializing its result.
The output-free NextN cache repair intentionally stops after the cache write.

DSpark prepares per-layer attention weights when loading the shard. The C++
model owns a session per rank for prefill, graph capture, draft verification
and row compaction. Both expert formats use the same session. The Python
runner prepares weights and schedules requests.

Hardware tests must also exercise graph replay, the cache and draft acceptance.

## Validation

Run `python3 -m pytest --noconftest test/runtime/test_deepseek_v4_profile.py`
without accelerator dependencies. For hardware comparisons use identical
checkpoints, parallelism, prompts, sampling and output lengths for both
engines. With graphs enabled, run MTP off and on separately for 4 requests
of 1024 and 4096 tokens and 16 requests of 128, 1024 and 4096 tokens. Input
and output lengths are equal in each case. Count completed output tokens
over wall time including prefill. Check completion counts, text quality and
actual speculative activity separately from throughput.
