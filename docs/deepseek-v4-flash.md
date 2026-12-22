# DeepSeek V4 Flash

Use the InfiniCore revision pinned in this checkout together with its pinned
InfiniOps, InfiniRT and InfiniCCL revisions. Build for the local SDK in a clean
build directory. One InfiniLM build accepts all supported DeepSeek V4
checkpoints when the installed SDK supplies their kernels. The native model
factory uses the model structure, expert packing and attention projection dtype.
Keep public_api_only entries in a pruned SDK for the shared C++ interfaces.

Pass the matching JSON path to InfiniOps via INFINI_OPS_OPS. Native slot 0
in the Hygon sparse MLA operators requires gfx936 or gfx938 and the pinned
FlashMLA-das sources. The Iluvatar INT8 GEMM, mHC, sparse MLA and expert
kernels use CoreX cuInfer. For Ascend, set INFINI_ASCEND_CUSTOM_OPAPI_ROOT
to the installed transformer vendor directory containing op_api/include
and op_api/lib/libcust_opapi.so. Select public_api_only for every operator
using a library when building a prefix without that library.

## Runtime selection

The server reads the checkpoint before importing scheduler classes. For Python
applications, bind the model directory before importing engine classes. Spawned
workers inherit the directory via the automatically populated
`INFINILM_CHECKPOINT_PATH`. Use a fresh process when switching schedulers.

~~~python
import infinilm

infinilm.configure_checkpoint(model_path)
from infinilm import LLM
~~~

Run python3 scripts/deepseek_v4_profile.py MODEL to inspect a checkpoint
without loading tensor data. The Python loader passes expert_weight_bits
and wo_a_weight_dtype to the C++ configuration for compressed tensors.
Direct JSON callers must supply those fields when the layout is ambiguous.

| Layout | Distinguishing weights | Runner or configuration |
| --- | --- | --- |
| packed_int4 | I8 expert storage with half-width rows and row-vector scales | [Native packed TP8 runner](iluvatar-v4.md) and InfiniOps scripts/configs/ops_iluvatar_deepseek_v4_w4a8.json |
| block_fp8 | E4M3 experts with 128 by 128 scale blocks | InfiniOps scripts/configs/ops_moore_deepseek_v4_block_fp8.json |
| full_int8 | Per-channel INT8 experts and quantized wo_a | examples/cambricon_v4.py and InfiniOps scripts/configs/ops_cambricon_deepseek_v4_w8a8.json |
| channel_int8 | Per-channel INT8 experts and BF16 wo_a | examples/hygon_v4 and InfiniOps scripts/configs/ops_hygon_deepseek_v4_w8a8.json |
| dynamic_offset | Dynamic INT8 with separate scales and offsets | InfiniOps scripts/configs/ops_ascend_deepseek_v4_w8a8.json |
| dspark | Three draft layers with INT8 or INT32-packed INT4 experts | [DSpark TP8 runner](mars-v4-flash.md) and InfiniOps scripts/configs/ops_mars_deepseek_v4_dspark.json |

The SDK, device runtime, collectives and kernel libraries still have to match
the hardware. The packed INT4 and per-channel INT8 profiles share the native NextN implementation. The DSpark runner uses its own equal-length
queue. Their serving limits are documented separately.

Use the standard `xmake.lua` for every layout. For a provisioned Python
environment, set `PYBIND11_INCLUDE` and `PYTHON_INCLUDE_DIR` to the
matching header directories. The Ascend selection
includes declarations for the other models built by the shared extension.

```bash
xmake f -y -m release
xmake build _infinilm
xmake install infinilm_runtime
xmake install _infinilm
```

For Hygon TP8, use `scripts/configs/ops_hygon_deepseek_v4_w8a8.json`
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

## Full INT8 graph serving

Start the standard `python/infinilm/server/inference_server.py` entry point.
For the full INT8 checkpoint, enable the paged graph runner with
`INFINILM_V4_SERVE=1`. This option controls scheduling after checkpoint
detection. Use deterministic sampling, private KV pages, no prefix caching,
no mixed batching and no KV connector. The runner requires device graph
replay for decode and reserves one padding page per row of the largest graph.

The TP8 configuration uses `INFINILM_GRAPH_BATCH_SIZES=1,2,4,8,16,32`,
`INFINILM_GRAPH_MAX_BLOCKS_PER_REQUEST=34` and
`INFINILM_MAX_NUM_BATCHED_TOKENS=8192`, with 576 pages of 256 tokens.
For one real MTP proposal set both `INFINILM_DSV4_MTP=1` and
`INFINILM_DSV4_SINGLE_DRAFT=1`. Unset both for target-only serving.
Use `--enable-paged-attn --attn paged-attn --enable-graph --disable-prefix-caching
--max-batch-size 32 --num-blocks 576 --block-size 256 --temperature 0 --top-k 1`.
