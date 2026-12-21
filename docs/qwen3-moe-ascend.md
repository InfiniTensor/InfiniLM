# Qwen3 MoE on Ascend 910C

## Expert sharding

For BF16 Qwen3-235B-A22B-Instruct-2507 use a single node with eight logical
devices, TP size 8 and EP group size 8. Set these variables before loading
the checkpoint and capturing graphs.

```sh
export INFINILM_QWEN3_MOE_PARALLEL_IO=1
export INFINILM_EXACT_KV_CACHE=1
export INFINILM_MAX_MODEL_LEN=8192
export INFINILM_ASCEND_EXPERT_SHARDS=4
export INFINILM_ASCEND_LOCAL_MOE=all
export INFINILM_ASCEND_QK_DECODE=1
export HCCL_OP_EXPANSION_MODE=AIV
```

Set `parallel_io` in the model configuration or use the environment
override above to shard the vocabulary projection and input embeddings.
The default without either setting is replicated I/O. Enable parallel I/O
for the eight-rank 235B deployment to fit the memory budget. A matching
grouped EP provider selects the routing path at construction time.

With four shards, ranks 0–3 own experts 0–63 and ranks 4–7 own experts
64–127. Each rank owns 384 of the 1536 intermediate channels. The gate
and up projections split along output channels and the down projection
splits along input channels. Every rank routes the same tokens using
the expert interval selected at load time. A single all-reduce combines
the partial down projections and the routed experts for each MoE layer.
BF16 reduction order changes can affect greedy token selection.

The default shard count is 1. Supported counts are 1, 2, 4 and 8 and must
divide both the EP group size and the FFN intermediate size. Counts above
1 use local routing for prefill and decode. With one shard, local routing
can be enabled for up to 16 tokens with INFINILM_ASCEND_LOCAL_MOE=1 or for
all batch sizes with INFINILM_ASCEND_LOCAL_MOE=all. Prefill activation
buffers scale with the token budget times the number of selected experts.

## Measuring 235B throughput

Launch the server with paged flash attention, graph capture, 128-token blocks,
a context limit of 8192, greedy sampling and prefix caching disabled.
Set INFINILM_GRAPH_MAX_BLOCKS_PER_REQUEST to cover the maximum combined
prompt and output length. Size the KV pool for all admitted sequences.

| Concurrent clients | Input and output tokens each | Active limit | KV blocks | Graph width in blocks | Prefill token budget |
| --- | --- | --- | --- | --- | --- |
| 16 | 128 | 16 | 256 | 2 | 2048 |
| 4 or 16 | 1024 | 16 | 320 | 16 | 2048 |
| 4 or 16 | 4096 | 8 | 516 | 64 | 1024 |

For mixed workloads choose a width covering the longest request.
At 16 concurrent long requests the second wave waits for KV capacity.
Include this time in end-to-end throughput and inspect time to first
token separately. Verify exact prompt and completion lengths from streamed
usage. Divide total generated tokens by the interval between the first
client submission and the last completed response. Use the same warmup,
requests and device set for each engine.

## Qwen3-30B-A3B-Instruct-2507 BF16

On four logical devices, use TP4 and EP4. Keep the parallel I/O, exact KV
allocation, local routing, fused QK decode, model length and HCCL settings
above. Override the expert shard count before loading. Each pair of ranks
then shares 64 experts, with 384 intermediate channels per rank.

```sh
export INFINILM_ASCEND_EXPERT_SHARDS=2
export INFINILM_GRAPH_BATCH_SIZES=1,2,3,4,6,8,10,12,14,15,16
export INFINILM_MAX_NUM_BATCHED_TOKENS=4096
export INFINILM_PREFILL_COALESCE_MS=25
export INFINILM_GRAPH_MAX_BLOCKS_PER_REQUEST=64
```

Use `--tp=4 --ep=4 --enable-paged-attn --attn=flash-attn --enable-graph
--pre-transpose --block-size=128 --max-batch-size=16 --num-blocks=1088
--chunked-prefill-size=1024 --max-cache-len=8192 --max-new-tokens=4096`.
Use greedy sampling and disable prefix caching for fixed-length comparisons.

Size the captured graph for the largest combined prompt and generation
length served by that deployment. For up to 2048 total tokens, set
`INFINILM_GRAPH_MAX_BLOCKS_PER_REQUEST=16` and `--num-blocks=320`.
This reduces masked attention work over unused pages. Keep the 64-block
profile when requests may exceed 2048 tokens. Both profiles allow 16
active requests. Restart the service when changing the profile.

For contiguous BF16 expert banks, `--pre-transpose` requests packing only
when the backend registers both the layout conversion and the grouped
matrix multiplication provider and returns a compatible storage shape.
Without this flag, the original expert layout is retained. The 235B
four-shard configuration keeps its existing transposed down projection.

## Build and verification

Build the pinned InfiniRT and InfiniCCL first. Use the same installation
prefix for all three libraries and the wheel. See
[the native contracts and tests](../third_party/InfiniCore/submodules/InfiniOps/docs/ascend-moe.md)
for the CANN environment and build commands. Select
`scripts/configs/ops_ascend_qwen3_moe_bf16.json` in InfiniOps and set
`-DINFINI_ASCEND_BUILD_QK_DECODE=ON` for fused decode. The bundled kernel
is compiled into the existing AscendC archive. A standalone archive from
the previous kernel ABI must be rebuilt.

The Qwen3 attention layer submits split, RMS normalization and RoPE to
InfiniOps. It uses the same attention and output projection layers as the
unfused path. Only BF16, full NeoX rotation, a packed table, 8/1/1 local
heads of width 128, int64 positions and up to 16 tokens select this fusion.
The paged graph compiler checks incremental attention registration, KV
precision, block size and sliding-window settings. The fixed-width mask
covers cache padding during decode. Prefill can run eagerly. A profile
omitting the EP operators still allows the ordinary non-EP model to build.

Run `xmake build test_qwen3_moe_ascend_layout` followed by
`xmake run test_qwen3_moe_ascend_layout` to check placement and malformed
rank, expert and shard configurations. Validate real requests separately
after graph capture. Inspect the execution report during decode and compare
tokenized prompts, returned lengths and wall time through the last stream
event. Keep model loading, warmup and natural-stop quality probes outside
timed rounds. The 8192-token service limit above is a deployment setting.
The checkpoint retains its original positional configuration.

## Dynamic W8A8 on Ascend

Use a sharded, unquantized Qwen3 MoE BF16 checkpoint as input. The
converter creates a separate directory and requires torch and safetensors.
Each worker keeps its current output shard in memory. Reduce the worker
count on machines with less host memory.

```sh
python scripts/quantize_qwen3_moe_w8a8.py "$BF16_MODEL" "$W8A8_MODEL" --workers 8 --keep-last-layers 4
```

For Qwen3-235B-A22B-Instruct-2507 this converts the attention Q/K/V/O
and the 128 experts' gate/up/down projections in layers 0–89 to signed
INT8. Layers 90–93 retain BF16 because quantizing the final layers
introduced unrelated words in English generation tests. The converter
writes one exact whole-layer pattern per excluded layer in the
compressed-tensors ignore list. The loader recognizes this format only
for layer exclusions. Omitting the option converts all 94 layers.
Check the generated language before deploying a different split.

Weights use symmetric per-output-channel scaling. Each scale is rounded
to BF16 before quantization and stored in an FP32 column. Activations use
dynamic per-token INT8. The router, embeddings, output head, normalization
and KV cache retain BF16. The converter does not require calibration data.

Build with InfiniOps profile
`scripts/configs/ops_ascend_qwen3_moe_w8a8.json` for both checkpoints.
Use the same TP8 and EP8 settings as above and change the model path.
The quantization configuration selects compressed-tensors W8A8.
For packed expert weights, this backend requires widths aligned to 32.
If tile alignment fails, the loader keeps ND subject to provider support.
Q/K/V scales follow head partitioning, including replicated KV heads.
Gate/up scales split with their output rows, and each channel shard gets
the complete down-projection scale vector. The checkpoint stores ordinary 2D
tensors. After sharding, the default expert matmul uses contiguous ND
weights in [expert, K, N] order without a packing copy.

Pass `--pre-transpose` to opt in to packing. Like the common linear layers
used by FM9G, the expert layer receives this flag during recursive weight
finalization. InfiniOps supplies the storage shape and packs each INT8
expert bank before graph capture. Unsupported layouts keep ND. The
Ascend provider uses FRACTAL_NZ and scratch space for one bank. The flag also reaches the common linear layers,
which use their own packing rules. The expert packing choice is independent
of device type. Running this W8A8 model currently requires the Ascend EP
operators. The option does not enable those operators on other backends.

The activation scale for the down projection is computed after SwiGLU.
The BF16 path keeps its original weight layout and grouped matmul.

With the public C++ test bridge built as in the InfiniOps Ascend guide,
run `python tests/ascend/check_w8a8.py` from InfiniOps. This checks both
default and explicit slot 0 dispatch, including empty expert groups and
graph replay with changed activations. Measure both models with the same
workload and inspect natural-stop outputs separately from throughput.

## Deployment controls

`INFINILM_EXACT_KV_CACHE=1` keeps the persistent KV allocation out of
rounded scratch size classes. `INFINILM_MAX_MODEL_LEN` bounds the Qwen3
MoE rotary cache within the configured serving capacity. Set both before
constructing the engine. The masked decode plan additionally requires the
registered incremental attention operator. Providers determine whether
cache writes prefer dense rows. Captured HCCL all-gather still requires
the HCCL device and AIV expansion mode. Other communication paths retain
their previous graph safety checks.
