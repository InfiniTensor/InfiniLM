# Qwen3 MoE on Ascend 910C

## Expert sharding

For BF16 Qwen3-235B-A22B-Instruct-2507 use a single node with eight logical
devices, TP size 8 and EP group size 8. Set these variables before loading
the checkpoint and capturing graphs.

```sh
export INFINILM_ASCEND_EXPERT_SHARDS=4
export INFINILM_ASCEND_LOCAL_MOE=all
export INFINILM_ASCEND_QK_DECODE=1
export HCCL_OP_EXPANSION_MODE=AIV
```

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

## Measuring throughput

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
