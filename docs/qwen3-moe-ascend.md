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
