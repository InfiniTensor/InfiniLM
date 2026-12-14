# Native serving V2 architecture

## Build the optional V2 scheduler

V2 is **off by default**. A standard build compiles the shared runtime and
legacy `_infinilm` extension without compiling V2 sources or registering V2
test targets. Keep the default on platforms that do not yet support V2.

With the installed Infini stack and environment from the [build guide](../README.md),
append `--use-scheduler-v2=y` to your normal Xmake configuration. For example,
using a stack built with libstdc++ ABI 1:

```bash
xmake f -y -m release --cxx11-abi=1 --use-scheduler-v2=y
python -m pip install -e . --no-build-isolation
python test/native/v2/binding_isolation.py
```

This adds `infinilm.v2._native_v2` and the `test_v2_prefill_budget` target.
The legacy server still uses the original engine. Launch the V2 server explicitly
with `python -m infinilm.v2.server.inference_server --model-path MODEL`.

Xmake remembers configuration options. To switch an enabled checkout back to
legacy only, use the same ABI and explicitly disable V2, then reinstall:

```bash
xmake f -y -m release --cxx11-abi=1 --use-scheduler-v2=n
python -m pip install -e . --no-build-isolation
python test/native/v2/binding_isolation.py --legacy-only
```

### CUDA graphs for chunked prefill and mixed batches

Use `--enable-graph --piecewise-cuda-graph-tokens` to capture the configured
chunk size (capped by the step token budget). Optionally supply exact **packed
query-token counts**, for example `--piecewise-cuda-graph-tokens 16 256`.
This is opt-in; it does not change scheduler capacity, force batch padding,
or require a FlashInfer installation.

- Full decode graphs use exact row counts. An exact full extend shape, when
  configured with the developer override `INFINILM_V2_GRAPH_SHAPES`, takes
  precedence. For example, `2:2,1:256` includes a full single-row chunk:
  live positions, KV slots, offsets and page mappings are uploaded on replay.
- A piecewise plan is keyed by tokens, not by request count or the split
  between decode and prefill. KV append, projections, MLPs and norms run in
  device graph segments. Between them, paged varlen attention reads the live
  cumulative lengths, maxima and page table on the same worker stream.
  The final hidden-state gather and vocabulary projection use live request
  rows. No logits for unused prompt positions are materialized.
- Piecewise replay uses exact token counts only. An unmatched batch or a table wider than the
  captured arena runs eager. Tables cover at least 16 pages per row (or the
  whole pool if smaller), or the number of pages needed by the capture chunk
  if larger. Sampling and completion are outside the model graph.
- Check `piecewise_prefill_steps` and `piecewise_mixed_steps` in engine stats.
  `graph_extend_steps` includes both full and piecewise extend replays.
  This does not implement PD transport or automatically enable full prefill
  on a disaggregated worker.

For opt-in **padded full prefill** on NVIDIA FlashAttention:
```bash
--enable-graph --prefill-cuda-graph-backend full --prefill-cuda-graph-tokens 16 64 256
```
Each bucket captures the entire dense transformer body, attention included, once at
startup, largest prefill bucket first. A single capture accepts different live row
counts and query splits. Without explicit sizes, the full policy uses 16, 64,
256, ... below the configured chunk/token ceiling and includes the ceiling itself.
Replay chooses the smallest bucket with enough tokens, rows and page-table width.
One dummy row absorbs excess query tokens; unused rows have zero length. Dummy
KV slots are -1 and their page tables refer to one extra private zero page per
layer, not part of the scheduler's pool. Last-token projection and sampling use
only live requests outside the graph. Pure decode is unchanged. A coverage miss
runs eager; `padded_prefill_steps` and `padded_mixed_steps` count actual hits.
Rounding changes GEMM dimensions: BF16 logits are not guaranteed bit-identical to
unpadded eager. There is no guarantee that rounding saves time for a given workload.

Run `bash test/native/v2/run_packed_graph_probe.sh --model /path/to/Qwen3-0.6B`
in the built NVIDIA environment for the exact piecewise oracle; append `--full`
to also exercise token padding, comparing logits and complete KV pools with a
physically shape-matched eager reference.

Status: eager single-stage text path implemented under `csrc/v2`; the
legacy server is unchanged. Start V2 with
`python -m infinilm.v2.server.inference_server --model-path MODEL`.
New tests live in `test/native/v2`.
`eager_parity.py --model MODEL` checks real-weight greedy parity and cache pressure.
The eager scheduler protects active references and retracts/replays from token history.
Execution tickets and reusable device buffers are implemented for the supported
eager path. Cache groups beyond paged KV, hierarchical cache, and graph/parallel
extensions below describe the target design.

## Server arguments

```bash
python -m infinilm.v2.server.inference_server --model-path /models/Qwen3-8B \
  --tp-size 1 --max-running-requests 32 --page-size 256 --max-total-tokens 32768
```

The server listens on **127.0.0.1:30000** by default. Pass `--host 0.0.0.0` to
expose it to other machines. The legacy server and its defaults are unchanged.

Streaming chat responses decode generated IDs incrementally, with one decoder
per request and one full-text check at completion. Empty text updates are not
sent; usage still counts every generated token. ByteLevel and the Llama
Replace/ByteFallback/Fuse/Strip decoder are supported with tokenizer whitespace
cleanup disabled. Llama raw byte runs are emitted at the next text boundary
or at finish because a later invalid byte can revise the entire run. Unsupported
decoder configurations are rejected for streaming before admission; non-streaming
responses still use the tokenizer's usual one-shot decode.

| V2 launch flag | Default | Meaning |
| --- | --- | --- |
| `--model-path`, `--device`, `--tp-size` | required, `cuda`, 1 | Local checkpoint, accelerator, intra-node tensor parallel size. |
| `--load-format auto\|dummy` | `auto` | Load the checkpoint or skip weights for compute-only tests. Dummy outputs are not meaningful. |
| `--attention-backend` | `flash-attn` | V2 paged backend names: `flash-attn`, `paged-attn`, `default`. |
| `--page-size`, `--max-total-tokens` | 256 tokens/page, 128 pages | KV capacity rounds down to full pages. Alternatively set `--num-blocks`; cannot set both capacities. |
| `--max-running-requests` | auto | Dense scheduler request slots, independent of graph coverage. For usable KV capacity T (after page rounding) and model context length L, auto uses `min(T // 2, clamp(T * 512 // L, 2048, 4096))`. An explicit cap uses `min(T // 2, cap)`. Actual concurrency can be lower under KV pressure. This does not resize the KV pool. |
| `--schedule-policy`, `--disable-radix-cache` | `fcfs`, cache enabled | Choose `fcfs` or `lpm`; disabling the cache turns off prefix reuse. |
| `--mem-fraction-static` | unset (fixed pool) | Opt in to post-load KV sizing. Each rank charges the bootstrap pool, subtracts `(1 - fraction) * initial_free_bytes` from free memory after weight loading, and rounds down to physical pages. All ranks use the minimum usable count, capped by `--max-total-tokens` or `--num-blocks`. Requires real weights. Reserve space for graph pools, activations, communication and temporary workspaces; this is not a worst-case memory guarantee. |
| `--max-prefill-tokens` | 16384 | Prefill admission budget. Pure decode is not limited by this flag. In mixed batches each scheduled decode row uses one token of the budget. |
| `--chunked-prefill-size` | 8192 | Per-request chunk limit (fixed A100-80GB reference default, not hardware auto-tuned). `-1` disables chunking; `0` is a legacy alias. |
| `--enable-graph`, `--disable-cuda-graph` | eager | Capture V2 full forward graphs after real weight loading. Supports NVIDIA TP1 and single-node tensor-parallel dense Qwen2 with execution tickets. |
| `--sampling-defaults model\|openai` | `model` | For supported fields, read the checkpoint's generation defaults, or use temperature 1, top_p 1 and top_k -1 (unrestricted). |

With radix disabled, admission budgets KV growth through the last forwarded token of each `ignore_eos` request. This is a logical reservation; pages are allocated on demand. Short runs can admit more requests than long ones. Elastic requests and shared radix prefixes retain the retraction path. Check `capacity_deferrals` and `preemptions` in health statistics.

For example, `--max-total-tokens 131072 --mem-fraction-static 0.85` requests at most 131072 tokens while reserving 15% of initial free memory. The default ceiling without an explicit capacity is still 128 pages. Sizing runs before graph capture, after all ranks have processed their weights. The startup log shows each rank's physical budget and the final shared capacity. To verify fixed and elastic admission with a 64-page ceiling, run `python test/native/v2/pressure_token_oracle.py --model MODEL --mem-fraction-static 0.85 --graph --results /tmp/kv-pressure.json`.

Previous V2 flag spellings remain aliases, including `--model`, `--tp`,
`--block-size`, `--max-batch-size`, `--max-num-batched-tokens`,
`--disable-prefix-caching`, `--attn`, and `--skip-load`.

### Hygon Qwen3 MoE

For tensor-sharded BF16 Qwen3 MoE, build InfiniOps with
`-DWITH_HYGON_TRITON_MOE=ON` for the grouped prefill kernels. Use V2 with
`--device hygon --tp-size 8 --attention-backend flash-attn --page-size 64`.
EP and PP are not supported on this path. The optional
`--moe-align-block-size {16,32,64}` sets the expert routing tile, **not**
the KV page size. Start with 64 for large prefill batches on gfx936 with
the Triton provider. Without an override the model setting or 16 is used.

`--enable-graph` covers sparse decode only. InfiniOps limits capture to
`min(65535, 4 * num_experts) / num_experts_per_tok` whole rows (64 rows
for 128 experts and top-8 routing). This further limits the graph coverage
below, not request admission. Larger batches, prefill and mixed batches
run eagerly. Do not enable prefill graph buckets for this model.

### CUDA graph coverage

With graphs enabled, V2 by default captures **every exact decode row count** from
`min(cuda_graph_max_bs_decode, max_running_requests, usable_pages)` down to 1 during startup, following
SGLang's no-padding policy. A server with capacity for 32 requests covers BS32
through BS1 without a shape list. Smaller batches are not padded because
changing physical batch size changed greedy output in a real-weight regression.
No dummy rows write into KV or advance RNG at replay. Prefill and mixed batches
remain eager by default; this policy is for ordinary one-token decode.

V2 uses the [upstream SGLang decode flag names](https://docs.sglang.io/docs/advanced_features/server_arguments).
Use `--cuda-graph-max-bs-decode` in place of the old V2 spelling `--cuda-graph-max-bs`.
Omit both decode options to use the total GPU memory heuristic, or pass
a positive integer. For TP < 4 / TP >= 4 the caps are: <20 GiB: 8/8;
20 to <35: 48/160; 35 to <60: 32/160; 60 to <160: 256/512; >=160: 512/512.
With unequal GPUs the lowest rank cap wins. This is capture coverage, not an
admission limit: a larger legal decode batch runs eager without being split.

- `--enable-graph --cuda-graph-max-bs-decode 12` captures all eligible sizes from 12 down to 1.
- `--enable-graph --cuda-graph-bs-decode 1 8 12` replaces automatic coverage with
  exactly 12, 8 and 1. BS9 runs eager, not padded to 12. Duplicate sizes are
  ignored. Each size must fit the scheduler, available KV pages and any explicit
  decode maximum. This list cannot be combined with `INFINILM_V2_GRAPH_SHAPES`.
  Prefill and mixed graph settings are independent.

For experiments, `INFINILM_V2_GRAPH_SHAPES=4:4,1:16,2:16` selects physical
`rows:query_tokens` descriptors instead. It covers decode batches of four, a
single 16-token chunk, and two rows with 16 aggregate tokens (including mixed
decode/prefill). To also cover decode batches of one and two, add `1:1,2:2`.
Both full paths require the live page table to fit the
captured width (at most 16 pages per row). Misses are eager, not new captures.
Piecewise attention, speculative graphs, and pipeline-parallel capture are not enabled.
For tensor-parallel Qwen2, all rank workers capture the same ordered shapes.
Startup barriers separate eager warmup, capture and first replay so NCCL
collectives match on every rank. There is no additional host barrier on replay:
all ranks select from the same batch metadata. Sampling and the sampled-ID
broadcast remain outside the forward graph.

Each rank captures on its own worker after weights are finalized, with the
actual KV backing and protected warmup slots. Replay uploads live metadata once
and relays sampled IDs on device; completion and cancellation use normal V2
tickets. Only all-device plans qualify. See `graph_decode_steps` and
`graph_extend_steps` in `/health` for scheduler rounds that actually replayed.
The latter includes mixed batches and is classified by scheduler purpose, not
by the particular kernel used for a one-token chunk.

Startup logs report cumulative free-device-memory deltas, including warmup.
`INFINILM_V2_GRAPH_BUDGET_MIB` (optional; unset means no explicit budget) rejects startup when the observed
increment exceeds budget **after a descriptor**. It is not a ceiling on transient
peak allocation, nor a measure of host memory. Keep other processes off the GPU
when comparing these numbers. More capture shapes can increase retained memory.

For example, with an 8192-token budget and 16 decode rows, 8176 tokens
remain for prefill. With chunking enabled, prefill fits that remainder.
With chunking disabled and some budget left, the **first prefill** can run
its entire uncached suffix, even a 12K-token suffix in this example. A
subsequent unchunked prompt that meets or exceeds the remaining budget
waits intact. If decode alone spends the budget, no prefill is added.
KV capacity and `--max-running-requests` still apply.

**Sampling and EOS are per request.** The checkpoint defines EOS token IDs.
By default a request stops on EOS or its length limit. On
`POST /v1/chat/completions`, for example, send
`{"messages":[{"role":"user","content":"Hello"}],"temperature":0,"max_completion_tokens":64,"ignore_eos":true}`
for greedy generation of exactly 64 tokens. Other requests in the same batch
can sample and stop on EOS normally. Send `ignore_eos` and `top_k` via
`extra_body` when using the OpenAI Python client.

For temperature, top_p and top_k, precedence is **request > explicit V2
launcher override > selected defaults**. An explicit request `ignore_eos:false`
also overrides launcher `--ignore-eos`. The V2 output fallback is
`--max-new-tokens` (256); request `max_completion_tokens` takes precedence
over `max_tokens`. This is not a claim of support for arbitrary SGLang stop
strings, stop token lists, penalties, or sampling extensions.

If the installed InfiniOps build has no `TopKTopPSamplingFromLogits`
provider for the device, V2 logs a startup warning and uses greedy decoding
when no sampling values are specified. Explicit non-greedy sampling
settings return HTTP 400 before admission; they do not stop the scheduler.

## Goals and boundaries

- Own admission, cache residency, scheduling, execution, and completion in a
  native event loop. Python is the tokenizer/API boundary, not a per-step
  scheduling dependency.
- Preserve continuous batching, mixed prefill/decode, prefix reuse, preemption,
  and cancellation without blocking the engine on the HTTP client.
- Represent cache locality and distributed topology explicitly, even before
  HiCache and CP have implementations.
- Keep a single process-local cache authority. CPU scheduler structures and
  accelerator tensors are two views of that authority, not competing allocators.
- Make execution asynchronous through tickets/events; no device-to-host token
  copy or stream synchronization may be implicit in `schedule()`.

## Source layout

Use namespace `infinilm::v2` throughout. The requested files have these roles:

| Path under `csrc/v2/` | Owner and responsibility |
| --- | --- |
| `scheduler/request_state.hpp` | Stable request ID, status, prompt/output, computed/committed lengths, sampling, cache handles, deadlines. |
| `scheduler/schedule_batch.hpp` | Immutable per-step plan: request IDs, token ranges, cache reservations, mode, and output mapping. No runtime tensors. |
| `scheduler/scheduler.hpp/.cpp` | Admission, policy, budget, preemption, cache transactions, result reconciliation. |
| `scheduler/event_loop.hpp/.cpp` | Serialized scheduling authority, inbound commands, completion events, execution tickets, shutdown. |
| `scheduler/prefill_batch_builder.hpp` | Chunk selection, prefix-hit continuation, mixed-batch admission. |
| `scheduler/running_batch.hpp` | Persistent request row/slot mapping and incremental decode updates. |
| `scheduler/prefix_cache.hpp` | Page-aligned radix prefix index, locks, eviction metadata, cache identity. |
| `scheduler/block_allocator.hpp` | Per-group physical block ownership, refcounts, reservation/commit/rollback. |
| `scheduler/completion_queue.hpp` | Bounded, ordered output and cancellation delivery. |
| `scheduler/scheduler_metrics.hpp` | Queue, token, cache-hit, preemption, graph, and phase timings. |
| `engine/execution_ticket.hpp` | Step ID, input-buffer lease, device completion event, output lease, cache write fence. |
| `engine/batch_input_builder.hpp` | Materialize a `ScheduleBatch` into pinned/device-resident executor buffers. |
| `engine/infer_engine.cpp` | Model execution, graph dispatch, sampling, and ticket completion. Paired header required. |
| `pybind11/scheduler_engine.hpp` | V2-only Python API: load, submit, abort, poll, stats, close. |

The native module `infinilm.v2._native_v2` has its own entry point in
`csrc/v2/pybind11/bindings.cc`. V2 owns the model engine and worker under
`csrc/v2/engine/{model_engine,rank_worker}.{hpp,cpp}`; ticket changes belong
there, never in the legacy engine or its bindings. Both engines still use the
same runtime tensor and configuration types. Importing the legacy extension
does not register or load the V2 engine.

Additional modules should be explicit rather than hidden inside `scheduler.cpp`:
`cache/cache_manager.hpp`, `cache/cache_group.hpp`, `cache/cache_connector.hpp`,
`scheduler/schedule_policy.hpp`, `engine/graph_runner.hpp`, and
`distributed/topology.hpp`. `cache_connector` is a local-only stub initially.

## Data and lifetime contracts

`RequestState` owns logical token history, `num_computed_tokens`,
`num_committed_tokens`, and cache handles. Its status transitions are
`WAITING -> RUNNING -> {PREEMPTED, FINISHED, ABORTED}`; a partially prefetched
request remains schedulable. `ScheduleBatch` is a value plan for one step,
never a long-lived mutable request collection. `RunningBatch` owns stable row
slots across steps and applies only additions, removals, or changed lengths.
The `BatchInputBuilder` owns reusable, double-buffered CPU-pinned/device
arrays. An `ExecutionTicket` keeps its buffer lease alive until device work
and result handling finish. The next step may be prepared while a prior
ticket is in flight, but no buffer or cache block is recycled before its
write fence completes.

Keep the scheduler representation compact: token IDs, logical positions,
request/row IDs, block IDs, offsets, and sequence lengths are `int32` where
model limits fit. Accumulated counters and allocation sizes use `size_t` or
`uint64_t`. Use `int64` only for a kernel ABI that requires it or for a slot
address that can exceed `INT32_MAX`. Conversion belongs in the input builder,
not in request state. SGLang currently uses `int64` for many executor-side
token IDs, sequence lengths, and cache locations, but `int32` for selected
length/offset buffers; it is not a single-dtype precedent. Existing InfiniLM
model operators likewise require a mixture of `int32` and `int64`. V2 must
adapt or revise those ABIs deliberately, not assume one dtype everywhere.

The executor receives a mode-tagged `ExecutorBatch` (prefill, decode, or
hybrid) with dense token IDs, positions, per-request query and KV lengths,
request-row IDs, cache-group block tables, output slots, sampling rows, and
optional multimodal/recurrent descriptors. Shape, stride, dtype, valid count,
and padded count are explicit. Metadata buffers persist across steps;
`ScheduleBatch` contains only the changes needed to update them. Output is a
`StepResult` keyed by request ID/row generation, never by an assumed stable
vector index.

## KV ownership, prefix reuse, and future tiers

`CacheManager` coordinates one or more `CacheGroup`s. A group declares its
layers, block size, dtype/layout, sharing domain, and prefix-cache capability.
`BlockAllocator` owns physical GPU block IDs and refcounts. `PrefixCache` owns
token-prefix-to-block mappings and eviction order, but never allocates memory
independently. Request rows map logical pages to physical blocks. This split
supports nonuniform KV groups and recurrent-state pools without pretending
all layers share one page layout.

Radix keys include model/adapter identity, tokenizer/chat-template version,
tenant isolation salt, and multimodal content identity, in addition to token
IDs. Reuse only computed, committed, page-aligned prefixes. Lock matched
nodes before admission; reserve fresh blocks for the uncached suffix. Commit
new prefix nodes after the device write event, not when kernels are merely
launched. On finish/abort/preemption, transfer or release refs exactly once.
Eviction selects unlocked leaves; it cannot remove an in-flight block. Always
leave at least one token to execute when logits are required. The final
partial page is private until committed and may need copy-on-write.

For multi-turn reuse, V2 publishes full pages at final prefill and at normal
EOS or length completion. The latter indexes the committed prefix of prompt
plus reply, including pages spanning their boundary. It excludes the last
sampled output (no committed KV) and any discarded lookahead work. An abort
does not publish additional pages.

The cache connector exposes `lookup`, `reserve`, `commit`, `release`, and
`prefetch` with a residency/future result. V2 initially implements GPU L1
only. A later L2/L3 HiCache adapter can stage reads asynchronously without
changing the scheduler's logical-page contract. Cache hits in a remote tier
must not be counted as ready GPU hits before transfer completion.

## Scheduling policy and budgets

Separate **priority** from **batch composition**. A `SchedulePolicy` ranks
eligible waiting requests using FCFS initially, then longest-prefix-match
(LPM), shortest-prefill, or explicit priority with aging. It cannot bypass
hard memory or request limits. A `PrefillBatchBuilder` decides chunk sizes
under the prefill admission budget described above, per-request limits, and
graph bucket constraints. The scheduler decides decode-first versus
prefill-first versus fair mixing as a configurable admission strategy. Do not
conflate LPM ordering with prefill-first execution.

Each step is transactional: inspect/cache-match, choose chunks, reserve all
needed pages, build the plan, then accept the reservation on successful launch;
rollback on launch failure. Make the blocks prefix-cacheable only after the
execution ticket's device write fence completes. Decode must reserve its next
write slot before launch. Under memory
pressure, evict unlocked cached leaves, then preempt and later recompute a
request using a documented victim policy. Count prefix hits, recomputed
tokens, retractions, and waiting time separately. Chunk prefill advances
`num_computed_tokens` and can coexist with decode, including a partially
prefilled request already occupying a running slot.

## Graph execution and InfiniCore changes

Do not use the current operation-call trace as the only graph abstraction.
Introduce a native runtime graph API in InfiniCore with NVIDIA first:
capture begin/end, graph instantiate/update/replay, capture-safe allocator,
stable device buffers, explicit stream/event dependencies, and capture-mode
queries for operators. Keep operation tracing as a fallback for non-CUDA
backends. Every op used in a graph must declare whether host staging,
descriptor creation, allocation, or synchronization occurs during calculate.
Move such work to planning/capture preparation or add a device path.

`GraphRunner` owns captures keyed by mode, batch/total-token bucket, attention
backend, cache layout, dtype, and model/parallel topology. Decode, bounded
prefill, and supported hybrid shapes have separate eligibility checks.
Uncaptured shapes run eagerly. Captured outputs and inputs use stable buffers;
the input builder copies changed metadata into those buffers before replay,
with stream ordering and an `ExecutionTicket` holding leases. Padding rows
must point to safe, disjoint dummy cache slots and be masked from sampling.
Graph capture must not mutate a live request's KV state. The cache pool tensor
identity is fixed; block IDs may change per replay. For TP/EP, communication
and graph support are negotiated per collective/backend, not assumed from a
single-rank graph test.

## Parallel topology and event loop

Define `ParallelTopology` with TP, DP, EP, PP, and future CP axes, rank mapping,
cache-sharing domain, and collective groups. A DP router admits requests to
one scheduler/cache authority per DP replica. TP ranks execute one shared
plan in lockstep; EP ranks share the same token plan but route experts; PP
stages carry a step/ticket ID and credit-controlled activation buffers. CP
changes attention/cache-group layout rather than HTTP admission. The Python
API process does not own per-rank KV allocator state.

The event loop accepts submit/abort/control commands, advances ready tickets,
emits bounded completion events, then schedules the next batch. It can prepare
the next plan while GPU work is outstanding, but a dependent decode token is
not consumed until its prior result is ready. Keep independent request state
out of the model-owner thread's blocking forward path. Backpressure must
limit in-flight tickets and completion queue growth.

## Admission and recovery

The V2 HTTP server bounds outstanding requests, including clients still
uploading their bodies. The limit is the resolved running slots plus
`--max-queued-requests` (by default one extra slot per running slot). A full
server returns 429 before tokenization. `--max-request-bytes` limits individual
JSON bodies (default 8 MiB; 413 on overflow). A slow consumer with more than
`--max-buffered-events` pending events (default 1024) is aborted individually.

For a prompt of P tokens and a requested output of O tokens, admission requires
P + O <= model context and P + O - 1 <= usable KV token capacity. The last
sample is returned without another forward. This is a per-request feasibility
check, not a reservation of every requested token. Under contention the scheduler
can retract a request and recompute its KV; it does not offload pages to host.
Before allocating a dense model, each rank also rejects a KV pool that by itself
exceeds free device memory. This is not a bound on weights, graph or workspace
allocations, fragmentation, or other processes' subsequent allocations.

`--request-timeout` sets an optional wall-clock deadline in seconds (disabled
by default). It covers body upload, waiting and generation. A timeout before
response headers returns 504; a started stream emits an SSE error and `[DONE]`
when the connection is writable. Disconnection aborts queued or running work;
already-launched device work can finish before its pages become reusable.

Live regression drivers in `test/native/v2/`: `serving_pressure.py` checks
HTTP errors, cleanup and recovery, `pressure_token_oracle.py` compares raw
tokens under actual retraction, and `long_prefix_oracle.py` compares cold,
radix-hit and evicted states against optional external references.

## Delivery sequence and tests

### Implemented eager completion contract

V2 enables completion tickets for eager NVIDIA Qwen2, Qwen3 and Llama with paged
attention at TP1, and for dense Qwen2 with single-node TP. Each TP worker owns its ticket
buffers and stream event. Rank zero samples once and broadcasts the IDs using
the NCCL backend of InfiniCCL (`infinicclBcast` must be implemented). All ranks
reuse their local IDs on the next decode; only rank zero returns them to the host.
Completion waits for every rank before the batch can release its pages.
Set `INFINILM_V2_DISABLE_TICKETS=1` before engine construction to
explicitly compare the synchronous reference on these same supported configurations.
Unsupported model types, non-NVIDIA devices, other parallel configurations, graphs without execution tickets, or static attention
configurations raise a startup error; V2 does not silently use the reference path.
The rank worker is the only producer of GPU work. It gathers CPU metadata into
a pinned slot, uploads it once, relays matching rows from the last device ID
vector, and queues the result readback followed by an event on its own stream.
The two slots can be reused only after their host completions have drained.

The persistent completion thread selects the event's device, not a thread-local
model runtime. It waits on that event, commits sampled IDs, handles stop/abort,
and publishes streaming events. The scheduling thread can submit one decode
ahead if the batch has no waiting work, every row can continue regardless of
its sampled value, and every next position is already covered by a live page.
It joins the previous host completion before inspecting those requests again.
No other batch can allocate or reuse pages while that lookahead is outstanding.
Abort can therefore discard an already-submitted row without exposing a token
from it or letting another request overwrite its KV. EOS-dependent rows, new
admissions, page growth and retraction go through ordinary completed scheduling.

1. Split the prototype into these contracts without changing eager text
   behavior. Keep the old server default and V2 entry point separate. Test
   abort, EOS, exact lengths, mixed admission, and concurrent arrivals.
2. Add cache manager + radix prefix matching, refcount/eviction/preemption,
   and policy interface. Test shared prefixes, page boundaries, partial
   chunks, cancellation, eviction under load, and cross-tenant isolation.
3. Add chunked prefill and persistent batch/buffer updates. Verify numeric
   parity with a full-prefill reference and quantify H2D bytes/step.
4. Add explicit runtime graph primitives and mode-specific graph runners.
   Compare eager/graph output and cache state over dynamic batches and
   prefix hits; require no capture-time host interaction.
5. Extend topology one axis at a time: TP, DP router, EP, then PP/CP as
   model/backends permit. Test synchronization and cache ownership on each.

Performance gates use a fixed request trace and identical cache capacity,
batch/token budgets, weight loading, graph mode, and attention backend.
Record TTFT, TPOT, E2E, throughput, scheduler gap, GPU active time,
cache-hit rate, and H2D/D2H bytes. Do not claim graph or prefix wins from an
eager/no-prefix comparison; keep both baselines.
