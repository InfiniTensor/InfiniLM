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

### Choosing how ranks run

`--rank-executor thread` (default) runs an in-process worker thread per device.
`--rank-executor process` is an opt-in Linux backend for dense tensor parallelism
and Qwen3 MoE collective EP (`gather` or `sum-len`). Use the same flag on
every node. Keep the normal global `--tp-size`, `--ep-size`, and
`--attn-dp-size` values; the launcher creates only the local workers.
For example, on a machine with two available Hygon devices:

```bash
python -m infinilm.v2.server.inference_server --model-path /models/Qwen2.5-7B \
    --device hygon --attention-backend flash-attn --tp-size 2 \
    --rank-executor process --cuda-graph-backend-decode full \
    --cuda-graph-bs-decode 1 2 4 8 16 --max-running-requests 16 --max-total-tokens 16384
```

- The scheduler, request queues, admission and prefix cache stay in the node
  engine. Python spawns and supervises fresh interpreters; one per device
  independently reads the checkpoint and owns a C++ rank executor, KV storage,
  streams and graph plans. Budget extra host RAM and startup I/O per rank.
- Only step metadata and sampled IDs cross private Unix sockets. Submission
  and completion use different channels. Activations stay on the devices and
  collectives use InfiniCCL. The same replica plan includes idle participants.
  Process mode requires execution tickets. Sparse dispatch and its grouped
  runner are not supported. DP+EP graphs cover decode, not mixed/prefill.
- Rank loss is terminal for the group. Restart the service; no step is retried
  with a partially updated KV cache. Weight inspection and tensor-based loading
  on the parent are thread-only. To test startup, EOS, cancellation, replay
  and teardown, replace `-m infinilm.v2.server.inference_server` in the example
  with `test/native/v2/process_ranks.py`. Optionally add `--kill-rank` to
  terminate a test worker after the normal checks and verify failure propagation.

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
--enable-graph --cuda-graph-backend-prefill full --prefill-cuda-graph-tokens 16 64 256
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
| `--page-size`, `--max-total-tokens` | 64 tokens/page on Hygon, otherwise 256; 128 pages | KV capacity rounds down to full pages. Alternatively set `--num-blocks`; cannot set both capacities. |
| `--max-running-requests` | auto | Dense scheduler request slots, independent of graph coverage. For usable KV capacity T (after page rounding) and model context length L, auto uses `min(T // 2, clamp(T * 512 // L, 2048, 4096))`. An explicit value bypasses auto-sizing. Actual concurrency can be lower under KV pressure. This does not resize the KV pool. |
| `--schedule-policy`, `--disable-radix-cache` | `fcfs`, cache enabled | Choose `fcfs` or `lpm`; disabling the cache turns off prefix reuse. |
| `--mem-fraction-static` | unset (fixed pool) | Opt in to post-load KV sizing. Each rank charges the bootstrap pool, subtracts `(1 - fraction) * initial_free_bytes` from free memory after weight loading, and rounds down to physical pages. All ranks use the minimum usable count, capped by `--max-total-tokens` or `--num-blocks`. Requires real weights. Reserve space for graph pools, activations, communication and temporary workspaces; this is not a worst-case memory guarantee. |
| `--max-prefill-tokens` | 16384 unless tuned | Prefill admission budget. Pure decode is not limited by this flag. In mixed batches each scheduled decode row uses one token of the budget. |
| `--chunked-prefill-size` | 8192 unless tuned | Per-request chunk limit. `-1` disables chunking; `0` is a legacy alias. |
| `--enable-graph`, `--disable-cuda-graph` | eager | Capture V2 full forward graphs after real weight loading. Supports NVIDIA TP1 and single-node tensor-parallel dense Qwen2 with execution tickets. |
| `--sampling-defaults model\|openai` | `model` | For supported fields, read the checkpoint's generation defaults, or use temperature 1, top_p 1 and top_k -1 (unrestricted). |

With radix disabled, admission budgets KV growth through the last forwarded token of each `ignore_eos` request. This is a logical reservation; pages are allocated on demand. Short runs can admit more requests than long ones. Elastic requests and shared radix prefixes retain the retraction path. Check `capacity_deferrals` and `preemptions` in health statistics.

For example, `--max-total-tokens 131072 --mem-fraction-static 0.85` requests at most 131072 tokens while reserving 15% of initial free memory. The default ceiling without an explicit capacity is still 128 pages. Sizing runs before graph capture, after all ranks have processed their weights. The startup log shows each rank's physical budget and the final shared capacity. To verify fixed and elastic admission with a 64-page ceiling, run `python test/native/v2/pressure_token_oracle.py --model MODEL --mem-fraction-static 0.85 --graph --results /tmp/kv-pressure.json`.

Previous V2 flag spellings remain aliases, including `--model`, `--tp`,
`--block-size`, `--max-batch-size`, `--max-num-batched-tokens`,
`--disable-prefix-caching`, `--attn`, and `--skip-load`.

### Automatic serving policy

[V2 serving policy](../python/infinilm/v2/server/serving_policy.py) resolves omitted
options once, before capacity calculations and node registration. Precedence:
explicit CLI (including aliases and explicit disable flags), then matched model
and topology profile, platform defaults, generic defaults. The startup log
identifies the source of each selection. Validation runs separately: an
unsupported combination produces an error, never a hidden backend switch.
See the [two-node Hygon profile](v2-multinode-dp-ep.md#automatic-serving-defaults).

### Qwen3.5 text with recurrent state

On Hygon, build InfiniOps with causal convolution, fused GDN gating, chunk
and recurrent gated delta rule, MRoPE, and the ordinary dense attention
operators. Use TP1. Example with real weights:

```bash
python3 -m infinilm.v2.server.inference_server --model-path /models/Qwen3.5-0.8B \
    --device hygon --attention-backend flash-attn --num-blocks 64 \
    --max-running-requests 8 --chunked-prefill-size 512 --enable-graph
```

The model's recurrent pool has `max(2, num_blocks // 4)` rows. Row zero is
read-only. Each admitted request leases one other row across all its chunks
and decode steps. A new request always reads zero first, even when reusing a
row. The server caps concurrency to the writable rows and disables radix
reuse: a KV prefix alone cannot restore recurrent state. Use an explicit
KV budget, not `--mem-fraction-static`. Prefill and mixed batches are eager;
only exact-size decode graphs are supported. This path does not serve images.

Check greedy token IDs, chunk continuation, abort, and slot reuse:

```bash
python3 test/native/v2/hybrid_state.py --model /models/Qwen3.5-0.8B --output eager.json
python3 test/native/v2/hybrid_state.py --model /models/Qwen3.5-0.8B --graph --reference eager.json --output graph.json
```

### DeepSeek V4.1 Flash (experimental text serving)

The original 1214 checkpoint can be used **without creating new checkpoint
files**. Build V2 with the matching DeepSeek InfiniOps providers. The
text path loads all decoder blocks by default. For differential testing,
`--deepseek-num-layers N` selects the first N blocks with the original
embedding, norm and output head. Reduced output is not meaningful text.

For the full 1214 W4A8 checkpoint on eight 64 GiB Hygon devices, build
the Hygon channel quantization and sparse providers and set
`INFINI_HCU_QUANT_LIBRARY` and `INFINI_HCU_SPARSE_LIBRARY` to the resulting
libraries. Use the sparse provider with the reusable index workspace.

```bash
HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python3 -m infinilm.v2.server.inference_server \
  --model-path /models/DeepSeek-V4.1-Flash-1214-Channel-INT4-w4a8 --device hygon --tp-size 8 \
  --max-running-requests 32 --disable-radix-cache \
  --temperature 0 --port 32141
```

The Hygon policy defaults to CPU Engram and 512-token prefill chunks and
step budget. CPU placement registers about 189 GiB
of host RAM for the two tables and their scales combined. Reserve additional
RAM for loading and the OS. Each rank maps only its own shard. Hashing,
lookup, reduction and gating still run on the device. Only unreplicated
shards with all-reduce lookup are supported.

**Automatic sizing for DeepSeek.** With no explicit page budget, start
with enough shared pages for one model context (not one per slot). After
loading the checkpoint, use the limiting TP rank to fit physical KV,
paired pages, per-slot windows, a shared FP32 score slab, retained vendor
memory, and estimated scratch. Reserve extra space for runtime and
communication. An optional `--mem-fraction-static` bounds static occupancy
as a fraction of total device memory, in addition to this workspace check.
The log reports the effective context (prompt plus output) and warns when
it is lower than the model limit. Explicit `--context-length`, `--num-blocks`
or `--max-total-tokens` must fit or startup fails.

During admission the scheduler checks both packed KV growth and, for
LightOp, the rectangular gather: number of requests times the longest
remaining sequence horizon, rounded up to a multiple of four per row.
A request that fits alone can wait behind other requests. Inspect
`capacity_deferrals`, `workspace_deferrals`, `workspace_peak_cells` and
`workspace_max_cells` under `/health` stats. These are reservations, not
live device byte counts. External workspaces are estimated for the tested
provider, not enforced by a device allocator. Changing the vendor build,
running another workload on the cards or exhausting host RAM can still
cause allocation failures.

For **optional eager HCU prefill** build the matching InfiniOps
`providers/hygon_sparse` library and compile V2 against its headers. Set
`INFINI_HCU_SPARSE_LIBRARY` to its absolute path before starting the service.
Unset it for the native implementation. A configured library must load.
This is independent of the W4A8 quantization provider and uses the existing
TP layout. Batches with multiple input tokens for any request use sparse
FlashMLA (via the wheel's Python binding) and LightOp FP4 index scores.
Decode-only and graph execution stay native. Compact candidate scoring and
dense tiles exceeding the provider's scratch limit use native scoring.
LightOp accumulates in FP32; close top-k ties can differ from BF16 rounding.
The larger tiles reserve up to 128 MiB of gathered KV scratch per rank at
the 1214 dimensions, plus score and provider workspaces.

Reduced GPU-resident example:

```bash
HIP_VISIBLE_DEVICES=4,5,6,7 python3 -m infinilm.v2.server.inference_server \
  --model-path /models/DeepSeek-V4.1-Flash-1214 --device hygon --tp-size 4 \
  --deepseek-num-layers 5 --engram-config '{"placement":"gpu"}' --max-running-requests 3 --num-blocks 4 \
  --chunked-prefill-size 3 --max-prefill-tokens 8 --disable-radix-cache \
  --temperature 0 --port 32141
curl http://127.0.0.1:32141/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"prompt":"The capital of France is","max_tokens":9,"ignore_eos":true}'
```

Use a plain text prompt. The tested path uses eager threaded TP on one
Hygon node with a fixed page pool after startup.
For non-greedy requests or logprobs, install the optional Hygon sampler below. It uses native sparse attention, not FlashAttention. V2
leases a window slot for each active request (also its hash history and pair
carry), plus separate primary and completed-pair pages. All ranks complete
before the scheduler advances or releases a lease. Cross-request radix
reuse and speculative lookahead are disabled. Only complete prompt tails
and decode steps emit tokens.

For a differential test run `test/native/v2/dsv41_serving_reference.py emit`
on four devices, then `check` on one device in the same directory. Both
commands require `--model PATH --sglang TRUSTED_SOURCE_TREE --trust-source`.
Review the sources first: the reference executes selected checkpoint and
SGLang functions. The test observes raw token IDs at scheduler completion,
checks the HTTP app and recomputes logits on the exact served histories.

### Hygon Qwen3 MoE

For tensor-sharded BF16 Qwen3 MoE, build InfiniOps with
`-DWITH_HYGON_TRITON_MOE=ON` for the grouped prefill kernels. Use V2 with
`--device hygon --tp-size 8 --attention-backend flash-attn --page-size 64`.
This is the default when `--ep-size` is omitted. The optional
`--moe-align-block-size {16,32,64}` sets the expert routing tile, **not**
the KV page size. Start with 64 for large prefill batches on gfx936 with
the Triton provider. Without an override the model setting or 16 is used.

`--enable-graph` automatically budgets MoE decode workspaces for up to
`min(65535, 4 * num_experts) / num_experts_per_tok` whole rows (64 rows
for 128 experts and top-8 routing). This further limits the graph coverage
below, not request admission. Explicit decode sizes bypass this MoE budget.
V2 checks the actual graph after warmup instead of querying kernel support. See
[graph limits and EP groups](v2-multinode-dp-ep.md#hygon-expert-dispatch-and-graphs).
Prefill and mixed batches run eagerly for Qwen3 MoE.

### Backend names

Use [upstream SGLang names](https://docs.sglang.io/docs/advanced_features/server_arguments)
where the behavior matches. V2 implements a subset, not the vendor fork's whole CLI.

- `--attn-dp-size N` (also `--attention-data-parallel-size N`) divides the TP
  world into attention groups. V2 uses one
  scheduler, not independent model replicas. The earlier `--dp-size N
  --enable-dp-attention` remains valid; do not combine the two forms.
- `--moe-runner-backend auto` keeps the native runner. `deep_gemm` is the
  canonical spelling; the earlier `deepgemm` remains an alias. V2's
  `sparse` and `sparse-prefill` transports are not DeepEP.
- `--cuda-graph-backend-decode full|disabled` selects decode graphs or eager.
  V2 still defaults to eager. `--cuda-graph-backend-prefill full|disabled`
  selects padded full graphs or no prefill capture. V2 also supports its own
  `piecewise` mode, not SGLang's `breakable`. Prefill capture requires decode
  capture. Use token buckets for packed tokens, not row counts.
- `--enable-graph`, `--disable-cuda-graph` and the old prefill flag remain
  compatible. Attention choices `flash-attn` and `paged-attn` identify the
  actual V2 implementations; neither is an alias for FA3.

### Single-node DP attention and expert parallelism

For BF16 Qwen3 MoE on eight Hygon devices, run:

```bash
python3 -m infinilm.v2.server.inference_server \
    --model-path /models/Qwen3-30B-A3B --device hygon \
    --tp-size 8 --attn-dp-size 2 --ep-size 8 \
    --attention-backend flash-attn --page-size 64 --max-total-tokens 8192 \
    --max-running-requests 16 --chunked-prefill-size 256 --max-prefill-tokens 512 \
    --disable-cuda-graph --host 127.0.0.1 --port 18946
```

- `--tp-size` is the device world size. Attention TP is world size divided by
  DP size: ranks 0-3 and 4-7 process different requests. The scheduler assigns
  replicas round-robin on admission. KV pages and radix matches never migrate.
- `--ep-size` must equal the world size for EP, and divide the expert count.
  Each rank owns 16 complete experts in this example. Omit the attention DP flag to
  test EP with one attention group.
- The global scheduler allocates from a **single** logical page budget, not
  two independent pools. An idle replica has zero rows. It runs the expert
  layers in model order without attention, KV writes, logits or sampling.
- When all groups contribute equally many tokens and the activation length
  divides evenly among TP lanes, each lane contributes a disjoint slice to
  one world all-gather. Otherwise, broadcast only nonempty groups in replica
  order, without padding. Both paths sum expert outputs across the EP world.
  The coordinator waits for all group tickets before scheduling the next step.
  See [multi-node DP + EP](v2-multinode-dp-ep.md) for routing across hosts,
  graph limits, coordinated shutdown and multi-node failure semantics.

To check replica transitions, first run the example server without the DP and
EP flags and record a TP-only reference. Restart with the example flags and
then with `--attn-dp-size 8` for the second command. Use the same model, tokenizer,
attention backend and page size in all runs.

```bash
python3 test/native/v2/dp_ep_parity.py --model /models/Qwen3-30B-A3B --output /tmp/tp.json
python3 test/native/v2/dp_ep_parity.py --model /models/Qwen3-30B-A3B --reference /tmp/tp.json --output /tmp/dp.json
```

The probe compares greedy content, completion counts and finish reasons across
waves of 1, 4, 1, 8 and 1 requests. The four-request wave includes a prompt
longer than the example chunk size. This checks idle groups rejoining without
a dummy user request; it is not a logit comparison.

#### Selecting the expert transport

`--moe-a2a-backend none` (default) uses the dense exchange above. The optional
Hygon BF16 provider offers two alternatives:

- `sparse`: send a row once per distinct expert owner, including owner-local
  IDs and scores, then return weighted partial sums. Idle ranks can still
  receive and compute expert work. Empty receives skip the local MoE runner.
- `sparse-prefill`: use sparse routing for prefill and mixed batches, and
  dense exchange for pure decode. The coordinator tags the **global** batch
  before submission. Idle replicas and replicas with only decode rows never
  choose their collective sequence from local row counts.

Build the optional provider from the InfiniLM root after installing InfiniCCL
and V2. This example uses gfx936. Use the architecture of the target device
and the same RCCL library as InfiniCCL. The default path needs no provider.

```bash
export LD_LIBRARY_PATH="$INFINI_ROOT/lib:/opt/dtk/lib:$LD_LIBRARY_PATH"
/opt/dtk/bin/hipcc -std=c++17 -O3 --offload-arch=gfx936 \
    -shared -fPIC -I"$INFINI_ROOT/include" csrc/v2/engine/sparse/hygon.hip \
    -L"$INFINI_ROOT/lib" -linfiniccl -lrccl -o "$INFINI_ROOT/lib/libinfinilm_v2_sparse_hygon.so"
```

Add `--moe-a2a-backend sparse-prefill` to the example above. The provider
uses grouped point-to-point exchanges, not DeepEP. Counts and route bounds
are synchronized to the host once per layer; activations remain on device.
The all-sparse backend is eager-only. Hygon DP + EP decode graphs are
experimental with dense or split dispatch and a fixed KV capacity. Only
uniform physical decode waves replay global collectives. Multi-node EP can
pad short groups, including idle ones, to the same captured size. Replay
requires identical binaries and graph settings on all nodes.

For a device-side routing check and a full-weight lifecycle test (stop the
server first):

```bash
/opt/dtk/bin/hipcc -std=c++17 --offload-arch=gfx936 -Icsrc \
    test/native/v2/sparse_routes.hip -L"$INFINI_ROOT/lib" \
    -linfinilm_v2_sparse_hygon -o /tmp/v2-routes
/tmp/v2-routes
timeout -k 5s 135s python3 -u test/native/v2/dp_ep_lifecycle.py \
    --model /models/Qwen3-30B-A3B --device hygon --tp 8 --ep-size 8 --attn-dp-size 2 \
    --max-total-tokens 16384 --max-running-requests 16 --attention-backend flash-attn --page-size 64 --temperature 0 \
    --chunked-prefill-size 2048 --max-prefill-tokens 2048 --moe-a2a-backend sparse-prefill
```

The lifecycle probe checks in-flight and queued cancellation, subsequent
progress and page reclamation. Run fault injection only in a disposable
process. The test proxy `test/native/v2/ep_pack_fault.cc` injects a pack
failure before exchanging rows (use `--expect-failure` and set
`V2_TEST_REAL_PROVIDER` to the absolute provider path). The EP8-only
`ep_fault.cc` preload shim reports a collective failure after enqueue.
The expected result is process exit 86, not recovery or a retry.

#### Grouped BF16 experts on Hygon

On the qualified Hygon DTK 26.04.1 / gfx936 image, install the sparse provider
above and build the optional grouped provider. Use the DeepGEMM package from
the same image. This is a vendor code object, not the NVIDIA DeepGEMM API.

```bash
/opt/dtk/bin/hipcc -O3 -std=c++17 --offload-arch=gfx936 -shared -fPIC \
    csrc/v2/engine/sparse/grouped.hip \
    -o "$INFINI_ROOT/lib/libinfinilm_v2_grouped_hygon.so"
```

Add these flags to the eager DP+EP command:

```text
--moe-a2a-backend sparse-prefill --moe-runner-backend deep_gemm
```

The runner setting applies only to sparse exchanges. Pure decode in this
configuration still uses V2's native expert path. Use `--moe-runner-backend native` with the same transport for a control. The default engine
does not import DeepGEMM or open either provider. An explicit request for an
unavailable provider is an error, not a silent downgrade.

The Python import sets the vendor assembly path. The provider loads the
W16A16 BF16 contiguous **mode 1000** assembly in each worker's HIP context:
the vendor Python binding caches a process-wide function handle which was
unsafe with multiple devices in one process. V2 builds the two indirect
descriptors on the worker stream and uses the original BF16 expert weights.
The assembly ABI is vendor-specific. Requalify when changing DTK/DeepGEMM.
The reference image contains
`DeepGemm_W16A16_BF16_PERCHANNEL_ASM_TN_MT256X256X64_BF16.co`, SHA256
`1a93ae1148dbf7359f3b243893bced86f64a226748741b0a065d13029493e66c`.

No request count or context length selects this kernel. Per-expert counts
travel with the existing split exchange, including on idle ranks. Each
nonempty expert gets as many 256-row tiles as needed, empty experts get
none. Projection output widths H and 2*D must be 256-aligned and matrix
strides must fit the assembly's 32-bit fields. Scratch space follows routed
rows in the **current step**, not the entire context. Chunk prefill bounds
that step; routing skew and tile padding still affect peak memory. The
sparse exchange itself cannot replay; split dispatch uses dense exchange
for decode graphs.

For a single-device check in the image, use `python3 test/native/v2/grouped_bf16.py`
after setting the library path above.

### Multi-node DP attention + EP (experimental)

See [the V2 multi-node guide](v2-multinode-dp-ep.md) for the Qwen3 MoE
server commands. With `--nnodes`, the TP, attention-DP and EP sizes are
global. Each node runs an engine with its own scheduler and KV pool. The
public endpoint and placement coordinator run on node 0. This is an eager
path; no cross-node graph replay or pipeline stages are implied.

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

If neither `SampleFromLogits` nor `TopKTopPSamplingFromLogits` is
available for the device, V2 logs a startup warning and uses greedy decoding
when no sampling values are specified. Explicit non-greedy sampling
settings return HTTP 400 before admission; they do not stop the scheduler.

### Rollout sampling and output logprobs

Build InfiniOps with `WITH_TORCH=ON` and `WITH_HYGON=ON` or `WITH_NVIDIA=ON`.
Include `sample_from_logits` in selective operator builds. Install matching
headers and libraries before building V2. No separate sampler library is
required. V2 checks device dispatch for score support; the existing ID-only
sampling path remains available when the scored operator is absent.

```bash
# In the InfiniOps checkout with Python bindings (or use --devices nvidia)
python -m pytest -q tests/test_sample_from_logits.py --devices hygon
# Start V2 normally, then from InfiniLM:
python test/native/v2/sampling_http.py --base-url http://127.0.0.1:30000
```

Example SGLang-style `POST /v1/chat/completions` body:

```json
{
  "messages": [{"role": "user", "content": "Explain prefix caching."}],
  "max_tokens": 512, "temperature": 0.8, "top_k": 32, "top_p": 0.95,
  "seed": 42, "logprobs": true, "top_logprobs": 5,
  "return_token_ids": true, "return_meta_info": true,
  "return_sampling_mask": true, "sampling_logprobs_mode": "selected"
}
```

- `choices[0].logprobs.content` contains one entry per generated ID, including
  any terminating EOS. Each has `token`, `bytes`, `logprob` and `top_logprobs`.
  Streaming supports this field too. Token IDs and metadata require non-streaming.
  `return_token_ids` returns `prompt_token_ids` and `response_token_ids` on the choice.
- Standard scores use the temperature-scaled distribution **before** truncation
  (unscaled logits for greedy). For the actual rollout policy after top-k and
  nucleus filtering, read `choices[0].meta_info.output_token_sampling_logprobs`
  with the above mask options. The default `selected` returns one logprob per
  token; `support` returns one per retained candidate, aligned with
  `output_token_sampling_mask`. A greedy draw has behavior logprob zero.
- Limit `top_logprobs` to 256. Sampling masks require a bounded `top_k` of
  1–256. Ordinary sampling allows unrestricted `top_k: -1`. The optional
  signed 64-bit seed controls draws by output position, not batch order.
  Different batch shapes and prefix reuse can still change low-precision logits.
- The sampler runs on the executor stream after forward graph replay.
  Temperature-only batches
  without top candidates sample in token-ID order without sorting. This
  changes the mapping from seed to token compared with older providers, not
  the intended distribution. Mixed batches preserve that order for unrestricted
  draws even when other rows require sorting.
- With an execution ticket, V2 copies compact scores and candidate IDs to
  pinned host memory and collects them at the existing completion event.
  Calls without tickets return scores synchronously. Unscored
  greedy requests keep the original fast path.

For tokenized prompts, `POST /generate` accepts a **single**, non-streaming
request. Pass `text` instead of `input_ids` to tokenize server-side:

```json
{
  "input_ids": [123, 456],
  "sampling_params": {"max_new_tokens": 64, "temperature": 0.8,
                      "top_k": 32, "top_p": 0.95, "sampling_seed": 42},
  "return_logprob": true, "top_logprobs_num": 5, "return_text_in_logprobs": true
}
```

Read `output_ids`, `meta_info.output_token_logprobs` and
`meta_info.output_top_logprobs` (entries are [logprob, token ID, text or null]).
Sampling mask options also work here without `return_meta_info`. This subset
does not provide prompt scoring, penalties or arbitrary token-ID scoring.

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
