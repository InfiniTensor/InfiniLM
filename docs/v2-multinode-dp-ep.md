# V2: multi-node attention DP and expert parallelism

Experimental native V2 serving. Single-node dispatch does not use the
coordinator or its sockets. Initial scope: homogeneous nodes,
BF16 Qwen3 MoE, whole attention groups on each node, one global EP rank layout.
This is not pipeline parallelism.

## Automatic serving defaults

For the full BF16 Qwen3-235B MoE on Hygon (two nodes, TP world 16,
attention DP2 with TP8 per replica, EP16, dense exchange), V2 defaults to
FlashAttention, 64-token pages, eager execution, gather, expert tile 64,
and 2048 tokens each for chunking and prefill admission. The match uses
model metadata, not directory names. Reduced-layer, quantized and sparse
variants do not inherit this profile. KV capacity and network settings
remain deployment choices.

For example, adding `--dp-comm-strategy sum-len --enable-graph` overrides
only those choices. The startup log identifies the overridden defaults.
The coordinator compares effective settings across nodes, not their sources.

On two Hygon hosts with SHCA, 40 SPEED-Bench 2048/2048 requests after
32 warmups at 0.05/0.08/0.16 requests per second measured 85.46/111.55/146.91
output tokens/s for eager gather and 82.03/105.23/136.34 for eager SUM_LEN.
This supports the communication preference, not independent optimality of every
setting or a claim about other hardware.

## Two control paths

```text
OpenAI HTTP client
       | POST / disconnect             ^ streamed output
       v                                           |
placement coordinator process (node 0) ------------+
       | one HTTP stream per request, health
       +-------------------------+------------------------+
       v                         v                        v
 node 0 engine process      node 1 engine process      node ...
 tokenizer, scheduler, KV   tokenizer, scheduler, KV
       |       native step agreement (fixed-size votes)   |
       +-------------------------+------------------------+
       |                         |
 local attention TP groups  local attention TP groups
       +========= global EP communicator (InfiniCCL) =====+
```

- **Placement, not token scheduling.** A separate CPU process owns front-end
  routing. It reserves an HTTP credit on the least-loaded owner (outstanding
  requests, rotating ties) before forwarding the body, then holds the route until
  the response finishes or disconnects. The owner tokenizes and admits the
  request. KV-aware and prefix-aware placement remain future work.
  Keep cancellation, output, EOS and KV lifetime on that owner. Route only once;
  never send page tables or logits through the coordinator.
- **Local scheduling.** Each node runs the existing C++ event loop and its local
  replicas, budgets, block allocator and prefix index. Node-local indices must
  never be used as global expert IDs. For uniform nodes, global EP rank =
  node rank * local device count + local rank. Global attention group =
  node rank * local group count + local group. TP = global ranks / attention
  groups. Validate expert divisibility, TP head layout, model revision, page
  layout and backend policy before admitting work. Do not alias PP stages.
- **Native agreement.** One participant per node, not per device. Once local
  inputs are prepared, exchange the step number, prefill bit and per-group
  token counts over persistent control sockets. Native rank zero gathers and
  distributes the plan. All ranks use identical group order. Any prefill makes
  the entire EP step use the prefill dispatch policy. An idle node participates
  in every expert layer. Eager execution sends no local routes from idle
  groups. Padded graph replay uses only private scratch slots for those
  groups. Only real local completions update the scheduler. No Python RPC per
  token or host-side processing of model activations.
- **Waves.** A globally empty vote skips the GPU. In the serving integration,
  the owner signals an eventfd on local admission. Events survive a race with
  drain. The node leaders poll their eventfd and peers: any active node wakes
  rank zero, which wakes the remaining nodes over persistent TCP. A node may not
  independently stop entering collectives. One wave is outstanding at a time. A normal stop wakes parked
  schedulers and sets a terminal bit in the next vote. Even a node with work
  pending must observe that vote before issuing further collectives.
- **Failure.** No partial rejoin. On a failed local prepare, stale step, socket
  error, or failed device collective, fail the session. The supervisor must
  terminate the entire EP world and invalidate outstanding ownership before
  restarting. TCP agreement alone cannot recover a failed RCCL communicator.
  Multi-node `--watchdog-timeout` defaults to 300 seconds. A daemon thread
  checks the native step counter independently of HTTP, including on idle
  owners participating in EP. If a nonempty step stops progressing the node
  exits with code 86. It does not time startup or a parked, empty cluster.

## Launch

Use a private trusted IPv4 network; registration and internal HTTP are not
encrypted. Install aiohttp (tested 3.14.3) for the coordinator in addition
to V2 server dependencies. Build with scheduler V2 enabled. On each machine
use its own node rank, same model and binary, matching local device counts,
and host networking. Reserve the control port and the next port for
InfiniCCL, and allow the nodes to reach each other's ephemeral worker and
collective ports. Only the public HTTP port is for clients.

```bash
# Set NODE_RANK=0 on .30 and NODE_RANK=1 on .29.
export NCCL_SOCKET_IFNAME=eth0 NCCL_IB_DISABLE=1 HSA_FORCE_FINE_GRAIN_PCIE=1
python3 -m infinilm.v2.server.inference_server \
  --device hygon --attention-backend flash-attn \
  --model-path /models/Qwen3-235B-A22B-Instruct-2507 \
  --nnodes 2 --node-rank "$NODE_RANK" --dist-init-addr 10.211.3.30:19475 \
  --tp-size 16 --attn-dp-size 2 --ep-size 16 --moe-align-block-size 64 \
  --host 127.0.0.1 --port 18979 --page-size 64 --max-total-tokens 8192 \
  --max-running-requests 16 --disable-radix-cache \
  --chunked-prefill-size 512 --max-prefill-tokens 512 --temperature 0
```

The global world has two local TP8 attention groups and one EP16 expert
group. The communication adapter uses the existing world bootstrap only;
attention and expert layer placement see PP=1. Blocks, running slots and
prefill budgets are local to each node. This launch uses dense EP exchange
for correctness and TCP for portability, not an optimized RDMA transport.
This release assumes that every node has the same checkpoint; the handshake
compares config digests and topology, not the weights themselves.

Node 0 exposes `/health` (per-node stats), `/v1/models` and
`/v1/chat/completions`. The response header `X-V2-Node` identifies the
owner. The coordinator is a separate CPU process. Streaming chunks pass
through it, but forward steps do not require a Python scheduling RPC.
Use a cluster supervisor to stop all nodes together on failures, including
unresponsive collectives. No automatic restart or request migration.

```bash
# On node 0 after /health succeeds
python3 test/native/v2/multinode_serving.py --output /tmp/v2-net235.json
```

## Hygon expert dispatch and graphs

All nodes must agree on the V2-specific `--dp-comm-strategy`. It changes the
attention-to-expert boundary, not expert placement or the routing algorithm.

| Strategy | Input to the replicated router | Expert combine |
| --- | --- | --- |
| `gather` (default) | Reduce attention TP locally, add residual and normalize, then gather | World sum and select local rows |
| `sum-len` | Pack unreduced output projections into disjoint DP slices, add each residual on one TP lane, world sum, then normalize | World sum and select local rows |

`sum-len` requires DP attention and a bias-free output projection. It can
change rounding in BF16: it adds the skip connection before the collective.
The packed tensor has `sum(group_tokens)` rows, including scratch rows on
padded replay. An idle eager owner contributes zeros and still executes the
experts. With `--moe-a2a-backend sparse-prefill`, the selection applies to
decode only; sparse steps retain their own local attention reduction. Do not
use `sum-len` with all-sparse execution.

- The default dense path gathers equal attention groups or broadcasts nonempty
  slices for ragged groups. Use `--moe-a2a-backend sparse-prefill` to exchange
  only routed activations and results for prefill, including mixed steps.
  `--moe-runner-backend deep_gemm` selects grouped BF16 on supported Hygon
  projections. Sparse dispatch reads back route counts, so it runs eagerly.
- `--cuda-graph-backend-decode full` captures a uniform dense expert exchange.
  All nodes must use the same graph options and fixed KV capacity. Graph sizes
  are per attention group. On global decode steps each node rounds up the
  largest group to a captured size if it fits one page. Short or idle groups
  append dummy rows in a private scratch page outside scheduler KV, never in
  the result mapping. Otherwise only exact, uniform captured shapes replay.
  Global prefill always runs eagerly. One rank cannot replay an all-gather
  while another issues broadcasts. The V2-only capture hook pins
  the slice and submits the collective directly instead of re-recording it.
- When multi-node graphs are enabled, V2 bootstraps a second EP communicator
  sequentially on the same rendezvous address. Both use identical rank order.
  Capture warmup, recorded global exchange and expert all-reduce use the second
  communicator; ordinary forwards keep the first. Attention TP remains local.
  This isolates RCCL submission queues when changing between eager prefill
  and replay. It costs additional communication buffers, not another set of
  model weights. Workers destroy recorded graphs before releasing either group.
- With local expert count E, top-k K and G attention groups, the automatic
  direct-route ceiling is floor(min(4E, 65535) / (K G)) rows per group.
  Explicit `--cuda-graph-bs-decode` or `--cuda-graph-max-bs-decode` can go
  beyond it when InfiniOps was built with WITH_HYGON_TRITON_MOE and the
  bias-free BF16 projections support grouped tiles (16/32/64, hidden
  divisible by 64, intermediate divisible by 32). V2 conservatively caps the
  global route count at 65535. Capture requires the matching module to have
  been loaded on the execution device and thread; BLAS is not capture-safe.
  This decode provider is independent of the sparse-prefill runner selection.
- For Qwen3-235B, EP16 and two attention groups, a 32-request balanced wave
  needs 16 rows **per group**. For example, use
  `--cuda-graph-backend-decode full --cuda-graph-bs-decode 1 2 4 8 16`
  with sufficient KV capacity and memory. Larger requests can still run
  eagerly. Verify `graph_decode_steps` in each node's health counters, not just
  capture logs. Run `test/native/v2/multinode_serving.py --require-dp-graphs
  --output check.json` before and after a warmed benchmark. Prefill and mixed
  steps, and the all-sparse backend, do not support graph replay.
- For RDMA, keep the TCP bootstrap interface, expose the verbs devices, and
  install the matching user-space driver and RCCL network plugin on every node.
  Check actual channels in RCCL logs (`NCCL_DEBUG=INFO`); setting
  `NCCL_IB_DISABLE=0` alone does not prove that sockets were avoided.
  Disable RDMA if a validated plugin is unavailable. Check idle participants,
  changing shapes, and repeated requests before benchmarking.

## Sequence and gates

1. Qualify the native plan exchange independently with two processes, actual
   cross-node InfiniCCL initialization, reduction and dynamic idle/mixed votes.
   Verify both directions, quiescence and resumed work. No model claims here.
2. Bind global EP rank and placement to model loading while preserving local
   attention communicators. Start with dense exchange as a correctness oracle.
   Validate owner-only KV and sampled IDs against single-node full weights.
3. Wire request routing, credit reservations, drain/wakeup, cancellation and
   supervision. Gate on unequal load, one request, saturation, worker loss and
   shutdown. Expose upstream topology flags only once serving works.
4. Qualify sparse prefill transport, grouped GEMMs and dynamic decode exchange
   on real links. Profile transport separately from scheduler overhead. Then
   consider low-latency exchange, graph policy and coordinated overlap.

SGLang separates [request dispatch](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/data_parallel_controller.py)
from [step metadata exchange](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/scheduler_components/dp_attn.py).
vLLM's [DP coordinator](https://github.com/vllm-project/vllm/blob/main/vllm/v1/engine/coordinator.py)
tracks load and wakes engines by wave. These are design references, not identical
implementations. V2 has a thread per local device, so only one vote per node
is necessary. Use trusted private networking for the qualification harness.

## Reproduce the first gate (Linux, Hygon)

For the SUM_LEN numerical test, use four free devices and the same Python,
ABI and runtime environment as the V2 build. Link the **built** extension
so that the check exercises the real collective and tensor views. Each
rank compares every packed element against an analytical FP32 reference.

```bash
build_dir=build/linux/x86_64/release
g++ -O1 -std=c++17 -pthread -DUSE_INFINIRT_GRAPH -I"$CUDA_HOME/include" \
  -Icsrc -Ithird_party/spdlog/include -Ithird_party/json/single_include \
  -I"$INFINI_ROOT/include" -I"$INFINI_ROOT/include/infiniccl" \
  test/native/v2/dp_sum_len.cpp "$build_dir"/_native_v2*.so \
  -L"$build_dir" -linfinilm_runtime -L"$INFINI_ROOT/lib" -linfinirt \
  $(python3-config --embed --ldflags) -Wl,--allow-shlib-undefined -o /tmp/v2-sum
LD_LIBRARY_PATH="$PWD/$build_dir:$LD_LIBRARY_PATH" timeout 60 /tmp/v2-sum
```

For end-to-end comparison, serve the same model once per strategy and graph
mode. Run `test/native/v2/multinode_serving.py` for known answers and
`test/native/v2/dp_ep_parity.py` with `--output` and then `--reference`
to compare deterministic responses. Use `--require-dp-graphs` on graph runs.

Run from the InfiniLM checkout in matching DTK environments. The coordinator
unit test runs on CPU; the device probe needs two network-visible hosts with
matching InfiniCCL and RCCL, and two free consecutive TCP ports. Each leader
keeps the step socket, while the existing rendezvous helper uses port + 1
once to distribute the communicator ID. The harness uses IPC only at startup;
Python is replaced by the native probe before any step vote.

```bash
g++ -O2 -std=c++17 -pthread -Icsrc test/native/v2/step_coordinator_test.cpp \
  -o /tmp/v2-step-test
timeout 10 /tmp/v2-step-test

g++ -O2 -std=c++17 -pthread -D__HIP_PLATFORM_AMD__ -I/opt/dtk/include \
  -I"$INFINI_ROOT/include" -Ithird_party/spdlog/include \
  test/native/v2/dp_ep_nodes.cpp csrc/engine/distributed/tcp_rendezvous.cpp \
  -L"$INFINI_ROOT/lib" -L/opt/dtk/lib -linfiniccl -lamdhip64 -o /tmp/v2-dp-probe

# Set MASTER_ADDR to the reachable IP of node 0 and NODE_RANK to 0 or 1.
# Use the interface for that route; the socket-only check does not test RDMA.
export NCCL_SOCKET_IFNAME=eth0 NCCL_IB_DISABLE=1 HSA_FORCE_FINE_GRAIN_PCIE=1
export LD_LIBRARY_PATH="/opt/dtk/lib:$INFINI_ROOT/lib:$LD_LIBRARY_PATH"
timeout -k 5s 120s python3 test/native/v2/dp_ep_nodes.py \
  --dist-init-addr "$MASTER_ADDR:19467" --node-rank "$NODE_RANK" \
  --local-devices 2 /tmp/v2-dp-probe
```

Expect six agreed steps and PASS on both hosts. Each nonempty step checks
the all-reduced rank sum for every packed row, including ranks from idle
nodes. The zero step skips the collective; the next input is driven by the
test, not a live request router. Tests do not assess MoE weights, throughput
or readiness for production.
