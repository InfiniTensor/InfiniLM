# BW1000 service profiles

Start with the [deployment guide](../../docs/hygon/README.md) and [environment checklist](../../docs/hygon/bw1000-environment.md). The new automation is pending cross-host validation.

These are opt-in profiles for gfx936 on Hygon DTK. Use a fresh shell per model.
The regular InfiniLM entry point does not set these flags. The provider loads
the HCU vLLM operator extensions through PyTorch, while InfiniLM runs the HTTP
server, scheduling, model, graph replay and sampling. Install matching PyTorch,
vLLM HCU wheels and the DTK toolchain in the same Python environment. The TP8
profiles use ordered collectives. Keep one serial execution stream per worker
with the shared attention graph scratch. Do not use these profiles with
overlapping graph replays on a worker.

| Key | Checkpoint directory under MODEL_ROOT | TP | Main changes |
|---|---|---:|---|
| mamba | state-spaces_mamba-1.4B | 1 | BF16 projection, FP32 recurrent state and residual, packed causal convolution and scan |
| qwen3-235b | Qwen3-235B-A22B-Instruct-2507 | 8 | Grouped experts, sharded embedding and head, bounded chunked prefill |
| qwen3-30b | Qwen3-30B-A3B-Instruct-2507 | 8 | Packed experts, shape-specific page splitting, fused QK processing |
| fm9g | FM9G_80B_SFT_MHA_qwen2 | 8 | Padded MLP, fused rotation and sharded output head |
| videonsa | Enxin_VideoNSA | 1 | Image attention, decode page ownership and grouped queries |

## Install and serve

Start in the InfiniLM repository with its pinned submodules, json headers and
the local Hygon FlashMLA sources available. Activate DTK and the Python
environment before building. The install script uses CMake, Ninja, xmake and
hipcc. It rebuilds the runtime, three collective variants, operators, InfiniLM
and providers. xmake also installs the Python extensions under the checkout's
python directory. Use an empty absolute installation directory.

```bash
source examples/hygon_bw1000/env.sh
bash "$BW/check_env.sh"
bash "$BW/install.sh" "$INFINI_ROOT"
bash "$BW/prepare_models.sh"
cd "$BW"
bash serve.sh qwen3-235b 21929
```

Use a new service process for each key. The service binds to loopback. Inspect
the startup log for BW_LOADED and the requested model, then query /health
and /v1/models. The plans only select rocBLAS solution indices when the
library version matches the first line of the plan. Model-specific shell
profiles under profiles/ are installed under lib/infinilm_bw1000. The options
are coupled to the listed model shapes and this GPU generation.

## Validate and compare

Run the checks below from this directory. For the GPU tests, reserve one
otherwise idle HCU. The packed state test swaps live row indices and compares
128 replays to an unpacked reference.

```bash
python tests/greedy.py
python tests/verification.py
tests="$PWD/tests"
(
  cd "$INFINI_ROOT/lib/infinilm_bw1000"
  export HIP_VISIBLE_DEVICES=0 BW_SCAN4=1
  python "$tests/mamba_decode.py"
  python "$tests/trajectory.py"
)
```

For same-host comparisons, run one service at a time on the same devices.
Stop vLLM and check that its memory is released before starting InfiniLM.
Pass --image and the same bus JPEG on both sides for videonsa. Keep each result
directory new. Benchmark inputs use the same seeded word generator and local
tokenizer. The client sends natural-language requests first. Inspect talk.json
for relevance and quality, including the open-ended responses. Mamba uses raw
continuations. The arithmetic question is informational on this base model.
VideoNSA includes text and one image. The timed requests are text only.

```bash
tok="$MODEL_ROOT/Qwen3-235B-A22B-Instruct-2507/tokenizer.json"
# With vLLM ready
python bench.py qwen3-235b "$tok" /tmp/ref-q235 --port 21928
# Switch to InfiniLM and wait for readiness
python bench.py qwen3-235b "$tok" /tmp/inf-q235 --port 21929
python compare.py /tmp/inf-q235 /tmp/ref-q235
```

The two services must use matching weights, precision, TP, generation length
and graph mode. The client checks token counts, hashes the exact input IDs and
uses greedy decoding with ignore_eos for timed requests. Each batch gets a
16-token warmup after three global warmups. Output throughput is batch times
generation length divided by end-to-end seconds. Elapsed time divided by
generation length includes prefill and request overhead. It is not a streaming
inter-token measurement. Five main cases and the final 16x128 repeat are
compared separately at full precision. The comparison exits nonzero if any
case fails to exceed 1.20 times its reference. Results depend on the workload,
including prefix reuse and the rate of accepted speculative tokens. Drafts
come from each request's own history and are verified by the target model.

## Qwen3-30B prefix reuse

With the 64-token logical page, the TP8 profile uses 2,304 blocks and at most
132 pages per request. This preserves the original 147,456-token aggregate
cache budget and 8,448-token context limit. The Hygon operator accepts this
additional layout only for four query heads, one KV head, width 128 and the
BW_SPLIT4 profile. Other models retain their normal page settings.

The Qwen3-30B profile enables BW_REPLAY_TAIL. On a complete prefix hit
for a page-aligned text prompt of at most four pages, the scheduler can
make an idle last page private and recompute just its final token. A live
reader prevents reuse of its page. Set BW_REPLAY_TAIL=0 before launching
the service to restore whole-page prefill.

For the [stability run](../../docs/hygon/bw1000-five-models.md#6-qwen3-30b-短提示词复测),
pass --short-repeats 5 to both bench.py invocations and compare.py.
The extra measurements use the same per-case warmup. Repeated inputs
can hit the prefix cache. After bench.py, keep InfiniLM running for the
177-token and 128-token identifier checks, including concurrent duplicates.

```bash
python tests/shared_prefix.py /tmp/inf-q30 --port 21929
```
