# DeepSeek V4 Flash W8A8 Ascend reproduction

This branch saves the stable 2026-11-16 DeepSeek V4 Flash W8A8 work for Ascend 910C.

## Pull

```bash
git clone --branch w8a8-dsv4-ascend --recurse-submodules git@github.com:InfiniTensor/InfiniLM.git
cd InfiniLM
```

## Environment

The saved run assumes the node245/pepe environment:

- 8 Ascend 910C devices
- CANN 9.1.0
- Python 3.12.13 and xmake
- Model at `/home/wuwei/models/Eco-Tech_DeepSeek-V4-Flash-w8a8-mtp`
- Custom transformer operators under `/vllm-workspace/vllm-ascend`

Override the model and dependency locations with `DSV4_MODEL_PATH`, `INFINI_ROOT`, and `INFINI_ASCEND_CUSTOM_OPAPI_ROOT`.

## Build and run

```bash
cd .tmp-dsv4
./build_dsv4_stack.sh
./build_infinilm_current.sh
./run_hetero_nondet_msprof.sh
```

For an existing InfiniRT/InfiniCCL installation, set `INFINI_ROOT` and run `./build_dsv4_ops.sh` instead of rebuilding the full stack.

## Benchmark

Run one case:

```bash
python3 .tmp-dsv4/bench_latency.py --url http://127.0.0.1:18081 --engine infinilm --conc 16 --input 4096 --output 4096 --timeout 21600
```

The five saved cases are:

```text
4  1024 1024
4  4096 4096
16 128  128
16 1024 1024
16 4096 4096
```

For vLLM comparison, start `.tmp-dsv4/run_vllm_server.sh` on port 18082 and run `.tmp-dsv4/run_vllm_bench.sh`.

## MTP serving

`--num-draft-tokens=1` enables the checkpoint's one-step MTP layer. Each step
runs target, draft, verify, and refresh forwards, and the runner logs the
acceptance rate every 5000 drafts. `num_blocks=544` with the DeepSeek V4
admission check supports 16 concurrent requests: the ratio-4 and ratio-128
compressed caches keep the whole sequence, so a request is admitted only while
the full prompt+output budget of all live requests fits.

```bash
INFINILM_LOG_PATH=.tmp-dsv4/inference_server_mtp.log \
  bash .tmp-dsv4/run_mtp_blocks544_tmp.sh
```

Keep `ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7` (the script default) so TP
stays on four cards. Exposing all 16 chips spreads the ranks over eight cards
and changes batch-16 latency.

Set `INFINILM_DSV4_MTP_TIMING=1` to log the per-phase step cost. The MTP draft
runs inside the target submission (`fuse_mtp_draft`) and the refresh runs
inside the verify submission (`fuse_mtp_refresh`); both reuse that submission's
metadata and share rank 0's sampled tokens with the other TP ranks through an
all-gather. With 80-87% draft acceptance a 16x1024 decode step is about 300 ms
for 2.87 tokens (about 105 ms per token), faster than the one-forward-per-token
baseline at 110-113 ms. The 128-token case stays slower because the per-forward
fixed overhead dominates at short sequence lengths.

Benchmark one case with `vllm bench serve` against the OpenAI-compatible
endpoint (random dataset, greedy sampling, `--ignore-eos`, one warmup):

```bash
bash .tmp-dsv4/run_bench_serve_case.sh 16 1024 1024 18081 infinilm_mtp
```

For the no-MTP baseline, start `.tmp-dsv4/run_baseline_blocks544.sh`
(`--num-draft-tokens=0`) and rerun the same five cases. For vLLM, start
