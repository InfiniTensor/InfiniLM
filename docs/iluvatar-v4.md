# DeepSeek V4 Flash W4A8 on BI-V150

This optional InfiniLM model runner targets the 46-shard Iluvatar export, eight
BI-V150 GPUs on one host, TP8 and greedy, equal-length requests. It serves the
loopback completions API for fixed-length benchmarks. It does not provide
continuous batching, streaming, early EOS, prefix reuse or chat templates.
The general-purpose server and model selection are unchanged.

## Environment

Use CoreX 4.5, its matching PyTorch, Triton, NCCL, aiohttp, safetensors,
tokenizers and the Iluvatar 0.23.0 operator package. The runner imports
`vllm_iluvatar.custom_kernels` for device operators, including W4A8 grouped GEMM
and sparse prefill. InfiniLM loads and shards the checkpoint, runs the model,
manages caches, verifies proposals, captures graphs and batches requests.
No vLLM model, scheduler or inference engine runs inside this service.
The specialized Python entry point uses the model_runner directory directly
and does not need the generic InfiniLM C++ runtime.

```bash
export CUDA_HOME=/usr/local/corex-4.5.0.20260619
export CUDA_VISIBLE_DEVICES=8,9,10,11,12,13,14,15
export PYTHONPATH="$CUDA_HOME/lib64/python3/dist-packages:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$LD_LIBRARY_PATH"
bash scripts/serve_iluvatar_v4.sh "$MODEL" --port 18762 --mtp 1
```

Use `--mtp 0` for single-token autoregressive decode. Both paths capture a
graph per batch size and context range. The first call warms the graph.
Supply nonempty strings or token IDs, temperature 0, ignore_eos true and
max_tokens such that prompt plus output fits 8192 tokens. A batch holds
up to 16 requests. The service groups matching shapes during a 80 ms interval.

## Cache and verification

Each rank keeps the last 128 raw KV entries, a rolling compressor state and
compressed KV. For C4, after 512 compressed groups the indexer selects 512
entries from valid positions only. In single-token mode, a ring buffers
each partial compression group. Separate graphs handle ordinary steps,
C4 boundaries and C128 boundaries. The shared expert is tensor-parallel
and summed locally before the routed-expert reduction. Sharding changes
activation quantization and reduction rounding, so bitwise agreement with
a replicated shared expert is not expected. MTP uses the checkpoint's native
`mtp.0.e_proj` and `mtp.0.h_proj`, consuming the next token and all four
target residual streams. The target computes two positions causally.
A match advances by two, otherwise only the target correction is emitted.
Eight spare ring slots prevent speculative writes from evicting live entries.
Finished rows are trimmed at the requested output length.

## Verification

From the repository root, run both modes on a single visible card to compare
prefill and incremental attention across compression boundaries. This check
uses four layers of real weights and cannot establish full-model accuracy.

```bash
export PYTHONPATH="$PWD/python/infinilm/llm/model_runner:$PYTHONPATH"
for mode in 0 1; do
  python test/iluvatar_v4/check_append.py "$MODEL" --mtp "$mode"
done
```

Use a fresh label per measured run. The benchmark generates deterministic
English word sequences, checks both token counts for every completion and
reports total generated tokens divided by wall time for one concurrent wave.
Warm the relevant graph shapes before measurement. Use the same tokenizer,
request set, generation policy, device set and parallelism on both engines.

```bash
python scripts/bench_iluvatar_v4.py trial 18762 --warm
python scripts/bench_iluvatar_v4.py trial 18762
```
