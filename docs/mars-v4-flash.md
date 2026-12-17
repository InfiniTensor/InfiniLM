# DeepSeek V4 Flash 0731 W8A8 and W4A8 on Mars X203

This runner targets the 43-layer metax-tech 0731 W8A8 and W4A8 checkpoints and eight 64 GiB X203 devices. It uses InfiniLM HTTP routes, request state and streaming, an equal-length batch queue, PyTorch distributed over HPCC HCCL, hcoplib, hctlassEx, FlashMLA and private Triton kernels. The runtime image supplies the Python dependencies. There is no vLLM scheduler, cache manager, model or worker in the server.

The launch script looks for Mars native extensions under `/opt/infinilm/python` by default. Set INFINILM_NATIVE_DIR to the directory containing the matching _infinilm extension on another installation. Use the host shell in the checkout root after confirming all devices are free.

```bash
export M=/models/metax-tech/DeepSeek-V4-Flash-0731-W8A8
export V4_MODEL=$M V4_PORT=18223
bash scripts/serve_mars_v4.bash
```

W8A8 remains the default. To serve the W4A8 checkpoint instead, stop the previous service and run the following commands. Keep M set to the same path when running the benchmark client.

```bash
export M=/models/metax-tech/DeepSeek-V4-Flash-0731-W4A8
export V4_MODEL=$M V4_PORT=18223
V4_MTP=4 bash scripts/serve_mars_v4.bash
```

The runner selects the routed expert kernel once from config.json. For W4A8 the target and DSpark layers both keep signed INT4 weights packed eight input channels per INT32 word. TP8 slices the gate and up projections by output channel and the down projection by input word. The hctlassEx GEMMs consume packed weights, per-channel scales and dynamically quantized INT8 activations. Shared experts and attention use the same linear kernels as W8A8. DSpark uses the separate draft embedding and output projection supplied with W4A8. Set V4_MTP=0 to skip loading the draft. Leave V4_EAGER unset for decode graph capture and replay.

For INT8 experts, prefill and batches smaller than eight requests keep the existing Triton implementation. Other INT8 decode batches with up to 80 token rows use the fused hctlassEx implementation. The choice is fixed at graph capture. Both kernels use the checkpoint's per-channel scales. Small rounding differences in expert outputs can change greedy ties and the number of verification rounds.

The service binds to loopback. It supports greedy text completions and simple text chat with streaming chat responses. The prompt and generation budget together must fit 8192 tokens. The queue coalesces up to 16 requests with matching prompt lengths. A running group keeps its slots until all sequences finish. The static runner does not support sampling beyond greedy, tools, logprobs, stop strings, prompt reuse or continuous admission. The chat renderer uses the checkpoint's special tokens. No external chat template is executed.

```bash
curl -s http://127.0.0.1:18223/v1/completions -H 'Content-Type: application/json' -d '{"model":"dsv4","prompt":"The capital of France is","temperature":0,"max_tokens":8}'
WARMUP=1 pepe 'python scripts/bench_mars_v4.py 18223'
```

The benchmark issues one simultaneous request per slot. It verifies prompt and completion counts with EOS ignored. It reports generated tokens divided by elapsed wall time, including prefill. WARMUP performs a three-token request per slot before each shape. To select a subset use CASES=16x128,4x1024. The same client accepts a reference port.

Standalone checks run with the server stopped. Set the working directory to the repository root.

```bash
export PYTHONPATH="$PWD/python:/opt/infinilm/python"
export CC=/usr/bin/gcc CXX=/usr/bin/g++ COMPILER_PATH=/usr/bin
pepe 'python test/mars_v4/check_requests.py'
pepe 'python test/mars_v4/check_ops.py'
# W4A8 only, with M pointing to the W4A8 directory
pepe 'python test/mars_v4/check_w4a8.py'
pepe 'python test/mars_v4/check_attention.py'
pepe 'python test/mars_v4/check_index.py'
```

Each rank owns one eighth of the vocabulary projection and contributes its local best token and score for global greedy selection. Each rank loads a column slice of query and expert gate/up weights and the corresponding input slice of the output and expert down projections. Each rank overlaps the replicated shared expert with routing. For large aligned prefills the ranks exchange heads for token shards so FlashMLA sees 64 real heads per query. Activations use dynamic token scales and the stored per-channel weight scales are expanded to FP32. The cache uses a 128-token ring, BF16 compressed keys, and FP32 compressor state. For total lengths at most 2048 all valid C4 keys fit the 512-entry budget. Longer batches compute BF16 index logits with FP32 aggregation. This can change selected keys relative to a quantized indexer.

## Long sequences

For long prefill the first 2048 positions still use all causal C4 keys. For later positions the eight workers divide the queries by sequence position when the suffix can be split evenly into sufficiently large chunks. Each worker projects its own query slice and the workers gather the selected indices in sequence order. During long decode, one stream computes the C4 index while the main stream updates the window and compressed cache. The main stream waits before it gathers the selected keys. Neither path changes the 512-key budget.

## Reference

Use an idle node and the same checkpoint for the reference run. Wait for the previous service to exit before reusing the devices.

```bash
OMP_NUM_THREADS=4 vllm-mars0.29.0 serve "$M" --served-model-name dsv4 \
  --tensor-parallel-size 8 --disable-custom-all-reduce --max-model-len 8192 \
  --max-num-seqs 16 --max-num-batched-tokens 8192 --gpu-memory-utilization 0.92 \
  --distributed-executor-backend mp --no-enable-prefix-caching \
  --host 127.0.0.1 --port 18222
WARMUP=1 pepe 'python scripts/bench_mars_v4.py 18222'
```

The benchmark is a fixed-batch throughput check with deterministic synthetic prompts. It is not an accuracy benchmark. The response assertions check token counts. Parse the per-request latencies separately from the wall time of the entire group.

## DSpark multi-token prediction

Both 0731 checkpoints ship three DSpark layers. Set V4_MTP to the number of draft tokens, with 0 disabling prediction and 4 used for the TP8 comparison. Stop the previous instance before starting the next one.

```bash
V4_MTP=4 bash scripts/serve_mars_v4.bash
V4_MTP=0 bash scripts/serve_mars_v4.bash
```

The draft embeds the anchor and noise tokens, applies noncausal block attention to the candidate block and context window, and adds the Markov transition bias. Its context KV uses the projected mean hyper-connection states from target layers 40, 41 and 42. The target verifies the full block causally. Each request keeps the longest matching prefix plus the correction or bonus token. Eight spare slots in each ring protect live history during speculative writes. The draft context only commits verified states. Completed rows are masked at emission. A graph contains draft prediction, greedy verification and the draft KV update. Prefill runs outside this graph. Numerical differences between GEMM shapes can change near-tied greedy choices.

The W8A8 reference service uses these additional settings. Both projections are BF16 in the supplied weights. The original configuration and weights are unchanged.

```bash
export VLLM_MARS_USE_FP8_WO_A=0 VLLM_MARS_USE_QUANT_MAIN_PROJ=0
OMP_NUM_THREADS=4 vllm-mars0.29.0 serve "$M" --served-model-name dsv4 \
  --tensor-parallel-size 8 --disable-custom-all-reduce --max-model-len 8192 \
  --max-num-seqs 16 --max-num-batched-tokens 8192 --gpu-memory-utilization 0.92 \
  --distributed-executor-backend mp --no-enable-prefix-caching \
  --host 127.0.0.1 --port 18222 \
  --speculative-config '{"method":"dspark","num_speculative_tokens":4,"draft_sample_method":"greedy"}'
```

Run `pepe 'python test/mars_v4/check_dspark.py'` with the same environment as the standalone checks. The test injects rejected values on two rows and checks subsequent attention against full prefill across window boundaries, C4/C128 compression boundaries, and the transition to sparse indexing.
