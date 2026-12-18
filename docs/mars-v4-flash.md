# DeepSeek V4 Flash 0731 W8A8 and W4A8 on Mars X203

Both metax-tech 0731 checkpoints run on eight 64 GiB X203 devices. One HTTP service submits batches to the native InferEngine. Each RankWorker executes the registered DeepseekV4ForCausalLM on its own InfiniRT stream. The target and the three draft layers dispatch internal InfiniOps providers. InfiniCCL handles TP reductions. A single greedy provider combines local maxima, score and token exchange and final selection. The linked provider uses the HPCC PyTorch C++ ABI for local kernels and scratch storage.

## Build

Select the profile from the real checkpoint before configuring the SDK and InfiniLM.

```bash
export INFINILM_V4_PROFILE=$(python3 scripts/deepseek_v4_profile.py "$V4_MODEL")
test "$INFINILM_V4_PROFILE" = dspark
```

Install the Mars InfiniRT and HCCL InfiniCCL libraries into the same prefix. Configure InfiniOps with the Mars compiler and the following options in the HPCC 3.9.0.8 environment containing Torch 2.10, the HPCC hctlassEx SDK and hcoplib 0.4.14. The provider needs the matching wheel binaries during both build and execution.

```bash
cmake -S "$OPS" -B "$BUILD/ops" -G Ninja \
  -DCMAKE_INSTALL_PREFIX="$INFINI_ROOT" -DINFINI_RT_ROOT="$INFINI_ROOT" \
  -DCMAKE_C_COMPILER="$OPS/scripts/htcc_wrapper.sh" \
  -DCMAKE_CXX_COMPILER="$OPS/scripts/htcc_wrapper.sh" \
  -DWITH_MARS=ON -DWITH_TORCH=ON -DWITH_LINKED=ON -DWITH_CPU=ON \
  -DGENERATE_OPERATOR_CALL_INSTANTIATIONS=ON -DGENERATE_PYTHON_BINDINGS=OFF \
  -DINFINI_OPS_TORCH_OPS=argmax -DPython_EXECUTABLE="$(command -v python3)" \
  -DINFINI_OPS_OPS="$OPS/scripts/configs/infiniops_ops_mars_dspark.json"
cmake --build "$BUILD/ops" --target infiniops
cmake --install "$BUILD/ops"
xmake f -y -m release
xmake _infinilm
```

Keep the host C++ ABI consistent across all four SDK libraries and InfiniLM. The linked provider builds separately with the wheel ABI. Install the SDK libraries including libinfiniops_dspark.so together under infinilm/_lib in the native extension directory. Include that directory on the Python module search path.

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

Both expert formats use hctlassEx. With prediction disabled, one synchronization can return up to 16 sequential target tokens for buffered responses or four for streaming. Every step consumes the previous target argmax.

The service binds to loopback. It supports greedy text completions and simple text chat with streaming chat responses. The prompt and generation budget together must fit 8192 tokens. The queue coalesces up to 16 requests with matching prompt lengths. During MTP decoding, the engine can compact a long tail by moving the remaining requests and all their cache rows together. The static runner does not support sampling beyond greedy, tools, logprobs, stop strings, prompt reuse or continuous admission. The chat renderer uses the checkpoint's special tokens. No external chat template is executed.

```bash
curl -s http://127.0.0.1:18223/v1/completions -H 'Content-Type: application/json' -d '{"model":"dsv4","prompt":"The capital of France is","temperature":0,"max_tokens":8}'
WARMUP=1 pepe 'python scripts/bench_mars_v4.py 18223'
```

The benchmark issues one simultaneous request per slot. It verifies prompt and completion counts with EOS ignored. It reports generated tokens divided by elapsed wall time, including prefill. WARMUP performs a three-token request per slot before each shape. To select a subset use CASES=16x128,4x1024. The same client accepts a reference port.

The standalone checks use test-only reference kernels. They do not validate service dispatch. Run the service checks separately with the native engine and compare decoded responses and graph logs.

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

Each rank owns one eighth of the vocabulary projection. The routed experts use dynamic token scales and per-channel weight scales. The cache contains a 128-token ring, BF16 compressed keys and FP32 compressor state.

## Long sequences

When the combined length is at most 2048, all valid C4 keys fit the 512-entry budget. Longer batches maintain an index cache and select up to 512 compressed keys per query.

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
