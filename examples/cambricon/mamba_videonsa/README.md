# MLU590 static-batch inference for Mamba and VideoNSA

This experimental backend handles greedy BF16 inference on one MLU590. It runs in a separate Python process and uses the MLU stream and graph APIs. It does not change the default scheduler, HTTP server or other device paths. The source-tree instructions work without installing the rest of the C++ runtime.

## What runs

- Mamba uses the 48-layer state-spaces Mamba 1.4B HF checkpoint, tied embeddings and 16-element recurrent state. Each call clears all rows. The prompt graph skips the vocabulary projection until the last prompt token. The decode graph uses tiled Triton-MLU convolution and selective update. Passing the compiled library directory as the second argument of MambaGraph selects the alternative reference BANG path.
- VideoNSA uses the 28-layer Enxin checkpoint with all gate weights. The Transformers vision encoder uses packed image windows. Text and image positions share dense KV. The sparse branch computes gated compression, selection and window attention. For at most 32 pages all causal pages fit into the selection and can be evaluated by a batched causal attention call. Longer sequences use the native page selection and combine kernels.
- For at least 512 requested output tokens, VideoNSA proposes up to three continuations from each request's own token history. The full model checks each proposal causally. The first differing prediction replaces the guess and all later guesses are discarded. No draft model, MTP, cross-request history or prefix reuse is used. Pass --no-lookup to disable this optimization. Gains depend on repetition, particularly when generation continues past EOS.
- One graph owner serves one batch at a time. Requests must have equal lengths, with at most 16 rows. The VideoNSA benchmark uses one copy of the same RGB image per row, with 234 expanded positions at the same offset. The reference mask selects 233 positions because the first image position lies on the three-axis diagonal.

## Environment

Tested with MLU590-M9, driver 6.5.52, PyTorch 2.13.0, torch_mlu 1.35.1 and torch_mlu_ops 1.14.1. The candidate uses Transformers 5.12.1 and Triton-MLU 3.4.0. Run the reference in its separate vLLM 0.29.0+mlu0.17.0.pt213 environment with Transformers 5.17.0. Choose one idle device before launching each process.

The reference is an **adapted vLLM baseline**. The Mamba adapter treats independent one-token chunks as decode steps and resets the convolution and SSM caches before each synchronous batch. It cannot serve arbitrary asynchronous arrivals. The VideoNSA adapter registers the missing model with the MLU Qwen2.5-VL backend and evaluates the reference NSA operators at every image prefill. Both adapters are local to the benchmark process. They do not modify installed packages.

## Run from the repository root

Set TRAIN and VLLM to the respective Python executables, MAMBA and VIDEO to local model directories, and ASSETS to the directory benchmarks/v2/suites/common under the MLU580 adaptation listed in [PROVENANCE.md](PROVENANCE.md). The image and GovReport text are external input data. Use fresh output directories for each run.

```bash
set -eu
e="$PWD/examples/cambricon/mamba_videonsa"
export MLU_VISIBLE_DEVICES="${IDLE_CARD:?select an idle device}"
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 VLLM_HOST_IP=127.0.0.1
export PYTHONPATH="$e/reference:$PWD/python/infinilm"
bash "$e/build.sh"
"$TRAIN" "$e/check_sparse.py"
img="$ASSETS/m4_user_bus_1217.jpg"
"$VLLM" "$e/prepare_image.py" "$VIDEO" "$img" "$ASSETS/v132_realbus_context_1219.json" tokens.json
"$VLLM" "$e/benchmark.py" mamba compatible-vllm "$MAMBA" m-ref
"$TRAIN" "$e/benchmark.py" mamba candidate "$MAMBA" m-opt
"$VLLM" "$e/benchmark.py" videonsa compatible-vllm "$VIDEO" v-ref --tokens tokens.json --image "$img"
"$TRAIN" "$e/benchmark.py" videonsa candidate "$VIDEO" v-opt --tokens tokens.json --image "$img"
"$TRAIN" "$e/compare.py" m-ref m-opt >mamba.csv
"$TRAIN" "$e/compare.py" v-ref v-opt >video.csv
"$TRAIN" "$e/score_history.py" "$MAMBA" m-ref/*-1.json --out m-score
"$TRAIN" "$e/score_history.py" "$VIDEO" v-ref/*-1.json --out v-score --image "$img"
```

Use --sizes 16x128 for a smoke run. Each size runs once for warmup and three times for measurement. The timer covers generation from prepared token IDs and an in-memory image to host output IDs, including image preprocessing, prefill, decoding and device synchronization. It excludes model initialization, tokenization, image file I/O, detokenization and HTTP transport. VideoNSA counts N text tokens plus 234 image tokens on input. Each run generates exactly N tokens per row, ignoring EOS.

The CSV compares median batch times in milliseconds. Reduction is 100 × (1 − candidate / reference). No request-level TTFT or latency percentiles can be inferred. Exact row counts measure free-running greedy equality. The separate score_history utility checks next-token agreement with a shared past. It never supplies tokens to timed runs. BF16 rounding may cause early divergence and a high next-token agreement rate does not guarantee matching full answers.
