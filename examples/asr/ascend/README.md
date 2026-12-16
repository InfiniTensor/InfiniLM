# ASR on Ascend 910B3

The two models use a PyTorch NPU audio encoder and an InfiniLM BF16 decoder
with InfiniOps, InfiniRT and CANN. This example uses one device per process.
See [measurements](RESULTS.md) for raw timings and meeting checks.

## Build and inputs

Use a recursive checkout at $ASR_WORK/lm in an aarch64 CANN container.
The test image has CANN 9.0.1, Python 3.12, PyTorch 2.10, torch_npu
2.10.0.post2, Transformers 5.14.1, vLLM 0.25.1+empty and vLLM-Ascend
0.19.1rc2.dev1265+g50e0ce608. It also has the compiler toolchain, CMake,
Ninja, xmake, pybind11, torchaudio, scipy, requests and soundfile.
Add kaldi-native-fbank 1.24.0 to $ASR_WORK/deps if missing.
Use a private build tree. The CMake custom kernel build applies its bundled
patch inside the ops-transformer dependency.

```bash
export ASR_WORK=/path/to/workspace ASR_MODEL_ROOT=/path/to/models
export ASCEND_RT_VISIBLE_DEVICES=3  # choose a free card
source "$ASR_WORK/lm/examples/asr/ascend/runtime.sh"
bash "$G/build.sh"
bash "$G/check_kv.sh"
```

Place the original Qwen3-ASR-1.7B folder in ASR_MODEL_ROOT. In ASR_WORK
provide fire/ (merged FireRedASR2-LLM export with audio.safetensors),
qtext/ and ftext/ from the CUDA preparation step described in
[the original example](../../../ASR.md). The same weights work on all
three platforms. If starting with only the merged export, the decoder
views can be created with python "$E/prepare.py" q and python
"$E/mars/split_fire.py". Keep the original weights in place.

Place FireRedASR2S-main/assets/hello_{en,zh}.wav and the synthetic
meeting.wav and meeting_long.wav from [meeting.py](../meeting.py) in
ASR_WORK. Keep the waveform files identical across backends.

```bash
python "$G/limit_context.py" "$ASR_WORK" "$ASR_WEIGHT_ROOT"
for m in q f; do
    bash "$G/run.sh" "$m" service
    for mode in 0 1; do bash "$G/run.sh" "$m" matrix "$mode"; done
done
INFINILM_GRAPH_BATCH_SIZES=1,2,4,8,16 python "$E/service.py" q 18991
# From another shell in the same container
curl -fsS --data-binary @meeting.wav http://127.0.0.1:18991/transcribe
```

The context view caps the RoPE tables at 4352 positions (17 pages) and
symlinks untouched tensors. Use a fresh target directory. Checkpoints are
staged through writable host tensors for DMA. The graph sizes cover the
benchmark grid. The HTTP batcher groups equal lengths, up to 16 per batch.
It uses greedy EOS termination, no injected text and no encoder capture.

## Measurement protocol

Each point starts with one warmup followed by five synchronous batches.
Time starts at in-memory audio and ends with output tokens on the host.
There is no HTTP or file loading in these timings. Each row uses the first
12 seconds of meeting.wav with a small gain change. Chinese meeting notes
fill the remaining input budget. Each request generates 32 tokens even
after EOS. The first transcript check ends at EOS and covers row zero only.
The separate mixed-language batch check prints all eight rows.

Both backends run TP1 BF16. vLLM schedules up to 8192 tokens per iteration
and disables multimodal processor caching. Its FireRed launch imports a
scoped compatibility hook to register the feature extractor before
Transformers scans its lazy mapping. InfiniLM uses NZ projections, NPU
graphs, packed prefill up to 32768 tokens and 256-token KV pages. In reuse
mode, vLLM clears its prefix cache before each timed batch. InfiniLM computes
the first request once and shares only complete read-only text pages within
the batch. Short prefixes may have no complete pages. No audio features are
reused. The comparison covers these settings, including the different
scheduling limits. It is not a comparison of maximum attainable throughput.

For FireRed with prefix reuse the example also copies the prefix fragment
following the last full page to private pages with ACL device-to-device
copies, whenever at least one full page is shared. The stream is synchronized
before the suffix prefill. The other rows never share writable KV slots.
This run enables INFINIOPS_ASCEND_ASR_FAI=1 to launch grouped BF16 attention
directly with device lengths. For larger batches, each KV head gets a separate
task. The default CANN path uses a BSH view and updates the length-dependent
decode task on replay. The standalone KV test runs both modes on uneven
lengths and nonsequential pages against an FP32 reference.

## Profiling

On Qwen with 8 requests of 4096 tokens and 2 generated tokens, torch_npu
profiler reported 1199.5 ms summed kernel duration before and 697.2 ms
after materializing contiguous K/V once for scatter and attention.
Attention went from 509.8 to 169.6 ms and KV writes from 175.2 to 10.3 ms.
These single traces locate the bottleneck. They are separate from the
32-token end-to-end measurements.

## Limits

The synthetic history is a workload control. FireRed sometimes repeats
the injected notes in both frameworks. Qwen can return empty text for a
padded English greeting at 4096 input tokens. At 1024 input tokens 5 of
8 Qwen mixed rows agreed verbatim across prefix modes. Inspect punctuation
and casing as well as words. Use the HTTP endpoint without injected history
for transcription. The loopback demonstration requires separate access
control before any external deployment.
