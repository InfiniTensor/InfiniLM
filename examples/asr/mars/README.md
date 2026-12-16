# Speech transcription on Mars X203

This is the TP1 port of the [ASR example](../../../ASR.md) on
`pending/asr-nvidia61`. It supports Qwen3-ASR-1.7B (`q`) and the merged
FireRedASR2-LLM / Qwen2-7B-Instruct export (`f`). The audio encoder runs in
PyTorch with the HPCC CUDA bridge. InfiniLM runs the BF16 language decoder,
with InfiniOps and InfiniRT on the Mars device. The service listens only on
loopback. There is no multi-card or multi-node claim.

## Build

The tested host provides `pepe-dev` for compilation and `pepe` for device access.
Use a fresh host workspace with a recursive checkout in `$ASR_WORK/lm`.
The release image includes HPCC 3.9, Python 3.10, Torch 2.10 for Mars, Transformers
5.20.2 and vLLM-Mars 0.29.0. The build uses the image's CMake 3.31.6, Ninja,
xmake, GCC ABI 0 and htcc. Adjust the tool paths in the two build scripts for
other images. Use an empty staging location under an existing parent in the
development rootfs. On the host run

```bash
export ASR_WORK=/private/example/asr-example
export PEPE_ROOTFS=/opt/vllm-mars-0.29.0-rootfs
export STAGE=/home/example/mars-dev/asr-example
export HPCC_VISIBLE_DEVICES=0
G=$ASR_WORK/lm/examples/asr/mars
bash "$G/stage.sh"
bash "$G/install.sh"
```

The build copies the checkout without Git metadata, applies the single-process
InfiniCCL CMake patch only to that copy and uses the Mars operator selection
in InfiniOps. It does not replace the system runtime or change the checkout.

## Inputs and runtime

Set HPCC_VISIBLE_DEVICES to an idle card after checking `ht-smi`. Use
`$ASR_WORK/deps` for additional image-compatible packages. The test used
janus 2.1.1, soundfile 0.13.1, kaldi-native-fbank 1.23.3 and soxr 0.5.0.post1.
The image already provided NumPy, SciPy, requests, torchaudio and safetensors.
Keep the following under `$ASR_WORK/weights` and check the weight hashes
against the exporting machine before splitting.

* `models/Qwen3-ASR-1.7B/` contains the original model and tokenizer.
* `fire/` is the complete merged ASR export from `prepare.py f`, including
  `audio.safetensors` and the LLM shards. Do not merge the LoRA twice.
* `FireRedASR2S-main/assets/hello_{zh,en}.wav` are the two sample clips.
  `meeting.wav` and `meeting_long.wav` are the 16 kHz mono synthetic files
  made with [meeting.py](../meeting.py). Copy the same WAVs to compare runs.

```bash
R=$G/runtime.sh
pepe "source $R; python $G/../prepare.py q"
pepe "source $R; python $G/split_fire.py"
pepe "source $R; python $G/check_encoder.py"
for mode in 0 1; do
    pepe "source $R; INFINIOPS_MARS_CASCADE=$mode python $G/kv_check.py $ASR_WORK/kv_check.so"
done
pepe "source $R; python $G/../native.py q smoke"
pepe "source $R; python $G/../native.py f smoke"
```

The diagnostic adapter loads the built backend and checks random paged
attention against CPU FP32 softmax, including nonuniform lengths and page
aliases. Run the two modes in fresh processes. The opt-in is read when
the operator instance is created and captured.

## Test and serve

Start the server in one shell. In a second shell with the same exports run
the checks. Use `f` in place of `q` to serve FireRed. Stop the server before
starting a benchmark. The built-in HTTP test uses a temporary port.

```bash
pepe "source $R; python $G/../service.py q 18991"
# Second shell
pepe "source $R; python $G/../test_http.py 18991"
curl --fail --data-binary "@$ASR_WORK/weights/meeting.wav" http://127.0.0.1:18991/transcribe
```

For a full comparison run these sequentially on the same idle device.

```bash
export ASR_RESULTS=$ASR_WORK/results-mars
pepe "source $G/bench.sh q"
pepe "source $G/bench.sh f"
```

The matrix uses synchronous batches of 1 to 64 waveforms with a 12-second
meeting excerpt and a small per-row gain change. Input length includes
audio, prompt and synthetic history. Each request generates 32 greedy
tokens with EOS ignored. Each point runs one warmup and five measured
batches. The primary metric is the median batch latency ratio
(vLLM / InfiniLM). The CSV also contains means and all timed observations.
Timing includes the encoder and the decoder, excluding model load, WAV
file I/O and HTTP. Real HTTP tests use natural EOS and pause segmentation.

Mode 0 recomputes the history for each request. Mode 1 enables prefix
caching in vLLM and clears it before each batch. InfiniLM shares complete
read-only pages, copying a partial final page. For eligible decode shapes,
`INFINIOPS_MARS_CASCADE=1` checks common page IDs on each graph replay
and combines shared and private attention using FP32 log-sum-exp.
No audio embedding or transcription is reused across requests.

The Mars benchmark uses a prefill budget of 32768 tokens per iteration
and enables pre-transposition for the FireRed decoder when recomputing
history. Shared prefill uses the original weight layout for its smaller
matrices. To override both layouts set ASR_TRANSPOSE explicitly. Use
`ASR_TRANSPOSE=1` for the same FireRed layout when launching the service
directly. No offline prefix reuse is required for the service.
For a shorter regression pass use `ASR_FULL_GRID=0 ASR_REPEATS=2`.
See [the measurement notes](RESULTS.md) for the actual test conditions.

The default `ASR_FIRST=mars` computes the first row together with the prefix
except on the 3584-wide decoder with at least 16 rows and 2048 shared tokens.
For those batches the prefix runs separately so all suffixes can run together.
Use `ASR_FIRST=1` to always include the first suffix or `ASR_FIRST=0` to
prefill the prefix alone. These settings have no effect with sharing disabled.
