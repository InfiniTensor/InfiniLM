# .61 A100 speech inference

The source tree is a git archive of InfiniLM main with the revisions in results/manifest.txt.
Only the two patches in results and the ASR examples, scripts and reports are task changes.
The original Git working trees and downloaded models were left intact. No push.
The pinned InfiniOps standard NVIDIA dense sampling torch-free no-Marlin profile was used.
The Python frontend projects audio with PyTorch into the decoder input embedding space.
Only the asr_projected_prompt configuration enables the multimodal tensor-list bridge.
InfiniLM runs Qwen3 or Qwen2 on a single A100 in BF16 with paged FlashAttention and CUDA Graphs.
FireRed uses the original Conformer from FireRedASR2S (see LICENSE.FireRedASR2S), Kaldi
normalization and 196 merged rank-64 LoRA matrices scaled by 16/64.
FireRed does not need a second model download. No vLLM process serves native inference.

## Run inside pepe

    cd /data-aisoft/mechdancer/asr61
    source ~/.bashrc
    source env.sh
    export ASR_WEIGHT_ROOT=/tmp/asr61/weights
    curl -fsS http://127.0.0.1:18991/health
    curl -fsS --data-binary @meeting.wav http://127.0.0.1:18991/transcribe
    curl -fsS --data-binary @meeting.wav http://127.0.0.1:18992/transcribe
    python examples/asr/test_http.py 18991
    python examples/asr/load_http.py 18992
    python examples/asr/meeting_score.py 18991

The two listeners are already running in host-network pepe on loopback only.
Restart individual services when stopped with the following commands, one process per GPU.

    CUDA_VISIBLE_DEVICES=0 bash run_asr.sh service q 18991
    CUDA_VISIBLE_DEVICES=4 bash run_asr.sh service f 18992

Raw WAV body, max 128 MiB / 1 hour, up to eight channels. Converts to mono 16 kHz.
Prefer pauses of at least 700 ms and split continuous speech at 18-24 s. Segment boundaries are approximate.
No diarization, word timing or streaming. Max 384 generated tokens per segment.
Short requests of equal length can batch up to 16; the HTTP test uses up to 64 clients.
Internal testing endpoint, no authentication or service supervisor. Do not expose publicly.
Do not rely on automatic recovery after container replacement.

## Rebuild and prepare

Inside pepe, with the local .61 toolchain, pre-existing FlashInfer artifacts and CUDA 13.1:

    python -m pip install --no-deps -t /tmp/asrdeps kaldi-native-fbank==1.23.3 kaldiio==2.18.1 espeakng-loader==0.2.4
    bash build_asr.sh
    source env.sh
    export ASR_PREFIX=/tmp/asr61/python
    unset ASR_WEIGHT_ROOT

Use a fresh build prefix for rebuilds. Do not overwrite a live library. Both services use /tmp/asr-compact, an isolated copy with the rebuilt
_infinilm extension and InfiniOps shared library. For a fresh checkout, apply
results/InfiniLM.patch at the top level and results/InfiniOps.patch at the
InfiniOps submodule root before building. Keep examples/asr and the shell scripts.
The env script uses FLASHINFER_DISABLE_VERSION_CHECK=1 for the existing FlashInfer
0.6.13 and JIT cache 0.6.7+cu130 mismatch. The FireRed vLLM comparison has a
process-local AutoFeatureExtractor registration adaptation for Transformers 5.13.
No global packages changed. Run preparation only if the derived weights are missing.

    python examples/asr/prepare.py q
    python examples/asr/prepare.py f
    python examples/asr/meeting.py
    bash check_asr_ops.sh
    python examples/asr/diff_audio.py

The persistent qtext, ftext and fire directories are derived weights.
Unset ASR_WEIGHT_ROOT to load them directly over NFS. The optional local snapshot
/tmp/asr61/weights reduces cold-start I/O. Refresh after changing weights.

## Reproduce

Use an idle GPU for each process. Replace q with f for FireRed.

    CUDA_VISIBLE_DEVICES=1 bash run_asr.sh native q meeting > native.log 2>&1
    CUDA_VISIBLE_DEVICES=1 ASR_NO_TRACE=1 bash run_asr.sh vbench q meeting > baseline.log 2>&1
    python examples/asr/report.py baseline.log native.log comparison.csv

For the shared test prefix both benchmark commands with ASR_SHARE=1. vLLM prefix
cache is reset between rounds. InfiniLM shares full text KV pages within a batch
and copies the final partial page before adding individual audio. No audio cache.
Independent tests turn off sharing on both engines. Fixed 32 greedy tokens,
including tokens after EOS, on 12 s of synthesized meeting audio, slight gain
variation across requests, tokenized Chinese meeting history to reach exact
context lengths. Includes feature extraction, encoder, prefill and decode,
excludes file I/O, cold start and HTTP. This measures a closed batch, not sustained QPS.
One warmup plus two timed repeats per point. Each pair measured sequentially on the same A100,
single GPU per model. No significance claim for small differences.
Only first request tokens through EOS compared per point, not corpus accuracy.
vLLM 0.25.1, PyTorch 2.11, Transformers 5.13. Raw profiler traces under profile_q and profile_f.
Traces p2 and wp are Qwen B4 4096-token single-step operator probes, not service latency.

| Scenario | InfiniLM log | vLLM log | Matrix | GPU | Wins | Geometric mean |
|---|---|---|---|---:|---:|---:|
| Qwen independent | cq | revq | cq.csv | 1 | 12/12 | 1.158x |
| FireRed independent | cf | revf | cf.csv | 6 | 12/12 | 1.245x |
| Qwen shared | csq | revsq | csq.csv | 2 | 12/12 | 1.135x |
| FireRed shared | csf | revsf | csf.csv | 5 | 11/12 | 1.215x |

All files in the table are in results/ with extension .log or .csv. Ratio is
vLLM time divided by InfiniLM time. One shared point remains slower at 8 x 4096
on FireRed (749.23 vs 733.27 ms). Earlier logs are retained for comparison.
The other 47 points were faster. First-row transcripts through EOS matched for all 48.
Native uses up to 32768 prompt tokens per slice. vLLM uses 8192 per scheduler step.
GPU time includes all audio frontends. For variable length HTTP traffic encoder
graph capture is off. Native fixed-shape benchmarking captures one encoder shape
and copies fresh inputs on each replay. Decoder graphs are on for both.
The HTTP service has no history injection or sharing across requests.

## Changes and verification

- Projected prompts bypass the decode-only CPU graph lookup, avoiding a host copy.
- Full rectangular prefills use nonpaged attention and still populate the KV cache.
- An additional narrow graph handles eight rows with at most five 256-token pages.
- Shared mode processes the first full request, then shares only its text KV.
- The NVIDIA BF16 path uses specialized normalization, bias, gated activation,
  cache writes and an optional cuBLASLt plan tuned for SM80. Disable the plan with
  INFINIOPS_ASR_LT=0. No quantization. Native audio encoder graph is controlled
  by ASR_ENC_GRAPH. ASR_FIRST=0 switches to prefix-only initial prefill.
- results/biastest.log records the CUDA differential checks and results/encboth.log
  compares encoder output against reference feature paths. See rowsq and rowsf
  for an additional alternating padded English/Chinese batch. All eight normal
  rows passed. At 1024 Qwen differs on punctuation. At 4096 synthetic Chinese
  history Qwen returns empty text on the very short English clips in both modes.
  vLLM also emits EOS immediately after the transcript marker for all four
  English clips (mixv.log). Both services skip this synthetic history.
- results/http18991.log and http18992.log contain health, English and Chinese audio,
  invalid WAV, short and long meeting, timing and 105 HTTP requests per model.
  The last four lines use batch, successful count, wall time, median and P95 in seconds.
  The short meeting has 145 normalized alphanumeric characters. The long meeting
  repeats the same audio four times. Character edits ignore case, spaces and punctuation.
  Short/long errors for Qwen were 3/145 and 12/580. FireRed had 6/145 and 60/580.
  Both models recognized Friday, Monday and 报告 in all four repetitions. Review
  dates and budget details manually. This is synthetic smoke testing only.

The constrained native graph uses 17 pages of 256 tokens and tops out at 4352 tokens.
The engine uses pixel_values as a private transport, enabled only for the derived configs.
The ASR runners support same-length audio batches and the HTTP server groups by sample count.
The benchmark uses a fixed synthesized context. Serving does not accept arbitrary user prompts.
InfiniLM native decoders and InfiniOps kernels are used with Torch frontends. Build sources
are in this directory, not installed into other users' checkouts. Ruff passed on local ASR
code excluding the original third-party Conformer. clang-format was unavailable.
