# Mars X203 speech benchmark

Single card, BF16, TP1. HPCC 3.9.0 image, torch 2.10, vLLM-Mars 0.29.0, Transformers 5.20.2. See [the runbook](README.md) for the prompts, timing rules and commands.

Cells show vLLM median batch latency divided by InfiniLM median batch latency. Rows are simultaneous requests. Columns are total input tokens. Each linked CSV also contains five timings per backend in milliseconds, mean and median comparisons, output token throughput and a first-row token check up to EOS.

## Qwen3-ASR-1.7B

### Prefix reuse disabled

[Raw measurements](results/q-0.csv) · 35/35 median wins · 1.300× geometric mean · 34/35 mean wins · 35/35 first rows identical through the transcript.

| Batch | 256 | 512 | 1024 | 2048 | 4096 |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.574 | 1.526 | 1.429 | 1.353 | 1.252 |
| 2 | 1.754 | 1.639 | 1.494 | 1.377 | 1.209 |
| 4 | 1.631 | 1.484 | 1.345 | 1.198 | 1.150 |
| 8 | 1.573 | 1.540 | 1.257 | 1.185 | 1.116 |
| 16 | 1.456 | 1.317 | 1.159 | 1.115 | 1.089 |
| 32 | 1.407 | 1.242 | 1.123 | 1.094 | 1.074 |
| 64 | 1.362 | 1.185 | 1.099 | 1.081 | 1.073 |

Cases at or below parity on the mean were 4×2048 (0.9926×).

### In-batch prefix reuse

[Raw measurements](results/q-1.csv) · 35/35 median wins · 1.316× geometric mean · 34/35 mean wins · 35/35 first rows identical through the transcript.

| Batch | 256 | 512 | 1024 | 2048 | 4096 |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.454 | 1.403 | 1.319 | 1.276 | 1.185 |
| 2 | 1.484 | 1.434 | 1.368 | 1.288 | 1.176 |
| 4 | 1.387 | 1.347 | 1.267 | 1.187 | 1.097 |
| 8 | 1.296 | 1.244 | 1.199 | 1.140 | 1.116 |
| 16 | 1.251 | 1.248 | 1.243 | 1.237 | 1.206 |
| 32 | 1.266 | 1.297 | 1.329 | 1.344 | 1.418 |
| 64 | 1.488 | 1.516 | 1.518 | 1.582 | 1.694 |

Cases at or below parity on the mean were 4×4096 (0.8179×).

### HTTP checks

| Synthetic sample | Segments | Audio s | Wall s | Real time factor | Character edits |
|---|---:|---:|---:|---:|---:|
| meeting.wav | 3 | 17.76 | 0.345 | 0.0194 | 3/145 (2.07%) |
| meeting_long.wav | 12 | 71.04 | 1.333 | 0.0188 | 12/580 (2.07%) |

| Requests | Successful | Batch wall s | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 1 | 0.091 | 89.9 | 89.9 |
| 8 | 8 | 0.163 | 151.7 | 161.1 |
| 32 | 32 | 0.518 | 344.1 | 471.8 |
| 64 | 64 | 1.132 | 663.3 | 858.2 |

The service returned the following text for the short synthetic meeting.

> Good morning, everyone. The project meeting starts at nine. Please review the budget today. I will send the report on Friday. The next meeting is on Monday. 今天的会议讨论项目进度，请大家先齐步提交报告。

## FireRedASR2-LLM

### Prefix reuse disabled

[Raw measurements](results/f-0.csv) · 35/35 median wins · 1.293× geometric mean · 35/35 mean wins · 35/35 first rows identical through the transcript.

| Batch | 256 | 512 | 1024 | 2048 | 4096 |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.223 | 1.200 | 1.164 | 1.139 | 1.065 |
| 2 | 1.300 | 1.261 | 1.232 | 1.148 | 1.087 |
| 4 | 1.438 | 1.380 | 1.272 | 1.177 | 1.056 |
| 8 | 1.580 | 1.426 | 1.290 | 1.162 | 1.045 |
| 16 | 1.778 | 1.560 | 1.313 | 1.154 | 1.044 |
| 32 | 2.061 | 1.650 | 1.341 | 1.158 | 1.032 |
| 64 | 2.152 | 1.683 | 1.348 | 1.143 | 1.029 |

### In-batch prefix reuse

[Raw measurements](results/f-1.csv) · 35/35 median wins · 1.210× geometric mean · 33/35 mean wins · 35/35 first rows identical through the transcript.

| Batch | 256 | 512 | 1024 | 2048 | 4096 |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.193 | 1.150 | 1.126 | 1.099 | 1.057 |
| 2 | 1.131 | 1.120 | 1.101 | 1.067 | 1.022 |
| 4 | 1.152 | 1.098 | 1.056 | 1.039 | 1.028 |
| 8 | 1.194 | 1.155 | 1.079 | 1.034 | 1.017 |
| 16 | 1.285 | 1.257 | 1.175 | 1.087 | 1.006 |
| 32 | 1.381 | 1.351 | 1.307 | 1.213 | 1.097 |
| 64 | 1.932 | 1.845 | 1.826 | 1.851 | 1.595 |

Cases at or below parity on the mean were 4×2048 (0.9855×), 8×2048 (0.8941×).

### HTTP checks

| Synthetic sample | Segments | Audio s | Wall s | Real time factor | Character edits |
|---|---:|---:|---:|---:|---:|
| meeting.wav | 3 | 17.76 | 0.591 | 0.0333 | 6/145 (4.14%) |
| meeting_long.wav | 12 | 71.04 | 2.377 | 0.0335 | 60/580 (10.34%) |

| Requests | Successful | Batch wall s | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 1 | 0.077 | 76.4 | 76.4 |
| 8 | 8 | 0.231 | 207.2 | 216.2 |
| 32 | 32 | 0.637 | 398.0 | 602.8 |
| 64 | 64 | 1.146 | 697.6 | 1026.7 |

The service returned the following text for the short synthetic meeting.

> good morning everyone the project meeting starts at nine please review the minutes today i will send the report on friday the next meeting is on monday 今天的会议讨论项目进度请大家星期五提交报告

## Scope

The HTTP checks used alternating Mandarin and English sample clips on loopback, a malformed request, and a synthetic bilingual meeting repeated four times. Character edits ignore case and punctuation. Segment boundaries were checked for coverage. These are smoke tests. They do not measure diarization, overlapping speech, far-field audio or sustained traffic.

Qwen occasionally transcribes the Chinese weekday incorrectly. A separate mixed-batch stress test with 4096 tokens of synthetic Mandarin history produced empty English transcripts in both InfiniLM and vLLM. The HTTP service does not inject this artificial history.

## Configuration and checks

All matrix runs used one Mars X203 with 64 GiB. vLLM-Mars used 8192 scheduled tokens, a maximum length of 4352, 64 sequences, memory utilization 0.82 and no multimodal processor cache. InfiniLM used up to 32768 tokens per prefill slice. The two engines used the same audio, tokenizer history, BF16 weights and generation budget. This compares the tested engine configurations. It does not establish a best possible vLLM configuration. The vLLM measurements were retained throughout tuning. Near-parity differences can be smaller than run-to-run variation.

In the initial FireRed shared-prefix sweep 29 of 35 medians beat vLLM. The follow-up uses the original decoder weight layout for shared prefill, split shared and private attention for grouped-query decoding, and an equal-length encoder path with pointwise linear projections and fused SiLU. On a 16-row 12-second batch the isolated encoder median dropped from about 124 ms to 84 ms. In the FP32 reference checks all 92 KV cases passed across both cache modes with maximum absolute error below 0.00487. Seven encoder input lengths matched the original shapes with flattened cosine similarity above 0.99993. BF16 outputs can differ.

FireRed sometimes recognized “budget” as “minutes”. Its longer meeting check had 60 character edits, up from 59 before encoder tuning. In an eight-row mixed-language batch the two FireRed cache modes returned identical text on all rows at both 1024 and 4096 tokens.

The shared-path regression check at 16 concurrent requests and 4096 input tokens returned all 16 Mandarin and English texts identically with reuse on and off. The benchmark separately checks only the first row of each timed batch. Reaching a fixed output length does not measure transcription quality.

Across 140 points, the geometric mean speedup was 1.279× on median latency and 1.261× on mean latency. All 140 medians and 136 means favored InfiniLM. The closest median was FireRed shared prefill at 16 × 4096 with 1012.631 ms versus 1019.014 ms, a near tie at 1.0063×. Treat these as observations on this machine. No confidence interval was estimated. All 700 timed first-row transcript token comparisons matched up to EOS or the 32-token cutoff.
