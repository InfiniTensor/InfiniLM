# Ascend 910B3 speech benchmark

Single card, BF16, TP1. CANN 9.0.1, torch 2.10, vLLM 0.25.1 with vLLM-Ascend, Transformers 5.14.1. See [the runbook](README.md) for the prompts, timing rules and commands.

Cells show vLLM median batch latency divided by InfiniLM median batch latency. Rows are simultaneous requests. Columns are total input tokens. Each linked CSV also contains five timings per backend in milliseconds, mean and median comparisons, output token throughput and a first-row token check up to EOS.

## Qwen3-ASR-1.7B

### Prefix reuse disabled

[Raw measurements](results/q-0.csv) · 35/35 median wins · 1.380× geometric mean · 35/35 mean wins · 35/35 first rows identical through the transcript.

| Batch | 256 | 512 | 1024 | 2048 | 4096 |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.833 | 1.757 | 1.626 | 1.407 | 1.292 |
| 2 | 1.896 | 1.774 | 1.661 | 1.434 | 1.269 |
| 4 | 1.791 | 1.685 | 1.478 | 1.276 | 1.216 |
| 8 | 1.585 | 1.449 | 1.432 | 1.189 | 1.132 |
| 16 | 1.555 | 1.355 | 1.266 | 1.127 | 1.123 |
| 32 | 1.509 | 1.287 | 1.161 | 1.138 | 1.147 |
| 64 | 1.445 | 1.165 | 1.165 | 1.160 | 1.162 |

### In-batch prefix reuse

[Raw measurements](results/q-1.csv) · 35/35 median wins · 1.451× geometric mean · 35/35 mean wins · 35/35 first rows identical through the transcript.

| Batch | 256 | 512 | 1024 | 2048 | 4096 |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.656 | 1.597 | 1.544 | 1.381 | 1.238 |
| 2 | 1.667 | 1.592 | 1.511 | 1.371 | 1.249 |
| 4 | 1.561 | 1.492 | 1.406 | 1.285 | 1.266 |
| 8 | 1.538 | 1.482 | 1.346 | 1.279 | 1.281 |
| 16 | 1.537 | 1.553 | 1.464 | 1.431 | 1.220 |
| 32 | 1.523 | 1.470 | 1.515 | 1.385 | 1.408 |
| 64 | 1.587 | 1.508 | 1.552 | 1.512 | 1.551 |

### HTTP checks

| Synthetic sample | Segments | Audio s | Wall s | Real time factor | Character edits |
|---|---:|---:|---:|---:|---:|
| meeting.wav | 3 | 17.76 | 0.512 | 0.0288 | 3/145 (2.07%) |
| meeting_long.wav | 12 | 71.04 | 2.041 | 0.0287 | 12/580 (2.07%) |

| Requests | Successful | Batch wall s | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 1 | 0.096 | 95.3 | 95.3 |
| 8 | 8 | 0.343 | 333.1 | 341.5 |
| 32 | 32 | 0.896 | 577.7 | 860.5 |
| 64 | 64 | 1.343 | 742.7 | 1239.4 |

The service returned the following text for the short synthetic meeting.

> Good morning, everyone. The project meeting starts at nine. Please review the budget today. I will send the report on Friday. The next meeting is on Monday. 今天的会议讨论项目进度，请大家先齐步提交报告。

## FireRedASR2-LLM

### Prefix reuse disabled

[Raw measurements](results/f-0.csv) · 35/35 median wins · 1.153× geometric mean · 35/35 mean wins · 30/35 first rows identical through the transcript.

| Batch | 256 | 512 | 1024 | 2048 | 4096 |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.123 | 1.103 | 1.069 | 1.039 | 1.032 |
| 2 | 1.239 | 1.176 | 1.129 | 1.080 | 1.042 |
| 4 | 1.199 | 1.154 | 1.116 | 1.074 | 1.033 |
| 8 | 1.303 | 1.234 | 1.149 | 1.094 | 1.031 |
| 16 | 1.425 | 1.293 | 1.150 | 1.085 | 1.033 |
| 32 | 1.451 | 1.305 | 1.160 | 1.088 | 1.034 |
| 64 | 1.508 | 1.327 | 1.175 | 1.087 | 1.042 |

### In-batch prefix reuse

[Raw measurements](results/f-1.csv) · 35/35 median wins · 1.183× geometric mean · 35/35 mean wins · 29/35 first rows identical through the transcript.

| Batch | 256 | 512 | 1024 | 2048 | 4096 |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.078 | 1.062 | 1.023 | 1.017 | 1.013 |
| 2 | 1.102 | 1.054 | 1.029 | 1.008 | 1.001 |
| 4 | 1.115 | 1.076 | 1.048 | 1.031 | 1.029 |
| 8 | 1.187 | 1.177 | 1.095 | 1.073 | 1.004 |
| 16 | 1.202 | 1.241 | 1.210 | 1.149 | 1.065 |
| 32 | 1.190 | 1.338 | 1.316 | 1.296 | 1.219 |
| 64 | 1.579 | 1.877 | 1.821 | 1.745 | 1.650 |

### HTTP checks

| Synthetic sample | Segments | Audio s | Wall s | Real time factor | Character edits |
|---|---:|---:|---:|---:|---:|
| meeting.wav | 3 | 17.76 | 0.794 | 0.0447 | 6/145 (4.14%) |
| meeting_long.wav | 12 | 71.04 | 3.197 | 0.0450 | 60/580 (10.34%) |

| Requests | Successful | Batch wall s | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 1 | 0.109 | 108.3 | 108.3 |
| 8 | 8 | 0.309 | 297.1 | 308.3 |
| 32 | 32 | 0.939 | 599.7 | 899.7 |
| 64 | 64 | 1.447 | 877.8 | 1343.2 |

The service returned the following text for the short synthetic meeting.

> good morning everyone the project meeting starts at nine please review the minutes today i will send the report on friday the next meeting is on monday 今天的会议讨论项目进度请大家星期五提交报告

## Scope

The HTTP checks used alternating Mandarin and English sample clips on loopback, a malformed request, and a synthetic bilingual meeting repeated four times. Character edits ignore case and punctuation. Segment boundaries were checked for coverage. These are smoke tests. They do not measure diarization, overlapping speech, far-field audio or sustained traffic.

Across all 140 points the geometric mean median speedup was 1.286×.
FireRed with reuse at 2 × 4096 took 865.658 ms vs 866.399 ms for vLLM.
That 0.09% difference is within plausible run-to-run variation. Treat the
three points within 1% as ties in practice. The two backends were timed in
separate processes on the same server with the same accelerator type.

On the first row, all five timed transcripts through EOS matched at 70/70
Qwen points and 59/70 FireRed points. In the remaining FireRed cases one
backend continued after "Monday" with "king's under way" while the other
stopped. Both directions occurred. The fixed 32-token timing comparison
does not demonstrate equal accuracy. FireRed also substituted "minutes"
for "budget" on the synthetic meeting. See the runbook for the effect of
long injected histories on short utterances.
