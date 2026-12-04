# Validation and migration boundary

## Checks on this review branch

- Five CPU unit tests exercise decode-layout semantics, dtype/bias fallback,
  noncontiguous input, immutable weight preservation, and the CPU projection
  fallback without loading an MLU library.
- The quantization library compiles with CNCC 5.7.6 for `mtp_613`.
- Ruff and the repository's ClangFormat configuration are applied to the new
  files only.
- Freshly compiled kernel and extracted helpers were revalidated on one allocated
  MLU580-X4 card. Both captured output-projection shapes passed eager and graph
  bitwise checks, including changed smoothing coefficients.
- The BF16/FP16 decode-layout helper passed device and graph-replay checks with
  `rtol=0.02` and `atol=0.002` for the small operator fixtures. This is not
  a model-level ULP or quality guarantee.

The fresh, single-process graph measurements (30 groups, 16 calls per group)
were 10.338/10.079 us for the default/split width-4096 projection and
14.490/14.062 us for width 8192. These compare the new helper with the already
fast SDK path, not with the historical slow hand-fused implementation.
`VALIDATION_SUMMARY.json` records the compact result without private fixtures.

These examples are not connected to the current native model forward paths.
No claim is made that a checkout of this branch reproduces the complete
historical model stack or that its service/model-level tests have passed.

## Historical evaluation scope (2026-11-30)

Hardware: eight MLU580-X4 cards. The output projection uses BF16 activations,
INT8 weights, and FP32 token/channel scales. The standalone projection cases are
`[32, 1024] x [4096, 1024]` and `[32, 1024] x [8192, 1024]`.

The original graph replay experiment used 30 alternating groups of 16 calls:

| Projection | Hand-fused projection | Split quantization + SDK GEMM |
| --- | ---: | ---: |
| Qwen output width 4096 | 27.535 us | 10.248 us |
| FM9G output width 8192 | 52.377 us | 14.250 us |

Both split paths retain two kernels. A lower launch count alone did not
compensate for the slower matrix implementation in the hand-fused path.

The original full-model candidate, including other optimizations not ported
here, recorded the following host wall times at B32 with 32 generated tokens
per request, two warmups, and 30 measured rounds per arm:

| Model / independent pair | vLLM mean ms | InfiniLM mean ms | Qualification |
| --- | ---: | ---: | --- |
| FM9G W8A8 / 1 | 1229.291 | 905.633 | Baseline/candidate round CV below 3% |
| FM9G W8A8 / 2 | 1380.230 | 916.717 | Diagnostic: profiling during candidate warmup |
| Qwen3-235B mixed quant / 1 | 1404.703 | 961.076 | Baseline round CV 3.834%, above the limit |
| Qwen3-235B mixed quant / 2 | 1369.740 | 962.068 | Baseline/candidate round CV below 3% |

Each arm passed 960/960 declared answer checks. New/old InfiniLM candidate token
and score arrays matched; this is not a claim of cross-framework bitwise
log-probability equality. Baseline drift and the insufficient independent-pair
count prevent treating these numbers as final acceptance results.

The original M9 decode layout was measured with FM9G BF16/FP16. The four-MatMul
replay aggregate improved about 5.92%/5.94%, below the 12% target. Its replay
batch differs from the B8 full-model workload. Those results must not be
combined into a single configuration's acceptance claim.

## Remaining work

- Integrate the reviewed choices with the current native tensor/runtime and
  InfiniOps provider interfaces, rather than importing the old generated bridge.
- Validate all affected native model, service, prefill, decode, graph and fallback
  paths after that integration.
- Improve and attribute the remaining M9 MatMul and M10 quantization/dequantization
  paths; whole-model INT8 throughput does not establish the separate 15%
  quantization/dequantization requirement.
- Stabilize the default-platform baseline and complete five fixed, unprofiled,
  independent process pairs.
- Keep raw model fixtures, logs, score arrays and traces in the separate
  evaluation delivery. They are intentionally not included in this PR.
