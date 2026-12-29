# Cambricon M9/M10 operator review harness

This optional example collects two small optimization paths from a frozen
MLU580-X4 evaluation stack:

- BF16/FP16 decode linear layers with a cached contiguous transposed weight.
- Contiguous B32/K1024 INT8 output projections using the measured BANG C
  per-token quantizer (mode 3), followed by the provider's GEMM and epilogue.

This is a **draft review harness**, not an automatically enabled native InfiniLM
backend. The evaluation stack used a generated InfiniCore C++ operator bridge;
current upstream uses a different native runtime. The examples therefore accept
an explicit SDK-compatible operator provider and do not change production
dispatch, submodule pins, or model loading.

## Files

| File | Purpose |
| --- | --- |
| `operators.py` | Reusable decode-layout and output-projection helpers |
| `kernels/m10_qdq_kernels_v5.mlu` | Quantization implementation used by the evaluation |
| `build_kernel.sh` | Build the optional `mtp_613` quantization library |
| `benchmark_projection.py` | Single-device eager/graph correctness and timing harness |
| `test_operators.py` | CPU checks for layout semantics and unsupported-input fallback |
| `VALIDATION.md` | Measurement scope, results, and remaining integration work |

The helpers require immutable inference weights. Rebuild
`TransposedDecodeLinear` after changing its weight. It uses the default linear
path for prefill, bias, noncontiguous inputs, and unsupported precision.
`Int8OutputProjection` only specializes MLU580-X4, BF16 inputs of shape
`[32, 1024]`, INT8 weights of shape `[4096, 1024]` or `[8192, 1024]`, and
contiguous FP32 scaling vectors. Other cases retain the provider's default path.
A kernel launch error is reported rather than silently retried.

## Dependencies

Use a matching Cambricon SDK, CNCC, PyTorch, and `torch_mlu` environment.
The standalone benchmark defaults to the SDK's `torch_mlu_ops` provider.
`--ops-module` may select another module exposing compatible
`scaled_quantize` and `scaled_matmul` signatures.

This benchmark-only Python provider choice is not a claim that the historical
whole-model InfiniLM candidate imported that module. Its operator calls went
through the C++ bridge, and that distinction remains part of the validation
record.

## Build and check

From the repository root:

```bash
bash examples/cambricon/m09_m10/build_kernel.sh /tmp/m09-m10-kernels
python -m unittest discover -s examples/cambricon/m09_m10 -p 'test_*.py'
```

The kernel target is `mtp_613`. `CNCC` and `NEUWARE_HOME` may override the
compiler and SDK installation. This build does not require an attached device.

## Device benchmark

```bash
python examples/cambricon/m09_m10/benchmark_projection.py \
  --library /tmp/m09-m10-kernels/libm10_qdq_v5.so \
  --output-features 8192 --output /tmp/fm-projection.json
```

Repeat with `--output-features 4096` for the other measured output width.
The default input is explicitly synthetic. A user-supplied CPU tensor fixture
may instead provide `x`, `sm`, `qw`, and `pcs`; use `--fixture` to load
it with `weights_only=True`. `--fixture-model` selects a named group of
captured shape dictionaries when using a grouped fixture.

The harness checks original, negated, zero, and alternating inputs bitwise,
including graph replay with changed smoothing coefficients. It warms up before
capture and alternates timing order across 30 groups of 16 graph calls.
Reported times are operator times, not whole-model throughput or framework
acceptance results. Fixture contents, model weights, device logs, and raw
profiling traces are not included in the repository.
