"""Microbenchmark for the Gemma 4 final-logit softcap.

The C500 operator profile has no ``Tanh``, so the model evaluates
``cap*tanh(x/cap) == 2*cap*sigmoid(2*x/cap) - cap`` in place using
``Mul -> Sigmoid -> Mul -> Add``.  This script compares that path with the
naive out-of-place form and with vLLM's in-place ``div_.tanh_().mul_`` at the
real vocabulary width (262144), measuring latency and logits-sized
allocations -- the metric that matters for a wide-vocab LM head.

Run: ``python test/bench/bench_gemma4_unified_softcap.py``
"""

import argparse
import json
import statistics

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

CAP = 30.0
VOCAB = 262144

if _HAS_TRITON:

    @triton.jit
    def _softcap_kernel(x_ptr, cap, n_elements, BLOCK: tl.constexpr):
        """SGLang-style single-pass fused softcap (in place, fp32 math).

        Uses tanh(z) = (e^{2z}-1)/(e^{2z}+1); the single-exponential form
        saturates cleanly, unlike the symmetric exp(z)/exp(-z) form.
        """
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        e = tl.exp(2.0 * (x / cap))
        y = ((e - 1.0) / (e + 1.0)) * cap
        tl.store(x_ptr + offsets, y.to(tl.bfloat16), mask=mask)


def _time_call(fn, device, warmup, iterations, repeat):
    samples = []
    for _ in range(warmup):
        fn()
    for _ in range(repeat):
        if device.type == "cuda":
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            torch.cuda.synchronize()
            start.record()
            for _ in range(iterations):
                fn()
            end.record()
            torch.cuda.synchronize()
            samples.append(start.elapsed_time(end) * 1e3 / iterations)
        else:
            import time

            t0 = time.perf_counter_ns()
            for _ in range(iterations):
                fn()
            samples.append((time.perf_counter_ns() - t0) / iterations)
    return {
        "unit": "us/call",
        "min": min(samples),
        "median": statistics.median(samples),
        "max": max(samples),
    }


def _peak_bytes(fn, device):
    if device.type != "cuda":
        return None
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - before


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--vocab", type=int, default=VOCAB)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()

    device = torch.device(args.device)
    dtype = torch.bfloat16
    x0 = torch.randn((1, args.vocab), dtype=dtype, device=device) * 10
    two_over_cap = torch.tensor(2.0 / CAP, dtype=dtype, device=device)
    two_cap = torch.tensor(2.0 * CAP, dtype=dtype, device=device)
    neg_cap = torch.tensor(-CAP, dtype=dtype, device=device)

    def naive(x):
        # Allocates logits/cap, tanh, and result (three logits-sized tensors).
        return CAP * torch.tanh(x / CAP)

    def vllm_style(x):
        return x.div(CAP).tanh_().mul_(CAP)

    def shipped(x):
        # In place, four passes, no logits-sized temporaries.
        x.mul_(two_over_cap).sigmoid_().mul_(two_cap).add_(neg_cap)
        return x

    ref = CAP * torch.tanh(x0.float() / CAP)
    candidates = [
        ("naive", naive),
        ("vllm_inplace", vllm_style),
        ("shipped_inplace", shipped),
    ]
    if _HAS_TRITON and device.type == "cuda":

        def fused_triton(x):
            _softcap_kernel[(triton.cdiv(x.numel(), 1024),)](
                x, CAP, x.numel(), BLOCK=1024
            )
            return x

        candidates.append(("sglang_fused_triton", fused_triton))

    results = {}
    for name, fn in candidates:
        buf = x0.clone()
        results[name] = {
            **_time_call(
                lambda: fn(buf), device, args.warmup, args.iterations, args.repeat
            ),
            "peak_allocated_bytes": _peak_bytes(lambda: fn(buf.clone()), device),
            "max_abs_err_vs_fp64": float((fn(x0.clone()).float() - ref).abs().max()),
        }

    print(
        json.dumps(
            {"vocab": args.vocab, "dtype": str(dtype), "results": results},
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
