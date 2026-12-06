"""Numerical checks for the device-only final-logit softcap implementation.

The C500 operator profile has no ``Tanh``. The model therefore evaluates

    cap * tanh(x / cap)  ==  2 * cap * sigmoid(2 * x / cap) - cap

with in-place operations. The approximation has BF16 rounding differences
from HF. Monotonicity in real arithmetic does not justify skipping softcap
before greedy selection: BF16 rounding can change the tie break.
"""

import numpy as np

CAP = 30.0


def _sigmoid(z):
    # Stable across the logit range; matches device behaviour for large |z|.
    return np.where(
        z >= 0,
        1.0 / (1.0 + np.exp(-np.abs(z))),
        np.exp(-np.abs(z)) / (1.0 + np.exp(-np.abs(z))),
    )


def _cap_reference(x):
    return CAP * np.tanh(x / CAP)


def _cap_sigmoid(x, dtype=np.float32):
    # Mirror the staged device passes and their model-dtype rounding.
    inv_cap = np.float32(1.0 / CAP).astype(dtype)
    two = np.float32(2.0).astype(dtype)
    neg_one = np.float32(-1.0).astype(dtype)
    cap = np.float32(CAP).astype(dtype)
    z = (x.astype(dtype) * inv_cap).astype(dtype)
    z = (z * two).astype(dtype)
    s = _sigmoid(z).astype(dtype)
    t = (s * two).astype(dtype)
    t = (t + neg_one).astype(dtype)
    return (t * cap).astype(dtype)


def test_softcap_identity_fp32():
    x = np.concatenate(
        [
            np.linspace(-200.0, 200.0, 4001, dtype=np.float64),
            np.array([-1e6, -1000.0, -0.1, 0.0, 0.1, 1000.0, 1e6]),
        ]
    )
    got = _cap_sigmoid(x, dtype=np.float32).astype(np.float64)
    ref = _cap_reference(x)
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-4)


def test_softcap_identity_bf16_constants():
    # Use real bf16 rounding (round-to-nearest-even), matching the device dtype
    # and HF's `logits = tanh(logits / cap) * cap` on bf16 logits.
    import torch

    def bf(a):
        return torch.tensor(a, dtype=torch.bfloat16).float().numpy()

    x = np.linspace(-60.0, 60.0, 1201, dtype=np.float32)
    xb = bf(x).astype(np.float64)
    inv_cap = float(bf(np.float32(1.0 / CAP)))
    two = float(bf(np.float32(2.0)))
    neg_one = float(bf(np.float32(-1.0)))
    cap = float(bf(np.float32(CAP)))
    z = bf((xb.astype(np.float32) * inv_cap).astype(np.float32))
    z = bf((z.astype(np.float32) * two).astype(np.float32))
    s = bf(_sigmoid(z).astype(np.float32))
    t = bf((s.astype(np.float32) * two).astype(np.float32))
    t = bf((t.astype(np.float32) + neg_one).astype(np.float32))
    got = bf((t.astype(np.float32) * cap).astype(np.float32)).astype(np.float64)
    ref = (torch.tensor(x, dtype=torch.bfloat16) / CAP).tanh().mul(CAP).float().numpy()
    np.testing.assert_allclose(got, ref, rtol=1e-2, atol=2e-1)


def test_softcap_is_monotonic_greedy_argmax_invariant():
    # This property holds in real-valued arithmetic; finite-precision ties
    # can change argmax and must be checked separately.
    rng = np.random.default_rng(0)
    x = rng.normal(size=(64, 262144)).astype(np.float32)
    assert np.array_equal(np.argmax(x, axis=-1), np.argmax(_cap_reference(x), axis=-1))


def test_bf16_softcap_can_change_greedy_tie_break():
    import torch

    # Values from a C500 comparison: the smaller token id wins an HF tie.
    logits = torch.tensor([37.75, 38.0], dtype=torch.bfloat16)
    capped = (logits / CAP).tanh() * CAP
    assert logits.argmax().item() == 1
    assert capped[0] == capped[1]
    assert capped.argmax().item() == 0
