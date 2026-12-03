"""Numerical checks for the device-only final-logit softcap implementation.

The C500 operator profile has no ``Tanh``.  The model therefore evaluates

    cap * tanh(x / cap)  ==  2 * cap * sigmoid(2 * x / cap) - cap

with in-place ``Mul -> Sigmoid -> Mul -> Add`` passes.  This test locks in the
identity (including bf16 constant rounding) and the monotonicity that makes
the softcap unnecessary for greedy decoding, without needing an accelerator.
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
    # Mirror the four device passes. Constants are filled in the model dtype.
    two_over_cap = np.float32(2.0 / CAP).astype(dtype)
    two_cap = np.float32(2.0 * CAP).astype(dtype)
    neg_cap = np.float32(-CAP).astype(dtype)
    z = (x.astype(dtype) * two_over_cap).astype(dtype)
    s = _sigmoid(z).astype(dtype)
    return (s * two_cap).astype(dtype) + neg_cap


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
    # and vLLM's in-place `logits.div_(cap).tanh_().mul_(cap)` on bf16 logits.
    import torch

    def bf(a):
        return torch.tensor(a, dtype=torch.bfloat16).float().numpy()

    x = np.linspace(-60.0, 60.0, 1201, dtype=np.float32)
    xb = bf(x).astype(np.float64)
    two_over_cap = float(bf(np.float32(2.0 / CAP)))
    two_cap = float(bf(np.float32(2.0 * CAP)))
    neg_cap = float(bf(np.float32(-CAP)))
    z = bf((xb.astype(np.float32) * two_over_cap).astype(np.float32))
    s = bf(_sigmoid(z).astype(np.float32))
    got = bf((s * two_cap).astype(np.float32)).astype(np.float64) + neg_cap
    ref = _cap_reference(xb)
    np.testing.assert_allclose(got, ref, rtol=1e-2, atol=2e-1)


def test_softcap_is_monotonic_greedy_argmax_invariant():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(64, 262144)).astype(np.float32)
    assert np.array_equal(np.argmax(x, axis=-1), np.argmax(_cap_reference(x), axis=-1))
