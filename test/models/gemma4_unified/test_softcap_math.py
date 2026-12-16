"""Numerical checks for the device final-logit softcap implementation.

The model evaluates HF's staged ``tanh(x / cap) * cap`` as three device calls
``Div -> Tanh -> Mul`` in the model dtype. Staged BF16 rounding can create a
tie and change greedy argmax, so the cap must run for greedy decoding too.
"""

import numpy as np

CAP = 30.0


def test_softcap_is_monotonic_greedy_argmax_invariant():
    # Monotonicity preserves argmax in exact arithmetic; finite-precision ties
    # are checked separately below.
    rng = np.random.default_rng(0)
    x = rng.normal(size=(64, 262144)).astype(np.float32)
    capped = CAP * np.tanh(x / CAP)
    assert np.array_equal(np.argmax(x, axis=-1), np.argmax(capped, axis=-1))


def test_staged_bf16_softcap_matches_hf():
    import torch

    logits = torch.tensor(
        [-4000.0, -37.75, -1.0, 0.0, 1.0, 37.75, 38.0, 4000.0],
        dtype=torch.bfloat16,
    )
    cap = torch.tensor(CAP, dtype=torch.bfloat16)
    # Mirrors Div / Tanh / Mul in the model dtype.
    staged = ((logits / cap).tanh()) * cap
    reference = (logits / CAP).tanh() * CAP
    assert torch.equal(staged, reference)


def test_bf16_softcap_can_change_greedy_tie_break():
    import torch

    # Values from a C500 comparison: the smaller token id wins an HF tie.
    logits = torch.tensor([37.75, 38.0], dtype=torch.bfloat16)
    capped = (logits / CAP).tanh() * CAP
    assert logits.argmax().item() == 1
    assert capped[0] == capped[1]
    assert capped.argmax().item() == 0
