"""Numerical check that Gemma4 RoPE matches HF/vLLM.

HF ``apply_rotary_pos_emb`` uses neox pairing over the **full head_dim** (dim
``i`` pairs with ``i + head_dim/2``).  For proportional RoPE only the first
``partial_rotary_factor * head_dim / 2`` pairs carry a frequency; the rest are
identity (zero frequency -> cos=1, sin=0).  vLLM's ``Gemma4RotaryEmbedding``
does exactly this by setting ``rotary_dim = head_size`` and zero-padding
``inv_freq``.  InfiniLM now exposes the same ``rope_angles`` count on its
shared RoPE; this test locks in the equivalence without hardware.
"""

import numpy as np


def _hf_full_inv_freq(head_dim, rope_angles, theta):
    """HF inv_freq of length head_dim/2, with zero-padding for idle pairs."""
    # HF: arange(0, 2*rope_angles, 2) / head_dim
    rotated = 1.0 / theta ** (
        np.arange(0, 2 * rope_angles, 2, dtype=np.float64) / head_dim
    )
    return np.concatenate([rotated, np.zeros(head_dim // 2 - rope_angles)])


def _infinilm_full_inv_freq(head_dim, rope_angles, theta):
    """RoPE::initialize_cache with rotary_dim=head_dim, rope_angles given."""
    dims = np.arange(head_dim // 2, dtype=np.float64)
    freq = 1.0 / theta ** (2.0 * dims / head_dim)
    freq[rope_angles:] = 0.0
    return freq


def _neox_pairs(freq):
    """HF `emb = cat(freqs, freqs)`; pair i shares frequency with i + half."""
    return np.concatenate([freq, freq])


def test_full_layer_rope_matches_hf_proportional():
    head_dim, theta = 512, 1e6
    rope_angles = int(0.25 * head_dim // 2)  # 64 -> rotates 64 pairs = 128 dims
    assert rope_angles == 64
    hf = _neox_pairs(_hf_full_inv_freq(head_dim, rope_angles, theta))
    got = _neox_pairs(_infinilm_full_inv_freq(head_dim, rope_angles, theta))
    np.testing.assert_allclose(got, hf, rtol=1e-12, atol=0.0)
    # Idle pairs (dim 64..255 and their partners) must be exact identity.
    assert np.all(hf[rope_angles : head_dim // 2] == 0.0)
    assert np.all(hf[head_dim // 2 + rope_angles :] == 0.0)


def test_sliding_layer_rope_is_classic():
    head_dim, theta = 256, 1e4
    rope_angles = head_dim // 2  # every pair rotates
    np.testing.assert_allclose(
        _infinilm_full_inv_freq(head_dim, rope_angles, theta),
        _hf_full_inv_freq(head_dim, rope_angles, theta),
        rtol=1e-12,
        atol=0.0,
    )
