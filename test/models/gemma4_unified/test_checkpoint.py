"""Checkpoint remap / key-set checks for gemma4_unified.

These are pure-Python tests of the remapping contract documented in
python/infinilm/gemma4_unified_remap.py.  Tensor operations are injected as
plain callables, so no infinicore / torch / GPU is required.  Together they
pin the four Gemma-family rules that make the real 677-tensor checkpoint load
into the 48-layer model.
"""

import unittest

from _remap_loader import load_remap_module

remap = load_remap_module()


class _T:
    """Minimal tensor stand-in supporting + and * with recorded operations."""

    def __init__(self, tag):
        self.tag = tag

    def __add__(self, other):
        return _T(f"({self.tag}+{other})")

    def __mul__(self, other):
        return _T(f"({self.tag}*{other:.4f})")

    def __repr__(self):
        return self.tag


class ClassifyKeyTest(unittest.TestCase):
    def test_rmsnorm_weights_are_kept_unchanged(self):
        # Gemma4UnifiedRMSNorm applies `weight` directly (no +1 offset).
        for key in (
            "model.language_model.layers.0.input_layernorm.weight",
            "model.language_model.layers.3.self_attn.q_norm.weight",
            "model.norm.weight",
        ):
            self.assertEqual(remap.classify_key(key), "keep", key)

    def test_embeddings_are_classified_scale_emb(self):
        self.assertEqual(remap.classify_key("model.embed_tokens.weight"), "scale_emb")
        self.assertEqual(
            remap.classify_key("model.language_model.embed_tokens.weight"),
            "scale_emb",
        )

    def test_scale_free_norms_are_not_shifted(self):
        for key in (
            "model.language_model.layers.0.self_attn.v_norm.weight",
            "model.multi_modal_projector.embedding_pre_projection_norm.weight",
        ):
            self.assertEqual(remap.classify_key(key), "scale_free", key)

    def test_ordinary_weights_pass_through(self):
        self.assertEqual(
            remap.classify_key("model.language_model.layers.0.self_attn.q_proj.weight"),
            "keep",
        )


class RemapTest(unittest.TestCase):
    def test_norm_weights_pass_through_without_add_one(self):
        state = {
            "model.norm.weight": _T("n"),
            "model.layers.0.self_attn.v_norm.weight": _T("v"),
        }
        called = []
        out = remap.remap(state, add_one=lambda t: called.append(t) or t)
        self.assertEqual(repr(out["model.norm.weight"]), "n")
        self.assertEqual(repr(out["model.layers.0.self_attn.v_norm.weight"]), "v")
        self.assertEqual(called, [])

    def test_embed_scaled_by_sqrt_hidden(self):
        import math

        state = {"model.embed_tokens.weight": _T("e")}
        out = remap.remap(
            state,
            config={"text_config": {"hidden_size": 3840}},
            scale=lambda t, f: t * f,
        )
        self.assertEqual(
            repr(out["model.embed_tokens.weight"]),
            f"(e*{math.sqrt(3840):.4f})",
        )

    def test_embed_without_hidden_raises(self):
        with self.assertRaises(ValueError):
            remap.remap({"model.embed_tokens.weight": _T("e")})

    def test_keeps_keys_without_inventing_missing_projections(self):
        state = {
            "model.layers.5.self_attn.q_proj.weight": _T("q"),
            "model.layers.5.self_attn.k_proj.weight": _T("k"),
        }
        out = remap.remap(state)
        self.assertEqual(set(out), set(state))  # no v_proj invented


class KeySetValidationTest(unittest.TestCase):
    def test_missing_kv_shared_and_k_eq_v_are_expected(self):
        prefix = "model.language_model."
        model_keys = {
            f"{prefix}layers.5.self_attn.k_proj.weight",
            f"{prefix}layers.5.self_attn.v_proj.weight",
            f"{prefix}layers.11.self_attn.v_proj.weight",
            f"{prefix}layers.0.self_attn.q_proj.weight",
        }
        checkpoint_keys = {f"{prefix}layers.0.self_attn.q_proj.weight"}
        missing, unexpected = remap.validate_key_set(
            model_keys,
            checkpoint_keys,
            kv_shared_layers=(5,),
            k_eq_v_layers=(11,),
        )
        self.assertEqual(missing, [])
        self.assertEqual(unexpected, [])

    def test_genuinely_missing_key_is_reported(self):
        key = "model.language_model.layers.0.self_attn.q_proj.weight"
        missing, unexpected = remap.validate_key_set({key}, set())
        self.assertEqual(missing, [key])
        self.assertEqual(unexpected, [])


if __name__ == "__main__":
    unittest.main()
