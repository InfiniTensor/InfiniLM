import json
import tempfile
import unittest
from pathlib import Path

from infinilm import _core as infinicore
from infinilm.cache import StaticKVCacheConfig
from infinilm.distributed import DistConfig
from infinilm.infer_engine import InferEngine

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def tiny_config(max_position_embeddings=256):
    """A structurally faithful, small Gemma4-Unified text config."""
    return {
        "model_type": "gemma4_unified",
        "dtype": "float32",
        "tie_word_embeddings": True,
        "text_config": {
            "model_type": "gemma4_unified_text",
            "hidden_size": 64,
            "intermediate_size": 128,
            "vocab_size": 128,
            "num_hidden_layers": 6,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "global_head_dim": 32,
            "num_global_key_value_heads": 1,
            "attention_k_eq_v": True,
            "max_position_embeddings": max_position_embeddings,
            "rms_norm_eps": 1e-6,
            "sliding_window": 8,
            "layer_types": [
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "sliding_attention",
                "full_attention",
            ],
            "hidden_activation": "gelu_pytorch_tanh",
            "final_logit_softcapping": 30.0,
            "rope_parameters": {
                "sliding_attention": {
                    "rope_type": "default",
                    "rope_theta": 10000.0,
                },
                "full_attention": {
                    "rope_type": "proportional",
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1000000.0,
                },
            },
            "use_bidirectional_attention": "vision",
            "num_kv_shared_layers": 0,
            "use_double_wide_mlp": False,
            "attention_bias": False,
        },
    }


def tiny_vision_config():
    """A tiny config with the released encoder-free vision parameters."""
    config = tiny_config()
    config["image_token_id"] = 5
    config["boi_token_id"] = 3
    config["eoi_token_id"] = 4
    config["vision_config"] = {
        "model_type": "gemma4_unified_vision",
        "patch_size": 2,
        "model_patch_size": 4,
        "pooling_kernel_size": 2,
        "num_soft_tokens": 8,
        "mm_embed_dim": 64,
        "output_proj_dims": 64,
        "mm_posemb_size": 8,
        "rms_norm_eps": 1e-6,
    }
    return config


def tiny_audio_config():
    """A tiny config with the released encoder-free audio parameters."""
    config = tiny_config()
    config["audio_token_id"] = 5
    config["boa_token_id"] = 3
    config["eoa_token_index"] = 4
    config["audio_config"] = {
        "model_type": "gemma4_unified_audio",
        "audio_embed_dim": 64,
        "audio_samples_per_token": 8,
        "hidden_size": 64,
        "output_proj_dims": 64,
        "rms_norm_eps": 1e-6,
    }
    return config


def write_model_dir(directory, config):
    root = Path(directory)
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return root


class Gemma4UnifiedConfigTest(unittest.TestCase):
    def test_12b_fixture_structure(self):
        config = json.loads((FIXTURES / "config_12b.json").read_text())
        self.assertEqual(config["model_type"], "gemma4_unified")
        text = config["text_config"]
        self.assertEqual(text["model_type"], "gemma4_unified_text")
        self.assertEqual(text["num_hidden_layers"], 48)
        self.assertEqual(text["hidden_size"], 3840)
        self.assertEqual(text["intermediate_size"], 15360)
        self.assertEqual(text["num_attention_heads"], 16)
        self.assertEqual(text["num_key_value_heads"], 8)
        self.assertEqual(text["head_dim"], 256)
        self.assertEqual(text["global_head_dim"], 512)
        self.assertEqual(text["num_global_key_value_heads"], 1)
        self.assertTrue(text["attention_k_eq_v"])
        self.assertEqual(text["max_position_embeddings"], 262144)
        self.assertEqual(text["sliding_window"], 1024)
        self.assertEqual(text["final_logit_softcapping"], 30.0)
        self.assertEqual(text["use_bidirectional_attention"], "vision")
        self.assertEqual(text["num_kv_shared_layers"], 0)
        layer_types = text["layer_types"]
        self.assertEqual(len(layer_types), 48)
        self.assertEqual(layer_types[-1], "full_attention")
        for index, layer_type in enumerate(layer_types):
            expected = "full_attention" if (index + 1) % 6 == 0 else "sliding_attention"
            self.assertEqual(layer_type, expected)
        self.assertEqual(
            text["rope_parameters"]["sliding_attention"]["rope_type"], "default"
        )
        self.assertEqual(
            text["rope_parameters"]["full_attention"]["rope_type"], "proportional"
        )
        self.assertEqual(
            text["rope_parameters"]["full_attention"]["partial_rotary_factor"],
            0.25,
        )
        vision = config["vision_config"]
        self.assertEqual(vision["patch_size"], 16)
        self.assertEqual(vision["model_patch_size"], 48)
        self.assertEqual(vision["pooling_kernel_size"], 3)
        self.assertEqual(vision["num_soft_tokens"], 280)
        self.assertEqual(vision["mm_embed_dim"], 3840)
        self.assertEqual(vision["output_proj_dims"], 3840)
        self.assertEqual(vision["mm_posemb_size"], 1120)
        self.assertEqual(vision["rms_norm_eps"], 1e-6)
        self.assertEqual(config["image_token_id"], 258880)
        self.assertEqual(config["boi_token_id"], 255999)
        self.assertEqual(config["eoi_token_id"], 258882)
        audio = config["audio_config"]
        self.assertEqual(audio["audio_embed_dim"], 640)
        self.assertEqual(audio["audio_samples_per_token"], 640)
        self.assertEqual(audio["output_proj_dims"], 640)
        self.assertEqual(audio["rms_norm_eps"], 1e-6)
        self.assertEqual(config["audio_token_id"], 258881)
        self.assertEqual(config["boa_token_id"], 256000)
        self.assertEqual(config["eoa_token_index"], 258883)

    def _construct(self, max_position_embeddings=256, config=None):
        config = config or tiny_config(max_position_embeddings)
        with tempfile.TemporaryDirectory() as directory:
            root = write_model_dir(directory, config)
            engine = InferEngine(
                model_path=str(root),
                device=infinicore.device("cpu"),
                distributed_config=DistConfig(1),
                cache_config=StaticKVCacheConfig(max_batch_size=1, max_cache_len=32),
                attention_backend="default",
            )
            keys = engine.state_dict_keyname()
        return keys

    def test_tiny_engine_registers_and_builds_expected_tree(self):
        keys = self._construct()
        key_set = set(keys)
        self.assertIn("model.language_model.embed_tokens.weight", key_set)
        self.assertIn("model.language_model.norm.weight", key_set)
        self.assertIn("lm_head.weight", key_set)
        for layer in range(6):
            prefix = f"model.language_model.layers.{layer}"
            self.assertIn(prefix + ".layer_scalar", key_set)
            self.assertIn(prefix + ".input_layernorm.weight", key_set)
            self.assertIn(prefix + ".post_attention_layernorm.weight", key_set)
            self.assertIn(prefix + ".pre_feedforward_layernorm.weight", key_set)
            self.assertIn(prefix + ".post_feedforward_layernorm.weight", key_set)
            self.assertIn(prefix + ".self_attn.q_norm.weight", key_set)
            self.assertIn(prefix + ".self_attn.k_norm.weight", key_set)
            self.assertNotIn(prefix + ".self_attn.v_norm.weight", key_set)
        # Sliding layers use a separate V projection; full-attention layers
        # reuse the K projection and must not bind v_proj.
        self.assertIn("model.language_model.layers.0.self_attn.v_proj.weight", key_set)
        self.assertNotIn(
            "model.language_model.layers.5.self_attn.v_proj.weight", key_set
        )
        # Full-attention global heads are configured independently.
        self.assertEqual(
            len(
                [
                    key
                    for key in keys
                    if key.endswith("layers.5.self_attn.k_proj.weight")
                ]
            ),
            1,
        )

    def test_256k_context_config_is_accepted(self):
        keys = self._construct(max_position_embeddings=262144)
        self.assertIn("model.language_model.embed_tokens.weight", set(keys))

    def test_rejects_full_attention_as_last_layer(self):
        config = tiny_config()
        config["text_config"]["layer_types"][-1] = "sliding_attention"
        with tempfile.TemporaryDirectory() as directory:
            root = write_model_dir(directory, config)
            with self.assertRaises(Exception):
                InferEngine(
                    model_path=str(root),
                    device=infinicore.device("cpu"),
                    distributed_config=DistConfig(1),
                    cache_config=StaticKVCacheConfig(
                        max_batch_size=1, max_cache_len=32
                    ),
                    attention_backend="default",
                )

    def test_vision_engine_registers_expected_tree(self):
        key_set = set(self._construct(config=tiny_vision_config()))
        for key in (
            "model.vision_embedder.patch_ln1.weight",
            "model.vision_embedder.patch_ln1.bias",
            "model.vision_embedder.patch_dense.weight",
            "model.vision_embedder.patch_dense.bias",
            "model.vision_embedder.patch_ln2.weight",
            "model.vision_embedder.patch_ln2.bias",
            "model.vision_embedder.pos_embedding",
            "model.vision_embedder.pos_norm.weight",
            "model.vision_embedder.pos_norm.bias",
            "model.embed_vision.embedding_projection.weight",
        ):
            self.assertIn(key, key_set)
        self.assertNotIn("model.embed_vision.embedding_projection.bias", key_set)

    def test_rejects_vision_projection_size_mismatch(self):
        config = tiny_vision_config()
        config["vision_config"]["output_proj_dims"] = 32
        with self.assertRaises(Exception):
            self._construct(config=config)

    def test_rejects_non_divisible_patch_merge(self):
        config = tiny_vision_config()
        config["vision_config"]["model_patch_size"] = 5
        with self.assertRaises(Exception):
            self._construct(config=config)

    def test_audio_engine_registers_expected_tree(self):
        key_set = set(self._construct(config=tiny_audio_config()))
        self.assertIn("model.embed_audio.embedding_projection.weight", key_set)
        self.assertNotIn("model.embed_audio.embedding_projection.bias", key_set)

    def test_rejects_audio_projection_size_mismatch(self):
        config = tiny_audio_config()
        config["audio_config"]["audio_embed_dim"] = 32
        with self.assertRaises(Exception):
            self._construct(config=config)

    def test_rejects_audio_without_audio_token(self):
        config = tiny_audio_config()
        del config["audio_token_id"]
        with self.assertRaises(Exception):
            self._construct(config=config)


if __name__ == "__main__":
    unittest.main()
