import json
import tempfile
import unittest
from pathlib import Path

import torch
from infinilm import _core as infinicore
from infinilm.cache import StaticKVCacheConfig
from infinilm.distributed import DistConfig
from infinilm.infer_engine import InferEngine
from infinilm.modeling_utils import (
    _remap_gemma4_unified,
    load_model_state_dict_by_file,
)
from safetensors.torch import save_file


def tiny_config():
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
            "max_position_embeddings": 256,
            "rms_norm_eps": 1e-6,
            "sliding_window": 8,
            "layer_types": ["sliding_attention"] * 5 + ["full_attention"],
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


def build_engine(root):
    return InferEngine(
        model_path=str(root),
        device=infinicore.device("cpu"),
        distributed_config=DistConfig(1),
        cache_config=StaticKVCacheConfig(max_batch_size=1, max_cache_len=32),
        attention_backend="default",
    )


class Gemma4UnifiedCheckpointTest(unittest.TestCase):
    def test_remapper_keeps_text_and_drops_media_for_text_stage(self):
        state = {
            "model.language_model.embed_tokens.weight": torch.zeros(1),
            "model.language_model.layers.0.layer_scalar": torch.zeros(1),
            "model.vision_embedder.fake.weight": torch.zeros(1),
            "model.audio_embedder.fake.weight": torch.zeros(1),
        }
        result = _remap_gemma4_unified(state, {"model_type": "gemma4_unified"})
        self.assertEqual(
            set(result),
            {
                "model.language_model.embed_tokens.weight",
                "model.language_model.layers.0.layer_scalar",
            },
        )

    def test_remapper_keeps_vision_weights_and_drops_audio(self):
        state = {
            "model.language_model.embed_tokens.weight": torch.zeros(1),
            "model.vision_embedder.patch_ln1.weight": torch.zeros(1),
            "model.vision_embedder.pos_embedding": torch.zeros(1),
            "model.embed_vision.embedding_projection.weight": torch.zeros(1),
            "model.audio_embedder.fake.weight": torch.zeros(1),
        }
        result = _remap_gemma4_unified(
            state,
            {
                "model_type": "gemma4_unified",
                "vision_config": {"mm_embed_dim": 64},
            },
        )
        self.assertEqual(
            set(result),
            {
                "model.language_model.embed_tokens.weight",
                "model.vision_embedder.patch_ln1.weight",
                "model.vision_embedder.pos_embedding",
                "model.embed_vision.embedding_projection.weight",
            },
        )

    def test_remapper_keeps_audio_weights(self):
        state = {
            "model.language_model.embed_tokens.weight": torch.zeros(1),
            "model.embed_audio.embedding_projection.weight": torch.zeros(1),
            "model.audio_embedder.fake.weight": torch.zeros(1),
            "model.vision_embedder.fake.weight": torch.zeros(1),
        }
        result = _remap_gemma4_unified(
            state,
            {
                "model_type": "gemma4_unified",
                "audio_config": {"output_proj_dims": 640},
            },
        )
        self.assertEqual(
            set(result),
            {
                "model.language_model.embed_tokens.weight",
                "model.embed_audio.embedding_projection.weight",
            },
        )

    def test_remapper_keeps_both_vision_and_audio_weights(self):
        state = {
            "model.vision_embedder.patch_ln1.weight": torch.zeros(1),
            "model.embed_vision.embedding_projection.weight": torch.zeros(1),
            "model.embed_audio.embedding_projection.weight": torch.zeros(1),
        }
        result = _remap_gemma4_unified(
            state,
            {
                "model_type": "gemma4_unified",
                "vision_config": {"mm_embed_dim": 64},
                "audio_config": {"output_proj_dims": 640},
            },
        )
        self.assertEqual(
            set(result),
            {
                "model.vision_embedder.patch_ln1.weight",
                "model.embed_vision.embedding_projection.weight",
                "model.embed_audio.embedding_projection.weight",
            },
        )

    def test_tiny_audio_checkpoint_loads(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(tiny_audio_config()))
            engine = build_engine(root)
            state = engine.state_dict()[0]
            self.assertIn("model.embed_audio.embedding_projection.weight", state)
            tensors = {
                name: torch.zeros(tuple(tensor.shape), dtype=torch.float32)
                for name, tensor in state.items()
                if name != "lm_head.weight"
            }
            save_file(tensors, str(root / "model.safetensors"))
            load_model_state_dict_by_file(engine, str(root), dtype=infinicore.float32)

    def test_tiny_vision_checkpoint_loads(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(tiny_vision_config()))
            engine = build_engine(root)
            state = engine.state_dict()[0]
            self.assertIn("model.vision_embedder.patch_dense.weight", state)
            self.assertIn("model.embed_vision.embedding_projection.weight", state)
            tensors = {
                name: torch.zeros(tuple(tensor.shape), dtype=torch.float32)
                for name, tensor in state.items()
                if name != "lm_head.weight"
            }
            # The released checkpoint also carries audio tensors; they are not
            # part of the image+text phase and must be ignored.
            tensors["model.audio_embedder.fake.weight"] = torch.zeros(
                2, dtype=torch.float32
            )
            save_file(tensors, str(root / "model.safetensors"))
            load_model_state_dict_by_file(engine, str(root), dtype=infinicore.float32)

    def test_tiny_checkpoint_loads_with_tied_lm_head(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(tiny_config()))
            engine = build_engine(root)
            state = engine.state_dict()[0]
            tensors = {
                name: torch.zeros(tuple(tensor.shape), dtype=torch.float32)
                for name, tensor in state.items()
                if name != "lm_head.weight"
            }
            # The real released checkpoint also contains vision/audio tensors.
            # The text-only stage must ignore them rather than fail strict
            # finalization.
            tensors["model.vision_embedder.fake.weight"] = torch.zeros(
                2, dtype=torch.float32
            )
            save_file(tensors, str(root / "model.safetensors"))
            load_model_state_dict_by_file(engine, str(root), dtype=infinicore.float32)

    def test_missing_required_weight_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(tiny_config()))
            engine = build_engine(root)
            state = engine.state_dict()[0]
            tensors = {
                name: torch.zeros(tuple(tensor.shape), dtype=torch.float32)
                for name, tensor in state.items()
                if name
                not in {
                    "lm_head.weight",
                    "model.language_model.layers.0.self_attn.q_norm.weight",
                }
            }
            save_file(tensors, str(root / "model.safetensors"))
            with self.assertRaises(RuntimeError):
                load_model_state_dict_by_file(
                    engine, str(root), dtype=infinicore.float32
                )


if __name__ == "__main__":
    unittest.main()
