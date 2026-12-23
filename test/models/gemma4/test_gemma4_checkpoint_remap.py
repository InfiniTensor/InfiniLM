import os
import unittest
from unittest import mock

import torch
from infinilm.modeling_utils import _WEIGHT_REMAPPER, _remap_gemma4


class TestGemma4CheckpointRemap(unittest.TestCase):
    def test_registered_under_gemma4(self):
        self.assertIs(_WEIGHT_REMAPPER.get("gemma4"), _remap_gemma4)

    def test_language_model_and_kv_shared_filtering(self):
        config = {
            "model_type": "gemma4",
            "text_config": {
                "num_hidden_layers": 4,
                "num_kv_shared_layers": 2,
            },
        }
        t = torch.zeros(2, 2)
        state = {
            "model.language_model.embed_tokens.weight": t,
            "model.language_model.layers.1.self_attn.k_proj.weight": t,
            "model.language_model.layers.1.self_attn.v_proj.weight": t,
            "model.language_model.layers.2.self_attn.q_proj.weight": t,
            "model.language_model.layers.2.self_attn.k_proj.weight": t,
            "model.language_model.layers.2.self_attn.v_proj.weight": t,
            "model.language_model.layers.2.self_attn.k_norm.weight": t,
            "model.language_model.layers.3.self_attn.v_norm.weight": t,
            "model.language_model.layers.3.self_attn.o_proj.weight": t,
        }
        remapped = _remap_gemma4(state, config)
        self.assertIn("model.embed_tokens.weight", remapped)
        self.assertIn("model.layers.1.self_attn.k_proj.weight", remapped)
        self.assertIn("model.layers.1.self_attn.v_proj.weight", remapped)
        self.assertIn("model.layers.2.self_attn.q_proj.weight", remapped)
        self.assertIn("model.layers.3.self_attn.o_proj.weight", remapped)
        self.assertNotIn("model.layers.2.self_attn.k_proj.weight", remapped)
        self.assertNotIn("model.layers.2.self_attn.v_proj.weight", remapped)
        self.assertNotIn("model.layers.2.self_attn.k_norm.weight", remapped)
        self.assertNotIn("model.layers.3.self_attn.v_norm.weight", remapped)

    def test_vision_audio_bounds_and_disable_flags(self):
        scalar = torch.tensor(3.0)
        weight = torch.zeros(4, 4)
        state = {
            "model.vision_tower.encoder.layers.0.linear.weight": weight,
            "model.vision_tower.encoder.layers.0.linear.input_min": scalar,
            "model.embed_vision.embedding_projection.weight": weight,
            "model.audio_tower.layers.0.self_attn.q_proj.output_max": scalar,
            "model.embed_audio.embedding_projection.weight": weight,
        }
        remapped = _remap_gemma4(state, {"model_type": "gemma4"})
        self.assertEqual(
            tuple(
                remapped["model.vision_tower.encoder.layers.0.linear.input_min"].shape
            ),
            (1,),
        )
        self.assertEqual(
            tuple(
                remapped["model.audio_tower.layers.0.self_attn.q_proj.output_max"].shape
            ),
            (1,),
        )

        with mock.patch.dict(
            os.environ,
            {
                "INFINILM_GEMMA4_DISABLE_VISION": "1",
                "INFINILM_GEMMA4_DISABLE_AUDIO": "1",
            },
        ):
            disabled = _remap_gemma4(state, {"model_type": "gemma4"})
        self.assertEqual(disabled, {})

    def test_moe_router_and_experts_separation(self):
        t = torch.zeros(2, 2)
        state = {
            "model.language_model.layers.0.mlp.gate_proj.weight": t,
            "model.language_model.layers.0.router.proj.weight": t,
            "model.language_model.layers.0.router.scale": torch.zeros(2),
            "model.language_model.layers.0.router.per_expert_scale": torch.zeros(4),
            "model.language_model.layers.0.experts.gate_up_proj": t,
            "model.language_model.layers.0.experts.down_proj": t,
        }
        remapped = _remap_gemma4(
            state, {"model_type": "gemma4", "text_config": {"num_hidden_layers": 1}}
        )
        for key in (
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.router.proj.weight",
            "model.layers.0.router.scale",
            "model.layers.0.router.per_expert_scale",
            "model.layers.0.experts.gate_up_proj",
            "model.layers.0.experts.down_proj",
        ):
            self.assertIn(key, remapped)


if __name__ == "__main__":
    unittest.main()
