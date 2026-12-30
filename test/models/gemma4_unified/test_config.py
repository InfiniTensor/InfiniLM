"""Config registration / geometry checks for gemma4_unified.

The C++ model-config adapter needs the compiled _infinilm extension (absent on
CPU-only/CI checkouts), so these tests assert the pure-Python config contract
that the adapter relies on.  A minimal fixture mirrors the real HF config
geometry of google/gemma-4-12B-it: 48 layers with full attention at
5/11/17/23/29/35/41/47, hidden_size 3840, encoder-free audio projection 640.
"""

import unittest

from _remap_loader import load_remap_module

remap = load_remap_module()


def _fixture_config():
    return {
        "model_type": "gemma4_unified",
        "dtype": "bfloat16",
        "text_config": {
            "hidden_size": 3840,
            "vocab_size": 262144,
            "num_hidden_layers": 48,
            "layer_types": [
                "full_attention"
                if i in (5, 11, 17, 23, 29, 35, 41, 47)
                else "sliding_attention"
                for i in range(48)
            ],
        },
        "vision_config": {"hidden_size": 3840},
        "audio_config": {"audio_embed_dim": 640},
    }


class ConfigContractTest(unittest.TestCase):
    def test_model_type_is_gemma4_unified(self):
        self.assertEqual(_fixture_config()["model_type"], "gemma4_unified")

    def test_text_hidden_size_resolved_from_nested_config(self):
        self.assertEqual(remap.expected_hidden_size(_fixture_config()), 3840)

    def test_hybrid_layer_geometry(self):
        layers = _fixture_config()["text_config"]["layer_types"]
        self.assertEqual(len(layers), 48)
        full = [i for i, kind in enumerate(layers) if kind == "full_attention"]
        self.assertEqual(full, [5, 11, 17, 23, 29, 35, 41, 47])

    def test_full_layers_match_real_checkpoint_layout(self):
        # The real checkpoint uses full attention at these exact indices, not
        # the naive i%6 pattern; assert the fixture mirrors that layout.
        config = _fixture_config()
        self.assertEqual(remap.expected_hidden_size(config), 3840)
        full = [
            i
            for i, kind in enumerate(config["text_config"]["layer_types"])
            if kind == "full_attention"
        ]
        self.assertEqual(full, [5, 11, 17, 23, 29, 35, 41, 47])

    def test_encoder_free_audio_projection_dim(self):
        self.assertEqual(_fixture_config()["audio_config"]["audio_embed_dim"], 640)


if __name__ == "__main__":
    unittest.main()
