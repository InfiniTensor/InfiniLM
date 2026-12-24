"""Verify Gemma 4 config parsing in Python (official files) and C++ (native parser)."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import build_layer_specs, load_raw_config, resolve_model_dir  # noqa: E402

EXPECTED_SIGNATURES = {
    "e2b": dict(
        num_layers=35,
        hidden_size=1536,
        ple_dim=256,
        kv_shared=20,
        k_eq_v=False,
        has_audio=True,
        double_wide_mlp=True,
        global_kv_heads=1,
    ),
    "e4b": dict(
        num_layers=42,
        hidden_size=2560,
        ple_dim=256,
        kv_shared=18,
        k_eq_v=False,
        has_audio=True,
        double_wide_mlp=False,
        global_kv_heads=2,
    ),
    "31b": dict(
        num_layers=60,
        hidden_size=5376,
        ple_dim=0,
        kv_shared=0,
        k_eq_v=True,
        has_audio=False,
        double_wide_mlp=False,
        global_kv_heads=4,
    ),
}


@pytest.mark.parametrize("variant", ["e2b", "e4b", "31b"])
def test_gemma4_config_parsing(variant: str):
    model_dir = resolve_model_dir(variant)
    if model_dir is None:
        pytest.skip(f"Set GEMMA4_{variant.upper()}_PATH to run {variant} config test")

    cfg = load_raw_config(model_dir)
    tc = cfg["text_config"]
    exp = EXPECTED_SIGNATURES[variant]

    assert cfg["model_type"] == "gemma4"
    assert tc["model_type"] == "gemma4_text"
    assert tc["num_hidden_layers"] == exp["num_layers"]
    assert tc["hidden_size"] == exp["hidden_size"]
    assert tc.get("hidden_size_per_layer_input", 0) == exp["ple_dim"]
    assert tc.get("num_kv_shared_layers", 0) == exp["kv_shared"]
    assert bool(tc.get("attention_k_eq_v", False)) is exp["k_eq_v"]
    assert (cfg.get("audio_config") is not None) is exp["has_audio"]
    assert cfg.get("vision_config") is not None
    assert bool(tc.get("use_double_wide_mlp", False)) is exp["double_wide_mlp"]

    # 校验所有多模态占位符完整存在
    for token_key in (
        "boi_token_id",
        "image_token_id",
        "eoi_token_id",
        "boa_token_id",
        "audio_token_id",
        "eoa_token_id",
    ):
        assert isinstance(cfg[token_key], int)

    specs = build_layer_specs(cfg)
    assert len(specs) == exp["num_layers"]

    # 校验双 head_dim、全局 KV 头数与 KV 共享源层合法性
    for s in specs:
        if s.is_sliding:
            assert s.head_dim == 256
            assert not s.k_eq_v
        else:
            assert s.head_dim == 512
            assert s.num_kv_heads == exp["global_kv_heads"]
            assert s.k_eq_v is exp["k_eq_v"]
            assert s.partial_rotary_factor == pytest.approx(0.25)

        if s.kv_shared_source_layer >= 0:
            src = specs[s.kv_shared_source_layer]
            assert src.layer_type == s.layer_type
            assert src.kv_shared_source_layer == -1
            if exp["double_wide_mlp"]:
                assert s.intermediate_size == tc["intermediate_size"] * 2


SOURCE = r"""
#include "models/gemma4/gemma4_config.hpp"
#include <iostream>

int main() {
    try {
        nlohmann::json input;
        std::cin >> input;
        const auto config = infinilm::models::gemma4::read_text_config(input);
        nlohmann::json layers = nlohmann::json::array();
        for (const auto &layer : config.layers) {
            layers.push_back({
                {"head_dim", layer.head_dim}, {"kv_heads", layer.kv_heads},
                {"kv_owner", layer.kv_owner}, {"window", layer.window},
                {"intermediate_size", layer.intermediate_size},
                {"rotary_factor", layer.rotary_factor}, {"key_equals_value", layer.key_equals_value},
            });
        }
        const auto audio = infinilm::models::gemma4::read_audio_config(input);
        nlohmann::json output{{"ple_size", config.ple_size}, {"layers", layers}, {"audio", nullptr}};
        if (audio) {
            output["audio"] = {
                {"hidden_size", audio->hidden_size}, {"num_hidden_layers", audio->num_hidden_layers},
                {"output_proj_dims", audio->output_proj_dims},
                {"attention_context_right", audio->attention_context_right},
                {"subsampling_conv_channels", audio->subsampling_conv_channels},
            };
        }
        std::cout << output;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
"""


def small_config():
    return {
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "hidden_size": 64,
            "vocab_size": 128,
            "num_hidden_layers": 4,
            "head_dim": 16,
            "global_head_dim": 32,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "intermediate_size": 96,
            "max_position_embeddings": 512,
            "sliding_window": 128,
            "rms_norm_eps": 1e-6,
            "pad_token_id": 0,
            "hidden_activation": "gelu_pytorch_tanh",
            "num_kv_shared_layers": 2,
            "hidden_size_per_layer_input": 8,
            "vocab_size_per_layer_input": 128,
            "use_double_wide_mlp": True,
            "layer_types": ["sliding_attention", "full_attention"] * 2,
            "rope_parameters": {
                "full_attention": {
                    "rope_type": "proportional",
                    "rope_theta": 1e6,
                    "partial_rotary_factor": 0.25,
                },
                "sliding_attention": {"rope_type": "default", "rope_theta": 1e4},
            },
        },
    }


class Gemma4ConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which(os.getenv("CXX", "c++"))
        if compiler is None:
            raise unittest.SkipTest(
                "a C++17 compiler is required for the native configuration test"
            )
        repo = Path(__file__).resolve().parents[3]
        json_headers = Path(
            os.getenv("INFINILM_JSON_INCLUDE", repo / "third_party/json/single_include")
        )
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.probe = Path(temp.name) / "gemma4-config"
        subprocess.run(
            [
                compiler,
                "-std=c++17",
                "-I",
                str(repo / "csrc"),
                "-I",
                str(json_headers),
                "-x",
                "c++",
                "-",
                "-o",
                str(cls.probe),
            ],
            input=SOURCE,
            text=True,
            check=True,
            capture_output=True,
        )

    def parse(self, cfg, *, success=True):
        result = subprocess.run(
            [str(self.probe)], input=json.dumps(cfg), text=True, capture_output=True
        )
        if success:
            self.assertEqual(result.returncode, 0, result.stderr)
            return json.loads(result.stdout)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        return result.stderr

    def test_ple_and_shared_geometry(self):
        parsed = self.parse(small_config())
        self.assertEqual(parsed["ple_size"], 8)
        self.assertIsNone(parsed["audio"])
        layers = parsed["layers"]
        self.assertEqual([layer["head_dim"] for layer in layers], [16, 32, 16, 32])
        self.assertEqual([layer["window"] for layer in layers], [128, 0, 128, 0])
        self.assertEqual([layer["kv_owner"] for layer in layers], [0, 1, 0, 1])
        self.assertEqual(
            [layer["intermediate_size"] for layer in layers], [96, 96, 192, 192]
        )
        self.assertEqual(
            [layer["rotary_factor"] for layer in layers], [1.0, 0.25, 1.0, 0.25]
        )

    def test_global_k_eq_v_is_confined_to_global_layers(self):
        config = small_config()["text_config"]
        config.update(
            attention_k_eq_v=True,
            num_global_key_value_heads=1,
            num_kv_shared_layers=0,
            hidden_size_per_layer_input=0,
        )
        parsed = self.parse(config)
        self.assertEqual(parsed["ple_size"], 0)
        self.assertEqual(
            [layer["kv_heads"] for layer in parsed["layers"]], [2, 1, 2, 1]
        )
        self.assertEqual(
            [layer["key_equals_value"] for layer in parsed["layers"]],
            [False, True, False, True],
        )

    def test_shared_layer_requires_an_owner_of_the_same_type(self):
        config = small_config()
        config["text_config"]["layer_types"] = ["sliding_attention"] * 2 + [
            "full_attention"
        ] * 2
        self.assertIn("owner", self.parse(config, success=False))

    def test_malformed_geometry_and_partial_rope_are_rejected(self):
        for key, value in (
            ("head_dim", 15),
            ("num_key_value_heads", 3),
            ("num_kv_shared_layers", 4),
            ("hidden_size_per_layer_input", -1),
        ):
            with self.subTest(field=key):
                config = small_config()
                config["text_config"][key] = value
                self.parse(config, success=False)
        config = small_config()
        config["text_config"]["rope_parameters"]["full_attention"][
            "partial_rotary_factor"
        ] = 0.001
        self.assertIn("RoPE", self.parse(config, success=False))

    def test_published_configs(self):
        geometry = {
            "e2b": (35, 256, 512, 1),
            "e4b": (42, 256, 512, 2),
            "31b": (60, 0, 1024, 4),
        }
        for model, (depth, ple, window, kv_heads) in geometry.items():
            with self.subTest(model=model):
                model_dir = resolve_model_dir(model)
                if model_dir is None:
                    if os.getenv("GEMMA4_REQUIRE_ASSETS") == "1":
                        self.fail(f"GEMMA4_{model.upper()}_PATH is required")
                    self.skipTest(f"GEMMA4_{model.upper()}_PATH was not set")
                config = load_raw_config(model_dir)
                parsed = self.parse(config)
                self.assertEqual(parsed["ple_size"], ple)
                self.assertEqual(len(parsed["layers"]), depth)
                self.assertEqual(parsed["layers"][0]["window"], window)
                self.assertEqual(parsed["layers"][-1]["head_dim"], 512)
                self.assertEqual(parsed["layers"][-1]["kv_heads"], kv_heads)
                if model == "31b":
                    self.assertIsNone(parsed["audio"])
                else:
                    self.assertEqual(
                        parsed["audio"],
                        {
                            "hidden_size": 1024,
                            "num_hidden_layers": 12,
                            "output_proj_dims": 1536,
                            "attention_context_right": 0,
                            "subsampling_conv_channels": [128, 32],
                        },
                    )


if __name__ == "__main__":
    unittest.main()
