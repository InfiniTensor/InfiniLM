import ctypes
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    build_layer_specs,
    inspect_safetensors_headers,
    load_raw_config,
    resolve_model_dir,
)


@pytest.mark.parametrize("variant", ["e2b", "e4b", "31b"])
def test_gemma4_checkpoint_layout(variant: str):
    model_dir = resolve_model_dir(variant)
    if model_dir is None:
        pytest.skip(
            f"Set GEMMA4_{variant.upper()}_PATH to run {variant} checkpoint test"
        )

    cfg = load_raw_config(model_dir)
    tc = cfg["text_config"]
    specs = build_layer_specs(cfg)
    tensors = inspect_safetensors_headers(model_dir)

    hidden_size = tc["hidden_size"]
    num_layers = tc["num_hidden_layers"]

    embed_keys = [k for k in tensors if k.endswith("embed_tokens.weight")]
    assert len(embed_keys) == 1, f"Expected 1 embed_tokens.weight, got {embed_keys}"
    prefix = embed_keys[0][: -len("embed_tokens.weight")]

    assert tensors[embed_keys[0]][0] == [tc["vocab_size"], hidden_size]
    assert tensors[f"{prefix}norm.weight"][0] == [hidden_size]

    vision = cfg.get("vision_config")
    if vision and vision.get("standardize"):
        for name in ("std_bias", "std_scale"):
            assert tensors[f"model.vision_tower.{name}"] == (
                [vision["hidden_size"]],
                tensors[embed_keys[0]][1],
            )

    ple_dim = tc.get("hidden_size_per_layer_input", 0) or 0
    ple_keys = [k for k in tensors if "per_layer" in k]
    if ple_dim > 0:
        ple_vocab = tc.get("vocab_size_per_layer_input", tc["vocab_size"])
        total_ple = num_layers * ple_dim
        assert tensors[f"{prefix}embed_tokens_per_layer.weight"][0] == [
            ple_vocab,
            total_ple,
        ]
        assert tensors[f"{prefix}per_layer_model_projection.weight"][0] == [
            total_ple,
            hidden_size,
        ]
        assert tensors[f"{prefix}per_layer_projection_norm.weight"][0] == [ple_dim]
    else:
        assert len(ple_keys) == 0, f"Config disables PLE but found {ple_keys[:5]}"

    for s in specs:
        lp = f"{prefix}layers.{s.layer_idx}."

        for norm_name in (
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
        ):
            assert tensors[f"{lp}{norm_name}"][0] == [hidden_size]

        assert tensors[f"{lp}layer_scalar"][0] == [1]

        q_dim = s.num_q_heads * s.head_dim
        kv_dim = s.num_kv_heads * s.head_dim
        q_key = f"{lp}self_attn.q_proj.weight"
        k_key = f"{lp}self_attn.k_proj.weight"
        v_key = f"{lp}self_attn.v_proj.weight"
        o_key = f"{lp}self_attn.o_proj.weight"

        assert tensors[q_key][0] == [q_dim, hidden_size]
        assert tensors[o_key][0] == [hidden_size, q_dim]
        assert tensors[f"{lp}self_attn.q_norm.weight"][0] == [s.head_dim]
        assert tensors[f"{lp}self_attn.k_norm.weight"][0] == [s.head_dim]

        if s.kv_shared_source_layer >= 0:
            if k_key in tensors:
                assert tensors[k_key][0] == [kv_dim, hidden_size]
            if v_key in tensors:
                assert tensors[v_key][0] == [kv_dim, hidden_size]
        else:
            assert tensors[k_key][0] == [kv_dim, hidden_size]
            if s.k_eq_v:
                assert v_key not in tensors, (
                    f"k_eq_v layer {s.layer_idx} should not have {v_key}"
                )
            else:
                assert tensors[v_key][0] == [kv_dim, hidden_size]

        if ple_dim > 0:
            assert tensors[f"{lp}per_layer_input_gate.weight"][0] == [
                ple_dim,
                hidden_size,
            ]
            assert tensors[f"{lp}per_layer_projection.weight"][0] == [
                hidden_size,
                ple_dim,
            ]
            assert tensors[f"{lp}post_per_layer_input_norm.weight"][0] == [hidden_size]

        assert tensors[f"{lp}mlp.gate_proj.weight"][0] == [
            s.intermediate_size,
            hidden_size,
        ]
        assert tensors[f"{lp}mlp.up_proj.weight"][0] == [
            s.intermediate_size,
            hidden_size,
        ]
        assert tensors[f"{lp}mlp.down_proj.weight"][0] == [
            hidden_size,
            s.intermediate_size,
        ]

    audio_keys = [k for k in tensors if "audio" in k]
    if cfg.get("audio_config") is not None:
        assert len(audio_keys) > 0, (
            "Config has audio_config but checkpoint has no audio weights"
        )
    else:
        assert len(audio_keys) == 0, (
            f"Config has no audio_config but found {audio_keys[:5]}"
        )


HF_EMBED = "model.language_model.embed_tokens.weight"
EMBED = "model.embed_tokens.weight"
HEAD = "lm_head.weight"
SCALAR = "model.layers.0.layer_scalar"
VISION = "model.vision_tower.encoder.layers.0.self_attn.q_proj.linear.weight"
VISION_PROJECTOR = "model.embed_vision.embedding_projection.weight"
AUDIO = "model.audio_tower.layers.0.self_attn.q_proj.linear.weight"
AUDIO_PROJECTOR = "model.embed_audio.embedding_projection.weight"


def write_shard(path, entries):
    header = {"__metadata__": {"format": "pt"}}
    payload = bytearray()
    for name, value in entries.items():
        offset = len(payload)
        payload += struct.pack("<H", value)
        header[name] = {
            "dtype": "BF16",
            "shape": [1],
            "data_offsets": [offset, len(payload)],
        }
    data = json.dumps(header).encode()
    data += b" " * (-len(data) % 8)
    path.write_bytes(struct.pack("<Q", len(data)) + data + payload)


class WeightReceiver:
    def __init__(self, infini, config, expected):
        self.infini = infini
        self.hf_config = config
        self.expected = set(expected)
        self.weights = {}
        self.ready = False

    def state_dict_keyname(self):
        return sorted(self.expected)

    def state_dict(self):
        dtype = SimpleNamespace(dtype=self.infini.bfloat16._underlying)
        return [{name: dtype for name in self.expected}]

    def load_state_dict(self, weights, strict):
        duplicate = self.weights.keys() & weights.keys()
        if duplicate:
            raise ValueError(f"Duplicate keys: {sorted(duplicate)}")
        self.weights.update(
            (name, struct.unpack("<H", ctypes.string_at(tensor.data_ptr(), 2))[0])
            for name, tensor in weights.items()
        )

    def process_weights_after_loading(self):
        unexpected = self.weights.keys() - self.expected
        missing = self.expected - self.weights.keys()
        if unexpected or missing:
            raise ValueError(
                f"Unexpected {sorted(unexpected)}, missing {sorted(missing)}"
            )
        self.ready = True


class Gemma4CheckpointTest(unittest.TestCase):
    def setUp(self):
        try:
            from infinilm import _core as infini
            from infinilm import modeling_utils as loading
            from infinilm.infer_engine import read_hf_config
        except ImportError as exc:
            raise unittest.SkipTest(f"infinilm._core is required: {exc}") from exc
        self.infini = infini
        self.loading = loading
        self.read_hf_config = read_hf_config
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def load(self, files=None):
        (self.root / "config.json").write_text(json.dumps(self.model.hf_config))
        if files:
            weight_map = {}
            for filename, entries in files.items():
                write_shard(self.root / filename, entries)
                weight_map.update(dict.fromkeys(entries, filename))
            (self.root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": weight_map})
            )
        self.loading.load_model_state_dict_by_file(
            self.model, str(self.root), self.infini.bfloat16
        )

    def test_single_file_only_reads_registered_media_and_ties_raw_embedding(self):
        self.model = WeightReceiver(
            self.infini,
            {"model_type": "gemma4"},
            [EMBED, HEAD, SCALAR, VISION_PROJECTOR],
        )
        write_shard(
            self.root / "model.safetensors",
            {
                HF_EMBED: 0x3F80,
                "model.language_model.layers.0.layer_scalar": 0x3F81,
                VISION: 0x3F82,
                VISION_PROJECTOR: 0x3F83,
                AUDIO: 0x3F84,
                AUDIO_PROJECTOR: 0x3F85,
            },
        )
        original = self.loading.SafeTensorsMmap.tensor_bytes

        def read_used_tensor(shard, name):
            self.assertNotIn(name, {VISION, AUDIO, AUDIO_PROJECTOR})
            return original(shard, name)

        with patch.object(
            self.loading.SafeTensorsMmap, "tensor_bytes", read_used_tensor
        ):
            self.load()
        self.assertTrue(self.model.ready)
        self.assertEqual(
            self.model.weights,
            {
                EMBED: 0x3F80,
                HEAD: 0x3F80,
                SCALAR: 0x3F81,
                VISION_PROJECTOR: 0x3F83,
            },
        )

    def test_explicit_head_in_later_shard_loads_its_own_values(self):
        self.model = WeightReceiver(
            self.infini,
            {"model_type": "gemma4", "tie_word_embeddings": True},
            [EMBED, HEAD],
        )
        self.load(
            {
                "model-00001.safetensors": {HF_EMBED: 0x3F80},
                "model-00002.safetensors": {HEAD: 0x4000},
            }
        )
        self.assertTrue(self.model.ready)
        self.assertEqual(self.model.weights, {EMBED: 0x3F80, HEAD: 0x4000})

    def test_registered_audio_weights_are_loaded(self):
        self.model = WeightReceiver(
            self.infini,
            {"model_type": "gemma4", "audio_config": {}},
            [EMBED, HEAD, AUDIO, AUDIO_PROJECTOR],
        )
        write_shard(
            self.root / "model.safetensors",
            {HF_EMBED: 0x3F80, AUDIO: 0x3F81, AUDIO_PROJECTOR: 0x3F82},
        )
        self.load()
        self.assertEqual(self.model.weights[AUDIO], 0x3F81)
        self.assertEqual(self.model.weights[AUDIO_PROJECTOR], 0x3F82)

    def test_text_keys_remain_required_and_unexpected_names_are_rejected(self):
        with self.subTest("untied head is required"):
            self.model = WeightReceiver(
                self.infini,
                {"model_type": "gemma4", "tie_word_embeddings": False},
                [EMBED, HEAD],
            )
            write_shard(self.root / "model.safetensors", {HF_EMBED: 0x3F80})
            with self.assertRaisesRegex(ValueError, "missing.*lm_head.weight"):
                self.load()
        with self.subTest("untied head in text_config is required"):
            self.model = WeightReceiver(
                self.infini,
                {
                    "model_type": "gemma4",
                    "text_config": {"tie_word_embeddings": False},
                },
                [EMBED, HEAD],
            )
            write_shard(self.root / "model.safetensors", {HF_EMBED: 0x3F80})
            with self.assertRaisesRegex(ValueError, "missing.*lm_head.weight"):
                self.load()
        with self.subTest("only known registered media may be omitted"):
            unknown = "model.language_model.embed_vision.extra.weight"
            self.model = WeightReceiver(
                self.infini, {"model_type": "gemma4"}, [EMBED, HEAD]
            )
            write_shard(
                self.root / "model.safetensors", {HF_EMBED: 0x3F80, unknown: 0x3F81}
            )
            with self.assertRaisesRegex(
                ValueError, "Unexpected.*model.embed_vision.extra.weight"
            ):
                self.load()
        self.assertFalse(self.model.ready)

    def test_shared_kv_redundant_weights_are_selected_by_layer(self):
        cfg = {
            "model_type": "gemma4",
            "text_config": {"num_hidden_layers": 2, "num_kv_shared_layers": 1},
        }
        suffixes = ("k_proj.weight", "v_proj.weight", "k_norm.weight")
        layer0 = "model.layers.0.self_attn."
        layer1 = "model.layers.1.self_attn."
        self.model = WeightReceiver(
            self.infini,
            cfg,
            [layer0 + name for name in suffixes] + [layer1 + "q_proj.weight"],
        )
        entries = {
            "model.language_model." + layer0.removeprefix("model.") + name: 0x3F80
            for name in suffixes
        }
        entries.update(
            {
                "model.language_model." + layer1.removeprefix("model.") + name: 0x3F90
                for name in suffixes
            }
        )
        entries[layer1 + "q_proj.weight"] = 0x3FA0
        write_shard(self.root / "model.safetensors", entries)
        self.load()
        self.assertTrue(self.model.ready)
        self.assertEqual(set(self.model.weights), self.model.expected)
        self.assertEqual(self.model.weights[layer1 + "q_proj.weight"], 0x3FA0)

    def test_aliases_cannot_silently_overwrite_a_text_tensor(self):
        self.model = WeightReceiver(
            self.infini, {"model_type": "gemma4"}, [EMBED, HEAD]
        )
        write_shard(self.root / "model.safetensors", {HF_EMBED: 0x3F80, EMBED: 0x4000})
        with self.assertRaisesRegex(
            ValueError, "[Dd]uplicate.*model.embed_tokens.weight"
        ):
            self.load()
        self.assertFalse(self.model.ready)

    def test_standalone_text_config_and_checkpoint(self):
        original = {
            "model_type": "gemma4_text",
            "hidden_size": 1536,
            "dtype": "bfloat16",
        }
        (self.root / "config.json").write_text(json.dumps(original))
        config = self.read_hf_config(self.root)
        self.assertEqual(config["model_type"], "gemma4")
        self.assertEqual(config["text_config"]["hidden_size"], 1536)
        self.assertEqual(config["dtype"], "bfloat16")
        self.model = WeightReceiver(self.infini, config, [EMBED, HEAD])
        write_shard(self.root / "model.safetensors", {EMBED: 0x3F80})
        self.load()
        self.assertEqual(self.model.weights, {EMBED: 0x3F80, HEAD: 0x3F80})


if __name__ == "__main__":
    unittest.main()
