"""Gemma 4 权重契约单测：验证零缺失 key、无 lm_head.weight、E2B 双倍宽 MLP 及 31B 无音频权重。"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from safetensors import safe_open


def expected_text_keys(cfg: dict) -> set[str]:
    tc = cfg["text_config"]
    n_layers = tc["num_hidden_layers"]
    first_kv_shared = n_layers - tc.get("num_kv_shared_layers", 0)
    ple_dim = tc.get("hidden_size_per_layer_input", 0) or 0

    keys = {
        "model.language_model.embed_tokens.weight",
        "model.language_model.norm.weight",
    }
    if ple_dim > 0:
        keys.update(
            {
                "model.language_model.embed_tokens_per_layer.weight",
                "model.language_model.per_layer_model_projection.weight",
                "model.language_model.per_layer_projection_norm.weight",
            }
        )

    for i in range(n_layers):
        p = f"model.language_model.layers.{i}"
        lt = tc["layer_types"][i]
        is_sliding = lt == "sliding_attention"
        is_kv_shared = i >= first_kv_shared
        k_eq_v = bool(tc.get("attention_k_eq_v", False)) and not is_sliding

        keys.update(
            {
                f"{p}.layer_scalar",
                f"{p}.input_layernorm.weight",
                f"{p}.post_attention_layernorm.weight",
                f"{p}.pre_feedforward_layernorm.weight",
                f"{p}.post_feedforward_layernorm.weight",
                f"{p}.self_attn.q_proj.weight",
                f"{p}.self_attn.q_norm.weight",
                f"{p}.self_attn.o_proj.weight",
                f"{p}.mlp.gate_proj.weight",
                f"{p}.mlp.up_proj.weight",
                f"{p}.mlp.down_proj.weight",
            }
        )
        if not is_kv_shared:
            keys.add(f"{p}.self_attn.k_proj.weight")
            keys.add(f"{p}.self_attn.k_norm.weight")
            if not k_eq_v:
                keys.add(f"{p}.self_attn.v_proj.weight")
        if ple_dim > 0:
            keys.update(
                {
                    f"{p}.per_layer_input_gate.weight",
                    f"{p}.per_layer_projection.weight",
                    f"{p}.post_per_layer_input_norm.weight",
                }
            )
        if tc.get("enable_moe_block", False):
            keys.update(
                {
                    f"{p}.router.proj.weight",
                    f"{p}.router.scale",
                    f"{p}.router.per_expert_scale",
                    f"{p}.experts.gate_up_proj",
                    f"{p}.experts.down_proj",
                    f"{p}.pre_feedforward_layernorm_2.weight",
                    f"{p}.post_feedforward_layernorm_1.weight",
                    f"{p}.post_feedforward_layernorm_2.weight",
                }
            )
    return keys


class TestGemma4Checkpoint(unittest.TestCase):
    def test_all_four_mini_checkpoints(self) -> None:
        truth_dir = Path("/data/gemma4_mini_truth")
        if not truth_dir.exists():
            self.skipTest("/data/gemma4_mini_truth not generated")

        for name in ("e2b", "e4b", "31b", "26b_a4b"):
            with self.subTest(model=name):
                mdir = truth_dir / name
                cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
                with safe_open(
                    str(mdir / "model.safetensors"), framework="pt", device="cpu"
                ) as f:
                    actual_keys = set(f.keys())
                    tc = cfg["text_config"]
                    # Verify E2B double-wide MLP shape on KV-shared layers
                    if tc.get("use_double_wide_mlp", False):
                        first_shared = (
                            tc["num_hidden_layers"] - tc["num_kv_shared_layers"]
                        )
                        g0 = f.get_tensor(
                            "model.language_model.layers.0.mlp.gate_proj.weight"
                        )
                        gs = f.get_tensor(
                            f"model.language_model.layers.{first_shared}.mlp.gate_proj.weight"
                        )
                        self.assertEqual(gs.shape[0], 2 * g0.shape[0])

                exp = expected_text_keys(cfg)
                self.assertFalse(
                    exp - actual_keys, f"Missing text keys: {sorted(exp - actual_keys)}"
                )
                self.assertNotIn("lm_head.weight", actual_keys)
                if "audio_config" not in cfg:
                    self.assertFalse([k for k in actual_keys if "audio" in k])


if __name__ == "__main__":
    unittest.main()
