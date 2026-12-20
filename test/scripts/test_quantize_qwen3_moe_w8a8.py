"""CPU tests for the Qwen3 MoE compressed checkpoint layout."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


class TestQwen3MoeW8A8(unittest.TestCase):
    def test_layer_selection(self):
        script = (
            Path(__file__).resolve().parents[2] / "scripts/quantize_qwen3_moe_w8a8.py"
        )
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp)
            config = dict(model_type="qwen3_moe", num_hidden_layers=2, num_experts=1)
            (src / "config.json").write_text(json.dumps(config))
            weights = {}
            for i in range(2):
                group = f"model.layers.{i}."
                for name in ["self_attn." + x for x in "qkvo"] + [
                    "mlp.experts.0." + x for x in ("gate", "up", "down")
                ]:
                    weights[group + name + "_proj.weight"] = torch.tensor(
                        [[0, 0], [-2, 1]], dtype=torch.bfloat16
                    )
                weights[group + "mlp.gate.weight"] = torch.ones(
                    1, 2, dtype=torch.bfloat16
                )
            name = "model-00001-of-00001.safetensors"
            save_file(weights, src / name)
            index = "model.safetensors.index.json"
            (src / index).write_text(
                json.dumps({"weight_map": dict.fromkeys(weights, name)})
            )
            for keep in (0, 1, 2):
                dst = src / f"out-{keep}"
                result = subprocess.run(
                    [sys.executable, script, src, dst, "--keep-last-layers", str(keep)],
                    capture_output=True,
                    text=True,
                )
                if keep == 2:
                    self.assertIn("at least one quantized layer", result.stderr)
                    self.assertFalse(dst.exists())
                    continue
                self.assertEqual(result.returncode, 0, result.stderr)
                ignore = json.loads((dst / "config.json").read_text())[
                    "quantization_config"
                ]["ignore"]
                self.assertEqual(r"re:model\.layers\.1\..*" in ignore, bool(keep))
                data = load_file(dst / name)
                self.assertEqual(
                    set(data), set(json.loads((dst / index).read_text())["weight_map"])
                )
                for key, x in weights.items():
                    if ".mlp.gate." in key or (keep and ".layers.1." in key):
                        self.assertEqual(data[key].dtype, torch.bfloat16)
                        self.assertTrue(torch.equal(data[key], x))
                        self.assertNotIn(key + "_scale", data)
                    else:
                        scale = data[key + "_scale"]
                        self.assertEqual(scale.shape, (2, 1))
                        self.assertTrue((scale > 0).all())
                        self.assertEqual(data[key].dtype, torch.int8)
                        torch.testing.assert_close(
                            data[key] * scale, x.float(), atol=0.01, rtol=0
                        )


if __name__ == "__main__":
    unittest.main()
