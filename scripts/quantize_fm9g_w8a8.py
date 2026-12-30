"""Convert FM9G PyTorch BF16 to dynamic symmetric W8A8. No calibration data."""

import argparse
import json
import re
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file


def convert(src: Path, dst: Path):
    cfg = json.loads((src / "config.json").read_text())
    assert cfg["num_hidden_layers"] == 80 and cfg["num_key_value_heads"] == 64
    dst.mkdir(mode=0o700, parents=True, exist_ok=False)
    weights = torch.load(
        src / "pytorch_model.bin", map_location="cpu", weights_only=True, mmap=False
    )
    assert len(weights) == 963
    print("LOADED", len(weights), flush=True)
    weight_map = {}
    size = 0
    count = 0
    for i in range(82):
        state = {}
        for name, t in weights.items():
            layer = re.match(r"model\.layers\.(\d+)\.", name)
            shard = (
                int(layer[1]) + 1
                if layer
                else (0 if name.startswith("model.embed_tokens.") else 81)
            )
            if shard != i:
                continue
            if layer and t.ndim == 2 and name.endswith("_proj.weight"):
                assert t.dtype == torch.bfloat16
                values = t.float()
                scale = values.abs().amax(1, keepdim=True).clamp_min_(1e-12).div_(127.0)
                if not torch.isfinite(scale).all():
                    raise ValueError(name)
                state[name] = (
                    values.div_(scale).round_().clamp_(-127, 127).to(torch.int8)
                )
                state[name + "_scale"] = scale
                del values
                count += 1
            else:
                state[name] = t.contiguous()
        file = f"model-{i + 1:05}-of-00082.safetensors"
        save_file(state, dst / file, metadata={"format": "pt"})
        for name, t in state.items():
            weight_map[name] = file
            size += t.nbytes
        print("SHARD", i + 1, len(weight_map), count, size, flush=True)
    assert len(weight_map) == 1523 and count == 560
    q = {"num_bits": 8, "type": "int", "symmetric": True, "group_size": None}
    group = {
        "targets": ["Linear"],
        "weights": dict(q, strategy="channel", dynamic=False, observer="minmax"),
        "input_activations": dict(q, strategy="token", dynamic=True),
        "output_activations": None,
        "format": "int-quantized",
    }
    cfg["quantization_config"] = {
        "quant_method": "compressed-tensors",
        "quantization_status": "compressed",
        "format": "int-quantized",
        "config_groups": {"group_0": group},
        "ignore": ["lm_head"],
    }
    for f in src.iterdir():
        if f.suffix in (".model", ".py", ".json") and f.name != "config.json":
            shutil.copyfile(f, dst / f.name)
    (dst / "model.safetensors.index.json").write_text(
        json.dumps(
            {"metadata": {"total_size": size}, "weight_map": weight_map}, indent=2
        )
    )
    (dst / "config.json").write_text(json.dumps(cfg, indent=2))
    print("SOURCE", len(weights), "QUANTIZED", count, "BYTES", size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source",
        type=Path,
        help="Original BF16 FM9G 70B directory with pytorch_model.bin",
    )
    parser.add_argument(
        "destination", type=Path, help="New output directory, must not already exist"
    )
    args = parser.parse_args()
    convert(args.source, args.destination)
