"""Convert a sharded BF16 Qwen3 MoE checkpoint to symmetric W8A8."""

import argparse
import json
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def convert(src, dst, name, keep):
    tensors = {}
    with safe_open(src / name, framework="pt", device="cpu") as f:
        for key in f.keys():
            x = f.get_tensor(key)
            if key.startswith(keep):
                tensors[key] = x
                continue
            if re.fullmatch(
                r"model\.layers\.\d+\.(self_attn\.[qkvo]|mlp\.experts\.\d+\.(gate|up|down))_proj\.weight",
                key,
            ):
                if x.dtype != torch.bfloat16 or x.ndim != 2:
                    raise ValueError(key)
                a = x.float()
                scale = a.abs().amax(dim=1, keepdim=True).div_(127)
                if not torch.isfinite(scale).all():
                    raise ValueError(key)
                scale.masked_fill_(scale == 0, 1)
                scale = scale.bfloat16().float()
                tensors[key] = a.div_(scale).round_().clamp_(-127, 127).to(torch.int8)
                tensors[key + "_scale"] = scale
            else:
                tensors[key] = x
    save_file(tensors, dst / name, metadata={"format": "pt"})
    return name, list(tensors), sum(x.nbytes for x in tensors.values())


def quant_args(strategy, dynamic):
    return dict(
        num_bits=8, type="int", symmetric=True, strategy=strategy, dynamic=dynamic
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--keep-last-layers", type=int, default=0)
    args = parser.parse_args()
    src, dst = args.source, args.output
    config = json.loads((src / "config.json").read_text())
    if config["model_type"] != "qwen3_moe" or config.get("quantization_config"):
        raise ValueError("Expected an unquantized Qwen3 MoE model")
    index = "model.safetensors.index.json"
    original = json.loads((src / index).read_text())["weight_map"]
    names = sorted(set(original.values()))
    if any(Path(n).name != n or not n.endswith(".safetensors") for n in names):
        raise ValueError("Expected local safetensors shards")
    if not 0 <= args.keep_last_layers < config["num_hidden_layers"]:
        raise ValueError("Expected at least one quantized layer")
    keep = tuple(
        f"model.layers.{i}."
        for i in range(
            config["num_hidden_layers"] - args.keep_last_layers,
            config["num_hidden_layers"],
        )
    )
    dst.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    weights = {}
    total = 0
    with ThreadPoolExecutor(args.workers) as pool:
        for name, keys, size in pool.map(lambda n: convert(src, dst, n, keep), names):
            weights.update(dict.fromkeys(keys, name))
            total += size
            print(name, total, flush=True)
    expected = (config["num_hidden_layers"] - args.keep_last_layers) * (
        config["num_experts"] * 3 + 4
    )
    if (
        not original.items() <= weights.items()
        or len(weights) != len(original) + expected
    ):
        raise ValueError("Incomplete conversion")
    config["quantization_config"] = dict(
        quant_method="compressed-tensors",
        format="int-quantized",
        quantization_status="compressed",
        ignore=["lm_head", r"re:.*\.mlp\.gate$"]
        + [f"re:{re.escape(prefix)}.*" for prefix in keep],
        config_groups={
            "W8A8": dict(
                targets=["Linear"],
                weights=quant_args("channel", False),
                input_activations=quant_args("token", True),
            )
        },
    )
    for path in src.iterdir():
        if (
            path.is_file()
            and path.name not in {index, "config.json"}
            and path.suffix in {".json", ".txt", ".jinja", ".model"}
        ):
            shutil.copyfile(path, dst / path.name)
    (dst / index).write_text(
        json.dumps(dict(metadata=dict(total_size=total), weight_map=weights), indent=2)
    )
    (dst / "config.json").write_text(json.dumps(config, indent=2))
    print("Quantized matrices", expected, "bytes", total)


if __name__ == "__main__":
    main()
