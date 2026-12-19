"""Inspect a DeepSeek V4 Flash checkpoint without importing an accelerator SDK."""

import argparse
import json
import os
import struct
from pathlib import Path


def detect(config, metadata, keys, spec):
    """Return the required execution profile, rejecting inconsistent layouts."""
    if (
        config.get("model_type"),
        config.get("hidden_size"),
        config.get("num_hidden_layers"),
    ) != ("deepseek_v4", 4096, 43):
        raise ValueError("Expected a DeepSeek V4 Flash checkpoint")
    drafts = {k.split(".")[1] for k in keys if k.startswith("mtp.")}
    expert = "layers.2.ffn.experts.0.w1."
    if config.get("dspark_block_size") == 5:
        if drafts != {"0", "1", "2"}:
            raise ValueError("Incomplete DSpark weights")
        kind = config.get("expert_dtype")
        if kind == "int4" and spec(expert + "weight_packed") == ("I32", (2048, 512)):
            return "dspark"
        if kind == "int8" and spec(expert + "weight") == ("I8", (2048, 4096)):
            return "dspark"
        raise ValueError("Inconsistent DSpark expert packing")
    if drafts != {"0"}:
        raise ValueError("Expected one NextN layer")
    if metadata.get("model_quant_type") == "W8A8_DYNAMIC":
        q = "layers.0.attn.wq_a."
        if (
            spec(q + "weight") == ("I8", (1024, 4096))
            and spec(q + "weight_offset") == ("F32", (1024, 1))
            and spec(q + "weight_scale") == ("F32", (1024, 1))
        ):
            return "dynamic_offset"
        raise ValueError("Invalid W8A8 scale or offset")
    quant = config.get("quantization_config") or config.get("compression_config") or {}
    weight = spec(expert + "weight")
    scale = spec(
        expert + ("weight_scale" if expert + "weight_scale" in keys else "scale")
    )
    if config.get("expert_dtype") == "fp8":
        if weight == ("F8_E4M3", (2048, 4096)) and scale == ("F32", (16, 32)):
            return "block_fp8"
        raise ValueError("Expected E4M3 experts with 128x128 block scales")
    if quant.get("quant_method") != "compressed-tensors":
        raise ValueError("Expected compressed-tensors quantization")
    if weight == ("I8", (2048, 2048)) and scale == ("F32", (1, 2048)):
        return "packed_int4"
    if weight == ("I8", (2048, 4096)) and scale == ("F32", (2048, 1)):
        output = spec("layers.0.attn.wo_a.weight")
        if output == ("BF16", (8192, 4096)):
            return "channel_int8"
        if output == ("I8", (8192, 4096)) and spec("layers.0.attn.wo_a.scale") == (
            "F32",
            (8192, 1),
        ):
            return "full_int8"
    raise ValueError("Unsupported expert or output projection layout")


def identify(path):
    root = Path(path)
    config = json.loads((root / "config.json").read_text())
    metadata = root / "quant_model_description.json"
    index_path = root / "model.safetensors.index.json"
    if not index_path.exists():
        index_path = root / "quant_model_weights.safetensors.index.json"
    index = json.loads(index_path.read_text())["weight_map"]
    headers = {}

    def spec(name):
        if name not in index and "model." + name in index:
            name = "model." + name
        shard = index[name]
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError("Invalid shard filename")
        if shard not in headers:
            with (root / shard).open("rb") as stream:
                (size,) = struct.unpack("<Q", stream.read(8))
                if not 0 < size <= 100_000_000:
                    raise ValueError("Invalid safetensors header length")
                headers[shard] = json.loads(stream.read(size))
        header = headers[shard]
        if name not in header and name.endswith(".scale"):
            name = name[:-6] + ".weight_scale"
        tensor = header[name]
        return tensor["dtype"], tuple(tensor["shape"])

    return detect(
        config,
        json.loads(metadata.read_text()) if metadata.exists() else {},
        {k[6:] if k.startswith("model.") else k for k in index},
        spec,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--run", nargs=argparse.REMAINDER, metavar="COMMAND")
    args = parser.parse_args()
    try:
        profile = identify(args.checkpoint)
    except (OSError, KeyError, ValueError, struct.error) as error:
        parser.error(f"Cannot identify checkpoint {args.checkpoint}: {error}")
    if args.run is None:
        print(profile)
    elif not args.run:
        parser.error("--run requires a command")
    else:
        env = dict(os.environ, INFINILM_V4_PROFILE=profile)
        os.execvpe(args.run[0], args.run, env)
