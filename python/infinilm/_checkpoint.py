"""Inspect a DeepSeek V4 Flash checkpoint without importing an accelerator SDK."""

import json
import struct
from pathlib import Path


def detect(config, metadata, keys, spec):
    """Identify the checkpoint from model structure and tensor metadata."""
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


def identify(path, config=None):
    root = Path(path)
    if config is None:
        config = json.loads((root / "config.json").read_text())
    metadata = root / "quant_model_description.json"
    index_path = root / "model.safetensors.index.json"
    if not index_path.exists():
        index_path = root / "quant_model_weights.safetensors.index.json"
    index = json.loads(index_path.read_text())["weight_map"]
    headers = {}

    def spec(name):
        if (
            name.endswith(".scale")
            and name not in index
            and "model." + name not in index
        ):
            name = name[:-6] + ".weight_scale"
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

    layout = detect(
        config,
        json.loads(metadata.read_text()) if metadata.exists() else {},
        {k[6:] if k.startswith("model.") else k for k in index},
        spec,
    )

    if layout in ("channel_int8", "packed_int4", "full_int8"):
        _, shape = spec("layers.2.ffn.experts.0.w1.weight")
        dtype, output = spec("layers.0.attn.wo_a.weight")
        if dtype not in ("BF16", "I8") or output != (8192, 4096):
            raise ValueError("Invalid attention output projection")
        bits = 8 * shape[1] // config["hidden_size"]
        if (
            config.get("expert_weight_bits", bits) != bits
            or config.get("wo_a_weight_dtype", dtype) != dtype
        ):
            raise ValueError(
                "Expert packing or wo_a dtype conflicts with checkpoint metadata"
            )
        config["expert_weight_bits"] = bits
        config["wo_a_weight_dtype"] = dtype
    return layout


def checkpoint_layout(model_path, config=None):
    directory = Path(model_path)
    if config is None:
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "deepseek_v4":
        return ""
    if config.get("dspark_block_size") == 5:
        return identify(directory, config)
    description = directory / "quant_model_description.json"
    if description.is_file():
        metadata = json.loads(description.read_text(encoding="utf-8"))
        if metadata.get("model_quant_type") == "W8A8_DYNAMIC":
            config["model_quant_type"] = "W8A8_DYNAMIC"
    if config.get("model_quant_type") == "W8A8_DYNAMIC":
        return "dynamic_offset"
    quant = config.get("quantization_config") or config.get("compression_config") or {}
    if quant.get("quant_method") == "fp8":
        return "block_fp8"
    if quant.get("quant_method") == "smoothquant" and quant.get("bits") == 8:
        return "full_int8"
    if quant.get("quant_method") == "compressed-tensors" and not any(
        (directory / name).is_file()
        for name in (
            "model.safetensors.index.json",
            "quant_model_weights.safetensors.index.json",
        )
    ):
        bits = config.get("expert_weight_bits")
        dtype = config.get("wo_a_weight_dtype")
        if bits in (4, 8) and dtype in ("BF16", "I8"):
            if bits == 4:
                return "packed_int4"
            return "full_int8" if dtype == "I8" else "channel_int8"
        raise ValueError(
            "Missing expert packing or wo_a dtype for a checkpoint without a shard index"
        )
    return identify(directory, config)
