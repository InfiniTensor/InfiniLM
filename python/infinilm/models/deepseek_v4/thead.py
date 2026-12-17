"""Load THEAD dynamic W8A8 shards into Cambricon V4 projections."""


def prepare_shard(params, keys):
    import torch

    result = {}
    for key, weight in params.items():
        if key.endswith(".scale") or (
            key.startswith("mtp.") and "mtp.0.enorm.weight" not in keys
        ):
            continue
        if weight.dtype != torch.int8:
            result[key] = weight
            continue
        prefix = key.removesuffix(".weight")
        scale = params[prefix + ".scale"]
        if (
            weight.ndim != 2
            or scale.shape != (weight.size(0), 1)
            or scale.dtype != torch.float32
        ):
            raise ValueError(f"Invalid per-channel scale for {key}")
        if prefix + ".qweight" in keys:
            result[prefix + ".qweight"] = weight
            result[prefix + ".per_channel_scale"] = scale.flatten()
            # No SmoothQuant transform in THEAD; activations are quantized per token.
            result[prefix + ".smooth"] = torch.ones(
                weight.size(1), dtype=torch.bfloat16
            )
        elif key in keys:
            result[key] = (weight.float() * scale).to(torch.bfloat16)
        else:
            raise ValueError(f"Unbound V4 projection: {key}")
    return result
