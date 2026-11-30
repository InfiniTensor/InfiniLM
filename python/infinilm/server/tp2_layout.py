"""Check both native TP ranks against checkpoint shapes and physical KV capacity."""

import json
import struct
from pathlib import Path


def _rank_shape(name, shape, kv_heads):
    """Apply the dense Qwen3/Llama weight partitions used by the native engine."""
    parts = name.split(".")
    projection, parameter = parts[-2:]
    if projection in {"q_proj", "gate_proj", "up_proj"} or (
        projection in {"k_proj", "v_proj"} and kv_heads > 1
    ):
        axis = 0
    elif projection in {"o_proj", "down_proj"} and parameter == "weight":
        axis = 1
    else:
        # Both text embeddings, norms, row biases and a single KV head are replicated.
        return shape
    local = list(shape)
    if local[axis] % 2:
        raise ValueError(
            f"Checkpoint tensor `{name}` cannot be divided between two ranks."
        )
    local[axis] //= 2
    return local


def verify_layout(model, server):
    """Verify physical device, BF16 dtype and shape before exposing a TP2 contract."""
    from _infinilm import InferEngine, _core

    model_dir = Path(server.model_path)
    cfg = json.loads((model_dir / "config.json").read_text())
    index = model_dir / "model.safetensors.index.json"
    if index.is_file():
        shards = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    else:
        shards = sorted(p.name for p in model_dir.glob("*.safetensors"))
    if not shards:
        raise ValueError("TP2 layout verification requires safetensors weights.")
    reference = {}
    for shard in shards:
        with (model_dir / shard).open("rb") as f:
            header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
            reference.update(
                {k: v["shape"] for k, v in header.items() if k != "__metadata__"}
            )
    if cfg.get("tie_word_embeddings") and "model.embed_tokens.weight" in reference:
        reference.setdefault("lm_head.weight", reference["model.embed_tokens.weight"])

    kv_heads = cfg["num_key_value_heads"]
    head_dim = cfg.get("head_dim")
    if head_dim is None:
        head_dim = cfg["hidden_size"] // cfg["num_attention_heads"]
    kv_shape = [
        2,
        server.num_blocks,
        server.block_size,
        max(1, kv_heads // 2),
        head_dim,
    ]
    expected_device = {
        "nvidia": _core.Device.Type.NVIDIA,
        "cuda": _core.Device.Type.NVIDIA,
        "metax": _core.Device.Type.METAX,
    }[server.device.split(":", 1)[0]]

    def checked_bytes(tensor, shape, rank, name):
        if (
            tensor.device.type != expected_device
            or tensor.device.index != rank
            or tensor.dtype != _core.DataType.BFLOAT16
            or list(tensor.shape) != shape
        ):
            raise ValueError(
                f"TP2 layout mismatch for `{name}` on rank {rank}. Expected {shape} "
                f"BF16 on {expected_device}:{rank}, got {list(tensor.shape)} "
                f"{tensor.dtype} on {tensor.device}."
            )
        return 2 * tensor.numel()

    params = InferEngine.state_dict(model)
    cache = InferEngine.get_kv_cache(model)
    if len(params) != 2 or len(cache) != 2:
        raise ValueError("Both TP2 ranks must expose weights and KV storage.")
    ranks = []
    for rank, (weights, layers) in enumerate(zip(params, cache)):
        if (
            len(layers) != cfg["num_hidden_layers"]
            or weights.keys() != reference.keys()
        ):
            raise ValueError(
                f"TP2 parameter keys or attention layer count differ on rank {rank}."
            )
        ranks.append(
            {
                "rank": rank,
                "parameter_bytes": sum(
                    checked_bytes(
                        t, _rank_shape(name, reference[name], kv_heads), rank, name
                    )
                    for name, t in weights.items()
                ),
                "kv_bytes": sum(checked_bytes(t, kv_shape, rank, "KV") for t in layers),
            }
        )
    return ranks
