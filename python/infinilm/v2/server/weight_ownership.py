"""Ownership of contiguous MoE expert shards across nodes or local EP ranks."""


def owns_weight(config, key, rank, partitions):
    _, matched, suffix = key.partition(".mlp.experts.")
    if not matched:
        return True
    expert = int(suffix.split(".", 1)[0])
    total = config["num_experts"]
    if not 0 <= expert < total:
        raise ValueError(f"Invalid expert index: {key}")
    return expert // (total // partitions) == rank
