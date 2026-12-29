"""Qwen4 sparse attention checkpoint mapping."""

from infinilm.modeling_utils import _remap_qwen4_moe


def test_qwen4_sparse_attention_weight_mapping():
    config = {
        "text_config": {
            "linear_key_head_dim": 128,
            "linear_num_key_heads": 16,
            "num_experts": 256,
            "moe_intermediate_size": 512,
        }
    }
    prefix = "model.language_model.layers.3.self_attn."
    projections = {f"{part}_proj.weight": object() for part in ("q", "k", "v", "o")}
    weights = {prefix + name: value for name, value in projections.items()}
    for name in ("index_qk_proj", "q_layernorm", "k_layernorm"):
        projections[f"indexer.{name}.weight"] = object()
        weights[prefix + f"indexer.{name}.weight"] = projections[
            f"indexer.{name}.weight"
        ]
    weights["mtp.layers.0.self_attn.q_proj.weight"] = object()

    assert _remap_qwen4_moe(weights, config) == {
        "model.layers.3.self_attn." + name: value for name, value in projections.items()
    }
