"""DeepSeek V4 Flash architecture and quantization metadata."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LayerSpec:
    layer_id: int
    is_mtp: bool
    compression_ratio: int
    rope_theta: float
    uses_yarn: bool
    uses_overlap: bool
    uses_indexer: bool
    uses_hash_routing: bool


@dataclass(frozen=True)
class V4Spec:
    # Keep the complete source object; none of its keys are rewritten for an
    # older DeepSeek or dense Llama/Qwen implementation.
    original_config: dict[str, Any]
    layers: tuple[LayerSpec, ...]
    quantization_family: str
    tensor_parallel_size: int

    @classmethod
    def from_config(
        cls, config: dict[str, Any], tensor_parallel_size: int = 8
    ) -> "V4Spec":
        if not isinstance(config, dict):
            raise TypeError("config must be a mapping")
        exact = {
            "model_type": "deepseek_v4",
            "hidden_size": 4096,
            "num_hidden_layers": 43,
            "num_nextn_predict_layers": 1,
            "num_attention_heads": 64,
            "num_key_value_heads": 1,
            "head_dim": 512,
            "qk_rope_head_dim": 64,
            "q_lora_rank": 1024,
            "o_lora_rank": 1024,
            "o_groups": 8,
            "sliding_window": 128,
            "index_n_heads": 64,
            "index_head_dim": 128,
            "index_topk": 512,
            "n_routed_experts": 256,
            "n_shared_experts": 1,
            "num_experts_per_tok": 6,
            "num_hash_layers": 3,
            "moe_intermediate_size": 2048,
            "scoring_func": "sqrtsoftplus",
            "topk_method": "noaux_tc",
            "norm_topk_prob": True,
            "routed_scaling_factor": 1.5,
            "hc_mult": 4,
            "hc_sinkhorn_iters": 20,
            "hc_eps": 1e-6,
            "rms_norm_eps": 1e-6,
            "swiglu_limit": 10.0,
            "vocab_size": 129280,
            "rope_theta": 10000,
            "compress_rope_theta": 160000,
            "max_position_embeddings": 1048576,
            "tie_word_embeddings": False,
            "hidden_act": "silu",
            "attention_bias": False,
        }
        for name, wanted in exact.items():
            actual = config.get(name)
            if actual != wanted or (type(wanted) is bool and type(actual) is not bool):
                raise ValueError(
                    f"unchanged V4-Flash configuration required: {name}={actual!r}, expected {wanted!r}"
                )
        precisions = [config[key] for key in ("dtype", "torch_dtype") if key in config]
        if not precisions or any(value != "bfloat16" for value in precisions):
            raise ValueError(
                "the original unquantized activation/parameter dtype must remain bfloat16"
            )
        if tensor_parallel_size != 8:
            raise ValueError("this exact checkpoint integration is designed for TP8")
        rope = config.get("rope_scaling")
        if not isinstance(rope, dict):
            raise ValueError("original YaRN configuration is required")
        for name, wanted in {
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 16,
            "original_max_position_embeddings": 65536,
        }.items():
            if rope.get(name) != wanted:
                raise ValueError(f"original YaRN field changed: {name}")
        kinds = [rope[key] for key in ("type", "rope_type") if key in rope]
        if not kinds or any(value != "yarn" for value in kinds):
            raise ValueError("only the unchanged V4 YaRN RoPE is accepted")
        ratios = config.get("compress_ratios")
        # The 44th entry belongs to the real MTP block (absolute layer ID 43).
        expected = [0, 0] + [4 if i % 2 == 0 else 128 for i in range(2, 43)] + [0]
        if ratios != expected:
            raise ValueError(
                "expected the original 43-layer C4/C128 schedule plus MTP ratio 0"
            )
        quant = config.get("quantization_config")
        if not isinstance(quant, dict):
            raise ValueError(
                "quantization_config is required; a dense surrogate is forbidden"
            )
        method = quant.get("quant_method")
        if method == "smoothquant":
            for name, wanted in {
                "bits": 8,
                "quant_mode": "SmoothQuant",
                "input_quant_method": "per_token",
                "group_size": 128,
                "weight_precision": "int8",
                "activation_precision": "int8",
                "only_expert_per_group": True,
                "expert_weight_precision": "int4",
                "experts_weight_bits": 4,
                "expert_activation_precision": "int8",
                "force_use_weightonly_except_expert": False,
            }.items():
                if quant.get(name) != wanted:
                    raise ValueError(f"mixed INT8/INT4 W4A8 field changed: {name}")
            family = "quanttools_mixed_int8_int4_w4a8_group128"
        elif method == "compressed-tensors":
            # Detailed group membership is validated from each original config
            # group and tensor header by the metadata inspector, not guessed from
            # the generic CompressedTensors W8A8 class in base_002.
            if (
                not isinstance(quant.get("config_groups"), dict)
                or not quant["config_groups"]
            ):
                raise ValueError("compressed-tensors config_groups are required")
            if quant.get("quantization_status") != "compressed":
                raise ValueError("only the stored compressed checkpoint is accepted")
            family = "compressed_tensors_mixed_precision_requires_group_validation"
        else:
            raise ValueError(
                f"unsupported V4 quantization method: {method!r}; no NONE fallback"
            )
        layers = tuple(
            LayerSpec(
                layer_id=i,
                is_mtp=i == 43,
                compression_ratio=ratio,
                rope_theta=float(
                    config["compress_rope_theta"] if ratio else config["rope_theta"]
                ),
                uses_yarn=bool(ratio),
                uses_overlap=ratio == 4,
                uses_indexer=ratio == 4,
                uses_hash_routing=i < 3,
            )
            for i, ratio in enumerate(ratios)
        )
        return cls(copy.deepcopy(config), layers, family, tensor_parallel_size)

    def rank_partition(self, rank: int) -> dict[str, tuple[int, int]]:
        if type(rank) is not int or not 0 <= rank < self.tensor_parallel_size:
            raise ValueError("rank must be an integer in [0, 8)")
        # Author layout: head/group/vocab tensor parallelism; whole experts are
        # partitioned by rank. Shared expert and hash lookup remain replicated.
        return {
            "attention_heads": (rank * 8, (rank + 1) * 8),
            "index_heads": (rank * 8, (rank + 1) * 8),
            "output_groups": (rank, rank + 1),
            "routed_experts": (rank * 32, (rank + 1) * 32),
            "vocabulary": (rank * 16160, (rank + 1) * 16160),
        }
