"""V2 startup defaults. Only omitted CLI fields are candidates for tuning."""

import logging

logger = logging.getLogger(__name__)

# Keep argparse defaults unset for these fields. In particular, False, zero,
# and an explicit value identical to the generic default are all user choices.
_GENERIC = {
    "block_size": 256,
    "attn": "flash-attn",
    "enable_graph": False,
    "dp_comm_strategy": "gather",
    "max_num_batched_tokens": 16384,
    "chunked_prefill_size": 8192,
    "moe_align_block_size": None,  # defer to the checkpoint / native model
    "max_batch_size": None,
    "engram_config": None,
    "num_blocks": 128,
}


def _hygon_defaults(args, model):
    yield "hygon", {"block_size": 64}
    if model.get("model_type") == "deepseek_v41":
        defaults = {
            "attn": "default",
            "max_batch_size": 32,
            "chunked_prefill_size": 512,
            "max_num_batched_tokens": 512,
            "engram_config": {"placement": "cpu"},
        }
        context = model.get("text_config", {}).get("max_position_embeddings")
        if context and args.max_total_tokens is None:
            page = args.block_size or 64
            defaults["num_blocks"] = (context + page - 1) // page
        yield "hygon/deepseek-v41", defaults
    # Full BF16 checkpoint, two attention replicas, dense expert exchange.
    # See docs/v2-multinode-dp-ep.md for the benchmark and scope.
    if (
        (args.nnodes, args.tp, args.dp_size, args.ep_size) == (2, 16, 2, 16)
        and args.moe_a2a_backend == "none"
        and model.get("model_type") == "qwen3_moe"
        and model.get("num_hidden_layers") == 94
        and model.get("hidden_size") == 4096
        and model.get("moe_intermediate_size") == 1536
        and model.get("num_experts") == 128
        and model.get("num_experts_per_tok") == 8
        and (model.get("torch_dtype") or model.get("dtype")) == "bfloat16"
        and not model.get("quantization_config")
    ):
        yield (
            "hygon/qwen3-235b-bf16/dp2-tp8-ep16",
            {
                "attn": "flash-attn",
                "dp_comm_strategy": "gather",
                "enable_graph": False,
                "moe_align_block_size": 64,
                "chunked_prefill_size": 2048,
                "max_num_batched_tokens": 2048,
            },
        )


_PLATFORMS = {"hygon": _hygon_defaults}


def resolve_defaults(args, model):
    """Apply generic, platform and model preferences once, before validation."""
    choices = {key: (value, "generic") for key, value in _GENERIC.items()}
    platform = _PLATFORMS.get(args.device)
    if platform:
        for profile, defaults in platform(args, model):
            for key, value in defaults.items():
                choices[key] = value, profile

    decisions = []
    for key, (preferred, source) in choices.items():
        if key == "num_blocks" and args.max_total_tokens is not None:
            decisions.append(f"max_total_tokens={args.max_total_tokens} (CLI)")
            continue
        value = getattr(args, key)
        if value is None:
            setattr(args, key, preferred)
            if preferred is not None:
                decisions.append(f"{key}={preferred} ({source})")
        else:
            reason = "CLI"
            if preferred is not None and value != preferred:
                reason += f", overrides {source}={preferred}"
            decisions.append(f"{key}={value} ({reason})")
    logger.info("V2 serving policy: %s", "; ".join(decisions))


def validate_backends(args):
    """Reject unsupported combinations without substituting another backend."""
    if (
        args.device == "hygon"
        and args.attn in ("flash-attn", "paged-attn")
        and args.block_size != 64
    ):
        raise ValueError("Hygon V2 paged decode requires --page-size 64")
    if args.dp_comm_strategy == "sum-len" and (
        args.dp_size < 2 or args.moe_a2a_backend == "sparse"
    ):
        raise ValueError("sum-len requires DP attention and a dense expert exchange")
    if args.moe_runner_backend == "deep_gemm" and args.moe_a2a_backend == "none":
        raise ValueError("DeepGEMM requires sparse or sparse-prefill dispatch")
    if args.moe_a2a_backend != "none" and (args.dp_size == 1 or args.device != "hygon"):
        raise ValueError("sparse EP requires Hygon DP attention")
    if (
        args.ep_size > 1
        and args.enable_graph
        and (
            args.device != "hygon"
            or args.dp_size < 2
            or args.moe_a2a_backend == "sparse"
            or args.piecewise_cuda_graph_tokens is not None
            or args.prefill_cuda_graph_backend == "full"
            or args.mem_fraction_static is not None
        )
    ):
        raise ValueError(
            "EP graphs require Hygon DP attention, fixed KV capacity, dense decode and eager prefill"
        )
    if args.prefill_cuda_graph_backend == "full" and args.attn != "flash-attn":
        raise ValueError("full prefill graphs require --attention-backend flash-attn")
