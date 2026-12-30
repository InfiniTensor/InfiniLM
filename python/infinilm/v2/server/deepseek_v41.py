"""Single-node eager DeepSeek V4.1 text serving."""

import json
import logging
import math
import os
from concurrent.futures import ThreadPoolExecutor

import torch

from infinilm import _core as infinicore
from infinilm.v2 import _native_v2
from infinilm.v2.models.deepseek_v41 import AttentionCheckpoint
from infinilm.v2.server.deepseek_memory import plan_memory

logger = logging.getLogger(__name__)


def rope_table(config, length, compressed):
    dim = config["qk_rope_head_dim"]
    base = config["compress_rope_theta" if compressed else "rope_theta"]
    freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if compressed:
        scaling = config["rope_scaling"]
        original = scaling["original_max_position_embeddings"]

        def coordinate(turns):
            return (
                dim * math.log(original / (2 * math.pi * turns)) / (2 * math.log(base))
            )

        lo = max(0, math.floor(coordinate(scaling["beta_fast"])))
        hi = min(dim - 1, math.ceil(coordinate(scaling["beta_slow"])))
        smooth = 1 - ((torch.arange(dim // 2) - lo) / (hi - lo or 0.001)).clamp(0, 1)
        freq = freq / scaling["factor"] * (1 - smooth) + freq * smooth
    angles = torch.outer(torch.arange(length), freq)
    cis = torch.polar(torch.ones_like(angles), angles)
    return torch.cat((cis.real, cis.imag), dim=1).contiguous()


def load_engine(args):
    if not hasattr(_native_v2, "DeepSeekServingEngine"):
        raise RuntimeError("Rebuild V2 with DeepSeek V4.1 InfiniOps support")
    config = args.model_config["text_config"]
    depth = args.deepseek_num_layers
    if depth is None:
        depth = config["num_hidden_layers"]
    if not 1 <= depth <= config["num_hidden_layers"]:
        raise ValueError("Invalid DeepSeek serving depth")
    placement = (args.engram_config or {}).get("placement", "gpu")
    if (
        args.device != "hygon"
        or args.nnodes != 1
        or args.dp_size != 1
        or args.ep_size != 1
        or args.rank_executor != "thread"
        or args.enable_graph
        or args.skip_load
        or args.attn != "default"
        or args.moe_align_block_size is not None
    ):
        raise ValueError(
            "DeepSeek V4.1 requires Hygon eager threaded TP, native sparse attention and real weights"
        )
    slots = args.max_batch_size
    if not slots or args.tp > torch.cuda.device_count():
        raise ValueError(
            "Specify --max-running-requests and expose all requested TP devices"
        )
    context = args.context_length
    logger.warning(
        "DeepSeek V4.1: %d/%d layers, TP%d, %d slots, context %d, prefix reuse disabled, Engram %s",
        depth,
        config["num_hidden_layers"],
        args.tp,
        slots,
        context,
        placement,
    )
    local = rope_table(config, context, False)
    compressed = rope_table(config, context, True)

    def load(rank):
        with torch.cuda.device(rank):
            checkpoint = AttentionCheckpoint(
                args.model, args.tp, rank, "cuda", engram_placement=placement
            )
            data = dict(
                **checkpoint.load_text_weights(),
                **checkpoint.engram_state(slots),
                local_rope=local.cuda(),
                compressed_rope=compressed.cuda(),
                blocks=[],
            )
            for layer in range(depth):
                data["blocks"].append(checkpoint.load_block(layer))
                if rank == 0:
                    logger.info("DeepSeek rank 0 loaded layer %d/%d", layer + 1, depth)
            torch.cuda.synchronize()
            logger.info(
                "Loaded DeepSeek rank %d: %.2f GiB checkpoint tensors",
                rank,
                torch.cuda.memory_allocated() / 2**30,
            )
            return data

    with ThreadPoolExecutor(max_workers=args.tp) as pool:
        weights = list(pool.map(load, range(args.tp)))

    # Loader temporaries are not part of the serving budget. Reclaim them
    # once, after all loads retire and before creating native TP workers.
    torch.cuda.empty_cache()
    devices = [torch.cuda.mem_get_info(i) for i in range(args.tp)]
    rank, budget, plan = plan_memory(
        config,
        args,
        devices,
        bool(os.getenv("INFINI_HCU_SPARSE_LIBRARY")),
        fused_mhc=bool(os.getenv("INFINI_HCU_MHC_LIBRARY")),
    )
    if plan.context < config["max_position_embeddings"] and not args.explicit_context:
        logger.warning(
            "DeepSeek single-request limit capped at %d tokens (prompt + output; model limit %d)",
            plan.context,
            config["max_position_embeddings"],
        )
    args.num_blocks, args.context_length = plan.pages, plan.context
    logger.info(
        "DeepSeek memory: limiting_rank=%d free_bytes=%d budget_bytes=%d "
        "kv_bytes=%d score_bytes=%d provider_reserve=%d scratch_reserve=%d "
        "pages=%d slots=%d context=%d workspace_cells=%d",
        rank,
        devices[rank][0],
        budget,
        plan.kv,
        plan.scores,
        plan.vendor,
        plan.scratch,
        plan.pages,
        slots,
        plan.context,
        plan.cells,
    )

    class Engine(_native_v2.DeepSeekServingEngine):
        hf_config = args.model_config
        hf_generation_config = {}
        max_running_requests = slots
        supports_logprobs = _native_v2.supports_logprobs(
            infinicore.device("hygon", 0)._underlying.type
        )
        supports_stochastic_sampling = supports_logprobs
        eos_token_ids = [hf_config["eos_token_id"]]

    return Engine(
        json.dumps(config),
        weights,
        slots,
        args.num_blocks,
        args.block_size,
        plan.context,
        args.max_num_batched_tokens,
        args.chunked_prefill_size,
        args.schedule_policy,
        plan.cells,
    )
