import os
import time
from pathlib import Path

STARTUP = {
    "INFINILM_DSV4_BATCHED_MHC_PRE": "1",
    "INFINILM_DSV4_C4_DECODE_ROW_SHARD": "1",
    "INFINILM_DSV4_C4_FLASHMLA_SCHEDULE": "1",
    "INFINILM_DSV4_C4_PROJECT_LOCAL": "1",
    "INFINILM_DSV4_COMPRESS_PROJECTION": "packed",
    "INFINILM_DSV4_DIRECT_WO_A": "1",
    "INFINILM_DSV4_FUSED_C4_INDEX_KEY": "1",
    "INFINILM_DSV4_GRAPH_QKV_JOIN": "1",
    "INFINILM_DSV4_PACKED_RAGGED_PREFILL_MLA": "1",
    "INFINILM_DSV4_PACK_MOE_GATE": "1",
    "INFINILM_DSV4_PARTIAL_DECODE_MLA": "1",
    "INFINILM_DSV4_RAGGED_MHC_PRE": "1",
    "INFINILM_DSV4_RAGGED_WO_A": "1",
    "INFINIOPS_DSV4_C4_DECODE_HEAD_GROUPS": "1",
    "INFINIOPS_DSV4_C4_DECODE_TILE": "1",
    "INFINIOPS_DSV4_C4_EXPAND_SCORE_Q": "1",
    "INFINIOPS_DSV4_C4_SCORE_BITS_TOPK": "1",
    "INFINIOPS_DSV4_C4_SCORE_MMAC": "1",
    "INFINIOPS_DSV4_C4_SHARED_SCORE_KEYS": "1",
    "INFINIOPS_DSV4_EXPERT_COALESCED_WRITE": "1",
    "INFINIOPS_DSV4_FLASHMLA_H16": "1",
    "INFINIOPS_DSV4_I8_DECODE_TILE": "1",
    "INFINIOPS_DSV4_MHC_POST_PAIRS": "1",
    "INFINIOPS_DSV4_MLA_ALL_SPLITS": "1",
    "INFINIOPS_DSV4_MLA_INDEPENDENT_SPLITS": "1",
    "INFINIOPS_DSV4_PREFILL_DECODED_PAGES": "1",
    "INFINI_HYGON_MOE_DECODE_ROUTED": "1",
    "INFINI_HYGON_MOE_DECODE_SHARED": "1",
}


def flags(case, role, overrides=None):
    opts = dict.fromkeys(
        (
            "GRAPH_PACKED_SHARED_EXPERT_CONSTANTS",
            "GRAPH_DRAFT_Q1",
            "GRAPH_C8",
            "GRAPH_C3_DRAFT_PACKED",
            "GRAPH_C3_DIRECT_COMMIT",
            "GRAPH_C3_TARGET_BATCH",
            "GRAPH_C3_TARGET_MATRIX",
            "GRAPH_C3_SHARED_TARGET_PLAN",
            "GRAPH_PLAN_RECEIPT",
            "GRAPH_C3_PACKED_MHC_PRE",
            "GRAPH_C3_DRAFT_REUSE",
            "GRAPH_C3_DRAFT_PLAN_CACHE",
            "GRAPH_C8_TARGET_BATCH",
            "GRAPH_C8_TARGET_MATRIX",
            "GRAPH_C8_PACKED_MHC_PRE",
            "GRAPH_C8_VERIFY_MLA_GROUPS",
            "GRAPH_C8_TARGET_ARGMAX",
            "GRAPH_C8_PACKED_COLLECTIVES",
        ),
        "1",
    )
    opts["GRAPH_C3_TARGET_PLAN_CACHE"] = "0"
    n = case["length"]
    opts["GRAPH_C3_DRAFT_PLAN_CACHE_32"] = "1" if n >= 3073 else "0"
    opts["GRAPH_C8_C128_STATE_ONLY"] = "0" if n >= 3073 else "1"
    for name in ("SHARED_EXPERT_TILES", "ROUTED_EXPERT_TILES", "PROJECTION_TILES"):
        opts[f"GRAPH_C8_{name}"] = "1" if case["width"] > 1 else "0"
    if role != "baseline" and n <= 1024:
        opts["GRAPH_C8_SHARED_EXPERT_TILES"] = "0"
    if role == "tile12":
        opts["GRAPH_C8_ROUTED_EXPERT_TILE12"] = "1"
    chosen = {f"INFINILM_MTP_{name}": value for name, value in opts.items()}
    token_budget = (
        max(n, case["token_budget"])
        if "agent" in case["tags"]
        else case["token_budget"]
    )
    chosen.update(
        INFINI_HYGON_MOE_M12_GROUP="1",
        INFINI_HYGON_MOE_M9_GROUP="1",
        INFINILM_MAX_NUM_BATCHED_TOKENS=str(token_budget),
    )
    if overrides:
        chosen.update(overrides)
    os.environ.update(STARTUP)
    os.environ.update(chosen)
    return chosen


def configure_mtp(blocks, budget=4096):
    """Configure a single ordered TP8 worker before importing the native engine."""
    # Reserve a private verification page. Limit retained graphs when KV
    # pages compete with the target and draft for device memory.
    constrained = blocks >= 512
    os.environ.update(
        INFINICCL_TP8="ordered",
        IND03_BURST="16",
        IND03_TARGET_PAD_OWNERS="16",
        IND03_TARGET_PREFILL_PACK="1" if constrained else "0",
        INFINILM_MTP_GRAPH_C8_C4_ROW_SHARD="1" if constrained else "0",
    )
    flags(
        dict(width=2, tags=[], length=budget, token_budget=budget),
        "optimized",
        {
            "INFINIOPS_DSV4_WIDE_DECODE_EXPERTS": "1",
            "INFINILM_MTP_GRAPH_C8_PACKED_DRAFT_ATTN": "0",
            "INFINILM_MTP_GRAPH_C8_ROUTED_EXPERT_TILE12": "1",
            "INFINILM_MTP_GRAPH_C8_SHARED_EXPERT_TILES": "0",
            "INFINILM_MTP_GRAPH_C8_ROUTED_EXPERT_TILES": "0",
        },
    )
    if blocks >= 512:
        os.environ.update(INFINILM_DSV4_EXACT_CACHE="1", INFINILM_DSV4_TRIM_PREFILL="1")
    os.environ.update(
        INFINILM_MTP_GRAPH_C3_TARGET_PLAN_CACHE="0" if constrained else "1",
        INFINILM_MTP_GRAPH_C8_C128_STATE_ONLY="0" if constrained else "1",
        INFINILM_MTP_GRAPH_C3_DRAFT_PLAN_CACHE_32="0" if constrained else "1",
    )


def create_engine(model, shape):
    """Reserve pages for the declared upper bounds on prompt and output."""
    pairs = [tuple(map(int, item.split("x"))) for item in shape.split()]
    if not pairs or any(
        not 1 <= b <= 16 or not 1 <= length <= 4096 for b, length in pairs
    ):
        raise ValueError(shape)
    budget = int(os.getenv("IND03_PREFILL_BUDGET", "4096"))
    if budget < max(length for _, length in pairs):
        raise ValueError("Prefill budget must fit the longest prompt")
    blocks = max(32, max(b * ((2 * length + 255) // 256) for b, length in pairs))
    configure_mtp(blocks, budget)
    from infinilm import configure_checkpoint

    configure_checkpoint(model)
    from infinilm.llm.llm import LLM

    print("InfiniLM start", time.strftime("%T"), model)
    llm = LLM(
        model_path=model,
        device="hygon",
        dtype="bfloat16",
        tensor_parallel_size=8,
        max_batch_size=16,
        num_blocks=blocks,
        block_size=256,
        max_cache_len=8448,
        attn_backend="paged-attn",
        enable_prefix_caching=False,
        chunked_prefill_size=0,
        enable_graph=True,
        enable_deepseek_v4_mtp=True,
        draft_model_path=model,
        num_draft_tokens=2,
    )
    print("InfiniLM initialized", time.strftime("%T"))
    if os.getenv("IND03_BACKEND"):
        backend = str(Path(os.environ["IND03_BACKEND"], "libinfiniops.so").resolve())
        loaded = {
            ln.split()[-1]
            for ln in Path("/proc/self/maps").read_text().splitlines()
            if "/libinfiniops.so" in ln
        }
        if loaded != {backend}:
            raise RuntimeError(f"InfiniOps mismatch {loaded}")
        print("verified InfiniOps", backend)
    return llm, None
