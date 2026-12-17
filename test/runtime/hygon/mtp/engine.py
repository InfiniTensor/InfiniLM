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
    if role != "baseline" and n == 1024:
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


def create_engine(model, shape):
    """Use the shape selected by configure_shape in the dedicated worker process."""
    if shape not in (
        "16x128",
        "4x1024",
        "16x1024",
        "4x4096",
        "16x4096",
        "4x4096 16x4096",
    ):
        raise ValueError(shape)
    for name in list(os.environ):
        if name.startswith(
            ("INFINILM_MTP_", "INFINILM_DSV4_", "INFINIOPS_DSV4_", "INFINI_HYGON_MOE_")
        ):
            os.environ.pop(name)
    if os.getenv("IND03_FULL_ROUTED") == "1":
        os.environ.setdefault("IND03_SORT_DRAFT", "1")
    if os.getenv("IND03_SKIP_EMPTY") == "1":
        os.environ["INFINIOPS_DSV4_COMPRESS_SKIP_EMPTY"] = "1"
    shapes = shape.split()
    budget = (
        4096
        if any("4096" in k for k in shapes)
        else 2048
        if "16x1024" in shapes
        else 8192
    )
    if shapes == ["16x1024"] and os.getenv("IND03_PREFILL_BUDGET"):
        budget = int(os.environ["IND03_PREFILL_BUDGET"])
        assert budget in (2048, 4096, 8192)

    def select(b, length):
        return flags(
            dict(width=2, tags=[], length=length, token_budget=budget),
            "optimized",
            {
                "INFINILM_MTP_GRAPH_C3_TARGET_PLAN_CACHE": "1"
                if b == 16 and length == 128 and os.getenv("IND03_CACHE") == "1"
                else "0",
                "INFINILM_MTP_GRAPH_C3_DRAFT_PLAN_CACHE_32": "1"
                if length >= 3073
                or os.getenv("IND03_SORT_DRAFT") == "1"
                and b > 4
                and length == 128
                else "0",
                "INFINIOPS_DSV4_WIDE_DECODE_EXPERTS": os.getenv("IND03_WIDE", "0"),
                "INFINILM_MTP_GRAPH_C8_PACKED_DRAFT_ATTN": os.getenv(
                    "IND03_DRAFT", "0"
                ),
                "INFINILM_MTP_GRAPH_C8_ROUTED_EXPERT_TILE12": "1",
                "INFINILM_MTP_GRAPH_C8_SHARED_EXPERT_TILES": "0"
                if (b == 16 or os.getenv("IND03_SINGLE_SHARED") == "1")
                and os.getenv("IND03_FULL_SHARED") == "1"
                else "1",
                "INFINILM_MTP_GRAPH_C8_ROUTED_EXPERT_TILES": "0"
                if b == 16 and os.getenv("IND03_FULL_ROUTED") == "1"
                else "1",
            },
        )

    # Budget the pool for the simultaneous requests in this engine group.
    blocks = (
        144
        if any("4096" in k for k in shapes)
        else 132
        if "16x1024" in shapes
        else 32
        if shapes == ["16x128"]
        else 64
    )
    print("pool blocks", blocks, "shapes", shapes)
    start_b, start_l = map(int, (shapes[0] if shapes else "16x128").split("x"))
    select(start_b, start_l)
    allowed = os.sched_getaffinity(0)
    isolate = bool(
        shapes
        and os.getenv("IND03_PIN_DRIVER", "1") == "1"
        and os.getenv(
            "IND03_RESERVE", "1" if shapes in (["16x128"], ["4x1024"]) else "0"
        )
        == "1"
        and len(allowed) > 8
    )
    driver_core = 15 if 15 in allowed else max(allowed)
    if isolate:
        # Worker threads inherit this mask. Rebind only the submitter after engine startup.
        reserved = {driver_core}
        if os.getenv("IND03_ISOLATE_L3") == "1":
            cache = Path(
                f"/sys/devices/system/cpu/cpu{driver_core}/cache/index3/shared_cpu_list"
            )
            for group in cache.read_text().strip().split(","):
                e = list(map(int, group.split("-")))
                reserved.update(range(e[0], e[-1] + 1))
            assert len(allowed - reserved) >= 16
            print("reserve LLC", sorted(reserved))
        os.sched_setaffinity(0, allowed - reserved)
        print("reserve CPU for submitter", driver_core)
    os.environ.pop("IND03_PEER_READY", None)
    peer = None
    if os.environ.get("IND03_PEER") == "1":
        import ctypes

        filename = "tp8_short.so" if shapes == ["16x128"] else "tp8.so"
        peer = ctypes.CDLL(
            str((Path(os.environ.get("INF_EXT", ".")) / filename).resolve()),
            mode=ctypes.RTLD_GLOBAL,
        )
        print("TP8 library", filename, os.getenv("INF_EXT"))
        if peer.ind03_init() != 0:
            raise RuntimeError("TP8 peer initialization failed")
        os.environ["IND03_PEER_READY"] = "1"
        print("TP8 peer reduction enabled")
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
    # Only pin the foreground submitter after model/rank threads have started.
    # Keep the 8 TP workers and RCCL workers free to use their original affinity.
    pin = None
    if shapes and os.getenv("IND03_PIN_DRIVER", "1") == "1":
        pin = driver_core
        os.sched_setaffinity(0, {pin})
        assert os.sched_getaffinity(0) == {pin}
        print("driver affinity", pin)
    engine = llm.engine
    schedule = engine.scheduler.schedule

    def tuned():
        batch = schedule()
        if batch:
            p = batch.is_prefill
            os.environ.update(
                INFINIOPS_DSV4_C4_EXACT_EXP="1" if p else "decode",
                INFINIOPS_DSV4_C4_STORE_RMS_REF="0" if p else "1",
                INFINIOPS_DSV4_WQA_SCALE_FIRST=str(int(p)),
                INFINIOPS_DSV4_WKV_PREFILL_SCALE_FIRST=str(int(p)),
                INFINIOPS_DSV4_WQA_DECODE_SCALE_FIRST=str(int(not p)),
                INFINIOPS_DSV4_WKV_DECODE_SCALE_FIRST=str(int(not p)),
            )
        return batch

    engine.scheduler.schedule = tuned
    return llm, peer
