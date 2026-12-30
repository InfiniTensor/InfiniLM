"""Eager DeepSeek V4.1 capacity planning. All byte counts are per TP rank."""

from dataclasses import dataclass

_MIB = 1 << 20
# PagedAttention limits LightOp's request-major key gather to this many rows.
_MAX_GATHER = 1 << 22


def _bucket(value):
    return 1 << (value - 1).bit_length()


def _allocation(size):
    # InfiniRT ReusableMemoryPool: three small classes, powers of two up to
    # 256 MiB, then exact large blocks with 256-byte alignment.
    for limit in (32768, 262144, _MIB):
        if size <= limit:
            return limit
    return _bucket(size) if size <= 256 * _MIB else (size + 255) // 256 * 256


@dataclass(frozen=True)
class Plan:
    pages: int
    context: int
    cells: int
    kv: int
    scores: int
    vendor: int
    scratch: int

    @property
    def required(self):
        return self.kv + self.scores + self.vendor + self.scratch


def _estimate(config, args, pages, context, cells, fused_mhc):
    slots, page = args.max_batch_size, args.block_size
    dim, index = config["head_dim"], config["index_head_dim"]
    window = config["sliding_window"]
    ratios = config["compress_ratios"]
    depth = args.deepseek_num_layers or config["num_hidden_layers"]
    # StatePlan::pair_pages includes at most one odd tail per live slot.
    paired = min(
        (pages + min(pages, slots)) // 2, slots * ((context // 2 + page - 1) // page)
    )
    kv = depth * _allocation(slots * window * dim * 2)
    for source in config["kv_source_layer_ids"]:
        pair = ratios[source] == 2
        rows = (paired if pair else pages) * page
        kv += _allocation(rows * (dim // 2 + dim // 16))
        kv += _allocation(rows * (index // 2 + index // 32))
        if pair and source < depth:
            kv += _allocation(slots * 2 * dim * 4)

    tile = 256 if cells else 32
    scores = _allocation(4 * tile * context)
    vendor = 0
    if cells:
        # LightOp returns a second FP32 matrix. The provider seeds segments
        # at least doubling in size; the largest seed is < 2x the largest
        # bucket pair and all retained seeds sum to < 2x that largest seed.
        seed = 4 * _bucket(tile * context) + (index // 2 + index // 32) * _bucket(cells)
        vendor = 4 * seed + 128 * _MIB
    if fused_mhc:
        # Lazily created once per decoder layer, after the post-load free
        # memory snapshot. Two compensated attention matrices and room for
        # a pair of packed FFN matrices. The input projections are aliases.
        streams = config["hc_mult"]
        mix = streams * (streams + 2)
        matrix = _allocation(4 * mix * streams * config["hidden_size"])
        vendor += 4 * depth * matrix

    # Max step, not total paged tokens. Unchunked admission can exceed the
    # prefill budget by one complete prompt, after any decode rows.
    rows = max(slots, args.max_num_batched_tokens)
    if not args.chunked_prefill_size:
        rows = max(rows, context + min(slots, args.max_num_batched_tokens) - 1)
    bank = _allocation((slots * window + rows + tile * config["index_topk"]) * dim * 2)
    hidden = config["hidden_size"]
    routed = (config["num_experts_per_tok"] + 1) * config["moe_intermediate_size"]
    # Conservative eager scratch allowances (FP32 equivalents), not an exact
    # tensor inventory. Include projection/HC, routed expert buffers, sampling
    # and class retention across changes of batch shape.
    activations = (
        4
        * rows
        * (
            8 * config["hc_mult"] * hidden
            + 4 * routed
            + 4 * dim * config["num_attention_heads"] // args.tp
            + config["index_n_heads"] * index
            + config["candidate_topk_blocks"]
        )
    )
    sampling = 4 * slots * (8 * config["vocab_size"] + 2 * pages)
    scratch = bank + 2 * (activations + sampling)
    return Plan(pages, context, cells, kv, scores, vendor, scratch)


def plan_memory(config, args, devices, vendor, *, fused_mhc=False):
    """Find the longest guaranteed single request, then widen mixed batches.

    devices: (post-load free, total) in bytes. Existing RoPE, Engram state
    and loaded weights have already been deducted; don't charge them twice.
    """

    def available(device):
        free, total = device
        # Keep space for communicator creation, runtime and opaque libraries.
        guard = max(1024 * _MIB, total // 20)
        return free - guard

    rank = min(range(len(devices)), key=lambda i: available(devices[i]))
    budget = available(devices[rank])
    static = min(
        free - int((1 - (args.mem_fraction_static or 1)) * total)
        for free, total in devices
    )

    def evaluate(pages, wide):
        context = min(args.context_length, pages * args.block_size)
        width = (context + 3) // 4 * 4
        cells = 0
        if vendor:
            if width > _MAX_GATHER:
                return None
            cells = min(_MAX_GATHER, width * (args.max_batch_size if wide else 1))
        plan = _estimate(config, args, pages, context, cells, fused_mhc)
        if plan.required <= budget and plan.kv <= static:
            return plan
        return None

    low, high = 0, args.num_blocks
    while low < high:
        mid = (low + high + 1) // 2
        if evaluate(mid, False):
            low = mid
        else:
            high = mid - 1
    if (
        not low
        or (args.explicit_kv and low < args.num_blocks)
        or (args.explicit_context and low * args.block_size < args.context_length)
    ):
        raise ValueError(
            f"DeepSeek memory budget cannot fit requested capacity: TP rank {rank}, "
            f"available after guard={budget} bytes, static ceiling={static} bytes, "
            f"safe pages={low}, context cap={min(args.context_length, low * args.block_size)}"
        )
    # Smaller admission rectangles can retain full single-request length on
    # tight devices. No extra memory is needed within a provider size class.
    plan = evaluate(low, True)
    if plan is None:
        plan = evaluate(low, False)
        cells = _bucket(plan.cells)
        while cells <= min(
            _MAX_GATHER, args.max_batch_size * ((plan.context + 3) // 4 * 4)
        ):
            bigger = _estimate(config, args, low, plan.context, cells, fused_mhc)
            if bigger.required > budget:
                break
            plan = bigger
            cells *= 2
    return rank, budget, plan
