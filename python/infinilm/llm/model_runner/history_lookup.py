"""Greedy history lookup. Proposals never replace target model predictions."""

from .speculative_runner import SpeculativeRunner


def propose(history):
    # Scan a bounded suffix for a previous occurrence. Permit overlaps for
    # short periods, extending from already proposed tokens when necessary.
    tokens = history[-128:]
    for size in range(min(8, len(tokens) - 1), 1, -1):
        tail = tokens[-size:]
        for start in range(len(tokens) - size - 1, -1, -1):
            if tokens[start : start + size] == tail:
                period = tokens[start + size :]
                return [period[i % len(period)] for i in range(3)]
    return None


def accept(proposal, predictions):
    # The first mismatch is the target's correction. No later position has
    # valid context, so its prediction and corresponding KV suffix are dropped.
    for i, token in enumerate(proposal):
        if predictions[i] != token:
            return predictions[: i + 1]
    return predictions


def verify_lookup(runner, batch):
    requests = batch.scheduled_requests
    ops = batch.speculative_cache_ops
    if batch.is_prefill or not requests or ops is None or len(requests) > 16:
        return None

    candidates = []
    hits = 0
    for req in requests:
        params = req.sampling_params
        base = req.get_total_length()
        history = req.generated_token_ids
        if (
            not history
            or params.top_k != 1
            and params.temperature != 0
            or not params.max_tokens
            or params.max_tokens - len(history) < 4
            or len(req.slot_mapping) != 1
            or base + 3 > len(req.block_table) * runner.config.block_size
        ):
            return None
        draft = propose(history)
        if draft:
            hits += 1
        else:
            draft = [history[-1]] * 3
        candidates.append(dict(req=req, base_len=base, draft_tokens=draft))
    if 2 * hits < len(requests):
        return None

    with ops.verify_batch(candidates) as reservation:
        rows = []
        for candidate in candidates:
            req = candidate["req"]
            rows.append(
                dict(
                    base_len=candidate["base_len"] - 1,
                    draft_tokens=[req.generated_token_ids[-1]]
                    + candidate["draft_tokens"],
                    block_table=candidate["block_table"],
                    slot_mapping=list(req.slot_mapping) + candidate["slot_mapping"],
                )
            )
        inputs = SpeculativeRunner._build_paged_verify_batch_input(rows)
        reservation.mark_submitted()
        out = runner.model_engine.forward_raw(**inputs)
        tokens = out["output_ids"].to_numpy().tolist()
        reservation.mark_completed()
        if len(tokens) != 4 * len(rows) or any(
            type(t) is not int or t < 0 for t in tokens
        ):
            raise RuntimeError("invalid history verification output")
        results = [
            accept(c["draft_tokens"], tokens[i * 4 : i * 4 + 4])
            for i, c in enumerate(candidates)
        ]
        reservation.commit(
            [c["base_len"] + len(result) - 1 for c, result in zip(candidates, results)]
        )
        return results
