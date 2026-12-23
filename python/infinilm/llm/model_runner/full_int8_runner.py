"""Paged graph decode for full INT8 checkpoints. The scheduler owns KV."""

import logging
import os
from itertools import accumulate

from infinilm import _core as core

log = logging.getLogger(__name__)


class FullInt8Runner:
    def __init__(self, runner):
        self.engine = runner.model_engine
        self.page = runner.config.block_size
        self.sizes = sorted(
            map(int, os.environ["INFINILM_GRAPH_BATCH_SIZES"].split(","))
        )
        self.private_base = runner.config.num_blocks - max(self.sizes)
        self.mtp = os.getenv("INFINILM_DSV4_MTP") == "1"
        if (
            self.sizes[0] <= 0
            or self.private_base <= 0
            or (self.mtp and max(self.sizes) < 2)
        ):
            raise ValueError(
                "Full INT8 needs positive graph sizes and space for private padding pages"
            )
        self._offsets = {}
        self._table_key = None
        self.steps = self.accepted = self.attempts = 0

    def forward(self, batch):
        requests = batch.scheduled_requests
        if batch.is_prefill:
            rows = []
            for req in requests:
                start = req.num_local_cached_tokens
                rows.append(
                    (
                        req.block_table,
                        start,
                        req.prompt_token_ids[
                            start : start
                            + (req.num_scheduled_tokens or req.prompt_length)
                        ],
                    )
                )
            targets, drafts = self._submit(rows, False)
            for req, draft in zip(requests, drafts):
                req._v4_proposal = draft
            log.info(
                "V4 prefill rows=%d tokens=%d", len(rows), sum(len(x[2]) for x in rows)
            )
            return targets

        # Bound the scheduler lease, yielding on a page boundary, abort or
        # length limit. Streaming clients keep one notification per step.
        output = self._one_step(batch)
        if all(
            hasattr(r, "_next_completion_notice")
            and r.sampling_params.ignore_eos
            and not r.sampling_params.stop
            and r.get_max_tokens()
            for r in requests
        ):
            for _ in range(7):
                if any(
                    r.is_aborted()
                    or r.get_num_generated_tokens() + len(ids) >= r.get_max_tokens()
                    or r.get_total_length() + len(ids) + int(self.mtp)
                    > len(r.block_table) * self.page
                    for r, ids in zip(requests, output)
                ):
                    break
                prior = {id(r): ids for r, ids in zip(requests, output)}
                extra = self._one_step(batch, prior)
                for ids, tokens in zip(output, extra):
                    ids.extend(tokens)
        return output

    def _one_step(self, batch, prior=None):
        requests = batch.scheduled_requests
        candidates = []
        for req in requests:
            draft = getattr(req, "_v4_proposal", None)
            offset = len(prior[id(req)]) if prior else 0
            limit = req.get_max_tokens()
            if draft is not None and (
                not limit or req.get_num_generated_tokens() + offset + 1 < limit
            ):
                candidates.append(
                    dict(
                        req=req,
                        base_len=req.get_total_length() + offset,
                        draft_tokens=[draft],
                    )
                )
        if not candidates:
            return self._decode(requests, {}, None, prior)
        by_request = {id(c["req"]): c for c in candidates}
        # Speculative rows within an already leased private page do not
        # allocate blocks. Commit only the reservations that cross a page.
        boundary = []
        for c in candidates:
            table = c["req"].block_table
            if c["base_len"] >= len(table) * self.page:
                boundary.append(c)
            else:
                c["block_table"] = table
        if not boundary:
            return self._decode(requests, by_request, None, prior)
        if prior:
            raise RuntimeError("Decode lease crossed a private page")
        with batch.speculative_cache_ops.verify_batch(boundary) as reservation:
            return self._decode(requests, by_request, reservation)

    def _decode(self, requests, candidates, reservation, prior=None):
        rows, offsets = [], {}
        for req in sorted(requests, key=lambda r: id(r) not in candidates):
            offsets[id(req)] = len(rows)
            c = candidates.get(id(req))
            table = c["block_table"] if c else req.block_table
            pos = req.get_total_length() - 1
            if prior:
                pos += len(prior[id(req)])
            last = prior[id(req)][-1] if prior else req.generated_token_ids[-1]
            rows.append((table, pos, [last]))
            if c:
                rows.append((table, pos + 1, c["draft_tokens"]))
        size = next(n for n in self.sizes if n >= len(rows))
        table, pos, _ = rows[0]
        full = pos // self.page
        for pad in range(size - len(rows)):
            rows.append(
                (list(table[:full]) + [self.private_base + pad], full * self.page, [0])
            )
        if reservation:
            reservation.mark_submitted()
        targets, drafts = self._submit(rows, True)
        if reservation:
            reservation.mark_completed()
        output, keep = [], []
        for req in requests:
            j = offsets[id(req)]
            result = [targets[j]]
            if id(req) in candidates:
                self.attempts += 1
                if targets[j] == req._v4_proposal:
                    self.accepted += 1
                    j += 1
                    result.append(targets[j])
                if (
                    reservation
                    and req.get_total_length() >= len(req.block_table) * self.page
                ):
                    keep.append(req.get_total_length() + len(result) - 1)
            req._v4_proposal = drafts[j]
            output.append(result)
        if reservation:
            reservation.commit(keep)
        self.steps += 1
        if self.steps == 1 or all(
            r.get_max_tokens()
            and r.get_num_generated_tokens()
            + len(ids)
            + (len(prior[id(r)]) if prior else 0)
            >= r.get_max_tokens()
            for r, ids in zip(requests, output)
        ):
            log.info(
                "V4 device_graph steps=%d accepted=%d attempts=%d",
                self.steps,
                self.accepted,
                self.attempts,
            )
        return output

    def _submit(self, rows, decode):
        tokens, positions, slots, tables, past, total = [], [], [], [], [], []
        for table, start, ids in rows:
            end = start + len(ids)
            if decode:
                tokens.append(ids[0])
                positions.append(start)
                past.append(start)
                total.append(end)
                slots.append(table[start // self.page] * self.page + start % self.page)
                tables.append(tuple(table))
                continue
            tokens.extend(ids)
            positions.extend(range(start, end))
            past.append(start)
            total.append(end)
            tables.append(list(table[: (end + self.page - 1) // self.page]))
            slots.extend(
                table[p // self.page] * self.page + p % self.page
                for p in range(start, end)
            )
        width = max(map(len, tables))

        def to_tensor(x, dtype=core.int32):
            return core.from_list(x, dtype=dtype)

        if decode:
            if len(rows) not in self._offsets:
                self._offsets[len(rows)] = to_tensor(list(range(len(rows) + 1)))
            offsets = self._offsets[len(rows)]
            if tables != self._table_key:
                self._block_table = to_tensor(
                    [list(t) + [-1] * (width - len(t)) for t in tables]
                )
                self._table_key = tables
            blocks = self._block_table
        else:
            offsets = to_tensor(list(accumulate((len(r[2]) for r in rows), initial=0)))
            blocks = to_tensor([t + [-1] * (width - len(t)) for t in tables])
        result = self.engine.forward_raw(
            to_tensor([tokens], core.int64),
            position_ids=to_tensor(positions, core.int64),
            past_kv_lengths=to_tensor(past),
            total_kv_lengths=to_tensor(total),
            input_offsets=offsets,
            cu_seqlens=to_tensor(list(accumulate(total, initial=0))),
            block_tables=blocks,
            slot_mapping=to_tensor(slots, core.int64),
            sample_all_positions=False,
            _tokens_only=decode and self.mtp,
            temperature=0.0,
            top_p=1.0,
            top_k=1,
        )
        if decode and result["execution_report"]["mode"] != "device_graph":
            raise RuntimeError("Full INT8 decode did not replay the graph")
        targets = result["output_ids"].to_numpy().reshape(-1).tolist()
        drafts = (
            result["hidden_states"].to_numpy().reshape(-1).tolist()
            if self.mtp
            else [None] * len(rows)
        )
        if len(targets) != len(rows) or len(drafts) != len(rows):
            raise RuntimeError("Invalid model output row count")
        return targets, drafts
