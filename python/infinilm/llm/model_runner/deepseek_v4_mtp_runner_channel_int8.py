"""Eager classic DeepSeek V4 NextN execution."""

import logging
import os
from dataclasses import replace

from infinilm.profiling import phase

from ..sampling_params import validate_stop_strings, validate_stop_token_ids
from .deepseek_v4_mtp_sampling import RequestSampling, validate_request_sampling
from .deepseek_v4_mtp_verify import GreedyVerifyBatch, GreedyVerifyRequest


class DeepSeekV4MTPRunner:
    def __init__(
        self,
        target,
        transport,
        cache_token_capacity,
        *,
        num_draft_tokens=1,
        branch_draft_lengths=None,
        branch_execution="serial",
        allow_stochastic=False,
        branch_owner_capacity=1,
    ):
        self.target = target
        self.transport = transport
        self.num_draft_tokens = num_draft_tokens
        self.branch_draft_lengths = tuple(
            k for k in (branch_draft_lengths or ()) if k <= num_draft_tokens
        )
        self.branch_execution = branch_execution
        self.branch_owner_capacity = branch_owner_capacity
        self.branch_direct_group_size = branch_owner_capacity
        if branch_execution == "packed" and branch_owner_capacity > 1:
            # Eight full-depth owners can exceed the device's captured Graph
            # workspace even when their KV pages fit. Three is the tested default.
            group_size = int(
                os.getenv(
                    "INFINILM_MTP_BRANCH_DIRECT_GROUP_SIZE",
                    str(min(3, branch_owner_capacity)),
                )
            )
            if not 1 <= group_size <= branch_owner_capacity:
                raise ValueError(
                    "Direct branch group size must fit the configured owner capacity"
                )
            self.branch_direct_group_size = group_size
        self.cache_token_capacity = cache_token_capacity
        self.allow_stochastic = allow_stochastic
        self.max_context = min(
            target.hf_config["max_position_embeddings"], cache_token_capacity
        )
        self.requests = {}
        self.failed = False

    @property
    def request(self):
        return next(iter(self.requests.values())) if len(self.requests) == 1 else None

    def validate_request(self, request):
        params = request.sampling_params
        validate_request_sampling(params)
        if params.do_sample and not self.allow_stochastic:
            raise ValueError("classic stochastic MTP requires eager execution")
        if params.do_sample and self.branch_draft_lengths:
            raise ValueError("classic stochastic MTP requires a single draft chain")
        validate_stop_strings(params.stop)
        validate_stop_token_ids(params.stop_token_ids)
        if (
            request.has_multimodal_inputs
            or type(params.max_tokens) is not int
            or params.max_tokens < 0
            or request.get_prompt_length() < 1
        ):
            raise ValueError(
                "classic DeepSeek V4 MTP requires a nonempty text prompt, "
                "and a non-negative output limit"
            )
        if request.get_prompt_length() + params.max_tokens > self.max_context:
            raise ValueError(
                "classic DeepSeek V4 MTP request exceeds available context"
            )
        if self.branch_execution == "packed" and self.branch_owner_capacity > 1:
            page_size = self.transport.page_size
            end = request.get_prompt_length() + max(0, params.max_tokens - 1)
            pages = (end + page_size - 1) // page_size
            branches = 0
            if (
                params.max_tokens >= 3
                and os.getenv("INFINILM_MTP_SHARE_BRANCH_PREFIX") != "1"
            ):
                branches = len(
                    set(
                        min(k, params.max_tokens - 2) for k in self.branch_draft_lengths
                    )
                )
            budget = pages * (branches + 1)
            if budget > self.cache_token_capacity // page_size:
                raise ValueError(
                    "classic NextN packed branches exceed available private cache pages"
                )
            request.speculative_page_budget = budget
        elif (
            self.branch_execution in ("packed", "packed-stepwise")
            and params.max_tokens >= 4
        ):
            count = len(
                set(min(k, params.max_tokens - 2) for k in self.branch_draft_lengths)
            )
            if count > 1:
                page_size = self.transport.page_size
                last_input = request.get_prompt_length() + params.max_tokens - 1
                pages = (last_input + page_size - 1) // page_size
                if pages * (count + 1) > self.cache_token_capacity // page_size:
                    raise ValueError(
                        "classic NextN packed branches exceed available private cache pages"
                    )

    def retire(self):
        if self.failed:
            raise RuntimeError(
                "classic DeepSeek V4 MTP must be closed after a failed step"
            )
        try:
            for request in tuple(self.requests.values()):
                if not request.is_finished():
                    continue
                self.transport.release(request.request_id)
                del self.requests[request.request_id]
        except BaseException:
            self.failed = True
            raise

    @staticmethod
    def uses_verification_inputs(scheduler_output):
        requests = scheduler_output.scheduled_requests
        if scheduler_output.is_prefill or not requests:
            return False
        if len(requests) == 1:
            request = requests[0]
            return request.sampling_params.max_tokens - request.get_num_generated_tokens() > 1
        return True

    def forward(self, scheduler_output, model_input):
        if self.failed:
            raise RuntimeError(
                "classic DeepSeek V4 MTP must be closed after a failed step"
            )
        requests = scheduler_output.scheduled_requests
        if not requests:
            raise RuntimeError("classic DeepSeek V4 MTP requires a scheduled request")
        # Native output IDs remain greedy. Stochastic choices use the raw logits
        # and consume only their requesting owner's Python RNG.
        model_input = {**model_input, "temperature": 1.0, "top_p": 1.0, "top_k": 1}
        try:
            for request in requests:
                self.validate_request(request)
            if self.branch_draft_lengths and len(requests) > self.branch_owner_capacity:
                raise RuntimeError(
                    f"NextN verification received {len(requests)} owners, "
                    f"above its configured capacity of {self.branch_owner_capacity}"
                )
            if scheduler_output.is_prefill:
                return self._prefill(requests, model_input)
            for request in requests:
                if (
                    self.requests.get(request.request_id) is not request
                    or not request.generated_token_ids
                ):
                    raise RuntimeError(
                        "classic DeepSeek V4 MTP decode lacks its prefill owner"
                    )

            remaining = [
                request.sampling_params.max_tokens - request.get_num_generated_tokens()
                for request in requests
            ]
            if remaining == [1] and not requests[0].sampling_params.do_sample:
                # There is no room to publish both a proposal and its bonus.
                return (
                    self.target.forward(
                        **model_input,
                        sampling_rows=[(1.0, 1.0, 1)],
                        random_values=[0.0],
                    )
                    .to_numpy()
                    .tolist()
                )
            depth = max(self.branch_draft_lengths, default=self.num_draft_tokens)
            candidates = [
                {
                    "req": req,
                    "base_len": req.get_total_length(),
                    "draft_count": min(depth, limit - 1),
                    "remaining": limit,
                }
                for req, limit in zip(requests, remaining)
                if limit > 1
            ]
            outputs = (
                self._verify(scheduler_output.speculative_cache_ops, candidates)
                if candidates
                else {}
            )
            for request, limit in zip(requests, remaining):
                if limit == 1:
                    outputs[request.request_id] = self.transport.target_tail(
                        request.request_id,
                        request.generated_token_ids[-1],
                        request.get_total_length() - 1,
                        request.block_table,
                        **(
                            {"sampling": RequestSampling(request)}
                            if request.sampling_params.do_sample
                            else {}
                        ),
                    )
            return [outputs[request.request_id] for request in requests]
        except BaseException:
            self.failed = True
            raise

    def _prefill(self, requests, model_input):
        self.retire()
        owners = tuple(request.request_id for request in requests)
        if any(
            request.request_id in self.requests or request.num_local_cached_tokens != 0
            for request in requests
        ):
            raise RuntimeError("classic DeepSeek V4 MTP requires a fresh full prefill")
        if len(owners) == 1 and requests[0].sampling_params.do_sample:
            anchors = [
                self.transport.prefill(
                    owners[0], model_input, sampling=RequestSampling(requests[0])
                )
            ]
        elif len(owners) == 1:
            anchors = [self.transport.prefill(owners[0], model_input)]
        else:
            sampling = tuple(
                RequestSampling(req) if req.sampling_params.do_sample else None
                for req in requests
            )
            if any(state is not None for state in sampling):
                anchors = list(
                    self.transport.prefill_many(owners, model_input, sampling=sampling)
                )
            else:
                anchors = list(self.transport.prefill_many(owners, model_input))
        if len(anchors) != len(owners) or any(
            type(token) is not int or token < 0 for token in anchors
        ):
            raise RuntimeError(
                "classic DeepSeek V4 MTP prefill returned invalid tokens"
            )
        self.requests.update(zip(owners, requests))
        return anchors

    def _proposal_request(self, candidate, draft_tokens=()):
        request = candidate["req"]
        start = candidate["base_len"] - 1
        owner, anchor = request.request_id, request.generated_token_ids[-1]
        stop_ids = frozenset(request.sampling_params.stop_token_ids)
        if not request.sampling_params.ignore_eos:
            eos = request.eos_token_ids or self.target.eos_token_id or ()
            stop_ids = stop_ids.union((eos,) if isinstance(eos, int) else eos)
        return GreedyVerifyRequest(
            owner, start, candidate["remaining"] + 1, anchor, draft_tokens, stop_ids
        )

    def _propose(self, candidate, table):
        request = self._proposal_request(candidate)
        owner, anchor, start = request.owner, request.anchor, request.start
        count, stop_ids = candidate["draft_count"], request.eos_token_ids
        source = candidate["req"]
        if source.sampling_params.do_sample:
            proposals = self.transport.propose_many(
                owner,
                anchor,
                start,
                table,
                count,
                stop_ids,
                sampling=RequestSampling(source),
            )
        elif count == 1:
            proposals = (self.transport.propose(owner, anchor, start, table),)
        else:
            proposals = self.transport.propose_many(
                owner, anchor, start, table, count, stop_ids
            )
        return replace(request, draft_tokens=proposals)

    def _branch_depths(self, request):
        return tuple(
            dict.fromkeys(
                min(k, len(request.draft_tokens)) for k in self.branch_draft_lengths
            )
        )

    def _branch_candidates(self, request):
        return tuple(
            GreedyVerifyBatch.pack(
                (replace(request, draft_tokens=request.draft_tokens[:k]),),
                self.max_context,
            )
            for k in self._branch_depths(request)
        )

    def _verify(self, cache_ops, candidates):
        with cache_ops.verify_batch(candidates) as reservation:
            scratch_tables = ()
            grouped = (
                self.branch_execution == "packed" and self.branch_owner_capacity > 1
            )
            shared_prefix = (
                grouped and os.getenv("INFINILM_MTP_SHARE_BRANCH_PREFIX") == "1"
            )
            if shared_prefix:
                reservation.require_exclusive_branch_parents()
            elif grouped:
                ends = [
                    tuple(
                        dict.fromkeys(
                            candidate["base_len"] + min(k, candidate["draft_count"])
                            for k in self.branch_draft_lengths
                        )
                    )
                    for candidate in candidates
                ]
                scratch_tables = reservation.reserve_owner_branch_tables(ends)
            elif not grouped and self.branch_execution in ("packed", "packed-stepwise"):
                (parent,) = candidates
                planned_depths = dict.fromkeys(
                    min(k, parent["draft_count"]) for k in self.branch_draft_lengths
                )
                if len(planned_depths) > 1:
                    scratch_tables = reservation.reserve_branch_tables(
                        tuple(parent["base_len"] + k for k in planned_depths)
                    )
            # The proposal also writes native cache state. Keep provisional pages
            # reserved until the transport has resolved the full transaction.
            reservation.mark_submitted()
            tables = tuple(tuple(candidate["block_table"]) for candidate in candidates)
            keep_final_graph = getattr(
                self.transport, "graph_batched_draft_proposal", False
            )
            branch_direct = (
                shared_prefix
                and os.getenv("INFINILM_MTP_BRANCH_DIRECT_GRAPH") == "1"
                and self.transport.graph_packed_draft
                and not self.transport.terminal_tail_trim
                and self.transport.graph_packed_direct_enabled()
                and reservation.permits_packed_direct_target(tables)
            )
            batched = (
                (getattr(self.transport, "batched_draft", False) or keep_final_graph)
                and (not self.branch_draft_lengths or branch_direct)
                and (branch_direct or self.num_draft_tokens == 1 or len(candidates) > 1)
                and all(
                    not candidate["req"].sampling_params.do_sample
                    for candidate in candidates
                )
            )
            with phase("mtp_draft", sum(row["draft_count"] for row in candidates)):
                seeded = None
                if (
                    batched
                    and self.num_draft_tokens == 1
                    and not self.branch_draft_lengths
                    and not keep_final_graph
                    and hasattr(type(self.transport), "take_seeded_k1")
                ):
                    seeded = self.transport.take_seeded_k1(candidates, tables)
                if seeded is not None:
                    requests = [
                        self._proposal_request(row, proposal)
                        for row, proposal in zip(candidates, seeded, strict=True)
                    ]
                elif batched:
                    proposals = [
                        self._proposal_request(candidate) for candidate in candidates
                    ]
                    counts = tuple(candidate["draft_count"] for candidate in candidates)
                    proposal_options = (
                        {"keep_final_graph": True} if keep_final_graph else {}
                    )
                    if (
                        keep_final_graph
                        and os.getenv("INFINILM_MTP_GRAPH_C3_BATCH_FINAL_DRAFT") == "1"
                    ):
                        # Recheck the live lease at the last hop, after earlier Draft writes.
                        proposal_options["permit_final_batch"] = lambda: (
                            self.transport.graph_packed_direct_enabled()
                            and reservation.permits_packed_direct_target(tables)
                        )
                    if branch_direct and len(proposals) > self.branch_direct_group_size:
                        chains = []
                        for begin in range(
                            0, len(proposals), self.branch_direct_group_size
                        ):
                            end = begin + self.branch_direct_group_size
                            chains.extend(
                                self.transport.propose_batched(
                                    proposals[begin:end],
                                    tables[begin:end],
                                    counts[begin:end],
                                    **proposal_options,
                                )
                            )
                    else:
                        chains = self.transport.propose_batched(
                            proposals,
                            tables,
                            counts,
                            **proposal_options,
                        )
                    requests = [
                        GreedyVerifyRequest(
                            request.owner, request.start, request.remaining,
                            request.anchor, chain, request.eos_token_ids,
                        )
                        for request, chain in zip(proposals, chains, strict=True)
                    ]
                else:
                    requests = [
                        self._propose(candidate, table)
                        for candidate, table in zip(candidates, tables)
                    ]
            if grouped:
                if branch_direct:
                    depths = tuple(self._branch_depths(request) for request in requests)
                    # Bound native Graph working memory without publishing partial
                    # request state. The reservation covers every group until commit.
                    intents = []
                    for begin in range(0, len(requests), self.branch_direct_group_size):
                        end = begin + self.branch_direct_group_size
                        intents.extend(
                            self.transport.direct_owner_branches(
                                requests[begin:end],
                                tables[begin:end],
                                self.max_context,
                                depths=depths[begin:end],
                            )
                        )
                else:
                    groups = tuple(
                        self._branch_candidates(request) for request in requests
                    )
                    intents = self.transport.packed_owner_branches(
                        groups,
                        tables,
                        scratch_tables,
                        self.max_context,
                        owner_limit=self.branch_owner_capacity,
                        shared_prefix=shared_prefix,
                    )
            elif self.branch_draft_lengths:
                (request,) = requests
                branches = self._branch_candidates(request)
                if scratch_tables and len(branches) > 1:
                    verify = (
                        self.transport.stepwise_branch_transaction
                        if self.branch_execution == "packed-stepwise"
                        else self.transport.packed_branch_transaction
                    )
                    branch_verify = verify(
                        branches,
                        tables[0],
                        scratch_tables[: len(branches)],
                        self.max_context,
                    )
                else:
                    branch_verify = self.transport.serial_branch_transaction(
                        branches, tables[0]
                    )
                with (
                    phase("mtp_verify", len(branches)),
                    branch_verify as (transaction, winner),
                ):
                    intents = (winner,)
                    with phase("mtp_apply", 1):
                        transaction.commit(winner)
            else:
                batch = GreedyVerifyBatch.pack(requests, self.max_context)
                if getattr(self.transport, "graph_packed_draft", False):
                    graph_direct_selector = "graph_packed_direct_enabled"
                else:
                    graph_direct_selector = {
                        1: "graph_single_direct_enabled",
                        3: "graph_packed_direct_enabled",
                    }.get(len(candidates), "")
                direct_option = None
                if getattr(self.transport, graph_direct_selector, lambda: False)():
                    direct_option = "graph_packed_direct_commit"
                elif (
                    self.num_draft_tokens == 3
                    and len(candidates) == 3
                    and getattr(
                        self.transport, "eager_packed_direct_enabled", lambda: False
                    )()
                ):
                    direct_option = "eager_packed_direct_commit"
                direct_options = (
                    {direct_option: True}
                    if direct_option is not None
                    and all(
                        not item["req"].sampling_params.do_sample for item in candidates
                    )
                    and reservation.permits_packed_direct_target(tables)
                    else {}
                )
                with (
                    phase("mtp_verify", len(candidates)),
                    self.transport.target_transaction(
                        batch,
                        tables[0] if len(candidates) == 1 else tables,
                        **(
                            {"batch_draft_seed": True}
                            if batched
                            and self.num_draft_tokens == 1
                            and not keep_final_graph
                            else {}
                        ),
                        **direct_options,
                    ) as transaction,
                ):
                    if any(row["req"].sampling_params.do_sample for row in candidates):
                        intents = transaction.resolve_stochastic()
                    elif hasattr(transaction, "resolve_greedy"):
                        # Keep the exact owner/row identity checks in the transaction.
                        # Commit validates against these same immutable decisions.
                        intents = transaction.resolve_greedy()
                    else:
                        intents = batch.resolve(
                            transaction.rows,
                            omit_terminal=getattr(transaction, "omit_terminal", False),
                        )
                    with phase("mtp_apply", len(intents)):
                        transaction.commit(
                            intents[0] if len(candidates) == 1 else intents
                        )
            reservation.mark_completed()
            reservation.commit([intent.retain_length for intent in intents])

        if (
            self.num_draft_tokens == 1
            and not self.branch_draft_lengths
            and os.getenv("INFINILM_NEXTN_STATS") == "1"
        ):
            logging.getLogger(__name__).info(
                "NEXTN_VERIFY proposed=%d accepted=%d",
                len(intents),
                sum(len(intent.emitted_tokens) - 1 for intent in intents),
            )
        # The previous step has already published the anchor. The regular
        # scheduler publishes newly accepted tokens and the one uncomputed tail.
        outputs = {}
        for intent in intents:
            tokens = list(intent.emitted_tokens[1:])
            if intent.next_anchor is not None:
                tokens.append(intent.next_anchor)
            outputs[intent.owner] = tokens
        if os.getenv("INFINILM_LOG_EXECUTION") == "1":
            steps, drafts, accepted = getattr(self, "_verify_stats", (0, 0, 0))
            steps += 1
            drafts += sum(row["draft_count"] for row in candidates)
            accepted += sum(len(item.emitted_tokens) - 1 for item in intents)
            self._verify_stats = steps, drafts, accepted
            if steps == 1 or steps % 256 == 0:
                print(
                    "MTP verified steps, proposed, accepted",
                    self._verify_stats,
                    flush=True,
                )
        return outputs

    def close(self):
        self.transport.close()
        self.requests.clear()
