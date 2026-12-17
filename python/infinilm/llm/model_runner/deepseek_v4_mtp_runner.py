import logging
import os
import time
from weakref import WeakKeyDictionary, WeakSet

from ... import _core as infinicore

logger = logging.getLogger(__name__)


class DeepseekV4MtpRunner:
    """One-step speculative runner backed by the checkpoint's MTP layer."""

    def __init__(self, config, target_model_engine):
        if config.cache_type != "paged":
            raise ValueError("DeepSeek V4 MTP requires paged KV cache")
        if config.num_draft_tokens < 1:
            raise ValueError("DeepSeek V4 MTP requires num_draft_tokens >= 1")
        self.config = config
        self.target_model_engine = target_model_engine
        self.mtp_accept_count = 0
        self.mtp_total_count = 0
        self._next_accept_log = 5000
        self._timing = os.environ.get("INFINILM_DSV4_MTP_TIMING") == "1"
        self._timing_sums = [0.0] * 6
        self._timing_steps = 0
        self._bypass_requests = WeakSet()
        self._max_mtp_batch = int(os.environ.get("INFINILM_MTP_MAX_BATCH", "8"))
        self._min_mtp_output = int(
            os.environ.get("INFINILM_MTP_MIN_OUTPUT_TOKENS", "256")
        )
        self._pipeline = (
            os.environ.get("INFINILM_DSV4_MTP_PIPELINE") == "1"
            and config.num_draft_tokens == 1
            and config.pipeline_parallel_size == 1
            and not config.enable_mixed_batching
        )
        self._finish_in_pipeline = (
            os.environ.get("INFINILM_DSV4_MTP_FINISH_IN_PIPELINE") == "1"
        )
        self._logged_pipeline_final_row = False
        self._packed_verify = os.environ.get("INFINILM_DSV4_MTP_PACKED_VERIFY") == "1"
        self._device_proposal = self._packed_verify and (
            os.environ.get("INFINILM_DSV4_MTP_DEVICE_PROPOSAL") == "1"
        )
        self._selected_draft_logits = self._device_proposal and (
            os.environ.get("INFINILM_DSV4_MTP_SELECTED_DRAFT_LOGITS") == "1"
        )
        hf = getattr(target_model_engine, "hf_config", {})
        ratios = hf.get("compress_ratios", ())
        layer = hf.get("num_hidden_layers", len(ratios))
        self._reuse_verify_tables = (
            self._selected_draft_logits
            and os.environ.get("INFINILM_DSV4_MTP_PACKED_DRAFT") == "1"
            and hf.get("model_type") == "deepseek_v4"
            and (layer >= len(ratios) or ratios[layer] <= 1)
        )
        self.prime_prefill = (
            self._pipeline and os.environ.get("INFINILM_DSV4_MTP_PRIME_PREFILL") == "1"
        )
        self._logged_intermediate_prefill = False
        self._pending_drafts = WeakKeyDictionary()
        self._logged_draft_graph = False
        self._logged_verify_batches = set()
        self._pipeline_timings: dict[int, list[float]] = {}
        logger.info("DSV4 MTP runner initialized timing=%s", self._timing)

    def can_reuse_decode_rows(self, scheduler_output):
        """Only skip ordinary paging inputs when every draft is ready."""
        requests = scheduler_output.scheduled_requests
        return (
            self._pipeline
            and self._reuse_verify_tables
            and not scheduler_output.is_prefill
            and getattr(scheduler_output, "speculative_cache_ops", None) is not None
            and 0 < len(requests) < self._max_mtp_batch
            and not all(
                (req.sampling_params.max_tokens or 0) > 0
                and req.sampling_params.max_tokens < self._min_mtp_output
                for req in requests
            )
            and not all(self._is_final_decode_row(req) for req in requests)
            and all(
                req not in self._bypass_requests
                and not req.chunked_prefill_pending
                and self._can_pipeline(req)
                and (self._finish_in_pipeline or not self._is_final_decode_row(req))
                and self._pending_drafts.get(req, (None,))[0] == req.get_total_length()
                and len(req.slot_mapping) == 1
                for req in requests
            )
        )

    def forward(self, scheduler_output, model_input):
        cache_ops = getattr(scheduler_output, "speculative_cache_ops", None)
        if cache_ops is None:
            return self.target_model_engine.forward(**model_input).to_numpy().tolist()

        requests = scheduler_output.scheduled_requests
        if not requests:
            return []
        # The verify forward is compute-bound at large batch, so the extra
        # tokens do not pay for it. Fall back to plain decoding there and for
        # short generations that cannot amortize the verify either.
        if len(requests) >= self._max_mtp_batch:
            self._bypass_requests.update(requests)
        if any(req in self._bypass_requests for req in requests) or all(
            (req.sampling_params.max_tokens or 0) > 0
            and req.sampling_params.max_tokens < self._min_mtp_output
            for req in requests
        ):
            return self.target_model_engine.forward(**model_input).to_numpy().tolist()

        if self._pipeline and not scheduler_output.is_prefill:
            final_rows = [self._is_final_decode_row(request) for request in requests]
            can_stay_in_pipeline = not any(final_rows) or self._finish_in_pipeline
            if self._finish_in_pipeline and all(final_rows):
                return (
                    self.target_model_engine.forward(**model_input).to_numpy().tolist()
                )
            if can_stay_in_pipeline and all(
                self._can_pipeline(request) for request in requests
            ):
                if (
                    self._timing
                    and any(final_rows)
                    and not self._logged_pipeline_final_row
                ):
                    logger.info(
                        "MTP keeps nonterminal requests in the verify graph when a batch peer reaches its token limit"
                    )
                    self._logged_pipeline_final_row = True
                return self._pipeline_decode(
                    cache_ops, requests, model_input, final_rows
                )

        timing = self._timing
        t0 = time.perf_counter() if timing else 0.0
        target_input = dict(model_input)
        # Chunked prefill only emits the last token of each row. Selecting
        # hidden states before the LM head also avoids gathering and sampling
        # vocabulary logits for every intermediate prompt token.
        target_input["sample_all_positions"] = False
        prime_prefill = self.prime_prefill and scheduler_output.is_prefill
        target_input["fuse_mtp_draft"] = (
            prime_prefill or not scheduler_output.is_prefill
        )
        if prime_prefill:
            offsets = model_input["input_offsets"].to_numpy().reshape(-1).tolist()
            past = model_input["past_kv_lengths"].to_numpy().reshape(-1).tolist()
            chunk_ends = [
                length + end - begin
                for length, begin, end in zip(past, offsets, offsets[1:])
            ]
            next_tokens = []
            for request, end in zip(requests, chunk_ends):
                if getattr(request, "kv_recompute_until", None) is not None:
                    # Replay known context, retaining the streamed token sequence.
                    # The next token is part of that sequence even at the final chunk.
                    self._pending_drafts.pop(request, None)
                    next_tokens.append(request.get_all_token_ids()[end])
                else:
                    next_tokens.append(
                        request.prompt_token_ids[end]
                        if end < request.prompt_length
                        else -1
                    )
            target_input["mtp_prefill_next_tokens"] = next_tokens
            if (
                self._timing
                and not self._logged_intermediate_prefill
                and any(token >= 0 for token in target_input["mtp_prefill_next_tokens"])
            ):
                self._logged_intermediate_prefill = True
                logger.info("DeepSeek V4 MTP is priming intermediate prompt chunks")
        target_output = self.target_model_engine.forward_raw(**target_input)
        target_tokens = self._checked_ids(target_output, len(requests))
        t1 = time.perf_counter() if timing else 0.0
        outputs: list[list[int]] = [[] for _ in requests]
        if scheduler_output.is_prefill:
            if prime_prefill:
                drafts = self._checked_ids(
                    {
                        "output_ids": target_output["draft_ids"],
                        "logits": target_output["logits"],
                    },
                    len(requests),
                )
                for request, end, draft in zip(requests, chunk_ends, drafts):
                    # On the last replay chunk the shifted MTP input ends
                    # with the known outstanding token. Its draft can enter
                    # verification immediately, just like a fresh prefill.
                    replay_end = getattr(request, "kv_recompute_until", None)
                    if end == (
                        request.prompt_length if replay_end is None else replay_end
                    ):
                        self._pending_drafts[request] = (end + 1, draft)
            return [[token] for token in target_tokens]
        candidates = []
        for index, (request, target_token) in enumerate(zip(requests, target_tokens)):
            max_tokens = request.sampling_params.max_tokens
            remaining = (
                None
                if max_tokens is None
                else max_tokens - request.get_num_generated_tokens()
            )
            if remaining is not None and remaining <= 1:
                outputs[index] = [target_token]
                continue
            candidates.append(
                {
                    "req_idx": index,
                    "req": request,
                    "base_len": request.get_total_length(),
                    "remaining": remaining,
                    "target_token": target_token,
                }
            )

        if not candidates:
            return outputs

        verify_candidates = None
        with cache_ops.reserve_batch(candidates, [2] * len(candidates)) as reservation:
            reservation.mark_submitted()
            fused_drafts = target_output.get("draft_ids")
            fused_tokens = (
                fused_drafts.to_numpy().reshape(-1).tolist()
                if fused_drafts is not None
                else []
            )
            if fused_tokens:
                if len(fused_tokens) != len(requests):
                    raise RuntimeError(
                        "DeepSeek V4 MTP fused draft count does not match batch"
                    )
                mtp_tokens = [int(token) for token in fused_tokens]
            else:
                mtp_input = self._build_mtp_input(
                    model_input, target_output["hidden_states"], target_tokens
                )
                mtp_output = self.target_model_engine.forward_raw(**mtp_input)
                mtp_token_ids = mtp_output["output_ids"].to_numpy().reshape(-1).tolist()
                mtp_offsets = mtp_input["input_offsets"].to_numpy().reshape(-1).tolist()
                if len(mtp_token_ids) == len(requests):
                    mtp_tokens = [int(token) for token in mtp_token_ids]
                elif len(mtp_token_ids) == int(mtp_offsets[-1]):
                    mtp_tokens = [
                        int(mtp_token_ids[int(mtp_offsets[index + 1]) - 1])
                        for index in range(len(requests))
                    ]
                else:
                    raise RuntimeError(
                        "DeepSeek V4 MTP output count does not match request or input count"
                    )
            if os.environ.get("INFINILM_MTP_NO_DRAFT") == "1":
                mtp_tokens = [0] * len(requests)
            t2 = time.perf_counter() if timing else 0.0

            verify_candidates = []
            for candidate in candidates:
                req_idx = candidate["req_idx"]
                draft_tokens = [
                    candidate["target_token"],
                    int(mtp_tokens[req_idx]),
                ]
                verify_candidates.append({**candidate, "draft_tokens": draft_tokens})
                self.mtp_total_count += 1
                if self.mtp_total_count >= self._next_accept_log:
                    logger.info(
                        "DSV4 MTP drafts=%d accepted=%d rate=%.3f",
                        self.mtp_total_count,
                        self.mtp_accept_count,
                        self.mtp_accept_count / self.mtp_total_count,
                    )
                    self._next_accept_log += 5000

            verify_input = self._build_paged_verify_batch_input(verify_candidates)
            # The refresh runs inside the verify submission: the C++ side shifts
            # the sampled tokens and writes the MTP KV for the verify positions.
            verify_input["fuse_mtp_refresh"] = True
            verify_output = self.target_model_engine.forward_raw(**verify_input)
            verify_token_ids = (
                verify_output["output_ids"].to_numpy().reshape(-1).tolist()
            )
            expected_count = sum(len(row["draft_tokens"]) for row in verify_candidates)
            if len(verify_token_ids) != expected_count:
                raise RuntimeError(
                    "DeepSeek V4 MTP verification output count does not match batch"
                )
            if any(type(token) is not int or token < 0 for token in verify_token_ids):
                raise RuntimeError(
                    "DeepSeek V4 MTP verification requires integer token IDs"
                )
            t3 = time.perf_counter() if timing else 0.0

            t4 = time.perf_counter() if timing else 0.0
            reservation.mark_completed()

            keep_lengths = []
            offset = 0
            for candidate in verify_candidates:
                request = candidate["req"]
                draft_tokens = candidate["draft_tokens"]
                segment = verify_token_ids[offset : offset + len(draft_tokens)]
                offset += len(draft_tokens)

                accepted = 1
                correction = int(segment[0])
                for draft_index in range(1, len(draft_tokens)):
                    if draft_tokens[draft_index] != segment[draft_index - 1]:
                        break
                    accepted = draft_index + 1
                    correction = int(segment[draft_index])
                    self.mtp_accept_count += 1
                output_tokens = draft_tokens[:accepted] + [correction]
                remaining = candidate["remaining"]
                if remaining is not None:
                    output_tokens = output_tokens[:remaining]
                if not request.sampling_params.ignore_eos:
                    for token_index, token in enumerate(output_tokens):
                        if token in request.eos_token_ids:
                            output_tokens = output_tokens[: token_index + 1]
                            break
                accepted = min(accepted, len(output_tokens))
                keep_lengths.append(candidate["base_len"] + accepted)
                outputs[candidate["req_idx"]] = output_tokens

            reservation.commit(keep_lengths)

        if timing:
            t5 = time.perf_counter()
            sums = self._timing_sums
            sums[0] += t1 - t0
            sums[1] += t2 - t1
            sums[2] += t3 - t2
            sums[3] += t4 - t3
            sums[4] += t5 - t4
            sums[5] += t5 - t0
            self._timing_steps += 1
            if self._timing_steps % 200 == 0:
                n = self._timing_steps
                logger.info(
                    "DSV4 MTP timing ms/step: target=%.1f draft=%.1f verify=%.1f "
                    "refresh=%.1f post=%.1f total=%.1f",
                    *(s * 1000 / n for s in sums),
                )
        return outputs

    @staticmethod
    def _can_pipeline(request):
        params = request.sampling_params
        return params.temperature == 0.0 or params.top_k == 1 or params.top_p == 0.0

    @staticmethod
    def _is_final_decode_row(request):
        limit = request.sampling_params.max_tokens
        return limit is not None and limit - request.get_num_generated_tokens() <= 1

    def _pipeline_decode(self, cache_ops, requests, model_input, final_rows):
        lengths = [request.get_total_length() for request in requests]
        expected_drafts = [
            self._pending_drafts.pop(request, None) for request in requests
        ]
        if any(
            entry is None or entry[0] != length
            for entry, length in zip(expected_drafts, lengths)
        ):
            # Bootstrap a new cohort. The proposal belongs to the token
            # emitted below, so the next target forward can verify it directly.
            target = self.target_model_engine.forward_raw(**model_input)
            tokens = self._checked_ids(target, len(requests))
            next_drafts = self._propose_for_rows(model_input, target, tokens)
            for request, length, draft in zip(requests, lengths, next_drafts):
                self._pending_drafts[request] = (length + 1, draft)
            return tokens

        if model_input is None:
            # The scheduler supplies one consumed token and one slot per row.
            # Only the two-token reservation below needs full page tables.
            input_tokens = [
                (req.generated_token_ids or req.prompt_token_ids)[-1]
                for req in requests
            ]
            input_slots = [req.slot_mapping[0] for req in requests]
        else:
            input_tokens = model_input["input_ids"].to_numpy().reshape(-1).tolist()
            input_slots = model_input["slot_mapping"].to_numpy().reshape(-1).tolist()
            offsets = model_input["input_offsets"].to_numpy().reshape(-1).tolist()
            if offsets != list(range(len(requests) + 1)):
                raise RuntimeError(
                    "DeepSeek V4 MTP pipeline requires single-token decode rows"
                )
        if len(input_tokens) != len(requests) or len(input_slots) != len(requests):
            raise RuntimeError(
                "DeepSeek V4 MTP pipeline input and cache slots disagree"
            )

        start = time.perf_counter() if self._timing else 0.0
        candidates = [
            {"req": request, "base_len": length}
            for request, length in zip(requests, lengths)
        ]
        with cache_ops.reserve_batch(candidates, [1] * len(candidates)) as reservation:
            verify_rows = [
                {
                    **candidate,
                    "base_len": candidate["base_len"] - 1,
                    "draft_tokens": [token, pending[1]],
                    "slot_mapping": [slot, candidate["slot_mapping"][0]],
                }
                for candidate, token, slot, pending in zip(
                    candidates, input_tokens, input_slots, expected_drafts
                )
            ]
            verify_input = self._build_paged_verify_batch_input(
                verify_rows, packed=self._packed_verify
            )
            if self._device_proposal:
                verify_input["fuse_packed_mtp_proposal"] = True
                if not self._reuse_verify_tables:
                    verify_input["packed_proposal_input"] = (
                        self._build_paged_verify_batch_input(verify_rows)
                    )
            reservation.mark_submitted()
            verified = self.target_model_engine.forward_raw(**verify_input)
            target_end = time.perf_counter() if self._timing else 0.0
            if len(requests) not in self._logged_verify_batches:
                self._logged_verify_batches.add(len(requests))
                logger.info(
                    "MTP verify execution batch=%d report=%s",
                    len(requests),
                    verified.get("execution_report"),
                )
            verified_ids = self._checked_ids(verified, 2 * len(requests))

            # Shift the verified stream for the proposer. A rejected row has
            # no MTP cache write. Retain its padded row for stable tensor shapes.
            draft_slots = []
            emitted = []
            for index, (request, row) in enumerate(zip(requests, verify_rows)):
                target, bonus = verified_ids[2 * index : 2 * index + 2]
                accepted = not final_rows[index] and row["draft_tokens"][1] == target
                emitted.append([target, bonus] if accepted else [target])
                if (
                    not request.sampling_params.ignore_eos
                    and target in request.eos_token_ids
                ):
                    emitted[-1] = [target]
                first_slot, second_slot = row["slot_mapping"]
                draft_slots.extend(
                    [first_slot, second_slot if len(emitted[-1]) == 2 else -1]
                )

            if self._device_proposal:
                next_drafts = self._checked_ids(
                    {"output_ids": verified["draft_ids"], "logits": verified["logits"]},
                    len(requests) if self._selected_draft_logits else len(verified_ids),
                )
            else:
                draft_input = self._build_paged_verify_batch_input(verify_rows)
                draft_input["slot_mapping"] = infinicore.from_list_host(
                    draft_slots, dtype=infinicore.int64
                )
                next_drafts = self._propose_for_rows(
                    draft_input, verified, verified_ids
                )
            proposal_end = time.perf_counter() if self._timing else 0.0
            reservation.mark_completed()
            reservation.commit(
                [length + len(tokens) - 1 for length, tokens in zip(lengths, emitted)]
            )

        if self._timing:
            end = time.perf_counter()
            samples = self._pipeline_timings.setdefault(len(requests), [0.0] * 5)
            samples[0] += 1
            samples[1] += target_end - start
            samples[2] += proposal_end - target_end
            samples[3] += end - start
            samples[4] += sum(len(tokens) - 1 for tokens in emitted)
            steps = int(samples[0])
            if steps % 100 == 0:
                logger.info(
                    "MTP pipeline batch=%d calls=%d verify_submission=%.2f "
                    "post_verify=%.2f total=%.2f ms acceptance=%.3f",
                    len(requests),
                    steps,
                    *(1000 * value / steps for value in samples[1:4]),
                    samples[4] / (steps * len(requests)),
                )

        for i, (request, length, tokens) in enumerate(zip(requests, lengths, emitted)):
            if final_rows[i]:
                continue
            self.mtp_total_count += 1
            self.mtp_accept_count += len(tokens) - 1
            self._pending_drafts[request] = (
                length + len(tokens),
                next_drafts[
                    i if self._selected_draft_logits else 2 * i + len(tokens) - 1
                ],
            )
        if self.mtp_total_count >= self._next_accept_log:
            logger.info(
                "DSV4 MTP pipeline drafts=%d accepted=%d rate=%.3f",
                self.mtp_total_count,
                self.mtp_accept_count,
                self.mtp_accept_count / self.mtp_total_count,
            )
            self._next_accept_log += 5000
        return emitted

    @staticmethod
    def _checked_ids(output, expected_count):
        tokens = output["output_ids"].to_numpy().reshape(-1).tolist()
        if len(tokens) != expected_count:
            raise RuntimeError(
                f"DeepSeek V4 MTP returned {len(tokens)} tokens for {expected_count} scheduled rows"
            )
        vocab_size = output["logits"].shape[-1]
        for row, token in enumerate(tokens):
            if type(token) is not int or not 0 <= token < vocab_size:
                raise RuntimeError(
                    f"DeepSeek V4 MTP token {token!r} outside vocabulary {vocab_size} at row {row}"
                )
        return tokens

    def _propose_for_rows(self, model_input, target_output, next_tokens):
        draft_input = self._build_mtp_input(
            model_input, target_output["hidden_states"], next_tokens
        )
        draft_output = self.target_model_engine.forward_raw(**draft_input)
        if not self._logged_draft_graph and len(next_tokens) > 1:
            self._logged_draft_graph = True
            logger.info(
                "DSV4 MTP draft execution report %s",
                draft_output.get("execution_report"),
            )
        return self._checked_ids(draft_output, len(next_tokens))

    def _build_paged_verify_batch_input(self, candidates, *, packed=False):
        tokens = []
        position_ids = []
        past_lens = []
        seq_lens = []
        input_offsets = [0]
        cu_seqlens = [0]
        slot_mapping = []
        table_fields = (
            "block_table",
            "ratio4_block_table",
            "ratio128_block_table",
            "state4_block_table",
            "state128_block_table",
        )
        tables = {field: [] for field in table_fields}
        max_table_lengths = {
            field: max(
                len(candidate["cache_tables"][field]) for candidate in candidates
            )
            for field in table_fields
        }

        # Packed verification preserves each logical request's two-token
        # causal span and provides its state table only once to the compressor.
        for candidate in candidates:
            base_len = candidate["base_len"]
            draft_tokens = candidate["draft_tokens"]
            tokens.extend(draft_tokens)
            position_ids.extend(range(base_len, base_len + len(draft_tokens)))
            slot_mapping.extend(candidate["slot_mapping"])
            query_lengths = (len(draft_tokens),) if packed else (1,) * len(draft_tokens)
            past = base_len
            for query_length in query_lengths:
                past_lens.append(past)
                past += query_length
                seq_lens.append(past)
                input_offsets.append(input_offsets[-1] + query_length)
                cu_seqlens.append(cu_seqlens[-1] + past)
                for field in table_fields:
                    table = candidate["cache_tables"][field]
                    padding = max_table_lengths[field] - len(table)
                    tables[field].append(table + [-1] * padding if padding else table)

        return {
            "input_ids": infinicore.from_list_host([tokens], dtype=infinicore.int64),
            "position_ids": infinicore.from_list_host(
                position_ids, dtype=infinicore.int64
            ),
            "past_kv_lengths": infinicore.from_list_host(
                past_lens, dtype=infinicore.int32
            ),
            "total_kv_lengths": infinicore.from_list_host(
                seq_lens, dtype=infinicore.int32
            ),
            "input_offsets": infinicore.from_list_host(
                input_offsets, dtype=infinicore.int32
            ),
            "cu_seqlens": infinicore.from_list_host(cu_seqlens, dtype=infinicore.int32),
            **{
                f"{field}s": infinicore.from_list_host(
                    tables[field], dtype=infinicore.int32
                )
                for field in table_fields
            },
            "slot_mapping": infinicore.from_list_host(
                slot_mapping, dtype=infinicore.int64
            ),
            "temperature": 1.0,
            "top_k": 1,
            "top_p": 1.0,
            "sample_all_positions": packed,
        }

    def _build_mtp_input(self, base_input, target_hidden_states, next_tokens):
        input_offsets = base_input["input_offsets"].to_numpy().reshape(-1).tolist()
        flat_tokens = base_input["input_ids"].to_numpy().reshape(-1).tolist()
        if len(next_tokens) != len(input_offsets) - 1:
            raise ValueError("DeepSeek V4 MTP next-token batch mismatch")

        shifted_rows = []
        for index, next_token in enumerate(next_tokens):
            start = int(input_offsets[index])
            end = int(input_offsets[index + 1])
            if end <= start:
                raise ValueError("DeepSeek V4 MTP requires non-empty query rows")
            shifted_rows.append(
                [
                    *(int(token) for token in flat_tokens[start + 1 : end]),
                    int(next_token),
                ]
            )

        mtp_input = dict(base_input)
        hidden_shape = tuple(target_hidden_states.shape)
        if (
            len(hidden_shape) == 3
            and hidden_shape[0] == len(shifted_rows)
            and hidden_shape[1] == 1
        ):
            mtp_input["input_ids"] = infinicore.from_list_host(
                shifted_rows, dtype=infinicore.int64
            )
        else:
            shifted_tokens = [token for row in shifted_rows for token in row]
            mtp_input["input_ids"] = infinicore.from_list_host(
                [shifted_tokens], dtype=infinicore.int64
            )
        mtp_input["target_hidden_states"] = target_hidden_states
        mtp_input["temperature"] = 1.0
        mtp_input["top_k"] = 1
        mtp_input["top_p"] = 1.0
        mtp_input["sample_all_positions"] = False
        mtp_input.pop("sampling_rows", None)
        mtp_input.pop("random_values", None)
        return mtp_input
