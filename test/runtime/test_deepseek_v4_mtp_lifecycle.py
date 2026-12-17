"""Exercise classic MTP request retirement through the real paged LLM engine."""

import ast
import asyncio
import importlib
import os
import queue
import sys
import threading
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parents[2] / "python" / "infinilm"


def module(name, **attributes):
    result = ModuleType(name)
    result.__dict__.update(attributes)
    return result


class NativeTransport:
    def __init__(self):
        self.calls = []
        self.after_prefill = None
        self.release_error = None

    def prefill(self, owner, model_input):
        self.calls.append(("prefill", owner))
        if self.after_prefill is not None:
            self.after_prefill()
        return 71

    def release(self, owner):
        self.calls.append(("release", owner))
        if self.release_error is not None:
            raise self.release_error

    def prefill_many(self, owners, model_input):
        self.calls.append(("prefill_many", tuple(owners)))
        return [71] * len(owners)


class ClassicMTPLifecycleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = {"model_type": "deepseek_v4", "max_position_embeddings": 2048}
        stubs = {
            name: module(name, __path__=[str(SOURCE.joinpath(*name.split(".")[1:]))])
            for name in (
                "infinilm",
                "infinilm.config",
                "infinilm.llm",
                "infinilm.llm.model_runner",
            )
        }
        names = {
            "infinilm._core": {},
            "infinilm._v4_profile": {"PROFILE": "channel_int8"},
            "xxhash": {},  # Classic MTP disables prefix hashing.
            "infinilm.infer_engine": {
                "model_uses_mamba_cache": lambda _: False,
                "read_hf_config": lambda _: config,
            },
            "infinilm.kv_connector": {
                "KVConnectorFactory": None,
                "KVConnectorRole": None,
            },
            "infinilm.llm.model_runner.model_runner": {"ModelRunner": None},
            "infinilm.multimodal.multimodal": {"resolve_multimodal_inputs": None},
            "infinilm.processors.basic_llm_processor": {"BasicLLMProcessor": None},
        }
        stubs.update({name: module(name, **attrs) for name, attrs in names.items()})
        # A native-free fixture must bind this checkout even when another test
        # previously imported the installed Python package.
        patcher = patch.dict(sys.modules, stubs)
        patcher.start()
        cls.addClassCleanup(patcher.stop)
        for name in list(sys.modules):
            if name.startswith("infinilm.") and name not in stubs:
                del sys.modules[name]
        cls.llm = importlib.import_module("infinilm.llm.llm")
        cls.reason = cls.llm.FinishReason
        cls.runner = importlib.import_module(
            "infinilm.llm.model_runner.deepseek_v4_mtp_runner"
        ).DeepSeekV4MTPRunner
        cls.verify_row = importlib.import_module(
            "infinilm.llm.model_runner.deepseek_v4_mtp_verify"
        ).TargetVerifyRow
        cls.native_transport = importlib.import_module(
            "infinilm.llm.model_runner.deepseek_v4_mtp_transport"
        )
        cls.target = SimpleNamespace(
            hf_config=config, model_type="deepseek_v4", eos_token_id=None
        )

    def setUp(self):
        self.transport = NativeTransport()
        self.tokenizer = SimpleNamespace(decode=lambda tokens: str(tokens[-1]))
        self.engine = self.make_engine()

    def test_packed_direct_target_requires_exclusive_unpublished_pages(self):
        scheduler_module = importlib.import_module("infinilm.llm.scheduler")
        manager = scheduler_module.BlockManager(num_blocks=8, block_size=256)
        pages = manager.allocate_private_blocks(4)
        requests = [
            SimpleNamespace(
                request_id=str(index),
                _paged_completion_state="active",
                num_local_cached_tokens=255,
                block_table=[page],
                get_total_length=lambda: 256,
                is_aborted=lambda: False,
            )
            for index, page in enumerate(pages[:3])
        ]
        scheduler = SimpleNamespace(
            _scheduler_thread_id=threading.get_ident(),
            _active_requests={req.request_id: req for req in requests},
            cache_manager=manager,
            enable_prefix_caching=False,
            max_batch_size=3,
        )
        ops = scheduler_module.SpeculativeCacheOps(scheduler)
        reservation = scheduler_module._SpeculativeCacheReservation(ops)
        ops._pending = reservation
        tables = ((pages[0], pages[3]), (pages[1],), (pages[2],))
        reservation.rows = [
            (req, 256, tuple(req.block_table), table, 3)
            for req, table in zip(requests, tables, strict=True)
        ]
        self.assertFalse(reservation.permits_packed_direct_target(tables))
        reservation.mark_submitted()
        self.assertTrue(reservation.permits_packed_direct_target(tables))
        self.assertFalse(reservation.permits_packed_direct_target(tables[::-1]))
        self.assertFalse(
            manager.has_private_unpublished_pages((pages[0], pages[3], pages[3]))
        )
        with patch.object(scheduler, "enable_prefix_caching", True):
            self.assertFalse(reservation.permits_packed_direct_target(tables))
        for field, value in (("ref_count", 2), ("hash", b"published")):
            with patch.object(manager.blocks[pages[3]], field, value):
                self.assertFalse(reservation.permits_packed_direct_target(tables))
        for wrong_boundary in (0, 254, 256):
            with patch.object(requests[1], "num_local_cached_tokens", wrong_boundary):
                self.assertFalse(reservation.permits_packed_direct_target(tables))
        with patch.object(requests[1], "is_aborted", return_value=True):
            self.assertFalse(reservation.permits_packed_direct_target(tables))
        reservation.mark_completed()
        self.assertFalse(reservation.permits_packed_direct_target(tables))

    def make_engine(
        self,
        max_batch_size=1,
        num_draft_tokens=1,
        branch_lengths=None,
        branch_execution="serial",
        num_blocks=4,
        **engine_options,
    ):
        runner = self.runner(
            self.target,
            self.transport,
            num_blocks * 256,
            num_draft_tokens=num_draft_tokens,
            branch_draft_lengths=branch_lengths,
            branch_execution=branch_execution,
            branch_owner_capacity=max_batch_size,
        )

        def execute_model(batch):
            rows = runner.forward(batch, {})
            return SimpleNamespace(
                req_ids=[req.request_id for req in batch.scheduled_requests],
                sampled_token_ids=rows,
                kv_connector_output=None,
            )

        model_runner = SimpleNamespace(
            device="cpu",
            dtype="bfloat16",
            eos_token_id=[],
            processor=SimpleNamespace(get_tokenizer=lambda: self.tokenizer),
            model_engine=self.target,
            deepseek_v4_mtp_runner=runner,
            execute_model=execute_model,
        )
        with patch.object(self.llm, "ModelRunner", return_value=model_runner):
            return self.llm.LLMEngine(
                self.llm.EngineConfig(
                    model_path="target",
                    draft_model_path="draft",
                    tensor_parallel_size=8,
                    max_batch_size=max_batch_size,
                    num_draft_tokens=num_draft_tokens,
                    nextn_branch_draft_lengths=branch_lengths,
                    nextn_branch_execution=branch_execution,
                    num_blocks=num_blocks,
                    attn_backend="paged-attn",
                    enable_prefix_caching=False,
                    enable_deepseek_v4_mtp=True,
                    **engine_options,
                )
            )

    def enqueue(self, owner, budget=2, **sampling):
        request = self.llm.InferenceRequest(
            owner,
            prompt_token_ids=[7],
            sampling_params=self.llm.SamplingParams(
                top_k=1, max_tokens=budget, **sampling
            ),
        )
        request.output_queue
        self.engine.add_request(request)
        return request

    def outputs(self, req):
        outputs = []
        stream = req.output_queue.sync_q
        while not stream.empty():
            result = stream.get_nowait()
            outputs.append((result.token_id, result.finished, result.finish_reason))
        return outputs

    def test_zero_budget_finishes_without_scheduler_or_native_ownership(self):
        with patch.object(self.engine.scheduler, "add_request") as submit:
            zero = self.enqueue("empty", budget=0)
            submit.assert_not_called()
        self.assertTrue(zero.is_finished())
        self.assertEqual(list(zero.generated_token_ids), [])
        self.assertEqual(self.outputs(zero), [(-1, True, self.reason.LENGTH)])
        self.assertEqual(zero.block_table, [])
        self.assertFalse(self.engine.step())
        self.assertEqual(self.transport.calls, [])
        with self.assertRaisesRegex(ValueError, "new waiting request"):
            self.engine.add_request(zero)
        self.assert_usable_pages(4)

    def test_prefill_stop_id_wins_over_ignore_eos_and_hides_text(self):
        request = self.enqueue("stop", stop_token_ids=[71], ignore_eos=True)
        self.assertTrue(self.engine.step())
        self.assertEqual(self.outputs(request), [(71, True, self.reason.EOS_TOKEN)])
        self.assertEqual(list(request.generated_token_ids), [71])
        self.assertEqual(request.generated_text, "")
        self.assertEqual(
            self.transport.calls, [("prefill", "stop"), ("release", "stop")]
        )
        self.assert_usable_pages(4)

    def test_packed_stop_id_only_shortens_its_own_verify(self):
        self.engine = self.make_engine(max_batch_size=2, num_draft_tokens=3)
        stopped = self.enqueue("stop", budget=5, stop_token_ids=[72], ignore_eos=True)
        survivor = self.enqueue("survivor", budget=5, ignore_eos=True)
        queries = []
        commits = []

        def propose_many(owner, anchor, position, table, count, stop_ids):
            proposals = []
            for token in range(anchor + 1, anchor + count + 1):
                proposals.append(token)
                if token in stop_ids:
                    break
            return tuple(proposals)

        @contextmanager
        def target_transaction(batch, tables):
            queries.append(batch.input_offsets)
            rows = tuple(
                self.verify_row(row, row.input_token + 1) for row in batch.rows
            )
            yield SimpleNamespace(rows=rows, commit=commits.append)

        self.assertTrue(self.engine.step())
        with (
            patch.object(self.transport, "propose_many", propose_many, create=True),
            patch.object(
                self.transport, "target_transaction", target_transaction, create=True
            ),
        ):
            self.assertTrue(self.engine.step())
        self.assertEqual(queries, [(0, 2, 6)])
        self.assertEqual(
            [(row.owner, row.terminal) for row in commits[0]],
            [("stop", True), ("survivor", False)],
        )
        self.assertEqual(
            self.outputs(stopped),
            [(71, False, None), (72, True, self.reason.EOS_TOKEN)],
        )
        self.assertEqual(list(survivor.generated_token_ids), [71, 72, 73, 74, 75])
        self.assertTrue(survivor.is_finished())
        self.assert_usable_pages(4)

    def test_mtp_decoder_reuses_single_token_pieces_and_preserves_pending_suffix(self):
        calls = []

        def decode(tokens):
            calls.append(tuple(tokens))
            return "\ufffd" if tokens == [71] else "完整"

        self.tokenizer.decode = decode
        for _ in range(2):
            self.assertEqual(self.engine._decode_generated_piece([71]), "\ufffd")
            self.assertEqual(self.engine._decode_generated_piece([71, 72]), "完整")
        self.assertEqual(calls, [(71,), (71, 72), (71, 72)])
        self.tokenizer.decode = lambda tokens: "替换"
        self.assertEqual(self.engine._decode_generated_piece([71]), "替换")

    def test_text_stop_masks_a_cross_token_marker_and_retires_cross_page_suffix(self):
        self.engine = self.make_engine(max_batch_size=2, num_draft_tokens=3)
        stopped = self.llm.InferenceRequest(
            "stop",
            prompt_token_ids=[7] * 254,
            sampling_params=self.llm.SamplingParams(
                max_tokens=5, stop=["END"], ignore_eos=True
            ),
        )
        stopped.output_queue
        self.engine.add_request(stopped)
        survivor = self.enqueue("survivor", budget=5)
        chunks = {71: "left E", 72: "ND suffix", 73: " next", 74: " last", 75: "!"}
        self.tokenizer.decode = lambda tokens: chunks[tokens[-1]]
        self.assertTrue(self.engine.step())
        first = stopped.output_queue.sync_q.get_nowait()
        self.assertEqual((first.token_text, first.generated_text), ("left ", "left "))
        self.assertFalse(first.finished)
        self.assertEqual(len(stopped.block_table), 1)
        commits = []

        def propose_many(owner, anchor, position, table, count, stop_ids):
            return tuple(range(anchor + 1, anchor + count + 1))

        @contextmanager
        def target_transaction(batch, tables):
            self.assertEqual(batch.input_offsets, (0, 4, 8))
            self.assertEqual([len(table) for table in tables], [2, 1])
            rows = tuple(
                self.verify_row(row, row.input_token + 1) for row in batch.rows
            )
            yield SimpleNamespace(rows=rows, commit=commits.append)

        with (
            patch.object(self.transport, "propose_many", propose_many, create=True),
            patch.object(
                self.transport, "target_transaction", target_transaction, create=True
            ),
        ):
            self.assertTrue(self.engine.step())
        end = stopped.output_queue.sync_q.get_nowait()
        self.assertEqual(
            (end.token_id, end.token_text, end.generated_text, end.finish_reason),
            (72, "", "left ", self.reason.STOP_STRING),
        )
        self.assertTrue(end.finished)
        self.assertTrue(stopped.output_queue.sync_q.empty())
        self.assertEqual(list(stopped.generated_token_ids), [71, 72])
        self.assertEqual(stopped.to_request_output().outputs[0].text, "left ")
        self.assertEqual(len(commits[0][0].materialized_rows), 4)
        self.assertEqual(list(survivor.generated_token_ids), [71, 72, 73, 74, 75])
        self.assertEqual(survivor.finish_reason, self.reason.LENGTH)
        self.assertEqual(
            self.transport.calls[-2:], [("release", "stop"), ("release", "survivor")]
        )
        self.assert_usable_pages(4)
        followup = self.enqueue("stop", budget=1)
        self.assertTrue(self.engine.step())
        self.assertEqual(list(followup.generated_token_ids), [71])
        self.assert_usable_pages(4)

    def test_text_stop_flushes_a_partial_marker_at_length_limit(self):
        self.tokenizer.decode = lambda _: "left E"
        request = self.enqueue("length", budget=1, stop=["END"])
        self.assertTrue(self.engine.step())
        end = request.output_queue.sync_q.get_nowait()
        self.assertEqual((end.token_text, end.generated_text), ("left E", "left E"))
        self.assertEqual(end.finish_reason, self.reason.LENGTH)

    def test_text_stop_detects_the_marker_before_an_incomplete_utf8_suffix(self):
        self.tokenizer.decode = lambda _: "left END\ufffd"
        request = self.enqueue("stop", budget=2, stop=["END"])
        self.assertTrue(self.engine.step())
        end = request.output_queue.sync_q.get_nowait()
        self.assertEqual((end.token_text, end.generated_text), ("left ", "left "))
        self.assertEqual(end.finish_reason, self.reason.STOP_STRING)
        self.assertEqual(list(request.generated_token_ids), [71])
        self.assert_usable_pages(4)

    def test_serial_greedy_branches_publish_only_the_ordered_winner(self):
        class Hidden:
            def narrow(self, axis, start, length):
                return self

        for tie in (False, True):
            with self.subTest(tie=tie):
                draft = object()
                hidden = (Hidden(),)
                self.transport = self.native_transport._V4Transport(
                    self.target, draft, None, 256
                )
                self.engine = self.make_engine(
                    num_draft_tokens=3, branch_lengths=(1, 3)
                )
                calls = []

                def prefill(owner, model_input):
                    self.transport.states[owner] = self.native_transport._DraftState(
                        hidden, 71, 254
                    )
                    return 71

                def forward(engine, tokens, start, table, *, rollback=False, **options):
                    calls.append((engine is self.target, tuple(tokens), rollback))
                    predicted = [token + 1 for token in tokens]
                    if engine is self.target and rollback and len(tokens) == 4 and tie:
                        predicted[1] = 90
                    return tuple(predicted), hidden

                request = self.llm.InferenceRequest(
                    "branch",
                    prompt_token_ids=[7] * 254,
                    sampling_params=self.llm.SamplingParams(max_tokens=5),
                )
                self.engine.add_request(request)
                with (
                    patch.object(self.transport, "prefill", prefill),
                    patch.object(self.transport, "_forward", forward),
                ):
                    self.assertTrue(self.engine.step())
                    self.assertTrue(self.engine.step())
                winner = (71, 72) if tie else (71, 72, 73, 74)
                self.assertEqual(
                    [row[1:] for row in calls if row[0]],
                    [((71, 72), True), ((71, 72, 73, 74), True), (winner, False)],
                )
                self.assertEqual([row[1] for row in calls[:3]], [(71,), (72,), (73,)])
                self.assertEqual(
                    list(request.generated_token_ids),
                    [71, 72, 73] if tie else [71, 72, 73, 74, 75],
                )
                if tie:
                    self.assertEqual(self.transport.states["branch"].anchor, 73)
                    request.abort()
                    self.engine.step()
                self.assertFalse(self.transport.states)
                self.assert_usable_pages(4)

    def test_packed_owner_winners_eos_and_inflight_cancel_are_isolated(self):
        class Hidden:
            def narrow(self, axis, start, length):
                return self

        hidden = (Hidden(),)
        for shared in (False, True):
            with (
                self.subTest(shared=shared),
                patch.dict(
                    os.environ, {"INFINILM_MTP_SHARE_BRANCH_PREFIX": str(int(shared))}
                ),
            ):
                self.transport = self.native_transport._V4Transport(
                    self.target, object(), None, 256
                )
                self.engine = self.make_engine(3, 3, (1, 2, 3), "packed", 24)
                left = self.enqueue("left", budget=6)
                right = self.enqueue("right", budget=7, stop_token_ids=[43])
                cancel = self.enqueue("cancel", budget=7)
                requests = (left, right, cancel)
                anchors = (11, 41, 81)
                parent_by_anchor = {}
                scratch_sources = {}
                submitted = []
                winners = []
                select = self.transport._branch_winner

                def prefill(owners, _model_input):
                    self.assertEqual(
                        tuple(owners), tuple(req.request_id for req in requests)
                    )
                    for req, anchor in zip(requests, anchors, strict=True):
                        parent_by_anchor[anchor] = req.block_table[0]
                        self.transport.states[req.request_id] = (
                            self.native_transport._DraftState(
                                hidden, anchor, req.get_prompt_length()
                            )
                        )
                    return anchors

                def forward(engine, tokens, start, table, **options):
                    return tuple(
                        90 if engine is self.target and token == 11 else token + 1
                        for token in tokens
                    ), hidden

                def clone(copies):
                    destinations = [dst for _, dst in copies]
                    self.assertEqual(len(destinations), len(set(destinations)))
                    self.assertTrue(
                        set(destinations).isdisjoint(parent_by_anchor.values())
                    )
                    scratch_sources.update({dst: src for src, dst in copies})

                def verify(engine, batch, tables, *, rollback):
                    self.assertTrue(rollback)
                    submitted.append(tuple(req.anchor for req in batch.requests))
                    for req, table in zip(batch.requests, tables, strict=True):
                        if req.anchor in parent_by_anchor:
                            parent = table[0] if shared else scratch_sources[table[0]]
                            self.assertEqual(parent, parent_by_anchor[req.anchor])
                    if len(submitted) == 1:
                        cancel.abort()
                    return tuple(
                        90 if token == 11 else token + 1 for token in batch.input_ids
                    ), ()

                def observe_winner(group, table, rows):
                    tx, decision = select(group, table, rows)
                    winners.append(
                        (decision.owner, len(tx.batch.requests[0].draft_tokens))
                    )
                    return tx, decision

                with (
                    patch.object(self.transport, "prefill_many", prefill),
                    patch.object(self.transport, "_forward", forward),
                    patch.object(self.transport, "_forward_packed", verify),
                    patch.object(self.transport, "_branch_winner", observe_winner),
                    patch.object(
                        self.target, "clone_v4_cache_pages", clone, create=True
                    ),
                ):
                    self.assertTrue(self.engine.step())
                    self.assertTrue(self.engine.step())
                    self.assertTrue(any(len(set(lanes)) >= 2 for lanes in submitted))
                    self.assertEqual(winners[:2], [("left", 1), ("right", 2)])
                    self.assertEqual(list(left.generated_token_ids), [11, 90])
                    self.assertEqual(list(right.generated_token_ids), [41, 42, 43])
                    self.assertEqual(list(cancel.generated_token_ids), [81])
                    self.assertTrue(cancel.is_aborted())
                    self.assertEqual(set(self.transport.states), {"left"})
                    self.assertEqual(bool(scratch_sources), not shared)
                    for _ in range(5):
                        if left.is_finished():
                            break
                        self.engine.step()
                    self.assertEqual(
                        list(left.generated_token_ids), [11, 90, 91, 92, 93, 94]
                    )
                self.assertFalse(self.transport.states)
                self.assert_usable_pages(24)

    def test_direct_owner_prefix_resolution_matches_individual_branch_resolution(self):
        from infinilm.llm.model_runner.deepseek_v4_mtp_verify import (
            GreedyVerifyBatch,
            GreedyVerifyRequest,
        )

        transport = self.native_transport._V4Transport(self.target, object(), None, 256)
        tables = ((0,), (1,))
        for first_rejection in (0, 1, 2, None):
            for stop in (frozenset(), frozenset({14, 44})):
                with self.subTest(rejection=first_rejection, stop=stop):
                    publications = []
                    requests = []
                    depths = ((2, 1, 3), (1, 3, 2))
                    for owner, anchor, table in zip(
                        ("left", "right"), (11, 41), tables
                    ):
                        tokens = (anchor + 1, anchor + 2, anchor + 3)
                        transport.states[owner] = self.native_transport._DraftState(
                            (),
                            anchor,
                            8,
                            tokens,
                            table,
                        )
                        requests.append(
                            GreedyVerifyRequest(owner, 8, 12, anchor, tokens, stop)
                        )

                    def prediction(row):
                        return (
                            90
                            if row.position - 8 == first_rejection
                            else row.input_token + 1
                        )

                    @contextmanager
                    def direct(batch, bindings, **mode):
                        self.assertEqual(bindings, tables)
                        self.assertEqual(mode, {"graph_packed_direct_commit": True})
                        transaction = self.native_transport._TargetTransaction(
                            transport,
                            batch,
                            bindings,
                            tuple(prediction(row) for row in batch.rows),
                            verify_hidden=object(),
                        )
                        transaction.commit = publications.append
                        yield transaction

                    with patch.object(transport, "target_transaction", direct):
                        intents = transport.direct_owner_branches(
                            requests, tables, 256, depths=depths
                        )
                        self.assertEqual(len(publications), 1)
                        self.assertEqual(
                            [i.owner for i in publications[0]], ["left", "right"]
                        )
                        self.assertRaises(
                            ValueError,
                            transport.direct_owner_branches,
                            requests,
                            tables,
                            256,
                            depths=(depths[0], (1, 2)),
                        )
                        self.assertEqual(len(publications), 1)

                    def retained(intent):
                        return (
                            intent.owner,
                            intent.emitted_tokens,
                            intent.retain_length,
                            intent.terminal,
                            intent.next_anchor,
                            intent.next_anchor_kind,
                            tuple(
                                (r.position, r.input_token)
                                for r in intent.materialized_rows
                            ),
                        )

                    for request, levels, actual in zip(
                        requests, depths, intents, strict=True
                    ):
                        from dataclasses import replace

                        branches = tuple(
                            GreedyVerifyBatch.pack(
                                (
                                    replace(
                                        request, draft_tokens=request.draft_tokens[:k]
                                    ),
                                ),
                                256,
                            )
                            for k in levels
                        )
                        expected = max(
                            (
                                b.resolve(
                                    tuple(
                                        self.verify_row(row, prediction(row))
                                        for row in b.rows
                                    )
                                )[0]
                                for b in branches
                            ),
                            key=lambda intent: len(intent.emitted_tokens),
                        )
                        self.assertEqual(retained(actual), retained(expected))

    def test_direct_graph_groups_share_one_publication_and_quarantine_failed_batch(
        self,
    ):
        options = {
            "INFINILM_MTP_GRAPH_C8": "1",
            "INFINILM_MTP_GRAPH_C3_DRAFT_PACKED": "1",
            "INFINILM_MTP_SHARE_BRANCH_PREFIX": "1",
            "INFINILM_MTP_BRANCH_DIRECT_GRAPH": "1",
            "INFINILM_MTP_BRANCH_DIRECT_GROUP_SIZE": "3",
        }
        owners = [str(i) for i in range(8)]
        chunks = [owners[:3], owners[3:6], owners[6:]]
        for failure in (None, "draft", "target"):
            with self.subTest(failure=failure), patch.dict(os.environ, options):
                tr = self.transport = NativeTransport()
                tr.page_size = 256
                tr.graph_packed_draft = tr.batched_draft = True
                tr.terminal_tail_trim = False
                tr.graph_packed_direct_enabled = lambda: True
                self.engine = self.make_engine(
                    8, 3, (1, 2, 3), "packed", 24, enable_graph=True, device="hygon"
                )
                reqs = [
                    self.llm.InferenceRequest(
                        owner,
                        prompt_token_ids=[7] * 255,
                        sampling_params=self.llm.SamplingParams(max_tokens=5),
                    )
                    for owner in owners
                ]
                for req in reqs:
                    self.engine.add_request(req)
                self.assertTrue(self.engine.step())
                original = [tuple(req.block_table) for req in reqs]
                calls = {"draft": [], "target": []}

                def group_call(stage, group):
                    calls[stage].append(group)
                    if failure == stage and len(calls[stage]) == 2:
                        raise RuntimeError(f"{stage} group failed")

                def propose(requests, tables, counts, **options):
                    group_call("draft", [req.owner for req in requests])
                    return [
                        tuple(range(req.anchor + 1, req.anchor + count + 1))
                        for req, count in zip(requests, counts, strict=True)
                    ]

                def direct(requests, tables, max_context, *, depths):
                    from infinilm.llm.model_runner.deepseek_v4_mtp_verify import (
                        GreedyVerifyBatch,
                    )

                    group_call("target", [request.owner for request in requests])
                    batch = GreedyVerifyBatch.pack(requests, max_context)
                    rows = tuple(
                        self.verify_row(row, row.input_token + 1) for row in batch.rows
                    )
                    return batch.resolve(rows)

                tr.propose_batched = propose
                tr.direct_owner_branches = direct
                scheduler = self.engine.scheduler
                ops = scheduler.speculative_cache_ops
                if failure is None:
                    self.assertTrue(self.engine.step())
                    self.assertEqual(calls, {"draft": chunks, "target": chunks})
                    self.assertTrue(all(req.is_finished() for req in reqs))
                    for req in reqs:
                        self.assertEqual(
                            list(req.generated_token_ids), [71, 72, 73, 74, 75]
                        )
                    ops.assert_idle()
                    self.assert_usable_pages(24)
                else:
                    with self.assertRaisesRegex(
                        RuntimeError, f"{failure} group failed"
                    ):
                        self.engine.step()
                    self.assertEqual(
                        calls["draft"], chunks if failure == "target" else chunks[:2]
                    )
                    self.assertEqual(
                        calls["target"], chunks[:2] if failure == "target" else []
                    )
                    self.assertTrue(scheduler._completion_failed)
                    self.assertTrue(ops._pending.submitted)
                    self.assertFalse(ops._pending.completed)
                    for req, parent in zip(reqs, original, strict=True):
                        self.assertEqual(list(req.generated_token_ids), [71])
                        self.assertEqual(tuple(req.block_table), parent)
                    leased = {
                        page
                        for _, _, _, table, _ in ops._pending.rows
                        for page in table
                    }
                    self.assertEqual(len(leased), 16)
                    self.assertEqual(leased, scheduler.cache_manager.used_block_ids)
                    self.assert_usable_pages(8)
                    with self.assertRaises(RuntimeError):
                        self.engine.step()
                    self.assertEqual(leased, scheduler.cache_manager.used_block_ids)

    def test_packed_low_memory_admission_runs_all_owners_without_poisoning_engine(self):
        class Hidden:
            def narrow(self, axis, start, length):
                return self

        hidden = (Hidden(),)
        for shared, prompt, expected_batches, needed, pages, prefill_limit in (
            (False, 255, [("left",), ("right",)], 8, 8, None),
            (True, 512, [("left", "right")], 3, 8, None),
            # The last anchor is emitted without occupying another KV page.
            (True, 505, [("left", "right")], 2, 4, None),
            # Separate prefill batches may still share the decode batch.
            (True, 505, [("left",), ("right",)], 2, 4, 512),
        ):
            with (
                self.subTest(shared=shared, prompt=prompt, prefill_limit=prefill_limit),
                patch.dict(
                    os.environ,
                    {
                        "INFINILM_MTP_SHARE_BRANCH_PREFIX": str(int(shared)),
                        "INFINILM_MTP_BRANCH_DIRECT_GRAPH": "0",
                    },
                ),
            ):
                self.transport = self.native_transport._V4Transport(
                    self.target, object(), None, 256
                )
                self.engine = self.make_engine(2, 3, (1, 2, 3), "packed", pages)
                if prefill_limit:
                    self.engine.scheduler.max_num_batched_tokens = prefill_limit
                requests = {
                    owner: self.llm.InferenceRequest(
                        owner,
                        prompt_token_ids=[7] * prompt,
                        sampling_params=self.llm.SamplingParams(max_tokens=8),
                    )
                    for owner in ("left", "right")
                }
                for req in requests.values():
                    self.engine.add_request(req)
                    self.assertEqual(req.speculative_page_budget, needed)

                anchors = {"left": 71, "right": 91}
                batches = []

                def prefill(owners, model_input):
                    if prefill_limit and "right" in owners:
                        self.assertFalse(requests["left"].is_finished())
                    batches.append(tuple(owners))
                    for owner in owners:
                        self.transport.states[owner] = (
                            self.native_transport._DraftState(
                                hidden, anchors[owner], prompt
                            )
                        )
                    return [anchors[o] for o in owners]

                def forward(engine, tokens, start, table, **options):
                    return tuple(token + 1 for token in tokens), hidden

                def verify(engine, batch, tables, *, rollback):
                    return tuple(token + 1 for token in batch.input_ids), ()

                with (
                    patch.object(self.transport, "prefill_many", prefill),
                    patch.object(
                        self.transport, "prefill", lambda o, m: prefill((o,), m)[0]
                    ),
                    patch.object(self.transport, "_forward", forward),
                    patch.object(self.transport, "_forward_packed", verify),
                    patch.object(
                        self.target,
                        "clone_v4_cache_pages",
                        return_value=None,
                        create=True,
                    ),
                ):
                    for _ in range(12):
                        if all(req.is_finished() for req in requests.values()):
                            break
                        self.assertTrue(self.engine.step())
                self.assertEqual(batches, expected_batches)
                for owner, req in requests.items():
                    self.assertTrue(req.is_finished())
                    self.assertEqual(
                        list(req.generated_token_ids),
                        list(range(anchors[owner], anchors[owner] + 8)),
                    )
                self.assertFalse(self.engine.model_runner.deepseek_v4_mtp_runner.failed)
                self.engine.scheduler.speculative_cache_ops.assert_idle()
                self.assertFalse(self.transport.states)
                self.assert_usable_pages(pages)

    def test_owner_scratch_oom_releases_unsubmitted_reservation(self):
        self.transport.page_size = 256
        self.engine = self.make_engine(2, 3, (1, 2, 3), "packed", 16)
        reqs = [
            self.llm.InferenceRequest(
                owner,
                prompt_token_ids=[7] * 255,
                sampling_params=self.llm.SamplingParams(max_tokens=8),
            )
            for owner in ("left", "right")
        ]
        for req in reqs:
            self.engine.add_request(req)
        self.assertTrue(self.engine.step())
        before = [tuple(req.block_table) for req in reqs]
        scheduler = self.engine.scheduler
        occupied = scheduler.cache_manager.allocate_private_blocks(8)
        ops = scheduler.speculative_cache_ops
        candidates = [
            dict(req=req, base_len=req.get_total_length(), draft_count=3)
            for req in reqs
        ]
        with self.assertRaisesRegex(RuntimeError, "No available cache blocks"):
            with ops.verify_batch(candidates) as reservation:
                for req, _, original, provisional, _ in reservation.rows:
                    self.assertEqual(len(original), 1)
                    self.assertEqual(len(provisional), 2)
                reservation.reserve_owner_branch_tables(
                    ((257, 258, 259), (257, 258, 259))
                )
        ops.assert_idle()
        self.assertEqual(before, [tuple(req.block_table) for req in reqs])
        self.assert_usable_pages(6)
        for req in reqs:
            req.abort()
        self.engine.step()
        scheduler.cache_manager.release_private_blocks(occupied)
        self.assert_usable_pages(16)

    def test_classic_serial_branch_configuration_rejects_unsupported_modes(self):
        configure = self.llm.EngineConfig
        required = {
            "model_path": "target",
            "draft_model_path": "draft",
            "num_draft_tokens": 3,
            "max_batch_size": 1,
            "attn_backend": "paged-attn",
            "enable_prefix_caching": False,
            "enable_deepseek_v4_mtp": True,
            "nextn_branch_draft_lengths": [3, 1],
        }
        self.assertEqual(configure(**required).nextn_branch_draft_lengths, (3, 1))
        for change in (
            {"enable_graph": True},
            {"max_batch_size": 2},
            {"nextn_branch_draft_lengths": [1, 1]},
        ):
            with (
                self.subTest(change=change),
                self.assertRaisesRegex(ValueError, "serial branches require eager C1"),
            ):
                configure(**{**required, **change})

    def test_real_http_sampling_parser_accepts_mtp_stop_ids_and_zero_alias(self):
        path = SOURCE / "server" / "inference_server.py"
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        server_class = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "InferenceServer"
        )
        method = next(
            node
            for node in server_class.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "_build_sampling_params"
        )
        sampling = importlib.import_module("infinilm.llm.sampling_params")
        scope = {
            "_v4_profile": "channel_int8",
            "SamplingParams": sampling.SamplingParams,
            "validate_stop_strings": sampling.validate_stop_strings,
            "validate_stop_token_ids": sampling.validate_stop_token_ids,
        }
        exec(
            compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"),
            scope,
        )
        parse = scope[method.name]
        server = SimpleNamespace(
            enable_deepseek_v4_mtp=True,
            ignore_eos=False,
            max_tokens=6,
            temperature=1.0,
            top_p=1.0,
            top_k=1,
        )
        params = parse(
            server,
            {"max_completion_tokens": 0, "sampling_params": {"stop_token_ids": [72]}},
        )
        self.assertEqual((params.max_tokens, params.stop_token_ids), (0, [72]))
        with self.assertRaisesRegex(ValueError, "stop_token_ids"):
            parse(server, {"stop_token_ids": [True]})
        self.assertEqual(parse(server, {"stop": "END"}).stop, ["END"])
        with self.assertRaisesRegex(ValueError, "supports integer n=1 only"):
            parse(server, {"n": 2})
        with self.assertRaisesRegex(ValueError, "stop must contain nonempty strings"):
            parse(server, {"stop": [""]})
        server.enable_deepseek_v4_mtp = False
        with self.assertRaisesRegex(ValueError, "max_tokens must be greater than 0"):
            parse(server, {"max_tokens": 0})

    def test_waiting_and_running_abort_skip_native_and_release_once(self):
        active = self.enqueue("active")
        waiting = self.enqueue("waiting")
        replacement = self.enqueue("replacement", budget=1)
        self.assertTrue(self.engine.step())
        active.abort()
        waiting.abort()
        # After the canceled decode, admit the replacement in the same step.
        self.assertTrue(self.engine.step())
        self.assertFalse(self.engine.step())
        self.assertEqual(
            self.outputs(active), [(71, False, None), (-1, True, self.reason.CANCELED)]
        )
        self.assertEqual(self.outputs(waiting), [(-1, True, self.reason.CANCELED)])
        self.assertEqual(self.outputs(replacement), [(71, True, self.reason.LENGTH)])
        self.assertEqual(
            self.transport.calls,
            [
                ("prefill", "active"),
                ("release", "active"),
                ("prefill", "replacement"),
                ("release", "replacement"),
            ],
        )
        self.assert_usable_pages(4)

    def test_abort_after_schedule_skips_native(self):
        request = self.enqueue("scheduled")
        schedule = self.engine.scheduler.schedule

        def abort_after_schedule():
            batch = schedule()
            request.abort()
            return batch

        with patch.object(self.engine.scheduler, "schedule", abort_after_schedule):
            self.assertTrue(self.engine.step())
        self.assertEqual(self.transport.calls, [])
        self.assertEqual(self.outputs(request), [(-1, True, self.reason.CANCELED)])
        self.assert_usable_pages(4)

    def test_abort_after_c3_schedule_preserves_uncanceled_prefill_rows(self):
        for async_owner in (False, True):
            with self.subTest(async_owner=async_owner):
                self.transport.calls.clear()
                self.engine = self.make_engine(max_batch_size=3)
                self.engine._async_abort_owner = async_owner
                canceled = self.enqueue("canceled", budget=1)
                remaining = [
                    self.enqueue(owner, budget=1) for owner in ("left", "right")
                ]
                schedule = self.engine.scheduler.schedule

                def cancel_one():
                    batch = schedule()
                    self.assertEqual(batch.num_requests, 3)
                    canceled.abort()
                    return batch

                with patch.object(self.engine.scheduler, "schedule", cancel_one):
                    self.assertTrue(self.engine.step())
                self.assertEqual(
                    self.outputs(canceled), [(-1, True, self.reason.CANCELED)]
                )
                for request in remaining:
                    self.assertEqual(
                        self.outputs(request), [(71, True, self.reason.LENGTH)]
                    )
                self.assertEqual(
                    self.transport.calls,
                    [
                        ("prefill_many", ("left", "right")),
                        ("release", "left"),
                        ("release", "right"),
                    ],
                )
                self.assert_usable_pages(4)

    def test_inflight_abort_blocks_token_and_releases_request(self):
        for checkpoint in ("native", "tokenizer"):
            with self.subTest(checkpoint=checkpoint):
                request = self.enqueue(checkpoint)
                if checkpoint == "native":
                    self.transport.after_prefill = request.abort
                    self.assertTrue(self.engine.step())
                    self.transport.after_prefill = None
                else:

                    def abort_in_decode(tokens):
                        request.abort()
                        return "discarded"

                    with patch.object(self.tokenizer, "decode", abort_in_decode):
                        self.assertTrue(self.engine.step())
                self.assertEqual(
                    self.outputs(request), [(-1, True, self.reason.CANCELED)]
                )
                self.assertEqual(list(request.generated_token_ids), [])
                self.assertEqual(
                    self.transport.calls[-2:],
                    [("prefill", checkpoint), ("release", checkpoint)],
                )
                self.assert_usable_pages(4)

    def test_async_owner_flag_only_abort_retires_running_and_waiting(self):
        self.engine._async_abort_owner = True
        active = self.enqueue("async-active")
        waiting = self.enqueue("async-waiting")
        self.assertTrue(self.engine.step())
        active.abort()
        waiting.abort()

        native_result = SimpleNamespace(
            to_numpy=lambda: SimpleNamespace(tolist=lambda: [72])
        )
        with patch.object(
            self.target, "forward", return_value=native_result, create=True
        ) as tail:
            self.engine.step()
            self.engine.step()
            tail.assert_not_called()
        self.assertEqual(
            self.outputs(active), [(71, False, None), (-1, True, self.reason.CANCELED)]
        )
        self.assertEqual(self.outputs(waiting), [(-1, True, self.reason.CANCELED)])
        self.assertEqual(
            self.transport.calls,
            [("prefill", "async-active"), ("release", "async-active")],
        )
        self.assertFalse(self.engine.step())
        self.assertFalse(self.engine.model_runner.deepseek_v4_mtp_runner.requests)
        self.assert_usable_pages(4)

    def test_async_owner_flag_only_abort_during_native_or_tokenization(self):
        for checkpoint in ("native", "tokenizer", "close"):
            with self.subTest(checkpoint=checkpoint):
                self.transport = NativeTransport()
                self.engine = self.make_engine()
                self.engine._async_abort_owner = True
                request = self.enqueue(f"async-{checkpoint}")
                if checkpoint == "tokenizer":

                    def abort_in_decode(tokens):
                        request.abort()
                        return "discarded"

                    with patch.object(self.tokenizer, "decode", abort_in_decode):
                        self.assertTrue(self.engine.step())
                elif checkpoint == "close":

                    async def wait_closed():
                        return None

                    async def wait_for(awaitable, timeout):
                        return await awaitable

                    def close_request():
                        with patch.object(asyncio, "wait_for", wait_for):
                            with self.assertRaises(StopIteration):
                                request.close().send(None)

                    stream = SimpleNamespace(
                        sync_q=queue.Queue(),
                        async_q=queue.Queue(),
                        close=lambda: None,
                        wait_closed=wait_closed,
                    )
                    request._output_queue = stream
                    self.transport.after_prefill = close_request
                    with patch.object(
                        stream.sync_q,
                        "put_nowait",
                        side_effect=RuntimeError("queue closed"),
                    ):
                        self.assertTrue(self.engine.step())
                else:
                    self.transport.after_prefill = request.abort
                    self.assertTrue(self.engine.step())
                wanted = (
                    [] if checkpoint == "close" else [(-1, True, self.reason.CANCELED)]
                )
                self.assertEqual(self.outputs(request), wanted)
                self.assertEqual(request.finish_reason, self.reason.CANCELED)
                self.assertEqual(list(request.generated_token_ids), [])
                self.assertFalse(
                    self.engine.model_runner.deepseek_v4_mtp_runner.requests
                )
                self.assert_usable_pages(4)

    def test_async_abort_during_packed_cross_page_commit_retires_only_that_owner(self):
        self.assert_async_abort_during_packed_cross_page_commit(direct=None)

    def test_async_abort_during_direct_packed_cross_page_commit_retires_only_that_owner(
        self,
    ):
        self.assert_async_abort_during_packed_cross_page_commit(
            direct="graph_packed_direct_commit"
        )

    def test_async_abort_during_eager_packed_commit_uses_direct_only_with_a_lease(self):
        for leased in (True, False):
            with self.subTest(leased=leased):
                self.assert_async_abort_during_packed_cross_page_commit(
                    direct="eager_packed_direct_commit",
                    leased=leased,
                )

    def assert_async_abort_during_packed_cross_page_commit(
        self, *, direct, leased=True
    ):
        self.engine = self.make_engine(max_batch_size=3, num_draft_tokens=3)
        self.engine._async_abort_owner = True
        canceled = self.llm.InferenceRequest(
            "cross-page",
            prompt_token_ids=[7] * 255,
            sampling_params=self.llm.SamplingParams(max_tokens=5),
        )
        canceled.output_queue
        self.engine.add_request(canceled)
        peers = [self.enqueue(owner, budget=5) for owner in ("peer-a", "peer-b")]
        self.assertTrue(self.engine.step())
        original = tuple(canceled.block_table)
        self.assertEqual(len(original), 1)
        cache_ops = self.engine.scheduler.speculative_cache_ops
        calls = []

        def propose_many(owner, anchor, position, table, count, stop_ids):
            return tuple(range(anchor + 1, anchor + count + 1))

        @contextmanager
        def target_transaction(batch, tables, **options):
            calls.append(options)
            self.assertEqual(options, {direct: True} if direct and leased else {})
            self.assertEqual(batch.input_offsets, (0, 4, 8, 12))
            self.assertEqual([len(table) for table in tables], [2, 1, 1])
            self.assertEqual(
                tuple(req.num_local_cached_tokens for req in (canceled, *peers)),
                batch.past_kv_lengths,
            )
            rows = tuple(
                self.verify_row(row, row.input_token + 1) for row in batch.rows
            )

            def commit(intents):
                self.assertEqual(intents[0].retain_length, 259)
                self.assertTrue(cache_ops._pending.submitted)
                self.assertEqual(
                    self.engine.scheduler.cache_manager.get_total_usable_blocks(), 0
                )
                canceled.abort()

            yield SimpleNamespace(rows=rows, commit=commit)

        eager = direct == "eager_packed_direct_commit"
        graph = direct == "graph_packed_direct_commit"
        availability = self.native_transport._V4Transport(
            None,
            None,
            None,
            256,
            graph_packed_direct_available=graph,
            eager_packed_direct_available=eager,
        )
        if eager:
            availability.set_eager_packed_direct_commit(True)
        scheduler_module = importlib.import_module("infinilm.llm.scheduler")
        lease = (
            nullcontext()
            if leased
            else patch.object(
                scheduler_module._SpeculativeCacheReservation,
                "permits_packed_direct_target",
                return_value=False,
            )
        )
        with (
            patch.dict(
                os.environ, {"INFINILM_MTP_GRAPH_C3_DIRECT_COMMIT": str(int(graph))}
            ),
            patch.object(
                self.transport,
                "graph_packed_direct_enabled",
                availability.graph_packed_direct_enabled,
                create=True,
            ),
            patch.object(
                self.transport,
                "eager_packed_direct_enabled",
                availability.eager_packed_direct_enabled,
                create=True,
            ),
            patch.object(self.transport, "propose_many", propose_many, create=True),
            patch.object(
                self.transport, "target_transaction", target_transaction, create=True
            ),
            lease,
        ):
            self.assertTrue(self.engine.step())

        self.assertEqual(len(calls), 1)
        self.assertEqual(tuple(canceled.block_table), original)
        self.assertIsNone(cache_ops._pending)
        self.assertEqual(
            self.outputs(canceled),
            [(71, False, None), (-1, True, self.reason.CANCELED)],
        )
        for peer in peers:
            self.assertEqual(list(peer.generated_token_ids), [71, 72, 73, 74, 75])
            self.assertEqual(peer.finish_reason, self.reason.LENGTH)
        self.assertFalse(self.engine.model_runner.deepseek_v4_mtp_runner.requests)
        self.assert_usable_pages(4)

    def test_async_queued_timeout_owns_terminal_reason_after_prefill(self):
        self.engine._async_abort_owner = True
        async_engine = self.llm.AsyncLLMEngine.__new__(self.llm.AsyncLLMEngine)
        async_engine._abort_queue = SimpleNamespace(sync_q=queue.Queue())
        async_engine._stop_lock = threading.Lock()
        async_engine._healthy = True
        request = self.enqueue("async-queued")
        self.transport.after_prefill = lambda: async_engine.add_aborted_req(
            request, self.reason.TIMEOUT
        )

        self.assertTrue(self.engine.step())
        self.assertFalse(request.is_finished())
        self.assertEqual(self.outputs(request), [])
        self.assertTrue(request._abort_enqueued)
        async_engine._drain_abort_queue()
        self.assertFalse(self.engine.step())
        self.assertEqual(self.outputs(request), [(-1, True, self.reason.TIMEOUT)])
        self.assertEqual(
            self.transport.calls,
            [("prefill", "async-queued"), ("release", "async-queued")],
        )
        self.assert_usable_pages(4)

    def test_release_failure_preserves_delivered_terminal_and_notifies_waiter(self):
        complete = self.enqueue("complete", budget=1)
        waiting = self.enqueue("waiting")
        failure = RuntimeError("injected release fault")
        self.transport.release_error = failure
        with self.assertRaises(RuntimeError) as caught:
            self.engine.step()
        self.assertIs(caught.exception, failure)
        self.assertEqual(self.outputs(complete), [(71, True, self.reason.LENGTH)])
        self.assertEqual(self.outputs(waiting), [(-1, True, self.reason.ERROR)])
        self.assertEqual(complete.finish_reason, self.reason.LENGTH)
        self.assert_faulted()
        self.assertEqual(
            self.transport.calls, [("prefill", "complete"), ("release", "complete")]
        )

    def test_post_forward_failure_fails_closed_with_pages_still_owned(self):
        request = self.enqueue("active")
        waiting = self.enqueue("waiting")
        failure = RuntimeError("injected tokenizer fault")
        with patch.object(self.tokenizer, "decode", side_effect=failure):
            with self.assertRaises(RuntimeError) as caught:
                self.engine.step()
        self.assertIs(caught.exception, failure)
        self.assertEqual(self.outputs(request), [(-1, True, self.reason.ERROR)])
        self.assertEqual(self.outputs(waiting), [(-1, True, self.reason.ERROR)])
        self.assertIs(self.engine.scheduler._active_requests["active"], request)
        self.assert_usable_pages(3)
        self.assert_faulted()
        self.assertEqual(self.transport.calls, [("prefill", "active")])

    def assert_faulted(self):
        with self.assertRaisesRegex(RuntimeError, "must be closed after a failed step"):
            self.engine.step()
        with self.assertRaisesRegex(RuntimeError, "must be closed after a failed step"):
            self.enqueue("late")

    def assert_usable_pages(self, expected):
        self.assertEqual(
            self.engine.scheduler.cache_manager.get_total_usable_blocks(), expected
        )


if __name__ == "__main__":
    unittest.main()
