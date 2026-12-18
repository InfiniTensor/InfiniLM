import unittest
from unittest.mock import patch

import numpy as np
from infinilm.models.deepseek_v4 import greedy


class Values:
    def __init__(self, rows):
        self.rows = np.array(rows)

    def to_numpy(self):
        return self.rows


class Engine:
    def __init__(self, reject=False):
        self.reject = reject

    def forward_raw(self, tokens, **kw):
        last = [tokens[0][stop - 1] for stop in kw["input_offsets"][1:]]
        return dict(
            output_ids=Values([x + 1 for x in last]),
            hidden_states=Values(
                [x + (3 if self.reject or x % 3 == 0 else 2) for x in last]
            ),
            execution_report=None,
        )


class GreedyTests(unittest.TestCase):
    @patch.object(greedy.core, "from_list", side_effect=lambda x, dtype: x)
    def test_recurrent_commits_only_verified_candidates(self, _):
        widths = set()

        class Draft:
            def forward_raw(self, tokens, **kw):
                lengths = kw["total_kv_lengths"]
                target = [v % 11 for v in lengths]
                draft = [(v + 1) % 11 if v % 13 else 30 for v in lengths]
                if len(tokens[0]) == len(lengths):
                    widths.add(len(lengths))
                    for j in range(0, len(lengths), 3):
                        draft.append((lengths[j] + 3) % 11 if lengths[j] % 7 else 24)
                return dict(
                    output_ids=Values(target),
                    hidden_states=Values(draft),
                    execution_report=None,
                )

        out, stats = greedy.generate(
            Draft(), [[5, 8], [1, 2, 3]], 270, graph_sizes=(3, 6), mode="recurrent"
        )
        self.assertEqual(out, [[i % 11 for i in range(n, n + 270)] for n in (2, 3)])
        self.assertIn(6, widths)
        self.assertLess(stats["accepted"], stats["attempts"])

    @patch.object(greedy.core, "from_list", side_effect=lambda x, dtype: x)
    def test_recurrent_uses_model_even_when_prompt_matches(self, _):
        seen = []

        class Draft:
            def forward_raw(self, tokens, **kw):
                seen.append(tokens[0])
                lengths = kw["total_kv_lengths"]
                target = [v - 4 for v in lengths]
                draft = [v + 1 for v in target]
                if len(lengths) == 3:
                    draft.append(42)
                return dict(
                    output_ids=Values(target),
                    hidden_states=Values(draft),
                    execution_report=None,
                )

        out, _ = greedy.generate(
            Draft(), [[1, 2, 3, 4, 5]], 7, graph_sizes=(3,), mode="recurrent"
        )
        self.assertEqual(seen[2], [3, 4, 42])
        self.assertEqual(out, [list(range(1, 8))])

    @patch.object(greedy.core, "from_list", side_effect=lambda x, dtype: x)
    def test_limit_extra_rows_and_preserve_request_order(self, _):
        widths = []

        class Repeating:
            def forward_raw(self, tokens, **kw):
                result = [tokens[0][i - 1] for i in kw["input_offsets"][1:]]
                widths.append(len(result))
                return dict(
                    output_ids=Values(result),
                    hidden_states=Values(result),
                    execution_report=None,
                )

        prompts = [[0, i] for i in range(16)]
        result, _ = greedy.generate(Repeating(), prompts, 129, mode="hybrid")
        self.assertEqual(max(widths), 48)
        self.assertEqual(result, [[i] * 129 for i in range(16)])

    @patch.object(greedy.core, "from_list", side_effect=lambda x, dtype: x)
    def test_partial_and_total_rejection(self, _):
        for count in (1, 2, 3, 16, 17):
            for reject in (True, False):
                result, info = greedy.generate(
                    Engine(reject),
                    [[1, 2], [0, 1, 2, 3]],
                    count,
                    page=4,
                    graph_sizes=(4,),
                )
                self.assertEqual(result, [list(range(i, i + count)) for i in (3, 4)])
                if reject:
                    self.assertEqual(info["accepted"], 0)
                elif count > 3:
                    self.assertGreater(info["accepted"], 0)

    @patch.object(greedy.core, "from_list", side_effect=lambda x, dtype: x)
    def test_private_padding_and_page_boundary(self, _):
        calls = []
        engine = Engine()
        original = engine.forward_raw

        def checked(tokens, **kw):
            slots = kw["slot_mapping"]
            self.assertEqual(len(slots), len(set(slots)))
            self.assertTrue(all(0 <= slot < 16 for slot in slots))
            tables = kw["block_tables"]
            for i, pos in enumerate(kw["past_kv_lengths"]):
                row = kw["input_offsets"][i]
                self.assertEqual(slots[row], tables[i][pos // 4] * 4 + pos % 4)
            calls.append(kw)
            return original(tokens, **kw)

        engine.forward_raw = checked
        out, stats = greedy.generate(
            engine, [[1, 2, 3]], 4, page=4, capacity=4, graph_sizes=(4,)
        )
        self.assertEqual(out, [[4, 5, 6, 7]])
        self.assertEqual(calls[1]["slot_mapping"], [3, 4, 8, 12])
        self.assertEqual(stats["steps"], len(calls) - 1)

    def test_lookup_longest_and_latest(self):
        history = greedy._History()
        seq = [1, 2, 3, 4, 2, 8, 1, 2]
        self.assertEqual(history.predict(seq), 3)
        seq.extend([7, 1, 2])
        self.assertEqual(history.predict(seq), 7)
        self.assertEqual(greedy._History().predict([5]), 5)

    @patch.object(greedy.core, "from_list", side_effect=lambda x, dtype: x)
    def test_lookup_verification_without_draft_model(self, _):
        class Repeating:
            def forward_raw(self, tokens, **kw):
                # Each request has a different cycle. Force some misses.
                lengths = kw["total_kv_lengths"]
                result = []
                for i, end in enumerate(lengths):
                    request = kw["block_tables"][i][0] // 6
                    result.append((end + request) % (request + 3))
                return dict(output_ids=Values(result), execution_report=None)

        out, stats = greedy.generate(
            Repeating(),
            [[1, 2], [4, 5, 6]],
            19,
            page=4,
            capacity=16,
            graph_sizes=(1, 2, 4),
            mode="lookup",
        )
        self.assertEqual(
            out, [[(j + 2) % 3 for j in range(19)], [(j + 4) % 4 for j in range(19)]]
        )
        self.assertGreater(stats["accepted"], 0)
        self.assertLess(stats["accepted"], stats["attempts"])
        self.assertLess(stats["steps"], 18)

    @patch.object(greedy.core, "from_list", side_effect=lambda x, dtype: x)
    def test_auto_budget(self, _):
        for count, proposal in [(16, "target"), (2048, "lookup")]:
            out, stats = greedy.generate(Engine(), [[1, 2]], count, mode="auto")
            self.assertEqual(out[0], list(range(3, count + 3)))
            self.assertEqual(stats["proposal"], proposal)
            self.assertEqual(
                stats["attempts"], count - 2 if proposal == "lookup" else 0
            )

    @patch.object(greedy.core, "from_list", side_effect=lambda x, dtype: x)
    def test_padding_reads_complete_pages_and_writes_privately(self, _):
        engine = Engine()
        original = engine.forward_raw
        calls = []

        def checked(tokens, **kw):
            calls.append(kw)
            return original(tokens, **kw)

        engine.forward_raw = checked
        greedy.generate(
            engine, [list(range(10))], 3, page=4, capacity=6, graph_sizes=(4,)
        )
        self.assertEqual(calls[1]["block_tables"][2:], [[0, 1, 4], [0, 1, 5]])
        self.assertEqual(calls[1]["slot_mapping"], [10, 11, 16, 20])
        self.assertEqual(calls[1]["past_kv_lengths"], [10, 11, 8, 8])

    @patch.object(greedy.core, "from_list", side_effect=lambda x, dtype: x)
    def test_hybrid_commits_only_verified_slots(self, _):
        class Cycle:
            def __init__(self, period):
                self.period = period
                self.widths = set()

            def forward_raw(self, tokens, **kw):
                lengths = kw["total_kv_lengths"]
                target = [i % self.period for i in lengths]
                # The draft is occasionally wrong. A constant cycle is broken
                # by the target at fixed intervals to reject history guesses.
                target = [t + 11 if i % 23 == 0 else t for t, i in zip(target, lengths)]
                draft = [(i + 1) % self.period if i % 13 != 0 else 17 for i in lengths]
                if len(lengths) > 1:
                    self.widths.add(len(lengths))
                    pos = lengths[0] - 1
                    if len(lengths) == 4:
                        self_test.assertNotIn(pos % 128, (125, 126))
                return dict(
                    output_ids=Values(target),
                    hidden_states=Values(draft),
                    execution_report=None,
                )

        self_test = self
        for period in (1, 3, 8):
            engine = Cycle(period)
            result, info = greedy.generate(engine, [[1, 2, 3]], 299, mode="hybrid")
            self.assertIn(4, engine.widths)
            self.assertTrue(info["accepted"] < info["attempts"])
            self.assertEqual(
                result[0], [i % period + 11 * (i % 23 == 0) for i in range(3, 302)]
            )

    @patch.dict("os.environ", {"INFINILM_DSV4_SINGLE_DRAFT": "1"})
    def test_single_draft_rejects_wider_groups_before_engine_call(self):
        for mode in ("hybrid", "recurrent"):
            with self.assertRaisesRegex(ValueError, "at most one proposal"):
                greedy.generate(None, [[1, 2]], 16, mode=mode)

    @patch.dict("os.environ", {"INFINILM_DSV4_SINGLE_DRAFT": "1"})
    @patch.object(greedy.core, "from_list", side_effect=lambda x, dtype: x)
    def test_single_draft_pairs_do_not_straddle_tasks(self, _):
        engine = Engine()
        original = engine.forward_raw
        seen = set()

        def checked(tokens, **kw):
            if len(tokens[0]) == len(kw["block_tables"]):
                # Requests own disjoint initial pages. Even after rejection or
                # padding, a pair sharing one history must remain aligned.
                groups = {}
                stride = ((2 + 19 + 3) // 4) * 4
                for row, slot in enumerate(kw["slot_mapping"]):
                    request = slot // stride
                    if request >= 3:  # private padding pages
                        continue
                    if request in groups:
                        self.assertEqual(groups[request] // 2, row // 2)
                        seen.add(request)
                    groups[request] = row
            return original(tokens, **kw)

        engine.forward_raw = checked
        result, _ = greedy.generate(
            engine, [[0, 1], [1, 2], [2, 3]], 19, page=4,
            graph_sizes=(1, 2, 4, 8), mode="mtp",
        )
        self.assertEqual(len(seen), 3)
        self.assertEqual(result, [list(range(i, i + 19)) for i in (2, 3, 4)])

    def test_capacity_error_before_engine_call(self):
        with self.assertRaises(ValueError):
            greedy.generate(None, [[1, 2], [3, 4]], 8, page=4, capacity=5)


if __name__ == "__main__":
    unittest.main()
