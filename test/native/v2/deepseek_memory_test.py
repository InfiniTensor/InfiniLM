"""Synthetic post-load device budgets; no weights or device runtime required."""

import unittest
from types import SimpleNamespace

from infinilm.v2.server.deepseek_memory import plan_memory

GIB = 1 << 30


class DeepSeekMemoryTest(unittest.TestCase):
    def setUp(self):
        self.config = dict(
            num_hidden_layers=40,
            head_dim=512,
            index_head_dim=128,
            sliding_window=128,
            kv_source_layer_ids=[2, 8, 14, 20],
            compress_ratios=[0] * 2 + [2] * 18 + [1] * 20,
            index_topk=512,
            hidden_size=5120,
            num_experts_per_tok=6,
            moe_intermediate_size=2304,
            hc_mult=4,
            num_attention_heads=64,
            index_n_heads=32,
            candidate_topk_blocks=2048,
            vocab_size=129280,
        )
        self.args = SimpleNamespace(
            max_batch_size=32,
            tp=8,
            max_num_batched_tokens=512,
            chunked_prefill_size=512,
            num_blocks=16384,
            block_size=64,
            context_length=1 << 20,
            explicit_kv=False,
            explicit_context=False,
            deepseek_num_layers=None,
            mem_fraction_static=None,
        )

    def plan(self, free, vendor=True):
        return plan_memory(
            self.config, self.args, [(24 * GIB, 64 * GIB), (free, 64 * GIB)], vendor
        )

    def test_shared_pages_and_rank_minimum(self):
        rank, budget, plan = self.plan(20 * GIB)
        self.assertEqual(rank, 1)
        self.assertEqual(
            (plan.pages, plan.context, plan.cells), (16384, 1 << 20, 1 << 22)
        )
        self.assertEqual(plan.scores, GIB)
        self.assertLess(plan.kv, 2 * GIB)
        self.assertLessEqual(plan.required, budget)
        self.assertGreater(plan.vendor, plan.scores)
        native = self.plan(20 * GIB, False)[2]
        self.assertEqual((native.cells, native.vendor, native.scores), (0, 0, GIB // 8))

    def test_fused_mhc_weights_are_not_free_workspace(self):
        devices = [(24 * GIB, 64 * GIB)]
        for sparse in (False, True):
            base = plan_memory(self.config, self.args, devices, sparse)[2]
            fused = plan_memory(
                self.config, self.args, devices, sparse, fused_mhc=True
            )[2]
            self.assertEqual(base.cells, fused.cells)
            self.assertEqual(base.scores, fused.scores)
            self.assertEqual(fused.required - base.required, 40 * 4 * (2 << 20))

    def test_tight_budget_preserves_context_before_width(self):
        wide = self.plan(20 * GIB)[2]
        free = wide.required + 64 * GIB // 20 - 1
        _, budget, narrow = self.plan(free)
        self.assertEqual(narrow.pages, wide.pages)
        self.assertLess(narrow.cells, wide.cells)
        self.assertGreaterEqual(narrow.cells, narrow.context)
        self.assertLessEqual(narrow.required, budget)

    def test_cap_or_refuse(self):
        _, budget, plan = self.plan(8 * GIB)
        self.assertLess(plan.context, self.args.context_length)
        self.assertEqual(plan.context, plan.pages * 64)
        self.assertLessEqual(plan.required, budget)
        for field in ("explicit_context", "explicit_kv"):
            setattr(self.args, field, True)
            with self.assertRaisesRegex(ValueError, "safe pages="):
                self.plan(8 * GIB)
            setattr(self.args, field, False)
        with self.assertRaises(ValueError):
            self.plan(GIB)

    def test_static_ceiling_and_unchunked(self):
        self.args.mem_fraction_static = 0.70
        small = self.plan(20 * GIB)[2]
        self.assertLess(small.pages, self.args.num_blocks)
        self.args.mem_fraction_static = None
        self.args.chunked_prefill_size = 0
        unchunked = self.plan(20 * GIB)[2]
        self.assertLess(unchunked.context, self.args.context_length)
        self.assertGreater(unchunked.scratch, small.scratch)
