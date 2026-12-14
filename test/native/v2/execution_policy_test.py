"""Unsupported V2 requests must fail before constructing rank workers."""

import json
import os
import unittest
from unittest.mock import patch

from infinilm import _core
from infinilm.cache import PagedKVCacheConfig
from infinilm.distributed import DistConfig
from infinilm.v2 import _native_v2


class ExecutionPolicyTest(unittest.TestCase):
    def construct(
        self,
        model,
        tp=1,
        graph=False,
        device="cuda",
        page_size=256,
        attention="flash-attn",
    ):
        return _native_v2.NativeServingEngine(
            json.dumps(
                {
                    "model_type": model,
                    "position_id_axes": 1,
                    "hidden_size": 16,
                    "head_dim": 8,
                    "num_experts": 2,
                    "num_experts_per_tok": 1,
                    "moe_intermediate_size": 32,
                    "norm_topk_prob": True,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 1,
                    "vocab_size": 32,
                    "num_hidden_layers": 1,
                    "intermediate_size": 32,
                    "max_position_embeddings": 128,
                    "dtype": "bfloat16",
                    "rms_norm_eps": 1e-6,
                    "rope_theta": 10000,
                }
            ),
            DistConfig(tp)._underlying,
            _core.device(device, 0)._underlying.type,
            PagedKVCacheConfig(1, page_size),
            graph,
            attention,
        )

    def test_moe_requires_tickets_and_a_graph_capable_provider(self):
        with self.assertRaisesRegex(ValueError, "Hygon MoE provider"):
            self.construct("qwen3_moe", graph=True)
        with patch.dict(os.environ, INFINILM_V2_DISABLE_TICKETS="1"):
            with self.assertRaisesRegex(ValueError, "requires execution tickets"):
                self.construct("qwen3_moe")

    def test_no_unvalidated_model_even_in_reference_mode(self):
        for value in ("0", "1"):
            with (
                self.subTest(value=value),
                patch.dict(os.environ, INFINILM_V2_DISABLE_TICKETS=value),
            ):
                with self.assertRaisesRegex(
                    ValueError, "no optimized execution path for model_type=mistral"
                ):
                    self.construct("mistral")

    def test_moe_rejects_indivisible_tp_before_allocating_weights(self):
        with self.assertRaisesRegex(ValueError, "cannot partition"):
            self.construct("qwen3_moe", tp=3)

    def test_no_silent_synchronous_mode(self):
        with self.assertRaisesRegex(ValueError, "TP=1"):
            self.construct("llama", tp=2)

    def test_hygon_paged_decode_rejects_non_native_pages(self):
        for backend in ("flash-attn", "paged-attn"):
            with (
                self.subTest(backend=backend),
                self.assertRaisesRegex(ValueError, "page size of 64"),
            ):
                self.construct(
                    "qwen3", device="hygon", page_size=256, attention=backend
                )

    def test_graph_requires_tickets(self):
        with patch.dict(os.environ, INFINILM_V2_DISABLE_TICKETS="1"):
            for model, tp in (("llama", 1), ("qwen2", 2), ("qwen2", 8)):
                with self.subTest(model=model, tp=tp):
                    with self.assertRaisesRegex(ValueError, "execution tickets"):
                        self.construct(model, tp=tp, graph=True)


if __name__ == "__main__":
    unittest.main()
