"""Check recurrent state routing at the paged Mamba processor boundary."""

import unittest
from types import SimpleNamespace
from unittest import mock

from infinilm import _core
from infinilm.llm.scheduler import SchedulerOutput
from infinilm.processors.basic_llm_processor import BasicLLMProcessor
from infinilm.processors.mamba_processor import MambaProcessor


class TestMambaProcessor(unittest.TestCase):
    def test_static_prefix_policy(self):
        from infinilm.llm.llm import LLMEngine

        config = SimpleNamespace(
            model_path="fixture",
            device="cpu",
            pipeline_parallel_size=1,
            draft_model_path=None,
            cache_type="static",
            chunked_prefill_size=0,
            max_cache_len=128,
            static_cache_capacity=1,
            enable_prefix_caching=True,
            enable_graph=False,
        )
        for model_type, expected in (("mamba", False), ("llama", True)):
            with (
                self.subTest(model_type=model_type),
                mock.patch(
                    "infinilm.llm.llm.read_hf_config",
                    return_value={"model_type": model_type},
                ),
                mock.patch("infinilm.llm.llm.ModelRunner"),
            ):
                engine = LLMEngine(config)
                try:
                    self.assertEqual(engine.scheduler.enable_prefix_caching, expected)
                    self.assertTrue(config.enable_prefix_caching)
                finally:
                    engine.close()

    def test_static_prefix_disabled_warning(self):
        from infinilm.llm.llm import LLMEngine

        config = SimpleNamespace(
            model_path="fixture",
            device="cpu",
            pipeline_parallel_size=1,
            draft_model_path=None,
            cache_type="static",
            chunked_prefill_size=0,
            max_cache_len=128,
            static_cache_capacity=1,
            enable_prefix_caching=True,
            enable_graph=False,
        )
        cases = (("mamba", True), ("llama", False))
        for model_type, should_warn in cases:
            with (
                self.subTest(model_type=model_type),
                mock.patch(
                    "infinilm.llm.llm.read_hf_config",
                    return_value={"model_type": model_type},
                ),
                mock.patch("infinilm.llm.llm.ModelRunner"),
                mock.patch("infinilm.llm.llm.logger") as engine_logger,
            ):
                engine = LLMEngine(config)
                try:
                    warned = any(
                        "Prefix caching is disabled" in str(call)
                        for call in engine_logger.warning.call_args_list
                    )
                    self.assertEqual(warned, should_warn)
                finally:
                    engine.close()

    def test_paged_state_reuse(self):
        processor = MambaProcessor.__new__(MambaProcessor)
        requests = [
            SimpleNamespace(mamba_cache_index=3, num_local_cached_tokens=0),
            SimpleNamespace(mamba_cache_index=1, num_local_cached_tokens=7),
        ]
        with (
            mock.patch.object(
                BasicLLMProcessor,
                "_build_model_input_from_batch_scheduler_output",
                side_effect=lambda *args: {},
            ),
            mock.patch.object(_core, "from_list", side_effect=lambda xs, dtype: xs),
        ):
            for prefill, initial in [(True, [0, 1]), (False, [3, 1])]:
                inputs = processor.build_model_inputs(
                    SchedulerOutput(requests, is_prefill=prefill)
                )
                self.assertEqual(inputs["mamba_init_state_indices"], initial)
                self.assertEqual(inputs["mamba_final_state_indices"], [3, 1])
