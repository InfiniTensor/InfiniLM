"""Check recurrent state routing at the paged Mamba processor boundary."""

import unittest
from types import SimpleNamespace
from unittest import mock

from infinilm import _core
from infinilm.llm.scheduler import SchedulerOutput
from infinilm.processors.basic_llm_processor import BasicLLMProcessor
from infinilm.processors.mamba_processor import MambaProcessor


class TestMambaProcessor(unittest.TestCase):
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
