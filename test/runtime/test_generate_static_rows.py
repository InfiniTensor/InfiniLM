"""Low-level generation must provide explicit static-cache request rows."""
import unittest

from infinilm import _core as core
from infinilm.infer_engine import GenerationConfig, InferEngine


class RecordingStaticEngine:
    enable_paged_attn = False
    has_mamba_cache = False
    eos_token_id = []

    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return core.from_list([7] * kwargs['input_ids'].shape[0], dtype=core.int64)


class StaticGenerationRowsTest(unittest.TestCase):
    def check_batch(self, batch_size):
        engine = RecordingStaticEngine()
        inputs = core.from_list([[1, 2, 3]] * batch_size, dtype=core.int64)
        config = GenerationConfig(max_new_tokens=3, top_k=1, stop_on_eos=False)
        for _ in range(2):
            engine.calls.clear()
            outputs = InferEngine.generate(engine, inputs, config)
            self.assertEqual(len(outputs), 3)
            for step, call in enumerate(engine.calls):
                rows = call['block_tables']
                self.assertIsNotNone(rows)
                self.assertEqual(rows.dtype, core.int32)
                self.assertEqual(rows.to_numpy().tolist(), [[i] for i in range(batch_size)])
                self.assertEqual(call['past_kv_lengths'].to_numpy().tolist(), [0 if step == 0 else step + 2] * batch_size)
                self.assertEqual(call['total_kv_lengths'].to_numpy().tolist(), [step + 3] * batch_size)
                self.assertIsNone(call['slot_mapping'])

    def test_single_request_explicit_row_for_reserved_cache(self):
        self.check_batch(1)

    def test_full_batch_maps_distinct_rows_and_restarts(self):
        self.check_batch(2)


if __name__ == '__main__':
    unittest.main()
