"""Incremental decoding with a cached fast tokenizer."""

import unittest
from unittest.mock import Mock

from infinilm._v4_profile import PROFILE
from infinilm.llm.llm import LLMEngine
from infinilm.llm.request import FinishReason, InferenceRequest, SamplingParams


@unittest.skipIf(PROFILE in ("channel_int8", "dynamic_offset"), "different output path")
class RequestDecodeTest(unittest.TestCase):
    def setUp(self):
        engine = LLMEngine.__new__(LLMEngine)
        engine.scheduler = Mock()
        engine.tokenizer = Mock()
        engine._cache_token_text = True
        engine._async_abort_owner = False
        engine.eos_token_ids = [9]
        self.engine = engine
        self.req = InferenceRequest(
            request_id="decode",
            prompt_token_ids=[1],
            sampling_params=SamplingParams(max_tokens=8),
        )

    def test_held_bytes_are_decoded_together_even_on_a_cache_hit(self):
        q = self.req.output_queue.sync_q
        pieces = {(2,): "\ufffd", (3,): "a", (2, 3): "好"}
        self.engine.tokenizer.decode.side_effect = lambda ids: pieces[tuple(ids)]
        for token in [3, 2, 3, 2, 3]:
            self.engine._update_requests([self.req], [token])
        self.assertEqual(self.req.generated_text, "a好好")
        self.assertEqual(self.req._token_decode_offset, 5)
        self.assertEqual(
            [q.get_nowait().token_text for _ in range(5)],
            ["a", "", "好", "", "好"],
        )
        self.assertEqual(self.engine.tokenizer.decode.call_count, 4)

    def test_decoder_change_invalidates_cached_piece(self):
        self.engine.tokenizer.decode.return_value = "one"
        self.engine._update_requests([self.req], [3])
        self.engine.tokenizer = Mock()
        self.engine.tokenizer.decode.return_value = "two"
        self.engine._update_requests([self.req], [3])
        self.assertEqual(self.req.generated_text, "onetwo")

    def test_eos_does_not_append_text(self):
        self.engine.tokenizer.decode.return_value = "x"
        self.engine._update_requests([self.req], [3])
        self.engine._update_requests([self.req], [9])
        self.assertEqual(self.req.generated_text, "x")
        self.assertTrue(self.req.is_finished())
        self.assertEqual(self.req.finish_reason, FinishReason.EOS_TOKEN)
