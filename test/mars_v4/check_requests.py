"""CPU-side request and streaming checks in the Mars runtime."""

import asyncio
import os
import unittest

from infinilm.llm import FinishReason, SamplingParams
from infinilm.llm.model_runner.mars_v4.serve import BatchEngine
from infinilm.llm.request import TokenOutput


class Requests(unittest.TestCase):
    def setUp(self):
        self.engine = BatchEngine(None, model_path=os.environ["M"], enable_graph=False)

    def make(self, prompt="Hello", **options):
        return self.engine.add_request(
            None, prompt, SamplingParams(**options), "test", {}
        )

    def test_lengths(self):
        self.assertEqual(
            self.make(" red" * 4096, max_tokens=4096).get_prompt_length(), 4096
        )
        with self.assertRaises(ValueError):
            self.make(" red" * 4096, max_tokens=4097)

    def test_greedy(self):
        with self.assertRaises(ValueError):
            self.make(top_k=5, temperature=0.6)

    def test_chat(self):
        req = self.engine.add_chat_request(
            [{"role": "user", "content": "你好"}],
            True,
            {},
            sampling_params=SamplingParams(),
            request_id="test",
            request_data={},
        )
        self.assertTrue(req.prompt.endswith("<｜Assistant｜></think>"))

    def test_closed_queue(self):
        from infinilm.llm.model_runner.mars_v4.serve import publish

        req = self.make()
        req.output_queue.close()
        publish(req, TokenOutput("test", 1, "", True, FinishReason.LENGTH))
        self.assertTrue(req.is_aborted())

    def test_stream(self):
        async def read():
            req = self.make()
            req.mark_finished(FinishReason.LENGTH)
            req.output_queue.sync_q.put(
                TokenOutput("test", 33, "ok", True, FinishReason.LENGTH)
            )
            return [
                token.token_text
                async for token in self.engine.stream_request(req, timeout=1)
            ]

        self.assertEqual(asyncio.run(read()), ["ok"])


if __name__ == "__main__":
    unittest.main()
