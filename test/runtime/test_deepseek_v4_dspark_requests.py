"""CPU-side request and streaming checks in the Mars runtime."""

import asyncio
import os
import unittest

from infinilm.llm import FinishReason, SamplingParams
from infinilm.llm.request import TokenOutput


@unittest.skipUnless(os.environ.get("M"), "Set M to the DSpark checkpoint")
class Requests(unittest.TestCase):
    def setUp(self):
        from infinilm.llm.model_runner.mars_v4.serve import BatchEngine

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

    def test_completion_prompts(self):
        text = self.engine.add_request(
            None, "你好", SamplingParams(), "text", {}, prompt_token_ids=None
        )
        ids = self.engine.tokenizer.encode("你好", add_special_tokens=False).ids
        tokens = self.engine.add_request(
            None, None, SamplingParams(), "tokens", {}, prompt_token_ids=ids
        )
        self.assertEqual(list(text.prompt_token_ids), ids)
        self.assertEqual(list(tokens.prompt_token_ids), ids)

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

    def test_buffered_and_streaming_rows(self):
        from types import SimpleNamespace

        expected = "彩虹在雨后出现。"
        ids = self.engine.tokenizer.encode(expected, add_special_tokens=False).ids
        requests = [self.make(max_tokens=len(ids)) for _ in range(2)]
        requests[1].request_data["stream"] = True

        def steps(*args):
            yield [(0, ids[:1]), (1, ids[:1])]
            yield [(0, ids[1:] + [33]), (1, ids[1:] + [33])]

        self.engine.runner = SimpleNamespace(mtp=0, steps=steps)
        self.engine.generate(requests)
        for req in requests:
            outputs = []
            while not req.output_queue.sync_q.empty():
                outputs.append(req.output_queue.sync_q.get_nowait())
            self.assertEqual("".join(x.token_text for x in outputs), expected)
            self.assertEqual(list(req.generated_token_ids), ids)
            self.assertEqual(sum(x.finished for x in outputs), 1)
            self.assertTrue(outputs[-1].finished)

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
