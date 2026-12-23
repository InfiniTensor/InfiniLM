"""CPU scheduling tests only. No model execution or timing."""

import asyncio
import os
import unittest
from unittest.mock import patch


@unittest.skipUnless(os.environ.get("M"), "Set M to the DSpark checkpoint")
class Requests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from infinilm import configure_checkpoint

        configure_checkpoint(os.environ["M"])
        from infinilm.llm import AsyncLLMEngine
        from infinilm.llm.model_runner.mars_v4 import native

        with patch.object(native, "NativeRunner") as mocked:
            model = mocked.return_value
            model.hf_config = native.weights.validate(os.environ["M"])
            model.model_type = "deepseek_v4"
            model.eos_token_id = 1
            model.forward.side_effect = self.scheduler_rows
            self.engine = AsyncLLMEngine(
                os.environ["M"],
                device="mars",
                tensor_parallel_size=8,
                temperature=0,
                enable_prefix_caching=False,
            )
        self.engine.start()
        self.addCleanup(self.engine.stop)

    def scheduler_rows(self, batch, graph):
        rows = batch.scheduled_requests
        self.assertEqual(len({r.get_prompt_length() for r in rows}), 1)
        return [
            [r.prompt_token_ids[-1]]
            * min(r.get_max_tokens() - r.get_num_generated_tokens(), 4)
            for r in rows
        ]

    def make(self, prompt, limit):
        from infinilm.llm import SamplingParams

        return self.engine.add_request(
            None,
            prompt=prompt,
            sampling_params=SamplingParams(max_tokens=limit, temperature=0),
        )

    async def test_incremental_bytes(self):
        import random
        from types import SimpleNamespace

        processor = self.engine.engine.processor
        tokenizer = processor.tokenizer.backend_tokenizer
        rng = random.Random(123)
        vocab = list(processor.pieces)
        for ids in (
            rng.choices(vocab, k=16384),
            list(range(256)),
            tokenizer.encode("防止汉字和🧭跨步被错误替换。").ids,
        ):
            request = SimpleNamespace()
            text = "".join(processor.decode_piece(request, i) for i in ids)
            text += request._text_decoder.decode(b"", final=True)
            self.assertEqual(text, tokenizer.decode(ids, skip_special_tokens=True))

    async def test_lengths(self):
        with self.assertRaises(ValueError):
            self.make(" red" * 4096, 4097)
        self.assertEqual(len(self.engine.engine.tokenize(" red" * 4096)), 4096)

    async def test_stream(self):
        async def collect(req):
            outputs = [o async for o in self.engine.stream_request(req, timeout=5)]
            self.assertEqual(len(outputs), req.get_max_tokens())
            self.assertTrue(outputs[-1].finished)
            self.assertTrue(
                all(o.token_id == req.prompt_token_ids[-1] for o in outputs)
            )

        await asyncio.gather(
            *(
                collect(self.make(prompt, n))
                for prompt, n in (
                    (" red", 263),
                    (" blue", 9),
                    (" green green", 7),
                    (" red red", 12),
                )
            )
        )
        # The scheduler can park requests past its first admission window.
        await asyncio.gather(*(collect(self.make(" blue", 9)) for _ in range(16)))
        await collect(self.make(" red" * 1024, 33))
        self.assertTrue(self.engine.is_healthy())


if __name__ == "__main__":
    unittest.main()
