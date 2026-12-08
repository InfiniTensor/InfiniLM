import asyncio
import json
import os
import random
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from infinilm.v2.server import inference_server
from infinilm.v2.server.detokenizer import DecoderFactory
from tokenizers import Tokenizer, decoders, models
from transformers import AutoTokenizer, PreTrainedTokenizerFast


def tiny_tokenizer(fallback):
    vocab = [
        "<end>",
        "a",
        "b",
        "\u2581",
        "\u2581word",
        "\ufffd",
        "\u0120",
        "\u00c3",
        "\u00a9",
    ]
    vocab += [f"<0x{i:02X}>" for i in range(256)]
    backend = Tokenizer(models.WordLevel(dict(zip(vocab, range(len(vocab))))))
    backend.decoder = (
        decoders.Sequence(
            [
                decoders.Replace("\u2581", " "),
                decoders.ByteFallback(),
                decoders.Fuse(),
                decoders.Strip(" ", 1, 0),
            ]
        )
        if fallback
        else decoders.ByteLevel()
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, eos_token="<end>", clean_up_tokenization_spaces=False
    )


class DetokenizerTest(unittest.TestCase):
    def parity(self, factory, ids):
        session = factory.start()
        expected = factory.tokenizer.decode(ids, skip_special_tokens=True)
        rolling = ""
        for token in ids:
            rolling += session.step(token)
            self.assertTrue(expected.startswith(rolling), (ids, rolling, expected))
        self.assertEqual(rolling + session.finish(), expected)
        self.assertEqual(session.ids, ids)

    def test_cutoffs_and_byte_runs(self):
        for fallback in [True, False]:
            t = tiny_tokenizer(fallback)
            f = DecoderFactory(t)
            for tokens in [
                ["<end>", "\u2581", "\u2581word", "<end>"],
                ["<0x61>", "<end>", "<0xFF>", "\u2581word"],
                ["<0xF0>", "<0x9F>", "<0x99>", "<0x82>", "b"],
                ["<0x20>", "b", "\u2581word", "\ufffd"],
                ["\u00c3", "\u00a9", "\u0120", "\u00c3", "a"],
            ]:
                ids = t.convert_tokens_to_ids(tokens)
                for end in range(len(ids) + 1):
                    self.parity(f, ids[:end])

    def test_interleaved_requests_and_abandon(self):
        t = tiny_tokenizer(True)
        f = DecoderFactory(t)
        cancelled, peer = f.start(), f.start()
        self.assertEqual(cancelled.step(t.convert_tokens_to_ids("<0xFF>")), "")
        del cancelled
        self.assertEqual(peer.step(t.convert_tokens_to_ids("a")), "a")
        self.assertEqual(peer.finish(), "")

    def test_cleanup_not_silently_ignored(self):
        t = tiny_tokenizer(False)
        t.clean_up_tokenization_spaces = True
        with self.assertRaisesRegex(ValueError, "cleanup"):
            DecoderFactory(t)

    def test_streaming_response_and_usage(self):
        t = tiny_tokenizer(True)
        args = inference_server.parse_args(
            ["--model-path", "/unused", "--load-format", "dummy"]
        )
        with (
            patch.object(inference_server, "NativeModelEngine") as factory,
            patch.object(
                inference_server.AutoTokenizer, "from_pretrained", return_value=t
            ),
        ):
            engine = factory.return_value
            engine.hf_config = {"vocab_size": len(t)}
            engine.max_running_requests = 2
            engine.hf_generation_config = {}
            server = inference_server.NativeServer(args)
            ids = t.convert_tokens_to_ids(["a", "<0xE4>", "<end>"])

            def complete(rid, *_):
                for i, token_id in enumerate(ids):
                    final = i == len(ids) - 1
                    server.request_queues[rid].put_nowait(
                        dict(
                            token_id=token_id,
                            finished=final,
                            finish_reason="length" if final else "",
                        )
                    )

            engine.submit.side_effect = complete
            client = TestClient(server.build_app())
            body = {"prompt": "a", "stream_options": {"include_usage": True}}
            url = "/v1/chat/completions"
            normal = client.post(url, json=body).json()
            response = client.post(url, json={**body, "stream": True})
            self.assertEqual(response.status_code, 200)
            messages = [
                line.removeprefix("data: ")
                for line in response.text.splitlines()
                if line
            ]
            self.assertEqual(messages.pop(), "[DONE]")
            chunks = list(map(json.loads, messages))
            usage = chunks.pop()["usage"]
            self.assertEqual(usage, normal["usage"])
            self.assertEqual(usage["completion_tokens"], len(ids))
            choices = [chunk["choices"][0] for chunk in chunks]
            self.assertEqual([c["finish_reason"] for c in choices], [None, "length"])
            self.assertEqual(
                "".join(c["delta"]["content"] for c in choices),
                normal["choices"][0]["message"]["content"],
            )
            self.assertFalse(server.request_queues)
            engine.abort.assert_not_called()

    @unittest.skipUnless(
        os.getenv("V2_TOKENIZER_PATHS"), "optional checkpoint tokenizers"
    )
    def test_deployed_tokenizers(self):
        rng = random.Random(302)
        for path in os.environ["V2_TOKENIZER_PATHS"].split(os.pathsep):
            t = AutoTokenizer.from_pretrained(path, local_files_only=True)
            f = DecoderFactory(t)
            for text in [
                " a   b",
                " I'm... fine!",
                "\u4f60\u597d\U0001f642",
                "\ufffd",
                "\n\t.",
            ]:
                ids = t.encode(text, add_special_tokens=False) + [t.eos_token_id]
                for end in range(len(ids) + 1):
                    self.parity(f, ids[:end])
            for _ in range(40):
                self.parity(f, rng.choices(range(t.vocab_size), k=64))


class DisconnectTest(unittest.IsolatedAsyncioTestCase):
    async def test_disconnect_does_not_abort_other_requests(self):
        server = object.__new__(inference_server.NativeServer)
        server.engine = Mock()
        server.execution_failed = False
        queue = asyncio.Queue()
        server.request_queues = {"cancel": queue, "peer": asyncio.Queue()}
        queue.put_nowait({"token_id": 1, "finished": False})
        events = server.generate_events("cancel", queue)
        self.assertEqual((await anext(events))["token_id"], 1)
        server.interrupt("cancel", 499, "Client disconnected")
        with self.assertRaises(inference_server.HTTPException) as error:
            await anext(events)
        self.assertEqual(error.exception.status_code, 499)
        self.assertEqual(list(server.request_queues), ["peer"])
        server.engine.abort.assert_called_once_with("cancel")


if __name__ == "__main__":
    unittest.main()
