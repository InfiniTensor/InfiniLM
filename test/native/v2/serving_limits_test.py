import asyncio
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
from infinilm.v2.server import inference_server as v2


class AdmissionTest(unittest.TestCase):
    def setUp(self):
        args = v2.parse_args(
            [
                "--model",
                "stub",
                "--skip-load",
                "--max-total-tokens",
                "512",
                "--request-timeout",
                "0.2",
                "--max-request-bytes",
                "256",
            ]
        )
        with (
            patch.object(v2, "NativeModelEngine") as factory,
            patch.object(v2, "AutoTokenizer"),
        ):
            engine = self.engine = factory.return_value
            engine.hf_config = {"vocab_size": 10, "max_position_embeddings": 1024}
            engine.max_running_requests = 1
            engine.hf_generation_config = {}
            self.server = v2.NativeServer(args)
        self.server.tokenize = lambda body: [1] * body.get("length", 3)
        self.client = TestClient(self.server.build_app())
        self.url = "/v1/chat/completions"

    def test_invalid_input_never_enters_native(self):
        for body in (
            [],
            {"messages": "abc"},
            {"extra_body": [1]},
            {"length": 0},
            {"length": 1000, "max_tokens": 50},
            {"length": 511, "max_tokens": 4},
            {"stream": "false"},
            {"top_k": 2**40},
        ):
            with self.subTest(body=body):
                self.assertEqual(self.client.post(self.url, json=body).status_code, 400)
        self.assertEqual(self.client.post(self.url, content=b"[").status_code, 400)
        self.assertEqual(
            self.client.post(self.url, content=b"x" * 257).status_code, 413
        )
        self.engine.submit.assert_not_called()
        self.assertFalse(self.server.request_queues)

    def test_timeout_aborts_native_once(self):
        self.assertEqual(self.client.post(self.url, json={}).status_code, 504)
        self.engine.abort.assert_called_once()
        self.assertFalse(self.server.request_queues)


class DispatcherTest(unittest.IsolatedAsyncioTestCase):
    async def test_slow_consumer_does_not_stop_peer_or_poller(self):
        s = object.__new__(v2.NativeServer)
        slow, peer = asyncio.Queue(1), asyncio.Queue(1)
        s.request_queues = {"slow": slow, "peer": peer}
        s.engine = Mock()
        s.execution_failed = False
        slow.put_nowait({})
        event = {"request_id": "peer", "finished": True}
        s.engine.poll.side_effect = [[{"request_id": "slow"}, event], []]
        poller = asyncio.create_task(s.poll_events())
        try:
            self.assertEqual(await asyncio.wait_for(peer.get(), 1), event)
            self.assertEqual(slow.get_nowait().status_code, 503)
            s.engine.abort.assert_called_once_with("slow")
            self.assertFalse(s.execution_failed)
        finally:
            poller.cancel()
            await asyncio.gather(poller, return_exceptions=True)


if __name__ == "__main__":
    unittest.main()
