"""Regression tests for streaming benchmark token counts."""

import importlib.util
import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/test_perf.py"
spec = importlib.util.spec_from_file_location("perf", SCRIPT)
perf = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules, {"openai": Mock()}):
    spec.loader.exec_module(perf)


async def stream(tokens):
    for content in ("a", "b", None):
        choice = SimpleNamespace(
            delta=SimpleNamespace(content=content),
            finish_reason="stop" if content is None else None,
        )
        yield SimpleNamespace(choices=[choice])
    if tokens is not None:
        yield SimpleNamespace(
            choices=[], usage=SimpleNamespace(completion_tokens=tokens)
        )


class TestPerfStream(unittest.IsolatedAsyncioTestCase):
    async def run_once(self, create, **kwargs):
        client = Mock()
        client.chat.completions.create = create
        with (
            patch.multiple(
                perf,
                AsyncOpenAI=Mock(return_value=client),
                NUM_REQUESTS=1,
                CONCURRENCY=1,
            ),
            redirect_stdout(io.StringIO()) as output,
        ):
            await perf.run_benchmark(**kwargs)
        return output.getvalue()

    async def test_trailing_usage_overrides_chunk_count(self):
        for tokens in (6, 0):
            with self.subTest(tokens=tokens):
                create = AsyncMock(return_value=stream(tokens))
                output = await self.run_once(create)
                self.assertEqual(
                    create.await_args.kwargs["stream_options"], {"include_usage": True}
                )
                self.assertRegex(output, rf"总输出token数\s*: {tokens}\b")
                if tokens == 0:
                    self.assertRegex(output, r"Avg time per token\s*: N/A")

    async def test_legacy_server(self):
        rejected = AsyncMock(side_effect=ValueError("unsupported stream_options"))
        with self.assertRaisesRegex(RuntimeError, "All .*failed.*--no-stream-options"):
            await self.run_once(rejected)
        rejected.assert_awaited_once()

        create = AsyncMock(return_value=stream(None))
        output = await self.run_once(create, request_usage=False)
        self.assertNotIn("stream_options", create.await_args.kwargs)
        self.assertRegex(output, r"总输出token数\s*: 2\b")


if __name__ == "__main__":
    unittest.main()
