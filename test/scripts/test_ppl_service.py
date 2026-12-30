"""Unit tests for the service-side perplexity script."""

import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/test_ppl_service.py"
spec = importlib.util.spec_from_file_location("test_ppl_service", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class FakeResponse:
    ok = True
    status_code = 200
    text = ""

    def __init__(self, payload):
        self.payload = payload

    def json(self):
        return self.payload


class TestPPLService(unittest.TestCase):
    def test_fm9g_preserves_serialized_tokenizer(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "tokenizer.json").write_text("{}", encoding="utf-8")
            (root / "tokenizer_config.json").write_text(
                '{"tokenizer_class": "LlamaTokenizerFast"}', encoding="utf-8"
            )
            (root / "config.json").write_text(
                '{"model_type": "qwen2"}', encoding="utf-8"
            )
            with (
                patch("transformers.PreTrainedTokenizerFast.from_pretrained") as fast,
                patch.object(module.AutoTokenizer, "from_pretrained") as auto,
            ):
                self.assertIs(module._load_tokenizer(folder), fast.return_value)
                fast.assert_called_once_with(folder, local_files_only=True)
                auto.assert_not_called()
                (root / "config.json").write_text(
                    '{"model_type": "llama"}', encoding="utf-8"
                )
                self.assertIs(module._load_tokenizer(folder), auto.return_value)
                auto.assert_called_once_with(folder)

    def test_load_text_uses_namespaced_wikitext(self):
        fake_datasets = types.ModuleType("datasets")
        fake_datasets.load_dataset = Mock(return_value=[{"text": "hello"}])
        args = SimpleNamespace(text_file=None, split="test")
        with patch.dict(sys.modules, {"datasets": fake_datasets}):
            text = module._load_text(args)
        self.assertEqual(text, "hello")
        fake_datasets.load_dataset.assert_called_once_with(
            "Salesforce/wikitext", "wikitext-2-raw-v1", split="test"
        )

    def test_request_nll_uses_completions_and_prompt_logprobs(self):
        session = Mock()
        session.post.return_value = FakeResponse(
            {
                "choices": [
                    {
                        "logprobs": {
                            "token_logprobs": [None, -0.1, -0.2, -0.3, -0.4, -99.0]
                        }
                    }
                ],
                "usage": {"prompt_tokens": 5},
            }
        )
        nll, count = module._request_nll(
            session,
            "http://service",
            {"Authorization": "Bearer token"},
            "model",
            "prompt",
            max_tokens=1,
            temperature=1.0,
            timeout=1,
        )
        self.assertEqual(nll, 1.0)
        self.assertEqual(count, 4)
        session.post.assert_called_once_with(
            "http://service",
            headers={"Authorization": "Bearer token"},
            json={
                "model": "model",
                "prompt": "prompt",
                "max_tokens": 1,
                "temperature": 1.0,
                "echo": True,
                "logprobs": 0,
            },
            timeout=1,
        )

    def test_request_nll_rejects_missing_logprobs(self):
        session = Mock()
        session.post.return_value = FakeResponse({"choices": [{"logprobs": {}}]})
        with self.assertRaisesRegex(
            RuntimeError, "service did not return token_logprobs"
        ):
            module._request_nll(
                session,
                "http://service",
                {},
                "model",
                "prompt",
                max_tokens=1,
                temperature=1.0,
                timeout=1,
            )

    def test_rejects_missing_nonfinite_or_retokenized_scores(self):
        session = Mock()
        for scores in ([None, None, -0.2], [None, float("nan"), -0.3], [None, -0.2]):
            session.post.return_value = FakeResponse(
                {
                    "choices": [{"logprobs": {"token_logprobs": scores}}],
                    "usage": {"prompt_tokens": len(scores)},
                }
            )
            with self.assertRaises(RuntimeError):
                module._request_nll(session, "url", {}, "model", [1, 2, 3], 1, 1.0, 1)


if __name__ == "__main__":
    unittest.main()
