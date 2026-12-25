"""Exercise Gemma 4 chat request preparation without model weights or a device."""

import sys
from importlib import import_module
from pathlib import Path
from threading import Lock
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

SOURCE = Path(__file__).resolve().parents[3] / "python/infinilm"


@pytest.fixture
def chat_modules():
    # Skip package initializers and imports that pull in the native runtime.
    modules = {
        name: ModuleType(name)
        for name in (
            "infinilm",
            "infinilm.llm",
            "infinilm.config",
            "infinilm.server",
            "infinilm.processors",
            "infinilm.multimodal",
        )
    }
    for name, package in modules.items():
        package.__path__ = [str(SOURCE.joinpath(*name.split(".")[1:]))]
    for suffix, symbols in {
        "_core": "",
        "base_config": "BaseConfig",
        "config.engine_config": "EngineConfig",
        "config.kv_transfer": "KVTransferConfig",
        "infer_engine": "model_uses_mamba_cache read_hf_config",
        "kv_connector": "KVConnectorFactory KVConnectorRole",
        "llm.model_runner.model_runner": "ModelRunner",
        "llm.scheduler": "Scheduler SchedulerOutput",
        "llm.static_scheduler": "StaticScheduler StaticSchedulerOutput",
        "moe_config": "configure_moe_ep_backend",
    }.items():
        name = f"infinilm.{suffix}"
        modules[name] = ModuleType(name)
        for symbol in symbols.split():
            setattr(modules[name], symbol, object)

    with patch.dict(sys.modules, modules):
        for name in tuple(sys.modules):
            if name.startswith("infinilm.") and name not in modules:
                del sys.modules[name]
        llm = import_module("infinilm.llm.llm")
        modules["infinilm.config"].KVTransferConfig = llm.KVTransferConfig
        for name in ("AsyncLLMEngine", "FinishReason", "SamplingParams"):
            setattr(modules["infinilm.llm"], name, getattr(llm, name))
        server = import_module("infinilm.server.inference_server")
        processor = import_module("infinilm.processors.gemma4_processor")
        yield llm, server.InferenceServer, processor.Gemma4Processor


@pytest.fixture
def audio_chat(chat_modules, tmp_path):
    llm, _, processor_class = chat_modules
    path = str(tmp_path / "clip.wav")
    parts = [{"type": "text", "text": "Transcribe."}]
    messages = [
        {
            "role": "user",
            "content": [*parts, {"type": "audio_url", "audio_url": {"url": path}}],
        }
    ]

    def apply_template(conversation, *, tokenize, **kwargs):
        assert conversation == [
            {"role": "user", "content": [*parts, {"type": "audio", "path": path}]}
        ]
        if not tokenize:
            return "rendered prompt"
        return {
            "input_ids": np.array([[1, 42, 2]]),
            "input_features": [np.zeros((4, 128))],
            "input_features_mask": [[True] * 4],
        }

    processor = processor_class.__new__(processor_class)
    processor.has_audio = True
    processor.audio_token_id = 42
    processor.image_token_id = None
    processor.hf_processor = SimpleNamespace(apply_chat_template=apply_template)
    core = llm.LLMEngine.__new__(llm.LLMEngine)
    core.processor = processor
    core.eos_token_ids = [99]
    return core, messages, path


def assert_audio_and_greedy(req, path):
    assert req.has_multimodal_inputs
    assert req.mm_token_index_mappings == [{"start_index": 1, "identifier": path}]
    assert req.processed_inputs["audio_features"][0].shape == (4, 128)
    assert req.sampling_params.temperature == 0.0
    assert req.sampling_params.top_k == 32
    assert req.next_sampling_random_value() == 0.0


def test_llm_chat_forwards_audio_url_with_zero_temperature(chat_modules, audio_chat):
    llm, _, _ = chat_modules
    core, messages, path = audio_chat
    model = llm.LLM.__new__(llm.LLM)
    model.engine = core
    model.config = SimpleNamespace()
    core.add_request = Mock()

    def step():
        req = core.add_request.call_args.args[0]
        assert_audio_and_greedy(req, path)
        req.mark_finished(llm.FinishReason.LENGTH)

    core.step = step
    (output,) = model.chat(
        messages, llm.SamplingParams(temperature=0.0, top_k=32), use_tqdm=False
    )
    assert output.prompt_token_ids == [1, 42, 2]


@pytest.mark.parametrize(
    ("extra", "completion_tokens", "reason"),
    [
        ({}, 1, "stop"),
        ({"ignore_eos": True}, 128, "length"),  # OpenAI SDK merges extra_body.
        ({"extra_body": {"ignore_eos": True}}, 128, "length"),
        ({"ignore_eos": False, "extra_body": {"ignore_eos": True}}, 1, "stop"),
        ({"extra_body": {"ignore_eos": "true"}}, 0, None),
    ],
)
def test_http_benchmark_audio_chat(
    chat_modules, audio_chat, extra, completion_tokens, reason
):
    llm, server_class, _ = chat_modules
    core, messages, path = audio_chat
    engine = llm.AsyncLLMEngine.__new__(llm.AsyncLLMEngine)
    engine.engine = core
    engine.config = SimpleNamespace()
    engine._stop_lock = Lock()
    engine._running = engine._healthy = True
    engine._stopped = engine._stop_requested = False
    engine._step_thread = object()
    engine._submit_request = Mock()

    async def stream_request(req, **kwargs):
        assert_audio_and_greedy(req, path)
        assert req.sampling_params.max_tokens == 128
        for token in [99] + [3] * 127:
            req.append_generated_token_id(token)
            if core._check_request_finished(req, token):
                req.mark_finished(req.finish_reason)
                yield SimpleNamespace(
                    token_text="done", finish_reason=req.finish_reason, finished=True
                )
                return

    engine.stream_request = stream_request
    server = server_class("/models/gemma-4-E2B-it", top_k=32)
    server.engine = engine
    client = TestClient(server._create_app())
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "google/gemma-4-E2B-it",
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 128,
            **extra,
        },
    )
    if reason is None:
        assert response.status_code == 400
        assert "ignore_eos" in response.json()["error"]["message"]
        engine._submit_request.assert_not_called()
    else:
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["choices"][0]["finish_reason"] == reason
        assert result["usage"]["completion_tokens"] == completion_tokens
