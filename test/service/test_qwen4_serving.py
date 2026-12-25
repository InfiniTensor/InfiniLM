"""Opt-in regression against a running Qwen4 server (see docs/tool-calling.md)."""

import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest


def test_qwen4_variable_length_requests():
    base_url = os.getenv("INFINILM_QWEN4_BASE_URL")
    if not base_url:
        pytest.skip("Set INFINILM_QWEN4_BASE_URL to run the Qwen4 serving test.")
    import requests

    base_url = base_url.rstrip("/")
    models = requests.get(f"{base_url}/models", timeout=10)
    models.raise_for_status()
    model = models.json()["data"][0]["id"]

    # Include repeated lengths as well as uneven request boundaries.
    lengths = [1, 3, 3, 5, 8, 8, 2, 6, 7, 4, 9, 12, 12, 10, 11, 1]
    barrier = Barrier(len(lengths), timeout=30)

    def check(index):
        label = str(73182 + 137 * index)
        prompt = f"Record ID: {label}\nNotes: " + "sample " * lengths[index]
        prompt += "\nCopy the record ID exactly. Output only the five digits."
        barrier.wait()
        response = requests.post(
            f"{base_url}/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "chat_template_kwargs": {"enable_thinking": False},
                "temperature": 0,
                "max_tokens": 16,
            },
            timeout=120,
        )
        response.raise_for_status()
        result = response.json()
        choice = result["choices"][0]
        assert choice["finish_reason"] == "stop"
        assert choice["message"]["content"].strip() == label
        return result["usage"]["prompt_tokens"]

    with ThreadPoolExecutor(max_workers=len(lengths)) as pool:
        sizes = list(pool.map(check, range(len(lengths))))
    assert 1 < len(set(sizes)) < len(sizes)
