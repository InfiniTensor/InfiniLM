import os
from contextlib import closing

import pytest

from .common import DEFAULT_MODEL_ENVS, resolve_model_dir

_MAX_TOKENS = 16
_PROMPT_A = "What is 2 + 2? Answer with just the number."
_PROMPT_B = (
    "Write the English names of the integers from 1 to 50 in order, separated "
    "by commas. Begin with 'one, two, three' and keep going until fifty."
)


@pytest.fixture(
    scope="module",
    params=[
        pytest.param((variant, graph), id=f"{variant}-{'graph' if graph else 'eager'}")
        for variant in ("E2B", "E4B")
        for graph in (False, True)
    ],
)
def static_llm(request):
    variant, enable_graph = request.param
    path = resolve_model_dir(variant)
    if path is None:
        names = " or ".join(DEFAULT_MODEL_ENVS[variant.lower()])
        message = f"Gemma 4 {variant} checkpoint not available. Set {names}."
        if os.environ.get("GEMMA4_REQUIRE_ASSETS") == "1":
            pytest.fail(message)
        pytest.skip(message)
    assert (path / "config.json").is_file(), f"Missing config.json in {path}"

    pytest.importorskip("_infinilm", exc_type=ImportError)
    from infinilm import LLM, SamplingParams

    greedy = SamplingParams(temperature=1.0, top_k=1, top_p=1.0, max_tokens=_MAX_TOKENS)
    with closing(
        LLM(
            model_path=str(path),
            device=os.environ.get("GEMMA4_DEVICE", "metax"),
            dtype="bfloat16",
            tensor_parallel_size=int(os.environ.get(f"GEMMA4_{variant}_TP", "1")),
            cache_type="static",
            max_batch_size=2,
            static_cache_capacity=2,
            max_tokens=_MAX_TOKENS,
            max_cache_len=256,
            enable_prefix_caching=False,
            enable_graph=enable_graph,
        )
    ) as llm:
        yield llm, greedy


def _messages(prompt):
    return [{"role": "user", "content": prompt}]


def _request_tokens(result):
    assert result.finished
    assert result.finish_reason.value in {"eos_token", "length"}
    assert result.prompt_token_ids
    (completion,) = result.outputs
    assert 0 < len(completion.token_ids) <= _MAX_TOKENS
    return result.prompt_token_ids, completion.token_ids


def test_two_request_interleaved_batch_matches_single(static_llm, monkeypatch):
    llm, greedy = static_llm
    msgs_a, msgs_b = _messages(_PROMPT_A), _messages(_PROMPT_B)
    scheduler = llm.engine.scheduler
    schedule = scheduler.schedule
    decode_sizes = []

    def observe_schedule():
        batch = schedule()
        if batch is not None and not batch.is_prefill:
            decode_sizes.append(batch.num_requests)
        return batch

    with monkeypatch.context() as patch:
        patch.setattr(scheduler, "schedule", observe_schedule)
        result_a, result_b = llm.chat(
            [msgs_a, msgs_b], sampling_params=greedy, use_tqdm=False
        )

    batch_a, batch_b = _request_tokens(result_a), _request_tokens(result_b)
    assert len(batch_a[0]) != len(batch_b[0])
    assert 2 in decode_sizes, "The requests never shared a decode step"
    assert 1 in decode_sizes[decode_sizes.index(2) + 1 :], (
        "The requests never decoded separately after sharing a step"
    )
    for messages, expected in ((msgs_a, batch_a), (msgs_b, batch_b)):
        (single,) = llm.chat(messages, sampling_params=greedy, use_tqdm=False)
        assert _request_tokens(single) == expected


def test_static_cache_slot_reuse_across_waves(static_llm):
    llm, greedy = static_llm
    msgs_a, msgs_b = _messages(_PROMPT_A), _messages(_PROMPT_B)
    msgs_c = _messages("Explain in three sentences how a prism separates white light.")
    msgs_d = _messages("Name a musical instrument with six strings.")

    first_a, first_b = llm.chat(
        [msgs_a, msgs_b], sampling_params=greedy, use_tqdm=False
    )
    expected_a, expected_b = _request_tokens(first_a), _request_tokens(first_b)

    other_c, other_d = llm.chat(
        [msgs_c, msgs_d], sampling_params=greedy, use_tqdm=False
    )
    intervening_prompts = (_request_tokens(other_c)[0], _request_tokens(other_d)[0])
    assert all(ids not in (expected_a[0], expected_b[0]) for ids in intervening_prompts)

    # Swap the original requests so both also run in a different cache row.
    last_b, last_a = llm.chat([msgs_b, msgs_a], sampling_params=greedy, use_tqdm=False)
    assert _request_tokens(last_a) == expected_a
    assert _request_tokens(last_b) == expected_b
