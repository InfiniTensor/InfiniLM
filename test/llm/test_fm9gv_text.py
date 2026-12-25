from types import SimpleNamespace

import pytest
from infinilm.llm.sampling_params import SamplingParams
from infinilm.processors.basic_llm_processor import BasicLLMProcessor
from infinilm.processors.fm9gv_text_processor import FM9GVTextProcessor


def batch(size):
    requests = [
        SimpleNamespace(
            sampling_params=SamplingParams(top_k=1, ignore_eos=True, max_tokens=128),
            prompt_token_ids=list(range(128)),
            num_local_cached_tokens=0,
            num_scheduled_tokens=128,
        )
        for _ in range(size)
    ]
    return SimpleNamespace(scheduled_requests=requests, num_decode_requests=0)


@pytest.mark.parametrize("size", [1, 4, 16])
def test_uses_mainline_packed_inputs(size, monkeypatch):
    scheduled = batch(size)
    processor = FM9GVTextProcessor.__new__(FM9GVTextProcessor)
    monkeypatch.setattr(
        BasicLLMProcessor, "build_model_inputs", lambda self, output: {"batch": output}
    )
    assert processor.build_model_inputs(scheduled) == {"batch": scheduled}


@pytest.mark.parametrize(
    "case",
    ["batch", "decode", "cached", "chunk", "short", "sample", "limit", "eos", "stop"],
)
def test_unsupported_generation_fails_before_running(case):
    scheduled = batch(2 if case == "batch" else 4)
    req = scheduled.scheduled_requests[-1]
    if case == "decode":
        scheduled.num_decode_requests = 1
    elif case == "cached":
        req.num_local_cached_tokens = 1
    elif case == "chunk":
        req.num_scheduled_tokens = 64
    elif case == "short":
        req.prompt_token_ids.pop()
    elif case == "sample":
        req.sampling_params.top_k = 3
    elif case == "limit":
        req.sampling_params.max_tokens = 129
    elif case == "eos":
        req.sampling_params.ignore_eos = False
    elif case == "stop":
        req.sampling_params.stop = ["halt"]
    processor = FM9GVTextProcessor.__new__(FM9GVTextProcessor)
    with pytest.raises(ValueError, match="FM9GVText"):
        processor.build_model_inputs(scheduled)


@pytest.mark.parametrize("past", [128, 254])
def test_single_step_decode(past, monkeypatch):
    scheduled = batch(4)
    scheduled.num_decode_requests = 4
    for req in scheduled.scheduled_requests:
        req.num_local_cached_tokens = past
    processor = FM9GVTextProcessor.__new__(FM9GVTextProcessor)
    monkeypatch.setattr(
        BasicLLMProcessor, "build_model_inputs", lambda self, output: {"batch": output}
    )
    assert processor.build_model_inputs(scheduled) == {"batch": scheduled}


@pytest.mark.parametrize("enable_graph", [False, True])
def test_single_step_execution_modes(enable_graph):
    config = SimpleNamespace(
        cache_type="paged",
        block_size=128,
        enable_graph=enable_graph,
        enable_prefix_caching=False,
        draft_model_path=None,
        kv_transfer_config=None,
    )
    FM9GVTextProcessor.validate_engine_config(config)


@pytest.mark.parametrize(
    "field, value",
    [
        ("enable_prefix_caching", True),
        ("block_size", 256),
        ("cache_type", "static"),
        ("draft_model_path", "draft"),
        ("kv_transfer_config", SimpleNamespace(kv_connector="remote")),
    ],
)
def test_invalid_plan_config(field, value):
    config = SimpleNamespace(
        cache_type="paged",
        block_size=128,
        enable_graph=True,
        enable_prefix_caching=False,
        draft_model_path=None,
        kv_transfer_config=None,
    )
    FM9GVTextProcessor.validate_engine_config(config)
    setattr(config, field, value)
    with pytest.raises(ValueError, match="paged cache"):
        FM9GVTextProcessor.validate_engine_config(config)


@pytest.mark.parametrize("size", [1, 4, 16])
def test_reused_metadata_matches_paged_processor(size):
    processor = FM9GVTextProcessor.__new__(FM9GVTextProcessor)
    scheduled = batch(size)
    scheduled.num_decode_requests = size
    previous = None
    for past in (128, 129, 254, 128):
        for row, req in enumerate(scheduled.scheduled_requests):
            req.num_local_cached_tokens = past
            req.generated_token_ids = [past + row] * (past - 127)
            req.get_total_length = lambda req=req: 128 + len(req.generated_token_ids)
            req.block_table = [row, size + (row + past) % size]
            req.slot_mapping = [128 * req.block_table[1] + past - 128]
        args = (scheduled, 0.0, 1.0, 1)
        ref = BasicLLMProcessor._build_model_input_from_batch_scheduler_output(
            processor, *args
        )
        got = processor._build_model_input_from_batch_scheduler_output(*args)
        assert got.keys() == ref.keys()
        for key, expected in ref.items():
            if hasattr(expected, "to_numpy"):
                assert got[key].dtype == expected.dtype
                assert got[key].to_numpy().tolist() == expected.to_numpy().tolist()
                if previous is not None:
                    assert got[key] is previous[key]
            else:
                assert got[key] == expected
        previous = got


def test_output_mode_cloned():
    assert SamplingParams().clone().detokenize
    assert not SamplingParams(detokenize=False).clone().detokenize
