"""Opt-in real checkpoint test for the native C++ DeepSeek V4 registry."""

import os

import pytest
from infinilm import _core as ic
from infinilm.cache import PagedKVCacheConfig
from infinilm.distributed import DistConfig
from infinilm.infer_engine import GenerationConfig, InferEngine
from infinilm.modeling_utils import load_model_state_dict_by_file


@pytest.mark.skipif(
    not os.environ.get("INFINILM_DSV4_TEST_MODEL"),
    reason="requires the Iluvatar V4 Flash W4A8 checkpoint and 16 devices",
)
def test_deepseek_v4_infer_engine():
    root = os.environ["INFINILM_DSV4_TEST_MODEL"]
    model = InferEngine(
        root,
        device=ic.device("iluvatar", 0),
        distributed_config=DistConfig(16),
        cache_config=PagedKVCacheConfig(66, 256, max_batch_size=1),
        attention_backend="paged-attn",
        weight_load_mode="async",
        enable_graph_compiling=False,
    )
    assert len(model.state_dict_keyname()) == 72317
    load_model_state_dict_by_file(model, root, dtype=model.dtype)
    # Non-thinking user turn asking for the sum of 17 and 25. Token IDs
    # include the original template and the reference engine's final EOS.
    prompt = [
        0,
        128803,
        3085,
        344,
        223,
        1002,
        5582,
        223,
        1069,
        33,
        19825,
        1438,
        270,
        3287,
        16,
        128804,
        128822,
    ]
    expected = [1002, 5582, 223, 1069, 344, 223, 3180, 16, 1]

    def generate(tokens, count):
        output = model.generate(
            ic.from_list([tokens], dtype=ic.int64),
            GenerationConfig(max_new_tokens=count, top_k=1, stop_on_eos=False),
        )
        return [int(token.to_numpy()[0]) for token in output]

    assert generate(prompt, len(expected)) == expected
    # Cross the internal chunk boundary with a partial compression block.
    prefix = (prompt * 16)[-257:]
    continuation = generate(prefix, 4)
    assert len(continuation) == 4
    assert generate(prefix + continuation[:2], 1) == continuation[2:3]
    if os.environ.get("INFINILM_DSV4_TEST_LONG") == "1":
        # Cross index_topk, then check that a new request discards all caches.
        long_prompt = (prompt * (16384 // len(prompt) + 1))[-16384:]
        assert len(generate(long_prompt, 64)) == 64
    assert generate(prompt, len(expected)) == expected
