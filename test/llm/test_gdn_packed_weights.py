"""TP=2 regression with a BF16 Qwen3.5 or Qwen3-Next checkpoint."""

import os

import pytest
from infinilm import OptimizationConfig
from infinilm.llm.llm import LLM


def test_gdn_checkpoint_shards_share_packed_rows():
    path = os.getenv("INFINILM_RECURRENT_PAGED_MODEL")
    if not path:
        pytest.skip("Set INFINILM_RECURRENT_PAGED_MODEL to a BF16 GDN checkpoint.")
    llm = LLM(
        model_path=path,
        device="cuda",
        tensor_parallel_size=2,
        moe_ep_backend="disabled",
        moe_ep_size=1,
        cache_type="paged",
        max_batch_size=1,
        num_blocks=16,
        block_size=256,
        attn_backend="flash-attn",
        optimizations=OptimizationConfig(pack_gdn_input_projections=True),
    )
    try:
        states = llm.engine.model_runner.model_engine.state_dict()
        assert len(states) == 2
        for state in states:
            prefixes = [
                key.removesuffix("q.weight")
                for key in state
                if key.endswith("linear_attn.in_proj_q.weight")
            ]
            assert prefixes
            for prefix in prefixes:
                parts = [state[f"{prefix}{name}.weight"] for name in "qkvzab"]
                address = parts[0].data_ptr()
                for part in parts:
                    assert part.is_contiguous()
                    assert part.data_ptr() == address
                    address += part.numel() * 2  # BF16
    finally:
        llm.close()
