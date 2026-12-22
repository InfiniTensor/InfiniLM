"""Page-table reuse is valid only for a fully primed, packed decode."""

from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
from infinilm.llm.model_runner import deepseek_v4_mtp_runner_dynamic_offset as mtp


class Request:
    def __init__(self):
        self.sampling_params = SimpleNamespace(
            temperature=0.0, top_k=1, top_p=1.0, max_tokens=64, ignore_eos=True
        )
        self.slot_mapping = [80]
        self.chunked_prefill_pending = False
        self.generated_token_ids = [10]
        self.prompt_token_ids = [9] * 19

    def get_total_length(self):
        return len(self.prompt_token_ids) + len(self.generated_token_ids)

    def get_num_generated_tokens(self):
        return len(self.generated_token_ids)


class HostTensor:
    def __init__(self, rows, dtype=None):
        self.data = np.asarray(rows)
        self.shape = self.data.shape

    def to_numpy(self):
        return self.data


class Engine:
    def __init__(self):
        self.hf_config = {
            "model_type": "deepseek_v4",
            "num_hidden_layers": 2,
            "compress_ratios": [0, 4, 0],
        }
        self.committed = []

    @contextmanager
    def reserve_batch(self, candidates, counts):
        assert counts == [1, 1]
        for row in candidates:
            row["slot_mapping"] = [81]
            row["cache_tables"] = dict.fromkeys(
                (
                    "block_table",
                    "ratio4_block_table",
                    "ratio128_block_table",
                    "state4_block_table",
                    "state128_block_table",
                ),
                [1],
            )
        yield SimpleNamespace(
            mark_submitted=lambda: None,
            mark_completed=lambda: None,
            commit=self.committed.extend,
        )

    def forward_raw(self, **kwargs):
        assert "packed_proposal_input" not in kwargs
        assert kwargs["fuse_packed_mtp_proposal"]
        assert kwargs["input_ids"].to_numpy().tolist() == [[10, 11, 10, 12]]
        assert kwargs["input_offsets"].to_numpy().tolist() == [0, 2, 4]
        assert kwargs["slot_mapping"].to_numpy().tolist() == [80, 81, 80, 81]
        return dict(
            output_ids=HostTensor([11, 13, 14, 15]),
            draft_ids=HostTensor([16, 17]),
            mtp_valid_counts=[2, 1],
            logits=HostTensor(np.zeros((4, 32))),
        )


@pytest.fixture
def primed(monkeypatch):
    for name in (
        "PIPELINE",
        "PACKED_VERIFY",
        "PACKED_DRAFT",
        "SELECTED_DRAFT_LOGITS",
        "DEVICE_PROPOSAL",
    ):
        monkeypatch.setenv("INFINILM_DSV4_MTP_" + name, "1")
    monkeypatch.setenv("INFINILM_MTP_MIN_OUTPUT_TOKENS", "1")
    monkeypatch.setattr(
        mtp,
        "infinicore",
        SimpleNamespace(
            from_list_host=HostTensor,
            int32=mtp.infinicore.int32,
            int64=mtp.infinicore.int64,
        ),
    )
    config = SimpleNamespace(
        cache_type="paged",
        num_draft_tokens=1,
        pipeline_parallel_size=1,
        enable_mixed_batching=False,
    )
    engine = Engine()
    runner = mtp.DeepseekV4MtpRunner(config, engine)
    rows = [Request(), Request()]
    out = SimpleNamespace(
        speculative_cache_ops=engine, scheduled_requests=rows, is_prefill=False
    )
    for idx, req in enumerate(rows):
        runner._pending_drafts[req] = (20, 11 + idx)
    return runner, out


def test_accepted_and_rejected_drafts_reuse_verification_inputs(primed):
    runner, out = primed
    assert runner.can_reuse_decode_rows(out)
    assert runner.forward(out, None) == [[11, 13], [14]]
    assert out.speculative_cache_ops.committed == [21, 20]


@pytest.mark.parametrize(
    "condition",
    ["missing", "stale", "last", "prefill", "chunk", "slot", "sample", "compressed"],
)
def test_decode_falls_back_to_ordinary_inputs(primed, condition):
    runner, out = primed
    req = out.scheduled_requests[1]
    if condition == "missing":
        runner._pending_drafts.pop(req)
    elif condition == "stale":
        req.generated_token_ids.append(3)
    elif condition == "last":
        for row in out.scheduled_requests:
            row.sampling_params.max_tokens = 2
    elif condition == "prefill":
        out.is_prefill = True
    elif condition == "chunk":
        req.chunked_prefill_pending = True
    elif condition == "slot":
        req.slot_mapping = []
    elif condition == "sample":
        req.sampling_params.temperature = 1.0
        req.sampling_params.top_k = 8
    elif condition == "compressed":
        out.speculative_cache_ops.hf_config["compress_ratios"][-1] = 4
        runner = mtp.DeepseekV4MtpRunner(runner.config, out.speculative_cache_ops)
        assert not runner._reuse_verify_tables
    assert not runner.can_reuse_decode_rows(out)


def test_missing_native_counts_prevents_cache_commit(primed, monkeypatch):
    runner, out = primed
    engine = out.speculative_cache_ops
    forward = engine.forward_raw

    def incomplete(**kwargs):
        return {**forward(**kwargs), "mtp_valid_counts": [2]}

    monkeypatch.setattr(engine, "forward_raw", incomplete)
    with pytest.raises(RuntimeError, match="Missing native MTP"):
        runner.forward(out, None)
    assert engine.committed == []


def test_verify_tables_track_recycled_slots_and_padding(primed):
    runner, _ = primed
    rows = [[1, -1], [2, 3]]
    first = runner._verify_table_tensor("block_table", rows)
    assert runner._verify_table_tensor("block_table", rows) is first
    rows[0][1] = 5
    second = runner._verify_table_tensor("block_table", rows)
    assert second is not first
    assert first.to_numpy().tolist() == [[1, -1], [2, 3]]
    assert second.to_numpy().tolist() == rows
    assert runner._verify_table_tensor("block_table", rows[::-1]) is not second
