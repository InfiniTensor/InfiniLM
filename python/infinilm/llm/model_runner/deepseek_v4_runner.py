from pathlib import Path
from weakref import WeakSet

import numpy as np

from ... import _core as infinicore
from ...lib import _infinilm


class DeepseekV4SpeculativeRunner:
    @staticmethod
    def configure_model(config, model_config):
        if config.enable_prefix_caching:
            raise ValueError("DeepSeek V4 requires prefix caching to be disabled")
        if (
            config.draft_model_path is not None
            and Path(config.draft_model_path).resolve()
            != Path(config.model_path).resolve()
        ):
            raise ValueError("DeepSeek V4 uses the MTP weights in model_path")
        enable_mtp = config.draft_model_path is not None
        model_config["enable_mtp"] = enable_mtp
        model_config["num_speculative_tokens"] = (
            config.num_draft_tokens if enable_mtp else 0
        )
        model_config["compilation_config"] = config.compilation_config or {}

    def __init__(self, config, target_model_engine, device):
        self.config = config
        self.target_model_engine = target_model_engine
        self.num_draft_tokens = config.num_draft_tokens
        self.accepted_draft_tokens = 0
        self.proposed_draft_tokens = 0
        self._device_requests = WeakSet()

    @staticmethod
    def _build_batch_input(
        tokens,
        starts,
        rows,
    ):
        count = len(tokens[0])
        ends = [start + count for start in starts]
        return dict(
            input_ids=infinicore.from_list(tokens, dtype=infinicore.int64),
            position_ids=infinicore.from_list(
                [list(range(start, end)) for start, end in zip(starts, ends)],
                dtype=infinicore.int64,
            ),
            past_kv_lengths=infinicore.from_list(starts, dtype=infinicore.int32),
            total_kv_lengths=infinicore.from_list(ends, dtype=infinicore.int32),
            input_offsets=infinicore.from_list(
                [i * count for i in range(len(rows) + 1)], dtype=infinicore.int32
            ),
            cu_seqlens=infinicore.from_list(
                [0, *np.cumsum(ends).tolist()], dtype=infinicore.int32
            ),
            block_tables=infinicore.from_list(
                [[row] for row in rows], dtype=infinicore.int32
            ),
            sample_all_positions=False,
            top_k=1,
        )

    def forward(self, scheduler_output, model_input):
        requests = scheduler_output.scheduled_requests
        groups = {}
        for index, req in enumerate(requests):
            if scheduler_output.is_prefill:
                self._device_requests.discard(req)
            resumed = req in self._device_requests
            remaining = req.sampling_params.max_tokens
            remaining = (
                np.iinfo(np.int64).max - 1
                if remaining is None
                else remaining - req.get_num_generated_tokens()
            )
            budget = max(
                0,
                min(
                    self.num_draft_tokens,
                    self.config.max_cache_len
                    - req.get_total_length()
                    - int(not resumed),
                ),
            )
            eos = [] if req.sampling_params.ignore_eos else list(req.eos_token_ids)
            groups.setdefault((budget, resumed), []).append(
                (
                    index,
                    _infinilm.InferEngine._SpeculativeRequest(remaining, eos),
                )
            )
        outputs = [[] for _ in requests]
        # Static decode already built all seven host tensors in request
        # order. Rebuild only when a round splits the batch or lacks row IDs.
        fields = (
            "input_ids",
            "position_ids",
            "past_kv_lengths",
            "total_kv_lengths",
            "input_offsets",
            "cu_seqlens",
            "block_tables",
        )
        reuse = (
            len(groups) == 1
            and not scheduler_output.is_prefill
            and all(model_input.get(name) is not None for name in fields)
        )
        if not reuse:
            ids = model_input["input_ids"].to_numpy().tolist()
            starts = model_input["past_kv_lengths"].to_numpy().tolist()
        for (budget, resumed), jobs in groups.items():
            indices = [index for index, _ in jobs]
            if reuse:
                inputs = {name: model_input[name] for name in fields}
                inputs.update(sample_all_positions=False, top_k=1)
            else:
                inputs = self._build_batch_input(
                    [ids[i] for i in indices],
                    [starts[i] for i in indices],
                    [scheduler_output.physical_rows[i] for i in indices],
                )
            tokens, (accepted, proposed) = (
                self.target_model_engine._forward_speculative(
                    _infinilm.InferEngine._SpeculativeRound(
                        budget, [request for _, request in jobs]
                    ),
                    **inputs,
                )
            )
            for index, row_tokens in zip(indices, tokens.to_numpy().tolist()):
                outputs[index] = [token for token in row_tokens if token >= 0]
                if budget or resumed:
                    self._device_requests.add(requests[index])
            self.accepted_draft_tokens += accepted
            self.proposed_draft_tokens += proposed
        return outputs
