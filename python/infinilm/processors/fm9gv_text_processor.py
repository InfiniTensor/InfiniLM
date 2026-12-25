from .basic_llm_processor import BasicLLMProcessor


class FM9GVTextProcessor(BasicLLMProcessor):
    """Full greedy batches for the converted FM9GVText checkpoint."""

    @staticmethod
    def validate_engine_config(config):
        if (
            config.cache_type != "paged"
            or config.block_size != 128
            or config.enable_prefix_caching
            or config.draft_model_path is not None
            or (
                config.kv_transfer_config is not None
                and config.kv_transfer_config.kv_connector
            )
        ):
            raise ValueError(
                "FM9GVText requires paged cache without prefix reuse, drafts or KV transfer"
            )

    def build_model_inputs(self, scheduler_output, *args, **kwargs):
        requests = scheduler_output.scheduled_requests
        decoding = scheduler_output.num_decode_requests
        if len(requests) not in (1, 4, 16) or decoding not in (0, len(requests)):
            raise ValueError("FM9GVText needs a homogeneous paged batch of 1, 4 or 16")
        for request in requests:
            params = request.sampling_params
            if (
                len(request.prompt_token_ids) != 128
                or (decoding and not 128 <= request.num_local_cached_tokens < 255)
                or (
                    not decoding
                    and (
                        request.num_local_cached_tokens
                        or request.num_scheduled_tokens not in (None, 128)
                    )
                )
                or params.top_k != 1
                or params.max_tokens != 128
                or not params.ignore_eos
                or params.stop
                or params.stop_token_ids
            ):
                raise ValueError(
                    "FM9GVText requires uncached 128-token prompts and 128 greedy tokens"
                )
        return super().build_model_inputs(scheduler_output, *args, **kwargs)

    def _build_model_input_from_batch_scheduler_output(
        self, scheduler_output, temperature, top_p, top_k
    ):
        requests = scheduler_output.scheduled_requests
        batch = len(requests)
        if scheduler_output.num_decode_requests == batch and batch:
            past = requests[0].num_local_cached_tokens
            if all(
                req.num_local_cached_tokens == past
                and req.get_total_length() == past + 1
                and req.generated_token_ids
                and len(req.block_table) == 2
                and len(req.slot_mapping) == 1
                for req in requests
            ):
                from ..infer_engine import _PagedDecodeMetadataBuffers

                if getattr(self, "_decode_batch", None) != batch:
                    self._decode_buffers = _PagedDecodeMetadataBuffers(
                        batch, slot_stride=0
                    )
                    self._decode_batch = batch
                return self._decode_buffers.update_packed(
                    requests, temperature, top_p, top_k
                )
        return super()._build_model_input_from_batch_scheduler_output(
            scheduler_output, temperature, top_p, top_k
        )


def initialize_backend():
    # Single-file FP16 weights are validated, packed and owned by the rank.
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(0)
    torch.npu.set_compile_mode(jit_compile=False)
    for op in (
        "_npu_paged_attention",
        "_npu_reshape_and_cache",
        "_npu_flash_attention_v3",
        "_npu_paged_attention_splitfuse_v2",
    ):
        getattr(torch.ops.atb, op)
