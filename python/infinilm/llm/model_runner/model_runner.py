import logging
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Generator

import infinicore
from infinilm.cache.cache import PagedKVCacheConfig, StaticKVCacheConfig
from infinilm.config.engine_config import EngineConfig
from infinilm.distributed import DistConfig
from infinilm.distributed.pipeline_transport import PipelineControlServer
from infinilm.infer_engine import InferEngine
from infinilm.kv_connector import (
    KVConnectorFactory,
    KVConnectorRole,
)
from infinilm.llm.model_runner.speculative_runner import SpeculativeRunner
from infinilm.modeling_utils import load_model_state_dict_by_file
from infinilm.processors import AutoInfinilmProcessor

logger = logging.getLogger(__name__)

# Optional NVTX ranges for ixsys (`-t cuda,nvtx`), enabled by INFINI_NVTX.
# Disabled by default; when disabled the helpers below are no-ops.
_nvtx_lib = None
if os.environ.get("INFINI_NVTX"):
    try:
        import ctypes

        _nvtx_lib = ctypes.CDLL("/usr/local/corex/lib64/libnvToolsExt.so")
    except OSError:
        _nvtx_lib = None


def _nvtx_range_push(name: str) -> None:
    if _nvtx_lib is not None:
        _nvtx_lib.nvtxRangePushA(name.encode())


def _nvtx_range_pop() -> None:
    if _nvtx_lib is not None:
        _nvtx_lib.nvtxRangePop()


@dataclass
class KVConnectorOutput:
    finished_sending: set[str] | None = None
    finished_recving: set[str] | None = None

    # consumer failed to recv
    failed_recving: set[str] | None = None

    # IDs of externally computed KV blocks that failed to load.
    # Requests referencing these blocks should be rescheduled to recompute them
    invalid_block_ids: set[int] = field(default_factory=set)  # not used
    kv_connector_stats = None  # not used


@dataclass
class ModelRunnerOutput:
    # [num_reqs]
    req_ids: list[str] = field(default_factory=list)
    sampled_token_ids: list[int | list[int]] = field(default_factory=list)
    kv_connector_output: KVConnectorOutput | None = None


class ModelRunner:
    def __init__(self, config: EngineConfig, initialize_processor: bool = True):
        self.config = config
        self._closed = False
        self.kv_transfer_config = config.kv_transfer_config
        logger.info(f"kv_transfer_config: {self.kv_transfer_config}")

        self._init_device()

        # Initialize KV cache based on cache type
        if config.cache_type == "static":
            cache_config = StaticKVCacheConfig(
                max_batch_size=1, max_cache_len=config.max_cache_len
            )
            logger.info(
                f"Using Static KV Cache with max_cache_len={config.max_cache_len}"
            )
        elif config.cache_type == "paged":
            cache_config = PagedKVCacheConfig(
                num_blocks=config.num_blocks,
                block_size=config.block_size,
                max_batch_size=config.max_batch_size,
            )
            logger.info(f"Using Paged KV Cache with num_blocks={config.num_blocks}")
        else:
            raise ValueError(f"Unsupported cache_type: {config.cache_type}")

        # InferEngine creates the per-node TP communicator first. For PP it then
        # uses the short-lived C++ TCP rendezvous to bootstrap one global
        # InfiniCCL communicator spanning every (PP stage, TP rank) pair.
        self.model_engine = InferEngine(
            model_path=config.model_path,
            device=self.device,
            distributed_config=DistConfig(
                config.tensor_parallel_size,
                moe_ep_backend=config.moe_ep_backend,
                moe_ep_size=config.moe_ep_size,
                pp_size=config.pipeline_parallel_size,
                pp_stage=config.pipeline_parallel_stage,
                master_addr=config.master_addr,
                master_port=config.master_port,
            ),
            cache_config=cache_config,
            enable_graph_compiling=config.enable_graph,
            attention_backend=config.attn_backend,
            use_mla=config.use_mla,
            weight_load_mode=config.weight_load_mode,
            use_legacy_moe=config.use_legacy_moe,
            pre_transpose=config.pre_transpose,
        )

        if self.model_engine.model_type == "minicpm_eagle":
            raise RuntimeError(
                "MiniCPM4 Eagle-vLLM is a speculative draft head, not a standalone "
                "causal LM. Use the MiniCPM4-8B base model as --model and pass "
                "this checkpoint through --draft-model for Eagle speculative decoding."
            )

        # Load model weights
        if not self.config.skip_load:
            load_model_state_dict_by_file(
                self.model_engine, config.model_path, dtype=self.model_engine.dtype
            )

        self.speculative_runner = None
        if config.draft_model_path is not None:
            self.speculative_runner = SpeculativeRunner(
                config, self.model_engine, self.device
            )

        self.processor = (
            AutoInfinilmProcessor.from_pretrained(config.model_path)
            if initialize_processor
            else None
        )

        self.pipeline_control = None
        if config.pipeline_parallel_size > 1 and config.pipeline_parallel_stage == 0:
            # The bootstrap listener has closed by this point. Stage 0 now
            # reuses master_port for the persistent Python control plane; tensor
            # activations continue to use the global InfiniCCL communicator.
            self.pipeline_control = PipelineControlServer(
                config.pipeline_parallel_size,
                config.master_port,
            )

        # Initialize KV connector
        self.kv_connector = None
        if self.kv_transfer_config is not None and self.kv_transfer_config.kv_connector:
            connector_name = self.kv_transfer_config.kv_connector
            self.kv_connector = KVConnectorFactory.create_connector(
                connector_name=connector_name,
                role=KVConnectorRole.WORKER,
                kv_transfer_config=self.kv_transfer_config,
            )

            kv_cache_list = self.model_engine.get_kv_cache()
            assert len(kv_cache_list) == self.config.tensor_parallel_size

            kv_caches = {}
            for rank_idx, kv_cache_vec in enumerate(kv_cache_list):
                for layer_idx, layer_kv_cache in enumerate(kv_cache_vec):
                    # print(layer_kv.shape)  # shape：[2, 8, 8, 256, 128]
                    key_name = (
                        f"rank.{rank_idx}.model.layers.{layer_idx}.self_attn.attn"
                    )
                    kv_caches[key_name] = layer_kv_cache

            self.kv_connector.register_kv_caches(kv_caches)

    @property
    def model_type(self):
        return self.model_engine.model_type

    @property
    def eos_token_id(self):
        return self.model_engine.eos_token_id

    def _init_device(self):
        """Initialize infinicore device and dtype."""
        supported_devices = ["cpu", "cuda", "mlu", "musa", "npu"]
        device_str = self.config.device
        if device_str not in supported_devices:
            raise ValueError(
                f"Unsupported device: '{device_str}'. "
                f"Supported devices: {supported_devices}"
            )
        self.device = infinicore.device(device_str, 0)

        dtype_map = {
            "float32": infinicore.float32,
            "float16": infinicore.float16,
            "bfloat16": infinicore.bfloat16,
        }

        if self.config.dtype not in dtype_map:
            raise ValueError(
                f"Unsupported dtype: '{self.config.dtype}'. "
                f"Supported dtypes: {list(dtype_map.keys())}"
            )

        self.dtype = dtype_map[self.config.dtype]

    def execute_model(self, scheduler_output) -> ModelRunnerOutput:
        sampled_tokens_list = []
        kv_connector_output = None

        if self.kv_connector is None:
            sampled_tokens_list = self._model_forward(scheduler_output)
        else:
            with self.maybe_get_kv_connector_output(
                scheduler_output,
            ) as kv_connector_output:
                if scheduler_output.num_requests > 0:
                    sampled_tokens_list = self._model_forward(scheduler_output)

        #  model_runner_output
        req_ids = []
        for i in range(scheduler_output.num_requests):
            req_ids.append(scheduler_output.scheduled_requests[i].request_id)

        return ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=sampled_tokens_list,
            kv_connector_output=kv_connector_output,
        )

    def _model_forward(self, scheduler_output):
        # Build model inputs
        model_input = self.processor.build_model_inputs(
            scheduler_output,
            self.config.temperature,
            self.config.top_p,
            self.config.top_k,
        )

        if self.speculative_runner is not None:
            return self._model_forward_with_speculative(scheduler_output, model_input)

        if self._use_deepseek_dspark(scheduler_output):
            return self._deepseek_dspark_forward(scheduler_output, model_input)

        # Wake every stage before stage 0 enters forward. Each worker receives
        # the same metadata and then blocks in its model on the activation from
        # the preceding stage. Stage 0 waits for all acknowledgements afterward.
        if self.pipeline_control is not None:
            self.pipeline_control.dispatch_forward(model_input)
        try:
            sampled_tokens = self.model_engine.forward(**model_input)
        except BaseException:
            if self.pipeline_control is not None:
                # A downstream stage may already be blocked waiting for an
                # activation that this stage failed to produce. Waiting for its
                # acknowledgement here would deadlock the coordinator.
                self.pipeline_control.abort()
            raise
        if self.pipeline_control is not None:
            self.pipeline_control.wait_forward()
        sampled_tokens_list = sampled_tokens.to_numpy().tolist()

        return sampled_tokens_list

    def _model_forward_with_speculative(self, scheduler_output, model_input):
        return self.speculative_runner.forward(scheduler_output, model_input)

    def _use_deepseek_dspark(self, scheduler_output):
        return (
            self.model_engine.model_type == "deepseek_v4"
            and self.config.top_k == 1
            and scheduler_output.num_requests >= 1
            and not scheduler_output.is_prefill
        )

    def _deepseek_dspark_forward(self, scheduler_output, model_input):
        # The target forward also runs the DSpark block for all active requests.
        # `hidden_states` carries the drafted token ids of shape [B, chain_len],
        # starting with each request's own next token.
        metric_timer = os.environ.get("INFINI_METRIC_TIMER")
        metric_start = time.perf_counter() if metric_timer else 0.0
        _nvtx_range_push("dspark_target_plus_draft")
        try:
            raw = self.model_engine.forward_raw(
                **model_input, sample_all_positions=False
            )
        finally:
            _nvtx_range_pop()
        if metric_timer:
            print(
                f"METRIC_MTP target_plus_draft_ms {(time.perf_counter() - metric_start) * 1000.0:.3f}",
                flush=True,
            )
        sampled = raw["output_ids"].to_numpy().tolist()
        draft_tensor = raw["hidden_states"]
        num_reqs = scheduler_output.num_requests
        if draft_tensor is None or draft_tensor.numel() == 0 or len(sampled) != num_reqs:
            return sampled
        flat_draft = [int(token) for token in draft_tensor.to_numpy().reshape(-1).tolist()]
        if not flat_draft or len(flat_draft) % num_reqs != 0:
            return sampled
        chain_len = len(flat_draft) // num_reqs
        drafts = [
            flat_draft[r * chain_len : (r + 1) * chain_len] for r in range(num_reqs)
        ]
        for r in range(num_reqs):
            if drafts[r][0] != int(sampled[r]):
                return sampled

        verify_tokens = []
        verify_positions = []
        past_lens = []
        total_lens = []
        input_offsets = [0]
        cu_seqlens = [0]
        for r, req in enumerate(scheduler_output.scheduled_requests):
            base_len = req.get_total_length()
            verify_tokens.extend(drafts[r])
            verify_positions.extend(range(base_len, base_len + chain_len))
            past_lens.append(base_len)
            total_len = base_len + chain_len
            total_lens.append(total_len)
            input_offsets.append(len(verify_tokens))
            cu_seqlens.append(cu_seqlens[-1] + total_len)

        verify_start = time.perf_counter() if metric_timer else 0.0
        _nvtx_range_push("dspark_verify")
        verify = self.model_engine.forward_raw(
            input_ids=infinicore.from_list([verify_tokens], dtype=infinicore.int64),
            position_ids=infinicore.from_list(verify_positions, dtype=infinicore.int64),
            past_kv_lengths=infinicore.from_list(past_lens, dtype=infinicore.int32),
            total_kv_lengths=infinicore.from_list(total_lens, dtype=infinicore.int32),
            input_offsets=infinicore.from_list(input_offsets, dtype=infinicore.int32),
            cu_seqlens=infinicore.from_list(cu_seqlens, dtype=infinicore.int32),
            block_tables=model_input.get("block_tables"),
            sample_all_positions=True,
            temperature=1.0,
            top_k=1,
            top_p=1.0,
        )
        _nvtx_range_pop()
        if metric_timer:
            print(
                f"METRIC_MTP verify_ms {(time.perf_counter() - verify_start) * 1000.0:.3f}",
                flush=True,
            )
        verify_ids = [
            int(token) for token in verify["output_ids"].to_numpy().reshape(-1).tolist()
        ]
        if len(verify_ids) < num_reqs * chain_len:
            return sampled

        batch_outputs = []
        for r, req in enumerate(scheduler_output.scheduled_requests):
            draft = drafts[r]
            req_verify = verify_ids[r * chain_len : (r + 1) * chain_len]
            accepted = 1
            correction = None
            for idx in range(1, chain_len):
                expected = req_verify[idx - 1]
                if draft[idx] != expected:
                    correction = expected
                    break
                accepted += 1
            if correction is None:
                correction = req_verify[chain_len - 1]
            output_tokens = draft[:accepted] + [correction]
            max_tokens = req.sampling_params.max_tokens
            if max_tokens is not None:
                remaining = max_tokens - req.get_num_generated_tokens()
                if remaining > 0:
                    output_tokens = output_tokens[:remaining]
            batch_outputs.append(output_tokens)
        return batch_outputs

    @contextmanager
    def maybe_get_kv_connector_output(
        self, scheduler_output: Any
    ) -> Generator[KVConnectorOutput, None, None]:
        """Context manager for KV connector operations around model forward."""

        output = KVConnectorOutput()
        assert scheduler_output.kv_connector_metadata is not None

        self.kv_connector.bind_connector_metadata(
            scheduler_output.kv_connector_metadata
        )

        self.kv_connector.start_load_kv()

        try:
            yield output
        finally:
            output.finished_sending, output.failed_recving, output.finished_recving = (
                self.kv_connector.get_finished("finished_req_ids")
            )
            output.invalid_block_ids = (
                self.kv_connector.get_block_ids_with_load_errors()
            )
            output.kv_connector_stats = self.kv_connector.get_kv_connector_stats()

    def close(self) -> None:
        """Release resources held by the KV connector."""
        if self._closed:
            return
        if self.pipeline_control is not None:
            self.pipeline_control.close()
        if self.kv_connector is not None:
            self.kv_connector.shutdown()
        self._closed = True
