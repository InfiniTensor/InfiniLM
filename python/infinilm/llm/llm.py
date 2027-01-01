"""
LLM Engine - Main interface for LLM inference.

This module provides:
- LLM class for batch generation (offline use)
- AsyncLLM class for asynchronous streaming (server use)
"""

import asyncio
import ctypes
import logging
import os
import queue
import threading
import time
from contextlib import contextmanager

from infinilm._v4_profile import PROFILE as _v4_profile

if _v4_profile == "dynamic_offset":
    import traceback
import uuid
from typing import AsyncIterator, List, Optional, Union

import janus
import numpy as np

from infinilm import _core as infinicore
from infinilm.config import EngineConfig
from infinilm.config.kv_transfer import KVTransferConfig
from infinilm.infer_engine import model_uses_mamba_cache, read_hf_config
from infinilm.kv_connector import KVConnectorFactory, KVConnectorRole
from infinilm.llm.mamba_snapshot_pool import model_supports_state_snapshots
from infinilm.llm.model_runner.model_runner import ModelRunner

if _v4_profile in ("channel_int8", "packed_int4"):
    from infinilm.llm.request import (
        FinishReason,
        InferenceRequest,
        RequestBudgetError,
        RequestOutput,
        RequestStatus,
        TokenOutput,
    )
else:
    from infinilm.llm.request import (
        FinishReason,
        InferenceRequest,
        RequestBudgetError,
        RequestOutput,
        TokenOutput,
    )
from infinilm.llm.sampling_params import SamplingParams
from infinilm.llm.scheduler import Scheduler
from infinilm.llm.static_scheduler import StaticScheduler
from infinilm.multimodal.multimodal import resolve_multimodal_inputs
from infinilm.processors.basic_llm_processor import BasicLLMProcessor

logger = logging.getLogger(__name__)


def _chat_tensor_mode(processor, has_multimodal_inputs: bool) -> str:
    """Use NumPy only for the built-in text processor's media-free inputs."""
    if (
        not has_multimodal_inputs
        and isinstance(processor, BasicLLMProcessor)
        and type(processor).__call__ is BasicLLMProcessor.__call__
    ):
        return "np"
    return "pt"


def _resolve_sampling_params(sampling_params, config):
    if sampling_params is None:
        return SamplingParams(
            temperature=config.temperature,
            top_p=config.top_p,
            top_k=config.top_k,
            max_tokens=config.max_tokens,
        )
    if sampling_params.max_tokens is None:
        sampling_params = sampling_params.clone()
        sampling_params.max_tokens = config.max_tokens
    return sampling_params


if _v4_profile in ("channel_int8", "packed_int4"):

    def _stable_text_end(text: str, stop_strings) -> int:
        """Exclude a suffix that can still become a stop marker."""
        held = 0
        for marker in stop_strings:
            for size in range(min(len(text), len(marker) - 1), held, -1):
                if text.endswith(marker[:size]):
                    held = size
                    break
        return len(text) - held


def _finalize_aborted_request(
    req: InferenceRequest, reason: FinishReason, notification_errors=None
) -> bool:
    """Commit an abort reason and its final notification exactly once."""
    with req._terminal_lock:
        if req.is_finished():
            return False
        if reason == FinishReason.CANCELED:
            req.mark_canceled()
        elif reason == FinishReason.TIMEOUT:
            req.mark_timeout()
        else:
            req.mark_failed(reason)
        if req._output_queue is not None:
            final = TokenOutput(
                request_id=req.request_id,
                token_id=-1,
                token_text="",
                finished=True,
                finish_reason=req.finish_reason,
                generated_text=req.generated_text,
            )
            try:
                req.output_queue.sync_q.put_nowait(final)
            except getattr(janus, "SyncQueueShutDown", RuntimeError):
                # SyncQueueShutDown is the janus 2.x public name for the
                # closed-queue error on every Python version; janus 1.x
                # raises RuntimeError instead.
                # request.close() on the consumer side (client cancel /
                # generator exit) already closed the queue, so there is no
                # receiver left for the final notification. Dropping it is
                # the expected outcome, not a lost abort reason: the reason
                # is committed on the request before this put.
                return True
            except Exception as error:
                if notification_errors is not None:
                    if len(notification_errors) < 4:
                        notification_errors.append((req.request_id, error))
                else:
                    logger.warning(
                        "Final abort output could not be delivered for %s: %s",
                        req.request_id,
                        error,
                    )
    return True


class LLMEngine:
    """Low-level LLM engine that handles inference execution."""

    def __init__(self, config: EngineConfig):
        self.config = config
        self._async_abort_owner = False
        self._model_lock = threading.RLock()
        hf_config = read_hf_config(config.model_path)
        has_mamba_cache = model_uses_mamba_cache(hf_config)
        if (
            config.cache_type == "paged"
            and has_mamba_cache
            and config.enable_prefix_caching
            and not model_supports_state_snapshots(hf_config)
        ):
            # Pure mamba (or another recurrent model whose state the engine
            # cannot copy) runs with prefix caching requested but unable to
            # reuse anything: hits are dropped rather than restored from a
            # zero state. Warn so the operator can disable the flag instead
            # of paying hashing work for nothing.
            logger.warning(
                "Model %r uses a mamba-style cache without copyable "
                "linear-attention state; prefix caching will not reuse "
                "any blocks. Restart with --disable-prefix-caching to "
                "skip the hashing overhead.",
                hf_config.get("model_type"),
            )
        if has_mamba_cache and config.draft_model_path is not None:
            # Speculative verify commits several accepted tokens in one
            # output step; the scheduler's mamba snapshots assume the state
            # row advances one aligned block boundary at a time, and the
            # draft head has no recurrent-state path of its own.
            raise ValueError("mamba-cache models do not support speculative decoding")

        if config.pipeline_parallel_size > 1 and config.pipeline_parallel_stage != 0:
            raise ValueError(
                "LLMEngine can only run pipeline stage 0; launch non-host nodes "
                "with inference_server.py --node-rank=N"
            )

        self.model_runner = ModelRunner(config)

        self.device = self.model_runner.device
        self.dtype = self.model_runner.dtype

        # Initialize processor
        self.processor = self.model_runner.processor
        self.tokenizer = self.processor.get_tokenizer()
        if (
            config.cache_type == "static"
            and config.enable_prefix_caching
            and has_mamba_cache
        ):
            logger.warning(
                "Prefix caching is disabled for recurrent models with a static cache; "
                "use `cache_type='paged'` to reuse prefixes."
            )
        if _v4_profile == "block_fp8":
            # Initialize KV cache based on cache type
            if config.cache_type == "static":
                if config.chunked_prefill_size:
                    logger.warning(
                        "chunked_prefill_size requires paged attention; "
                        "ignoring it with cache_type='static'"
                    )
                self.scheduler = StaticScheduler(
                    max_cache_len=config.max_cache_len,
                    enable_prefix_caching=config.enable_prefix_caching
                    and not has_mamba_cache,
                    cache_capacity=config.static_cache_capacity,
                    on_aborted_request=self._on_static_scheduler_abort,
                    speculative=config.draft_model_path is not None,
                    prefill_batching=self.processor.supports_static_prefill_batching,
                )
                logger.info(
                    f"Using Static KV Cache with max_cache_len={config.max_cache_len}"
                )
            elif config.cache_type == "paged":
                connector = None
                if config.kv_transfer_config and config.kv_transfer_config.kv_connector:
                    connector = KVConnectorFactory.create_connector(
                        connector_name=config.kv_transfer_config.kv_connector,
                        role=KVConnectorRole.SCHEDULER,
                        kv_transfer_config=config.kv_transfer_config,
                    )
                    logger.info(
                        f"KV Connector created: {config.kv_transfer_config.kv_connector} "
                        f"(role={config.kv_transfer_config.kv_role})"
                    )
                model_engine = self.model_runner.model_engine
                llm_config = model_engine.hf_config
                if "text_config" in llm_config:
                    llm_config = llm_config["text_config"]

                max_position_embeddings = llm_config.get(
                    "max_position_embeddings", config.max_cache_len
                )
                # Worst-case request budget for admission checks: the paged
                # pool holds num_blocks * block_size tokens (matches the
                # scheduler's block accounting), and the model itself caps at
                # max_position_embeddings. AddRequest rejects early over both.
                self._max_request_tokens = min(
                    config.num_blocks * config.block_size,
                    int(max_position_embeddings),
                )
                num_mamba_cache_blocks = max(2, config.num_blocks // 4)

                max_num_batched_tokens = int(
                    os.getenv(
                        "INFINILM_MAX_NUM_BATCHED_TOKENS", max_position_embeddings
                    )
                )
                assert 1024 <= max_num_batched_tokens <= max_position_embeddings

                if (
                    config.enable_mixed_batching
                    and connector is None
                    and (
                        type(self.processor).build_model_inputs
                        is not BasicLLMProcessor.build_model_inputs
                        or self.model_runner.speculative_runner is not None
                        or config.use_mla
                    )
                ):
                    raise ValueError(
                        "mixed batching requires the standard paged text processor and attention path"
                    )
                self.scheduler = Scheduler(
                    max_batch_size=config.max_batch_size,
                    num_blocks=config.num_blocks,
                    block_size=config.block_size,
                    max_num_batched_tokens=max_num_batched_tokens,
                    connector=connector,
                    has_mamba_cache=has_mamba_cache,
                    has_linear_attention_layers=(
                        model_supports_state_snapshots(hf_config)
                    ),
                    num_mamba_cache_blocks=num_mamba_cache_blocks,
                    require_uniform_prefill=hf_config.get("model_type") == "mamba",
                    enable_prefix_caching=config.enable_prefix_caching,
                    nsa_owner_pool_epoch=(
                        model_engine.get_nsa_pool_epoch()
                        if model_engine.model_type == "videonsa"
                        else None
                    ),
                    chunked_prefill_size=config.chunked_prefill_size,
                    enable_mixed_batching=config.enable_mixed_batching,
                )
                if model_engine.model_type == "videonsa":
                    self.model_runner.bind_nsa_scheduler(self.scheduler)
                logger.info(f"Using Paged KV Cache with num_blocks={config.num_blocks}")
                if has_mamba_cache:
                    logger.info(
                        "Using Mamba cache with num_blocks=%s, zero_state_index=0",
                        num_mamba_cache_blocks,
                    )
                    self._bind_mamba_state_copier()
            else:
                raise ValueError(f"Unsupported cache_type: {config.cache_type}")
        elif _v4_profile in ("channel_int8", "packed_int4"):
            self._piece_decoder = None
            self._token_pieces = {}

            # Initialize KV cache based on cache type
            if config.cache_type == "static":
                if config.chunked_prefill_size:
                    logger.warning(
                        "chunked_prefill_size requires paged attention; "
                        "ignoring it with cache_type='static'"
                    )
                self.scheduler = StaticScheduler(
                    max_cache_len=config.max_cache_len,
                    enable_prefix_caching=config.enable_prefix_caching
                    and not has_mamba_cache,
                    cache_capacity=config.static_cache_capacity,
                    on_aborted_request=self._on_scheduler_abort,
                )
                logger.info(
                    f"Using Static KV Cache with max_cache_len={config.max_cache_len}"
                )
            elif config.cache_type == "paged":
                connector = None
                if config.kv_transfer_config and config.kv_transfer_config.kv_connector:
                    connector = KVConnectorFactory.create_connector(
                        connector_name=config.kv_transfer_config.kv_connector,
                        role=KVConnectorRole.SCHEDULER,
                        kv_transfer_config=config.kv_transfer_config,
                    )
                    logger.info(
                        f"KV Connector created: {config.kv_transfer_config.kv_connector} "
                        f"(role={config.kv_transfer_config.kv_role})"
                    )
                model_engine = self.model_runner.model_engine
                llm_config = model_engine.hf_config
                if "text_config" in llm_config:
                    llm_config = llm_config["text_config"]

                max_position_embeddings = llm_config.get(
                    "max_position_embeddings", config.max_cache_len
                )
                # Worst-case request budget for admission checks: the paged
                # pool holds num_blocks * block_size tokens (matches the
                # scheduler's block accounting), and the model itself caps at
                # max_position_embeddings. AddRequest rejects early over both.
                self._max_request_tokens = min(
                    config.num_blocks * config.block_size,
                    int(max_position_embeddings),
                )
                num_mamba_cache_blocks = max(2, config.num_blocks // 4)

                max_num_batched_tokens = int(
                    os.getenv(
                        "INFINILM_MAX_NUM_BATCHED_TOKENS", max_position_embeddings
                    )
                )
                assert 1024 <= max_num_batched_tokens <= max_position_embeddings

                if (
                    config.enable_mixed_batching
                    and connector is None
                    and (
                        type(self.processor).build_model_inputs
                        is not BasicLLMProcessor.build_model_inputs
                        or self.model_runner.speculative_runner is not None
                        or config.use_mla
                    )
                ):
                    raise ValueError(
                        "mixed batching requires the standard paged text processor and attention path"
                    )
                self.scheduler = Scheduler(
                    max_batch_size=config.max_batch_size,
                    num_blocks=config.num_blocks,
                    block_size=config.block_size,
                    max_num_batched_tokens=max_num_batched_tokens,
                    connector=connector,
                    has_mamba_cache=has_mamba_cache,
                    has_linear_attention_layers=(
                        model_supports_state_snapshots(hf_config)
                    ),
                    num_mamba_cache_blocks=num_mamba_cache_blocks,
                    require_uniform_prefill=hf_config.get("model_type") == "mamba",
                    enable_prefix_caching=config.enable_prefix_caching,
                    nsa_owner_pool_epoch=(
                        model_engine.get_nsa_pool_epoch()
                        if model_engine.model_type == "videonsa"
                        else None
                    ),
                    chunked_prefill_size=config.chunked_prefill_size,
                    enable_mixed_batching=config.enable_mixed_batching,
                    enable_deepseek_v4_mtp=config.enable_deepseek_v4_mtp,
                    serial_requests=(
                        config.enable_deepseek_v4_mtp and config.max_batch_size == 1
                    ),
                    on_aborted_request=(
                        self._on_scheduler_abort
                        if config.enable_deepseek_v4_mtp
                        else None
                    ),
                )
                if model_engine.model_type == "videonsa":
                    self.model_runner.bind_nsa_scheduler(self.scheduler)
                logger.info(f"Using Paged KV Cache with num_blocks={config.num_blocks}")
                if has_mamba_cache:
                    logger.info(
                        "Using Mamba cache with num_blocks=%s, zero_state_index=0",
                        num_mamba_cache_blocks,
                    )
                    self._bind_mamba_state_copier()
            else:
                raise ValueError(f"Unsupported cache_type: {config.cache_type}")
        elif _v4_profile == "dynamic_offset":
            # Initialize KV cache based on cache type
            if config.cache_type == "static":
                if config.chunked_prefill_size:
                    logger.warning(
                        "chunked_prefill_size requires paged attention; "
                        "ignoring it with cache_type='static'"
                    )
                self.scheduler = StaticScheduler(
                    max_cache_len=config.max_cache_len,
                    enable_prefix_caching=config.enable_prefix_caching
                    and not has_mamba_cache,
                    cache_capacity=config.static_cache_capacity,
                    on_aborted_request=self._on_static_scheduler_abort,
                )
                logger.info(
                    f"Using Static KV Cache with max_cache_len={config.max_cache_len}"
                )
            elif config.cache_type == "paged":
                connector = None
                if config.kv_transfer_config and config.kv_transfer_config.kv_connector:
                    connector = KVConnectorFactory.create_connector(
                        connector_name=config.kv_transfer_config.kv_connector,
                        role=KVConnectorRole.SCHEDULER,
                        kv_transfer_config=config.kv_transfer_config,
                    )
                    logger.info(
                        f"KV Connector created: {config.kv_transfer_config.kv_connector} "
                        f"(role={config.kv_transfer_config.kv_role})"
                    )
                model_engine = self.model_runner.model_engine
                llm_config = model_engine.hf_config
                if "text_config" in llm_config:
                    llm_config = llm_config["text_config"]

                max_position_embeddings = llm_config.get(
                    "max_position_embeddings", config.max_cache_len
                )
                # Worst-case request budget for admission checks: the paged
                # pool holds num_blocks * block_size tokens (matches the
                # scheduler's block accounting), and the model itself caps at
                # max_position_embeddings. AddRequest rejects early over both.
                self._max_request_tokens = min(
                    config.num_blocks * config.block_size,
                    int(max_position_embeddings),
                )
                num_mamba_cache_blocks = max(2, config.num_blocks // 4)

                max_num_batched_tokens = int(
                    os.getenv(
                        "INFINILM_MAX_NUM_BATCHED_TOKENS", max_position_embeddings
                    )
                )
                assert 1024 <= max_num_batched_tokens <= max_position_embeddings

                if (
                    config.enable_mixed_batching
                    and connector is None
                    and (
                        type(self.processor).build_model_inputs
                        is not BasicLLMProcessor.build_model_inputs
                        or (
                            (
                                self.model_runner.speculative_runner is not None
                                or config.use_mla
                            )
                            and not self.model_runner.dsv4_split_prefill_decode
                        )
                    )
                ):
                    raise ValueError(
                        "mixed batching requires the standard paged text processor and attention path"
                    )
                self.scheduler = Scheduler(
                    max_batch_size=config.max_batch_size,
                    num_blocks=config.num_blocks,
                    block_size=config.block_size,
                    max_num_batched_tokens=max_num_batched_tokens,
                    connector=connector,
                    has_mamba_cache=has_mamba_cache,
                    has_linear_attention_layers=(
                        model_supports_state_snapshots(hf_config)
                    ),
                    num_mamba_cache_blocks=num_mamba_cache_blocks,
                    require_uniform_prefill=hf_config.get("model_type") == "mamba",
                    enable_prefix_caching=config.enable_prefix_caching,
                    nsa_owner_pool_epoch=(
                        model_engine.get_nsa_pool_epoch()
                        if model_engine.model_type == "videonsa"
                        else None
                    ),
                    chunked_prefill_size=config.chunked_prefill_size,
                    enable_mixed_batching=config.enable_mixed_batching,
                    enable_deepseek_v4_cache=model_engine.model_type == "deepseek_v4",
                    decode_lookahead_tokens=config.num_draft_tokens,
                    decode_query_budget=2
                    if self.model_runner.dsv4_split_prefill_decode
                    else 1,
                )
                if model_engine.model_type == "videonsa":
                    self.model_runner.bind_nsa_scheduler(self.scheduler)
                logger.info(f"Using Paged KV Cache with num_blocks={config.num_blocks}")
                if has_mamba_cache:
                    logger.info(
                        "Using Mamba cache with num_blocks=%s, zero_state_index=0",
                        num_mamba_cache_blocks,
                    )
                    self._bind_mamba_state_copier()
            else:
                raise ValueError(f"Unsupported cache_type: {config.cache_type}")
        else:
            # Initialize KV cache based on cache type
            if config.cache_type == "static":
                if config.chunked_prefill_size:
                    logger.warning(
                        "chunked_prefill_size requires paged attention; "
                        "ignoring it with cache_type='static'"
                    )
                self.scheduler = StaticScheduler(
                    max_cache_len=config.max_cache_len,
                    enable_prefix_caching=config.enable_prefix_caching
                    and not has_mamba_cache,
                    cache_capacity=config.static_cache_capacity,
                    on_aborted_request=self._on_static_scheduler_abort,
                )
                logger.info(
                    f"Using Static KV Cache with max_cache_len={config.max_cache_len}"
                )
            elif config.cache_type == "paged":
                connector = None
                if config.kv_transfer_config and config.kv_transfer_config.kv_connector:
                    connector = KVConnectorFactory.create_connector(
                        connector_name=config.kv_transfer_config.kv_connector,
                        role=KVConnectorRole.SCHEDULER,
                        kv_transfer_config=config.kv_transfer_config,
                    )
                    logger.info(
                        f"KV Connector created: {config.kv_transfer_config.kv_connector} "
                        f"(role={config.kv_transfer_config.kv_role})"
                    )
                model_engine = self.model_runner.model_engine
                llm_config = model_engine.hf_config
                if "text_config" in llm_config:
                    llm_config = llm_config["text_config"]

                max_position_embeddings = llm_config.get(
                    "max_position_embeddings", config.max_cache_len
                )
                # Worst-case request budget for admission checks: the paged
                # pool holds num_blocks * block_size tokens (matches the
                # scheduler's block accounting), and the model itself caps at
                # max_position_embeddings. AddRequest rejects early over both.
                self._max_request_tokens = min(
                    config.num_blocks * config.block_size,
                    int(max_position_embeddings),
                )
                num_mamba_cache_blocks = max(2, config.num_blocks // 4)

                max_num_batched_tokens = int(
                    os.getenv(
                        "INFINILM_MAX_NUM_BATCHED_TOKENS", max_position_embeddings
                    )
                )
                # Independent recurrent sequences can share a uniform-length
                # prefill. Keep the original per-request context and state limits.
                if os.getenv("BW_M_PREFILL")=="1" and hf_config.get("model_type")=="mamba":
                    if (connector is not None or config.enable_mixed_batching or
                            config.enable_prefix_caching or config.draft_model_path or
                            not 1024 <= max_num_batched_tokens <= min(65536, self._max_request_tokens * config.max_batch_size)):
                        raise ValueError("Unsupported recurrent prefill budget")
                    logger.info("BW_M_PREFILL aggregate=%d per_request=%d",max_num_batched_tokens,self._max_request_tokens)
                else:
                    assert 1024 <= max_num_batched_tokens <= max_position_embeddings

                if (
                    config.enable_mixed_batching
                    and connector is None
                    and (
                        type(self.processor).build_model_inputs
                        is not BasicLLMProcessor.build_model_inputs
                        or self.model_runner.speculative_runner is not None
                        or config.use_mla
                    )
                ):
                    raise ValueError(
                        "mixed batching requires the standard paged text processor and attention path"
                    )
                pool_size = config.num_blocks
                scheduler_limit = config.max_batch_size
                if _v4_profile == "dspark":
                    self._max_request_tokens = min(8192, self._max_request_tokens)
                    max_num_batched_tokens = self._max_request_tokens * scheduler_limit
                if _v4_profile == "full_int8" and os.getenv("INFINILM_V4_SERVE") == "1":
                    from .model_runner.full_int8_runner import FullInt8Runner

                    if (
                        connector
                        or config.enable_prefix_caching
                        or config.enable_mixed_batching
                    ):
                        raise ValueError(
                            "Full INT8 graph serving needs private paged KV"
                        )
                    runner = FullInt8Runner(self.model_runner)
                    self.model_runner.full_int8_runner = runner
                    pool_size = runner.private_base
                    scheduler_limit = min(
                        scheduler_limit, max(runner.sizes) // (2 if runner.mtp else 1)
                    )
                    self._max_request_tokens = min(
                        self._max_request_tokens, pool_size * config.block_size
                    )
                # Optionally bound transient prefill storage to a single full-page
                # chunk. Keep the request limit and KV admission budget unchanged.
                if os.getenv("BW_CHUNK_BUDGET") == "1":
                    chunk = config.chunked_prefill_size
                    if (connector is not None or config.enable_mixed_batching
                            or hf_config.get("model_type") != "qwen3_moe"
                            or not chunk or chunk < config.block_size
                            or chunk % config.block_size or chunk < scheduler_limit):
                        raise ValueError("BW_CHUNK_BUDGET requires block-aligned plain Qwen3 MoE prefill")
                    max_num_batched_tokens = min(max_num_batched_tokens, chunk)
                    logger.info("BW_CHUNK_BUDGET tokens=%d", max_num_batched_tokens)
                self.scheduler = Scheduler(
                    max_batch_size=scheduler_limit,
                    num_blocks=pool_size,
                    block_size=config.block_size,
                    max_num_batched_tokens=max_num_batched_tokens,
                    connector=connector,
                    has_mamba_cache=has_mamba_cache,
                    has_linear_attention_layers=(
                        model_supports_state_snapshots(hf_config)
                    ),
                    num_mamba_cache_blocks=num_mamba_cache_blocks,
                    require_uniform_prefill=hf_config.get("model_type") == "mamba",
                    enable_prefix_caching=config.enable_prefix_caching,
                    nsa_owner_pool_epoch=(
                        model_engine.get_nsa_pool_epoch()
                        if model_engine.model_type == "videonsa"
                        else None
                    ),
                    chunked_prefill_size=config.chunked_prefill_size,
                    enable_mixed_batching=config.enable_mixed_batching,
                )
                if model_engine.model_type == "videonsa":
                    self.model_runner.bind_nsa_scheduler(self.scheduler)
                logger.info(f"Using Paged KV Cache with num_blocks={config.num_blocks}")
                if has_mamba_cache:
                    logger.info(
                        "Using Mamba cache with num_blocks=%s, zero_state_index=0",
                        num_mamba_cache_blocks,
                    )
                    self._bind_mamba_state_copier()
            else:
                raise ValueError(f"Unsupported cache_type: {config.cache_type}")

        self.cache_type = config.cache_type

        eos_token_ids = self.model_runner.eos_token_id
        if isinstance(eos_token_ids, int):
            eos_token_ids = [eos_token_ids]
        if not eos_token_ids:
            tokenizer_eos = getattr(self.tokenizer, "eos_token_id", None)
            eos_token_ids = [] if tokenizer_eos is None else [tokenizer_eos]
        self.eos_token_ids = eos_token_ids

        logger.info(
            f"LLMEngine initialized with model at {config.model_path} "
            f"on device {config.device}, "
            f"enable_graph={config.enable_graph}"
        )

    def _bind_mamba_state_copier(self):
        """Give the scheduler the engine row-copy callback.

        Snapshots save/restore one state pool row per layer through the
        engine: each TP rank holds a shard of the state heads on its own
        device and copies the same row pair locally. Row indexing (the
        snapshot tail-row conversion) lives in the scheduler's snapshot
        manager; the callback is copy_mamba_state(src_row, dst_row)."""
        self.scheduler.mamba_state_copier = (
            self.model_runner.model_engine.copy_mamba_state
        )

    def add_request(self, request: InferenceRequest):
        """Add a request to the scheduler."""
        if _v4_profile in ("channel_int8", "packed_int4"):
            mtp_runner = getattr(self.model_runner, "deepseek_v4_mtp_runner", None)
            if mtp_runner is not None:
                if mtp_runner.failed:
                    raise RuntimeError(
                        "classic DeepSeek V4 MTP must be closed after a failed step"
                    )
                mtp_runner.validate_request(request)
                if request.sampling_params.max_tokens == 0:
                    self._finish_empty_mtp_request(request)
                    return
            elif request.sampling_params.do_sample or (
                request.sampling_params.presence_penalty,
                request.sampling_params.frequency_penalty,
                request.sampling_params.repetition_penalty,
            ) != (0, 0, 1):
                raise ValueError(
                    "explicit do_sample and sampling penalties require classic MTP"
                )
        self.scheduler.add_request(request)

    def check_request_budget(self, prompt_len: int, max_tokens: int) -> None:
        """Reject requests whose worst case can never be admitted (the
        paged cache has no preemption). Shared by the offline path so
        LLM.generate fails fast with the same vLLM-style error."""
        max_request_tokens = getattr(self, "_max_request_tokens", None)
        if (
            max_request_tokens is not None
            and prompt_len + max_tokens > max_request_tokens
        ):
            raise RequestBudgetError(
                f"This model's maximum context length is "
                f"{max_request_tokens} tokens. However, you requested "
                f"{prompt_len} input tokens plus "
                f"{max_tokens} output tokens "
                f"({prompt_len + max_tokens} in total), which exceeds the limit. "
                f"Please reduce the length of the input prompt or max_tokens."
            )

    if _v4_profile in ("channel_int8", "packed_int4"):

        @staticmethod
        def _finish_empty_mtp_request(request: InferenceRequest) -> None:
            # This request never owns a scheduler slot, block table or native state.
            with request._terminal_lock:
                if (
                    request._paged_submitted
                    or request.status != RequestStatus.WAITING
                    or request.is_aborted()
                ):
                    raise ValueError("classic MTP requires a new waiting request")
                if request._output_queue is not None:
                    request.output_queue.sync_q.put_nowait(
                        TokenOutput(
                            request_id=request.request_id,
                            token_id=-1,
                            token_text="",
                            finished=True,
                            finish_reason=FinishReason.LENGTH,
                        )
                    )
                request.mark_finished(FinishReason.LENGTH)

    def close(self):
        self.model_runner.close()

    @contextmanager
    def _prompt_cache(self, length: int):
        """Borrow unpublished KV pages for one scoring prefill under _model_lock."""
        if self.cache_type != "paged":
            yield {}
            return
        manager = self.scheduler.cache_manager
        allocation = manager.allocate_slots(length)
        if allocation is None:
            raise RequestBudgetError("Insufficient paged KV cache for prompt scoring")
        table, slots = allocation
        try:
            yield {
                "block_tables": infinicore.from_list([table], dtype=infinicore.int32),
                "slot_mapping": infinicore.from_list(slots, dtype=infinicore.int64),
            }
        finally:
            manager.free_blocks(table)

    def prompt_logprobs(self, prompt: Union[str, List[int]]) -> dict:
        """Return teacher-forced log probabilities for a prompt.

        The first token has no conditioning context and is reported as None,
        matching the OpenAI completions ``token_logprobs`` convention.
        """
        token_ids = (
            self.tokenizer.encode(prompt, add_special_tokens=False)
            if isinstance(prompt, str)
            else prompt
        )
        if len(token_ids) < 2:
            raise RequestBudgetError("prompt must tokenize to at least two tokens")
        if len(token_ids) > self.config.max_cache_len:
            raise RequestBudgetError("prompt exceeds the engine maximum cache length")

        self.check_request_budget(len(token_ids), 0)
        input_ids = infinicore.from_list([token_ids], dtype=infinicore.int64)
        position_ids = infinicore.from_list(
            [list(range(len(token_ids)))], dtype=infinicore.int64
        )
        past_lengths = infinicore.from_list([0], dtype=infinicore.int32)
        total_lengths = infinicore.from_list([len(token_ids)], dtype=infinicore.int32)
        cu_seqlens = infinicore.from_list([0, len(token_ids)], dtype=infinicore.int32)
        input_offsets = infinicore.from_list(
            [0, len(token_ids)], dtype=infinicore.int32
        )

        with self._model_lock, self._prompt_cache(len(token_ids)) as cache:
            output = self.model_runner.model_engine.forward_raw(
                input_ids,
                position_ids=position_ids,
                past_kv_lengths=past_lengths,
                total_kv_lengths=total_lengths,
                input_offsets=input_offsets,
                cu_seqlens=cu_seqlens,
                sample_all_positions=True,
                **cache,
            )
            logits = self._logits_to_numpy(output["logits"])
        token_logprobs = self._prompt_logprobs(logits, token_ids)
        return {
            "token_ids": token_ids,
            "token_logprobs": token_logprobs,
            "prompt_tokens": len(token_ids),
        }

    def _logits_to_numpy(self, tensor) -> np.ndarray:
        """Copy an InfiniCore logits tensor to a float32 NumPy array."""
        cpu = tensor.to(infinicore.device("cpu", 0))
        if cpu.dtype == infinicore.bfloat16:
            raw = np.empty(cpu.shape, dtype=np.uint16)
            if raw.nbytes:
                ctypes.memmove(raw.ctypes.data, cpu.data_ptr(), raw.nbytes)
            bits = raw.astype(np.uint32) << 16
            return bits.view(np.float32)
        return np.asarray(cpu.to_numpy(), dtype=np.float32)

    @staticmethod
    def _prompt_logprobs(logits: np.ndarray, token_ids: list[int]) -> list:
        """Compute log probabilities for tokens 1..N from causal logits."""
        rows = logits[0, :-1, :]
        targets = np.asarray(token_ids[1:], dtype=np.int64)
        max_logits = np.max(rows, axis=-1, keepdims=True)
        shifted = np.exp(rows - max_logits)
        log_z = max_logits + np.log(np.sum(shifted, axis=-1, keepdims=True))
        target_logits = np.take_along_axis(rows, targets[:, None], axis=-1).squeeze(-1)
        values = target_logits - log_z.squeeze(-1)
        return [None] + values.tolist()

    def _on_static_scheduler_abort(self, req: InferenceRequest) -> None:
        # The async queue owns both the terminal reason and final output.
        # A standalone synchronous engine has no such queue.
        if not self._async_abort_owner:
            _finalize_aborted_request(req, FinishReason.CANCELED)

    if _v4_profile in ("channel_int8", "packed_int4"):

        def _on_scheduler_abort(self, req: InferenceRequest) -> None:
            with req._terminal_lock:
                # Preserve the async queue's terminal reason once it owns the abort.
                # Classic MTP also permits a caller to abort the request directly.
                if not self._async_abort_owner or (
                    self.config.enable_deepseek_v4_mtp and not req._abort_enqueued
                ):
                    _finalize_aborted_request(req, FinishReason.CANCELED)

    def step(self) -> bool:
        """Run one inference step.

        Returns:
            Whether work was scheduled or a KV transfer completed. Token
            outputs are published to request queues before step() returns.
        """
        # Scoring can run on an HTTP worker. Serialize its page leases with
        # scheduling and retirement, including the parts outside model forward.
        with self._model_lock:
            return self._step_locked()

    def _step_locked(self) -> bool:
        if _v4_profile in ("channel_int8", "packed_int4"):
            mtp_runner = getattr(self.model_runner, "deepseek_v4_mtp_runner", None)
            if mtp_runner is None:
                return self._step()
            if mtp_runner.failed:
                raise RuntimeError(
                    "classic DeepSeek V4 MTP must be closed after a failed step"
                )
            try:
                mtp_runner.retire()
                did_work = self._step(mtp_runner)
                # Scheduling can consume a canceled running owner without producing
                # a model batch. Retire that owner before any new prefill.
                mtp_runner.retire()
                return did_work
            except BaseException:
                mtp_runner.failed = True
                if not self._async_abort_owner:
                    # Notification and resource retirement are distinct. Preserve
                    # the first error and keep unresolved cache ownership in place.
                    try:
                        self.scheduler.notify_failed_requests(self._notify_mtp_failure)
                    except Exception:
                        logger.exception("Failed to notify classic MTP requests")
                raise
        elif _v4_profile == "dynamic_offset":
            # Schedule the next unit of work, which may be model execution,
            # connector control metadata, or both.
            step_timing = os.environ.get("INFINILM_STEP_TIMING") == "1"
            step_started = time.perf_counter()
            scheduler_output = self.scheduler.schedule()
            schedule_finished = time.perf_counter()
            if scheduler_output is None:
                if step_timing:
                    logger.info(
                        "step timing: idle schedule_ms=%.3f",
                        (schedule_finished - step_started) * 1000,
                    )
                return False

            requests = tuple(scheduler_output.scheduled_requests)
            request_ids = tuple(req.request_id for req in requests)
            computed_lengths = tuple(req.get_total_length() for req in requests)
            generations = tuple(req._static_cache_lease_generation for req in requests)
            physical_rows = (
                tuple(scheduler_output.physical_rows)
                if hasattr(scheduler_output, "physical_rows")
                else None
            )
            if (
                len({id(req) for req in requests}) != len(requests)
                or len(set(request_ids)) != len(request_ids)
                or scheduler_output.num_requests != len(requests)
            ):
                raise RuntimeError("scheduled batch has conflicting request identity")
            with self._model_lock:
                runner_output = self.model_runner.execute_model(scheduler_output)
            model_finished = time.perf_counter()
            # Validate the entire returned batch before connector, KV, token or queue
            # consumption. Native writes/SPEC reservation commits already happened.
            if (
                tuple(runner_output.req_ids) != request_ids
                or (
                    tuple(scheduler_output.physical_rows)
                    if hasattr(scheduler_output, "physical_rows")
                    else None
                )
                != physical_rows
                or len(scheduler_output.scheduled_requests) != len(requests)
                or any(
                    actual is not expected
                    for actual, expected in zip(
                        scheduler_output.scheduled_requests, requests
                    )
                )
                or any(
                    req.request_id != rid or req.get_total_length() != length
                    for req, rid, length in zip(requests, request_ids, computed_lengths)
                )
            ):
                raise RuntimeError(
                    "model output does not match its scheduled request snapshot"
                )
            sampled_token_ids = self._validate_sampled_token_ids(
                requests, runner_output.sampled_token_ids
            )
            self.scheduler.accept_model_output(requests, generations, physical_rows)
            self.scheduler.update_from_output(runner_output)
            scheduler_update_finished = time.perf_counter()
            self._update_requests(requests, sampled_token_ids)
            update_finished = time.perf_counter()
            if step_timing:
                logger.info(
                    "step timing: schedule_ms=%.3f model_ms=%.3f scheduler_ms=%.3f request_ms=%.3f total_ms=%.3f",
                    (schedule_finished - step_started) * 1000,
                    (model_finished - schedule_finished) * 1000,
                    (scheduler_update_finished - model_finished) * 1000,
                    (update_finished - scheduler_update_finished) * 1000,
                    (update_finished - step_started) * 1000,
                )

            # Return False (no immediate work) only when no requests were scheduled
            # and no KV transfers completed in this step.
            if not scheduler_output.scheduled_requests:
                if not runner_output.kv_connector_output or (
                    not getattr(
                        runner_output.kv_connector_output, "finished_sending", None
                    )
                    and not getattr(
                        runner_output.kv_connector_output, "finished_recving", None
                    )
                ):
                    return False

            return True
        else:
            # Schedule the next unit of work, which may be model execution,
            # connector control metadata, or both.
            scheduler_output = self.scheduler.schedule()
            if scheduler_output is None:
                return False

            requests = tuple(scheduler_output.scheduled_requests)
            request_ids = tuple(req.request_id for req in requests)
            computed_lengths = tuple(req.get_total_length() for req in requests)
            generations = tuple(req._static_cache_lease_generation for req in requests)
            physical_rows = (
                tuple(scheduler_output.physical_rows)
                if hasattr(scheduler_output, "physical_rows")
                else None
            )
            if (
                len({id(req) for req in requests}) != len(requests)
                or len(set(request_ids)) != len(request_ids)
                or scheduler_output.num_requests != len(requests)
            ):
                raise RuntimeError("scheduled batch has conflicting request identity")
            with self._model_lock:
                runner_output = self.model_runner.execute_model(scheduler_output)
            # Validate the entire returned batch before connector, KV, token or queue
            # consumption. Native writes/SPEC reservation commits already happened.
            if (
                tuple(runner_output.req_ids) != request_ids
                or (
                    tuple(scheduler_output.physical_rows)
                    if hasattr(scheduler_output, "physical_rows")
                    else None
                )
                != physical_rows
                or len(scheduler_output.scheduled_requests) != len(requests)
                or any(
                    actual is not expected
                    for actual, expected in zip(
                        scheduler_output.scheduled_requests, requests
                    )
                )
                or any(
                    req.request_id != rid or req.get_total_length() != length
                    for req, rid, length in zip(requests, request_ids, computed_lengths)
                )
            ):
                raise RuntimeError(
                    "model output does not match its scheduled request snapshot"
                )
            sampled_token_ids = self._validate_sampled_token_ids(
                requests, runner_output.sampled_token_ids
            )
            self.scheduler.accept_model_output(requests, generations, physical_rows)
            self.scheduler.update_from_output(runner_output)
            self._update_requests(requests, sampled_token_ids)

            # Return False (no immediate work) only when no requests were scheduled
            # and no KV transfers completed in this step.
            if not scheduler_output.scheduled_requests:
                if not runner_output.kv_connector_output or (
                    not getattr(
                        runner_output.kv_connector_output, "finished_sending", None
                    )
                    and not getattr(
                        runner_output.kv_connector_output, "finished_recving", None
                    )
                ):
                    return False

            return True

    if _v4_profile in ("channel_int8", "packed_int4"):

        @staticmethod
        def _notify_mtp_failure(req: InferenceRequest) -> None:
            reason = FinishReason.CANCELED if req.is_aborted() else FinishReason.ERROR
            _finalize_aborted_request(req, reason)

        def _step(self, mtp_runner=None) -> bool:
            # Schedule the next unit of work, which may be model execution,
            # connector control metadata, or both.
            scheduler_output = self.scheduler.schedule()
            if scheduler_output is None:
                return False

            requests = tuple(scheduler_output.scheduled_requests)
            if mtp_runner is not None:
                aborted = []
                for req in requests:
                    if req.is_aborted():
                        self._on_scheduler_abort(req)
                        if req.is_finished():
                            aborted.append(req)
                if aborted:
                    self.scheduler.complete_requests(aborted)
                    requests = tuple(req for req in requests if req not in aborted)
                    if not requests:
                        return True
                    mtp_runner.retire()
                    scheduler_output.scheduled_requests = list(requests)
                    scheduler_output.num_requests = len(requests)
            request_ids = tuple(req.request_id for req in requests)
            computed_lengths = tuple(req.get_total_length() for req in requests)
            generations = tuple(req._static_cache_lease_generation for req in requests)
            physical_rows = (
                tuple(scheduler_output.physical_rows)
                if hasattr(scheduler_output, "physical_rows")
                else None
            )
            if (
                len({id(req) for req in requests}) != len(requests)
                or len(set(request_ids)) != len(request_ids)
                or scheduler_output.num_requests != len(requests)
            ):
                raise RuntimeError("scheduled batch has conflicting request identity")
            with self._model_lock:
                runner_output = self.model_runner.execute_model(scheduler_output)
            # Validate the entire returned batch before connector, KV, token or queue
            # consumption. Native writes/SPEC reservation commits already happened.
            if (
                tuple(runner_output.req_ids) != request_ids
                or (
                    tuple(scheduler_output.physical_rows)
                    if hasattr(scheduler_output, "physical_rows")
                    else None
                )
                != physical_rows
                or len(scheduler_output.scheduled_requests) != len(requests)
                or any(
                    actual is not expected
                    for actual, expected in zip(
                        scheduler_output.scheduled_requests, requests
                    )
                )
                or any(
                    req.request_id != rid or req.get_total_length() != length
                    for req, rid, length in zip(requests, request_ids, computed_lengths)
                )
            ):
                raise RuntimeError(
                    "model output does not match its scheduled request snapshot"
                )
            sampled_token_ids = self._validate_sampled_token_ids(
                requests, runner_output.sampled_token_ids
            )
            self.scheduler.accept_model_output(requests, generations, physical_rows)
            self.scheduler.update_from_output(runner_output)
            self._update_requests(
                requests, sampled_token_ids, finalize_abort=mtp_runner is not None
            )

            # Return False (no immediate work) only when no requests were scheduled
            # and no KV transfers completed in this step.
            if not scheduler_output.scheduled_requests:
                if not runner_output.kv_connector_output or (
                    not getattr(
                        runner_output.kv_connector_output, "finished_sending", None
                    )
                    and not getattr(
                        runner_output.kv_connector_output, "finished_recving", None
                    )
                ):
                    return False

            return True

    @staticmethod
    def _validate_sampled_token_ids(requests, sampled_token_ids):
        """Freeze all rows before any returned-output consumer mutation."""
        if not isinstance(sampled_token_ids, (list, tuple)):
            raise RuntimeError("model output requires a token row sequence")
        if len(requests) != len(sampled_token_ids):
            raise RuntimeError(
                "model output count does not match the scheduled request count: "
                f"requests={len(requests)}, outputs={len(sampled_token_ids)}"
            )
        rows = []
        for row in sampled_token_ids:
            if isinstance(row, (list, tuple)):
                # Empty rows are legal on the existing speculative remaining path.
                frozen = tuple(row)
                if any(type(token) is not int or token < 0 for token in frozen):
                    raise RuntimeError(
                        "model output requires non-negative integer token IDs"
                    )
                rows.append(frozen)
            elif type(row) is int and row >= 0:
                rows.append(row)
            else:
                raise RuntimeError(
                    "model output requires non-negative integer token IDs"
                )
        return tuple(rows)

    if _v4_profile in ("channel_int8", "packed_int4"):

        def _update_requests(
            self,
            requests: List[InferenceRequest],
            sampled_token_ids: list[int | list[int]],
            *,
            finalize_abort: bool = False,
        ) -> None:
            """Apply sampled tokens and publish their target-model KV boundary."""
            # _step has already validated and frozen every output row.
            for req, token_ids in zip(requests, sampled_token_ids):
                # A chunked prefill step computes prompt tokens only;
                # its sampled row predicts a mid-prompt position and is
                # discarded. Advance the computed boundary to the chunk
                # end; the request resumes prefill from there.
                if req.chunked_prefill_pending:
                    if req.is_aborted():
                        logger.info(
                            f"Request {req.request_id} aborted by client, skipping update"
                        )
                        self._on_scheduler_abort(req)
                        continue
                    req.num_computed_tokens = (
                        req.num_local_cached_tokens + req.num_scheduled_tokens
                    )
                    self.scheduler.commit_computed_tokens(req, req.num_computed_tokens)
                    continue
                # The model successfully consumed the request's current logical tokens.
                # Commit this boundary before observing a concurrent client abort.
                pre_output_computed_tokens = req.get_total_length()
                self.scheduler.commit_computed_tokens(req, pre_output_computed_tokens)

                if req.is_aborted():
                    logger.info(
                        f"Request {req.request_id} aborted by client, skipping update"
                    )
                    self._on_scheduler_abort(req)
                    continue

                if isinstance(token_ids, (list, tuple)):
                    num_computed_output_tokens = max(len(token_ids) - 1, 0)
                else:
                    num_computed_output_tokens = 0
                    token_ids = [token_ids]

                text_stops = (
                    req.sampling_params.stop
                    if self.config.enable_deepseek_v4_mtp
                    else ()
                )
                num_appended_tokens = 0
                for token_id in token_ids:
                    # Decode a prospective token without changing request state.
                    # Abort finalization may run while tokenizer.decode executes.
                    with req._terminal_lock:
                        if req.is_finished() or req.is_aborted():
                            break
                        pending_tokens = list(
                            req.generated_token_ids[req._token_decode_offset :]
                        ) + [token_id]
                    delta = self._decode_generated_piece(pending_tokens)
                    holds_back = bool(delta) and delta.endswith("\ufffd")

                    # Token, text, finish reason, and output form one commit.
                    # A concurrent abort wins if registered before this lock;
                    # otherwise the normal final output wins.
                    with req._terminal_lock:
                        if req.is_finished() or req.is_aborted():
                            logger.info(
                                "Request %s aborted before publishing token",
                                req.request_id,
                            )
                            break
                        req.append_generated_token_id(token_id)
                        num_appended_tokens += 1
                        last_committed_text = req.generated_text
                        if not holds_back:
                            req.generated_text = last_committed_text + delta
                            req._token_decode_offset = len(req.generated_token_ids)
                        pending_text = (
                            delta.rstrip("\ufffd") if holds_back and text_stops else ""
                        )
                        is_finished = self._check_request_finished(
                            req, token_id, pending_text=pending_text
                        )
                        if is_finished and req.finish_reason == FinishReason.EOS_TOKEN:
                            req.generated_text = last_committed_text
                        # vLLM-style replacement character handling is primarily
                        # relevant for streaming. Offline requests have no queue.
                        if req._output_queue is None:
                            if is_finished:
                                req.mark_finished(req.finish_reason)
                        else:
                            # Keep the detokenizer and scheduler on the token clock.
                            # A non-streaming completion reads accumulated deltas
                            # only. Preserve the first and terminal notifications
                            # and wake its disconnect check at least every 100 ms
                            # while tokens are being generated.
                            if (
                                not is_finished
                                and num_appended_tokens < len(token_ids)
                                and getattr(req, "_stream_by_step", False)
                            ):
                                continue
                            notice = getattr(req, "_next_completion_notice", None)
                            if notice is not None and not is_finished:
                                now = time.monotonic()
                                if now < notice:
                                    continue
                                req._next_completion_notice = now + 0.1
                            text_end = len(req.generated_text)
                            if text_stops and not is_finished:
                                text_end = _stable_text_end(
                                    req.generated_text, text_stops
                                )
                            if (
                                holds_back
                                and not is_finished
                                and not getattr(req, "_stream_by_step", False)
                            ):
                                token_text = ""
                            else:
                                token_text = req.generated_text[
                                    req._text_output_offset : text_end
                                ]
                                if token_text:
                                    req._text_output_offset = text_end

                            output = TokenOutput(
                                request_id=req.request_id,
                                token_id=token_id,
                                token_text=token_text,
                                finished=is_finished,
                                finish_reason=req.finish_reason
                                if is_finished
                                else None,
                                generated_text=req.generated_text[:text_end],
                            )
                            # Queue delivery and terminal state share one commit
                            # boundary. A failed put must stop this step, not leave
                            # a FINISHED request without its final notification.
                            req.output_queue.sync_q.put_nowait(output)
                            if is_finished:
                                req.mark_finished(req.finish_reason)

                post_output_computed_tokens = pre_output_computed_tokens + min(
                    num_appended_tokens,
                    num_computed_output_tokens,
                )
                if post_output_computed_tokens > pre_output_computed_tokens:
                    self.scheduler.commit_computed_tokens(
                        req, post_output_computed_tokens
                    )
                if finalize_abort and req.is_aborted():
                    self._on_scheduler_abort(req)

            # A textual stop is discovered after verification. The finished MTP
            # owner retires all of its private KV, including any unissued suffix
            # verified by that step. Prefix caching is disabled for classic MTP.
            self.scheduler.complete_requests(requests)

        def _decode_generated_piece(self, pending_tokens):
            decoder = self.tokenizer.decode
            if len(pending_tokens) != 1 or not (
                self.config.enable_deepseek_v4_mtp or _v4_profile == "packed_int4"
            ):
                return decoder(pending_tokens)
            if decoder != self._piece_decoder:
                self._token_pieces.clear()
                self._piece_decoder = decoder
            token = pending_tokens[0]
            piece = self._token_pieces.get(token)
            if piece is None:
                piece = decoder(pending_tokens)
                if len(self._token_pieces) == 4096:
                    self._token_pieces.pop(next(iter(self._token_pieces)))
                self._token_pieces[token] = piece
            return piece

        def _check_request_finished(
            self, req: InferenceRequest, token_id: int, *, pending_text: str = ""
        ) -> bool:
            """Check if request generation is finished."""
            if (
                req.sampling_params.stop_token_ids
                and self.config.enable_deepseek_v4_mtp
                and token_id in req.sampling_params.stop_token_ids
            ):
                req.finish_reason = FinishReason.EOS_TOKEN
                return True
            if not req.sampling_params.ignore_eos:
                # Check EOS token - only stop if ignore_eos is False
                eos_ids = req.eos_token_ids or self.eos_token_ids
                if eos_ids and token_id in eos_ids:
                    req.finish_reason = FinishReason.EOS_TOKEN
                    return True

            stop_strings = req.sampling_params.stop or []
            if self.config.enable_deepseek_v4_mtp:
                if stop_strings:
                    text = req.generated_text + pending_text
                    positions = [text.find(marker) for marker in stop_strings]
                    first = min((pos for pos in positions if pos >= 0), default=None)
                    if first is not None:
                        req.generated_text = text[:first]
                        req.finish_reason = FinishReason.STOP_STRING
                        return True
            elif not req.sampling_params.ignore_eos:
                # Preserve the ordinary engine's legacy suffix and ignore_eos rules.
                for stop_str in stop_strings:
                    if req.generated_text.endswith(stop_str):
                        req.generated_text = req.generated_text[: -len(stop_str)]
                        req.finish_reason = FinishReason.STOP_STRING
                        return True

            max_tokens = req.sampling_params.max_tokens
            if max_tokens and req.get_num_generated_tokens() >= max_tokens:
                req.finish_reason = FinishReason.LENGTH
                return True

            return False
    elif _v4_profile == "dynamic_offset":

        def _update_requests(
            self,
            requests: List[InferenceRequest],
            sampled_token_ids: list[int | list[int]],
        ) -> None:
            """Apply sampled tokens and publish their target-model KV boundary."""
            sampled_token_ids = self._validate_sampled_token_ids(
                requests, sampled_token_ids
            )
            for req, token_ids in zip(requests, sampled_token_ids):
                if req.kv_recompute_until is not None:
                    computed = req.num_local_cached_tokens + len(req.slot_mapping)
                    self.scheduler.commit_computed_tokens(req, computed)
                    req.num_computed_tokens = computed
                    if computed == req.kv_recompute_until:
                        req.kv_recompute_until = None
                    if req.is_aborted() and not self._async_abort_owner:
                        _finalize_aborted_request(req, FinishReason.CANCELED)
                    continue
                # A chunked prefill step computes prompt tokens only;
                # its sampled row predicts a mid-prompt position and is
                # discarded. Advance the computed boundary to the chunk
                # end; the request resumes prefill from there.
                if req.chunked_prefill_pending:
                    if req.is_aborted():
                        logger.info(
                            f"Request {req.request_id} aborted by client, skipping update"
                        )
                        if not self._async_abort_owner:
                            _finalize_aborted_request(req, FinishReason.CANCELED)
                        continue
                    req.num_computed_tokens = (
                        req.num_local_cached_tokens + req.num_scheduled_tokens
                    )
                    self.scheduler.commit_computed_tokens(req, req.num_computed_tokens)
                    continue
                # The model successfully consumed the request's current logical tokens.
                # Commit this boundary before observing a concurrent client abort.
                pre_output_computed_tokens = req.get_total_length()
                self.scheduler.commit_computed_tokens(req, pre_output_computed_tokens)

                if req.is_aborted():
                    logger.info(
                        f"Request {req.request_id} aborted by client, skipping update"
                    )
                    if not self._async_abort_owner:
                        _finalize_aborted_request(req, FinishReason.CANCELED)
                    continue

                if isinstance(token_ids, (list, tuple)):
                    num_computed_output_tokens = max(len(token_ids) - 1, 0)
                else:
                    num_computed_output_tokens = 0
                    token_ids = [token_ids]

                num_appended_tokens = 0
                for token_id in token_ids:
                    # Decode a prospective token without changing request state.
                    # Abort finalization may run while tokenizer.decode executes.
                    with req._terminal_lock:
                        if req.is_finished() or req.is_aborted():
                            break
                        pending_tokens = list(
                            req.generated_token_ids[req._token_decode_offset :]
                        ) + [token_id]
                    if len(pending_tokens) == 1 and getattr(
                        self.scheduler, "enable_deepseek_v4_cache", False
                    ):
                        cache = getattr(self, "_v4_decoded_tokens", None)
                        if cache is None or cache[0] is not self.tokenizer:
                            self._v4_decoded_tokens = cache = (self.tokenizer, {})
                        delta = cache[1].get(token_id)
                        if delta is None:
                            delta = self.tokenizer.decode(pending_tokens)
                            if len(cache[1]) >= 8192:
                                cache[1].clear()
                            cache[1][token_id] = delta
                    else:
                        delta = self.tokenizer.decode(pending_tokens)
                    holds_back = bool(delta) and delta.endswith("\ufffd")

                    # Token, text, finish reason, and output form one commit.
                    # A concurrent abort wins if registered before this lock;
                    # otherwise the normal final output wins.
                    with req._terminal_lock:
                        if req.is_finished() or req.is_aborted():
                            logger.info(
                                "Request %s aborted before publishing token",
                                req.request_id,
                            )
                            break
                        req.append_generated_token_id(token_id)
                        num_appended_tokens += 1
                        last_committed_text = req.generated_text
                        if not holds_back:
                            req.generated_text = last_committed_text + delta
                            req._token_decode_offset = len(req.generated_token_ids)
                        is_finished = self._check_request_finished(req, token_id)
                        if is_finished and req.finish_reason == FinishReason.EOS_TOKEN:
                            req.generated_text = last_committed_text
                        # vLLM-style replacement character handling is primarily
                        # relevant for streaming. Offline requests have no queue.
                        if req._output_queue is None:
                            if is_finished:
                                req.mark_finished(req.finish_reason)
                        else:
                            if holds_back and not is_finished:
                                token_text = ""
                            else:
                                token_text = req.generated_text[
                                    req._text_output_offset :
                                ]
                                if token_text:
                                    req._text_output_offset = len(req.generated_text)

                            output = TokenOutput(
                                request_id=req.request_id,
                                token_id=token_id,
                                token_text=token_text,
                                finished=is_finished,
                                finish_reason=req.finish_reason
                                if is_finished
                                else None,
                                generated_text=req.generated_text,
                            )
                            # Queue delivery and terminal state share one commit
                            # boundary. A failed put must stop this step, not leave
                            # a FINISHED request without its final notification.
                            req.output_queue.sync_q.put_nowait(output)
                            if is_finished:
                                req.mark_finished(req.finish_reason)

                post_output_computed_tokens = pre_output_computed_tokens + min(
                    num_appended_tokens,
                    num_computed_output_tokens,
                )
                if post_output_computed_tokens > pre_output_computed_tokens:
                    self.scheduler.commit_computed_tokens(
                        req, post_output_computed_tokens
                    )

            self.scheduler.complete_requests(requests)

        def _check_request_finished(self, req: InferenceRequest, token_id: int) -> bool:
            """Check if request generation is finished."""
            if not req.sampling_params.ignore_eos:
                # Check EOS token - only stop if ignore_eos is False
                eos_ids = req.eos_token_ids or self.eos_token_ids
                if eos_ids and token_id in eos_ids:
                    req.finish_reason = FinishReason.EOS_TOKEN
                    return True

                # While ignoring EOS, stop strings are also ignored to avoid requiring additional arguments for benchmarking.
                # Check stop strings
                # Remove stop string from generated_text if STOP_STRING is the finishing reason
                stop_strings = req.sampling_params.stop or []
                for stop_str in stop_strings:
                    if req.generated_text.endswith(stop_str):
                        req.generated_text = req.generated_text[: -len(stop_str)]
                        req.finish_reason = FinishReason.STOP_STRING
                        return True

            max_tokens = req.sampling_params.max_tokens
            if max_tokens and req.get_num_generated_tokens() >= max_tokens:
                req.finish_reason = FinishReason.LENGTH
                return True

            return False
    else:

        def _update_requests(
            self,
            requests: List[InferenceRequest],
            sampled_token_ids: list[int | list[int]],
        ) -> None:
            """Apply sampled tokens and publish their target-model KV boundary."""
            sampled_token_ids = self._validate_sampled_token_ids(
                requests, sampled_token_ids
            )
            for req, token_ids in zip(requests, sampled_token_ids):
                # A chunked prefill step computes prompt tokens only;
                # its sampled row predicts a mid-prompt position and is
                # discarded. Advance the computed boundary to the chunk
                # end; the request resumes prefill from there.
                if req.chunked_prefill_pending:
                    if req.is_aborted():
                        logger.info(
                            f"Request {req.request_id} aborted by client, skipping update"
                        )
                        if not self._async_abort_owner:
                            _finalize_aborted_request(req, FinishReason.CANCELED)
                        continue
                    req.num_computed_tokens = (
                        req.num_local_cached_tokens + req.num_scheduled_tokens
                    )
                    self.scheduler.commit_computed_tokens(req, req.num_computed_tokens)
                    continue
                # The model successfully consumed the request's current logical tokens.
                # Commit this boundary before observing a concurrent client abort.
                pre_output_computed_tokens = req.get_total_length()
                self.scheduler.commit_computed_tokens(req, pre_output_computed_tokens)

                if req.is_aborted():
                    logger.info(
                        f"Request {req.request_id} aborted by client, skipping update"
                    )
                    if not self._async_abort_owner:
                        _finalize_aborted_request(req, FinishReason.CANCELED)
                    continue

                if isinstance(token_ids, (list, tuple)):
                    num_computed_output_tokens = max(len(token_ids) - 1, 0)
                else:
                    num_computed_output_tokens = 0
                    token_ids = [token_ids]

                num_appended_tokens = 0
                # Only buffer a partial UTF-8 code point. A replacement
                # character may itself be a valid decoded output.
                incremental = _v4_profile == "dspark" or (
                    _v4_profile == "block_fp8"
                    and getattr(self.processor, "byte_pieces", None) is not None
                )
                for token_id in token_ids:
                    if incremental:
                        if req.is_finished() or req.is_aborted():
                            break
                        delta = self.processor.decode_piece(req, token_id)
                        holds_back = False
                    elif getattr(self.processor, "fm9g_decode_stream", False):
                        # The FM9G decoder strips the first space of a sequence.
                        # Keep that boundary per request and buffer UTF-8 fragments.
                        if req.is_finished() or req.is_aborted():
                            break
                        if not hasattr(req, "_fm9g_stream"):
                            from tokenizers.decoders import DecodeStream

                            req._fm9g_stream = DecodeStream(skip_special_tokens=False)
                        piece = req._fm9g_stream.step(
                            self.tokenizer.backend_tokenizer, int(token_id)
                        )
                        delta = piece or ""
                        holds_back = piece is None
                    else:
                        # Decode a prospective token without changing request state.
                        # Abort finalization may run while tokenizer.decode executes.
                        with req._terminal_lock:
                            if req.is_finished() or req.is_aborted():
                                break
                            pending_tokens = list(
                                req.generated_token_ids[req._token_decode_offset :]
                            ) + [token_id]
                        # Cache only decoding of already emitted single vocabulary
                        # pieces. Incomplete UTF-8 spans still need the full sequence.
                        if (_v4_profile == "block_fp8" or hasattr(req, "_local_notice6")) and len(pending_tokens) == 1:
                            decoder = self.tokenizer.decode
                            cache = getattr(self, "_v4_decoded_tokens", None)
                            if cache is None or cache[0] != decoder:
                                self._v4_decoded_tokens = cache = (decoder, {})
                            delta = cache[1].get(token_id)
                            if delta is None:
                                delta = decoder(pending_tokens)
                                if len(cache[1]) >= 8192:
                                    cache[1].clear()
                                cache[1][token_id] = delta
                        else:
                            delta = self.tokenizer.decode(pending_tokens)
                        holds_back = bool(delta) and delta.endswith("\ufffd")

                    # Token, text, finish reason, and output form one commit.
                    # A concurrent abort wins if registered before this lock;
                    # otherwise the normal final output wins.
                    with req._terminal_lock:
                        if req.is_finished() or req.is_aborted():
                            logger.info(
                                "Request %s aborted before publishing token",
                                req.request_id,
                            )
                            break
                        req.append_generated_token_id(token_id)
                        num_appended_tokens += 1
                        last_committed_text = req.generated_text
                        if not holds_back:
                            req.generated_text = last_committed_text + delta
                            req._token_decode_offset = len(req.generated_token_ids)
                        is_finished = self._check_request_finished(req, token_id)
                        if is_finished and req.finish_reason == FinishReason.EOS_TOKEN:
                            req.generated_text = last_committed_text
                        if (
                            incremental
                            and is_finished
                            and req.finish_reason != FinishReason.STOP_STRING
                        ):
                            req.generated_text += req._text_decoder.decode(
                                b"", final=True
                            )
                        # vLLM-style replacement character handling is primarily
                        # relevant for streaming. Offline requests have no queue.
                        if req._output_queue is None:
                            if is_finished:
                                req.mark_finished(req.finish_reason)
                        else:
                            # A non-streaming HTTP consumer needs cumulative text,
                            # not a queue wake-up for each token. Keep first/last events
                            # and periodic disconnect checks. Never skip stop checks.
                            if hasattr(req, "_local_notice6") and not is_finished:
                                now = time.monotonic()
                                if now < req._local_notice6:
                                    continue
                                req._local_notice6 = now + 0.05
                            # HTTP text completions consume a delta per native
                            # step. Other consumers retain one event per token.
                            if (
                                getattr(req, "_stream_by_step", False)
                                and not is_finished
                                and num_appended_tokens < len(token_ids)
                            ):
                                continue
                            if holds_back and not is_finished:
                                token_text = ""
                            else:
                                token_text = req.generated_text[
                                    req._text_output_offset :
                                ]
                                if token_text:
                                    req._text_output_offset = len(req.generated_text)

                            output = TokenOutput(
                                request_id=req.request_id,
                                token_id=token_id,
                                token_text=token_text,
                                finished=is_finished,
                                finish_reason=req.finish_reason
                                if is_finished
                                else None,
                                generated_text=req.generated_text,
                            )
                            # Queue delivery and terminal state share one commit
                            # boundary. A failed put must stop this step, not leave
                            # a FINISHED request without its final notification.
                            req.output_queue.sync_q.put_nowait(output)
                            if is_finished:
                                req.mark_finished(req.finish_reason)

                post_output_computed_tokens = pre_output_computed_tokens + min(
                    num_appended_tokens,
                    num_computed_output_tokens,
                )
                if post_output_computed_tokens > pre_output_computed_tokens:
                    self.scheduler.commit_computed_tokens(
                        req, post_output_computed_tokens
                    )

            self.scheduler.complete_requests(requests)

        def _check_request_finished(self, req: InferenceRequest, token_id: int) -> bool:
            """Check if request generation is finished."""
            if not req.sampling_params.ignore_eos:
                # Check EOS token - only stop if ignore_eos is False
                eos_ids = req.eos_token_ids or self.eos_token_ids
                if eos_ids and token_id in eos_ids:
                    req.finish_reason = FinishReason.EOS_TOKEN
                    return True

                # While ignoring EOS, stop strings are also ignored to avoid requiring additional arguments for benchmarking.
                # Check stop strings
                # Remove stop string from generated_text if STOP_STRING is the finishing reason
                stop_strings = req.sampling_params.stop or []
                for stop_str in stop_strings:
                    if req.generated_text.endswith(stop_str):
                        req.generated_text = req.generated_text[: -len(stop_str)]
                        req.finish_reason = FinishReason.STOP_STRING
                        return True

            max_tokens = req.sampling_params.max_tokens
            if max_tokens and req.get_num_generated_tokens() >= max_tokens:
                req.finish_reason = FinishReason.LENGTH
                return True

            return False

    def tokenize(self, text: str) -> List[int]:
        """Tokenize text to token IDs."""
        if _v4_profile == "dspark":
            return self.tokenizer.backend_tokenizer.encode(
                text, add_special_tokens=False
            ).ids
        return self.tokenizer.encode(text)

    def detokenize(self, token_ids: List[int]) -> str:
        """Detokenize token IDs to text."""
        return self.tokenizer.decode(token_ids)

    def process(
        self,
        prompt,
        images,
        videos,
        audios,
        *,
        chat_messages=None,
        chat_template_kwargs=None,
        add_generation_prompt=True,
        **kwargs,
    ) -> dict:
        """Process the input prompt and media into final model inputs."""
        encode_chat = getattr(self.processor, "encode_chat_inputs", None)
        if (
            chat_messages is not None
            and not (images or videos or audios)
            and encode_chat
        ):
            return encode_chat(
                chat_messages,
                add_generation_prompt=add_generation_prompt,
                **(chat_template_kwargs or {}),
                **kwargs,
            )
        return self.processor(
            prompt, images=images, videos=videos, audios=audios, **kwargs
        )

    def apply_chat_template(
        self,
        messages: List[dict],
        add_generation_prompt: bool = True,
        chat_template_kwargs: Optional[dict] = None,
    ) -> str:
        """Apply chat template to messages."""
        chat_template_kwargs = chat_template_kwargs or {}
        return self.processor.apply_chat_template(
            conversation=messages,
            add_generation_prompt=add_generation_prompt,
            tokenize=False,
            **chat_template_kwargs,
        )


class LLM:
    """High-level LLM interface for batch generation."""

    if _v4_profile == "block_fp8":

        def __init__(
            self,
            model_path: str,
            draft_model_path: Optional[str] = None,
            num_draft_tokens: int = 4,
            device: str = "cuda",
            dtype: str = "float16",
            tensor_parallel_size: int = 1,
            pipeline_parallel_size: int = 1,
            pipeline_parallel_stage: int = 0,
            master_addr: str = "127.0.0.1",
            master_port: int = 29500,
            moe_ep_backend: str = "disabled",
            moe_ep_size: int = 1,
            cache_type: str = "paged",
            max_batch_size: int = 16,
            max_tokens: int = 4096,
            num_blocks: int = 512,
            block_size: int = 256,
            max_cache_len: int = 4096,
            temperature: float = 1.0,
            top_p: float = 0.8,
            top_k: int = 1,
            enable_graph: bool = False,
            attn_backend: str = "default",
            use_mla: bool = False,
            pre_transpose: bool = False,
            weight_load_mode: str = "async",
            skip_load: bool = False,
            enable_prefix_caching: bool = True,
            static_cache_capacity: int = 1,
            chunked_prefill_size: int = 0,
            enable_mixed_batching: bool = False,
            compilation_config: Optional[dict] = None,
            tp_parallel_lm_head: bool | None = None,
        ):
            """Initialize LLM.

            Args:
                model_path: Path to the model directory.
                device: Device type ('cpu', 'cuda', 'mlu', 'moore').
                dtype: Data type ('float16', 'bfloat16', 'float32').
                tensor_parallel_size: Number of devices for tensor parallelism.
                cache_type: Cache type ('paged' or 'static').
                max_batch_size: Maximum batch size (only for paged cache).
                static_cache_capacity: Static KV row capacity; separate prefills and batched decode.
                max_tokens: Default maximum tokens to generate.
                num_blocks: Number of KV cache blocks (only for paged cache).
                block_size: Size of each KV cache block (only for paged cache).
                max_cache_len: Maximum sequence length (only for static cache).
                temperature: Default sampling temperature.
                top_p: Default top-p sampling parameter.
                top_k: Default top-k sampling parameter.
                enable_graph: Whether to enable graph compiling.
                tp_parallel_lm_head: Override the model default for TP sharding of the LM head.
                compilation_config: Capture query-token sizes and limit, used with enable_graph.
                attn_backend: Attention backend to use ('default', 'flash-attn').
                use_mla: Whether to use DeepSeek V2 MLA attention when supported.
                weight_load_mode: Weight loading mode across tensor-parallel workers.
            """
            config = EngineConfig(
                model_path=model_path,
                draft_model_path=draft_model_path,
                num_draft_tokens=num_draft_tokens,
                device=device,
                dtype=dtype,
                tensor_parallel_size=tensor_parallel_size,
                pipeline_parallel_size=pipeline_parallel_size,
                pipeline_parallel_stage=pipeline_parallel_stage,
                master_addr=master_addr,
                master_port=master_port,
                moe_ep_backend=moe_ep_backend,
                moe_ep_size=moe_ep_size,
                cache_type=cache_type,
                max_batch_size=max_batch_size,
                static_cache_capacity=static_cache_capacity,
                chunked_prefill_size=chunked_prefill_size,
                enable_mixed_batching=enable_mixed_batching,
                compilation_config=compilation_config,
                max_tokens=max_tokens,
                num_blocks=num_blocks,
                block_size=block_size,
                max_cache_len=max_cache_len,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                enable_graph=enable_graph,
                attn_backend=attn_backend,
                use_mla=use_mla,
                pre_transpose=pre_transpose,
                tp_parallel_lm_head=tp_parallel_lm_head,
                weight_load_mode=weight_load_mode,
                skip_load=skip_load,
                enable_prefix_caching=enable_prefix_caching,
            )
            self.engine = LLMEngine(config)
            self.config = config
    elif _v4_profile in ("channel_int8", "packed_int4"):

        def __init__(
            self,
            model_path: str,
            draft_model_path: Optional[str] = None,
            num_draft_tokens: int = 4,
            device: str = "cuda",
            dtype: str = "float16",
            tensor_parallel_size: int = 1,
            pipeline_parallel_size: int = 1,
            pipeline_parallel_stage: int = 0,
            master_addr: str = "127.0.0.1",
            master_port: int = 29500,
            moe_ep_backend: str = "disabled",
            moe_ep_size: int = 1,
            cache_type: str = "paged",
            max_batch_size: int = 16,
            max_tokens: int = 4096,
            num_blocks: int = 512,
            block_size: int = 256,
            max_cache_len: int = 4096,
            temperature: float = 1.0,
            top_p: float = 0.8,
            top_k: int = 1,
            enable_graph: bool = False,
            attn_backend: str = "default",
            use_mla: bool = False,
            pre_transpose: bool = False,
            weight_load_mode: str = "async",
            skip_load: bool = False,
            enable_prefix_caching: bool = True,
            static_cache_capacity: int = 1,
            chunked_prefill_size: int = 0,
            enable_mixed_batching: bool = False,
            enable_deepseek_v4_mtp: bool = False,
            nextn_branch_draft_lengths: Optional[tuple[int, ...]] = None,
            nextn_branch_execution: str = "serial",
            tp_parallel_lm_head: bool | None = None,
        ):
            """Initialize LLM.

            Args:
                model_path: Path to the model directory.
                device: Device type ('cpu', 'cuda', 'mlu', 'moore').
                dtype: Data type ('float16', 'bfloat16', 'float32').
                tensor_parallel_size: Number of devices for tensor parallelism.
                cache_type: Cache type ('paged' or 'static').
                max_batch_size: Maximum batch size (only for paged cache).
                static_cache_capacity: Static KV row capacity; separate prefills and batched decode.
                max_tokens: Default maximum tokens to generate.
                num_blocks: Number of KV cache blocks (only for paged cache).
                block_size: Size of each KV cache block (only for paged cache).
                max_cache_len: Maximum sequence length (only for static cache).
                temperature: Default sampling temperature.
                top_p: Default top-p sampling parameter.
                top_k: Default top-k sampling parameter.
                enable_graph: Whether to enable graph compiling.
                tp_parallel_lm_head: Override the model default for TP sharding of the LM head.
                attn_backend: Attention backend to use ('default', 'flash-attn').
                use_mla: Whether to use DeepSeek V2 MLA attention when supported.
                weight_load_mode: Weight loading mode across tensor-parallel workers.
            """
            config = EngineConfig(
                model_path=model_path,
                draft_model_path=draft_model_path,
                num_draft_tokens=num_draft_tokens,
                device=device,
                dtype=dtype,
                tensor_parallel_size=tensor_parallel_size,
                pipeline_parallel_size=pipeline_parallel_size,
                pipeline_parallel_stage=pipeline_parallel_stage,
                master_addr=master_addr,
                master_port=master_port,
                moe_ep_backend=moe_ep_backend,
                moe_ep_size=moe_ep_size,
                cache_type=cache_type,
                max_batch_size=max_batch_size,
                static_cache_capacity=static_cache_capacity,
                chunked_prefill_size=chunked_prefill_size,
                enable_mixed_batching=enable_mixed_batching,
                enable_deepseek_v4_mtp=enable_deepseek_v4_mtp,
                nextn_branch_draft_lengths=nextn_branch_draft_lengths,
                nextn_branch_execution=nextn_branch_execution,
                max_tokens=max_tokens,
                num_blocks=num_blocks,
                block_size=block_size,
                max_cache_len=max_cache_len,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                enable_graph=enable_graph,
                attn_backend=attn_backend,
                use_mla=use_mla,
                pre_transpose=pre_transpose,
                tp_parallel_lm_head=tp_parallel_lm_head,
                weight_load_mode=weight_load_mode,
                skip_load=skip_load,
                enable_prefix_caching=enable_prefix_caching,
            )
            self.engine = LLMEngine(config)
            self.config = config
    else:

        def __init__(
            self,
            model_path: str,
            draft_model_path: Optional[str] = None,
            num_draft_tokens: int = 4,
            device: str = "cuda",
            dtype: str = "float16",
            tensor_parallel_size: int = 1,
            pipeline_parallel_size: int = 1,
            pipeline_parallel_stage: int = 0,
            master_addr: str = "127.0.0.1",
            master_port: int = 29500,
            moe_ep_backend: str = "disabled",
            moe_ep_size: int = 1,
            cache_type: str = "paged",
            max_batch_size: int = 16,
            max_tokens: int = 4096,
            num_blocks: int = 512,
            block_size: int = 256,
            max_cache_len: int = 4096,
            temperature: float = 1.0,
            top_p: float = 0.8,
            top_k: int = 1,
            enable_graph: bool = False,
            attn_backend: str = "default",
            use_mla: bool = False,
            pre_transpose: bool = False,
            weight_load_mode: str = "async",
            skip_load: bool = False,
            enable_prefix_caching: bool = True,
            static_cache_capacity: int = 1,
            chunked_prefill_size: int = 0,
            enable_mixed_batching: bool = False,
            tp_parallel_lm_head: bool | None = None,
        ):
            """Initialize LLM.

            Args:
                model_path: Path to the model directory.
                device: Device type ('cpu', 'cuda', 'mlu', 'moore').
                dtype: Data type ('float16', 'bfloat16', 'float32').
                tensor_parallel_size: Number of devices for tensor parallelism.
                cache_type: Cache type ('paged' or 'static').
                max_batch_size: Maximum batch size (only for paged cache).
                static_cache_capacity: Static KV row capacity; separate prefills and batched decode.
                max_tokens: Default maximum tokens to generate.
                num_blocks: Number of KV cache blocks (only for paged cache).
                block_size: Size of each KV cache block (only for paged cache).
                max_cache_len: Maximum sequence length (only for static cache).
                temperature: Default sampling temperature.
                top_p: Default top-p sampling parameter.
                top_k: Default top-k sampling parameter.
                enable_graph: Whether to enable graph compiling.
                tp_parallel_lm_head: Override the model default for TP sharding of the LM head.
                attn_backend: Attention backend to use ('default', 'flash-attn').
                use_mla: Whether to use DeepSeek V2 MLA attention when supported.
                weight_load_mode: Weight loading mode across tensor-parallel workers.
            """
            config = EngineConfig(
                model_path=model_path,
                draft_model_path=draft_model_path,
                num_draft_tokens=num_draft_tokens,
                device=device,
                dtype=dtype,
                tensor_parallel_size=tensor_parallel_size,
                pipeline_parallel_size=pipeline_parallel_size,
                pipeline_parallel_stage=pipeline_parallel_stage,
                master_addr=master_addr,
                master_port=master_port,
                moe_ep_backend=moe_ep_backend,
                moe_ep_size=moe_ep_size,
                cache_type=cache_type,
                max_batch_size=max_batch_size,
                static_cache_capacity=static_cache_capacity,
                chunked_prefill_size=chunked_prefill_size,
                enable_mixed_batching=enable_mixed_batching,
                max_tokens=max_tokens,
                num_blocks=num_blocks,
                block_size=block_size,
                max_cache_len=max_cache_len,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                enable_graph=enable_graph,
                attn_backend=attn_backend,
                use_mla=use_mla,
                pre_transpose=pre_transpose,
                tp_parallel_lm_head=tp_parallel_lm_head,
                weight_load_mode=weight_load_mode,
                skip_load=skip_load,
                enable_prefix_caching=enable_prefix_caching,
            )
            self.engine = LLMEngine(config)
            self.config = config

    def close(self):
        self.engine.close()

    def generate(
        self,
        prompts: Union[str, List[str]] = None,
        messages: Union[List[dict], List[List[dict]]] = None,
        sampling_params: Optional[SamplingParams] = None,
        use_tqdm: bool = True,
    ) -> List[RequestOutput]:
        """Generate completions for the given prompts.

        Args:
            prompts: A single prompt string or list of prompt strings.
            sampling_params: Sampling parameters for generation.
            use_tqdm: Whether to show progress bar.

        Returns:
            List of RequestOutput objects containing generated text.
        """
        if isinstance(prompts, str):
            prompts = [prompts]
        if isinstance(messages, list) and isinstance(messages[0], dict):
            messages = [messages]

        contents = prompts
        apply_chat_template = False
        if messages:
            contents = messages
            apply_chat_template = True

        sampling_params = _resolve_sampling_params(sampling_params, self.config)

        requests = []
        pending_budgets = []
        for content in contents:
            request_id = f"cmpl-{uuid.uuid4().hex}"
            processed_inputs = None
            mm_index_mappings = None
            has_multimodal_inputs = False
            if apply_chat_template:
                prompt = self.engine.apply_chat_template(
                    content, add_generation_prompt=True
                )

                mm_inputs = resolve_multimodal_inputs(content)

                has_multimodal_inputs = any(
                    mm_inputs[key] for key in ("images", "videos", "audios")
                )
                processed_inputs = self.engine.process(
                    prompt,
                    mm_inputs["images"],
                    mm_inputs["videos"],
                    mm_inputs["audios"],
                    chat_messages=content,
                    return_tensors=_chat_tensor_mode(
                        self.engine.processor, has_multimodal_inputs
                    ),
                )

                prompt_token_ids = processed_inputs.get("input_ids").flatten().tolist()
                mm_index_mappings = self.engine.processor.get_mm_token_index_list(
                    prompt_token_ids,
                    image_ids=mm_inputs["image_urls"],
                    video_ids=mm_inputs["video_urls"],
                    audio_ids=mm_inputs["audio_urls"],
                )
            else:
                prompt = content
                prompt_token_ids = self.engine.tokenize(prompt)

            req = InferenceRequest(
                request_id=request_id,
                prompt=prompt,
                prompt_token_ids=prompt_token_ids,
                processed_inputs=processed_inputs,
                mm_token_index_mappings=mm_index_mappings,
                has_multimodal_inputs=has_multimodal_inputs,
                sampling_params=sampling_params,
                eos_token_ids=self.engine.eos_token_ids,
            )
            # Offline path enforces the same admission budget as the
            # server: a doomed request should fail fast, not hang the
            # generate loop. Validate the whole batch BEFORE admitting
            # anything - a mid-batch failure after add_request would
            # leave earlier requests queued with no caller to drain them.
            pending_budgets.append((len(prompt_token_ids), sampling_params.max_tokens))
            requests.append(req)

        # Validation and admission are separate passes: every request is
        # budget-checked BEFORE anything is queued, so a mid-batch
        # failure cannot leave earlier requests in the waiting queue
        # with no caller to drain them.
        for prompt_len, max_tokens in pending_budgets:
            self.engine.check_request_budget(prompt_len, max_tokens)
        for req in requests:
            self.engine.add_request(req)

        # Run inference until all requests are finished
        if use_tqdm:
            try:
                from tqdm import tqdm

                pbar = tqdm(total=len(requests), desc="Generating")
            except ImportError:
                pbar = None
                use_tqdm = False
        else:
            pbar = None

        finished_count = 0
        while finished_count < len(requests):
            self.engine.step()

            new_finished = sum(1 for req in requests if req.is_finished())
            if use_tqdm and pbar and new_finished > finished_count:
                pbar.update(new_finished - finished_count)
            finished_count = new_finished

        if pbar:
            pbar.close()

        outputs = [req.to_request_output() for req in requests]
        return outputs

    def chat(
        self,
        messages: Union[List[dict], List[List[dict]]],
        sampling_params: Optional[SamplingParams] = None,
        use_tqdm: bool = True,
    ) -> List[RequestOutput]:
        """Generate chat completions for the given messages.

        Args:
            messages: A single conversation (list of message dicts) or
                     a list of conversations.
            sampling_params: Sampling parameters for generation.
            use_tqdm: Whether to show progress bar.

        Returns:
            List of RequestOutput objects containing generated responses.
        """
        if messages and isinstance(messages[0], dict):
            messages = [messages]

        return self.generate(
            messages=messages, sampling_params=sampling_params, use_tqdm=use_tqdm
        )


class AsyncLLMEngine:
    """Asynchronous LLM engine for server use with streaming support."""

    if _v4_profile == "block_fp8":

        def __init__(
            self,
            model_path: str,
            draft_model_path: Optional[str] = None,
            num_draft_tokens: int = 4,
            device: str = "cuda",
            dtype: str = "float16",
            tensor_parallel_size: int = 1,
            pipeline_parallel_size: int = 1,
            pipeline_parallel_stage: int = 0,
            master_addr: str = "127.0.0.1",
            master_port: int = 29500,
            moe_ep_backend: str = "disabled",
            moe_ep_size: int = 1,
            cache_type: str = "paged",
            max_batch_size: int = 16,
            max_tokens: int = 512,
            num_blocks: int = 512,
            block_size: int = 256,
            max_cache_len: int = 4096,
            temperature: float = 1.0,
            top_p: float = 0.8,
            top_k: int = 1,
            enable_graph: bool = False,
            attn_backend: str = "default",
            kv_transfer_config: Optional[KVTransferConfig] = None,
            use_mla: bool = False,
            pre_transpose: bool = False,
            skip_load: bool = False,
            weight_load_mode: str = "async",
            enable_prefix_caching: bool = True,
            static_cache_capacity: int = 1,
            chunked_prefill_size: int = 0,
            enable_mixed_batching: bool = False,
            compilation_config: Optional[dict] = None,
            tp_parallel_lm_head: bool | None = None,
        ):
            """Initialize AsyncLLMEngine.

            Args:
                model_path: Path to the model directory.
                device: Device type ('cpu', 'cuda', 'mlu', 'moore').
                dtype: Data type ('float16', 'bfloat16', 'float32').
                tensor_parallel_size: Number of devices for tensor parallelism.
                cache_type: Cache type ('paged' or 'static').
                max_batch_size: Maximum batch size (only for paged cache).
                static_cache_capacity: Static KV row capacity; separate prefills and batched decode.
                max_tokens: Default maximum tokens to generate.
                num_blocks: Number of KV cache blocks (only for paged cache).
                block_size: Size of each KV cache block (only for paged cache).
                max_cache_len: Maximum sequence length (only for static cache).
                temperature: Default sampling temperature.
                top_p: Default top-p sampling parameter.
                top_k: Default top-k sampling parameter.
                enable_graph: Whether to enable graph compiling.
                tp_parallel_lm_head: Override the model default for TP sharding of the LM head.
                compilation_config: Capture query-token sizes and limit, used with enable_graph.
                attn_backend: Attention backend to use ('default', 'flash-attn').
                kv_connector: KV connector type ('MooncakeConnector').
                kv_role: Role in KV connector ('kv_producer' or 'kv_consumer').
                kv_connector_extra_config: Extra config dict for KV connector.
                use_mla: Whether to use DeepSeek V2 MLA attention when supported.
                skip_load: Whether to skip loading model weights.
                weight_load_mode: Weight loading mode across tensor-parallel workers.
            """
            config = EngineConfig(
                model_path=model_path,
                draft_model_path=draft_model_path,
                num_draft_tokens=num_draft_tokens,
                device=device,
                dtype=dtype,
                tensor_parallel_size=tensor_parallel_size,
                pipeline_parallel_size=pipeline_parallel_size,
                pipeline_parallel_stage=pipeline_parallel_stage,
                master_addr=master_addr,
                master_port=master_port,
                moe_ep_backend=moe_ep_backend,
                moe_ep_size=moe_ep_size,
                cache_type=cache_type,
                max_batch_size=max_batch_size,
                static_cache_capacity=static_cache_capacity,
                chunked_prefill_size=chunked_prefill_size,
                enable_mixed_batching=enable_mixed_batching,
                compilation_config=compilation_config,
                max_tokens=max_tokens,
                num_blocks=num_blocks,
                block_size=block_size,
                max_cache_len=max_cache_len,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                enable_graph=enable_graph,
                attn_backend=attn_backend,
                kv_transfer_config=kv_transfer_config,
                use_mla=use_mla,
                pre_transpose=pre_transpose,
                tp_parallel_lm_head=tp_parallel_lm_head,
                skip_load=skip_load,
                weight_load_mode=weight_load_mode,
                enable_prefix_caching=enable_prefix_caching,
            )
            self._admission_delay = 0.0
            if cache_type == "static" and kv_transfer_config is None:
                delay_ms = float(os.getenv("INFINILM_DSV4_ADMISSION_MS", "0"))
                if not 0 <= delay_ms <= 100:
                    raise ValueError("INFINILM_DSV4_ADMISSION_MS must be in [0, 100]")
                self._admission_delay = delay_ms / 1000
            self.engine = LLMEngine(config)
            self.engine._async_abort_owner = True
            self.config = config

            self._running = False
            self._step_thread: Optional[threading.Thread] = None
            self._loop: Optional[asyncio.AbstractEventLoop] = None
            self._healthy = True
            self._abort_queue: Optional[janus.Queue] = None
            self._stopped = False
            self._stop_lock = threading.Lock()
            self._stop_requested = False
            self._stop_drain_complete = False
            self._stop_drain_error: Optional[str] = None
    elif _v4_profile in ("channel_int8", "packed_int4"):

        def __init__(
            self,
            model_path: str,
            draft_model_path: Optional[str] = None,
            num_draft_tokens: int = 4,
            device: str = "cuda",
            dtype: str = "float16",
            tensor_parallel_size: int = 1,
            pipeline_parallel_size: int = 1,
            pipeline_parallel_stage: int = 0,
            master_addr: str = "127.0.0.1",
            master_port: int = 29500,
            moe_ep_backend: str = "disabled",
            moe_ep_size: int = 1,
            cache_type: str = "paged",
            max_batch_size: int = 16,
            max_tokens: int = 512,
            num_blocks: int = 512,
            block_size: int = 256,
            max_cache_len: int = 4096,
            temperature: float = 1.0,
            top_p: float = 0.8,
            top_k: int = 1,
            enable_graph: bool = False,
            attn_backend: str = "default",
            kv_transfer_config: Optional[KVTransferConfig] = None,
            use_mla: bool = False,
            pre_transpose: bool = False,
            skip_load: bool = False,
            weight_load_mode: str = "async",
            enable_prefix_caching: bool = True,
            static_cache_capacity: int = 1,
            chunked_prefill_size: int = 0,
            enable_mixed_batching: bool = False,
            enable_deepseek_v4_mtp: bool = False,
            nextn_branch_draft_lengths: Optional[tuple[int, ...]] = None,
            nextn_branch_execution: str = "serial",
            tp_parallel_lm_head: bool | None = None,
        ):
            """Initialize AsyncLLMEngine.

            Args:
                model_path: Path to the model directory.
                device: Device type ('cpu', 'cuda', 'mlu', 'moore').
                dtype: Data type ('float16', 'bfloat16', 'float32').
                tensor_parallel_size: Number of devices for tensor parallelism.
                cache_type: Cache type ('paged' or 'static').
                max_batch_size: Maximum batch size (only for paged cache).
                static_cache_capacity: Static KV row capacity; separate prefills and batched decode.
                max_tokens: Default maximum tokens to generate.
                num_blocks: Number of KV cache blocks (only for paged cache).
                block_size: Size of each KV cache block (only for paged cache).
                max_cache_len: Maximum sequence length (only for static cache).
                temperature: Default sampling temperature.
                top_p: Default top-p sampling parameter.
                top_k: Default top-k sampling parameter.
                enable_graph: Whether to enable graph compiling.
                tp_parallel_lm_head: Override the model default for TP sharding of the LM head.
                attn_backend: Attention backend to use ('default', 'flash-attn').
                kv_connector: KV connector type ('MooncakeConnector').
                kv_role: Role in KV connector ('kv_producer' or 'kv_consumer').
                kv_connector_extra_config: Extra config dict for KV connector.
                use_mla: Whether to use DeepSeek V2 MLA attention when supported.
                skip_load: Whether to skip loading model weights.
                weight_load_mode: Weight loading mode across tensor-parallel workers.
            """
            config = EngineConfig(
                model_path=model_path,
                draft_model_path=draft_model_path,
                num_draft_tokens=num_draft_tokens,
                device=device,
                dtype=dtype,
                tensor_parallel_size=tensor_parallel_size,
                pipeline_parallel_size=pipeline_parallel_size,
                pipeline_parallel_stage=pipeline_parallel_stage,
                master_addr=master_addr,
                master_port=master_port,
                moe_ep_backend=moe_ep_backend,
                moe_ep_size=moe_ep_size,
                cache_type=cache_type,
                max_batch_size=max_batch_size,
                static_cache_capacity=static_cache_capacity,
                chunked_prefill_size=chunked_prefill_size,
                enable_mixed_batching=enable_mixed_batching,
                enable_deepseek_v4_mtp=enable_deepseek_v4_mtp,
                nextn_branch_draft_lengths=nextn_branch_draft_lengths,
                nextn_branch_execution=nextn_branch_execution,
                max_tokens=max_tokens,
                num_blocks=num_blocks,
                block_size=block_size,
                max_cache_len=max_cache_len,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                enable_graph=enable_graph,
                attn_backend=attn_backend,
                kv_transfer_config=kv_transfer_config,
                use_mla=use_mla,
                pre_transpose=pre_transpose,
                tp_parallel_lm_head=tp_parallel_lm_head,
                skip_load=skip_load,
                weight_load_mode=weight_load_mode,
                enable_prefix_caching=enable_prefix_caching,
            )
            self._admission_delay = 0.0
            if kv_transfer_config is None:
                delay_ms = float(os.getenv("INFINILM_DSV4_ADMISSION_MS", "0"))
                if not 0 <= delay_ms <= 100:
                    raise ValueError("INFINILM_DSV4_ADMISSION_MS must be in [0, 100]")
                self._admission_delay = delay_ms / 1000
            self.engine = LLMEngine(config)
            self.engine._async_abort_owner = True
            self.config = config

            self._running = False
            self._step_thread: Optional[threading.Thread] = None
            self._loop: Optional[asyncio.AbstractEventLoop] = None
            self._healthy = True
            self._abort_queue: Optional[janus.Queue] = None
            self._stopped = False
            self._stop_lock = threading.Lock()
            self._stop_requested = False
            self._stop_drain_complete = False
            self._stop_drain_error: Optional[str] = None
            self._fatal_error_handler = None
    else:

        def __init__(
            self,
            model_path: str,
            draft_model_path: Optional[str] = None,
            num_draft_tokens: int = 4,
            device: str = "cuda",
            dtype: str = "float16",
            tensor_parallel_size: int = 1,
            pipeline_parallel_size: int = 1,
            pipeline_parallel_stage: int = 0,
            master_addr: str = "127.0.0.1",
            master_port: int = 29500,
            moe_ep_backend: str = "disabled",
            moe_ep_size: int = 1,
            cache_type: str = "paged",
            max_batch_size: int = 16,
            max_tokens: int = 512,
            num_blocks: int = 512,
            block_size: int = 256,
            max_cache_len: int = 4096,
            temperature: float = 1.0,
            top_p: float = 0.8,
            top_k: int = 1,
            enable_graph: bool = False,
            attn_backend: str = "default",
            kv_transfer_config: Optional[KVTransferConfig] = None,
            use_mla: bool = False,
            pre_transpose: bool = False,
            skip_load: bool = False,
            weight_load_mode: str = "async",
            enable_prefix_caching: bool = True,
            static_cache_capacity: int = 1,
            chunked_prefill_size: int = 0,
            enable_mixed_batching: bool = False,
            tp_parallel_lm_head: bool | None = None,
        ):
            """Initialize AsyncLLMEngine.

            Args:
                model_path: Path to the model directory.
                device: Device type ('cpu', 'cuda', 'mlu', 'moore').
                dtype: Data type ('float16', 'bfloat16', 'float32').
                tensor_parallel_size: Number of devices for tensor parallelism.
                cache_type: Cache type ('paged' or 'static').
                max_batch_size: Maximum batch size (only for paged cache).
                static_cache_capacity: Static KV row capacity; separate prefills and batched decode.
                max_tokens: Default maximum tokens to generate.
                num_blocks: Number of KV cache blocks (only for paged cache).
                block_size: Size of each KV cache block (only for paged cache).
                max_cache_len: Maximum sequence length (only for static cache).
                temperature: Default sampling temperature.
                top_p: Default top-p sampling parameter.
                top_k: Default top-k sampling parameter.
                enable_graph: Whether to enable graph compiling.
                tp_parallel_lm_head: Override the model default for TP sharding of the LM head.
                attn_backend: Attention backend to use ('default', 'flash-attn').
                kv_connector: KV connector type ('MooncakeConnector').
                kv_role: Role in KV connector ('kv_producer' or 'kv_consumer').
                kv_connector_extra_config: Extra config dict for KV connector.
                use_mla: Whether to use DeepSeek V2 MLA attention when supported.
                skip_load: Whether to skip loading model weights.
                weight_load_mode: Weight loading mode across tensor-parallel workers.
            """
            config = EngineConfig(
                model_path=model_path,
                draft_model_path=draft_model_path,
                num_draft_tokens=num_draft_tokens,
                device=device,
                dtype=dtype,
                tensor_parallel_size=tensor_parallel_size,
                pipeline_parallel_size=pipeline_parallel_size,
                pipeline_parallel_stage=pipeline_parallel_stage,
                master_addr=master_addr,
                master_port=master_port,
                moe_ep_backend=moe_ep_backend,
                moe_ep_size=moe_ep_size,
                cache_type=cache_type,
                max_batch_size=max_batch_size,
                static_cache_capacity=static_cache_capacity,
                chunked_prefill_size=chunked_prefill_size,
                enable_mixed_batching=enable_mixed_batching,
                max_tokens=max_tokens,
                num_blocks=num_blocks,
                block_size=block_size,
                max_cache_len=max_cache_len,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                enable_graph=enable_graph,
                attn_backend=attn_backend,
                kv_transfer_config=kv_transfer_config,
                use_mla=use_mla,
                pre_transpose=pre_transpose,
                tp_parallel_lm_head=tp_parallel_lm_head,
                skip_load=skip_load,
                weight_load_mode=weight_load_mode,
                enable_prefix_caching=enable_prefix_caching,
            )
            self.engine = LLMEngine(config)
            self.engine._async_abort_owner = True
            self.config = config

            self._running = False
            self._step_thread: Optional[threading.Thread] = None
            self._loop: Optional[asyncio.AbstractEventLoop] = None
            self._healthy = True
            self._abort_queue: Optional[janus.Queue] = None
            self._stopped = False
            self._stop_lock = threading.Lock()
            self._stop_requested = False
            self._stop_drain_complete = False
            self._stop_drain_error: Optional[str] = None

    def is_healthy(self) -> bool:
        return bool(self._healthy)

    @property
    def tokenizer(self):
        """The inner engine's tokenizer, for callers that only hold the
        async wrapper (e.g. template introspection in the API server)."""
        return self.engine.tokenizer

    async def prompt_logprobs(self, prompt: Union[str, List[int]]) -> dict:
        """Return prompt log probabilities without blocking the event loop."""
        return await asyncio.to_thread(self.engine.prompt_logprobs, prompt)

    def start(self):
        """Start the background inference loop."""
        with self._stop_lock:
            if self._stop_requested or self._stopped:
                raise RuntimeError(
                    "AsyncLLMEngine cannot restart after stop or during a pending stop"
                )
            if self._running:
                logger.warning("AsyncLLMEngine is already running")
                return
            if self._step_thread is not None:
                raise RuntimeError(
                    "AsyncLLMEngine cannot restart after stop or during a pending stop"
                )

            self._loop = asyncio.get_running_loop()
            self._abort_queue = janus.Queue()
            self._running = True
            self._step_thread = threading.Thread(
                target=self._step_loop, daemon=True, name="AsyncLLMEngineStepThread"
            )
            self._step_thread.start()
        logger.info("AsyncLLMEngine started")

    def stop(self):
        """Stop the background inference loop."""
        with self._stop_lock:
            if self._stopped:
                return
            if not self._running and self._step_thread is None:
                # Before start there cannot be accepted requests. Closing is
                # safe without a consumer thread and must still release native.
                self._stop_requested = True
                self.engine.close()
                self._stopped = True
                logger.info("AsyncLLMEngine stopped before start")
                return
            # The step thread owns scheduler resources. Keep it running until
            # it drains requests; stop() only requests that transition.
            self._stop_requested = True
            step_thread = self._step_thread

        if step_thread:
            if step_thread is threading.current_thread():
                raise RuntimeError(
                    "AsyncLLMEngine stop cannot join its own step thread; "
                    "native engine remains owned"
                )
            step_thread.join(timeout=5)
            if step_thread.is_alive():
                raise RuntimeError(
                    "AsyncLLMEngine step thread is still running; native engine "
                    "remains owned and stop() may be retried"
                )
        with self._stop_lock:
            if self._stopped:
                return
            if not self._stop_drain_complete:
                raise RuntimeError(
                    "AsyncLLMEngine shutdown drain did not complete; native engine "
                    f"remains owned: {self._stop_drain_error or 'step thread exited early'}"
                )
            self.engine.close()
            self._step_thread = None
            self._stopped = True
        logger.info("AsyncLLMEngine stopped")

    def _submit_request(self, request: InferenceRequest) -> None:
        """Linearize queue submission with stop, including tokenizer races."""
        with self._stop_lock:
            if (
                not self._running
                or self._step_thread is None
                or self._stop_requested
                or self._stopped
                or not self._healthy
            ):
                raise RuntimeError(
                    "AsyncLLMEngine is not running or stopping; request not submitted"
                )
            self.engine.add_request(request)

    def add_aborted_req(
        self,
        req: InferenceRequest,
        reason: FinishReason = FinishReason.CANCELED,
    ):
        """Submit an abort request from async side to the step thread.

        The step thread processes this in _drain_abort_queue() before each schedule().
        """
        with self._stop_lock:
            if self._abort_queue is None:
                return
            with req._terminal_lock:
                if req.is_finished() or getattr(req, "_abort_enqueued", False):
                    return
                if not self._healthy:
                    # No consumer remains after failure. Notification does not
                    # retire any scheduler/native resource owned by this request.
                    _finalize_aborted_request(req, FinishReason.ERROR)
                    return
                # close() may have set _aborted already. Only a successful queue
                # insertion owns the terminal reason; the first insertion wins.
                req.abort()
                self._abort_queue.sync_q.put_nowait((req, reason))
                req._abort_enqueued = True

    def _drain_abort_queue(self):
        """Process all pending abort requests before each schedule() call.

        Runs in the step thread (sync context). Guarantees mark_*() is called
        before schedule() so is_finished() checks in waiting/running queue loops
        work correctly. Puts a final TokenOutput into the output queue to unblock
        stream_request when _stream_chat is still alive after abort.
        """
        if self._abort_queue is None:
            return
        while True:
            try:
                req, reason = self._abort_queue.sync_q.get_nowait()
            except Exception:
                break

            _finalize_aborted_request(req, reason)

    def _collect_idle_arrivals(self):
        """Allow one bounded admission window after an idle step.

        Inspect queue sizes only. The scheduler still owns all priorities,
        admission decisions, cancellations, cache reservations and batching.
        """
        scheduler = self.engine.scheduler
        waiting = getattr(scheduler, "waiting_queue", None)
        if _v4_profile == "block_fp8" and isinstance(scheduler, StaticScheduler):
            if not scheduler.prefill_batching:
                return
            capacity = scheduler.cache_capacity
        else:
            running = getattr(scheduler, "running_queue", None)
            if waiting is None or running is None or running.sync_q.qsize():
                return
            capacity = scheduler.max_batch_size
        deadline = time.monotonic() + self._admission_delay
        if _v4_profile == "dspark":
            # A fixed-shape batch cannot accept a straggler during decode.
            # Extend the window on new arrivals but cap the total wait.
            cutoff = time.monotonic() + 1.5
            last = waiting.sync_q.qsize()
            while not self._stop_requested and 0 < last < scheduler.max_batch_size:
                now = time.monotonic()
                size = waiting.sync_q.qsize()
                if size != last:
                    last = size
                    deadline = min(cutoff, now + self._admission_delay)
                if now >= deadline:
                    break
                time.sleep(0.001)
            return
        while not self._stop_requested and 0 < waiting.sync_q.qsize() < capacity:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(remaining, 0.0005))

    def _step_loop(self):
        """Background loop that runs inference steps."""
        idle = True
        # Optional bounded coalescing for local paged models. Leave DeepSeek's
        # profile-specific scheduling and remote KV polling unchanged.
        idle_delay = 0.0
        if not _v4_profile and isinstance(self.engine.scheduler, Scheduler) and self.engine.scheduler.connector is None:
            try:
                delay_ms = float(os.getenv("INFINILM_IDLE_BATCH_MS", "0"))
                if 0 < delay_ms <= 100:
                    idle_delay = delay_ms / 1000
            except ValueError:
                logger.warning("Invalid INFINILM_IDLE_BATCH_MS, disabling coalescing")
        while self._running:
            if _v4_profile in ("channel_int8", "packed_int4"):
                try:
                    if idle and getattr(self, "_admission_delay", 0):
                        self._collect_idle_arrivals()
                    self._drain_abort_queue()
                    if self._stop_requested:
                        self.engine.scheduler.shutdown_drain(
                            lambda req: _finalize_aborted_request(
                                req, FinishReason.CANCELED
                            )
                        )
                        self._stop_drain_complete = True
                        self._running = False
                        break
                    did_work = self.engine.step()
                    idle = not did_work
                    if not did_work:
                        time.sleep(0.003)
                except Exception as e:
                    notification_errors = []
                    with self._stop_lock:
                        self._healthy = False
                        self._running = False
                        if self._stop_drain_error is None:
                            self._stop_drain_error = repr(e)
                        seen = set()

                        def notify(req, reason=FinishReason.ERROR):
                            if id(req) in seen:
                                return
                            seen.add(id(req))
                            try:
                                _finalize_aborted_request(
                                    req, reason, notification_errors=notification_errors
                                )
                            except Exception as notification_error:
                                if len(notification_errors) < 4:
                                    notification_errors.append(
                                        (req.request_id, notification_error)
                                    )

                        # An abort accepted before failure owns its reason. Hold
                        # stop -> terminal locks so late aborts cannot race this.
                        try:
                            if self._abort_queue is not None:
                                while True:
                                    try:
                                        req, reason = (
                                            self._abort_queue.sync_q.get_nowait()
                                        )
                                    except queue.Empty:
                                        break
                                    notify(req, reason)
                        except Exception as notification_error:
                            if len(notification_errors) < 4:
                                notification_errors.append(
                                    ("abort queue", notification_error)
                                )
                        try:
                            self.engine.scheduler.notify_failed_requests(notify)
                        except Exception as notification_error:
                            if len(notification_errors) < 4:
                                notification_errors.append(
                                    ("scheduler enumeration", notification_error)
                                )
                        # Unknown native completion remains owned: no drain, retry,
                        # cache retirement, close, or successful-drain declaration.
                    try:
                        logger.error(
                            "Error in step loop: %s; notification errors (first four): %s",
                            e,
                            notification_errors,
                            exc_info=True,
                        )
                    except Exception:
                        # Logging cannot undo the fault latch or request notifications.
                        pass
                    if self._fatal_error_handler is not None:
                        self._fatal_error_handler(e)
                    break
            elif _v4_profile == "dynamic_offset":
                try:
                    self._drain_abort_queue()
                    if self._stop_requested:
                        self.engine.scheduler.shutdown_drain(
                            lambda req: _finalize_aborted_request(
                                req, FinishReason.CANCELED
                            )
                        )
                        self._stop_drain_complete = True
                        self._running = False
                        break
                    did_work = self.engine.step()
                    if not did_work:
                        time.sleep(0.003)
                except Exception as e:
                    notification_errors = []
                    with self._stop_lock:
                        self._healthy = False
                        self._running = False
                        if self._stop_drain_error is None:
                            self._stop_drain_error = repr(e)
                        seen = set()

                        def notify(req, reason=FinishReason.ERROR):
                            if id(req) in seen:
                                return
                            seen.add(id(req))
                            try:
                                _finalize_aborted_request(
                                    req, reason, notification_errors=notification_errors
                                )
                            except Exception as notification_error:
                                if len(notification_errors) < 4:
                                    notification_errors.append(
                                        (req.request_id, notification_error)
                                    )

                        # An abort accepted before failure owns its reason. Hold
                        # stop -> terminal locks so late aborts cannot race this.
                        try:
                            if self._abort_queue is not None:
                                while True:
                                    try:
                                        req, reason = (
                                            self._abort_queue.sync_q.get_nowait()
                                        )
                                    except queue.Empty:
                                        break
                                    notify(req, reason)
                        except Exception as notification_error:
                            if len(notification_errors) < 4:
                                notification_errors.append(
                                    ("abort queue", notification_error)
                                )
                        try:
                            self.engine.scheduler.notify_failed_requests(notify)
                        except Exception as notification_error:
                            if len(notification_errors) < 4:
                                notification_errors.append(
                                    ("scheduler enumeration", notification_error)
                                )
                        # Unknown native completion remains owned: no drain, retry,
                        # cache retirement, close, or successful-drain declaration.
                    try:
                        logger.error(
                            "Error in step loop: %s; notification errors (first four): %s",
                            e,
                            notification_errors,
                            exc_info=True,
                        )
                    except Exception:
                        # Logging cannot undo the fault latch or request notifications.
                        pass
                    error_file = os.environ.get("INFINILM_ERROR_FILE")
                    if error_file:
                        try:
                            with open(error_file, "w", encoding="utf-8") as stream:
                                traceback.print_exc(file=stream)
                        except Exception:
                            pass
                    break
            else:
                try:
                    self._drain_abort_queue()
                    if self._stop_requested:
                        self.engine.scheduler.shutdown_drain(
                            lambda req: _finalize_aborted_request(
                                req, FinishReason.CANCELED
                            )
                        )
                        self._stop_drain_complete = True
                        self._running = False
                        break
                    if idle and idle_delay:
                        self._admission_delay = idle_delay
                        self._collect_idle_arrivals()
                        self._drain_abort_queue()
                        if self._stop_requested:
                            continue
                    if (
                        idle
                        and _v4_profile == "block_fp8"
                        and getattr(self, "_admission_delay", 0)
                    ):
                        self._collect_idle_arrivals()
                        self._drain_abort_queue()
                        if self._stop_requested:
                            continue
                    if (
                        idle
                        and _v4_profile == "full_int8"
                        and os.getenv("INFINILM_V4_SERVE") == "1"
                    ):
                        self._admission_delay = 0.015
                        self._collect_idle_arrivals()
                    if _v4_profile == "dspark":
                        scheduler = self.engine.scheduler
                        if not scheduler.has_resident_batch():
                            if not scheduler.waiting_queue.sync_q.qsize():
                                time.sleep(0.001)
                                continue
                            self._admission_delay = 0.22
                            self._collect_idle_arrivals()
                    did_work = self.engine.step()
                    idle = not did_work
                    if not did_work:
                        time.sleep(0.003)
                except Exception as e:
                    notification_errors = []
                    with self._stop_lock:
                        self._healthy = False
                        self._running = False
                        if self._stop_drain_error is None:
                            self._stop_drain_error = repr(e)
                        seen = set()

                        def notify(req, reason=FinishReason.ERROR):
                            if id(req) in seen:
                                return
                            seen.add(id(req))
                            try:
                                _finalize_aborted_request(
                                    req, reason, notification_errors=notification_errors
                                )
                            except Exception as notification_error:
                                if len(notification_errors) < 4:
                                    notification_errors.append(
                                        (req.request_id, notification_error)
                                    )

                        # An abort accepted before failure owns its reason. Hold
                        # stop -> terminal locks so late aborts cannot race this.
                        try:
                            if self._abort_queue is not None:
                                while True:
                                    try:
                                        req, reason = (
                                            self._abort_queue.sync_q.get_nowait()
                                        )
                                    except queue.Empty:
                                        break
                                    notify(req, reason)
                        except Exception as notification_error:
                            if len(notification_errors) < 4:
                                notification_errors.append(
                                    ("abort queue", notification_error)
                                )
                        try:
                            self.engine.scheduler.notify_failed_requests(notify)
                        except Exception as notification_error:
                            if len(notification_errors) < 4:
                                notification_errors.append(
                                    ("scheduler enumeration", notification_error)
                                )
                        # Unknown native completion remains owned: no drain, retry,
                        # cache retirement, close, or successful-drain declaration.
                    try:
                        logger.error(
                            "Error in step loop: %s; notification errors (first four): %s",
                            e,
                            notification_errors,
                            exc_info=True,
                        )
                    except Exception:
                        # Logging cannot undo the fault latch or request notifications.
                        pass
                    break

    def add_request(
        self,
        messages: Optional[List[dict]],
        apply_chat_template: bool = True,
        add_generation_prompt: bool = True,
        prompt: Optional[str] = None,
        prompt_token_ids: Optional[List[int]] = None,
        sampling_params: Optional[SamplingParams] = None,
        request_id: Optional[str] = None,
        # For server use
        request_data: Optional[dict] = None,
        chat_template_kwargs: Optional[dict] = None,
        *,
        _coalesce_completion: bool = False,
        _stream_by_step: bool = False,
    ) -> InferenceRequest:
        """Add a request to the engine.

        Args:
            messages: List of message dicts (chat conversation). Following this format:
                    [
                        {
                            "role": "user",
                            "content": [
                            {
                                "type": "text",
                                "text": "xxxxxxxxx"
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                "url": "xxx.jpg"
                                }
                            },
                            ]
                        },
                    ]
            apply_chat_template: Whether to apply the chat template.
            add_generation_prompt: Whether to add a generation prompt.
            prompt: Text prompt for generation. If provided, it will be used directly after encoded by tokenizer, ignoring messages.
            prompt_token_ids: Pre-tokenized prompt. If provided, it will be used directly as input.
            sampling_params: Sampling parameters.
            request_id: Optional request ID.
            request_data: Optional request data dict (for server use).

        Returns:
            The created InferenceRequest object.
        """
        # Reject the common pre-start/stopping case before constructing an
        # output queue. _submit_request repeats this under the same lock after
        # tokenization, closing a concurrent stop race.
        with self._stop_lock:
            if (
                not self._running
                or self._step_thread is None
                or self._stop_requested
                or self._stopped
                or not self._healthy
            ):
                raise RuntimeError(
                    "AsyncLLMEngine is not running or stopping; request not submitted"
                )
        if request_id is None:
            request_id = f"cmpl-{uuid.uuid4().hex}"

        mm_index_mappings = None
        processed_inputs = None
        has_multimodal_inputs = False

        if prompt_token_ids is not None:
            prompt = self.engine.detokenize(prompt_token_ids)
        elif prompt is not None:
            prompt_token_ids = self.engine.tokenize(prompt)
        else:
            assert messages is not None, (
                "Either messages or prompt/prompt_token_ids must be provided"
            )

            assert apply_chat_template, (
                "apply_chat_template needs to be true for multi-role conversation"
            )

            prompt = self.engine.apply_chat_template(
                messages,
                add_generation_prompt=add_generation_prompt,
                chat_template_kwargs=chat_template_kwargs,
            )

            mm_inputs = resolve_multimodal_inputs(messages)

            has_multimodal_inputs = any(
                mm_inputs[key] for key in ("images", "videos", "audios")
            )
            processed_inputs = self.engine.process(
                prompt,
                mm_inputs["images"],
                mm_inputs["videos"],
                mm_inputs["audios"],
                chat_messages=messages,
                chat_template_kwargs=chat_template_kwargs,
                add_generation_prompt=add_generation_prompt,
                return_tensors=_chat_tensor_mode(
                    self.engine.processor, has_multimodal_inputs
                ),
            )

            prompt_token_ids = processed_inputs.get("input_ids").flatten().tolist()
            mm_index_mappings = self.engine.processor.get_mm_token_index_list(
                prompt_token_ids,
                image_ids=mm_inputs["image_urls"],
                video_ids=mm_inputs["video_urls"],
                audio_ids=mm_inputs["audio_urls"],
            )

        sampling_params = _resolve_sampling_params(sampling_params, self.config)

        # Reject early what the scheduler can never admit: with the paged
        # cache there is no preemption, so a request whose worst case
        # (prompt + max_tokens) exceeds the pool or the model context would
        # either hang in the waiting queue forever or exhaust the cache
        # mid-decode and take the engine down. vLLM-style client error: the
        # server layer maps ValueError to HTTP 400. The budget lives on the
        # inner engine (composition, not inheritance): read self.engine.
        self.engine.check_request_budget(
            len(prompt_token_ids), sampling_params.max_tokens
        )

        request = InferenceRequest(
            request_id=request_id,
            prompt=prompt,
            prompt_token_ids=prompt_token_ids,
            processed_inputs=processed_inputs,
            mm_token_index_mappings=mm_index_mappings,
            has_multimodal_inputs=has_multimodal_inputs,
            sampling_params=sampling_params,
            eos_token_ids=self.engine.eos_token_ids,
            request_data=request_data,
        )

        if request_data and "kv_transfer_params" in request_data:
            kv_params = request_data["kv_transfer_params"]
            request.kv_transfer_params = kv_params

        # A text stream may publish all verified tokens from one model
        # step together. Never delay the chunk until a later engine step.
        # Set the delivery policy before the step thread can observe this request.
        if _stream_by_step:
            request._stream_by_step = _v4_profile in ("dspark", "block_fp8") or (
                _v4_profile == "packed_int4"
                and self.config.enable_deepseek_v4_mtp
                and not request.sampling_params.stop
                and not request.kv_transfer_params
            )

        # Only the final-text HTTP consumer can opt in. Stream subscribers,
        # stop strings and KV transfer keep the original token notification API.
        if (
            _coalesce_completion
            and _v4_profile in ("packed_int4", "full_int8")
            and not request.sampling_params.stop
            and not request.kv_transfer_params
        ):
            request._next_completion_notice = 0.0
        elif (_coalesce_completion and not _v4_profile
              and os.getenv("BW_NOTIFY6") == "1"
              and not request.sampling_params.stop and not request.kv_transfer_params):
            request._local_notice6 = 0.0

        # Initialize output queue for streaming
        _ = request.output_queue

        try:
            self._submit_request(request)
        except BaseException:
            # A stop that wins during tokenization must not leave this newly
            # constructed, never-submitted janus queue alive.
            request.output_queue.close()
            raise
        return request

    def add_chat_request(
        self,
        messages: List[dict],
        sampling_params: Optional[SamplingParams] = None,
        request_id: Optional[str] = None,
        request_data: Optional[dict] = None,
        add_generation_prompt: bool = True,
        **kwargs,
    ) -> InferenceRequest:
        """Add a chat request to the engine.

        Args:
            messages: List of message dicts (chat conversation).
            sampling_params: Sampling parameters.
            request_id: Optional request ID.
            request_data: Optional request data dict.

        Returns:
            The created InferenceRequest object.
        """

        return self.add_request(
            messages=messages,
            apply_chat_template=True,
            add_generation_prompt=add_generation_prompt,
            sampling_params=sampling_params,
            request_id=request_id,
            request_data=request_data,
            chat_template_kwargs=kwargs.get("chat_template_kwargs"),
        )

    async def stream_request(
        self,
        request: InferenceRequest,
        timeout: float = 100.0,
        request_timeout: Optional[float] = None,
    ) -> AsyncIterator[TokenOutput]:
        """Stream tokens from a request.

        Args:
            request: The inference request to stream from.
            timeout: Timeout for waiting on each token.

        Yields:
            TokenOutput objects for each generated token.
        """
        import asyncio

        start = time.time()
        timeout_submitted = False
        exit_reason = FinishReason.CANCELED
        try:
            while True:
                try:
                    if (
                        request_timeout
                        and not timeout_submitted
                        and time.time() - start > float(request_timeout)
                    ):
                        logger.warning(
                            f"Request {request.request_id} exceeded request timeout of {request_timeout} seconds"
                        )
                        self.add_aborted_req(request, FinishReason.TIMEOUT)
                        timeout_submitted = True

                    token_output = await asyncio.wait_for(
                        request.output_queue.async_q.get(), timeout=timeout
                    )

                    request.output_queue.async_q.task_done()

                    yield token_output

                    if token_output.finished:
                        break
                except asyncio.TimeoutError:
                    logger.warning(
                        f"Timeout while waiting for token from request {request.request_id}"
                    )
                    if (
                        request_timeout
                        and not timeout_submitted
                        and time.time() - start > float(request_timeout)
                    ):
                        self.add_aborted_req(request, FinishReason.TIMEOUT)
                        timeout_submitted = True
                    if not self._healthy or not self._running:
                        # The step thread may have committed a final item to
                        # Janus immediately before this timed get was canceled.
                        # Consume that item directly before treating its exit
                        # as a missing finalization; close() would discard it.
                        try:
                            pending = request.output_queue.async_q.get_nowait()
                        except asyncio.QueueEmpty:
                            _finalize_aborted_request(
                                request,
                                FinishReason.TIMEOUT
                                if timeout_submitted
                                else FinishReason.ERROR,
                            )
                            raise RuntimeError(
                                "abort finalization unavailable: step thread stopped"
                            )
                        request.output_queue.async_q.task_done()
                        yield pending
                        if pending.finished:
                            break
                        continue
                    if request.is_aborted():
                        # The step thread still owns the terminal reason and
                        # final output. It may be inside a long native forward;
                        # do not invent a final token with finish_reason=None.
                        continue
                    continue
                except Exception as e:
                    logger.error(
                        f"Error while streaming request {request.request_id}: {e}"
                    )
                    raise
        except (GeneratorExit, asyncio.CancelledError):
            raise
        except BaseException:
            exit_reason = FinishReason.ERROR
            raise
        finally:
            # Unified cleanup point: runs whether the loop exits normally,
            # via exception, or via aclose() (GeneratorExit from Starlette).
            # A direct API iterator has no HTTP wrapper to submit its abort.
            if not request.is_finished() and not timeout_submitted:
                self.add_aborted_req(request, exit_reason)
            await request.close()
