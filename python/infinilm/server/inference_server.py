"""
Inference Server - HTTP API server for LLM inference.
"""

import asyncio
import json
import logging
import os
import sys

if __name__ == "__main__":
    import argparse
    from pathlib import Path

    if os.environ.get("BW_LOAD") == "1":
        import bw_load
    from infinilm import configure_checkpoint

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--model", "--model-path", "--model_path")
    checkpoint, _ = parser.parse_known_args()
    if checkpoint.model and (Path(checkpoint.model) / "config.json").is_file():
        configure_checkpoint(checkpoint.model)

from infinilm._v4_profile import PROFILE as _v4_profile

if _v4_profile in ("channel_int8", "packed_int4"):
    import threading
import time
import uuid
from contextlib import asynccontextmanager
from typing import Optional

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from infinilm.base_config import BaseConfig
from infinilm.config import KVTransferConfig
from infinilm.llm import AsyncLLMEngine, FinishReason, SamplingParams
from infinilm.llm.request import RequestBudgetError

if _v4_profile in ("channel_int8", "packed_int4"):
    from infinilm.llm.sampling_params import (
        validate_stop_strings,
        validate_stop_token_ids,
    )
from infinilm.moe_config import configure_moe_ep_backend
from infinilm.server.agent_protocol import (
    AgentProtocolError,
    collect_message,
    discover_template_variables,
    prepare_agent_request,
)
from infinilm.server.tool_parsers import TOOL_CALL_FORMATS, ToolCallParser

logger = logging.getLogger(__name__)

DEFAULT_STREAM_TIMEOUT = 100.0
if _v4_profile == "dynamic_offset":
    DEFAULT_REQUEST_TIMEOUT = float(
        os.environ.get("INFINILM_SERVER_REQUEST_TIMEOUT", "21600.0")
    )
else:
    DEFAULT_REQUEST_TIMEOUT = float(
        os.environ.get("INFINILM_SERVER_REQUEST_TIMEOUT", "1000.0")
    )


def sse_json(payload):
    return "data: " + json.dumps(payload, ensure_ascii=False) + "\n\n"


def error_json(exc):
    return {
        "error": {
            "message": str(exc),
            "type": "invalid_model_output"
            if isinstance(exc, AgentProtocolError)
            else "server_error",
        }
    }


def chunk_json(
    id_, content=None, role=None, finish_reason=None, model: str = "unknown"
):
    """Generate JSON chunk for streaming response."""
    delta = {}
    if content:
        delta["content"] = content
    if role:
        delta["role"] = role
    return {
        "id": id_,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "system_fingerprint": None,
        "choices": [
            {
                "index": 0,
                "text": content,
                "delta": delta,
                "logprobs": None,
                "finish_reason": finish_reason,
            }
        ],
    }


def completion_json(
    id_,
    content,
    role="assistant",
    finish_reason="stop",
    model: str = "unknown",
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    total_tokens: int = 0,
):
    """Generate JSON response for non-streaming completion."""
    return {
        "id": id_,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "system_fingerprint": None,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": role,
                    "content": content,
                },
                "logprobs": None,
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
        },
    }


class InferenceServer:
    """HTTP server for LLM inference."""

    if _v4_profile == "block_fp8":

        def __init__(
            self,
            model_path: str,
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
            max_tokens: int = 4096,
            max_batch_size: int = 16,
            num_blocks: int = 512,
            block_size: int = 256,
            max_cache_len: int = 4096,
            temperature: float = 1.0,
            top_p: float = 0.8,
            top_k: int = 1,
            host: str = "0.0.0.0",
            port: int = 8000,
            enable_graph: bool = False,
            attn_backend: str = "default",
            use_mla: bool = False,
            skip_load: bool = False,
            weight_load_mode: str = "async",
            ignore_eos: bool = False,
            kv_transfer_config: Optional[KVTransferConfig] = None,
            enable_prefix_caching: bool = True,
            pre_transpose: bool = False,
            tool_call_parser: str = "none",
            chunked_prefill_size: int = 0,
            enable_mixed_batching: bool = False,
            draft_model_path: Optional[str] = None,
            num_draft_tokens: int = 4,
            tp_parallel_lm_head: bool | None = None,
        ):
            """Initialize inference server.

            Args:
                model_path: Path to the model directory.
                draft_model_path: Optional Eagle/MTP draft model directory.
                num_draft_tokens: Number of draft tokens to verify per step.
                device: Device type ('cpu', 'cuda', 'mlu', 'moore').
                dtype: Data type ('float16', 'bfloat16', 'float32').
                tensor_parallel_size: Number of devices for tensor parallelism.
                moe_ep_backend: MoE expert-parallel backend.
                moe_ep_size: MoE expert-parallel size.
                cache_type: Cache type ('paged' or 'static').
                max_tokens: Default maximum tokens to generate.
                max_batch_size: Maximum batch size for inference (only for paged cache).
                num_blocks: Number of KV cache blocks (only for paged cache).
                block_size: Size of each KV cache block (only for paged cache).
                max_cache_len: Maximum sequence length (only for static cache).
                temperature: Default sampling temperature.
                top_p: Default top-p sampling parameter.
                top_k: Default top-k sampling parameter.
                host: Server host address.
                port: Server port number.
                enable_graph: Whether to enable graph compiling.
                tp_parallel_lm_head: Override the model default for TP sharding of the LM head.
                attn_backend: Attention backend to use ('default', 'flash-attn').
                use_mla: Whether to use DeepSeek V2 MLA attention when supported.
                skip_load: Whether to skip loading model weights.
                weight_load_mode: Weight loading mode across tensor-parallel workers.
                ignore_eos: Whether to ignore EOS tokens during generation.
                kv_transfer_config: Optional configuration for the KV transfer mechanism.
            """
            self.model_path = model_path
            # vLLM-like served model id: directory name of model_path
            self.model_id = os.path.basename(os.path.normpath(model_path)) or "model"
            self.device = device
            self.dtype = dtype
            self.tensor_parallel_size = tensor_parallel_size
            self.pipeline_parallel_size = pipeline_parallel_size
            self.pipeline_parallel_stage = pipeline_parallel_stage
            self.master_addr = master_addr
            self.master_port = master_port
            self.moe_ep_backend = moe_ep_backend
            self.moe_ep_size = moe_ep_size
            self.cache_type = cache_type
            self.max_tokens = max_tokens
            self.max_batch_size = max_batch_size
            self.num_blocks = num_blocks
            self.block_size = block_size
            self.max_cache_len = max_cache_len
            self.temperature = temperature
            self.top_p = top_p
            self.top_k = top_k
            self.host = host
            self.port = port
            self.enable_graph = enable_graph
            self.attn_backend = attn_backend
            self.use_mla = use_mla
            self.skip_load = skip_load
            self.weight_load_mode = weight_load_mode
            self.ignore_eos = ignore_eos
            self.kv_transfer_config = kv_transfer_config
            self.enable_prefix_caching = enable_prefix_caching
            self.pre_transpose = pre_transpose
            self.tp_parallel_lm_head = tp_parallel_lm_head
            if tool_call_parser != "none" and tool_call_parser not in TOOL_CALL_FORMATS:
                raise ValueError("Unsupported tool call parser")
            self.tool_call_parser = tool_call_parser
            self.chunked_prefill_size = chunked_prefill_size
            self.enable_mixed_batching = enable_mixed_batching
            self.draft_model_path = draft_model_path
            self.num_draft_tokens = num_draft_tokens

            self.engine: AsyncLLMEngine = None
            # Set during lifespan after the engine (and its tokenizer) is up;
            # None until then, which makes prepare_agent_request use its fallback.
            self.template_variables: Optional[frozenset] = None

        def start(self):
            """Start the HTTP server."""
            app = self._create_app()
            logger.info(f"Starting API Server at {self.host}:{self.port}...")
            uvicorn.run(app, host=self.host, port=self.port)
            logger.info("Inference Server stopped")
    elif _v4_profile in ("channel_int8", "packed_int4"):

        def __init__(
            self,
            model_path: str,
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
            max_tokens: int = 4096,
            max_batch_size: int = 16,
            num_blocks: int = 512,
            block_size: int = 256,
            max_cache_len: int = 4096,
            temperature: float = 1.0,
            top_p: float = 0.8,
            top_k: int = 1,
            host: str = "0.0.0.0",
            port: int = 8000,
            enable_graph: bool = False,
            attn_backend: str = "default",
            use_mla: bool = False,
            skip_load: bool = False,
            weight_load_mode: str = "async",
            ignore_eos: bool = False,
            kv_transfer_config: Optional[KVTransferConfig] = None,
            enable_prefix_caching: bool = True,
            pre_transpose: bool = False,
            tool_call_parser: str = "none",
            chunked_prefill_size: int = 0,
            enable_mixed_batching: bool = False,
            draft_model_path: Optional[str] = None,
            num_draft_tokens: int = 4,
            enable_deepseek_v4_mtp: bool = False,
            nextn_branch_draft_lengths: Optional[tuple[int, ...]] = None,
            nextn_branch_execution: str = "serial",
            tp_parallel_lm_head: bool | None = None,
        ):
            """Initialize inference server.

            Args:
                model_path: Path to the model directory.
                device: Device type ('cpu', 'cuda', 'mlu', 'moore').
                dtype: Data type ('float16', 'bfloat16', 'float32').
                tensor_parallel_size: Number of devices for tensor parallelism.
                moe_ep_backend: MoE expert-parallel backend.
                moe_ep_size: MoE expert-parallel size.
                cache_type: Cache type ('paged' or 'static').
                max_tokens: Default maximum tokens to generate.
                max_batch_size: Maximum batch size for inference (only for paged cache).
                num_blocks: Number of KV cache blocks (only for paged cache).
                block_size: Size of each KV cache block (only for paged cache).
                max_cache_len: Maximum sequence length (only for static cache).
                temperature: Default sampling temperature.
                top_p: Default top-p sampling parameter.
                top_k: Default top-k sampling parameter.
                host: Server host address.
                port: Server port number.
                enable_graph: Whether to enable graph compiling.
                tp_parallel_lm_head: Override the model default for TP sharding of the LM head.
                attn_backend: Attention backend to use ('default', 'flash-attn').
                use_mla: Whether to use DeepSeek V2 MLA attention when supported.
                skip_load: Whether to skip loading model weights.
                weight_load_mode: Weight loading mode across tensor-parallel workers.
                ignore_eos: Whether to ignore EOS tokens during generation.
                kv_transfer_config: Optional configuration for the KV transfer mechanism.
            """
            self.model_path = model_path
            # vLLM-like served model id: directory name of model_path
            self.model_id = os.path.basename(os.path.normpath(model_path)) or "model"
            self.device = device
            self.dtype = dtype
            self.tensor_parallel_size = tensor_parallel_size
            self.pipeline_parallel_size = pipeline_parallel_size
            self.pipeline_parallel_stage = pipeline_parallel_stage
            self.master_addr = master_addr
            self.master_port = master_port
            self.moe_ep_backend = moe_ep_backend
            self.moe_ep_size = moe_ep_size
            self.cache_type = cache_type
            self.max_tokens = max_tokens
            self.max_batch_size = max_batch_size
            self.num_blocks = num_blocks
            self.block_size = block_size
            self.max_cache_len = max_cache_len
            self.temperature = temperature
            self.top_p = top_p
            self.top_k = top_k
            self.host = host
            self.port = port
            self.enable_graph = enable_graph
            self.attn_backend = attn_backend
            self.use_mla = use_mla
            self.skip_load = skip_load
            self.weight_load_mode = weight_load_mode
            self.ignore_eos = ignore_eos
            self.kv_transfer_config = kv_transfer_config
            self.enable_prefix_caching = enable_prefix_caching
            self.pre_transpose = pre_transpose
            self.tp_parallel_lm_head = tp_parallel_lm_head
            if tool_call_parser != "none" and tool_call_parser not in TOOL_CALL_FORMATS:
                raise ValueError("Unsupported tool call parser")
            self.tool_call_parser = tool_call_parser
            self.chunked_prefill_size = chunked_prefill_size
            self.enable_mixed_batching = enable_mixed_batching

            self.engine: AsyncLLMEngine = None
            # Set during lifespan after the engine (and its tokenizer) is up;
            # None until then, which makes prepare_agent_request use its fallback.
            self.template_variables: Optional[frozenset] = None
            self.draft_model_path = draft_model_path
            self.num_draft_tokens = num_draft_tokens
            self.enable_deepseek_v4_mtp = enable_deepseek_v4_mtp
            self.nextn_branch_draft_lengths = nextn_branch_draft_lengths
            self.nextn_branch_execution = nextn_branch_execution

            self._standalone_mtp = False

        def start(self, *, standalone=False):
            """Start the HTTP server."""
            self._standalone_mtp = standalone and self.enable_deepseek_v4_mtp
            try:
                app = self._create_app()
                logger.info(f"Starting API Server at {self.host}:{self.port}...")
                uvicorn.run(app, host=self.host, port=self.port)
            finally:
                self._standalone_mtp = False
            logger.info("Inference Server stopped")

        def _exit_failed_standalone_mtp(self, error):
            # This hook runs once, after the engine latches failure and queues ERROR.
            # Leave a short window for HTTP/SSE errors before exiting the failed process.
            timer = threading.Timer(1.0, os._exit, args=(70,))
            timer.daemon = True
            try:
                timer.start()
            except Exception:
                os._exit(70)
            logger.critical(
                "Fatal classic MTP failure, standalone server exiting with code 70: %s",
                error,
            )
    elif _v4_profile == "dynamic_offset":

        def __init__(
            self,
            model_path: str,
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
            max_tokens: int = 4096,
            num_draft_tokens: int = 1,
            max_batch_size: int = 16,
            num_blocks: int = 512,
            block_size: int = 256,
            max_cache_len: int = 4096,
            temperature: float = 1.0,
            top_p: float = 0.8,
            top_k: int = 1,
            host: str = "0.0.0.0",
            port: int = 8000,
            enable_graph: bool = False,
            attn_backend: str = "default",
            use_mla: bool = False,
            skip_load: bool = False,
            weight_load_mode: str = "async",
            ignore_eos: bool = False,
            kv_transfer_config: Optional[KVTransferConfig] = None,
            enable_prefix_caching: bool = True,
            pre_transpose: bool = False,
            tool_call_parser: str = "none",
            chunked_prefill_size: int = 0,
            enable_mixed_batching: bool = False,
            tp_parallel_lm_head: bool | None = None,
        ):
            """Initialize inference server.

            Args:
                model_path: Path to the model directory.
                device: Device type ('cpu', 'cuda', 'mlu', 'moore').
                dtype: Data type ('float16', 'bfloat16', 'float32').
                tensor_parallel_size: Number of devices for tensor parallelism.
                moe_ep_backend: MoE expert-parallel backend.
                moe_ep_size: MoE expert-parallel size.
                cache_type: Cache type ('paged' or 'static').
                max_tokens: Default maximum tokens to generate.
                max_batch_size: Maximum batch size for inference (only for paged cache).
                num_blocks: Number of KV cache blocks (only for paged cache).
                block_size: Size of each KV cache block (only for paged cache).
                max_cache_len: Maximum sequence length (only for static cache).
                temperature: Default sampling temperature.
                top_p: Default top-p sampling parameter.
                top_k: Default top-k sampling parameter.
                host: Server host address.
                port: Server port number.
                enable_graph: Whether to enable graph compiling.
                tp_parallel_lm_head: Override the model default for TP sharding of the LM head.
                attn_backend: Attention backend to use ('default', 'flash-attn').
                use_mla: Whether to use DeepSeek V2 MLA attention when supported.
                skip_load: Whether to skip loading model weights.
                weight_load_mode: Weight loading mode across tensor-parallel workers.
                ignore_eos: Whether to ignore EOS tokens during generation.
                kv_transfer_config: Optional configuration for the KV transfer mechanism.
            """
            self.model_path = model_path
            # vLLM-like served model id: directory name of model_path
            self.model_id = os.path.basename(os.path.normpath(model_path)) or "model"
            self.device = device
            self.dtype = dtype
            self.tensor_parallel_size = tensor_parallel_size
            self.pipeline_parallel_size = pipeline_parallel_size
            self.pipeline_parallel_stage = pipeline_parallel_stage
            self.master_addr = master_addr
            self.master_port = master_port
            self.moe_ep_backend = moe_ep_backend
            self.moe_ep_size = moe_ep_size
            self.cache_type = cache_type
            self.max_tokens = max_tokens
            self.num_draft_tokens = num_draft_tokens
            self.max_batch_size = max_batch_size
            self.num_blocks = num_blocks
            self.block_size = block_size
            self.max_cache_len = max_cache_len
            self.temperature = temperature
            self.top_p = top_p
            self.top_k = top_k
            self.host = host
            self.port = port
            self.enable_graph = enable_graph
            self.attn_backend = attn_backend
            self.use_mla = use_mla
            self.skip_load = skip_load
            self.weight_load_mode = weight_load_mode
            self.ignore_eos = ignore_eos
            self.kv_transfer_config = kv_transfer_config
            self.enable_prefix_caching = enable_prefix_caching
            self.pre_transpose = pre_transpose
            self.tp_parallel_lm_head = tp_parallel_lm_head
            if tool_call_parser != "none" and tool_call_parser not in TOOL_CALL_FORMATS:
                raise ValueError("Unsupported tool call parser")
            self.tool_call_parser = tool_call_parser
            self.chunked_prefill_size = chunked_prefill_size
            self.enable_mixed_batching = enable_mixed_batching

            self.engine: AsyncLLMEngine = None
            # Set during lifespan after the engine (and its tokenizer) is up;
            # None until then, which makes prepare_agent_request use its fallback.
            self.template_variables: Optional[frozenset] = None

        def start(self):
            """Start the HTTP server."""
            app = self._create_app()
            logger.info(f"Starting API Server at {self.host}:{self.port}...")
            uvicorn.run(app, host=self.host, port=self.port)
            logger.info("Inference Server stopped")
    else:

        def __init__(
            self,
            model_path: str,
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
            max_tokens: int = 4096,
            max_batch_size: int = 16,
            num_blocks: int = 512,
            block_size: int = 256,
            max_cache_len: int = 4096,
            temperature: float = 1.0,
            top_p: float = 0.8,
            top_k: int = 1,
            host: str = "0.0.0.0",
            port: int = 8000,
            enable_graph: bool = False,
            attn_backend: str = "default",
            use_mla: bool = False,
            skip_load: bool = False,
            weight_load_mode: str = "async",
            ignore_eos: bool = False,
            kv_transfer_config: Optional[KVTransferConfig] = None,
            enable_prefix_caching: bool = True,
            pre_transpose: bool = False,
            tool_call_parser: str = "none",
            chunked_prefill_size: int = 0,
            enable_mixed_batching: bool = False,
            tp_parallel_lm_head: bool | None = None,
        ):
            """Initialize inference server.

            Args:
                model_path: Path to the model directory.
                device: Device type ('cpu', 'cuda', 'mlu', 'moore').
                dtype: Data type ('float16', 'bfloat16', 'float32').
                tensor_parallel_size: Number of devices for tensor parallelism.
                moe_ep_backend: MoE expert-parallel backend.
                moe_ep_size: MoE expert-parallel size.
                cache_type: Cache type ('paged' or 'static').
                max_tokens: Default maximum tokens to generate.
                max_batch_size: Maximum batch size for inference (only for paged cache).
                num_blocks: Number of KV cache blocks (only for paged cache).
                block_size: Size of each KV cache block (only for paged cache).
                max_cache_len: Maximum sequence length (only for static cache).
                temperature: Default sampling temperature.
                top_p: Default top-p sampling parameter.
                top_k: Default top-k sampling parameter.
                host: Server host address.
                port: Server port number.
                enable_graph: Whether to enable graph compiling.
                tp_parallel_lm_head: Override the model default for TP sharding of the LM head.
                attn_backend: Attention backend to use ('default', 'flash-attn').
                use_mla: Whether to use DeepSeek V2 MLA attention when supported.
                skip_load: Whether to skip loading model weights.
                weight_load_mode: Weight loading mode across tensor-parallel workers.
                ignore_eos: Whether to ignore EOS tokens during generation.
                kv_transfer_config: Optional configuration for the KV transfer mechanism.
            """
            self.model_path = model_path
            # vLLM-like served model id: directory name of model_path
            self.model_id = os.path.basename(os.path.normpath(model_path)) or "model"
            self.device = device
            self.dtype = dtype
            self.tensor_parallel_size = tensor_parallel_size
            self.pipeline_parallel_size = pipeline_parallel_size
            self.pipeline_parallel_stage = pipeline_parallel_stage
            self.master_addr = master_addr
            self.master_port = master_port
            self.moe_ep_backend = moe_ep_backend
            self.moe_ep_size = moe_ep_size
            self.cache_type = cache_type
            self.max_tokens = max_tokens
            self.max_batch_size = max_batch_size
            self.num_blocks = num_blocks
            self.block_size = block_size
            self.max_cache_len = max_cache_len
            self.temperature = temperature
            self.top_p = top_p
            self.top_k = top_k
            self.host = host
            self.port = port
            self.enable_graph = enable_graph
            self.attn_backend = attn_backend
            self.use_mla = use_mla
            self.skip_load = skip_load
            self.weight_load_mode = weight_load_mode
            self.ignore_eos = ignore_eos
            self.kv_transfer_config = kv_transfer_config
            self.enable_prefix_caching = enable_prefix_caching
            self.pre_transpose = pre_transpose
            self.tp_parallel_lm_head = tp_parallel_lm_head
            if tool_call_parser != "none" and tool_call_parser not in TOOL_CALL_FORMATS:
                raise ValueError("Unsupported tool call parser")
            self.tool_call_parser = tool_call_parser
            self.chunked_prefill_size = chunked_prefill_size
            self.enable_mixed_batching = enable_mixed_batching

            self.engine: AsyncLLMEngine = None
            # Set during lifespan after the engine (and its tokenizer) is up;
            # None until then, which makes prepare_agent_request use its fallback.
            self.template_variables: Optional[frozenset] = None

        def start(self):
            """Start the HTTP server."""
            app = self._create_app()
            logger.info(f"Starting API Server at {self.host}:{self.port}...")
            uvicorn.run(app, host=self.host, port=self.port)
            logger.info("Inference Server stopped")

    async def _warm_paged_decode(self):
        """Populate the largest scheduler batch through regular engine requests."""

        async def drain(request):
            async for output in self.engine.stream_request(
                request,
                timeout=DEFAULT_STREAM_TIMEOUT,
                request_timeout=DEFAULT_REQUEST_TIMEOUT,
            ):
                if output.finished:
                    if output.finish_reason != FinishReason.LENGTH:
                        raise RuntimeError(
                            f"Graph warmup stopped with {output.finish_reason}"
                        )
                    return
            raise RuntimeError("Missing Graph warmup completion")

        start = asyncio.get_running_loop().time()
        # Keep warmup in a single page per request. Limit speculative
        # decoding to one verification to avoid creating tail-batch plans.
        batch_size = min(self.max_batch_size, self.num_blocks)
        steps = 3 if self.enable_deepseek_v4_mtp else 8
        budget = int(
            os.getenv("INFINILM_MAX_NUM_BATCHED_TOKENS", batch_size * self.block_size)
        )
        length = min(self.block_size, budget // batch_size, self.max_cache_len) - steps
        if length <= 0:
            logger.info("Skipping decode warmup for a small paged cache")
            return
        seed = self.engine.engine.tokenize("Graph warmup.")
        prompt = (seed * ((length + len(seed) - 1) // len(seed)))[:length]
        requests = [
            self.engine.add_request(
                messages=None,
                prompt_token_ids=prompt.copy(),
                sampling_params=SamplingParams(
                    temperature=0.0,
                    top_p=1.0,
                    top_k=1,
                    max_tokens=steps,
                    ignore_eos=True,
                ),
                request_id=f"startup-graph-{idx}",
            )
            for idx in range(batch_size)
        ]
        await asyncio.gather(*(drain(request) for request in requests))
        logger.info(
            "Paged decode warmup completed for %d requests in %.3f seconds",
            batch_size,
            asyncio.get_running_loop().time() - start,
        )

    def _create_app(self):
        """Create FastAPI application."""

        @asynccontextmanager
        async def lifespan(app: FastAPI):
            if _v4_profile == "block_fp8":
                self.engine = AsyncLLMEngine(
                    model_path=self.model_path,
                    draft_model_path=self.draft_model_path,
                    num_draft_tokens=self.num_draft_tokens,
                    device=self.device,
                    dtype=self.dtype,
                    tensor_parallel_size=self.tensor_parallel_size,
                    pipeline_parallel_size=self.pipeline_parallel_size,
                    pipeline_parallel_stage=self.pipeline_parallel_stage,
                    master_addr=self.master_addr,
                    master_port=self.master_port,
                    moe_ep_backend=self.moe_ep_backend,
                    moe_ep_size=self.moe_ep_size,
                    cache_type=self.cache_type,
                    static_cache_capacity=self.max_batch_size
                    if self.cache_type == "static"
                    else 1,
                    max_batch_size=self.max_batch_size,
                    max_tokens=self.max_tokens,
                    num_blocks=self.num_blocks,
                    block_size=self.block_size,
                    max_cache_len=self.max_cache_len,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    top_k=self.top_k,
                    enable_graph=self.enable_graph,
                    attn_backend=self.attn_backend,
                    use_mla=self.use_mla,
                    skip_load=self.skip_load,
                    weight_load_mode=self.weight_load_mode,
                    kv_transfer_config=self.kv_transfer_config,
                    enable_prefix_caching=self.enable_prefix_caching,
                    pre_transpose=self.pre_transpose,
                    tp_parallel_lm_head=self.tp_parallel_lm_head,
                    chunked_prefill_size=self.chunked_prefill_size,
                    enable_mixed_batching=self.enable_mixed_batching,
                )
            elif _v4_profile in ("channel_int8", "packed_int4"):
                self.engine = AsyncLLMEngine(
                    model_path=self.model_path,
                    draft_model_path=self.draft_model_path,
                    num_draft_tokens=self.num_draft_tokens,
                    enable_deepseek_v4_mtp=self.enable_deepseek_v4_mtp,
                    nextn_branch_draft_lengths=self.nextn_branch_draft_lengths,
                    nextn_branch_execution=self.nextn_branch_execution,
                    device=self.device,
                    dtype=self.dtype,
                    tensor_parallel_size=self.tensor_parallel_size,
                    pipeline_parallel_size=self.pipeline_parallel_size,
                    pipeline_parallel_stage=self.pipeline_parallel_stage,
                    master_addr=self.master_addr,
                    master_port=self.master_port,
                    moe_ep_backend=self.moe_ep_backend,
                    moe_ep_size=self.moe_ep_size,
                    cache_type=self.cache_type,
                    max_batch_size=self.max_batch_size,
                    max_tokens=self.max_tokens,
                    num_blocks=self.num_blocks,
                    block_size=self.block_size,
                    max_cache_len=self.max_cache_len,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    top_k=self.top_k,
                    enable_graph=self.enable_graph,
                    attn_backend=self.attn_backend,
                    use_mla=self.use_mla,
                    skip_load=self.skip_load,
                    weight_load_mode=self.weight_load_mode,
                    kv_transfer_config=self.kv_transfer_config,
                    enable_prefix_caching=self.enable_prefix_caching,
                    pre_transpose=self.pre_transpose,
                    tp_parallel_lm_head=self.tp_parallel_lm_head,
                    chunked_prefill_size=self.chunked_prefill_size,
                    enable_mixed_batching=self.enable_mixed_batching,
                )
                if self._standalone_mtp:
                    self.engine._fatal_error_handler = self._exit_failed_standalone_mtp
            elif _v4_profile == "dynamic_offset":
                self.engine = AsyncLLMEngine(
                    model_path=self.model_path,
                    device=self.device,
                    dtype=self.dtype,
                    tensor_parallel_size=self.tensor_parallel_size,
                    pipeline_parallel_size=self.pipeline_parallel_size,
                    pipeline_parallel_stage=self.pipeline_parallel_stage,
                    master_addr=self.master_addr,
                    master_port=self.master_port,
                    moe_ep_backend=self.moe_ep_backend,
                    moe_ep_size=self.moe_ep_size,
                    cache_type=self.cache_type,
                    max_batch_size=self.max_batch_size,
                    max_tokens=self.max_tokens,
                    num_draft_tokens=self.num_draft_tokens,
                    num_blocks=self.num_blocks,
                    block_size=self.block_size,
                    max_cache_len=self.max_cache_len,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    top_k=self.top_k,
                    enable_graph=self.enable_graph,
                    attn_backend=self.attn_backend,
                    use_mla=self.use_mla,
                    skip_load=self.skip_load,
                    weight_load_mode=self.weight_load_mode,
                    kv_transfer_config=self.kv_transfer_config,
                    enable_prefix_caching=self.enable_prefix_caching,
                    pre_transpose=self.pre_transpose,
                    tp_parallel_lm_head=self.tp_parallel_lm_head,
                    chunked_prefill_size=self.chunked_prefill_size,
                    enable_mixed_batching=self.enable_mixed_batching,
                )
            elif _v4_profile == "dspark":
                self.engine = AsyncLLMEngine(
                    model_path=self.model_path,
                    device=self.device,
                    dtype=self.dtype,
                    tensor_parallel_size=self.tensor_parallel_size,
                    pipeline_parallel_size=self.pipeline_parallel_size,
                    pipeline_parallel_stage=self.pipeline_parallel_stage,
                    master_addr=self.master_addr,
                    master_port=self.master_port,
                    moe_ep_backend=self.moe_ep_backend,
                    moe_ep_size=self.moe_ep_size,
                    cache_type=self.cache_type,
                    max_batch_size=self.max_batch_size,
                    max_tokens=self.max_tokens,
                    num_blocks=self.num_blocks,
                    block_size=self.block_size,
                    max_cache_len=self.max_cache_len,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    top_k=self.top_k,
                    enable_graph=self.enable_graph,
                    attn_backend=self.attn_backend,
                    use_mla=self.use_mla,
                    skip_load=self.skip_load,
                    weight_load_mode=self.weight_load_mode,
                    kv_transfer_config=self.kv_transfer_config,
                    enable_prefix_caching=self.enable_prefix_caching,
                    pre_transpose=self.pre_transpose,
                    tp_parallel_lm_head=self.tp_parallel_lm_head,
                    chunked_prefill_size=self.chunked_prefill_size,
                    enable_mixed_batching=self.enable_mixed_batching,
                )
            else:
                self.engine = AsyncLLMEngine(
                    model_path=self.model_path,
                    device=self.device,
                    dtype=self.dtype,
                    tensor_parallel_size=self.tensor_parallel_size,
                    pipeline_parallel_size=self.pipeline_parallel_size,
                    pipeline_parallel_stage=self.pipeline_parallel_stage,
                    master_addr=self.master_addr,
                    master_port=self.master_port,
                    moe_ep_backend=self.moe_ep_backend,
                    moe_ep_size=self.moe_ep_size,
                    cache_type=self.cache_type,
                    max_batch_size=self.max_batch_size,
                    max_tokens=self.max_tokens,
                    num_blocks=self.num_blocks,
                    block_size=self.block_size,
                    max_cache_len=self.max_cache_len,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    top_k=self.top_k,
                    enable_graph=self.enable_graph,
                    attn_backend=self.attn_backend,
                    use_mla=self.use_mla,
                    skip_load=self.skip_load,
                    weight_load_mode=self.weight_load_mode,
                    kv_transfer_config=self.kv_transfer_config,
                    enable_prefix_caching=self.enable_prefix_caching,
                    pre_transpose=self.pre_transpose,
                    tp_parallel_lm_head=self.tp_parallel_lm_head,
                    chunked_prefill_size=self.chunked_prefill_size,
                    enable_mixed_batching=self.enable_mixed_batching,
                )
            self.engine.start()
            if (
                _v4_profile == "packed_int4"
                and self.enable_graph
                and self.kv_transfer_config is None
                and not self.enable_prefix_caching
                and self.cache_type == "paged"
                and os.getenv("INFINILM_DSV4_WARM_DECODE") == "1"
            ):
                try:
                    await self._warm_paged_decode()
                except BaseException:
                    self.engine.stop()
                    raise
            # Discover which thinking switch (if any) the model's chat template
            # references, so protocol translation injects only what the
            # template understands. Unavailable template source -> None, and
            # prepare_agent_request keeps its conservative fallback.
            template_src = getattr(self.engine.tokenizer, "chat_template", None)
            # transformers may store the template as a dict of named variants;
            # only a plain string is analyzable, anything else falls back.
            if not isinstance(template_src, str):
                template_src = None
            self.template_variables = discover_template_variables(template_src)
            switches = (
                sorted(self.template_variables & {"enable_thinking", "thinking"})
                if self.template_variables is not None
                else None
            )
            logger.info(f"Engine initialized with model at {self.model_path}")
            logger.info(f"  enable_graph: {self.enable_graph}")
            logger.info(f"  template thinking switches: {switches}")
            yield
            self.engine.stop()

        app = FastAPI(lifespan=lifespan)
        self._register_routes(app)
        return app

    def _register_routes(self, app: FastAPI):
        """Register API routes."""

        # OpenAI-compatible text completions endpoint.
        # Support both legacy path and OpenAI-style /v1 prefix.
        @app.post("/completions")
        @app.post("/v1/completions")
        async def completions(request: Request):
            try:
                data = await request.json()
            except Exception as e:
                logger.error(f"Failed to parse request JSON: {e}")
                return JSONResponse(content={"error": "Invalid JSON"}, status_code=400)

            if not isinstance(data, dict):
                return JSONResponse(
                    content={"error": "Request must be an object"}, status_code=400
                )
            if not data.get("prompt"):
                return JSONResponse(
                    content={"error": "No prompt provided"}, status_code=400
                )

            request_id = f"cmpl-{uuid.uuid4().hex}"
            prompts = data["prompt"]
            if (
                _v4_profile == "full_int8"
                and isinstance(prompts, list)
                and isinstance(prompts[0], list)
            ):
                if data.get("stream") or not all(
                    isinstance(x, list) and x for x in prompts
                ):
                    return JSONResponse(
                        {
                            "error": "Expected nonempty token rows and nonstreaming output"
                        },
                        status_code=400,
                    )
                results = await asyncio.gather(
                    *(
                        self._completions(
                            f"{request_id}-{i}", dict(data, prompt=row), request
                        )
                        for i, row in enumerate(prompts)
                    )
                )
                for result in results:
                    if isinstance(result, JSONResponse):
                        return result
                return dict(
                    id=request_id,
                    object="text_completion",
                    created=int(time.time()),
                    model=self.model_id,
                    choices=[
                        dict(r["choices"][0], index=i) for i, r in enumerate(results)
                    ],
                    usage={
                        k: sum(r["usage"][k] for r in results)
                        for k in results[0]["usage"]
                    },
                )
            return await self._completions(request_id, data, request)

        # OpenAI-compatible chat completions endpoint.
        # Support both legacy path and OpenAI-style /v1 prefix for proxy/router compatibility.
        @app.post("/chat/completions")
        @app.post("/v1/chat/completions")
        async def chat_completions(request: Request):
            try:
                data = await request.json()
                # logger.debug(f"Received request data: {data}")
            except Exception as e:
                logger.error(f"Failed to parse request JSON: {e}")
                return JSONResponse(content={"error": "Invalid JSON"}, status_code=400)

            if not isinstance(data, dict):
                return JSONResponse(
                    content={"error": "Request must be an object"}, status_code=400
                )

            if not data.get("messages"):
                if not data.get("prompt"):
                    return JSONResponse(
                        content={"error": "No message provided"}, status_code=400
                    )
                else:
                    data["messages"] = [{"role": "user", "content": data.get("prompt")}]

            # Normalize messages to handle multimodal content (list format)
            data["messages"] = data.get("messages", [])

            try:
                data, schemas, choice = prepare_agent_request(
                    data, self.tool_call_parser, self.template_variables
                )
                data["_agent_schemas"] = schemas
                data["_agent_choice"] = choice
                # Validate sampling before starting an SSE response.
                self._build_sampling_params(data)
            except (ValueError, TypeError) as e:
                return JSONResponse(
                    content={
                        "error": {"message": str(e), "type": "invalid_request_error"}
                    },
                    status_code=400,
                )

            stream = data.get("stream", False)
            request_id = f"cmpl-{uuid.uuid4().hex}"

            if stream:
                return StreamingResponse(
                    self._stream_chat(request_id, data, request),
                    media_type="text/event-stream",
                )
            else:
                response = await self._chat(request_id, data, request)
                if isinstance(response, JSONResponse):
                    return response
                return JSONResponse(content=response)

        @app.get("/health")
        async def health():
            # Expose engine health so babysitter/registry can treat backend as unhealthy.
            if (
                self.engine is not None
                and hasattr(self.engine, "is_healthy")
                and not self.engine.is_healthy()
            ):
                return JSONResponse(content={"status": "unhealthy"}, status_code=503)
            return {"status": "healthy"}

        def _models_payload():
            return {
                "object": "list",
                "data": [
                    {
                        "id": self.model_id,
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "infinilm",
                    }
                ],
            }

        # Support both /v1/models (OpenAI) and /models (common legacy) for compatibility.
        @app.get("/v1/models")
        async def list_models():
            return _models_payload()

        @app.get("/models")
        async def list_models_legacy():
            return _models_payload()

    def _normalize_messages(self, messages: list) -> list:
        """Normalize messages to handle multimodal content (list format).

        Converts content from list format [{"type": "text", "text": "..."}]
        to string format for chat template compatibility.
        """
        normalized = []
        for msg in messages:
            if not isinstance(msg, dict):
                normalized.append(msg)
                continue

            content = msg.get("content")
            if isinstance(content, list):
                # Extract text from multimodal content list
                text_parts = []
                for part in content:
                    if isinstance(part, dict):
                        if part.get("type") == "text" and "text" in part:
                            text_parts.append(part["text"])
                        elif isinstance(part, str):
                            text_parts.append(part)
                    elif isinstance(part, str):
                        text_parts.append(part)
                # Join all text parts
                normalized_msg = msg.copy()
                normalized_msg["content"] = "".join(text_parts) if text_parts else ""
                normalized.append(normalized_msg)
            else:
                normalized.append(msg)

        return normalized

    def _build_sampling_params(self, data: dict) -> SamplingParams:
        """Build SamplingParams from request data."""
        # Support both:
        # - top-level OpenAI-ish fields: temperature/top_p/top_k/max_tokens/stop
        # - nested dict: sampling_params: { ... }
        sp = data.get("sampling_params") or {}
        if not isinstance(sp, dict):
            sp = {}

        def pick(keys: str | tuple[str, ...], default):
            """Resolve request fields before falling back to the server default."""
            if isinstance(keys, str):
                keys = (keys,)
            # Top-level OpenAI fields take priority over the compatibility
            # sampling_params object, including when aliases are mixed.
            for source in (data, sp):
                for key in keys:
                    if key in source and source[key] is not None:
                        return source[key]
            return default

        max_tokens = pick(
            ("max_tokens", "max_completion_tokens", "max_new_tokens"),
            self.max_tokens,
        )
        if max_tokens is not None:
            if _v4_profile in ("channel_int8", "packed_int4"):
                if self.enable_deepseek_v4_mtp:
                    if type(max_tokens) is not int or max_tokens < 0:
                        raise ValueError(
                            "classic MTP max_tokens must be a non-negative integer"
                        )
                else:
                    max_tokens = int(max_tokens)
                    if max_tokens <= 0:
                        raise ValueError("max_tokens must be greater than 0")
            else:
                max_tokens = int(max_tokens)
                if max_tokens <= 0:
                    raise ValueError("max_tokens must be greater than 0")

        if _v4_profile == "dspark" and (
            pick("temperature", self.temperature) != 0
            and pick("top_k", self.top_k) != 1
        ):
            raise ValueError("DSpark requires greedy sampling")
        ignore_eos = pick("ignore_eos", self.ignore_eos)
        if not isinstance(ignore_eos, bool):
            raise TypeError("ignore_eos must be a boolean")

        stop = pick("stop", None)
        if isinstance(stop, str):
            stop = [stop]
        if _v4_profile in ("channel_int8", "packed_int4"):
            stop_token_ids = None
            nextn_options = {}
            temperature, top_p, top_k = (
                pick("temperature", self.temperature),
                pick("top_p", self.top_p),
                pick("top_k", self.top_k),
            )
            if self.enable_deepseek_v4_mtp:
                n = pick("n", 1)
                if type(n) is not int or n != 1:
                    raise ValueError("classic NextN supports integer n=1 only")
                if stop is not None:
                    validate_stop_strings(stop)
                stop_token_ids = pick("stop_token_ids", [])
                validate_stop_token_ids(stop_token_ids)
                nextn_options = {
                    "do_sample": pick("do_sample", False),
                    "seed": pick("seed", None),
                    "presence_penalty": pick("presence_penalty", 0.0),
                    "frequency_penalty": pick("frequency_penalty", 0.0),
                    "repetition_penalty": pick("repetition_penalty", 1.0),
                }
                if nextn_options["do_sample"] is True:
                    if self.enable_graph:
                        raise ValueError(
                            "classic stochastic MTP requires eager execution"
                        )
                    if getattr(self, "nextn_branch_draft_lengths", None):
                        raise ValueError(
                            "classic stochastic MTP requires a single draft chain"
                        )
                    for key, default in (
                        ("min_p", 0),
                        ("typical_p", 1),
                        ("min_tokens", 0),
                        ("min_new_tokens", 0),
                    ):
                        if pick(key, default) != default:
                            raise ValueError(
                                f"classic stochastic MTP does not support nondefault {key}"
                            )
                    if pick("logit_bias", {}):
                        raise ValueError(
                            "classic stochastic MTP does not support logit_bias"
                        )
            if nextn_options.get("do_sample") is not True:
                temperature, top_p, top_k = float(temperature), float(top_p), int(top_k)
            params = SamplingParams(
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                max_tokens=max_tokens,
                stop=stop,
                stop_token_ids=stop_token_ids,
                ignore_eos=ignore_eos,
                **nextn_options,
            )
            if self.enable_deepseek_v4_mtp:
                from infinilm.llm.model_runner.deepseek_v4_mtp_sampling import (
                    validate_request_sampling,
                )

                validate_request_sampling(params)
            return params
        else:
            params = SamplingParams(
                temperature=float(pick("temperature", self.temperature)),
                top_p=float(pick("top_p", self.top_p)),
                top_k=int(pick("top_k", self.top_k)),
                max_tokens=max_tokens,
                stop=stop,
                ignore_eos=ignore_eos,
            )
            if _v4_profile == "full_int8" and os.getenv("INFINILM_V4_SERVE") == "1":
                if params.temperature != 0 and params.top_k != 1:
                    raise ValueError(
                        "Full INT8 graph decoding requires deterministic sampling"
                    )
            return params

    async def _stream_chat(self, request_id: str, data: dict, http_request: Request):
        """Handle streaming chat request."""
        req = None
        _abort_reason = FinishReason.CANCELED
        parser = None

        try:
            messages = data.get("messages", [])
            sampling_params = self._build_sampling_params(data)

            req = self.engine.add_chat_request(
                messages=messages,
                sampling_params=sampling_params,
                request_id=request_id,
                request_data=data,
                add_generation_prompt=bool(data.get("add_generation_prompt", True)),
                chat_template_kwargs=data.get("chat_template_kwargs") or {},
            )
            parser = self._agent_parser(data, req)

            yield sse_json(
                chunk_json(request_id, role="assistant", model=self.model_id)
            )

            async for token_output in self.engine.stream_request(
                req,
                timeout=DEFAULT_STREAM_TIMEOUT,
                request_timeout=DEFAULT_REQUEST_TIMEOUT,
            ):
                # Check client disconnect
                if await http_request.is_disconnected():
                    logger.info(f"Client disconnected for request {request_id}")
                    break

                if token_output.finish_reason == FinishReason.TIMEOUT:
                    _abort_reason = FinishReason.TIMEOUT
                    logger.warning(f"Request {request_id} exceeded its deadline")
                    if req and not req.is_finished():
                        self.engine.add_aborted_req(req, FinishReason.TIMEOUT)
                    yield sse_json(
                        {
                            "error": {
                                "message": "Request deadline exceeded",
                                "type": "timeout_error",
                            }
                        }
                    )
                    yield sse_json(
                        chunk_json(
                            request_id,
                            finish_reason="timeout",
                            model=self.model_id,
                        )
                    )
                    break

                if token_output.token_text:
                    events = (
                        parser.feed(token_output.token_text)
                        if parser
                        else [{"content": token_output.token_text}]
                    )
                    for delta in events:
                        chunk = chunk_json(request_id, model=self.model_id)
                        chunk["choices"][0]["delta"] = delta
                        yield sse_json(chunk)

                if token_output.finished:
                    finish_reason = self._convert_finish_reason(
                        token_output.finish_reason
                    )
                    if parser:
                        for delta in parser.feed(
                            "", final=True, finish_reason=finish_reason or "stop"
                        ):
                            last = chunk_json(request_id, model=self.model_id)
                            last["choices"][0]["delta"] = delta
                            yield sse_json(last)
                        finish_reason = parser.finish_reason(finish_reason)
                    yield sse_json(
                        chunk_json(
                            request_id, finish_reason=finish_reason, model=self.model_id
                        )
                    )
                    if data.get("stream_options", {}).get("include_usage"):
                        yield sse_json(
                            {
                                "id": request_id,
                                "object": "chat.completion.chunk",
                                "created": int(time.time()),
                                "model": self.model_id,
                                "choices": [],
                                "usage": {
                                    "prompt_tokens": req.get_prompt_length(),
                                    "completion_tokens": req.get_num_generated_tokens(),
                                    "total_tokens": req.get_total_length(),
                                },
                            }
                        )
                    break

        except asyncio.CancelledError:
            # Starlette cancelled us (client disconnected); stream_request will be
            # aclose()'d automatically via the async-for destructor.
            logger.info(f"Request {request_id} was cancelled")
            raise

        except RequestBudgetError as e:
            # Client-input errors (e.g. the KV admission budget): emit an
            # error chunk (headers already sent) with a 400-style body, then
            # end the stream. AgentProtocolError is NOT this type, so
            # model-output errors keep falling to the 502 path below.
            logger.info(f"Rejected stream request {request_id}: {e}")
            yield sse_json(
                {
                    "error": {
                        "message": str(e),
                        "type": "invalid_request_error",
                    }
                }
            )
            yield sse_json(
                chunk_json(
                    request_id,
                    content=f"[Error: {str(e)}]",
                    finish_reason="error",
                    model=self.model_id,
                )
            )

        except Exception as e:
            logger.error(f"Stream error for {request_id}: {e}", exc_info=True)
            _abort_reason = FinishReason.ERROR
            if req and not req.is_finished():
                self.engine.add_aborted_req(req, _abort_reason)
            error_chunk = (
                error_json(e)
                if self.tool_call_parser != "none"
                else chunk_json(
                    request_id,
                    content=f"[Error: {str(e)}]",
                    finish_reason="error",
                    model=self.model_id,
                )
            )
            yield sse_json(error_chunk)

        finally:
            # Unified abort: reason is ERROR if we got here via Exception, else CANCELED.
            # req.close() is handled by stream_request.finally.
            if req and not req.is_finished():
                self.engine.add_aborted_req(req, _abort_reason)
        yield "data: [DONE]\n\n"

    async def _chat(self, request_id: str, data: dict, http_request: Request):
        """Handle non-streaming chat request."""
        req = None
        _abort_reason = FinishReason.CANCELED
        if _v4_profile == "dynamic_offset":
            try:
                messages = data.get("messages", [])
                sampling_params = self._build_sampling_params(data)

                req = self.engine.add_chat_request(
                    messages=messages,
                    sampling_params=sampling_params,
                    request_id=request_id,
                    request_data=data,
                    add_generation_prompt=bool(data.get("add_generation_prompt", True)),
                    chat_template_kwargs=data.get("chat_template_kwargs") or {},
                )

                # Collect all generated tokens
                output_text = ""
                async for token_output in self.engine.stream_request(
                    req,
                    timeout=DEFAULT_STREAM_TIMEOUT,
                    request_timeout=DEFAULT_REQUEST_TIMEOUT,
                ):
                    # Check client disconnect
                    if await http_request.is_disconnected():
                        logger.info(f"Client disconnected for request {request_id}")
                        break

                    # Request-level timeout is handled inside stream_request.
                    if token_output.finish_reason == FinishReason.TIMEOUT:
                        _abort_reason = FinishReason.TIMEOUT
                        logger.warning(f"Request {request_id} exceeded its deadline")
                        if req and not req.is_finished():
                            self.engine.add_aborted_req(req, FinishReason.TIMEOUT)
                        return JSONResponse(
                            content={
                                "error": {
                                    "message": "Request deadline exceeded",
                                    "type": "timeout_error",
                                }
                            },
                            status_code=504,
                        )

                    if token_output.token_text:
                        output_text += token_output.token_text

                    if token_output.finished:
                        break

                output_text = output_text.strip()
                finish_reason = self._convert_finish_reason(req.finish_reason)

                if req.finish_reason == FinishReason.ERROR:
                    return JSONResponse(
                        content={
                            "error": {
                                "message": "inference engine failed",
                                "type": "engine_error",
                            }
                        },
                        status_code=500,
                    )

                response = completion_json(
                    request_id,
                    content=output_text,
                    role="assistant",
                    finish_reason=finish_reason or "stop",
                    model=self.model_id,
                    prompt_tokens=req.get_prompt_length(),
                    completion_tokens=req.get_num_generated_tokens(),
                    total_tokens=req.get_total_length(),
                )
                parser = self._agent_parser(data, req)
                if parser:
                    response["choices"][0]["message"] = collect_message(
                        parser.feed(
                            output_text,
                            final=True,
                            finish_reason=finish_reason or "stop",
                        )
                    )
                    response["choices"][0]["finish_reason"] = parser.finish_reason(
                        finish_reason or "stop"
                    )
                return response

            except asyncio.CancelledError:
                logger.info(f"Request {request_id} was cancelled")
                raise

            except RequestBudgetError as e:
                # Client-input error (e.g. prompt+max_tokens beyond the KV
                # admission budget): 400. Model-output protocol errors are not
                # this type, so they keep reaching the 502 handler below.
                logger.info(f"Rejected request {request_id}: {e}")
                return JSONResponse(
                    content={
                        "error": {"message": str(e), "type": "invalid_request_error"}
                    },
                    status_code=400,
                )

            except Exception as e:
                logger.error(f"Chat error for {request_id}: {e}", exc_info=True)
                _abort_reason = FinishReason.ERROR
                if self.tool_call_parser == "none":
                    return JSONResponse(content={"error": str(e)}, status_code=500)
                return JSONResponse(
                    content=error_json(e),
                    status_code=502 if isinstance(e, AgentProtocolError) else 500,
                )

            finally:
                # Unified abort: reason is ERROR if we got here via Exception, else CANCELED.
                # req.close() is handled by stream_request.finally.
                if req and not req.is_finished():
                    self.engine.add_aborted_req(req, _abort_reason)
        else:
            try:
                messages = data.get("messages", [])
                sampling_params = self._build_sampling_params(data)

                req = self.engine.add_chat_request(
                    messages=messages,
                    sampling_params=sampling_params,
                    request_id=request_id,
                    request_data=data,
                    add_generation_prompt=bool(data.get("add_generation_prompt", True)),
                    chat_template_kwargs=data.get("chat_template_kwargs") or {},
                )

                # Collect all generated tokens
                output_text = ""
                async for token_output in self.engine.stream_request(
                    req,
                    timeout=DEFAULT_STREAM_TIMEOUT,
                    request_timeout=DEFAULT_REQUEST_TIMEOUT,
                ):
                    # Check client disconnect
                    if await http_request.is_disconnected():
                        logger.info(f"Client disconnected for request {request_id}")
                        break

                    # Request-level timeout is handled inside stream_request.
                    if token_output.finish_reason == FinishReason.TIMEOUT:
                        _abort_reason = FinishReason.TIMEOUT
                        logger.warning(f"Request {request_id} exceeded its deadline")
                        if req and not req.is_finished():
                            self.engine.add_aborted_req(req, FinishReason.TIMEOUT)
                        return JSONResponse(
                            content={
                                "error": {
                                    "message": "Request deadline exceeded",
                                    "type": "timeout_error",
                                }
                            },
                            status_code=504,
                        )

                    if token_output.token_text:
                        output_text += token_output.token_text

                    if token_output.finished:
                        break

                output_text = output_text.strip()
                finish_reason = self._convert_finish_reason(req.finish_reason)

                response = completion_json(
                    request_id,
                    content=output_text,
                    role="assistant",
                    finish_reason=finish_reason or "stop",
                    model=self.model_id,
                    prompt_tokens=req.get_prompt_length(),
                    completion_tokens=req.get_num_generated_tokens(),
                    total_tokens=req.get_total_length(),
                )
                parser = self._agent_parser(data, req)
                if parser:
                    response["choices"][0]["message"] = collect_message(
                        parser.feed(
                            output_text,
                            final=True,
                            finish_reason=finish_reason or "stop",
                        )
                    )
                    response["choices"][0]["finish_reason"] = parser.finish_reason(
                        finish_reason or "stop"
                    )
                return response

            except asyncio.CancelledError:
                logger.info(f"Request {request_id} was cancelled")
                raise

            except RequestBudgetError as e:
                # Client-input error (e.g. prompt+max_tokens beyond the KV
                # admission budget): 400. Model-output protocol errors are not
                # this type, so they keep reaching the 502 handler below.
                logger.info(f"Rejected request {request_id}: {e}")
                return JSONResponse(
                    content={
                        "error": {"message": str(e), "type": "invalid_request_error"}
                    },
                    status_code=400,
                )

            except Exception as e:
                logger.error(f"Chat error for {request_id}: {e}", exc_info=True)
                _abort_reason = FinishReason.ERROR
                if self.tool_call_parser == "none":
                    return JSONResponse(content={"error": str(e)}, status_code=500)
                return JSONResponse(
                    content=error_json(e),
                    status_code=502 if isinstance(e, AgentProtocolError) else 500,
                )

            finally:
                # Unified abort: reason is ERROR if we got here via Exception, else CANCELED.
                # req.close() is handled by stream_request.finally.
                if req and not req.is_finished():
                    self.engine.add_aborted_req(req, _abort_reason)

    async def _stream_completion(self, request_id, req, *, echo, include_usage):
        """Emit only incremental detokenized output from the scheduled request."""
        header = dict(
            id=request_id,
            object="text_completion",
            created=int(time.time()),
            model=self.model_id,
        )

        def event(text, reason=None):
            return sse_json(
                dict(
                    header,
                    choices=[
                        dict(index=0, text=text, logprobs=None, finish_reason=reason)
                    ],
                )
            )

        abort_reason = None
        try:
            if echo:
                yield event(echo)
            async for output in self.engine.stream_request(
                req,
                timeout=DEFAULT_STREAM_TIMEOUT,
                request_timeout=DEFAULT_REQUEST_TIMEOUT,
            ):
                if output.finish_reason in (
                    FinishReason.ERROR,
                    FinishReason.TIMEOUT,
                    FinishReason.CANCELED,
                ):
                    abort_reason = output.finish_reason
                    raise RuntimeError(
                        f"Completion ended with {output.finish_reason.value}"
                    )
                if (
                    output.token_text
                    or output.finished
                    or (
                        getattr(req, "_stream_by_step", False)
                        and _v4_profile in ("dspark", "block_fp8")
                    )
                ):
                    reason = (
                        self._convert_finish_reason(output.finish_reason)
                        if output.finished
                        else None
                    )
                    yield event(output.token_text or "", reason)
                if output.finished:
                    if include_usage:
                        yield sse_json(
                            dict(
                                header,
                                choices=[],
                                usage=dict(
                                    prompt_tokens=req.get_prompt_length(),
                                    completion_tokens=req.get_num_generated_tokens(),
                                    total_tokens=req.get_total_length(),
                                ),
                            )
                        )
                    yield "data: [DONE]\n\n"
                    return
            raise RuntimeError("Completion ended without a terminal event")
        except Exception as exc:
            logger.exception("Completion stream failed for %s", request_id)
            if abort_reason is None:
                abort_reason = FinishReason.ERROR
            yield sse_json(error_json(exc))
            yield "data: [DONE]\n\n"
        finally:
            if not req.is_finished():
                self.engine.add_aborted_req(req, abort_reason or FinishReason.CANCELED)

    async def _completions(self, request_id: str, data: dict, http_request: Request):
        """Handle an OpenAI-compatible text completion."""
        req = None
        _abort_reason = FinishReason.CANCELED
        echo = bool(data.get("echo", False))
        logprobs_requested = data.get("logprobs") is not None
        prompt = data.get("prompt")

        try:
            prompt_ids = None
            # ID prompts support plain generation or teacher-forced scoring.
            if isinstance(prompt, list) and prompt and echo == logprobs_requested:
                tokenizer = self.engine.tokenizer
                # The serving tokenizer has a fixed vocabulary for the lifetime
                # of the loaded model. Some tokenizers enumerate all tokens in
                # __len__, serializing simultaneous HTTP requests on this loop.
                if _v4_profile in ("packed_int4", "full_int8"):
                    cached = getattr(self, "_serving_vocab", None)
                    if cached is None or cached[0] is not tokenizer:
                        cached = (tokenizer, len(tokenizer))
                        self._serving_vocab = cached
                    vocab_size = cached[1]
                elif hasattr(tokenizer, "get_vocab_size"):
                    vocab_size = tokenizer.get_vocab_size()
                else:
                    vocab_size = len(tokenizer)
                if not all(type(t) is int and 0 <= t < vocab_size for t in prompt):
                    return JSONResponse(
                        content={"error": "Invalid prompt token ID"}, status_code=400
                    )
                prompt_ids, prompt = prompt, None
            elif not isinstance(prompt, str) or not prompt:
                return JSONResponse(
                    content={
                        "error": "Provide text or token IDs (echo requires logprobs for IDs)"
                    },
                    status_code=400,
                )
            if logprobs_requested and not echo:
                return JSONResponse(
                    content={
                        "error": "logprobs currently requires echo=True for prompt evaluation"
                    },
                    status_code=400,
                )

            if logprobs_requested:
                result = await self.engine.prompt_logprobs(
                    prompt_ids if prompt_ids is not None else prompt
                )
                if prompt_ids is not None:
                    prompt = self.engine.tokenizer.decode(prompt_ids)
                token_ids = result["token_ids"]
                token_logprobs = result["token_logprobs"]
                tokens = [
                    self.engine.tokenizer.decode([token_id]) for token_id in token_ids
                ]
                return {
                    "id": request_id,
                    "object": "text_completion",
                    "created": int(time.time()),
                    "model": self.model_id,
                    "choices": [
                        {
                            "text": prompt,
                            "index": 0,
                            "logprobs": {
                                "token_logprobs": token_logprobs,
                                "tokens": tokens,
                                "top_logprobs": [],
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": result["prompt_tokens"],
                        "completion_tokens": 0,
                        "total_tokens": result["prompt_tokens"],
                    },
                }

            options = data.get("stream_options")
            if options is None:
                options = {}
            if not isinstance(data.get("stream", False), bool):
                return JSONResponse(
                    content={"error": "Invalid stream"}, status_code=400
                )
            if data.get("stream") and (
                not isinstance(options, dict)
                or not isinstance(options.get("include_usage", False), bool)
            ):
                return JSONResponse(
                    content={"error": "Invalid stream_options"}, status_code=400
                )
            try:
                sampling_params = self._build_sampling_params(data)
            except (TypeError, ValueError) as exc:
                return JSONResponse(content={"error": str(exc)}, status_code=400)
            req = self.engine.add_request(
                messages=None,
                prompt=prompt,
                prompt_token_ids=prompt_ids,
                sampling_params=sampling_params,
                request_id=request_id,
                request_data=data,
                **(
                    {"_stream_by_step": True}
                    if data.get("stream")
                    and (
                        _v4_profile in ("dspark", "block_fp8")
                        or (
                            _v4_profile == "packed_int4"
                            and os.getenv("INFINILM_STREAM_BY_STEP") == "1"
                        )
                    )
                    else {"_coalesce_completion": True}
                    if ((_v4_profile in ("packed_int4", "full_int8")
                         and os.getenv("INFINILM_DSV4_COALESCE_COMPLETION") == "1")
                        or (not _v4_profile and os.getenv("BW_NOTIFY6") == "1"))
                    and not data.get("stream")
                    and (not DEFAULT_REQUEST_TIMEOUT or DEFAULT_REQUEST_TIMEOUT >= 1.0)
                    else {}
                ),
            )

            if data.get("stream"):
                response = StreamingResponse(
                    self._stream_completion(
                        request_id,
                        req,
                        echo=prompt if echo else None,
                        include_usage=options.get("include_usage", False),
                    ),
                    media_type="text/event-stream",
                )
                req = None  # The streaming iterator now owns cancellation.
                return response

            output_text = ""
            async for token_output in self.engine.stream_request(
                req,
                timeout=(
                    DEFAULT_REQUEST_TIMEOUT
                    if hasattr(req, "_next_completion_notice")
                    else DEFAULT_STREAM_TIMEOUT
                ),
                request_timeout=DEFAULT_REQUEST_TIMEOUT,
            ):
                if await http_request.is_disconnected():
                    logger.info(f"Request {request_id} was cancelled")
                    break

                if token_output.finish_reason == FinishReason.TIMEOUT:
                    _abort_reason = FinishReason.TIMEOUT
                    logger.warning(f"Request {request_id} exceeded its deadline")
                    if req and not req.is_finished():
                        self.engine.add_aborted_req(req, FinishReason.TIMEOUT)
                    return JSONResponse(
                        content={
                            "error": {
                                "message": "Request deadline exceeded",
                                "type": "timeout_error",
                            }
                        },
                        status_code=504,
                    )

                if token_output.token_text:
                    output_text += token_output.token_text

                if token_output.finished:
                    break

            finish_reason = self._convert_finish_reason(req.finish_reason)
            if (hasattr(req, "_local_notice6") and req.is_finished()
                    and output_text != req.generated_text):
                raise RuntimeError("Incomplete coalesced completion")
            final_text = prompt + output_text if echo else output_text
            return {
                "id": request_id,
                "object": "text_completion",
                "created": int(time.time()),
                "model": self.model_id,
                "choices": [
                    {
                        "text": final_text,
                        "index": 0,
                        "logprobs": None,
                        "finish_reason": finish_reason or "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": req.get_prompt_length(),
                    "completion_tokens": req.get_num_generated_tokens(),
                    "total_tokens": req.get_total_length(),
                },
            }

        except asyncio.CancelledError:
            logger.info(f"Completion request {request_id} was cancelled")
            raise

        except RequestBudgetError as e:
            # Client-input error, same mapping as the chat endpoints: 400.
            logger.info(f"Rejected completion {request_id}: {e}")
            return JSONResponse(
                content={"error": {"message": str(e), "type": "invalid_request_error"}},
                status_code=400,
            )

        except Exception as e:
            logger.error(f"Completion error: {e}", exc_info=True)
            _abort_reason = FinishReason.ERROR
            return JSONResponse(content={"error": str(e)}, status_code=500)

        finally:
            if req and not req.is_finished():
                self.engine.add_aborted_req(req, _abort_reason)

    def _agent_parser(self, data, req):
        if self.tool_call_parser == "none":
            return None
        return ToolCallParser(
            data.get("_agent_schemas", {}),
            thinking=(getattr(req, "prompt", None) or "")
            .rstrip()
            .endswith(("<think>", "<|open|>think<|sep|>")),
            choice=data.get("_agent_choice", "auto"),
            parallel=data.get("parallel_tool_calls", True),
            parser=self.tool_call_parser,
        )

    def _convert_finish_reason(self, reason: FinishReason) -> str:
        """Convert FinishReason enum to string."""
        if reason is None:
            return None
        if reason in (FinishReason.EOS_TOKEN, FinishReason.STOP_STRING):
            return "stop"

        return reason.value


def setup_logging(log_level: str = "INFO"):
    """Configure logging system with proper formatting and handlers."""
    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    date_format = "%Y-%m-%d %H:%M:%S"

    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format=log_format,
        datefmt=date_format,
        handlers=[
            logging.StreamHandler(sys.stdout),
        ],
        force=True,
    )


def parse_kv_transfer_config(kv_transfer_config_str: str) -> KVTransferConfig:
    """Parse JSON string into KVTransferConfig."""
    kv_dict = json.loads(kv_transfer_config_str)
    if not isinstance(kv_dict, dict):
        raise ValueError("--kv-transfer-config must be a JSON object")

    return KVTransferConfig(
        kv_connector=kv_dict.get("kv_connector", None),
        engine_id=kv_dict.get("engine_id", None),
        kv_role=kv_dict.get("kv_role", None),
        kv_connector_extra_config=kv_dict.get("kv_connector_extra_config", None),
    )


def main():
    cfg = BaseConfig()
    setup_logging(cfg.log_level)
    if _v4_profile in ("channel_int8", "packed_int4"):
        if cfg.enable_deepseek_v4_mtp and cfg.pp != 1:
            raise ValueError(
                "classic DeepSeek V4 MTP does not support pipeline parallelism"
            )
    if cfg.pp > 1 and cfg.node_rank > 0:
        from infinilm.server.pipeline_worker import run_worker

        run_worker(cfg)
        return

    device = cfg.get_device_str(cfg.device)

    kv_transfer_config = None
    if cfg.kv_transfer_config:
        kv_transfer_config = parse_kv_transfer_config(cfg.kv_transfer_config)

    moe_ep_backend, ep = configure_moe_ep_backend(
        cfg.tp, cfg.dp, cfg.ep, cfg.moe_ep_backend, cfg.model
    )
    logger.info(
        "MoE EP backend: %s  TP=%s  DP=%s  EP=%s",
        moe_ep_backend,
        cfg.tp,
        cfg.dp,
        ep,
    )
    if _v4_profile == "block_fp8":
        server = InferenceServer(
            model_path=cfg.model,
            device=device,
            dtype=cfg.dtype,
            tensor_parallel_size=cfg.tp,
            pipeline_parallel_size=cfg.pp,
            pipeline_parallel_stage=cfg.node_rank,
            master_addr=cfg.master_addr,
            master_port=cfg.master_port,
            moe_ep_backend=moe_ep_backend,
            moe_ep_size=ep,
            cache_type="paged" if cfg.enable_paged_attn else "static",
            max_tokens=cfg.max_new_tokens,
            max_batch_size=cfg.max_batch_size,
            num_blocks=cfg.num_blocks,
            block_size=cfg.block_size,
            max_cache_len=cfg.max_cache_len,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            top_k=cfg.top_k,
            host=cfg.host,
            port=cfg.port,
            enable_graph=cfg.enable_graph,
            attn_backend=cfg.attn,
            use_mla=cfg.use_mla,
            skip_load=cfg.skip_load,
            weight_load_mode=cfg.weight_load_mode,
            ignore_eos=cfg.ignore_eos,
            kv_transfer_config=kv_transfer_config,
            enable_prefix_caching=cfg.enable_prefix_caching,
            pre_transpose=cfg.pre_transpose,
            tp_parallel_lm_head=cfg.tp_parallel_lm_head,
            tool_call_parser=cfg.tool_call_parser,
            chunked_prefill_size=cfg.chunked_prefill_size,
            enable_mixed_batching=cfg.enable_mixed_batching,
            draft_model_path=cfg.draft_model,
            num_draft_tokens=cfg.num_draft_tokens,
        )
        server.start()
    elif _v4_profile in ("channel_int8", "packed_int4"):
        server = InferenceServer(
            model_path=cfg.model,
            draft_model_path=cfg.draft_model if cfg.enable_deepseek_v4_mtp else None,
            num_draft_tokens=cfg.num_draft_tokens if cfg.enable_deepseek_v4_mtp else 4,
            enable_deepseek_v4_mtp=cfg.enable_deepseek_v4_mtp,
            nextn_branch_draft_lengths=cfg.nextn_branch_draft_lengths,
            nextn_branch_execution=cfg.nextn_branch_execution,
            device=device,
            dtype=cfg.dtype,
            tensor_parallel_size=cfg.tp,
            pipeline_parallel_size=cfg.pp,
            pipeline_parallel_stage=cfg.node_rank,
            master_addr=cfg.master_addr,
            master_port=cfg.master_port,
            moe_ep_backend=moe_ep_backend,
            moe_ep_size=ep,
            cache_type="paged" if cfg.enable_paged_attn else "static",
            max_tokens=cfg.max_new_tokens,
            max_batch_size=cfg.max_batch_size,
            num_blocks=cfg.num_blocks,
            block_size=cfg.block_size,
            max_cache_len=cfg.max_cache_len,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            top_k=cfg.top_k,
            host=cfg.host,
            port=cfg.port,
            enable_graph=cfg.enable_graph,
            attn_backend=cfg.attn,
            use_mla=cfg.use_mla,
            skip_load=cfg.skip_load,
            weight_load_mode=cfg.weight_load_mode,
            ignore_eos=cfg.ignore_eos,
            kv_transfer_config=kv_transfer_config,
            enable_prefix_caching=cfg.enable_prefix_caching,
            pre_transpose=cfg.pre_transpose,
            tp_parallel_lm_head=cfg.tp_parallel_lm_head,
            tool_call_parser=cfg.tool_call_parser,
            chunked_prefill_size=cfg.chunked_prefill_size,
            enable_mixed_batching=cfg.enable_mixed_batching,
        )
        server.start(standalone=True)
    elif _v4_profile == "dynamic_offset":
        server = InferenceServer(
            model_path=cfg.model,
            device=device,
            dtype=cfg.dtype,
            tensor_parallel_size=cfg.tp,
            pipeline_parallel_size=cfg.pp,
            pipeline_parallel_stage=cfg.node_rank,
            master_addr=cfg.master_addr,
            master_port=cfg.master_port,
            moe_ep_backend=moe_ep_backend,
            moe_ep_size=ep,
            cache_type="paged" if cfg.enable_paged_attn else "static",
            max_tokens=cfg.max_new_tokens,
            num_draft_tokens=cfg.num_draft_tokens,
            max_batch_size=cfg.max_batch_size,
            num_blocks=cfg.num_blocks,
            block_size=cfg.block_size,
            max_cache_len=cfg.max_cache_len,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            top_k=cfg.top_k,
            host=cfg.host,
            port=cfg.port,
            enable_graph=cfg.enable_graph,
            attn_backend=cfg.attn,
            use_mla=cfg.use_mla,
            skip_load=cfg.skip_load,
            weight_load_mode=cfg.weight_load_mode,
            ignore_eos=cfg.ignore_eos,
            kv_transfer_config=kv_transfer_config,
            enable_prefix_caching=cfg.enable_prefix_caching,
            pre_transpose=cfg.pre_transpose,
            tp_parallel_lm_head=cfg.tp_parallel_lm_head,
            tool_call_parser=cfg.tool_call_parser,
            chunked_prefill_size=cfg.chunked_prefill_size,
            enable_mixed_batching=cfg.enable_mixed_batching,
        )
        server.start()
    else:
        server = InferenceServer(
            model_path=cfg.model,
            device=device,
            dtype=cfg.dtype,
            tensor_parallel_size=cfg.tp,
            pipeline_parallel_size=cfg.pp,
            pipeline_parallel_stage=cfg.node_rank,
            master_addr=cfg.master_addr,
            master_port=cfg.master_port,
            moe_ep_backend=moe_ep_backend,
            moe_ep_size=ep,
            cache_type="paged" if cfg.enable_paged_attn else "static",
            max_tokens=cfg.max_new_tokens,
            max_batch_size=cfg.max_batch_size,
            num_blocks=cfg.num_blocks,
            block_size=cfg.block_size,
            max_cache_len=cfg.max_cache_len,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            top_k=cfg.top_k,
            host=cfg.host,
            port=cfg.port,
            enable_graph=cfg.enable_graph,
            attn_backend=cfg.attn,
            use_mla=cfg.use_mla,
            skip_load=cfg.skip_load,
            weight_load_mode=cfg.weight_load_mode,
            ignore_eos=cfg.ignore_eos,
            kv_transfer_config=kv_transfer_config,
            enable_prefix_caching=cfg.enable_prefix_caching,
            pre_transpose=cfg.pre_transpose,
            tp_parallel_lm_head=cfg.tp_parallel_lm_head,
            tool_call_parser=cfg.tool_call_parser,
            chunked_prefill_size=cfg.chunked_prefill_size,
            enable_mixed_batching=cfg.enable_mixed_batching,
        )
        server.start()


if __name__ == "__main__":
    main()
