"""OpenAI-compatible text server backed by the native V2 scheduler."""

import argparse
import asyncio
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from functools import cached_property

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from transformers import AutoTokenizer

from infinilm import _core as infinicore
from infinilm.cache import PagedKVCacheConfig
from infinilm.distributed import DistConfig
from infinilm.infer_engine import (
    _infer_position_id_axes,
    read_hf_config,
    read_hf_generation_config,
)
from infinilm.modeling_utils import load_model_state_dict_by_file, parse_dtype
from infinilm.v2 import _native_v2
from infinilm.v2.server.detokenizer import DecoderFactory

logger = logging.getLogger("infinilm.server.native_v2")


def resolve_max_running_requests(requested, token_capacity, model_config):
    """Size a dense scheduler's request pool, independently of graph coverage."""
    if token_capacity < 2:
        raise ValueError("V2 needs at least two usable KV tokens")
    if requested is None:
        text_config = model_config.get("text_config", model_config)
        context_len = text_config.get("max_position_embeddings")
        if not isinstance(context_len, int) or context_len <= 0:
            raise ValueError(
                "Automatic max-running-requests needs a positive "
                "max_position_embeddings; specify --max-running-requests"
            )
        requested = min(4096, max(2048, token_capacity * 512 // context_len))
    elif requested <= 0:
        raise ValueError("max-running-requests must be positive")
    return min(requested, token_capacity // 2)


class NativeModelEngine(_native_v2.NativeServingEngine):
    def __init__(self, args):
        self.hf_config = read_hf_config(args.model)
        self.hf_generation_config = read_hf_generation_config(args.model)
        position_axes = _infer_position_id_axes(self.hf_config)
        if position_axes != 1:
            raise ValueError(
                "native V2 currently supports one-dimensional position IDs"
            )
        self.hf_config["position_id_axes"] = position_axes

        device_name = "cuda" if args.device in ("nvidia", "cuda") else args.device
        device = infinicore.device(device_name, 0)
        self.supports_stochastic_sampling = _native_v2.supports_stochastic_sampling(
            device._underlying.type
        )
        distributed = DistConfig(args.tp)
        tokens = args.num_blocks * args.block_size
        self.max_running_requests = resolve_max_running_requests(
            args.max_batch_size, tokens, self.hf_config
        )
        logger.info(
            "V2 request capacity: max_running_requests=%d, requested=%s, KV tokens=%d",
            self.max_running_requests,
            args.max_batch_size if args.max_batch_size is not None else "auto",
            tokens,
        )
        cache_config = PagedKVCacheConfig(
            args.num_blocks,
            args.block_size,
            self.max_running_requests,
        )
        super().__init__(
            json.dumps(self.hf_config),
            distributed._underlying,
            device._underlying.type,
            cache_config,
            args.enable_graph,
            args.attn,
            None,
            False,
            "async",
            False,
            args.max_num_batched_tokens,
            not args.disable_prefix_caching,
            args.schedule_policy,
            args.chunked_prefill_size,
            args.cuda_graph_max_bs,
            getattr(args, "piecewise_cuda_graph_tokens", None) or [],
            getattr(args, "prefill_cuda_graph_backend", "piecewise") == "full",
        )

    @property
    def dtype(self):
        config = self.hf_config.get("text_config", self.hf_config)
        return parse_dtype(config.get("torch_dtype") or config.get("dtype"))

    @property
    def eos_token_ids(self):
        value = self.hf_generation_config.get(
            "eos_token_id", self.hf_config.get("eos_token_id", [])
        )
        if value is None:
            return []
        return [value] if isinstance(value, int) else list(value)

    def state_dict_keyname(self):
        return list(super().state_dict_keyname())

    def load_state_dict(self, state_dict, strict=None):
        super().load_params(
            {name: parameter._underlying for name, parameter in state_dict.items()},
            strict=True if strict is None else strict,
        )


class NativeServer:
    def __init__(self, args):
        self.args = args
        self.model_id = os.path.basename(os.path.normpath(args.model))
        logger.info("Initializing native V2 model engine from %s", args.model)
        self.engine = NativeModelEngine(args)
        config = self.engine.hf_config
        self.vocab_size = config.get("text_config", config)["vocab_size"]
        model_defaults = (
            self.engine.hf_generation_config
            if args.sampling_defaults == "model"
            else {}
        )
        self.sampling_defaults = {}
        for name, fallback in (("temperature", 1.0), ("top_p", 1.0), ("top_k", -1)):
            value = getattr(args, name)
            if value is None:
                value = model_defaults.get(name)
            self.sampling_defaults[name] = fallback if value is None else value
        if not self.engine.supports_stochastic_sampling:
            logger.warning(
                "No TopKTopPSamplingFromLogits provider on %s: unspecified sampling "
                "uses greedy decoding; explicit non-greedy requests are rejected.",
                args.device,
            )
        if not args.skip_load:
            started = time.perf_counter()
            load_model_state_dict_by_file(
                self.engine,
                args.model,
                dtype=self.engine.dtype,
            )
            logger.info("Loaded model weights in %.2f s", time.perf_counter() - started)
        self.tokenizer = AutoTokenizer.from_pretrained(
            args.model,
            trust_remote_code=True,
        )
        self.request_queues: dict[str, asyncio.Queue] = {}
        self.poller_task = None
        self.execution_failed = False

    @cached_property
    def decoder_factory(self):
        return DecoderFactory(self.tokenizer)

    async def poll_events(self):
        while True:
            try:
                events = await asyncio.to_thread(self.engine.poll, 256, 100)
            except Exception:
                logger.exception("Native V2 executor stopped")
                self.execution_failed = True
                for queue in self.request_queues.values():
                    queue.put_nowait(None)
                return
            for event in events:
                queue = self.request_queues.get(event["request_id"])
                if queue is not None:
                    queue.put_nowait(event)

    def tokenize(self, body):
        messages = body.get("messages")
        if messages is not None:
            token_ids = self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
            )
        else:
            prompt = body.get("prompt")
            if not isinstance(prompt, str):
                raise HTTPException(400, "messages or prompt is required")
            token_ids = self.tokenizer.encode(prompt)
        if hasattr(token_ids, "input_ids"):
            token_ids = token_ids.input_ids
        elif isinstance(token_ids, dict):
            token_ids = token_ids["input_ids"]
        if token_ids and isinstance(token_ids[0], list):
            token_ids = token_ids[0]
        return [int(token) for token in token_ids]

    @staticmethod
    def option(body, names, default):
        extra = body.get("extra_body") or {}
        for name in names if isinstance(names, tuple) else (names,):
            if body.get(name) is not None:
                return body[name]
            if extra.get(name) is not None:
                return extra[name]
        return default

    async def generate_events(self, request_id, queue, http_request):
        finished = False
        try:
            while True:
                if await http_request.is_disconnected():
                    return
                event = await queue.get()
                if event is None:
                    raise HTTPException(503, "Native V2 executor stopped")
                finished = event["finished"]
                yield event
                if finished:
                    return
        finally:
            self.request_queues.pop(request_id, None)
            if not finished and not self.execution_failed:
                self.engine.abort(request_id)

    def build_app(self):
        @asynccontextmanager
        async def lifespan(_app):
            self.engine.start()
            self.poller_task = asyncio.create_task(self.poll_events())
            logger.info(
                "Native scheduler V2 ready: model=%s, max_batch_size=%d, port=%d",
                self.model_id,
                self.engine.max_running_requests,
                self.args.port,
            )
            try:
                yield
            finally:
                self.poller_task.cancel()
                await asyncio.gather(self.poller_task, return_exceptions=True)
                self.engine.close()

        app = FastAPI(lifespan=lifespan)

        @app.get("/health")
        async def health():
            if self.execution_failed:
                raise HTTPException(503, "Native V2 executor stopped")
            return {"status": "ok", "engine": "native-v2", "stats": self.engine.stats()}

        @app.get("/v1/models")
        async def models():
            return {
                "object": "list",
                "data": [
                    {"id": self.model_id, "object": "model", "owned_by": "infinilm"}
                ],
            }

        @app.post("/v1/chat/completions")
        async def chat_completions(http_request: Request):
            if self.execution_failed:
                raise HTTPException(503, "Native V2 executor stopped")
            admitted_at = time.perf_counter()
            body = await http_request.json()
            prompt_token_ids = self.tokenize(body)
            max_tokens = self.option(
                body,
                ("max_completion_tokens", "max_tokens", "max_new_tokens"),
                self.args.max_new_tokens,
            )
            if type(max_tokens) is not int or not 0 < max_tokens <= 2**31 - 1:
                raise HTTPException(
                    400, "max_completion_tokens must be a positive int32"
                )
            ignore_eos = self.option(body, "ignore_eos", self.args.ignore_eos)
            if not isinstance(ignore_eos, bool):
                raise HTTPException(400, "ignore_eos must be a boolean")
            temperature = self.option(
                body, "temperature", self.sampling_defaults["temperature"]
            )
            top_p = self.option(body, "top_p", self.sampling_defaults["top_p"])
            top_k = self.option(body, "top_k", self.sampling_defaults["top_k"])
            if not isinstance(
                temperature, (int, float)
            ) or not 0 <= temperature < float("inf"):
                raise HTTPException(400, "temperature must be finite and nonnegative")
            if not isinstance(top_p, (int, float)) or not 0 <= top_p <= 1:
                raise HTTPException(400, "top_p must be between 0 and 1")
            if type(top_k) is not int or (top_k != -1 and top_k < 1):
                raise HTTPException(400, "top_k must be -1 or positive")
            if top_k == -1:
                top_k = self.vocab_size
            if (
                not self.engine.supports_stochastic_sampling
                and temperature
                and top_p
                and top_k != 1
            ):
                if any(
                    self.option(body, key, getattr(self.args, key)) is not None
                    for key in self.sampling_defaults
                ):
                    raise HTTPException(
                        400, "This device build has no stochastic sampling provider"
                    )
                temperature = 0.0
            stream = bool(body.get("stream", False))
            if stream:
                try:
                    decoder = self.decoder_factory.start()
                except ValueError as exc:
                    raise HTTPException(400, str(exc)) from exc
            include_usage = bool(
                (body.get("stream_options") or {}).get("include_usage", False)
            )
            request_id = "chatcmpl-" + uuid.uuid4().hex
            queue = asyncio.Queue()
            self.request_queues[request_id] = queue
            try:
                self.engine.submit(
                    request_id,
                    prompt_token_ids,
                    max_tokens,
                    self.engine.eos_token_ids,
                    ignore_eos,
                    temperature,
                    top_p,
                    top_k,
                    (time.perf_counter() - admitted_at) * 1000.0,
                    body.get("cache_salt", ""),
                )
            except Exception:
                self.request_queues.pop(request_id, None)
                raise

            async def stream_response():
                async for event in self.generate_events(
                    request_id, queue, http_request
                ):
                    token_id = int(event["token_id"])
                    delta = decoder.step(token_id) if token_id >= 0 else ""
                    if event["finished"]:
                        delta += decoder.finish()
                    elif not delta:
                        continue
                    chunk = {
                        "id": request_id,
                        "object": "chat.completion.chunk",
                        "model": self.model_id,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": delta},
                                "finish_reason": event["finish_reason"] or None,
                            }
                        ],
                    }
                    yield "data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n"
                if include_usage:
                    usage_chunk = {
                        "id": request_id,
                        "object": "chat.completion.chunk",
                        "model": self.model_id,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": len(prompt_token_ids),
                            "completion_tokens": len(decoder.ids),
                            "total_tokens": len(prompt_token_ids) + len(decoder.ids),
                        },
                    }
                    yield (
                        "data: " + json.dumps(usage_chunk, ensure_ascii=False) + "\n\n"
                    )
                yield "data: [DONE]\n\n"

            if stream:
                return StreamingResponse(
                    stream_response(), media_type="text/event-stream"
                )

            generated = []
            final_event = None
            async for event in self.generate_events(request_id, queue, http_request):
                if int(event["token_id"]) >= 0:
                    generated.append(int(event["token_id"]))
                final_event = event
            if final_event is None:
                raise HTTPException(
                    500, "native scheduler returned no completion event"
                )
            content = self.tokenizer.decode(generated, skip_special_tokens=True)
            return JSONResponse(
                {
                    "id": request_id,
                    "object": "chat.completion",
                    "model": self.model_id,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": final_event["finish_reason"],
                        }
                    ],
                    "usage": {
                        "prompt_tokens": len(prompt_token_ids),
                        "completion_tokens": len(generated),
                        "total_tokens": len(prompt_token_ids) + len(generated),
                    },
                }
            )

        return app

    def run(self):
        uvicorn.run(
            self.build_app(),
            host=self.args.host,
            port=self.args.port,
            log_level="info",
        )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="InfiniLM native V2 text server", allow_abbrev=False
    )
    parser.add_argument("--model-path", "--model", dest="model", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--tp-size", "--tensor-parallel-size", "--tp", dest="tp", type=int, default=1
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30000)
    capacity = parser.add_mutually_exclusive_group()
    capacity.add_argument(
        "--max-total-tokens", type=int, help="KV capacity, rounded down to full pages"
    )
    capacity.add_argument(
        "--num-blocks", type=int, default=128, help="V2 KV capacity in pages"
    )
    parser.add_argument(
        "--page-size", "--block-size", dest="block_size", type=int, default=256
    )
    parser.add_argument(
        "--max-running-requests",
        "--max-batch-size",
        dest="max_batch_size",
        type=int,
        help="Maximum running requests (default: auto from KV capacity and model context length)",
    )
    parser.add_argument(
        "--max-prefill-tokens",
        "--max-num-batched-tokens",
        dest="max_num_batched_tokens",
        type=int,
        default=16384,
        help="Prefill admission budget; mixed decode rows count, pure decode is uncapped by this option",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
        help="Fallback per-request output limit",
    )
    parser.add_argument(
        "--disable-radix-cache",
        "--disable-prefix-caching",
        dest="disable_prefix_caching",
        action="store_true",
    )
    parser.add_argument("--schedule-policy", choices=["fcfs", "lpm"], default="fcfs")
    parser.add_argument(
        "--chunked-prefill-size",
        type=int,
        default=8192,
        help="Per-request prefill chunk limit; -1 disables chunking (first prefill may exceed the budget)",
    )
    parser.add_argument(
        "--sampling-defaults", choices=("model", "openai"), default="model"
    )
    parser.add_argument(
        "--temperature", type=float, help="Override default request temperature"
    )
    parser.add_argument("--top-p", type=float, help="Override default request top_p")
    parser.add_argument(
        "--top-k", type=int, help="Override default request top_k (-1: all tokens)"
    )
    parser.add_argument(
        "--attention-backend",
        "--attn",
        dest="attn",
        choices=("flash-attn", "paged-attn", "default"),
        default="flash-attn",
    )
    parser.add_argument(
        "--ignore-eos",
        action="store_true",
        help="Default ignore_eos for omitted request fields",
    )
    graph = parser.add_mutually_exclusive_group()
    graph.add_argument(
        "--disable-cuda-graph", dest="enable_graph", action="store_false"
    )
    graph.add_argument("--enable-graph", dest="enable_graph", action="store_true")
    parser.set_defaults(enable_graph=False)  # V2's validated default path is eager.
    load = parser.add_mutually_exclusive_group()
    load.add_argument("--load-format", choices=("auto", "dummy"), default="auto")
    load.add_argument(
        "--skip-load", dest="load_format", action="store_const", const="dummy"
    )
    parser.add_argument("--cuda-graph-max-bs", type=int, help="Maximum decode batch size to capture (default: infer from GPU capacity and TP).")
    parser.add_argument(
        "--piecewise-cuda-graph-tokens", "--prefill-cuda-graph-tokens", type=int, nargs="*", metavar="N",
        help="Capture prefill and mixed transformer bodies by packed token count (exact for piecewise; rounded up for full). "
             "With no sizes, use the configured chunk/token budget. Requires --enable-graph.",
    )
    parser.add_argument("--prefill-cuda-graph-backend", choices=("piecewise", "full"), default="piecewise", help="Full captures attention with padded rows and tokens; piecewise keeps attention eager.")
    args = parser.parse_args(argv)
    if args.prefill_cuda_graph_backend == "full" and args.attn != "flash-attn":
        parser.error("full prefill graphs require --attention-backend flash-attn")
    if args.prefill_cuda_graph_backend == "full" and args.piecewise_cuda_graph_tokens is None:
        args.piecewise_cuda_graph_tokens = []
    if args.cuda_graph_max_bs is not None and args.cuda_graph_max_bs < 1:
        parser.error("--cuda-graph-max-bs must be positive")
    if (
        min(
            args.tp,
            args.block_size,
            args.max_num_batched_tokens,
            args.max_new_tokens,
        )
        <= 0
    ):
        parser.error(
            "parallel size, page size, request limit and token budgets must be positive"
        )
    if args.max_total_tokens is not None:
        args.num_blocks = args.max_total_tokens // args.block_size
    if args.num_blocks < 1:
        parser.error("KV capacity must contain at least one full page")
    if args.max_batch_size is not None and args.max_batch_size < 1:
        parser.error("--max-running-requests must be positive")
    if args.chunked_prefill_size < -1:
        parser.error("--chunked-prefill-size must be positive, -1, or 0 (legacy alias)")
    args.chunked_prefill_size = max(0, args.chunked_prefill_size)
    if args.piecewise_cuda_graph_tokens is not None:
        if not args.enable_graph:
            parser.error("--piecewise-cuda-graph-tokens requires --enable-graph")
        if not args.piecewise_cuda_graph_tokens:
            ceiling = min(args.chunked_prefill_size or args.max_num_batched_tokens, args.max_num_batched_tokens)
            # Keep exact piecewise behavior; full replay can round up to the next bucket.
            sizes = []
            if args.prefill_cuda_graph_backend == "full":
                size = 16
                while size < ceiling:
                    sizes.append(size)
                    size *= 4
            args.piecewise_cuda_graph_tokens = [*sizes, ceiling]
        if any(n < 2 or n > 2**31 - 1 for n in args.piecewise_cuda_graph_tokens):
            parser.error("piecewise token buckets must be between 2 and INT32_MAX")
    args.skip_load = args.load_format == "dummy"
    if args.skip_load and args.enable_graph:
        parser.error("V2 CUDA graph capture requires finalized model weights")
    return args


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    NativeServer(parse_args()).run()


if __name__ == "__main__":
    main()
