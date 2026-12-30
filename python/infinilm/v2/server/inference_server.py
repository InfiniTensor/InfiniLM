"""OpenAI-compatible text server backed by the native V2 scheduler."""

import argparse
import asyncio
import json
import logging
import math
import os
import time
import uuid
from contextlib import asynccontextmanager
from functools import cached_property

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from jinja2.exceptions import TemplateError
from starlette.requests import ClientDisconnect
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
from infinilm.v2.server.sampling import (
    ScoreOptions,
    chat_score,
    generation_metadata,
    normalize_generate,
    token_formatter,
)
from infinilm.v2.server.serving_policy import resolve_defaults, validate_backends

logger = logging.getLogger("infinilm.server.native_v2")


class RequestStream(StreamingResponse):
    """Own submission cleanup even before the generator's first iteration."""

    def __init__(self, content, cleanup):
        super().__init__(content, media_type="text/event-stream")
        self.cleanup = cleanup

    async def __call__(self, scope, receive, send):
        sender = asyncio.create_task(self.stream_response(send))
        disconnected = asyncio.create_task(self.listen_for_disconnect(receive))
        try:
            await asyncio.wait(
                (sender, disconnected), return_when=asyncio.FIRST_COMPLETED
            )
            if sender.done():
                await sender
        finally:
            self.cleanup()
            sender.cancel()
            disconnected.cancel()
            await asyncio.gather(sender, disconnected, return_exceptions=True)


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
        return min(
            token_capacity // 2, 4096, max(2048, token_capacity * 512 // context_len)
        )
    if requested <= 0:
        raise ValueError("max-running-requests must be positive")
    return requested


class NativeModelEngine(_native_v2.NativeServingEngine):
    def __init__(self, args):
        self.hf_config = dict(
            getattr(args, "model_config", None) or read_hf_config(args.model)
        )
        self.hf_config["v2_dp_comm_strategy"] = getattr(
            args, "dp_comm_strategy", "gather"
        )
        moe_tile = getattr(args, "moe_align_block_size", None)
        if moe_tile is not None:
            if self.hf_config.get("model_type") != "qwen3_moe":
                raise ValueError("--moe-align-block-size requires Qwen3 MoE")
            self.hf_config["moe_align_block_size"] = moe_tile
        self.hf_generation_config = read_hf_generation_config(args.model)
        position_axes = _infer_position_id_axes(self.hf_config)
        hybrid = self.hf_config.get("model_type") == "qwen3_5"
        if hybrid:
            if getattr(args, "mem_fraction_static", None) is not None:
                raise ValueError(
                    "Qwen3.5 needs --max-total-tokens instead of --mem-fraction-static"
                )
            if getattr(args, "piecewise_cuda_graph_tokens", None):
                raise ValueError("Qwen3.5 supports decode graphs only")
            if not args.disable_prefix_caching:
                logger.info(
                    "Disabling radix reuse: Qwen3.5 recurrent states are request-local"
                )
        elif position_axes != 1:
            raise ValueError(
                "native V2 currently supports one-dimensional position IDs"
            )
        self.hf_config["position_id_axes"] = position_axes

        device_name = "cuda" if args.device in ("nvidia", "cuda") else args.device
        device = infinicore.device(device_name, 0)
        self.supports_logprobs = _native_v2.supports_logprobs(device._underlying.type)
        self.supports_stochastic_sampling = _native_v2.supports_stochastic_sampling(
            device._underlying.type
        )
        ep = getattr(args, "ep_size", 1)
        grouped = getattr(args, "moe_runner_backend", "auto") == "deep_gemm"
        if grouped:
            # DTK initializes the assembly search path and compute-unit count here.
            import deepgemm  # noqa: F401

        transport = getattr(args, "moe_a2a_backend", "none")
        nodes = getattr(args, "nnodes", 1)
        self._node_rank = getattr(args, "node_rank", 0)
        self._nodes = nodes
        distributed = DistConfig(
            args.tp // nodes,
            moe_ep_backend=transport
            if transport != "none"
            else ("local_allreduce" if ep > 1 else "disabled"),
            moe_ep_size=ep,
        )
        tokens = args.num_blocks * args.block_size
        self.max_running_requests = resolve_max_running_requests(
            args.max_batch_size, tokens, self.hf_config
        )
        if hybrid:
            # The shared model allocator reserves row zero for fresh requests.
            available = max(2, args.num_blocks // 4) - 1
            self.max_running_requests = min(self.max_running_requests, available)
            logger.info("Qwen3.5 recurrent cache: %d writable slots", available)
        logger.info(
            "V2 request capacity: max_running_requests=%d, requested=%s, KV tokens=%d",
            self.max_running_requests,
            args.max_batch_size if args.max_batch_size is not None else "auto",
            tokens,
        )
        fraction = getattr(args, "mem_fraction_static", None)
        cache_config = PagedKVCacheConfig(
            1 if fraction is not None else args.num_blocks,
            args.block_size,
            self.max_running_requests,
        )
        self._processes = None
        if getattr(args, "rank_executor", "thread") == "process":
            from infinilm.v2.server.rank_process import RankProcesses

            self._processes = RankProcesses(args)
        try:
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
                not (hybrid or args.disable_prefix_caching),
                args.schedule_policy,
                args.chunked_prefill_size,
                args.cuda_graph_max_bs_decode,
                getattr(args, "piecewise_cuda_graph_tokens", None) or [],
                getattr(args, "prefill_cuda_graph_backend", "piecewise") == "full",
                getattr(args, "cuda_graph_bs_decode", None) or [],
                getattr(args, "dp_size", 1) // nodes,
                grouped,
                nodes,
                self._node_rank,
                getattr(args, "master_address", ""),
                getattr(args, "bootstrap_port", 0),
                getattr(args, "step_peers", []),
                self._processes.channels if self._processes else [],
                fraction or 0.0,
                args.num_blocks,
            )
        except BaseException:
            if self._processes:
                self._processes.close()
            raise
        if fraction is not None and not self._processes:
            self.configure_kv_budget(fraction, args.num_blocks)

    def close(self):
        try:
            super().close()
        finally:
            if self._processes:
                self._processes.close()

    @property
    def dtype(self):
        config = self.hf_config.get("text_config", self.hf_config)
        return parse_dtype(config.get("torch_dtype") or config.get("dtype"))

    @property
    def eos_token_ids(self):
        value = self.hf_generation_config.get(
            "eos_token_id",
            self.hf_config.get("text_config", self.hf_config).get("eos_token_id", []),
        )
        if value is None:
            return []
        return [value] if isinstance(value, int) else list(value)

    def state_dict_keyname(self):
        return list(super().state_dict_keyname())

    def _owns_weight(self, key):
        from infinilm.v2.server.weight_ownership import owns_weight

        return owns_weight(self.hf_config, key, self._node_rank, self._nodes)

    def load_state_dict(self, state_dict, strict=None):
        if self._nodes > 1:
            # Only filter experts of other nodes. Keep strict validation of all
            # shared keys and of every expert that this node actually owns.
            state_dict = {
                key: value
                for key, value in state_dict.items()
                if self._owns_weight(key)
            }
        super().load_params(
            {name: parameter._underlying for name, parameter in state_dict.items()},
            strict=True if strict is None else strict,
        )


class NativeServer:
    def __init__(self, args):
        self.args = args
        self.model_id = os.path.basename(os.path.normpath(args.model))
        logger.info("Initializing native V2 model engine from %s", args.model)
        started = time.perf_counter()
        deepseek = (getattr(args, "model_config", None) or {}).get(
            "model_type"
        ) == "deepseek_v41"
        if deepseek:
            from infinilm.v2.server.deepseek_v41 import load_engine

            self.engine = load_engine(args)
            if (
                args.deepseek_num_layers is not None
                and args.deepseek_num_layers
                < args.model_config["text_config"]["num_hidden_layers"]
            ):
                self.model_id += f"-{args.deepseek_num_layers}L"
        else:
            self.engine = NativeModelEngine(args)
        config = self.engine.hf_config
        self.vocab_size = config.get("text_config", config)["vocab_size"]
        self.context_limit = getattr(args, "context_length", None) or config.get(
            "text_config", config
        ).get("max_position_embeddings")
        self.kv_capacity = args.num_blocks * args.block_size
        running = self.engine.max_running_requests
        self.max_outstanding = running + (
            running if args.max_queued_requests is None else args.max_queued_requests
        )
        self.reading_requests = 0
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
                "No stochastic sampling provider on %s: unspecified sampling "
                "uses greedy decoding; explicit non-greedy requests are rejected.",
                args.device,
            )
        if not args.skip_load:
            if not deepseek and not self.engine._processes:
                started = time.perf_counter()
                load_model_state_dict_by_file(
                    self.engine, args.model, dtype=self.engine.dtype
                )
            logger.info("Loaded model weights in %.2f s", time.perf_counter() - started)
            if not deepseek and getattr(args, "mem_fraction_static", None) is not None:
                self.kv_capacity = self.engine.kv_pages() * args.block_size
                if (
                    getattr(args, "context_length", None) is not None
                    and args.context_length > self.kv_capacity
                ):
                    raise ValueError(
                        f"--context-length exceeds the effective KV capacity "
                        f"({self.kv_capacity} tokens after loading weights)"
                    )
                logger.info(
                    "V2 effective KV capacity: %d tokens (requested ceiling %d)",
                    self.kv_capacity,
                    args.num_blocks * args.block_size,
                )
        self.tokenizer = AutoTokenizer.from_pretrained(
            args.model,
            trust_remote_code=True,
        )
        self.eos_token_ids = list(self.engine.eos_token_ids)
        if config.get("model_type") == "qwen3_5":
            # Some checkpoints only declare endoftext, not the chat turn delimiter.
            turn_end = self.tokenizer.eos_token_id
            if turn_end is not None and turn_end not in self.eos_token_ids:
                self.eos_token_ids.append(turn_end)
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
                    if queue.full():
                        queue.get_nowait()
                    queue.put_nowait(None)
                return
            if (
                not events
                and getattr(self.args, "nnodes", 1) > 1
                and self.engine.cluster_stopped
            ):
                for request_id in list(self.request_queues):
                    self.interrupt(request_id, 503, "DP cluster stopping")
                return
            for event in events:
                queue = self.request_queues.get(event["request_id"])
                if queue is not None:
                    if queue.full():
                        self.interrupt(
                            event["request_id"], 503, "Response consumer fell behind"
                        )
                    else:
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

    async def generate_events(self, request_id, queue):
        finished = False
        try:
            while True:
                event = await queue.get()
                if isinstance(event, HTTPException):
                    raise event
                if event is None:
                    raise HTTPException(503, "Native V2 executor stopped")
                finished = event["finished"]
                yield event
                if finished:
                    return
        finally:
            self.release_request(request_id, abort=not finished)

    def release_request(self, request_id, *, abort=True):
        if (
            self.request_queues.pop(request_id, None) is not None
            and abort
            and not self.execution_failed
        ):
            self.engine.abort(request_id)

    def interrupt(self, request_id, status, reason):
        queue = self.request_queues.get(request_id)
        if queue is not None:
            self.release_request(request_id)
            while not queue.empty():
                queue.get_nowait()
            queue.put_nowait(HTTPException(status, reason))

    async def read_body(self, request):
        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > self.args.max_request_bytes:
                raise HTTPException(413, "Request body exceeds --max-request-bytes")
            data.extend(chunk)
        try:
            body = json.loads(data)
        except (ValueError, RecursionError) as exc:
            raise HTTPException(400, "Invalid JSON request body") from exc
        if not isinstance(body, dict):
            raise HTTPException(400, "Expected a JSON object")
        for key in ("extra_body", "stream_options"):
            if body.get(key) is not None and not isinstance(body[key], dict):
                raise HTTPException(400, f"{key} must be an object")
        return body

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

        @app.post("/generate")
        @app.post("/v1/chat/completions")
        async def chat_completions(http_request: Request):
            if self.execution_failed:
                raise HTTPException(503, "Native V2 executor stopped")
            admitted_at = time.perf_counter()
            if self.reading_requests + len(self.request_queues) >= self.max_outstanding:
                raise HTTPException(429, "Request capacity reached; retry later")
            deadline = self.args.request_timeout
            self.reading_requests += 1
            try:
                body = await asyncio.wait_for(self.read_body(http_request), deadline)
            except ClientDisconnect:
                raise HTTPException(499, "Client disconnected") from None
            except asyncio.TimeoutError:
                raise HTTPException(504, "Request deadline exceeded") from None
            finally:
                self.reading_requests -= 1
            native = http_request.url.path.endswith("/generate")
            input_ids = None
            if native:
                body, input_ids = normalize_generate(body)
                if input_ids is not None and any(
                    not 0 <= i < self.vocab_size for i in input_ids
                ):
                    raise HTTPException(400, "Invalid input token ID")
            if body.get("messages") is not None and (
                not isinstance(body["messages"], list)
                or not body["messages"]
                or not all(isinstance(message, dict) for message in body["messages"])
            ):
                raise HTTPException(400, "messages must be a nonempty list of objects")
            try:
                prompt_token_ids = (
                    input_ids if input_ids is not None else self.tokenize(body)
                )
            except (TemplateError, ValueError, TypeError, IndexError, KeyError) as exc:
                raise HTTPException(400, "Cannot tokenize request") from exc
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
            total = len(prompt_token_ids) + max_tokens
            if not prompt_token_ids:
                raise HTTPException(400, "Prompt must contain at least one token")
            if self.context_limit and total > self.context_limit:
                raise HTTPException(
                    400,
                    f"Requested sequence exceeds model context ({self.context_limit} tokens)",
                )
            # The last sampled token is returned, not forwarded into the KV cache.
            if total - 1 > self.kv_capacity:
                raise HTTPException(
                    400, f"Request needs more than {self.kv_capacity} KV token slots"
                )
            if not isinstance(ignore_eos, bool):
                raise HTTPException(400, "ignore_eos must be a boolean")
            temperature = self.option(
                body, "temperature", self.sampling_defaults["temperature"]
            )
            top_p = self.option(body, "top_p", self.sampling_defaults["top_p"])
            top_k = self.option(body, "top_k", self.sampling_defaults["top_k"])
            if (
                type(temperature) not in (int, float)
                or not 0 <= temperature <= 3.4028234e38
            ):
                raise HTTPException(400, "temperature must be finite and nonnegative")
            if type(top_p) not in (int, float) or not 0 <= top_p <= 1:
                raise HTTPException(400, "top_p must be between 0 and 1")
            if type(top_k) is not int or (top_k != -1 and not 1 <= top_k <= 2**31 - 1):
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
            options = ScoreOptions.parse(
                body,
                self.option,
                self.vocab_size,
                top_k,
                getattr(self.engine, "supports_logprobs", False),
            )
            format_token = token_formatter(self.tokenizer) if options.enabled else None
            stream = body.get("stream", False)
            if not isinstance(stream, bool) or not isinstance(
                body.get("cache_salt", ""), str
            ):
                raise HTTPException(
                    400, "stream must be boolean and cache_salt must be a string"
                )
            if stream:
                try:
                    decoder = self.decoder_factory.start()
                except ValueError as exc:
                    raise HTTPException(400, str(exc)) from exc
            include_usage = bool(
                (body.get("stream_options") or {}).get("include_usage", False)
            )
            request_id = "chatcmpl-" + uuid.uuid4().hex
            queue = asyncio.Queue(maxsize=self.args.max_buffered_events)
            if deadline is not None:
                remaining = deadline - (time.perf_counter() - admitted_at)
                if remaining <= 0:
                    raise HTTPException(504, "Request deadline exceeded")
            self.request_queues[request_id] = queue
            try:
                self.engine.submit(
                    request_id,
                    prompt_token_ids,
                    max_tokens,
                    self.eos_token_ids,
                    ignore_eos,
                    temperature,
                    top_p,
                    top_k,
                    (time.perf_counter() - admitted_at) * 1000.0,
                    body.get("cache_salt", ""),
                    options.seed,
                    options.native_top,
                    options.mask,
                )
            except ValueError as exc:
                self.request_queues.pop(request_id, None)
                raise HTTPException(400, str(exc)) from exc
            except Exception:
                self.request_queues.pop(request_id, None)
                raise

            timer = (
                asyncio.get_running_loop().call_later(
                    remaining,
                    self.interrupt,
                    request_id,
                    504,
                    "Request deadline exceeded",
                )
                if deadline is not None
                else None
            )

            def cleanup():
                if timer is not None:
                    timer.cancel()
                self.release_request(request_id)

            async def stream_response():
                async for event in self.generate_events(request_id, queue):
                    token_id = int(event["token_id"])
                    delta = decoder.step(token_id) if token_id >= 0 else ""
                    if event["finished"]:
                        delta += decoder.finish()
                    elif not delta and not options.enabled:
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
                    if options.enabled and token_id >= 0:
                        chunk["choices"][0]["logprobs"] = {
                            "content": [chat_score(event, options, format_token)]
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

                async def sse():
                    try:
                        async for chunk in stream_response():
                            yield chunk
                    except HTTPException as exc:
                        # SSE headers may already be on the wire.
                        yield (
                            "data: "
                            + json.dumps(
                                {
                                    "error": {
                                        "code": exc.status_code,
                                        "message": exc.detail,
                                    }
                                }
                            )
                            + "\n\n"
                        )
                        yield "data: [DONE]\n\n"

                return RequestStream(sse(), cleanup)

            async def watch_disconnect():
                # The body has been consumed. No other non-streaming reader uses receive.
                while (await http_request.receive())["type"] != "http.disconnect":
                    pass
                self.interrupt(request_id, 499, "Client disconnected")

            generated = []
            scored = []
            final_event = None
            watcher = asyncio.create_task(watch_disconnect())
            try:
                async for event in self.generate_events(request_id, queue):
                    if int(event["token_id"]) >= 0:
                        generated.append(int(event["token_id"]))
                        if options.native_top >= 0:
                            scored.append(event)
                    final_event = event
            finally:
                watcher.cancel()
                cleanup()
                await asyncio.gather(watcher, return_exceptions=True)
            if final_event is None:
                raise HTTPException(
                    500, "native scheduler returned no completion event"
                )
            content = self.tokenizer.decode(generated, skip_special_tokens=True)
            fields = {}
            if options.meta:
                reason = final_event["finish_reason"]
                stop = (
                    {"type": "length", "length": len(generated)}
                    if reason == "length"
                    else {
                        "type": reason,
                        "matched": generated[-1] if generated else None,
                    }
                )
                meta = {
                    "id": request_id,
                    "finish_reason": stop,
                    "prompt_tokens": len(prompt_token_ids),
                    "completion_tokens": len(generated),
                }
                meta.update(generation_metadata(scored, options, format_token, native))
                if native:
                    return JSONResponse(
                        {"text": content, "output_ids": generated, "meta_info": meta}
                    )
                fields["meta_info"] = meta
            if options.enabled:
                fields["logprobs"] = {
                    "content": [chat_score(e, options, format_token) for e in scored]
                }
            if options.prompt_ids:
                fields["prompt_token_ids"] = prompt_token_ids
            if options.token_ids:
                fields["response_token_ids"] = generated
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
                            **fields,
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
    parser.add_argument(
        "--context-length",
        type=int,
        help="Maximum tokens per request including the prompt and reserved output",
    )
    parser.add_argument(
        "--deepseek-num-layers",
        type=int,
        help="Development only: serve the first N DeepSeek V4.1 text layers and original output head",
    )
    parser.add_argument(
        "--engram-config",
        type=json.loads,
        help='DeepSeek V4.1 Engram placement: {"placement":"cpu"} for mapped host shards, default gpu',
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--rank-executor",
        choices=("thread", "process"),
        default="thread",
        help="One thread or one process per device (process mode: Linux, dense TP or collective EP)",
    )
    parser.add_argument(
        "--tp-size", "--tensor-parallel-size", "--tp", dest="tp", type=int, default=1
    )
    parser.add_argument(
        "--watchdog-timeout",
        type=float,
        default=None,
        help="Multi-node EP only: terminate an unresponsive forward step after this many seconds (default 300).",
    )
    parser.add_argument("--nnodes", type=int, default=1)
    parser.add_argument("--node-rank", type=int, default=0)
    parser.add_argument(
        "--dist-init-addr",
        help="Coordinator IPv4 address:port; next port reserved for InfiniCCL",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument(
        "--max-queued-requests",
        type=int,
        help="Additional HTTP admission slots (default: resolved running slots)",
    )
    parser.add_argument(
        "--max-request-bytes",
        type=int,
        default=8 * 1024 * 1024,
        help="Maximum JSON body size in bytes",
    )
    parser.add_argument(
        "--max-buffered-events",
        type=int,
        default=1024,
        help="Pending output events per HTTP client before aborting a lagging consumer",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        help="End-to-end request deadline in seconds (default: disabled)",
    )
    capacity = parser.add_mutually_exclusive_group()
    capacity.add_argument(
        "--max-total-tokens", type=int, help="KV capacity, rounded down to full pages"
    )
    capacity.add_argument("--num-blocks", type=int, help="V2 KV capacity in pages")
    parser.add_argument(
        "--mem-fraction-static",
        type=float,
        help="Cap KV by minimum post-load free memory across ranks, reserving "
        "(1 - fraction) of pre-load free memory for dynamic allocations",
    )
    parser.add_argument(
        "--page-size",
        "--block-size",
        dest="block_size",
        type=int,
        help="KV tokens per page (Hygon paged decode requires 64; default elsewhere: 256)",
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
    )
    parser.add_argument(
        "--ignore-eos",
        action="store_true",
        help="Default ignore_eos for omitted request fields",
    )
    parser.add_argument(
        "--moe-align-block-size",
        type=int,
        choices=(16, 32, 64),
        help="Qwen3 MoE routing tile (default: tuned profile, model setting or 16).",
    )
    graph = parser.add_mutually_exclusive_group()
    graph.add_argument("--cuda-graph-backend-decode", choices=("full", "disabled"))
    graph.add_argument(
        "--disable-cuda-graph",
        "--disable-decode-cuda-graph",
        dest="enable_graph",
        action="store_false",
    )
    graph.add_argument("--enable-graph", dest="enable_graph", action="store_true")
    parser.set_defaults(enable_graph=None)
    load = parser.add_mutually_exclusive_group()
    load.add_argument("--load-format", choices=("auto", "dummy"), default="auto")
    load.add_argument(
        "--skip-load", dest="load_format", action="store_const", const="dummy"
    )
    parser.add_argument(
        "--cuda-graph-max-bs-decode",
        type=int,
        help="Maximum decode batch size to capture (default: infer from GPU capacity and TP).",
    )
    parser.add_argument(
        "--cuda-graph-bs-decode",
        type=int,
        nargs="+",
        metavar="N",
        help="Capture these decode batch sizes. Multi-node EP may pad smaller groups to a shared captured size; otherwise unlisted sizes run eager. Requires --cuda-graph-backend-decode full.",
    )
    parser.add_argument(
        "--piecewise-cuda-graph-tokens",
        "--prefill-cuda-graph-tokens",
        type=int,
        nargs="*",
        metavar="N",
        help="Capture prefill and mixed transformer bodies by packed token count (exact for piecewise; rounded up for full). "
        "With no sizes, use the configured chunk/token budget. Requires --cuda-graph-backend-decode full.",
    )
    prefill_graph = parser.add_mutually_exclusive_group()
    prefill_graph.add_argument(
        "--cuda-graph-backend-prefill",
        "--prefill-cuda-graph-backend",
        dest="prefill_cuda_graph_backend",
        choices=("piecewise", "full", "disabled"),
        default="piecewise",
        help="Full captures attention with padded rows and tokens; piecewise keeps attention eager.",
    )
    prefill_graph.add_argument(
        "--disable-prefill-cuda-graph",
        dest="prefill_cuda_graph_backend",
        action="store_const",
        const="disabled",
    )
    dp = parser.add_mutually_exclusive_group()
    dp.add_argument(
        "--attn-dp-size",
        "--attention-data-parallel-size",
        type=int,
        help="Attention groups within the TP world.",
    )
    dp.add_argument(
        "--dp-size",
        "--dp",
        type=int,
        default=1,
        help="Legacy attention DP size; requires --enable-dp-attention.",
    )
    parser.add_argument(
        "--expert-parallel-size",
        "--ep-size",
        "--ep",
        dest="ep_size",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--dp-comm-strategy",
        choices=["gather", "sum-len"],
        help="Dense attention-to-MoE exchange: local TP reduction plus gather, or one global packed reduction.",
    )
    parser.add_argument(
        "--moe-a2a-backend",
        choices=["none", "sparse", "sparse-prefill"],
        default="none",
    )
    parser.add_argument(
        "--moe-runner-backend",
        choices=["auto", "native", "deep_gemm"],
        default="auto",
        type=lambda name: "deep_gemm" if name == "deepgemm" else name,
        help="auto preserves the native runner; deep_gemm selects Hygon BF16 grouped experts for sparse exchanges.",
    )
    parser.add_argument("--enable-dp-attention", action="store_true")
    args = parser.parse_args(argv)
    if args.rank_executor == "process" and args.moe_a2a_backend != "none":
        parser.error("--rank-executor process does not support sparse EP dispatch")
    if args.attn_dp_size is not None:
        if args.enable_dp_attention and args.attn_dp_size == 1:
            parser.error("--enable-dp-attention requires more than one attention group")
        args.dp_size = args.attn_dp_size
        args.enable_dp_attention = args.attn_dp_size > 1
    if args.cuda_graph_backend_decode is not None:
        args.enable_graph = args.cuda_graph_backend_decode == "full"
    # Resolve before graph sizing, page rounding and the cross-node handshake.
    args.model_config = (
        read_hf_config(args.model)
        if os.path.isfile(os.path.join(args.model, "config.json"))
        else {}
    )
    if (
        args.deepseek_num_layers is not None
        and args.model_config.get("model_type") != "deepseek_v41"
    ):
        parser.error("--deepseek-num-layers requires a DeepSeek V4.1 checkpoint")
    if args.engram_config is not None:
        cfg = args.engram_config
        if args.model_config.get("model_type") != "deepseek_v41":
            parser.error("--engram-config requires a DeepSeek V4.1 checkpoint")
        if (
            not isinstance(cfg, dict)
            or cfg.keys() - {"placement", "replication", "lookup"}
            or cfg.get("placement", "gpu") not in ("gpu", "cpu")
            or cfg.get("replication", "none") != "none"
            or cfg.get("lookup", "auto") not in ("auto", "all_reduce")
        ):
            parser.error(
                "--engram-config requires cpu/gpu placement, no replication and all_reduce lookup"
            )
    args.explicit_kv = args.num_blocks is not None or args.max_total_tokens is not None
    args.explicit_context = args.context_length is not None
    resolve_defaults(args, args.model_config)
    try:
        validate_backends(args)
    except ValueError as error:
        parser.error(str(error))
    if (
        args.prefill_cuda_graph_backend == "disabled"
        and args.piecewise_cuda_graph_tokens is not None
    ):
        parser.error("disabled prefill graphs cannot have token buckets")
    if args.dp_size < 1 or args.ep_size < 1 or args.tp < 1 or args.tp % args.dp_size:
        parser.error(
            "DP must divide the TP world size; all parallel sizes must be positive"
        )
    if (args.dp_size > 1) != args.enable_dp_attention:
        parser.error("DP > 1 requires --enable-dp-attention and vice versa")
    if args.dp_size > 1 or args.ep_size > 1:
        if args.ep_size != args.tp:
            parser.error("V2 expert parallelism requires --ep-size equal to --tp-size")
    if not 0 <= args.node_rank < args.nnodes or args.dp_size % args.nnodes:
        parser.error(
            "each node must contain whole attention groups and have a valid --node-rank"
        )
    if args.watchdog_timeout is not None and (
        args.nnodes == 1
        or not math.isfinite(args.watchdog_timeout)
        or args.watchdog_timeout <= 0
    ):
        parser.error(
            "--watchdog-timeout requires multi-node EP and a finite positive timeout"
        )
    if args.nnodes > 1:
        from infinilm.v2.server.dp_coordinator import parse_address

        try:
            args.master_address, port = parse_address(args.dist_init_addr)
        except ValueError as error:
            parser.error(str(error))
        args.bootstrap_port = port + 1
        if args.port in (port, port + 1):
            parser.error("the HTTP port conflicts with a distributed port")
    if args.max_queued_requests is not None and args.max_queued_requests < 0:
        parser.error("--max-queued-requests must be nonnegative")
    if min(args.max_request_bytes, args.max_buffered_events) < 1:
        parser.error("body and response buffer limits must be positive")
    if args.request_timeout is not None and not (
        math.isfinite(args.request_timeout) and args.request_timeout > 0
    ):
        parser.error("--request-timeout must be finite and positive")
    if (
        args.prefill_cuda_graph_backend == "full"
        and args.piecewise_cuda_graph_tokens is None
    ):
        args.piecewise_cuda_graph_tokens = []
    limit = args.cuda_graph_max_bs_decode
    if limit is not None and not 1 <= limit <= 2**31 - 1:
        parser.error("--cuda-graph-max-bs-decode must be a positive int32")
    if args.cuda_graph_bs_decode is not None:
        if not args.enable_graph:
            parser.error(
                "--cuda-graph-bs-decode requires --cuda-graph-backend-decode full"
            )
        if "INFINILM_V2_GRAPH_SHAPES" in os.environ:
            parser.error(
                "--cuda-graph-bs-decode conflicts with INFINILM_V2_GRAPH_SHAPES"
            )
        sizes = sorted(set(args.cuda_graph_bs_decode))
        if sizes[0] < 1 or sizes[-1] > 2**31 - 1:
            parser.error("--cuda-graph-bs-decode sizes must be positive int32 values")
        if limit is not None and sizes[-1] > limit:
            parser.error("--cuda-graph-bs-decode exceeds --cuda-graph-max-bs-decode")
        if args.max_batch_size is not None and sizes[-1] > args.max_batch_size:
            parser.error("--cuda-graph-bs-decode exceeds --max-running-requests")
        args.cuda_graph_bs_decode = sizes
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
    text_config = args.model_config.get("text_config", args.model_config)
    model_limit = text_config.get("max_position_embeddings")
    if args.context_length is not None:
        if args.context_length < 2 or (
            model_limit and args.context_length > model_limit
        ):
            parser.error(
                "--context-length must be at least 2 and within the model limit"
            )
        if args.context_length > args.num_blocks * args.block_size:
            parser.error("--context-length exceeds the usable KV token capacity")
    elif args.model_config.get("model_type") == "deepseek_v41" and model_limit:
        args.context_length = min(model_limit, args.num_blocks * args.block_size)
    if args.max_batch_size is not None and args.max_batch_size < 1:
        parser.error("--max-running-requests must be positive")
    if args.chunked_prefill_size < -1:
        parser.error("--chunked-prefill-size must be positive, -1, or 0 (legacy alias)")
    args.chunked_prefill_size = max(0, args.chunked_prefill_size)
    if args.piecewise_cuda_graph_tokens is not None:
        if not args.enable_graph:
            parser.error(
                "--piecewise-cuda-graph-tokens requires --cuda-graph-backend-decode full"
            )
        if not args.piecewise_cuda_graph_tokens:
            ceiling = min(
                args.chunked_prefill_size or args.max_num_batched_tokens,
                args.max_num_batched_tokens,
            )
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
    if args.mem_fraction_static is not None:
        if not 0 < args.mem_fraction_static < 1:
            parser.error("--mem-fraction-static must be between 0 and 1 (exclusive)")
        if args.skip_load:
            parser.error("--mem-fraction-static requires real weights")
    if args.skip_load and args.enable_graph:
        parser.error("V2 CUDA graph capture requires finalized model weights")
    return args


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    args = parse_args()
    if args.nnodes == 1:
        NativeServer(args).run()
    else:
        from infinilm.v2.server.dp_coordinator import run_cluster

        run_cluster(args, NativeServer)


if __name__ == "__main__":
    main()
