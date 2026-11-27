"""OpenAI-compatible text server backed by the native V2 scheduler."""

import argparse
import asyncio
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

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
from infinilm.v2 import _native_v2
from infinilm.modeling_utils import load_model_state_dict_by_file, parse_dtype

logger = logging.getLogger("infinilm.server.native_v2")


class NativeModelEngine(_native_v2.NativeServingEngine):
    def __init__(self, args):
        self.hf_config = read_hf_config(args.model)
        self.hf_generation_config = read_hf_generation_config(args.model)
        position_axes = _infer_position_id_axes(self.hf_config)
        if position_axes != 1:
            raise ValueError("native V2 currently supports one-dimensional position IDs")
        self.hf_config["position_id_axes"] = position_axes

        device_name = "cuda" if args.device in ("nvidia", "cuda") else args.device
        device = infinicore.device(device_name, 0)
        distributed = DistConfig(args.tp)
        cache_config = PagedKVCacheConfig(
            args.num_blocks,
            args.block_size,
            args.max_batch_size,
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
            if name in body:
                return body[name]
            if name in extra:
                return extra[name]
        return default

    async def generate_events(self, request_id, queue, http_request):
        try:
            while True:
                if await http_request.is_disconnected():
                    self.engine.abort(request_id)
                    return
                event = await queue.get()
                if event is None:
                    raise HTTPException(503, "Native V2 executor stopped")
                yield event
                if event["finished"]:
                    return
        finally:
            self.request_queues.pop(request_id, None)

    def build_app(self):
        @asynccontextmanager
        async def lifespan(_app):
            self.engine.start()
            self.poller_task = asyncio.create_task(self.poll_events())
            logger.info(
                "Native scheduler V2 ready: model=%s, max_batch_size=%d, port=%d",
                self.model_id,
                self.args.max_batch_size,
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
                "data": [{"id": self.model_id, "object": "model", "owned_by": "infinilm"}],
            }

        @app.post("/v1/chat/completions")
        async def chat_completions(http_request: Request):
            if self.execution_failed:
                raise HTTPException(503, "Native V2 executor stopped")
            admitted_at = time.perf_counter()
            body = await http_request.json()
            prompt_token_ids = self.tokenize(body)
            max_tokens = int(
                self.option(
                    body,
                    ("max_tokens", "max_completion_tokens", "max_new_tokens"),
                    self.args.max_new_tokens,
                )
            )
            ignore_eos = bool(self.option(body, "ignore_eos", self.args.ignore_eos))
            temperature = float(self.option(body, "temperature", self.args.temperature))
            top_p = float(self.option(body, "top_p", self.args.top_p))
            top_k = int(self.option(body, "top_k", self.args.top_k))
            stream = bool(body.get("stream", False))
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
                    body.get('cache_salt', ''),
                )
            except Exception:
                self.request_queues.pop(request_id, None)
                raise

            async def stream_response():
                generated = []
                previous_text = ""
                async for event in self.generate_events(request_id, queue, http_request):
                    token_id = int(event["token_id"])
                    if token_id >= 0:
                        generated.append(token_id)
                    current_text = self.tokenizer.decode(
                        generated,
                        skip_special_tokens=True,
                    )
                    delta = (
                        current_text[len(previous_text) :]
                        if current_text.startswith(previous_text)
                        else current_text
                    )
                    previous_text = current_text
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
                            "completion_tokens": len(generated),
                            "total_tokens": len(prompt_token_ids) + len(generated),
                        },
                    }
                    yield (
                        "data: "
                        + json.dumps(usage_chunk, ensure_ascii=False)
                        + "\n\n"
                    )
                yield "data: [DONE]\n\n"

            if stream:
                return StreamingResponse(stream_response(), media_type="text/event-stream")

            generated = []
            final_event = None
            async for event in self.generate_events(request_id, queue, http_request):
                if int(event["token_id"]) >= 0:
                    generated.append(int(event["token_id"]))
                final_event = event
            if final_event is None:
                raise HTTPException(500, "native scheduler returned no completion event")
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


def parse_args():
    parser = argparse.ArgumentParser(description="InfiniLM native V2 text server")
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", default="nvidia")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--num-blocks", type=int, default=128)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--max-batch-size", type=int, default=32)
    parser.add_argument("--max-num-batched-tokens", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--disable-prefix-caching", action="store_true")
    parser.add_argument("--schedule-policy", choices=["fcfs", "lpm"], default="fcfs")
    parser.add_argument("--chunked-prefill-size", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--attn", default="flash-attn")
    parser.add_argument("--ignore-eos", action="store_true")
    parser.add_argument("--enable-graph", action="store_true")
    parser.add_argument("--skip-load", action="store_true")
    return parser.parse_args()


def main():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    NativeServer(parse_args()).run()


if __name__ == "__main__":
    main()
