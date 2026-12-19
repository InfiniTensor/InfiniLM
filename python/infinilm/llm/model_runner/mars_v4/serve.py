"""InfiniLM HTTP server with fixed-shape, greedy TP8 generation for Mars."""

import argparse
import os
import queue
import threading
import time
import traceback

import janus
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

from infinilm.llm import AsyncLLMEngine, FinishReason
from infinilm.llm.request import InferenceRequest, TokenOutput
from infinilm.server.inference_server import InferenceServer


def publish(req, output):
    try:
        req.output_queue.sync_q.put(output)
    except janus.SyncQueueShutDown:
        req.mark_canceled()


class BatchEngine:
    is_healthy = AsyncLLMEngine.is_healthy

    def __init__(self, runner, **kwargs):
        self.runner = runner
        self.tokenizer = Tokenizer.from_file(
            os.path.join(kwargs["model_path"], "tokenizer.json")
        )
        self.pending = queue.Queue()
        self.graph = kwargs["enable_graph"]
        self._healthy = True
        self._running = False
        self.worker = threading.Thread(target=self.run, daemon=True)

    def start(self):
        self._running = True
        self.worker.start()

    def stop(self):
        self._running = False
        self.pending.put(None)
        self.worker.join()

    def add_request(
        self, messages, prompt, sampling_params, request_id, request_data,
        prompt_token_ids=None,
    ):
        ids = (
            prompt_token_ids
            if prompt_token_ids is not None
            else self.tokenizer.encode(prompt, add_special_tokens=False).ids
        )
        if not ids or len(ids) + sampling_params.max_tokens > 8192:
            raise ValueError("Require a nonempty prompt and at most 8192 total tokens")
        if sampling_params.temperature != 0 and sampling_params.top_k != 1:
            raise ValueError("Mars V4 Flash supports greedy sampling only")
        if sampling_params.stop:
            raise ValueError("Custom stop strings are not supported")
        if not self._healthy:
            raise RuntimeError("Mars worker unavailable")
        req = InferenceRequest(
            request_id,
            prompt,
            ids,
            sampling_params=sampling_params,
            eos_token_ids=[1],
            request_data=request_data,
        )
        self.pending.put(req)
        return req

    def add_chat_request(
        self, messages, add_generation_prompt, chat_template_kwargs, **kwargs
    ):
        if kwargs["request_data"].get("tools"):
            raise ValueError("Tools are not supported")
        prompt = "<｜begin▁of▁sentence｜>"
        for msg in messages:
            content = msg["content"]
            if not isinstance(content, str) or msg["role"] not in (
                "system",
                "user",
                "assistant",
            ):
                raise ValueError("Only text chat is supported")
            if msg["role"] == "user":
                prompt += "<｜User｜>" + content
            elif msg["role"] == "assistant":
                prompt += "<｜Assistant｜></think>" + content + "<｜end▁of▁sentence｜>"
            else:
                prompt += content
        if add_generation_prompt:
            prompt += "<｜Assistant｜>" + (
                "<think>"
                if chat_template_kwargs.get("enable_thinking", False)
                else "</think>"
            )
        return self.add_request(messages, prompt, **kwargs)

    def add_aborted_req(self, req, reason):
        req.finish_reason = reason
        req.abort()

    async def prompt_logprobs(self, prompt):
        raise ValueError("Prompt logprobs are not supported")

    def run(self):
        active = []
        waiting = []
        try:
            while self._running:
                if not waiting:
                    req = self.pending.get()
                    if req is None:
                        break
                    waiting.append(req)
                    deadline = time.monotonic() + 0.35
                    while len(waiting) < 16 and time.monotonic() < deadline:
                        try:
                            item = self.pending.get(timeout=0.035)
                        except queue.Empty:
                            break
                        if item is None:
                            break
                        waiting.append(item)
                while not self.pending.empty():
                    item = self.pending.get_nowait()
                    if item is not None:
                        waiting.append(item)
                active = []
                remaining = []
                shape = waiting[0].get_prompt_length()
                for req in waiting:
                    if len(active) < 16 and req.get_prompt_length() == shape:
                        active.append(req)
                    else:
                        remaining.append(req)
                waiting = remaining
                self.generate(active)
        except Exception:
            self._running = False
            self._healthy = False
            traceback.print_exc()
            for req in active + waiting:
                if not req.is_finished():
                    req.mark_failed()
                    publish(
                        req,
                        TokenOutput(req.request_id, -1, "", True, FinishReason.ERROR),
                    )

    async def stream_request(self, request, **kwargs):
        async for token in AsyncLLMEngine.stream_request(self, request, **kwargs):
            if token.finish_reason == FinishReason.ERROR:
                raise RuntimeError("Mars inference failed")
            yield token

    def generate(self, batch):
        limit = max(req.get_max_tokens() for req in batch)
        ids = [list(req.prompt_token_ids) for req in batch]
        b, s = len(ids), len(ids[0])
        print(f"Generating batch={b} prompt={s} limit={limit}", flush=True)
        decoders = [DecodeStream(skip_special_tokens=True) for _ in batch]
        generated = [0] * b
        blocks = proposed = matched = 0
        for rows in self.runner.steps(ids, limit, self.graph, batch, generated):
            for i, row in rows:
                if self.runner.mtp:
                    count = row[0]
                    if blocks and not batch[i].is_finished():
                        proposed += self.runner.mtp
                        matched += count - 1
                    row = row[1 : count + 1]
                req = batch[i]
                if req.is_finished():
                    continue
                buffered = not self.runner.mtp and not (req.request_data or {}).get(
                    "stream", False
                )
                for token in row:
                    if req.is_finished():
                        break
                    reason = None
                    if req.is_aborted():
                        reason = req.finish_reason or FinishReason.CANCELED
                    else:
                        req.append_generated_token_id(token)
                        generated[i] += 1
                        if token == 1 and not req.sampling_params.ignore_eos:
                            reason = FinishReason.EOS_TOKEN
                        elif generated[i] >= req.get_max_tokens():
                            reason = FinishReason.LENGTH
                    if reason:
                        req.mark_finished(reason)
                    if buffered:
                        if reason:
                            break
                        continue
                    delta = decoders[i].step(self.tokenizer, token) or ""
                    publish(
                        req,
                        TokenOutput(req.request_id, token, delta, bool(reason), reason),
                    )
                if buffered:
                    # Keep cancellation and timeout checks at each worker return.
                    # Non-streaming HTTP needs one complete decode, including
                    # multibyte characters spanning several token boundaries.
                    text = (
                        self.tokenizer.decode(
                            list(req.generated_token_ids), skip_special_tokens=True
                        )
                        if reason
                        else ""
                    )
                    publish(
                        req,
                        TokenOutput(req.request_id, token, text, bool(reason), reason),
                    )
            blocks += 1
            stop = all(req.is_finished() for req in batch)
            if stop:
                break
        if self.runner.mtp:
            print(
                f"DSpark verification rounds={blocks - 1} matched={matched} proposed={proposed} generated={sum(generated)}",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--port", type=int, default=18223)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--mtp", type=int, choices=range(5), default=0)
    args = parser.parse_args()
    from .native import NativeRunner

    runner = NativeRunner(args.model, mtp=args.mtp)
    server = InferenceServer(
        args.model,
        device="mars",
        tensor_parallel_size=8,
        host="127.0.0.1",
        port=args.port,
        max_cache_len=8192,
        max_tokens=512,
        temperature=0,
        enable_graph=not args.eager,
        enable_prefix_caching=False,
    )
    server.engine_factory = lambda **kw: BatchEngine(runner, **kw)
    server.model_id = "dsv4"
    server.start()


if __name__ == "__main__":
    main()
