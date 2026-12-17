"""InfiniLM HTTP server with fixed-shape, greedy TP8 generation for Mars."""

import argparse
import os
import queue
import threading
import time
import traceback
from datetime import timedelta

import janus
import torch
import torch.distributed as dist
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

    def add_request(self, messages, prompt, sampling_params, request_id, request_data):
        ids = self.tokenizer.encode(prompt, add_special_tokens=False).ids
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

    @torch.inference_mode()
    def run(self):
        active = []
        waiting = []
        try:
            torch.cuda.set_device(0)
            with torch.cuda.stream(torch.cuda.Stream()):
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
                send_header(0, 0, 0)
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
        ids = torch.tensor([req.prompt_token_ids for req in batch], device="cuda")
        b, s = ids.shape
        print(f"Generating batch={b} prompt={s} limit={limit}", flush=True)
        send_header(b, s, limit)
        dist.broadcast(ids, 0)
        decoders = [DecodeStream(skip_special_tokens=True) for _ in batch]
        generated = [0] * b
        blocks = proposed = matched = 0
        for output in steps(self.runner, ids, limit, self.graph):
            rows = output.tolist()
            for i, row in enumerate(rows):
                if self.runner.mtp:
                    count = row[0]
                    if blocks and not batch[i].is_finished():
                        proposed += self.runner.mtp
                        matched += count - 1
                    row = row[1 : count + 1]
                for token in row:
                    req = batch[i]
                    if req.is_finished():
                        continue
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
                    delta = decoders[i].step(self.tokenizer, token) or ""
                    publish(
                        req,
                        TokenOutput(req.request_id, token, delta, bool(reason), reason),
                    )
            blocks += 1
            stop = all(req.is_finished() for req in batch)
            signal = torch.tensor([stop], device="cuda", dtype=torch.int32)
            dist.broadcast(signal, 0)
            if stop:
                break
        if self.runner.mtp:
            print(
                f"DSpark verification rounds={blocks - 1} matched={matched} proposed={proposed} generated={sum(generated)}",
                flush=True,
            )


def send_header(b, s, n):
    dist.broadcast(torch.tensor([b, s, n], device="cuda"), 0)


def steps(runner, ids, limit, graph):
    for _, cache in runner.layers:
        cache.short = ids.size(1) + limit <= 2048
    if runner.mtp:
        yield from runner.draft.generate(runner, ids, graph)
        return
    y = runner.prefill(ids)
    yield y
    # Each graph still consumes the previous greedy token. Amortize device
    # synchronization over several serial steps, preserving per-request EOS.
    width = 4 if graph and limit >= 128 else 1
    end = ids.size(1) + limit - 1
    for base in range(ids.size(1), end, width):
        emitted = []
        for pos in range(base, min(base + width, end)):
            y = runner.decode(y, runner.positions[pos : pos + 1], graph)
            # Graph output storage is reused by the next replay.
            emitted.append(y.clone() if width > 1 else y)
        yield torch.cat(emitted, 1) if width > 1 else y


@torch.inference_mode()
def follow(runner, graph):
    with torch.cuda.stream(torch.cuda.Stream()):
        header = torch.empty(3, dtype=torch.long, device="cuda")
        signal = torch.empty(1, dtype=torch.int32, device="cuda")
        while True:
            dist.broadcast(header, 0)
            b, s, n = header.tolist()
            if not b:
                return
            ids = torch.empty((b, s), dtype=torch.long, device="cuda")
            dist.broadcast(ids, 0)
            for _ in steps(runner, ids, n, graph):
                dist.broadcast(signal, 0)
                if signal.item():
                    break


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--port", type=int, default=18223)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--mtp", type=int, choices=range(8), default=0)
    args = parser.parse_args()
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=timedelta(hours=12))
    from .model import Runner

    try:
        with torch.inference_mode():
            runner = Runner(args.model, rank, mtp=args.mtp)
            torch.cuda.synchronize()
            dist.barrier(device_ids=[rank])
        if rank:
            follow(runner, not args.eager)
        else:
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
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
