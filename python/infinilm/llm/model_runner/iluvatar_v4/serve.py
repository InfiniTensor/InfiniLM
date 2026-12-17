"""Loopback fixed-shape greedy completions endpoint for TP8 benchmarking."""

import argparse
import asyncio
import os
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from aiohttp import web
from tokenizers import Tokenizer

from .model import Runner


def generate(r, ids, n):
    b, s = ids.shape
    for _, c in r.layers:
        c.short = s + n <= 2048
    if not r.mtp:
        y = r.prefill(ids)
        output = [y]
        for i in range(s, s + n - 1):
            y = r.decode(y, r.positions[i : i + 1], True, step=i)
            output.append(y.clone())
        return torch.cat(output, 1).tolist()
    pair, pos = r.start_mtp(ids)
    rows = [[t] for t in pair[:, 0].tolist()]
    accepted = attempted = 0
    while min(map(len, rows)) < n:
        chunk = []
        for _ in range(min(8, n - min(map(len, rows)))):
            pair, pos, out = r.mtp_step(pair, pos)
            chunk.append(out.clone())
        for step in torch.stack(chunk).tolist():
            for row, (count, a, z) in zip(rows, step):
                if len(row) < n:
                    attempted += 1
                    accepted += count - 1
                    row.extend((a, z)[:count])
    if not r.rank:
        print("MTP accepted", accepted, "drafted", attempted, flush=True)
    return [row[:n] for row in rows]


class Service:
    def __init__(self, runner, model):
        self.runner = runner
        self.tok = Tokenizer.from_file(str(Path(model) / "tokenizer.json"))
        self.jobs = asyncio.Queue()

    async def complete(self, request):
        body = await request.json()
        prompt = body["prompt"]
        if isinstance(prompt, str):
            prompt = self.tok.encode(prompt, add_special_tokens=False).ids
        n = body["max_tokens"]
        if (
            body.get("stream")
            or body.get("temperature", 0) != 0
            or not body.get("ignore_eos")
            or not isinstance(prompt, list)
            or not prompt
            or not all(isinstance(i, int) and 0 <= i < 129280 for i in prompt)
            or not isinstance(n, int)
            or n < 1
            or n + len(prompt) > 8192
        ):
            raise web.HTTPBadRequest(
                text="Requires greedy fixed-length prompts and ignore_eos, total <=8192"
            )
        future = asyncio.get_running_loop().create_future()
        self.jobs.put_nowait((prompt, n, future))
        result = await future
        return web.json_response(
            dict(
                choices=[
                    dict(
                        text=self.tok.decode(result, skip_special_tokens=False),
                        finish_reason="length",
                    )
                ],
                usage=dict(
                    prompt_tokens=len(prompt),
                    completion_tokens=len(result),
                    total_tokens=len(prompt) + len(result),
                ),
            )
        )

    async def process(self):
        while True:
            jobs = [await self.jobs.get()]
            await asyncio.sleep(0.080)
            while len(jobs) < 16 and not self.jobs.empty():
                jobs.append(self.jobs.get_nowait())
            groups = {}
            for p, n, f in jobs:
                groups.setdefault((len(p), n), []).append((p, f))
            for (s, n), group in groups.items():
                b = len(group)
                print("Batch", b, s, n, flush=True)
                with torch.inference_mode():
                    dist.broadcast(torch.tensor([b, s, n], device="cuda"), 0)
                    ids = torch.tensor([p for p, _ in group], device="cuda")
                    dist.broadcast(ids, 0)
                    result = generate(self.runner, ids, n)
                for row, (_, f) in zip(result, group):
                    if not f.done():
                        f.set_result(row)

    async def run(self, port):
        app = web.Application()

        async def models(request):
            return web.json_response({"data": [{"id": "ds4"}]})

        app.router.add_get("/v1/models", models)
        app.router.add_post("/v1/completions", self.complete)
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", port).start()
        print("Ready", port, flush=True)
        await self.process()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--port", type=int, default=18762)
    parser.add_argument("--mtp", type=int, choices=(0, 1), default=0)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=timedelta(hours=4))
    assert dist.get_world_size() == 8
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        runner = Runner(args.model, rank, mtp=args.mtp)
        torch.cuda.synchronize()
        dist.barrier(device_ids=[rank])
        print(
            "Rank",
            rank,
            "loaded GiB",
            torch.cuda.memory_allocated() / 2**30,
            flush=True,
        )
        if rank == 0:
            asyncio.run(Service(runner, args.model).run(args.port))
        else:
            header = torch.empty(3, device="cuda", dtype=torch.long)
            while True:
                dist.broadcast(header, 0)
                b, s, n = header.tolist()
                ids = torch.empty((b, s), device="cuda", dtype=torch.long)
                dist.broadcast(ids, 0)
                generate(runner, ids, n)


if __name__ == "__main__":
    main()
