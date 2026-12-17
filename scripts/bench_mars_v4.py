import asyncio
import json
import os
import random
import sys
import time

import aiohttp
from tokenizers import Tokenizer

tok = Tokenizer.from_file(
    os.environ.get("M", "/models/metax-tech/DeepSeek-V4-Flash-0731-W8A8")
    + "/tokenizer.json"
)


async def main():
    async with aiohttp.ClientSession(
        connector=aiohttp.TCPConnector(keepalive_timeout=2.0),
        timeout=aiohttp.ClientTimeout(total=3600)
    ) as client:
        url = "http://127.0.0.1:" + sys.argv[1]
        for _ in range(900):
            try:
                async with client.get(url + "/health") as r:
                    if r.status == 200:
                        break
            except aiohttp.ClientError:
                pass
            await asyncio.sleep(2)
        else:
            raise TimeoutError()

        async def request(prompt, n):
            t = time.perf_counter()
            async with client.post(
                url + "/v1/completions",
                json=dict(
                    model="dsv4",
                    prompt=prompt,
                    max_tokens=n,
                    temperature=0,
                    ignore_eos=True,
                    stream=False,
                ),
            ) as r:
                d = await r.json()
                if r.status != 200:
                    raise ValueError(d)
                u = d["usage"]
                assert (
                    u["prompt_tokens"]
                    == len(tok.encode(prompt, add_special_tokens=False).ids)
                    and u["completion_tokens"] == n
                ), u
                return time.perf_counter() - t, d["choices"][0]["text"]

        for p in ["The capital of France is", "中国的首都是", "1+1="]:
            print(json.dumps(await request(p, 16), ensure_ascii=False), flush=True)
        for b, n in [(16, 128), (4, 1024), (16, 1024), (4, 4096), (16, 4096)]:
            if os.getenv("CASES") and f"{b}x{n}" not in os.environ["CASES"].split(","):
                continue
            rng = random.Random(b * 10000 + n)
            prompts = [
                "".join(
                    " "
                    + rng.choice(
                        "red green blue white black yellow cat dog water fire sun tree day man bird".split()
                    )
                    for _ in range(n)
                )
                for i in range(b)
            ]
            assert all(
                len(tok.encode(p, add_special_tokens=False).ids) == n for p in prompts
            )
            if os.getenv("WARMUP"):
                await asyncio.gather(*(request(p, 3) for p in prompts))
            t = time.perf_counter()
            results = await asyncio.gather(*(request(p, n) for p in prompts))
            elapsed = time.perf_counter() - t
            print(
                json.dumps(
                    dict(
                        batch=b,
                        length=n,
                        seconds=elapsed,
                        tps=b * n / elapsed,
                        latencies=[a for a, _ in results],
                        samples=[s[:70] for _, s in results[:2]],
                    ),
                    ensure_ascii=False,
                ),
                flush=True,
            )


asyncio.run(main())
