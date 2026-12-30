import asyncio
import json
import os
import pathlib
import random
import statistics
import sys
import time

import aiohttp
from tokenizers import Tokenizer

label, port = sys.argv[1:3]
warm = "--warm" in sys.argv[3:]
if not warm and pathlib.Path(label + ".jsonl").exists():
    raise SystemExit("Use a fresh output label")
url = "http://127.0.0.1:" + port
tok = Tokenizer.from_file(os.environ["MODEL"] + "/tokenizer.json")
cases = [(16, 128), (4, 1024), (16, 1024), (4, 4096), (16, 4096)]
out = pathlib.Path(label + ".jsonl")


def prompt(n, i):
    r = random.Random(n * 100 + i)
    words = "green ocean apple sky face moon bread north south red old black tree orange water grass metal yellow paper rock".split()
    text = (
        f"Record {i}. Copy these words in order and keep repeating them until stopped:\n"
        + " ".join(r.choices(words, k=n * 2))
    )
    ids = tok.encode(text, add_special_tokens=False).ids[:n]
    text = tok.decode(ids, skip_special_tokens=False)
    assert tok.encode(text, add_special_tokens=False).ids == ids
    return ids


async def main():
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=7200)) as sess:
        for _ in range(60):
            try:
                async with sess.get(url + "/v1/models", timeout=4) as rr:
                    model = (await rr.json())["data"][0]["id"]
                    break
            except Exception:
                pass

            await asyncio.sleep(3)
        else:
            raise SystemExit("startup timed out")

        async def one(p, n, t):
            # Both vLLM and InfiniLM accept the decoded prompt string.  The
            # original script sent token-id arrays, which InfiniLM rejects.
            prompt_text = tok.decode(p, skip_special_tokens=False)
            async with sess.post(
                url + "/v1/completions",
                json=dict(
                    model=model,
                    prompt=prompt_text,
                    max_tokens=5 if warm else n,
                    temperature=0,
                    top_k=1,
                    ignore_eos=True,
                    stream=False,
                ),
            ) as resp:
                body = await resp.text()
                if resp.status != 200:
                    raise ValueError((resp.status, body[:550]))
                d = json.loads(body)
                u = d["usage"]
                assert (u["prompt_tokens"], u["completion_tokens"]) == (
                    n,
                    5 if warm else n,
                ), u
                return time.perf_counter() - t

        for b, n in [(1, 32), (1, 32)] + cases:
            prompts = [prompt(n, i) for i in range(b)]
            print(time.ctime(), label, b, n, "start", flush=True)
            t = time.perf_counter()
            result = await asyncio.gather(
                *(one(p, n, t) for p in prompts), return_exceptions=True
            )
            wall = time.perf_counter() - t
            errors = [str(x)[:300] for x in result if isinstance(x, Exception)]
            if errors:
                print("ERROR", errors[:2], flush=True)
                raise RuntimeError(errors[0])
            rec = dict(
                engine=label,
                b=b,
                n=n,
                seconds=wall,
                mean_latency=statistics.mean(result),
                output_tps=b * (5 if warm else n) / wall,
                latencies=result,
            )
            print(json.dumps(rec), flush=True)
            if b > 1 and not warm:
                with out.open("a") as f:
                    f.write(json.dumps(rec) + "\n")


asyncio.run(main())
