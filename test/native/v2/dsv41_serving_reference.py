"""Run emit on TP4, then check on one device with the same arguments as
dsv41_generate_reference.py. The HTTP app uses the real V2 scheduler;
observe IDs at poll rather than re-tokenizing decoded partial UTF-8.
"""

import asyncio
import json
from collections import defaultdict
from pathlib import Path

import torch
from dsv41_generate_reference import Reference, prompts, ref

records = Path("served-v41.json")
depth = 5


async def emit():
    import httpx
    from infinilm.v2.server.inference_server import NativeServer, parse_args

    args = parse_args(
        [
            "--model-path",
            str(ref.root),
            "--device",
            "hygon",
            "--tp-size",
            "4",
            "--deepseek-num-layers",
            str(depth),
            "--max-running-requests",
            "3",
            "--num-blocks",
            "4",
            "--chunked-prefill-size",
            "3",
            "--max-prefill-tokens",
            "8",
            "--disable-radix-cache",
            "--temperature",
            "0",
        ]
    )
    server = NativeServer(args)
    app = server.build_app()
    ids = defaultdict(list)
    observed = []
    poll = server.engine.poll

    def capture(*args):
        events = poll(*args)
        for event in events:
            if event["token_id"] >= 0:
                ids[event["request_id"]].append(event["token_id"])
        return events

    async def request(client, case, n):
        response = await client.post(
            "/v1/chat/completions",
            json={"prompt": prompts[case], "ignore_eos": True, "max_tokens": n},
        )
        response.raise_for_status()
        data = response.json()
        output = ids.pop(data["id"])
        choice = data["choices"][0]
        assert len(output) == n == data["usage"]["completion_tokens"]
        assert choice["finish_reason"] == "length"
        assert choice["message"]["content"] == server.tokenizer.decode(
            output, skip_special_tokens=True
        )
        return dict(prompt=server.tokenize({"prompt": prompts[case]}), sampled=output)

    server.engine.poll = capture
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client,
    ):
        for cases in (
            [(0, 9)],
            [(1, 9)],
            [(0, 9), (1, 9), (1, 6), (0, 3)],
            [(1, 7), (0, 8), (0, 4)],
        ):
            before = server.engine.stats()
            batch = await asyncio.gather(*(request(client, *case) for case in cases))
            after = server.engine.stats()
            assert before["free_blocks"] == after["free_blocks"] == args.num_blocks
            assert not after["running_requests"] and not after["waiting_requests"]
            if len(cases) > 1:
                # Each isolated five-token prompt takes two prefill steps.
                assert after["forward_steps"] - before["forward_steps"] < sum(
                    n + 1 for _, n in cases
                )
            observed.extend(batch)
        # Force a known first token to be terminal without editing checkpoint data.
        server.eos_token_ids = observed[0]["sampled"][:1]
        eos = await client.post(
            "/v1/chat/completions", json={"prompt": prompts[0], "max_tokens": 4}
        )
        eos.raise_for_status()
        assert eos.json()["choices"][0]["finish_reason"] == "stop"
        assert ids.pop(eos.json()["id"]) == server.eos_token_ids
        rejected = await client.post(
            "/v1/chat/completions",
            json={"prompt": prompts[1], "max_tokens": server.kv_capacity + 1},
        )
        assert rejected.status_code == 400
        assert server.engine.stats()["free_blocks"] == args.num_blocks
    del server.engine.poll
    records.write_text(json.dumps(observed, indent=2))


def check():
    model = Reference()
    scores = {}
    rows = []
    for index, request in enumerate(json.loads(records.read_text())):
        prefix = tuple(request["prompt"])
        for step, token in enumerate(request["sampled"]):
            if prefix not in scores:
                scores[prefix] = model.forward(torch.tensor(prefix), depth).cpu()
            logits = scores[prefix]
            assert torch.isfinite(logits).all()
            rank = int((logits > logits[token]).sum()) + 1
            # First predictions are stable for both controls. Report later
            # changes against identical histories, including routed near-ties.
            if not step:
                assert token == int(logits.argmax())
            rows.append(
                dict(
                    request=index,
                    step=step + 1,
                    native=token,
                    reference=int(logits.argmax()),
                    rank=rank,
                )
            )
            prefix += (token,)
    Path("served-v41-comparison.json").write_text(json.dumps(rows, indent=2))
    for label, part in (("serial", rows[:18]), ("concurrent", rows[18:])):
        print(
            label,
            "same-prefix top-1",
            sum(r["rank"] == 1 for r in part),
            "/",
            len(part),
            "worst rank",
            max(r["rank"] for r in part),
        )


if __name__ == "__main__":
    if ref.args.action == "emit":
        asyncio.run(emit())
    else:
        check()
