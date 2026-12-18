"""Live two-node V2 check with full Qwen3-Instruct weights, no dummy inputs."""

import argparse
import concurrent.futures
import json
import time
from pathlib import Path

import requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18979")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--require-dp-graphs",
        action="store_true",
        help="Require replay on both owners, including during single-request waves.",
    )
    args = parser.parse_args()
    root = args.base_url.rstrip("/")
    model = requests.get(root + "/v1/models", timeout=10).json()["data"][0]["id"]

    def health():
        response = requests.get(root + "/health", timeout=10)
        response.raise_for_status()
        return response.json()

    def chat(prompt, *, stream=False):
        response = requests.post(
            root + "/v1/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
                "max_tokens": 128 if stream else 24,
                "stream": stream,
            },
            stream=stream,
            timeout=180,
        )
        response.raise_for_status()
        return response

    def check(case):
        prompt, expected = case
        with chat(prompt) as response:
            owner = int(response.headers["X-V2-Node"])
            obj = response.json()
            text = obj["choices"][0]["message"]["content"].strip()
            result = dict(owner=owner, expected=expected, text=text, usage=obj["usage"])
            print(result, flush=True)
            assert text.casefold().strip(".") == expected.casefold(), result
            return result

    paris = ("Name the capital of France. Answer with just the city name.", "Paris")
    math = ("What is 6 times 7? Reply with the number only.", "42")
    results = []

    def replays():
        return [int(n["stats"]["graph_decode_steps"]) for n in health()["nodes"]]

    before = replays()
    assert len(before) == 2
    # Serial requests check both ownership directions with the other node idle.
    results.extend([check(paris), check(math)])
    assert {x["owner"] for x in results} == {0, 1}
    if args.require_dp_graphs:
        after = replays()
        assert after[0] > before[0] and after[0] - before[0] == after[1] - before[1], (
            before,
            after,
        )
    long_case = (
        "The passphrase is violet. "
        + "Remember the passphrase. " * 160
        + "What is the passphrase? Reply with the single word only.",
        "violet",
    )
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        batch = list(pool.map(check, [long_case, math, paris, math]))
    assert batch[0]["usage"]["prompt_tokens"] > 512
    assert {x["owner"] for x in batch} == {0, 1}
    results.extend(batch)

    # Disconnect mid-response. A new owner must still be able to start a wave.
    with chat(
        "List every integer from 1 to 1000, comma separated.", stream=True
    ) as response:
        assert next(response.iter_lines(chunk_size=1)).startswith(b"data:")
    for _ in range(100):
        state = health()
        if not any(state["running"]):
            break
        time.sleep(0.05)
    assert not any(state["running"])
    results.append(check(paris))
    if args.require_dp_graphs:
        steps = [end - start for start, end in zip(before, replays(), strict=True)]
        assert steps[0] > 0 and steps[0] == steps[1], steps
        print(f"Graph decode steps per node: {steps}")
    args.output.write_text(
        json.dumps(dict(model=model, answers=results, health=health()), indent=2) + "\n"
    )
    print("PASS", flush=True)


if __name__ == "__main__":
    main()
