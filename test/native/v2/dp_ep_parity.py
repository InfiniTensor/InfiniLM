"""Compare Qwen3 MoE answers and token counts with a separate TP-only run."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18946")
    parser.add_argument("--model", required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--require-dp-graphs",
        action="store_true",
        help="On an otherwise idle multi-node cluster, require synchronized decode replay.",
    )
    args = parser.parse_args()

    def replay_counts():
        with urlopen(args.base_url.rstrip("/") + "/health", timeout=10) as response:
            nodes = json.load(response)["nodes"]
        if len(nodes) < 2:
            raise AssertionError("expected multiple DP owners")
        return [int(node["stats"]["graph_decode_steps"]) for node in nodes]

    def generate(case):
        prompt, limit = case
        data = {
            "model": args.model,
            "messages": [{"role": "user", "content": prompt + " /no_think"}],
            "temperature": 0,
            "max_tokens": limit,
            "stream": False,
        }
        request = Request(
            args.base_url.rstrip("/") + "/v1/chat/completions",
            json.dumps(data).encode(),
            {"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=120) as response:
            result = json.load(response)
        choice = result["choices"][0]
        return {
            "content": choice["message"]["content"],
            "finish_reason": choice["finish_reason"],
            "tokens": result["usage"]["completion_tokens"],
        }

    # DP8: only one group is initially active. During the uneven wave groups
    # rejoin, cross a chunk boundary, and drain at different decode steps.
    one = ("Answer in one word: what is the capital of France?", 16)
    uneven = [
        ("What is six times seven? Just a number.", 12),
        (
            "The secret word is apple. "
            + "Do not forget it. " * 100
            + "What is the secret word? One word.",
            18,
        ),
        ("Write numbers one through ten.", 28),
        one,
    ]
    burst = [
        (f"Reply with the number only: what is {i} plus 1?", 12) for i in range(1, 9)
    ]
    if args.require_dp_graphs:
        before = replay_counts()
    results = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for wave in ([one], uneven, [one], burst, [one]):
            results.extend(pool.map(generate, wave))

    args.output.write_text(json.dumps(results, indent=2) + "\n")
    if results[0] != results[5] or results[0] != results[-1]:
        raise AssertionError("single-request answer changed after a burst")
    if args.require_dp_graphs:
        deltas = [
            end - start for start, end in zip(before, replay_counts(), strict=True)
        ]
        if min(deltas) <= 0 or len(set(deltas)) != 1:
            raise AssertionError(f"expected synchronized graph replay, got {deltas}")
        print(f"Graph decode steps per node: {deltas}")
    if args.reference:
        expected = json.loads(args.reference.read_text())
        for i, (actual, wanted) in enumerate(zip(results, expected, strict=True)):
            if actual != wanted:
                raise AssertionError(f"request {i}: {actual!r} != {wanted!r}")
        print(f"{len(results)} completions match the reference")


if __name__ == "__main__":
    main()
