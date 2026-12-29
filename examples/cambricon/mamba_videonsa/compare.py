"""Compare full rectangular batches. Never infer per-request times from a batch."""

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path


def compare(left, right):
    for first in sorted(left.glob("*-*-1.json")):
        b, n, _ = map(int, first.stem.split("-"))
        previous = None
        times = []
        for r in range(1, 4):
            name = f"{b}-{n}-{r}.json"
            ref, opt = [json.loads((p / name).read_text()) for p in (left, right)]
            if ref["engine"] != "compatible-vllm" or opt["engine"] != "candidate":
                raise ValueError("Expected compatible-vllm followed by candidate")
            identity = [
                (
                    x["kind"],
                    x.get("image_sha256"),
                    x.get("visual_tokens", 0),
                    x["inputs"],
                )
                for x in (ref, opt)
            ]
            if identity[0] != identity[1] or (
                previous is not None and previous != identity[0]
            ):
                raise ValueError(f"Different inputs for {name}")
            previous = identity[0]
            for x in (ref, opt):
                if x["warmup"] or not (0 < x["seconds"] < float("inf")):
                    raise ValueError(name)
                if len(x["inputs"]) != b or any(
                    len(a) != n + previous[2] for a in x["inputs"]
                ):
                    raise ValueError(name)
                if len(x["outputs"]) != b or any(len(a) != n for a in x["outputs"]):
                    raise ValueError(name)
            times.append((ref["seconds"] * 1000, opt["seconds"] * 1000))
            exact = sum(
                a == z for a, z in zip(ref["outputs"], opt["outputs"], strict=True)
            )
            yield ref["kind"], b, n, r, *times[-1], "", exact
        a, z = map(statistics.median, zip(*times))
        yield ref["kind"], b, n, "median", a, z, 100 * (1 - z / a), ""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    rows = list(compare(args.reference, args.candidate))
    if not rows:
        parser.error("No measured rounds")
    writer = csv.writer(sys.stdout)
    writer.writerow(
        [
            "model",
            "batch",
            "tokens",
            "round",
            "compat_ms",
            "candidate_ms",
            "reduction_pct",
            "exact_rows",
        ]
    )
    writer.writerows(rows)
