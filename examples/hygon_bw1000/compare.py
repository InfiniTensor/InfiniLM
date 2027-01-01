"""Require a strict throughput gain on each matched main case and short retest."""
import argparse
import json
import math
from pathlib import Path


def load(directory, tag, batch, length):
    file = directory / f"svc-{tag}-{batch}x{length}.json"
    row = json.loads(file.read_text())
    if (row["b"], row["n"]) != (batch, length) or len(row["outs"]) != batch:
        raise ValueError(f"Invalid batch in {file}")
    if not all(math.isfinite(row[k]) and row[k] > 0 for k in ("seconds", "tps")):
        raise ValueError(f"Invalid timing in {file}")
    if any(o.get("finish_reason") != "length" for o in row["outs"]):
        raise ValueError(f"Truncated batch in {file}")
    if not math.isclose(
        row["tps"], batch * length / row["seconds"], rel_tol=1e-10
    ):
        raise ValueError(f"Invalid throughput in {file}")
    return row


def paired_results(left, right, short_repeats=0):
    if short_repeats < 0:
        raise ValueError("short_repeats must be nonnegative")
    for d in (left, right):
        if json.loads((d / "talk.json").read_text())["status"] != "PASS":
            raise ValueError(f"Speech gate failed in {d}")
    reports = [json.loads((d / "perf5_results.json").read_text()) for d in (left, right)]
    if reports[0]["model"] != reports[1]["model"]:
        raise ValueError("Model mismatch")
    cases = [(16, 128), (4, 1024), (4, 4096), (16, 1024), (16, 4096)]
    measurements = [("main", b, n) for b, n in cases] + [("retest", 16, 128)]
    measurements.extend((f"repeat{i:02}", 16, 128) for i in range(short_repeats))
    for tag, batch, length in measurements:
        x, y = [load(d, tag, batch, length) for d in (left, right)]
        if x["sha"] != y["sha"] or len(x["sha"]) != 64:
            raise ValueError(f"Input mismatch at {batch}x{length}")
        gain = x["tps"] / y["tps"] - 1
        passed = x["tps"] > 1.20 * y["tps"]
        yield tag, batch, length, x, y, gain, passed


def compare(left, right, short_repeats=0):
    failed = False
    for tag, batch, length, x, y, gain, passed in paired_results(left, right, short_repeats):
        failed |= not passed
        print(f"{tag:6} {batch:2}x{length:<4} {x['tps']:8.2f} {y['tps']:8.2f} "
              f"{gain:+8.2%} {'PASS' if passed else 'FAIL'}")
    return int(failed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("infinilm", type=Path)
    parser.add_argument("vllm", type=Path)
    parser.add_argument("--short-repeats", type=int, default=0,
                        help="Require this many additional paired 16x128 results")
    args = parser.parse_args()
    raise SystemExit(compare(args.infinilm, args.vllm, args.short_repeats))
