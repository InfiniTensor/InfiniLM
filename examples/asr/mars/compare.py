"""Compare all paired samples, excluding warmup index zero."""

import csv
import itertools
import statistics
import sys

from bench_grid import grid, trials
from report import read, transcript


def compare(base, trial, output):
    data = read(base), read(trial)
    keys = list(itertools.product(*grid()))
    repeats = list(trials())[1:]
    if any(set(d) != set(keys) for d in data):
        raise ValueError("incomplete benchmark grid")
    fields = [
        "batch",
        "total_tokens",
        "vllm_ms",
        "infinilm_ms",
        "speedup",
        "tok_s",
        "same_first_until_eos",
        "vllm_mean_ms",
        "infinilm_mean_ms",
        "mean_speedup",
        "vllm_tok_s",
    ]
    fields.extend(f"{name}_{i}_ms" for name in ("vllm", "infinilm") for i in repeats)
    with open(output, "w", newline="") as out:
        w = csv.writer(out)
        w.writerow(fields)
        for k in keys:
            if any(set(d[k]) != set(trials()) for d in data):
                raise ValueError(f"missing repeat for {k}")
            times = [[d[k][j][0] * 1000 for j in repeats] for d in data]
            a, b = map(statistics.median, times)
            x, y = map(statistics.mean, times)
            same = all(
                transcript(data[0][k][j][1]) == transcript(data[1][k][j][1])
                for j in repeats
            )
            n = k[0] * 32000
            w.writerow(
                [
                    *k,
                    round(a, 3),
                    round(b, 3),
                    round(a / b, 4),
                    round(n / b, 2),
                    same,
                    round(x, 3),
                    round(y, 3),
                    round(x / y, 4),
                    round(n / a, 2),
                    *(round(t, 3) for run in times for t in run),
                ]
            )


if __name__ == "__main__":
    compare(*sys.argv[1:])
