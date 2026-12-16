import ast
import csv
import statistics
import sys
from pathlib import Path


def read(file):
    data = {}
    for line in Path(file).read_text(errors="replace").splitlines():
        if not line.startswith("RESULT "):
            continue
        _, b, n, j, t, tokens = line.split(maxsplit=5)
        ids = ast.literal_eval(tokens)
        assert len(ids) == 32
        data.setdefault((int(b), int(n)), {})[int(j)] = (float(t), ids)
    return data


def transcript(ids):
    for i, x in enumerate(ids):
        if x in (151643, 151645):
            return ids[:i]
    return ids


def compare(base, trial, output):
    ref = read(base)
    test = read(trial)
    with open(output, "w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "batch",
                "total_tokens",
                "vllm_ms",
                "infinilm_ms",
                "speedup",
                "tok_s",
                "same_first_until_eos",
            ]
        )
        for k in sorted(ref.keys() & test.keys()):
            if set(ref[k]) != set(test[k]) or len(ref[k]) < 3:
                continue
            a, b = [statistics.mean([x[k][i][0] for i in (1, 2)]) for x in [ref, test]]
            writer.writerow(
                [
                    *k,
                    round(a * 1000, 2),
                    round(b * 1000, 2),
                    round(a / b, 3),
                    round(k[0] * 32 / b, 2),
                    transcript(ref[k][2][1]) == transcript(test[k][2][1]),
                ]
            )


if __name__ == "__main__":
    compare(*sys.argv[1:])
