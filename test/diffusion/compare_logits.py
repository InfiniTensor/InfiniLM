"""Measure how far saved logits are from a float32 reference.

Each prefix names the files written by ``reference_logits.py`` or
``engine_logits.py``. The report prints, per stage of the block loop, the KL
divergence from the truth, the share of positions far from it and how often
the most likely token agrees.
"""

import argparse
from pathlib import Path

import numpy as np

STAGES = (
    ("prompt_logits", "prefill"),
    ("preview_full_mask_logits", "preview, all-mask block"),
    ("preview_partial_logits", "preview, after first unmask"),
    ("replay_logits", "replay of resolved block"),
    ("next_preview_logits", "preview of next block"),
)

# What positions each logit row belongs to. Two runs that disagree here did not
# follow the same trajectory, and their logits are not comparable position by
# position even when every array has the same shape.
TRAJECTORY_KEYS = ("prompt_ids", "step1_transfer", "resolved_block")


def parse_cases(value):
    """Return the workload ids given as a comma-separated list."""
    try:
        cases = sorted({int(item) for item in value.split(",")})
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Cases must be a comma-separated list of ids."
        ) from error
    if not cases or cases[0] < 0:
        raise argparse.ArgumentTypeError("Cases must be a comma-separated list of ids.")
    return cases


def softmax(logits):
    """Return the softmax of the last axis, evaluated in float64."""
    shifted = logits.astype(np.float64)
    shifted -= shifted.max(-1, keepdims=True)
    exponent = np.exp(shifted)
    return exponent / exponent.sum(-1, keepdims=True)


def kl_divergence(truth, logits):
    """Return the per-position KL divergence `KL(truth || logits)`."""
    expected, actual = softmax(truth), softmax(logits)
    return (expected * (np.log(expected + 1e-300) - np.log(actual + 1e-300))).sum(-1)


def load(prefix, cases):
    """Return the recorded cases of a run, one dictionary per case."""
    missing = [case for case in cases if not Path(f"{prefix}_{case}.npz").is_file()]
    if missing:
        raise FileNotFoundError(f"`{prefix}` has no record for case {missing}.")
    return [np.load(f"{prefix}_{case}.npz") for case in cases]


def check_trajectory(truth, runs, labels):
    """Fail if a run did not follow the trajectory of the truth it is compared to."""
    for index, (reference, *candidates) in enumerate(zip(truth, *runs)):
        for label, candidate in zip(labels, candidates):
            for key in TRAJECTORY_KEYS:
                if key not in reference or key not in candidate:
                    continue
                if not np.array_equal(reference[key], candidate[key]):
                    raise ValueError(
                        f"case {index}: `{label}` followed a different trajectory "
                        f"from the truth (`{key}` differs); its logits are not "
                        "comparable with this truth."
                    )


def gather(truth, runs, key, measure, *, truth_key=None):
    """Measure matched positions, omitting only an optional second preview."""
    results = [[] for _ in runs]
    count = 0
    for reference, *candidates in zip(truth, *runs):
        if key == "preview_partial_logits" and any(
            key not in case for case in (reference, *candidates)
        ):
            continue
        expected = reference[truth_key or key]
        for output, candidate in zip(results, candidates):
            actual = candidate[key]
            if expected.ndim != 2 or actual.shape != expected.shape:
                raise ValueError(
                    f"{key}: expected [positions, vocabulary] {expected.shape}, "
                    f"got {actual.shape}"
                )
            output.append(measure(expected, actual))
        count += 1
    return [np.concatenate(output) if count else [] for output in results], count


def print_table(title, stat, table_rows, labels):
    """Print one table with a stage per row and a run per column."""
    width = max(12, *(len(label) for label in labels)) + 2
    margin = max(28, *(len(name) for name, _ in table_rows)) + 2
    print(title)
    print(f"{'':<{margin}}" + "".join(f"{label:>{width}}" for label in labels))
    for name, measures in table_rows:
        print(
            f"{name:<{margin}}"
            + "".join(f"{stat(measure):>{width}.5f}" for measure in measures)
        )
    whole = [
        np.concatenate([measures[index] for _, measures in table_rows])
        for index in range(len(labels))
    ]
    print(
        f"{'all stages':<{margin}}"
        + "".join(f"{stat(measure):>{width}.5f}" for measure in whole)
    )
    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--truth", required=True, help="Prefix of the float32 reference."
    )
    parser.add_argument(
        "runs", nargs="+", metavar="LABEL=PREFIX", help="Run to compare with the truth."
    )
    parser.add_argument("--cases", type=parse_cases, default=parse_cases("0,1,2,3"))
    args = parser.parse_args()
    if any("=" not in run for run in args.runs):
        parser.error("Runs are written as LABEL=PREFIX.")
    try:
        truth = load(args.truth, args.cases)
        runs = [load(run.split("=", 1)[1], args.cases) for run in args.runs]
    except FileNotFoundError as error:
        parser.error(str(error))
    labels = [run.split("=", 1)[0] for run in args.runs]
    try:
        check_trajectory(truth, runs, labels)
    except ValueError as error:
        parser.error(str(error))
    rows = []
    for key, stage in STAGES:
        divergences, count = gather(truth, runs, key, kl_divergence)
        if not count:
            continue
        agreements, _ = gather(
            truth, runs, key, lambda a, b: (a.argmax(-1) == b.argmax(-1)).astype(float)
        )
        name = stage if count == len(args.cases) else f"{stage} [{count} cases]"
        rows.append((name, divergences, agreements))
    positions = sum(len(row[1][0]) for row in rows)

    print_table(
        f"=== Mean KL from the truth over {positions} positions",
        np.mean,
        [(name, measures) for name, measures, _ in rows],
        labels,
    )
    print_table(
        "=== Median KL per position",
        np.median,
        [(name, measures) for name, measures, _ in rows],
        labels,
    )
    print_table(
        "=== Share of positions with KL above 0.1",
        lambda k: float((k > 0.1).mean()),
        [(name, measures) for name, measures, _ in rows],
        labels,
    )
    print_table(
        "=== Share of positions with KL above 0.5",
        lambda k: float((k > 0.5).mean()),
        [(name, measures) for name, measures, _ in rows],
        labels,
    )
    print_table(
        "=== Share of positions whose most likely token agrees",
        np.mean,
        [(name, measures) for name, _, measures in rows],
        labels,
    )

    common = set.intersection(*(set(case) for run in (truth, *runs) for case in run))
    shift_keys = sorted(
        (key for key in common if key.startswith("prompt_logits_shift_")),
        key=lambda key: int(key.rsplit("_", 1)[1]),
    )
    if not shift_keys:
        return
    width = max(12, *(len(label) for label in labels)) + 2
    print(
        "=== Mean KL from the truth's prefill for prefills with all positions "
        "shifted by a constant, an equivalent input"
    )
    print(f"{'':<28}" + "".join(f"{label:>{width}}" for label in ("truth", *labels)))
    for key in shift_keys:
        measures, _ = gather(
            truth, (truth, *runs), key, kl_divergence, truth_key="prompt_logits"
        )
        cells = [values.mean() for values in measures]
        print(
            f"{'shift ' + key.rsplit('_', 1)[1]:<28}"
            + "".join(f"{value:>{width}.5f}" for value in cells)
        )


if __name__ == "__main__":
    main()
