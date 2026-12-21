"""Exercise the Mars benchmark parser and performance conditions on CPU."""

import json
import math
import runpy
from pathlib import Path

import pytest

BENCH = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "scripts/bench_mars_qwen235.py")
)


def write_run(root, name, tps, host="node"):
    path = root / name
    rows = ["BENCHMARK " + json.dumps(dict(engine=name, host=host, prefill=4096))]
    for b, n in (BENCH["WARMUP"], *BENCH["CASES"]):
        record = dict(
            b=b,
            n=n,
            tps=tps,
            seconds=b * n / tps,
            sha256=BENCH["digest"](BENCH["prompts"](b, n)),
            steps=n - 1 + math.ceil(b * n / 4096),
        )
        rows.append("RESULT " + json.dumps(record))
    rows.append("BENCHMARK_OK")
    path.write_text("\n".join(rows) + "\n")
    return path


def test_threshold_is_per_case(tmp_path):
    v = write_run(tmp_path, "vllm", 100)
    b = write_run(tmp_path, "bf16", 120)
    w = write_run(tmp_path, "w8a8", 120)
    assert BENCH["compare"]([v, b, w])
    for path, tps in [(b, 119.9999), (w, 119.9999)]:
        original = path.read_text()
        rows = original.splitlines()
        record = json.loads(rows[-2][7:])
        record.update(tps=tps, seconds=record["b"] * record["n"] / tps)
        rows[-2] = "RESULT " + json.dumps(record)
        path.write_text("\n".join(rows))
        assert not BENCH["compare"]([v, b, w])
        path.write_text(original)


@pytest.mark.parametrize(
    "field,value",
    [("steps", 1), ("seconds", float("nan")), ("tps", 0), ("sha256", "bad")],
)
def test_invalid_row(tmp_path, field, value):
    path = write_run(tmp_path, "bf16", 100)
    lines = path.read_text().splitlines()
    record = json.loads(lines[2][7:])
    record[field] = value
    lines[2] = "RESULT " + json.dumps(record)
    path.write_text("\n".join(lines))
    with pytest.raises(ValueError):
        BENCH["read_results"](path, "bf16")


def test_incomplete_or_duplicate_run(tmp_path):
    path = write_run(tmp_path, "bf16", 120)
    lines = path.read_text().splitlines()
    for rows in (lines[:-1], lines + [lines[-2]], lines[:1] + lines[2:]):
        path.write_text("\n".join(rows))
        with pytest.raises(ValueError):
            BENCH["read_results"](path, "bf16")


def test_host_mismatch(tmp_path):
    paths = [
        write_run(tmp_path, name, rate, host=name)
        for name, rate in zip(BENCH["ENGINES"], [100, 125, 130])
    ]
    with pytest.raises(ValueError, match="host"):
        BENCH["compare"](paths)


def test_startup_prefill(tmp_path):
    paths = [
        write_run(tmp_path, engine, rate)
        for engine, rate in zip(BENCH["ENGINES"], [100, 125, 130])
    ]
    for path in paths:
        lines = path.read_text().splitlines()
        meta = json.loads(lines[0][10:])
        meta["startup_prefill"] = 3840
        lines[0] = "BENCHMARK " + json.dumps(meta)
        path.write_text("\n".join(lines))
        with pytest.raises(ValueError, match="startup"):
            BENCH["read_results"](path, meta["engine"])
        lines.insert(1, "STARTUP_PREFILL 2.5")
        path.write_text("\n".join(lines))
    assert BENCH["compare"](paths)
    paths[0].write_text(
        paths[0]
        .read_text()
        .replace('"startup_prefill": 3840', '"startup_prefill": 3072')
    )
    with pytest.raises(ValueError, match="startup"):
        BENCH["compare"](paths)


def test_mixed_legacy_warmup(tmp_path):
    paths = [
        write_run(tmp_path, engine, rate)
        for engine, rate in zip(BENCH["ENGINES"], [100, 125, 130])
    ]
    for path in paths:
        path.write_text("\n".join(path.read_text().splitlines()[1:-1]))
    assert BENCH["compare"](paths)
    paths[1].write_text("STARTUP_PREFILL 2.5\n" + paths[1].read_text())
    with pytest.raises(ValueError, match="startup"):
        BENCH["compare"](paths)


@pytest.mark.parametrize(
    "budget,batch,n,steps",
    [
        (3840, 16, 1024, 1029),
        (3840, 16, 4096, 4113),
        (3840, 4, 4096, 4100),
        (3072, 16, 4096, 4117),
        (4096, 16, 1024, 1027),
        (1024, 16, 4096, 4159),
    ],
)
def test_full_prompt_chunks_and_packed_tails(budget, batch, n, steps):
    assert BENCH["expected_steps"](batch, n, budget) == steps
