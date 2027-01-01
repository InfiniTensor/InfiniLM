"""Rebuild a BW1000 report from run.json and saved service responses."""
import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from compare import paired_results
from smoke import PROFILES, SPECS

BASELINES = {
    "fm9g": "fm9g-80b",
    "qwen3-30b": "qwen3-30b-a3b-instruct",
    "qwen3-235b": "qwen3-235b-a22b",
    "mamba": "mamba-1.4b",
    "videonsa": "enxin-videonsa",
}
PPL_COUNTS = {"ds": (281, 287456), "fm8": (326, 333010), "q2358": (292, 298647)}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, rows, columns):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns.split(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def complete(folder):
    if not (folder / "complete").is_file():
        raise ValueError(f"Missing completion marker in {folder}")


def speech(folder, model):
    report = read(folder / "talk.json")
    rows = report["results"]
    if (report["model"] != model or report["status"] != "PASS" or len(rows) != 4
            or any("error" in row or not row["text"].strip() for row in rows)):
        raise ValueError(f"Invalid responses in {folder}")


def performance(folder, key, run_id, repeats):
    for side, expected in (("vllm", BASELINES[key]), ("infinilm", PROFILES[key])):
        complete(folder / (side + "-service"))
        speech(folder / side, expected)
        result = read(folder / side / "perf5_results.json")
        if result["served"] != expected or result["model"] != SPECS[key]["name"]:
            raise ValueError(f"Model mismatch in {folder / side}")
    if key == "qwen3-30b":
        for name, count in (("prefix", 32), ("aligned", 64)):
            answers = read(folder / "infinilm" / f"{name}_check.json")
            if len(answers) != count or not all(
                item["ok"] and item["expected"] == item["answer"]
                and (item["prompt_tokens"] == 128 if name == "aligned" else item["prompt_tokens"] > 128)
                for item in answers
            ):
                raise ValueError(f"Invalid {name} answers in {folder}")
    for tag, b, n, x, y, gain, passed in paired_results(
        folder / "infinilm", folder / "vllm", repeats
    ):
        yield dict(
            round=run_id, model=key, tag=tag, batch=b, length=n, input_sha256=x["sha"],
            inf_tps=x["tps"], vllm_tps=y["tps"], lead_pct=100 * gain, above_20=passed,
            inf_e2e_s=x["seconds"], vllm_e2e_s=y["seconds"],
            inf_ms_step=1000 * x["seconds"] / n, vllm_ms_step=1000 * y["seconds"] / n,
        )


def summarize(out):
    plan = read(out / "run.json")
    issues, scores, rows = [], [], []
    if (out / "error.txt").exists():
        issues.append((out / "error.txt").read_text())
    lines = ["# BW1000 实测报告", "", f"源码版本 `{plan['revision']}`",
             "", f"服务检查 {len(plan['smoke'])} 套，PPL {len(plan['ppl'])} 套，"
             f"性能模型 {len(plan['performance'])} 个。", ""]
    errors = (OSError, KeyError, ValueError, TypeError, AttributeError, OverflowError)
    for key in plan["smoke"]:
        try:
            folder = out / "smoke" / key
            complete(folder)
            speech(folder, PROFILES[key])
            lines.append(f"- {key} 对话通过 4/4")
        except errors as exc:
            issues.append(f"smoke {key} — {exc}")
    for key in plan["ppl"]:
        try:
            folder = out / "ppl" / key
            complete(folder)
            result = read(folder / "ppl.json")
            if result["model"] != key or (result["windows"], result["tokens"]) != PPL_COUNTS[key]:
                raise ValueError("Window or token count mismatch")
            if not math.isclose(math.exp(result["nll"] / result["tokens"]), result["ppl"],
                                rel_tol=0, abs_tol=0.000051):
                raise ValueError("PPL does not match NLL")
            scores.append(result)
            lines.append(f"- {key} PPL {result['ppl']:.4f}，有效词元 {result['tokens']}")
        except errors as exc:
            issues.append(f"ppl {key} — {exc}")
    for run_id in range(1, plan["rounds"] + 1):
        for key in plan["performance"]:
            folder = out / f"round-{run_id}" / key
            try:
                rows.extend(performance(folder, key, run_id, plan["short_repeats"]))
            except errors as exc:
                issues.append(f"round-{run_id} {key} — {exc}")
    columns = ("round model tag batch length inf_tps vllm_tps lead_pct above_20 "
               "inf_e2e_s vllm_e2e_s inf_ms_step vllm_ms_step input_sha256")
    if plan["ppl"]:
        save(out / "ppl.csv", scores, "model windows tokens nll ppl")
    if plan["performance"]:
        save(out / "performance.csv", rows, columns)
        save(out / "stability.csv", [r for r in rows if r["length"] == 128], columns)
        expected = plan["rounds"] * len(plan["performance"]) * (6 + plan["short_repeats"])
        if len(rows) != expected:
            issues.append(f"Expected {expected} measurements, found {len(rows)}")
        lines.extend(["", "每次吞吐均须严格超过同期 vLLM 的 1.20 倍。16×128 含所有复测。",
                      "", "| 模型 | 并发×长度 | 达标/已测 | 最低领先 | 中位领先 |",
                      "|---|---:|---:|---:|---:|"])
        for key in plan["performance"]:
            for b, n in ((16, 128), (4, 1024), (4, 4096), (16, 1024), (16, 4096)):
                group = [r for r in rows if (r["model"], r["batch"], r["length"]) == (key, b, n)]
                if not group:
                    continue
                gains = [r["lead_pct"] for r in group]
                passes = sum(r["above_20"] for r in group)
                lines.append(f"| {key} | {b}×{n} | {passes}/{len(group)} | "
                             f"{min(gains):+.2f}% | {statistics.median(gains):+.2f}% |")
    failed = [r for r in rows if not r["above_20"]]
    state = "未完成或数据无效" if issues else ("性能未达标" if failed else "已选项目检查通过")
    lines.extend(["", f"**{state}**。PPL 仅校验计分和计数，未设精度门槛。", ""])
    lines.extend(f"- {issue}" for issue in issues)
    for row in failed:
        lines.append(f"- 第 {row['round']} 轮 {row['model']} {row['tag']} "
                     f"{row['batch']}×{row['length']} 领先 {row['lead_pct']:+.2f}%")
    (out / "summary.md").write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    print(state, out / "summary.md")
    return 2 if issues else int(bool(failed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    raise SystemExit(summarize(parser.parse_args().directory))
