"""Run the same speech gate and five HTTP workloads on either local server."""
import argparse
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    specs = json.loads((root / "requests.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=specs)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=21929)
    parser.add_argument("--image", type=Path, help="Bus JPEG for the VideoNSA smoke test")
    parser.add_argument("--expected-model", help="Require this served model ID")
    parser.add_argument("--short-repeats", type=int, default=0,
                        help="Run extra 16x128 measurements after the standard retest")
    args = parser.parse_args()
    if args.short_repeats < 0:
        parser.error("--short-repeats must be nonnegative")
    if not args.tokenizer.is_file():
        parser.error("Specify a tokenizer.json file")
    spec = specs[args.key]
    for case in spec["requests"]:
        if "image" in case:
            if not args.image or not args.image.is_file():
                parser.error("The image test requires --image")
            case["image"] = str(args.image)
    api = f"http://127.0.0.1:{args.port}/v1"
    with urllib.request.urlopen(api + "/models", timeout=10) as response:
        served = json.load(response)["data"][0]["id"]
    if args.expected_model and args.expected_model != served:
        parser.error(f"Unexpected model ID {served}")
    args.output.mkdir(exist_ok=False, parents=True)
    env = dict(os.environ, SERVED=served, LOGDIR=str(args.output), NAME=spec["name"],
               GATE=spec["gate"], TALK_MODE=spec["mode"], TALK_CASES=json.dumps(spec["requests"]),
               PERF_MODEL_PATH=str(args.tokenizer.parent), PERF_TOKENIZER=str(args.tokenizer),
               BW_API=api, NO_PROXY="127.0.0.1", no_proxy="127.0.0.1")
    env["BW_SHORT_REPEATS"] = str(args.short_repeats)
    for script in ("talk", "perf"):
        subprocess.run([sys.executable, "-u", str(root / "client" / (script + ".py"))],
                       check=True, env=env)
        if script == "talk":
            report = json.loads((args.output / "talk.json").read_text())
            if report["status"] != "PASS" or any(
                "error" in row or not row.get("text", "").strip() for row in report["results"]
            ):
                raise SystemExit("Speech gate failed. See talk.json.")


if __name__ == "__main__":
    main()
