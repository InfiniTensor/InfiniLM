"""Run one BW1000 service at a time. Summaries include every requested pair."""
import argparse
import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import smoke
from prepare_models import digest, require
from prepare_wikitext import verify
from summarize import BASELINES, PPL_COUNTS, summarize

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]


def execute(command, log):
    print("Running", *command, flush=True)
    with log.open("w") as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)


def wait_idle():
    for _ in range(90):
        if smoke.idle():
            return
        time.sleep(2)
    raise RuntimeError("Expected eight idle BW1000 devices")


def shutdown(proc, reference):
    if proc.poll() is None:
        try:
            if reference:
                os.killpg(proc.pid, signal.SIGINT)
            else:
                proc.terminate()
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=240)
        except subprocess.TimeoutExpired:
            # Only signal the private process group created by this runner.
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=60)
            raise RuntimeError("Service did not shut down gracefully")
    wait_idle()
    if proc.returncode not in ((0, -2, 130) if reference else (0, -15)):
        raise RuntimeError(f"Unexpected service exit {proc.returncode}")


def healthy(base):
    with smoke.HTTP.open(base + "/health", timeout=5) as response:
        return response.status == 200


@contextmanager
def service(key, folder, timeout, reference=False):
    port = 21928 if reference else 21929
    base = f"http://127.0.0.1:{port}"
    expected = BASELINES[key] if reference else smoke.PROFILES[key]
    script = "serve_vllm.sh" if reference else (
        "serve_w8a8.sh" if key in PPL_COUNTS else "serve.sh"
    )
    folder.mkdir(parents=True, exist_ok=False)
    wait_idle()
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))
    print(time.strftime("%F %T"), "Starting", expected, folder, flush=True)
    with (folder / "server.log").open("w") as log:
        proc = subprocess.Popen(["bash", str(ROOT / script), key, str(port)],
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"Service exited. Inspect {folder / 'server.log'}")
                try:
                    if healthy(base):
                        actual = smoke.request(base + "/v1/models")["data"][0]["id"]
                        if actual != expected:
                            raise RuntimeError(f"Unexpected model ID {actual}, expected {expected}")
                        break
                except (OSError, ValueError):
                    pass
                time.sleep(2)
            else:
                raise TimeoutError(f"Startup timed out: {expected}")
            if not reference:
                prefix = Path(os.environ["INFINI_ROOT"]).resolve()
                libs = sorted({line.split()[-1] for line in Path(f"/proc/{proc.pid}/maps")
                               .read_text().splitlines()
                               if re.search(r"/(?:_infinilm|libinfini|bw_\w+)[\w.-]*\.so", line)})
                (folder / "libs.txt").write_text("\n".join(libs) + "\n")
                if not any("/_infinilm." in p for p in libs) or any(
                    not Path(p).resolve().is_relative_to(prefix) for p in libs
                ):
                    raise RuntimeError(f"Unexpected library location: {folder / 'libs.txt'}")
            yield base, port, expected
            if proc.poll() is not None or not healthy(base):
                raise RuntimeError(f"Service unhealthy after requests: {expected}")
        finally:
            shutdown(proc, reference)
    (folder / "complete").touch()


def score(key, folder, base, model):
    log = folder / "score.log"
    command = [sys.executable, str(REPO / "scripts/test_ppl_service.py"),
               "--base-url", base, "--model", model, "--model-path",
               str(Path(os.environ["MODEL_ROOT"]) / model), "--token-ids",
               "--chunk", "1024", "--timeout", "300", "--text-file", os.environ["CORPUS"]]
    execute(command, log)
    fields = dict(re.findall(r"^(windows|tokens|nll|Perplexity): ([0-9.]+)$", log.read_text(), re.M))
    tokens, windows = int(fields["tokens"]), int(fields["windows"])
    nll, ppl = float(fields["nll"]), float(fields["Perplexity"])
    if (windows, tokens) != PPL_COUNTS[key] or not math.isclose(
        math.exp(nll / tokens), ppl, rel_tol=0, abs_tol=0.000051
    ):
        raise ValueError(f"Unexpected PPL counts or score: {log}")
    (folder / "ppl.json").write_text(json.dumps(
        dict(model=key, windows=windows, tokens=tokens, nll=nll, ppl=ppl), indent=2
    ))


def run(args, plan):
    out = args.output
    image = Path(os.environ["BUS_JPEG"])
    models = Path(os.environ["MODEL_ROOT"])
    if args.ppl:
        verify(Path(os.environ["CORPUS"]).read_bytes())
    if args.smoke or "videonsa" in plan["performance"]:
        require(image)
    if args.performance:
        for key, asset in (("fm9g", "fm9g/model.safetensors.index.json"),
                           ("fm9g", "fm9g-tokenizer/tokenizer.json"),
                           ("videonsa", "videonsa/chat_template.jinja")):
            if key in plan["performance"]:
                require(Path(os.environ["BW_ASSETS"]) / asset)
    for key in plan["smoke"]:
        folder = out / "smoke" / key
        with service(key, folder, args.startup_timeout) as (base, _, _):
            smoke.talk(key, base, folder, image)
    for key in plan["ppl"]:
        folder = out / "ppl" / key
        with service(key, folder, args.startup_timeout) as (base, _, model):
            score(key, folder, base, model)
    for run_id in range(1, plan["rounds"] + 1):
        for key in plan["performance"]:
            case = out / f"round-{run_id}" / key
            for side in ("vllm", "infinilm"):
                folder = case / (side + "-service")
                with service(key, folder, args.startup_timeout, side == "vllm") as (_, port, name):
                    cmd = [sys.executable, str(ROOT / "bench.py"), key,
                           str(models / smoke.PROFILES[key] / "tokenizer.json"), str(case / side),
                           "--port", str(port), "--expected-model", name,
                           "--short-repeats", str(args.short_repeats)]
                    if key == "videonsa":
                        cmd.extend(["--image", str(image)])
                    execute(cmd, folder / "bench.log")
                    if key == "qwen3-30b" and side == "infinilm":
                        execute([sys.executable, str(ROOT / "tests/shared_prefix.py"),
                                 str(case / side), "--port", str(port)], folder / "prefix.log")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for mode in ("all", "smoke", "ppl", "performance"):
        parser.add_argument("--" + mode, action="store_true")
    parser.add_argument("--models", nargs="+", choices=list(BASELINES),
                        help="Restrict only the performance stage")
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--short-repeats", type=int, default=5)
    parser.add_argument("--startup-timeout", type=int, default=1800)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.all:
        args.smoke = args.ppl = args.performance = True
    if not (args.smoke or args.ppl or args.performance):
        parser.error("Select --all or at least one stage")
    if args.models and (not args.performance or len(set(args.models)) != len(args.models)):
        parser.error("--models requires performance and unique keys")
    if args.rounds < 1 or args.short_repeats < 0 or args.startup_timeout < 1:
        parser.error("Invalid round count, repeat count or timeout")
    if not __debug__ or os.getenv("PYTHONOPTIMIZE") not in (None, "", "0"):
        parser.error("Python assertions must be enabled for the benchmark client")
    out = args.output = args.output.absolute()
    out.mkdir(parents=True, exist_ok=False)
    prefix = Path(os.environ["INFINI_ROOT"])
    extension, = (prefix / "python").glob("_infinilm.*.so")
    shutil.copyfile(Path(os.environ["BW_ASSETS"]) / "manifest.json", out / "assets.json")
    plan = dict(
        smoke=list(smoke.PROFILES) if args.smoke else [],
        ppl=list(PPL_COUNTS) if args.ppl else [],
        performance=(args.models or list(BASELINES)) if args.performance else [],
        rounds=args.rounds, short_repeats=args.short_repeats,
        host=socket.gethostname(), extension_sha256=digest(extension),
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
        tail_replay=os.getenv("BW_REPLAY_TAIL") or "1",
    )
    (out / "run.json").write_text(json.dumps(plan, indent=2))

    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"Signal {signum}")

    signal.signal(signal.SIGTERM, interrupt)
    try:
        run(args, plan)
    except BaseException as exc:
        (out / "error.txt").write_text(str(exc))
        summarize(out)
        raise
    return summarize(out)


if __name__ == "__main__":
    raise SystemExit(main())
