"""Start one BW1000 service per profile and save its responses and log."""
import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROFILES = {
    "fm9g": "FM9G_80B_SFT_MHA_qwen2",
    "qwen3-30b": "Qwen3-30B-A3B-Instruct-2507",
    "qwen3-235b": "Qwen3-235B-A22B-Instruct-2507",
    "mamba": "state-spaces_mamba-1.4B",
    "videonsa": "Enxin_VideoNSA",
    "fm8": "FM9G_80B_SFT_MHA_qwen2_w8a8",
    "q2358": "Qwen3-235B-A22B-Channel-INT8-w8a8",
    "ds": "hygon_DeepSeek-V4-Flash-Channel-INT8-w8a8",
}
SPECS = json.loads((ROOT / "requests.json").read_text())
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def request(url, body=None):
    req = urllib.request.Request(url)
    if body is not None:
        req.add_header("Content-Type", "application/json")
        req.data = json.dumps(body).encode()
    with HTTP.open(req, timeout=5 if body is None else 900) as response:
        return json.load(response)


def w8a8(key, base, out):
    model = PROFILES[key]
    results = []
    history = []
    for name, prompt, limit, expected in [
        ("capital-zh", "中国的首都是哪里？请用一句话回答。", 128, "北京"),
        ("follow-up", "这座城市有哪些著名景点？请只列出三个。", 160, None),
        ("apples", "小明原来有 17 个苹果，又买了 25 个，送给朋友 6 个。现在还有几个？请写出算式和结果。", 192, "36"),
        ("capital-en", "What is the capital of France? Answer with one complete English sentence.", 128, "Paris"),
    ]:
        messages = history if name == "follow-up" else []
        messages = messages + [{"role": "user", "content": prompt}]
        body = dict(model=model, messages=messages, temperature=0, stream=False, max_tokens=limit)
        if key == "q2358":
            body["chat_template_kwargs"] = {"enable_thinking": False}
        choice = request(base + "/v1/chat/completions", body)["choices"][0]
        text = choice["message"]["content"].split("</think>")[-1].strip()
        if name == "capital-zh":
            history = messages + [{"role": "assistant", "content": text}]
        ok = bool(text) and (not expected or expected in text)
        results.append(dict(name=name, text=text, expect=expected, ok=ok, finish=choice["finish_reason"]))
        print(name, text, flush=True)
    status = "PASS" if all(row["ok"] for row in results) else "FAIL"
    report = dict(model=model, status=status, results=results)
    (out / "talk.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))


def talk(key, base, out, image):
    if key in SPECS:
        spec = SPECS[key]
        cases = spec["requests"]
        for case in cases:
            if "image" in case:
                case["image"] = str(image)
        env = dict(os.environ, SERVED=PROFILES[key], BW_API=base + "/v1", LOGDIR=str(out),
                   TALK_MODE=spec["mode"], GATE=spec["gate"], TALK_CASES=json.dumps(cases),
                   NO_PROXY="127.0.0.1", no_proxy="127.0.0.1")
        subprocess.run([sys.executable, str(ROOT / "client/talk.py")], env=env, check=True)
    else:
        w8a8(key, base, out)
    report = json.loads((out / "talk.json").read_text())
    if (report["status"] != "PASS" or len(report["results"]) != 4
            or any("error" in r or not r.get("text", "").strip() for r in report["results"])):
        raise RuntimeError(f"Check {out / 'talk.json'}")


def idle():
    output = subprocess.check_output(["rocm-smi", "--showmeminfo", "vram"], text=True)
    used = [int(line.split()[-1]) for line in output.splitlines() if "vram Total Used Memory (MiB)" in line]
    return len(used) == 8 and max(used) <= 128


def check(key, args):
    out = args.output / key
    out.mkdir(parents=True, exist_ok=False)
    base = f"http://127.0.0.1:{args.port}"
    if not idle():
        raise RuntimeError("Expected eight idle BW1000 devices")
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", args.port))
    script = ROOT / ("serve.sh" if key in SPECS else "serve_w8a8.sh")
    print(time.strftime("%F %T"), "START", key, flush=True)
    with (out / "server.log").open("w") as log:
        proc = subprocess.Popen(["bash", str(script), key, str(args.port)], stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + args.startup_timeout
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited. Inspect {out / 'server.log'}")
                try:
                    if request(base + "/health")["status"] == "healthy":
                        break
                except (OSError, urllib.error.URLError):
                    pass
                time.sleep(2)
            else:
                raise TimeoutError(f"Startup timed out: {key}")
            actual = request(base + "/v1/models")["data"][0]["id"]
            if actual != PROFILES[key]:
                raise RuntimeError(f"Unexpected model: {actual}")
            print(time.strftime("%F %T"), "READY", actual, flush=True)
            talk(key, base, out, args.image)
            if request(base + "/health")["status"] != "healthy":
                raise RuntimeError("Service unhealthy after requests")
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=180)
    if proc.returncode not in (0, -15):
        raise RuntimeError(f"Unexpected exit {proc.returncode} for {key}")
    for _ in range(60):
        if idle():
            print(time.strftime("%F %T"), "PASS", key, flush=True)
            return
        time.sleep(2)
    raise RuntimeError("Device memory still in use")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New result directory per run")
    parser.add_argument("keys", nargs="+", choices=PROFILES)
    parser.add_argument("--port", type=int, default=21929)
    parser.add_argument("--startup-timeout", type=int, default=1800, help="Seconds per model")
    parser.add_argument("--image", type=Path, help="Bus JPEG for VideoNSA")
    args = parser.parse_args()
    if "videonsa" in args.keys and (not args.image or not args.image.is_file()):
        parser.error("VideoNSA requires --image")
    for key in args.keys:
        check(key, args)
