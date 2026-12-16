"""Send WAV bytes to a running localhost speech service."""

import concurrent.futures
import sys
import time
from pathlib import Path

import requests


def check(port):
    url = f"http://127.0.0.1:{port}"
    print(requests.get(url + "/health", timeout=5).json())

    def post(path):
        t = time.perf_counter()
        r = requests.post(
            url + "/transcribe", data=Path(path).read_bytes(), timeout=240
        )
        print(path, r.status_code, round(time.perf_counter() - t, 3), r.text[:1200])
        r.raise_for_status()
        x = r.json()
        assert x["text"] and x["segments"]
        return x

    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        zh, en = pool.map(
            post,
            [
                "FireRedASR2S-main/assets/hello_" + lang + ".wav"
                for lang in ("zh", "en")
            ],
        )
    print("EN_LITERAL_HELLO", "hello" in en["text"].lower())
    assert "你好" in zh["text"] and "speech" in en["text"].lower()
    assert (
        requests.post(url + "/transcribe", data=b"bad wav", timeout=5).status_code
        == 400
    )
    short = post("meeting.wav")
    long = post("meeting_long.wav")
    assert len(long["segments"]) >= 3
    print("PASS", short["text"])


if __name__ == "__main__":
    check(sys.argv[1])
