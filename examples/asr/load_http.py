import concurrent.futures
import sys
import time
from pathlib import Path

import requests

audio = [
    Path("FireRedASR2S-main/assets/hello_" + x + ".wav").read_bytes()
    for x in ("zh", "en")
]
url = "http://127.0.0.1:" + sys.argv[1] + "/transcribe"


def request(i):
    t = time.perf_counter()
    r = requests.post(url, data=audio[i % 2], timeout=120)
    r.raise_for_status()
    text = r.json()["text"].lower()
    assert ("你好" if i % 2 == 0 else "speech") in text, (i, text)
    return time.perf_counter() - t


for b in (1, 8, 32, 64):
    with concurrent.futures.ThreadPoolExecutor(b) as pool:
        t = time.perf_counter()
        times = sorted(pool.map(request, range(b)))
        print(
            b, len(times), time.perf_counter() - t, times[b // 2], times[int(0.95 * b)]
        )
