"""Score a synthetic meeting, including timing and chunk coverage, over HTTP."""

import sys
import time
from pathlib import Path

import requests
import soundfile as sf

reference = (
    "Good morning everyone. The project meeting starts at nine. Please review the budget today. "
    "I will send the report on Friday. The next meeting is on Monday. "
    "今天的会议讨论项目进度。请大家星期五提交报告。"
)


def normalize(text):
    return "".join(c for c in text.lower() if c.isalnum())


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b, 1):
            nxt.append(min(nxt[-1] + 1, row[j] + 1, row[j - 1] + (x != y)))
        row = nxt
    return row[-1]


for name, copies in [("meeting.wav", 1), ("meeting_long.wav", 4)]:
    body = Path(name).read_bytes()
    duration = sf.info(name).duration
    t = time.perf_counter()
    r = requests.post(
        "http://127.0.0.1:" + sys.argv[1] + "/transcribe", data=body, timeout=120
    )
    elapsed = time.perf_counter() - t
    r.raise_for_status()
    result = r.json()
    cursor = 0
    for seg in result["segments"]:
        assert (
            abs(cursor - seg["start"]) < 0.001
            and seg["end"] > cursor
            and seg["text"].strip()
        )
        cursor = seg["end"]
    assert abs(cursor - duration) < 0.001
    ref, hyp = normalize(reference) * copies, normalize(result["text"])
    print(
        "keyword counts",
        {term: hyp.count(term) for term in ["friday", "monday", "报告"]},
        "expected",
        copies,
    )
    errors = distance(ref, hyp)
    print(
        name,
        len(result["segments"]),
        duration,
        elapsed,
        elapsed / duration,
        errors,
        len(ref),
        errors / len(ref),
        hyp,
    )
