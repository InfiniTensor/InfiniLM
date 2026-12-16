import io
import json
import queue
import sys
import threading
import time
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import soundfile as sf
from native import Speech
from scipy.signal import resample_poly


def split(w):
    # Long pauses often delimit speakers or languages. Split near the middle
    # of each pause so that neither decoder sees the other turn's speech.
    frame = 320
    blocks = w[: len(w) // frame * frame].reshape(-1, frame)
    quiet = (blocks**2).mean(axis=1) < 1e-6
    edges = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
    pauses = [int((a + b) * frame // 2) for a, b in edges.reshape(-1, 2) if b - a >= 35]
    start = 0
    for end in pauses:
        if end - start >= 2 * 16000 and len(w) - end >= 16000:
            yield from bounded(w, start, end)
            start = end
    yield from bounded(w, start, len(w))


def bounded(w, start, finish):
    while start < finish:
        end = min(finish, start + 24 * 16000)
        if end < finish:
            frames = w[end - 6 * 16000 : end].reshape(-1, 640)
            e = (frames**2).mean(axis=1)
            idx = int(np.argmin(np.convolve(e, np.ones(8), "valid")))
            end = end - 6 * 16000 + 640 * (idx + 4)
        yield start, end
        start = end


class Batcher:
    """One engine owner, bounded queue, and separate batches for unlike lengths."""

    def __init__(self, model):
        self.queue = queue.Queue(maxsize=128)
        self.ready = Future()
        threading.Thread(target=self.run, args=(model,), daemon=True).start()
        self.ready.result()

    def transcribe(self, w):
        item = Future()
        self.queue.put_nowait((w, item))
        return item.result()

    def run(self, model):
        try:
            engine = Speech(model, cap=16)
        except Exception as exc:
            self.ready.set_exception(exc)
            return
        self.ready.set_result(None)
        while True:
            jobs = [self.queue.get()]
            deadline = time.monotonic() + 0.006
            while len(jobs) < 16:
                try:
                    jobs.append(
                        self.queue.get(timeout=max(0, deadline - time.monotonic()))
                    )
                except queue.Empty:
                    break
            groups = {}
            for w, item in jobs:
                groups.setdefault(len(w), []).append((w, item))
            for group in groups.values():
                try:
                    rows = engine.generate([w for w, _ in group], limit=384)
                    texts = [engine.decode(row) for row in rows]
                    if len(texts) != len(group):
                        raise RuntimeError("Missing decoder rows")
                except Exception as exc:
                    for _, item in group:
                        item.set_exception(exc)
                else:
                    for (_, item), text in zip(group, texts):
                        item.set_result(text)


class Server(ThreadingHTTPServer):
    request_queue_size = 128


class Handler(BaseHTTPRequestHandler):
    def respond(self, status, body):
        buf = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(buf)))
        self.end_headers()
        self.wfile.write(buf)

    def do_GET(self):
        self.respond(200 if self.path == "/health" else 404, dict(model=name))

    def do_POST(self):
        if self.path != "/transcribe":
            return self.respond(404, {})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 128 * 1024**2:
                return self.respond(413, dict(error="invalid audio size"))
            with sf.SoundFile(io.BytesIO(self.rfile.read(size))) as f:
                if (
                    f.format != "WAV"
                    or f.channels > 8
                    or f.samplerate < 8000
                    or f.samplerate > 96000
                    or f.frames > 3600 * f.samplerate
                ):
                    raise ValueError()
                w = f.read(dtype="float32", always_2d=True).mean(1)
                if f.samplerate != 16000:
                    w = resample_poly(w, 16000, f.samplerate)
            if not np.isfinite(w).all() or len(w) < 3200:
                raise ValueError()
        except (ValueError, RuntimeError):
            return self.respond(400, dict(error="expected WAV, 0.2 to 3600 seconds"))
        segments = []
        try:
            for start, end in split(w):
                part = w[start:end]
                if len(part) < 3200 or np.max(np.abs(part)) < 0.0005:
                    continue
                text = engine.transcribe(part)
                segments.append(dict(start=start / 16000, end=end / 16000, text=text))
        except queue.Full:
            return self.respond(503, dict(error="queue full"))
        except Exception:
            import traceback

            traceback.print_exc()
            return self.respond(500, dict(error="transcription failed"))
        self.respond(
            200,
            dict(
                model=name,
                segments=segments,
                text=" ".join(s["text"] for s in segments),
            ),
        )


if __name__ == "__main__":
    name = sys.argv[1]
    engine = Batcher(name)
    Server(("127.0.0.1", int(sys.argv[2])), Handler).serve_forever()
