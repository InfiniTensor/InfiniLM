"""Black-box Qwen3-0.6B HTTP qualification. See docs/native-serving-v2.md for flags."""

import argparse
import concurrent.futures
import http.client
import json
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--deadline-only", action="store_true")
    parser.add_argument(
        "--model-boundary",
        type=int,
        metavar="CONTEXT",
        help="Test the configured model context with radix enabled and sufficient KV",
    )
    args = parser.parse_args()

    def open_request(body):
        c = http.client.HTTPConnection("127.0.0.1", args.port, timeout=90)
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        c.request(
            "POST", "/v1/chat/completions", data, {"Content-Type": "application/json"}
        )
        return c

    def post(body, status=200):
        c = open_request(body)
        try:
            r = c.getresponse()
            raw = r.read()
            assert r.status == status, (r.status, status, raw[:200])
            if r.headers.get_content_type() == "text/event-stream":
                return raw.decode()
            return json.loads(raw)
        finally:
            c.close()

    def tokens(n, out, **opts):
        return dict(prompt=" a" * n, max_tokens=out, ignore_eos=True, **opts)

    def health():
        c = http.client.HTTPConnection("127.0.0.1", args.port, timeout=5)
        try:
            c.request("GET", "/health")
            r = c.getresponse()
            assert r.status == 200
            return json.loads(r.read())["stats"]
        finally:
            c.close()

    def wait(label, predicate):
        until = time.monotonic() + 8
        while time.monotonic() < until:
            stats = health()
            if predicate(stats):
                return stats
            time.sleep(0.025)
        raise AssertionError((label, stats))

    pool = health()["free_blocks"]

    if args.model_boundary:
        limit = args.model_boundary
        start = health()["prefill_tokens"]
        first = post(tokens(limit - 1, 1))
        second = post(tokens(limit - 1, 1))
        assert first["usage"]["prompt_tokens"] == limit - 1
        assert first["choices"] == second["choices"]
        computed = health()["prefill_tokens"] - start
        assert limit - 1 < computed < 2 * (limit - 1), computed
        post(tokens(limit, 1), 400)
        # Fill with a disjoint prefix to force eviction of unreferenced pages.
        peer = post(dict(prompt=" b" * (limit - 1), max_tokens=1, ignore_eos=True))
        assert peer["usage"]["prompt_tokens"] == limit - 1
        assert post(tokens(4, 2))["usage"]["completion_tokens"] == 2
        wait(
            "idle after eviction",
            lambda s: not s["waiting_requests"] and not s["running_requests"],
        )
        print(
            "model boundary, prefix reuse, eviction and recovery OK",
            limit,
            computed,
            flush=True,
        )
        return

    def recovery(label):
        assert post(tokens(5, 2))["usage"]["completion_tokens"] == 2
        stats = wait(
            label,
            lambda s: (
                s["free_blocks"] == pool
                and not s["running_requests"]
                and not s["waiting_requests"]
            ),
        )
        print(
            label,
            "OK",
            {k: stats[k] for k in ("free_blocks", "preemptions", "graph_decode_steps")},
            flush=True,
        )

    if args.deadline_only:
        c = http.client.HTTPConnection("127.0.0.1", args.port, timeout=60)
        try:
            c.putrequest("POST", "/v1/chat/completions")
            c.putheader("Content-Length", "1000")
            c.endheaders(b"{")
            r = c.getresponse()
            assert r.status == 504, r.status
            r.read()
        finally:
            c.close()
        recovery("partial-upload deadline")
        post(tokens(32, 14000), 504)
        recovery("nonstream deadline")
        data = post(tokens(32, 14000, stream=True))
        assert '"code": 504' in data and data.endswith("data: [DONE]\n\n")
        recovery("stream deadline")
        return

    for body, status in [
        (b"{", 400),
        (b"[]", 400),
        ({"prompt": ""}, 400),
        (tokens(1, 2**31 - 1), 400),
        (tokens(41000, 1), 400),
        (tokens(16384, 2), 400),
        (b"x" * (1024**2 + 1), 413),
    ]:
        post(body, status)
    recovery("invalid, oversized body, context and KV overflow")

    # Exactly the pool boundary: the final sampled token does not itself need KV.
    u = post(tokens(16384, 1))["usage"]
    assert (u["prompt_tokens"], u["completion_tokens"]) == (16384, 1), u
    recovery("16384-token context, exact-fit cache")

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as workers:
        start = health()["preemptions"]
        futures = [
            workers.submit(post, tokens(n, out))
            for n, out in [(8070, 350), (8071, 350), (13, 12), (17, 9)]
        ]
        for future, out in zip(futures, [350, 350, 12, 9]):
            assert future.result()["usage"]["completion_tokens"] == out
        assert health()["preemptions"] == start, (
            "fixed-length requests should wait for KV"
        )
    recovery("mixed long/short concurrent, fixed-length admission")

    for cycle in range(3):
        # Both long-lived streams must fit the 16K budget simultaneously.
        live = [open_request(tokens(24, 7000)) for _ in range(2)]
        wait("two running", lambda s: s["running_requests"] == 2)
        queued = [open_request(tokens(17, 1000)) for _ in range(3)]
        wait("three waiting", lambda s: s["waiting_requests"] == 3)
        post(tokens(3, 1), 429)
        for c in queued:
            c.close()
        wait(
            "disconnect while queued",
            lambda s: not s["waiting_requests"] and s["running_requests"] == 2,
        )
        c = open_request(tokens(8, 1000, stream=True))
        response = c.getresponse()
        assert response.status == 200
        wait("queued SSE", lambda s: s["waiting_requests"] == 1)
        response.close()
        c.close()
        wait(
            "queued SSE disconnected before first token",
            lambda s: not s["waiting_requests"] and s["running_requests"] == 2,
        )
        for c in live:
            c.close()
        recovery(f"overload, waiting and running disconnect cycle {cycle + 1}")

    c = open_request(tokens(64, 14000, stream=True))
    response = c.getresponse()
    assert response.status == 200 and response.readline().startswith(b"data:")
    response.close()
    c.close()
    recovery("SSE disconnect after first chunk")


if __name__ == "__main__":
    main()
