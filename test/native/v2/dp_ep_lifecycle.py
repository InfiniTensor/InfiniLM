"""Opt-in full-weight DP+EP cancellation and injected collective error probe."""

import argparse
import time

from infinilm.v2.server.inference_server import NativeServer, parse_args


def run(engine):
    initial = engine.stats()["free_blocks"]
    # The scheduler cannot admit the queued row before the in-flight step ends.
    engine.submit("in-flight", [1003] * 4096, 64, [], True)
    deadline = time.monotonic() + 60
    while engine.stats()["admission_to_schedule_count"] == 0:
        if time.monotonic() > deadline:
            raise TimeoutError("no active batch")
        time.sleep(0.001)
    engine.submit("queued", [1001] * 99, 64, [], True)
    engine.submit("survivor", [1002] * 129, 12, [], True)
    assert engine.abort("queued")
    assert engine.abort("in-flight")
    terminal = {}
    while len(terminal) < 3:
        if time.monotonic() > deadline:
            raise TimeoutError(terminal)
        for event in engine.poll(64, 200):
            key = event["request_id"]
            assert key not in terminal, event
            if key != "survivor":
                assert event["token_id"] < 0, event
            if event["finished"]:
                terminal[key] = event["finish_reason"]
    assert terminal == {
        "in-flight": "abort",
        "queued": "abort",
        "survivor": "length",
    }, terminal
    assert not engine.abort("queued")
    engine.submit("next", [1002] * 129, 1, [], True)
    events = engine.poll(64, 10000)
    assert (
        len(events) == 1 and events[0]["request_id"] == "next" and events[0]["finished"]
    ), events
    stats = engine.stats()
    assert (
        stats["free_blocks"] == initial
        and not stats["running_requests"]
        and not stats["waiting_requests"]
    ), stats
    print("CANCEL_OK", terminal, "pages restored", initial)


def fail(engine):
    engine.submit("fault", [1002] * 64, 3, [], True)
    try:
        engine.poll(64, 30000)
    except RuntimeError as error:
        assert "sparse EP pack failed" in str(error), error
        print("POLL_FAILURE", error)
        try:
            engine.submit("after", [1003], 1, [], True)
        except RuntimeError:
            print("REJECTED_AFTER_FAILURE")
            return
    raise AssertionError("expected a persistent engine failure")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--expect-failure", action="store_true")
    args, flags = parser.parse_known_args()
    engine = NativeServer(
        parse_args(flags + ["--disable-radix-cache", "--disable-cuda-graph"])
    ).engine
    engine.start()
    try:
        (fail if args.expect_failure else run)(engine)
    finally:
        engine.close()
