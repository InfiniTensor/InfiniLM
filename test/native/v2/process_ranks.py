"""Single-node V2 rank integration check. Pass normal V2 server flags.

For example: python test/native/v2/process_ranks.py --model QWEN2_PATH
--device hygon --tp 2 --rank-executor process --cuda-graph-bs-decode 1 2 4
--cuda-graph-backend-decode full --max-running-requests 4 --max-total-tokens 4096
Use --kill-rank to test fail-stop after the normal checks.
"""

import argparse
import time

from infinilm.modeling_utils import load_model_state_dict_by_file
from infinilm.v2.server.inference_server import NativeModelEngine, parse_args
from transformers import AutoTokenizer


def run(engine, prompt, count, length, *, stop=None, cancel=False):
    pending = set(range(count))
    tokens = [[] for _ in pending]
    for i in range(count):
        engine.submit(
            str(i), prompt, length, [] if stop is None else [stop], stop is None
        )
    deadline = time.monotonic() + 90
    while pending:
        if time.monotonic() > deadline:
            raise TimeoutError(f"waiting for {pending}")
        for event in engine.poll(128, 100):
            i = int(event["request_id"])
            assert i in pending
            if event["token_id"] >= 0:
                tokens[i].append(event["token_id"])
                if cancel and i == 0 and len(tokens[i]) == 3:
                    assert engine.abort(str(i))
            if event["finished"]:
                reason = (
                    "abort"
                    if cancel and i == 0
                    else ("stop" if stop is not None else "length")
                )
                assert event["finish_reason"] == reason, event
                if reason == "length":
                    assert len(tokens[i]) == length
                pending.remove(i)
    return tokens


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--kill-rank", action="store_true")
    options, remaining = parser.parse_known_args()
    args = parse_args(remaining)
    assert args.nnodes == 1 and not args.skip_load
    assert not options.kill_rank or args.rank_executor == "process"
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompt = tokenizer("Count from 1 to 15. Use commas. 1, 2, 3, 4,").input_ids
    engine = NativeModelEngine(args)
    workers = engine._processes._workers if engine._processes else []
    try:
        if not workers:
            load_model_state_dict_by_file(engine, args.model, dtype=engine.dtype)
        engine.start()
        # One request must make progress even when every other replica is idle.
        sample = run(engine, prompt, 1, 24)[0]
        stop = next(
            (i for i in range(2, len(sample)) if sample[i] not in sample[:i]), 0
        )
        assert run(engine, prompt, 1, 30, stop=sample[stop])[0] == sample[: stop + 1]
        run(engine, prompt, 3, 48, cancel=True)
        assert run(engine, prompt, 1, 24)[0] == sample
        run(engine, prompt, max(2, args.dp_size), 32)
        stats = engine.stats()
        if args.enable_graph:
            assert stats["graph_decode_steps"] > 0, stats
        print(
            "greedy IDs:",
            sample,
            "graph steps:",
            stats["graph_decode_steps"],
            flush=True,
        )
        if options.kill_rank:
            workers[-1].kill()
            workers[-1].wait(timeout=5)
            try:
                run(engine, prompt, 1, 8)
            except RuntimeError as exc:
                print("expected rank failure:", exc)
            else:
                raise AssertionError("lost worker was not detected")
    finally:
        engine.close()
        assert all(worker.poll() is not None for worker in workers)


if __name__ == "__main__":
    main()
