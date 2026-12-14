"""Run in fresh processes with and without --graph. Compare token digests."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

from infinilm.modeling_utils import load_model_state_dict_by_file
from infinilm.v2.server.inference_server import NativeModelEngine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--rows", type=int, default=4)
    parser.add_argument("--prompt-tokens", type=int, default=32)
    parser.add_argument(
        "--attn", choices=["flash-attn", "paged-attn"], default="flash-attn"
    )
    parser.add_argument("--num-blocks", type=int, default=64)
    parser.add_argument("--output", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--require-extend", action="store_true")
    parser.add_argument("--mixed-probe", action="store_true")
    parser.add_argument("--require-piecewise", action="store_true")
    parser.add_argument("--padded-full", action="store_true")
    parser.add_argument("--piecewise-tokens", nargs="+", type=int)
    parser.add_argument("--probe-tokens", type=int, default=16)
    parser.add_argument("--dump-tokens", type=Path)
    args = parser.parse_args()
    engine = NativeModelEngine(
        SimpleNamespace(
            model=args.model,
            device="nvidia",
            tp=args.tp,
            num_blocks=args.num_blocks,
            block_size=256,
            max_batch_size=args.rows,
            enable_graph=args.graph,
            cuda_graph_max_bs_decode=None,
            piecewise_cuda_graph_tokens=args.piecewise_tokens,
            prefill_cuda_graph_backend="full" if args.padded_full else "piecewise",
            attn=args.attn,
            max_num_batched_tokens=2048,
            disable_prefix_caching=True,
            schedule_policy="fcfs",
            chunked_prefill_size=max(256, args.probe_tokens),
        )
    )
    load_model_state_dict_by_file(engine, args.model, dtype=engine.dtype)
    engine.start()
    runs = []
    digest = hashlib.sha256()
    samples = []

    def burst(count, length, prompt_size):
        start = time.monotonic()
        output = [[] for _ in range(count)]
        pending = set(range(count))
        for i in pending:
            prompt = ([100 + i, 101] * ((prompt_size + 1) // 2))[:prompt_size]
            engine.submit(str(i), prompt, length, [], True)
        while pending:
            if time.monotonic() - start > 120:
                raise TimeoutError("V2 graph burst timed out")
            for event in engine.poll(128, 100):
                i = int(event["request_id"])
                assert i in pending, event
                if event["token_id"] >= 0:
                    output[i].append(event["token_id"])
                if event["finished"]:
                    assert event["finish_reason"] == "length", event
                    pending.remove(i)
        elapsed = time.monotonic() - start
        assert all(len(row) == length for row in output)
        digest.update(json.dumps(output).encode())
        samples.append(output)
        return elapsed

    try:
        burst(1, 4, args.probe_tokens)
        burst(args.rows, 8, 32)
        if args.mixed_probe:
            # Replay the same full chunk twice, the second time with cached KV.
            burst(1, 4, 2 * max(256, args.probe_tokens) + 11)
            # Change context lengths and live cache pages under the same 2:16
            # descriptor: one continuing decode plus 15 fresh query tokens.
            for prompt_len in (37, 259):
                engine.submit("a", [99] * prompt_len, 48, [], True)
                out = {"a": [], "b": []}
                pending = {"a"}
                accepted = False
                deadline = time.monotonic() + 90
                while pending:
                    assert time.monotonic() < deadline
                    for event in engine.poll(8, 100):
                        key = event["request_id"]
                        assert key in pending
                        if event["token_id"] >= 0:
                            out[key].append(event["token_id"])
                        if key == "a" and len(out["a"]) == 3 and not accepted:
                            engine.submit("b", [98] * 15, 12, [], True)
                            pending.add("b")
                            accepted = True
                        if event["finished"]:
                            assert event["finish_reason"] == "length"
                            pending.remove(key)
                assert len(out["a"]) == 48 and len(out["b"]) == 12
                digest.update(json.dumps(out).encode())
                samples.append(out)
        for _ in range(args.rounds):
            runs.append(burst(args.rows, args.output, args.prompt_tokens))
        stats = engine.stats()
        if args.dump_tokens:
            args.dump_tokens.write_text(json.dumps(samples))
        if args.graph:
            assert stats["graph_decode_steps"] > 0, stats
        if args.require_extend:
            assert stats["graph_extend_steps"] >= (3 if args.mixed_probe else 1), stats
        if args.padded_full:
            assert stats["padded_prefill_steps"] > 0, stats
            if args.mixed_probe:
                assert stats["padded_mixed_steps"] >= 2, stats
        if args.require_piecewise:
            assert stats["piecewise_prefill_steps"] > 0, stats
            assert stats["piecewise_mixed_steps"] >= 2, stats
        print(
            json.dumps(
                dict(
                    output_sha256=digest.hexdigest(),
                    seconds=runs,
                    output_tps=args.output * args.rows * args.rounds / sum(runs),
                    decode_hits=stats["graph_decode_steps"],
                    extend_hits=stats["graph_extend_steps"],
                    piecewise_prefill=stats["piecewise_prefill_steps"],
                    padded_prefill=stats["padded_prefill_steps"],
                    padded_mixed=stats["padded_mixed_steps"],
                    piecewise_mixed=stats["piecewise_mixed_steps"],
                )
            ),
            flush=True,
        )
    finally:
        engine.close()


if __name__ == "__main__":
    main()
