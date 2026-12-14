"""Real-weight, greedy token parity across full and cached/chunked prefill.

Run from the repository root: python test/native/v2/eager_parity.py --model MODEL
"""

import argparse
import os
import time
from types import SimpleNamespace

from infinilm.modeling_utils import load_model_state_dict_by_file
from infinilm.v2.server.inference_server import NativeModelEngine


def run(model, chunk, prefix, tp, pressure=False, graph=False, device="nvidia"):
    page_size = 64 if device == "hygon" else 256
    args = SimpleNamespace(
        model=model,
        device=device,
        tp=tp,
        num_blocks=(1024 if pressure else 4096) // page_size,
        block_size=page_size,
        max_batch_size=4,
        enable_graph=graph,
        cuda_graph_max_bs_decode=None,
        attn="flash-attn",
        max_num_batched_tokens=2048,
        disable_prefix_caching=not prefix,
        schedule_policy="fcfs",
        chunked_prefill_size=chunk,
    )
    engine = NativeModelEngine(args)
    load_model_state_dict_by_file(engine, model, dtype=engine.dtype)
    engine.start()
    prompt = [100, 101, 102] * 170

    def drain(ids):
        import time

        deadline = time.monotonic() + 60
        out = {i: [] for i in ids}
        reasons = {}
        while len(reasons) < len(ids):
            assert time.monotonic() < deadline, reasons
            for event in engine.poll(256, 100):
                rid = event["request_id"]
                assert rid not in reasons, ("post-terminal event", event)
                if event["token_id"] >= 0:
                    out[rid].append(event["token_id"])
                if event["finished"]:
                    reasons[rid] = event["finish_reason"]
        return out, reasons

    try:
        for i in range(3):
            # Keep testing actual retraction with elastic admission, but no stop IDs.
            engine.submit(str(i), prompt + [103 + i], 8, [], not pressure)
        tokens, reasons = drain(["0", "1", "2"])
        assert list(reasons.values()) == ["length"] * 3
        engine.submit("eos", prompt + [103], 8, [tokens["0"][0]], False)
        out, reasons = drain(["eos"])
        assert out["eos"] == tokens["0"][:1] and reasons["eos"] == "stop"
        engine.submit("later", prompt + [103], 8, [tokens["0"][1]], False)
        out, reasons = drain(["later"])
        stop = tokens["0"].index(tokens["0"][1]) + 1
        assert reasons["later"] == "stop" and out["later"] == tokens["0"][:stop]
        engine.submit("abort", prompt, 100, [], True)
        assert engine.abort("abort")
        _, reasons = drain(["abort"])
        assert reasons["abort"] == "abort"
        engine.submit("live", prompt + [104], 128, [], True)
        deadline = time.monotonic() + 60
        seen = 0
        while seen < 3:
            assert time.monotonic() < deadline
            for event in engine.poll(16, 100):
                assert not event["finished"]
                seen += 1
        engine.submit("survivor", prompt + [105], 8, [], True)
        assert engine.abort("live")
        out, reasons = drain(["live", "survivor"])
        assert reasons["live"] == "abort"
        assert out["survivor"] == tokens["2"] and reasons["survivor"] == "length"
        engine.submit("live", prompt + [103], 8, [], True)
        out, _ = drain(["live"])
        assert out["live"] == tokens["0"]
        # Same external ID, different prompt and first generated token. Allow EOS
        # but choose an impossible ID so that both ticket slots become warm.
        before = engine.stats()
        engine.submit("live", prompt + [105], 8, [-1], False)
        out, reasons = drain(["live"])
        assert out["live"] == tokens["2"] and reasons["live"] == "length"
        after = engine.stats()
        if "INFINILM_V2_DISABLE_TICKETS" not in os.environ:
            assert (
                after["lookahead_submitted_tokens"]
                > before["lookahead_submitted_tokens"]
            )
            if graph:
                assert after["graph_decode_steps"] > before["graph_decode_steps"]
            else:
                assert (
                    after["ticket_resident_table_hits"]
                    > before["ticket_resident_table_hits"]
                )
        engine.submit("repeat", prompt + [103], 8, [], True)
        out, _ = drain(["repeat"])
        assert out["repeat"] == tokens["0"]
        # Keep both requests on already-owned pages. Make EOS occur during
        # decode, not at the known length boundary or on the prefill token.
        short = prompt[:120]
        engine.submit("ref", short + [103], 16, [], True)
        engine.submit("peer-ref", short + [104], 16, [], True)
        ref, _ = drain(["ref", "peer-ref"])
        eos = next(t for t in ref["ref"][1:12] if t != ref["ref"][0])
        before = engine.stats()
        engine.submit("peer", short + [104], 16, [], True)
        engine.submit("stop", short + [103], 16, [eos], False)
        out, reasons = drain(["peer", "stop"])
        assert out["stop"] == ref["ref"][: ref["ref"].index(eos) + 1]
        assert out["peer"] == ref["peer-ref"]
        assert reasons == {"stop": "stop", "peer": "length"}
        after = engine.stats()
        if "INFINILM_V2_DISABLE_TICKETS" not in os.environ:
            assert (
                after["lookahead_discarded_tokens"]
                - before["lookahead_discarded_tokens"]
                == 1
            )
        if not prefix:
            assert after["free_blocks"] == args.num_blocks
        tokens.update(ref)
        assert engine.stats()["running_requests"] == 0
        if pressure:
            assert engine.stats()["preemptions"] > 0, engine.stats()

        first_turn = [200, 201, 202] * 170 + [203]  # 511 tokens
        engine.submit("turn-1", first_turn, 8, [], True)
        reply, _ = drain(["turn-1"])
        followup = first_turn + reply["turn-1"] + [204, 205]
        before = engine.stats()["prefill_tokens"]
        engine.submit("turn-2", followup, 8, [], True)
        answer, _ = drain(["turn-2"])
        # The second page ends on a generated token; prompt-only caching hits one page.
        assert engine.stats()["prefill_tokens"] - before == len(followup) - (
            512 if prefix else 0
        )
        tokens.update(reply)
        tokens.update(answer)
        return tokens
    finally:
        engine.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--device", choices=("nvidia", "hygon"), default="nvidia")
    parser.add_argument("--graph", action="store_true")
    args = parser.parse_args()
    os.environ["INFINILM_V2_DISABLE_TICKETS"] = "1"
    reference = run(args.model, 0, False, args.tp, device=args.device)
    del os.environ["INFINILM_V2_DISABLE_TICKETS"]
    assert reference == run(
        args.model, 256, True, args.tp, graph=args.graph, device=args.device
    )
    assert reference == run(
        args.model,
        256,
        False,
        args.tp,
        pressure=True,
        graph=args.graph,
        device=args.device,
    )
    print("PASS: mixed requests, chunk parity, shared prefix, EOS, abort, reuse")
