"""Qwen3.5 text-only integration test. Run once eager, then with --graph."""

import argparse
import json
import time
from pathlib import Path

from infinilm.modeling_utils import load_model_state_dict_by_file
from infinilm.v2.server.inference_server import NativeModelEngine, parse_args
from transformers import AutoTokenizer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--device", default="hygon")
    p.add_argument("--rank-executor", choices=("thread", "process"), default="thread")
    p.add_argument("--graph", action="store_true")
    p.add_argument("--reference", type=Path, help="Compare against an eager run")
    p.add_argument("--output", type=Path, required=True)
    opts = p.parse_args()
    tok = AutoTokenizer.from_pretrained(opts.model)
    args = parse_args(
        [
            "--model-path",
            opts.model,
            "--device",
            opts.device,
            "--rank-executor",
            opts.rank_executor,
            "--attention-backend",
            "flash-attn",
            "--num-blocks",
            "16",
            "--max-running-requests",
            "3",
            "--chunked-prefill-size",
            "128",
            "--max-prefill-tokens",
            "512",
            *(
                ["--enable-graph", "--cuda-graph-bs-decode", "1", "2", "3"]
                if opts.graph
                else []
            ),
        ]
    )
    engine = NativeModelEngine(args)
    prompts = []
    for text in (
        "What is the capital of France? Answer in one word.",
        "What is 9 plus 6? Answer with the number.",
        "Remember this code: 427. "
        + "Read the following example carefully. " * 90
        + "What was the code? Reply with the digits.",
    ):
        tokens = tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompts.append(tokens if isinstance(tokens, list) else tokens["input_ids"])
    eos = [tok.eos_token_id]

    def wave(order, cancel=False):
        # Reuse the same external IDs with different prompts, even after an abort.
        live = set(range(len(order)))
        outputs = [[] for _ in order]
        for i, prompt in enumerate(order):
            engine.submit(str(i), prompts[prompt], 64 if cancel else 16, eos, cancel)
        deadline = time.monotonic() + 120
        while live:
            assert time.monotonic() < deadline, live
            for event in engine.poll(128, 100):
                i = int(event["request_id"])
                assert i in live, event
                if event["token_id"] >= 0:
                    outputs[i].append(event["token_id"])
                    if cancel and i == 0 and len(outputs[i]) == 2:
                        assert engine.abort(str(i))
                if event["finished"]:
                    reason = (
                        "abort" if cancel and i == 0 else "length" if cancel else "stop"
                    )
                    assert event["finish_reason"] == reason, event
                    live.remove(i)
        assert engine.stats()["free_blocks"] == 16
        return outputs

    try:
        if opts.rank_executor == "thread":
            load_model_state_dict_by_file(engine, opts.model, dtype=engine.dtype)
        engine.start()
        single = [wave([i])[0] for i in range(3)]
        print("Answers:", tok.batch_decode(single))
        if opts.reference:
            expected = json.loads(opts.reference.read_text())["single"]
            assert single == expected, (single, expected)
        for order in ([2, 0, 1], [1, 2, 0, 1]):
            assert wave(order) == [single[i] for i in order]
        wave([0, 1, 2], cancel=True)
        assert wave([2, 1, 0]) == list(reversed(single))
        stats = engine.stats()
        if opts.graph:
            assert stats["graph_decode_steps"] > 0, stats
        else:
            assert stats["graph_decode_steps"] == 0, stats
        opts.output.write_text(json.dumps({"single": single, "stats": stats}))
    finally:
        engine.close()


if __name__ == "__main__":
    main()
