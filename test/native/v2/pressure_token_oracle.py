"""Compare complete greedy trajectories across isolated and retracted 8k rows."""

import argparse
import json
import time
from pathlib import Path

from infinilm.modeling_utils import load_model_state_dict_by_file
from infinilm.v2.server.inference_server import NativeModelEngine, parse_args
from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--graph", action="store_true")
    parser.add_argument("--mem-fraction-static", type=float)
    parser.add_argument(
        "--transformers",
        action="store_true",
        help="Independently check the saved pressure-run IDs with teacher forcing",
    )
    cli = parser.parse_args()
    flags = [
        "--model",
        cli.model,
        "--num-blocks",
        "64",
        "--page-size",
        "256",
        "--max-running-requests",
        "2",
        "--max-prefill-tokens",
        "512",
        "--chunked-prefill-size",
        "512",
        "--disable-radix-cache",
    ]
    if cli.mem_fraction_static is not None:
        flags += ["--mem-fraction-static", str(cli.mem_fraction_static)]
    if cli.graph:
        flags += [
            "--enable-graph",
            "--cuda-graph-max-bs-decode",
            "2",
            "--prefill-cuda-graph-backend",
            "full",
            "--prefill-cuda-graph-tokens",
            "512",
        ]
    tok = AutoTokenizer.from_pretrained(cli.model)
    rows = {}
    for i, word in enumerate(("red", "blue")):
        filler = tok.encode(
            "North station records the weather each hour. ", add_special_tokens=False
        )
        end = tok.encode(
            f"\nCopy the word {word} repeatedly.\n" + (word + " ") * 12,
            add_special_tokens=False,
        )
        n = 8165 + i
        rows[word] = (filler * (n // len(filler) + 1))[: n - len(end)] + end

    if cli.transformers:
        import torch
        from transformers import AutoModelForCausalLM

        model = (
            AutoModelForCausalLM.from_pretrained(
                cli.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
            )
            .eval()
            .to("cuda")
        )
        replay = json.loads(cli.results.read_text())["replay"]
        for rid, prompt in rows.items():
            ids = replay[rid]
            with torch.inference_mode():
                scores = (
                    model(
                        input_ids=torch.tensor([prompt + ids[:-1]], device="cuda"),
                        use_cache=False,
                        logits_to_keep=len(ids),
                    )
                    .logits[0]
                    .float()
                )
            predicted = scores.argmax(-1).tolist()
            differences = [
                (i, v, predicted[i], float(scores[i, predicted[i]] - scores[i, v]))
                for i, v in enumerate(ids)
                if v != predicted[i]
            ]
            print(
                rid,
                "teacher-forced mismatches (index, native, reference, margin):",
                differences,
                flush=True,
            )
            assert not differences
        return
    engine = NativeModelEngine(parse_args(flags))
    load_model_state_dict_by_file(engine, cli.model, dtype=engine.dtype)
    assert engine.kv_pages() == 64, "pressure fixture requires 64 usable pages"

    def drain(expected):
        tokens, reasons = {k: [] for k in expected}, {}
        deadline = time.monotonic() + 90
        while len(reasons) < len(expected):
            assert time.monotonic() < deadline
            for event in engine.poll(256, 200):
                rid = event["request_id"]
                assert rid in expected and rid not in reasons, event
                if event["token_id"] >= 0:
                    tokens[rid].append(event["token_id"])
                if event["finished"]:
                    reasons[rid] = event["finish_reason"]
        assert all(reason == "length" for reason in reasons.values())
        assert all(len(ids) == 48 for ids in tokens.values())
        return tokens

    engine.start()
    try:
        for bad in (
            [-1],
            [len(tok) + engine.hf_config["vocab_size"]],
            [1] * (engine.hf_config["max_position_embeddings"] + 1),
        ):
            try:
                engine.submit("invalid", bad, 1, [], True)
            except ValueError:
                pass
            else:
                raise AssertionError("invalid native submission accepted")
        # The long pressure rows exceed the decode graph's block-table width.
        # Exercise a covered prompt separately so eager fallback cannot mask a
        # failure to replay after resizing the cache.
        initial = engine.stats()
        engine.submit("short", rows["red"][-512:], 48, [], True)
        short = drain(["short"])
        if cli.graph:
            warm = engine.stats()
            assert warm["graph_decode_steps"] > initial["graph_decode_steps"], warm
            assert warm["padded_prefill_steps"] > initial["padded_prefill_steps"], warm
        reference = {}
        for rid, prompt in rows.items():
            engine.submit(rid, prompt, 48, [], True)
            reference.update(drain([rid]))
        before = engine.stats()
        for rid, prompt in rows.items():
            engine.submit(rid, prompt, 48, [], True)
        fixed = drain(rows)
        admitted = engine.stats()
        assert admitted["capacity_deferrals"] > before["capacity_deferrals"], admitted
        assert admitted["preemptions"] == before["preemptions"], admitted
        assert admitted["free_blocks"] == 64 and fixed == reference
        print("Fixed-length admission: 96/96 IDs, no preemption", flush=True)
        for rid, prompt in rows.items():
            # Enable elastic admission to force retraction; no stop IDs.
            engine.submit(rid, prompt, 48, [], False)
        result = drain(rows)
        after = engine.stats()
        count = after["preemptions"] - before["preemptions"]
        cli.results.write_text(
            json.dumps(
                dict(
                    short=short,
                    reference=reference,
                    fixed=fixed,
                    replay=result,
                    preemptions=count,
                )
            )
        )
        assert count > 0 and after["free_blocks"] == 64, after
        assert result == reference, f"token divergence; see {cli.results}"
        print("Exact serial/batched greedy IDs: 96/96; preemptions:", count, flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
