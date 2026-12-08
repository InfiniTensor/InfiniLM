"""Verify raw IDs before/after a long shared prefix hit and forced eviction."""

import argparse
import json
import time
import urllib.request
from pathlib import Path

from infinilm.modeling_utils import load_model_state_dict_by_file
from infinilm.v2.server.inference_server import NativeModelEngine, parse_args
from transformers import AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--context", type=int, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--sglang", help="Optional reference server URL")
    parser.add_argument(
        "--teacher-force",
        action="store_true",
        help="Compare each saved native ID against independent BF16 logits on the same history",
    )
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    config = parse_args(
        [
            "--model",
            args.model,
            "--page-size",
            "256",
            "--max-total-tokens",
            str(args.context),
            "--chunked-prefill-size",
            "512",
            "--max-prefill-tokens",
            "512",
            "--max-running-requests",
            "2",
            "--schedule-policy",
            "lpm",
        ]
    )

    def document(branch, code):
        records = []
        length = 0
        while length < args.context:
            row = tokenizer.encode(
                f"Branch {branch}, transaction {len(records)}: "
                f"shipment quantity {(len(records) * 37) % 201}, accepted.\n",
                add_special_tokens=False,
            )
            records.append(row)
            length += len(row)
        tail = tokenizer.encode(
            f"\nCurrent reference code: {code}.\n"
            "Copy the current reference code exactly.\nAnswer:",
            add_special_tokens=False,
        )
        flat = [t for row in records for t in row]
        return flat[: args.context - 64 - len(tail)] + tail

    def generate(ids):
        engine.submit("reuse-id", ids, 8, [], True)
        result = []
        end = time.monotonic() + 120
        while time.monotonic() < end:
            for event in engine.poll(16, 200):
                assert event["request_id"] == "reuse-id", event
                result.append(event["token_id"])
                if event["finished"]:
                    assert event["finish_reason"] == "length" and len(result) == 8
                    return result
        raise TimeoutError("long prefill did not complete")

    rows = [
        document("West", "RED-735"),
        document("West", "BLUE-294"),
        document("East", "GREEN-160"),
    ]
    output = []
    history = []
    if args.teacher_force:
        import torch
        from transformers import AutoModelForCausalLM

        data = json.loads(args.results.read_text())
        model = (
            AutoModelForCausalLM.from_pretrained(
                args.model, dtype=torch.bfloat16, attn_implementation="sdpa"
            )
            .eval()
            .to("cuda")
        )
        for i, prompt in enumerate(rows):
            ids = data["v2"][i]
            with torch.inference_mode():
                scores = (
                    model(
                        torch.tensor([prompt + ids[:-1]], device="cuda"),
                        use_cache=False,
                        logits_to_keep=len(ids),
                    )
                    .logits[0]
                    .float()
                )
            vals, top = scores.topk(4)
            print(i, "ids", ids, "HF top4", top.tolist(), vals.tolist(), flush=True)
        return
    engine = NativeModelEngine(config)
    load_model_state_dict_by_file(engine, args.model, dtype=engine.dtype)
    engine.start()
    try:
        # Row 1 runs with a shared prefix, then cold after disjoint row 2 evicts it.
        for idx in (2, 0, 1, 2, 1, 2, 0):
            before = engine.stats()["prefill_tokens"]
            output.append(generate(rows[idx]))
            history.append(int(engine.stats()["prefill_tokens"] - before))
        assert output[0] == output[3] == output[5], output
        assert output[1] == output[6] and output[2] == output[4], output
        assert output[1] != output[2], output
        assert history[2] < 512, history
        assert all(history[i] > len(rows[0]) - 512 for i in (0, 1, 3, 4, 5, 6)), history
        output = [output[1], output[2], output[0]]
    finally:
        engine.close()
    evidence = dict(v2=output, computed_prefill=history)
    args.results.write_text(json.dumps(evidence))
    if args.sglang:
        refs = []
        for ids in rows:
            data = dict(
                input_ids=ids,
                return_logprob=True,
                logprob_start_len=-1,
                sampling_params=dict(temperature=0, max_new_tokens=8, ignore_eos=True),
            )
            req = urllib.request.Request(
                args.sglang + "/generate",
                json.dumps(data).encode(),
                {"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                refs.append(
                    [
                        x[1]
                        for x in json.load(resp)["meta_info"]["output_token_logprobs"]
                    ]
                )
        evidence["sglang"] = refs
        args.results.write_text(json.dumps(evidence))
        assert refs == output[:3], evidence
    print("long prefix oracle:", args.context - 64, "input tokens per row;", evidence)


if __name__ == "__main__":
    main()
