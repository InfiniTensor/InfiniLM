"""Recreate the synthetic reuse8/hot25 cohort and independent calibration inputs.

Derived from chengcuiping's cache_workload.py, phase_workload.py and workload.py
in nhcf/InfiniLM at c6f1005f3e81d0799229d66bb6db6c37f1d257ac.
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

SEED = 33962
HASHES = {
    "workload.jsonl": "921a8f90dd68e392a168382cb653cabb2a0d7b840b34713ab335a13e19548db2",
    "workload_diagnostic.jsonl": "9dbc8af32baa682654aeecdd67b702d0584a5719f2ed7a696d8565a2bc1c793b",
    "calibration_requests.jsonl": "4f83a0888d177d9c2822dfd409fede79eb7df53ab2aa4191c9ea7ec0f4d3aa19",
}


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def document(tok, seed, group, shared):
    identity = sha(f"fourway:{seed}:{group}")
    unit = (
        "The service records capacity, completed operations, retry counts, "
        "and maintenance intervals. Compare observations using only this document. "
    )
    text = f"Document {identity}. Tenant operational notes. /no_think\n" + unit * 1400
    return tok.decode(
        tok.encode(text, add_special_tokens=False)[:shared], skip_special_tokens=False
    )


def sample(tok, doc, ident, length, output, shared):
    question = f"\nQuestion {ident}: Summarize capacity and reliability, then state one limitation. /no_think\n"
    content = doc + question
    messages = [{"role": "user", "content": content}]
    template = dict(add_generation_prompt=True, enable_thinking=False)
    ids = tok.apply_chat_template(messages, tokenize=True, **template)
    padding = 0
    for _ in range(20):
        padding += length - len(ids)
        if padding < 0:
            raise ValueError(f"Prefix too long for {ident}")
        messages[0]["content"] = content + " detail" * padding
        ids = tok.apply_chat_template(messages, tokenize=True, **template)
        if len(ids) == length:
            break
    else:
        raise ValueError(f"Cannot render {ident} at {length} tokens")
    row = dict(
        id=ident,
        key="doc-" + sha(doc),
        prompt_tokens=length,
        output_tokens=output,
        shared_tokens=shared,
        prefix_digest=sha(compact(ids[:shared])),
        first_block_digest=sha(compact(ids[:256])),
        prompt_sha256=sha(compact(ids)),
        body=dict(
            messages=messages,
            temperature=0.0,
            top_p=1.0,
            top_k=1,
            max_tokens=output,
            ignore_eos=True,
            n=1,
            chat_template_kwargs={"enable_thinking": False},
        ),
    )
    return row, ids


def formal(tok):
    docs = [document(tok, SEED, f"cache-v2-reuse8-{i}", 7936) for i in range(8)]
    rng = random.Random(SEED + 17)
    learn = []
    for _ in range(8):
        cycle = list(range(8))
        rng.shuffle(cycle)
        learn.extend(cycle)
    rng = random.Random(SEED + 31)
    keys = list(range(8))
    rng.shuffle(keys)
    hot = keys[0]
    measured = []
    for _ in range(2):
        background = [k for k in range(8) if k != hot]
        rng.shuffle(background)
        block = [hot] * 16 + (background * 8)[:48]
        rng.shuffle(block)
        measured.extend(block)
    rows = []
    for phase, order in (("learn", learn), ("measured", measured)):
        for i, group in enumerate(order):
            ident = f"cache-v2-reuse8-{SEED}-{phase}-{i}-{group}"
            item, ids = sample(tok, docs[group], ident, 8192, 32, 7936)
            rendered = tok.apply_chat_template(
                item["body"]["messages"],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            item.update(
                doc_id=group,
                phase=phase,
                phase_index=i,
                canonical_index=len(rows),
                input_ids=ids,
                rendered_prompt_sha256=sha(rendered),
                sampling_contract="temperature=0,top_p=1,top_k=1,n=1,ignore_eos=true",
                server_token_contract="NOT_RUN",
            )
            rows.append(item)
    return rows


def diagnostic(tok):
    doc = document(tok, SEED, "cache-v2-reuse8-probe", 7936)
    for i in range(2):
        item, ids = sample(
            tok, doc, f"cache-v2-reuse8-{SEED}-probe-{i}", 8192, 32, 7936
        )
        yield dict(
            item, phase="diagnostic", input_ids=ids, server_token_contract="NOT_RUN"
        )


def calibration(tok):
    groups = {
        name: [] for name in ("prefill", "decode", "decode_warmup", "untimed_warmup")
    }
    for p, shared in ((2048, 1536), (4096, 3584), (8192, 7936), (8192, 4096)):
        for repeat in range(2):
            doc = document(
                tok, 91827461, f"phase-prefill-{p}-{shared}-{repeat}", shared
            )
            for stage in ("cold", "warm"):
                row, ids = sample(
                    tok, doc, f"cal-{p}-{shared}-{repeat}-{stage}", p, 32, shared
                )
                groups["prefill"].append(
                    (dict(row, calibration_stage=stage, repeat=repeat), ids)
                )
    for p, shared in ((2048, 1536), (8192, 7936)):
        for batch in (1, 2, 3):
            for repeat in range(2):
                group = f"decode-{p}-b{batch}-r{repeat}"
                doc = document(tok, 91827461, "phase-" + group, shared)
                for suffix in ["warm", *range(batch)]:
                    warm = suffix == "warm"
                    row, ids = sample(
                        tok, doc, f"{group}-{suffix}", p, 16 if warm else 64, shared
                    )
                    row.update(
                        group=group, batch=batch, context_tokens=p, repeat=repeat
                    )
                    groups["decode_warmup" if warm else "decode"].append((row, ids))
    for p in (2048, 4096, 8192):
        ident = f"cache-v2-untimed-{p}"
        shared = p - 256
        doc = document(tok, 991827361, ident, shared)
        groups["untimed_warmup"].append(sample(tok, doc, ident, p, 8, shared))
    for name, items in groups.items():
        for item, ids in items:
            yield dict(
                item,
                source_file=name + ".jsonl",
                phase="calibration_input",
                input_ids=ids,
                measurement_status="NOT_RUN",
            )


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tok = AutoTokenizer.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=False
    )
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("workload.jsonl", formal(tok)),
        ("workload_diagnostic.jsonl", diagnostic(tok)),
        ("calibration_requests.jsonl", calibration(tok)),
    ):
        data = "".join(compact(row) + "\n" for row in rows)
        checksum = sha(data)
        if checksum != HASHES[name]:
            raise ValueError(
                f"{name}: expected {HASHES[name]}, got {checksum}. Check the tokenizer."
            )
        dest = args.out / name
        if dest.exists() and dest.read_bytes() != data.encode():
            raise FileExistsError(dest)
        dest.write_bytes(data.encode())
        print(checksum, name, flush=True)


if __name__ == "__main__":
    main()
