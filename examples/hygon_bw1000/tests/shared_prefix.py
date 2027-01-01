"""Probe prefix reuse with a new ID on each concurrent request, then reverse order."""
import argparse
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

RECORD = "Test instruction. All records have the same format and each entry stands alone. "
PREFIX = RECORD * 10
# Exactly two pages with the Instruct-2507 tokenizer and chat template.
ALIGNED = RECORD * 6 + "Use only the information in the current record to answer. "


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Directory containing talk.json from bench.py")
    parser.add_argument("--port", type=int, default=21929)
    args = parser.parse_args()
    model = json.loads((args.results / "talk.json").read_text())["model"]
    api = f"http://127.0.0.1:{args.port}/v1/chat/completions"

    def ask(i, prefix=PREFIX):
        label = "ID" + str(3460 + i)
        prompt = prefix + f"For the current record the unique identifier is {label}. Output only the identifier."
        body = {"model": model, "messages": [{"role": "user", "content": prompt}],
                "temperature": 0, "max_tokens": 20}
        request = urllib.request.Request(api, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=180) as response:
            result = json.load(response)
        text = result["choices"][0]["message"]["content"].strip()
        return dict(expected=label, answer=text, prompt_tokens=result["usage"]["prompt_tokens"],
                    ok=text == label)

    rows = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        for order in (range(16), range(15, -1, -1)):
            rows.extend(pool.map(ask, order))
    (args.results / "prefix_check.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    if not all(r["ok"] and r["prompt_tokens"] > 128 for r in rows):
        raise SystemExit("Shared prefix check failed. Inspect prefix_check.json.")
    print("SHARED_PREFIX_OK", len(rows))

    if model == "Qwen3-30B-A3B-Instruct-2507":
        # Cold prompts, full hits, then two concurrent writers per prompt.
        # Include a mixed batch with both changed and repeated identifiers.
        aligned = []
        with ThreadPoolExecutor(max_workers=16) as pool:
            for order in (range(16), range(15, -1, -1), list(range(8)) * 2, range(8, 24)):
                aligned.extend(pool.map(partial(ask, prefix=ALIGNED), order))
        (args.results / "aligned_check.json").write_text(
            json.dumps(aligned, ensure_ascii=False, indent=2)
        )
        if not all(r["ok"] and r["prompt_tokens"] == 128 for r in aligned):
            raise SystemExit("Aligned prompt check failed. Inspect aligned_check.json.")
        print("ALIGNED_PROMPT_OK", len(aligned))


if __name__ == "__main__":
    main()
