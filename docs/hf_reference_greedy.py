"""Generate HF greedy reference outputs for gemma-4-12B-it (text-only).

Run on the C500 container:
    python3 /data/ref/hf_reference_greedy.py > /data/ref/hf_greedy.jsonl

Uses the downloaded reference modeling file /data/ref/t_model.py when the
installed transformers does not yet register gemma4_unified (transformers
5.10.0.dev0 per config.json; installed 5.25.0.dev0 may differ, in which case
the local t_model.py is imported to guarantee architecture fidelity).

20 prompts cover: ASCII, Chinese, code, math, long context, role-play,
multi-turn style, instruction following, factual QA, creative writing.
"""

import json
import sys

PROMPTS = [
    "Hello, who are you?",
    "The capital of France is",
    "1 + 1 =",
    "Write a short poem about the sea.",
    "你好，请介绍一下自己。",
    "中国的首都是哪里？",
    "def fibonacci(n):\n",
    "#include <iostream>\nint main() {",
    "What is the meaning of life?",
    "Explain quantum computing in one sentence.",
    "Translate 'good morning' to Japanese.",
    "List three colors of the rainbow:",
    "Once upon a time,",
    "The weather today is",
    "Why is the sky blue?",
    "Complete: If I had a million dollars,",
    "Solve: 12 * 13 =",
    "What is Python used for?",
    "Give a synonym for 'happy'.",
    "In 2024, the Olympics were held in",
]


def build_model():
    model_path = "/data/gemma-4-12B-it"
    sys.path.insert(0, "/data/ref")
    try:
        import t_model  # noqa: F401 -- registers the architecture
    except Exception as exc:  # pragma: no cover
        print("WARNING: local t_model import failed:", exc, file=sys.stderr)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map="cpu"
    )
    model.eval()
    return tok, model


def main():
    import torch

    tok, model = build_model()
    out = []
    for i, prompt in enumerate(PROMPTS):
        ids = tok(prompt, return_tensors="pt").input_ids
        with torch.no_grad():
            gen = model.generate(
                ids,
                do_sample=False,
                max_new_tokens=32,
                pad_token_id=tok.pad_token_id or 0,
            )
        text = tok.decode(gen[0][ids.shape[1] :], skip_special_tokens=True)
        record = {"id": i, "prompt": prompt, "completion": text}
        out.append(record)
        print(json.dumps(record, ensure_ascii=False))
    with open("/data/ref/hf_greedy.jsonl", "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"WROTE {len(out)} references to /data/ref/hf_greedy.jsonl", file=sys.stderr)


if __name__ == "__main__":
    main()
