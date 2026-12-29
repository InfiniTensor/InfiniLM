"""Evaluate language-model perplexity against an OpenAI-compatible service."""

import argparse
import math
from pathlib import Path

import requests
from tqdm import tqdm
from transformers import AutoTokenizer


def _build_url(base_url: str, endpoint: str) -> str:
    return base_url.rstrip("/") + "/" + endpoint.lstrip("/")


def _load_text(args: argparse.Namespace) -> str:
    if args.text_file:
        return Path(args.text_file).read_text(encoding="utf-8")
    from datasets import load_dataset

    dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=args.split)
    return chr(10).join(row["text"] for row in dataset)


def _token_windows(tokenizer, text: str, size: int):
    tokens = tokenizer.encode(text, add_special_tokens=False)
    windows = [tokens[i : i + size] for i in range(0, len(tokens), size)]
    return [window for window in windows if len(window) >= 2]


def _request_nll(
    session, url, headers, model, prompt, max_tokens, temperature, timeout
):
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "echo": True,
        "logprobs": 0,
    }
    response = session.post(url, headers=headers, json=payload, timeout=timeout)
    if not response.ok:
        raise RuntimeError(
            f"service returned {response.status_code}: {response.text[:500]}"
        )

    data = response.json()
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError("service response contains no choices")

    logprobs = choices[0].get("logprobs", {}).get("token_logprobs", [])
    if not logprobs:
        raise RuntimeError(
            "service did not return token_logprobs; enable echo and logprobs on /v1/completions"
        )

    usage = data.get("usage") or {}
    prompt_tokens = usage.get("prompt_tokens")
    if prompt_tokens is None:
        # `max_tokens` is an upper bound, not the actual completion length.
        completion_tokens = usage.get("completion_tokens")
        if completion_tokens is None:
            if max_tokens != 0:
                raise RuntimeError(
                    "Cannot separate prompt and completion logprobs without "
                    "`usage.prompt_tokens` or `usage.completion_tokens`. "
                    "Use `--max-tokens 0` if the service supports prompt-only scoring."
                )
            completion_tokens = 0
        prompt_tokens = len(logprobs) - completion_tokens

    if prompt_tokens < 2 or len(logprobs) < prompt_tokens:
        raise RuntimeError(
            "service logprobs are shorter than the prompt; cannot compute perplexity"
        )

    valid = [lp for lp in logprobs[1:prompt_tokens] if lp is not None]
    if not valid:
        raise RuntimeError("no valid prompt logprobs were returned")

    return -sum(valid), len(valid)


def evaluate(args: argparse.Namespace):
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path or args.model_path)
    text = _load_text(args)
    windows = _token_windows(tokenizer, text, args.chunk)
    if args.limit:
        windows = windows[: args.limit]
    if not windows:
        raise ValueError("no evaluation windows; decrease --chunk or --limit")

    url = _build_url(args.base_url, args.endpoint)
    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"

    total_nll = 0.0
    total_tokens = 0
    with requests.Session() as session:
        for window in tqdm(windows, desc="Evaluating service PPL"):
            prompt = tokenizer.decode(window, skip_special_tokens=False)
            nll, count = _request_nll(
                session,
                url,
                headers,
                args.model or args.model_path,
                prompt,
                args.max_tokens,
                args.temperature,
                args.timeout,
            )
            total_nll += nll
            total_tokens += count

    ppl = math.exp(total_nll / total_tokens)
    print(f"base_url: {args.base_url}")
    print(f"endpoint: {args.endpoint}")
    print(f"model: {args.model or args.model_path}")
    print(f"tokens: {total_tokens}")
    print(f"windows: {len(windows)}")
    print(f"nll: {total_nll:.4f}")
    print(f"Perplexity: {ppl:.4f}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument(
        "--model-path", required=True, help="local tokenizer/model path"
    )
    parser.add_argument("--model", default=None, help="model name sent to the service")
    parser.add_argument("--tokenizer-path", default=None)
    parser.add_argument("--endpoint", default="/v1/completions")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=0, help="0 evaluates all windows")
    parser.add_argument("--text-file", default=None)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1,
        help="Use 0 for prompt-only scoring if the service omits token counts.",
    )
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--timeout", type=float, default=120.0)
    return parser.parse_args()


if __name__ == "__main__":
    evaluate(parse_args())
