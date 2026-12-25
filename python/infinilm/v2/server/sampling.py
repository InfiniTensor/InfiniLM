"""Generated-token scoring for V2 chat and single-prompt SGLang requests."""

from dataclasses import dataclass
from functools import lru_cache

from fastapi import HTTPException


def normalize_generate(body):
    """Translate a single /generate request without re-tokenizing input_ids."""
    params = body.get("sampling_params") or {}
    if not isinstance(params, dict) or body.get("stream"):
        raise HTTPException(400, "Expected non-streaming sampling_params object")
    unsupported = set(params) - {
        "temperature",
        "top_p",
        "top_k",
        "max_new_tokens",
        "ignore_eos",
        "sampling_seed",
    }
    if unsupported:
        raise HTTPException(400, f"Unsupported sampling_params: {sorted(unsupported)}")
    if (
        body.get("logprob_start_len", -1) != -1
        or body.get("token_ids_logprob") is not None
    ):
        raise HTTPException(400, "Only generated-token logprobs are supported")
    ids = body.get("input_ids")
    if (ids is None) == (body.get("text") is None):
        raise HTTPException(400, "Specify exactly one of text or input_ids")
    if ids is not None and (
        not isinstance(ids, list) or any(type(i) is not int for i in ids)
    ):
        raise HTTPException(400, "input_ids must be a single list of integers")
    request = dict(body, **params)
    request.update(
        prompt=body.get("text"),
        seed=params.get("sampling_seed", body.get("seed")),
        return_meta_info=True,
        logprobs=body.get("return_logprob", False),
        top_logprobs=body.get("top_logprobs_num", 0),
    )
    return request, ids


@dataclass(frozen=True)
class ScoreOptions:
    enabled: bool
    top: int
    seed: int | None
    token_ids: bool
    prompt_ids: bool
    meta: bool
    mask: bool
    support: bool
    with_text: bool

    @classmethod
    def parse(cls, body, option, vocab, top_k, available):
        def flag(key):
            value = option(body, key, False)
            if type(value) is not bool:
                raise HTTPException(400, f"{key} must be boolean")
            return value

        enabled = flag("logprobs")
        top = option(body, "top_logprobs", 0)
        if type(top) is not int or not 0 <= top <= min(256, vocab):
            raise HTTPException(
                400, "top_logprobs must be between 0 and min(256, vocab_size)"
            )
        seed = option(body, "seed", None)
        if seed is not None and (type(seed) is not int or not -(2**63) <= seed < 2**63):
            raise HTTPException(400, "seed must be a signed 64-bit integer")
        token_ids = flag("return_token_ids")
        prompt_ids = flag("return_prompt_token_ids") or token_ids
        meta = flag("return_meta_info")
        mask = flag("return_sampling_mask")
        mode = option(body, "sampling_logprobs_mode", None)
        if mode is not None and (not mask or mode not in ("selected", "support")):
            raise HTTPException(
                400,
                "sampling_logprobs_mode requires return_sampling_mask and selected or support",
            )
        if mask and (not meta or top_k > min(256, vocab)):
            raise HTTPException(
                400,
                "return_sampling_mask requires return_meta_info and explicit top_k <= min(256, vocab_size)",
            )
        if body.get("stream") and (meta or prompt_ids):
            raise HTTPException(400, "Token IDs and meta_info require stream=false")
        if (enabled or mask) and not available:
            raise HTTPException(
                400, "No generated-token logprob provider for this device"
            )
        return cls(
            enabled,
            top if enabled else 0,
            seed,
            token_ids,
            prompt_ids,
            meta,
            mask,
            mode == "support",
            flag("return_text_in_logprobs"),
        )

    @property
    def native_top(self):
        return self.top if self.enabled or self.mask else -1


def token_formatter(tokenizer):
    # Decoding a single byte-level token may replace a partial UTF-8 sequence
    # with U+FFFD. Recover original bytes from its BPE symbol when possible.
    # GPT-2 byte-level alphabet, including control bytes mapped above Latin-1.
    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    byte_map = {chr(i): i for i in visible}
    for offset, byte in enumerate(i for i in range(256) if i not in visible):
        byte_map[chr(256 + offset)] = byte
    decoder = getattr(getattr(tokenizer, "backend_tokenizer", None), "decoder", None)
    byte_level = "ByteLevel" in str(decoder)

    @lru_cache(maxsize=4096)
    def format_token(token_id):
        text = tokenizer.decode([token_id], skip_special_tokens=False)
        raw = text.encode()
        if byte_level and "\ufffd" in text:
            symbol = tokenizer.convert_ids_to_tokens(token_id)
            if symbol and all(c in byte_map for c in symbol):
                raw = bytes(byte_map[c] for c in symbol)
        return text, list(raw)

    return format_token


def chat_score(event, options, format_token):
    def item(token_id, lp):
        text, raw = format_token(token_id)
        return {"token": text, "bytes": raw, "logprob": lp}

    selected = item(event["token_id"], event["logprob"])
    selected["top_logprobs"] = [
        item(i, lp)
        for i, lp in zip(
            event["candidate_ids"][: options.top], event["candidate_logprobs"]
        )
    ]
    return selected


def generation_metadata(events, options, format_token, native):
    meta = {}
    if options.enabled:

        def entry(i, lp):
            return [
                lp,
                i,
                format_token(i)[0] if options.with_text or not native else None,
            ]

        meta["output_token_logprobs"] = [
            entry(e["token_id"], e["logprob"]) for e in events
        ]
        if options.top:
            meta["output_top_logprobs"] = [
                [
                    entry(i, lp)
                    for i, lp in zip(
                        e["candidate_ids"][: options.top], e["candidate_logprobs"]
                    )
                ]
                for e in events
            ]
    if options.mask:
        meta["output_token_sampling_mask"] = [
            e["candidate_ids"][: e["support"]] for e in events
        ]
        meta["output_token_sampling_mask_length"] = len(events)
        if options.support:
            meta["output_token_sampling_logprobs"] = [
                [
                    lp - e["logprob"] + e["sampling_logprob"]
                    for lp in e["candidate_logprobs"][: e["support"]]
                ]
                for e in events
            ]
        else:
            meta["output_token_sampling_logprobs"] = [
                e["sampling_logprob"] for e in events
            ]
    return meta
