"""Append-only text deltas for the fast tokenizer decoders used by V2."""

import json
import re

from tokenizers.decoders import DecodeStream

_BYTE_FALLBACK = [
    {"type": "Replace", "pattern": {"String": "\u2581"}, "content": " "},
    {"type": "ByteFallback"},
    {"type": "Fuse"},
    {"type": "Strip", "content": " ", "start": 1, "stop": 0},
]


class DecoderFactory:
    """Immutable model-specific data, shared by all of its request streams."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.backend = getattr(tokenizer, "backend_tokenizer", None)
        if (
            self.backend is None
            or self.backend.decoder is None
            or tokenizer.clean_up_tokenization_spaces
        ):
            raise ValueError(
                "V2 streaming requires a fast tokenizer without whitespace cleanup"
            )
        config = json.loads(self.backend.decoder.__getstate__())
        self.byte_ids = None
        if config["type"] == "ByteLevel":
            return
        if config.get("decoders") != _BYTE_FALLBACK or config["type"] != "Sequence":
            raise ValueError("Unsupported tokenizer decoder for V2 streaming")
        byte_token = re.compile(r"<0x[0-9a-fA-F]{2}>")
        self.byte_ids = frozenset(
            i
            for token, i in self.backend.get_vocab().items()
            if byte_token.fullmatch(token)
        )
        self.special = frozenset(
            i
            for i, token in self.backend.get_added_tokens_decoder().items()
            if token.special
        )
        # A non-byte anchor preserves leading spaces when decoding a segment in
        # the middle of the sequence (this decoder strips one space at BOS).
        self.anchor = self.backend.token_to_id("a")
        if self.anchor is None or self.backend.decode([self.anchor]) != "a":
            raise ValueError("Unsupported ByteFallback anchor for V2 streaming")

    def start(self):
        return RequestDecoder(self)


class RequestDecoder:
    def __init__(self, factory):
        self.factory = factory
        self.ids = []
        self.parts = []
        self.stream = (
            DecodeStream(skip_special_tokens=True) if factory.byte_ids is None else None
        )
        self.byte_run = []
        self.at_start = True

    def _segment(self, ids):
        f = self.factory
        text = f.backend.decode([f.anchor, *ids], skip_special_tokens=True)[1:]
        if self.at_start and text:
            self.at_start = False
            return text.removeprefix(" ")
        return text

    def step(self, token_id):
        self.ids.append(token_id)
        if self.stream is not None:
            text = self.stream.step(self.factory.backend, token_id) or ""
        elif token_id in self.factory.special:
            return ""
        elif token_id in self.factory.byte_ids:
            # ByteFallback replaces the *entire* run if any byte is invalid.
            # Even a valid prefix is not safe to publish until the run ends.
            self.byte_run.append(token_id)
            return ""
        else:
            text = ""
            if self.byte_run:
                text = self._segment(self.byte_run)
                self.byte_run.clear()
            text += self._segment([token_id])
        if text:
            self.parts.append(text)
        return text

    def finish(self):
        # Exactly one full decode. In particular a length cutoff may leave an
        # incomplete UTF-8 unit that has a visible replacement in one-shot text.
        full = self.factory.tokenizer.decode(self.ids, skip_special_tokens=True)
        emitted = "".join(self.parts)
        if not full.startswith(emitted):
            raise RuntimeError(
                "V2 detokenizer emitted text inconsistent with one-shot decode"
            )
        return full[len(emitted) :]
