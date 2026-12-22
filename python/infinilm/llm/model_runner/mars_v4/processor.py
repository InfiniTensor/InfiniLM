"""Text-only 0731 chat format for checkpoints without a chat template."""

import codecs
import json

from infinilm.processors.basic_llm_processor import BasicLLMProcessor


class DSparkProcessor(BasicLLMProcessor):
    def __init__(self, model_dir_path):
        super().__init__(model_dir_path)
        backend = self.tokenizer.backend_tokenizer
        decoder = json.loads(backend.decoder.__getstate__())
        if decoder["type"] != "ByteLevel":
            raise ValueError("DSpark requires the checkpoint ByteLevel decoder")
        # Invert the ByteLevel alphabet once. Tokenizers special pieces are
        # omitted exactly as in decode(..., skip_special_tokens=True).
        alphabet = {
            i: i
            for i in range(256)
            if 33 <= i <= 126 or 161 <= i <= 172 or 174 <= i <= 255
        }
        excluded = sorted(set(range(256)) - alphabet.keys())
        alphabet.update({256 + i: byte for i, byte in enumerate(excluded)})
        special = {
            i
            for i, token in backend.get_added_tokens_decoder().items()
            if token.special
        }
        self.pieces = {}
        for token, i in backend.get_vocab().items():
            if i in special:
                self.pieces[i] = b""
                continue
            try:
                self.pieces[i] = bytes(alphabet[ord(ch)] for ch in token)
            except KeyError:
                self.pieces[i] = token.encode("utf-8")

    def decode_piece(self, request, token_id):
        # A partial UTF-8 sequence is bounded to three bytes, even for a
        # long run of incomplete or invalid token fragments.
        if not hasattr(request, "_text_decoder"):
            request._text_decoder = codecs.getincrementaldecoder("utf-8")("replace")
        return request._text_decoder.decode(self.pieces.get(token_id, b""))

    def apply_chat_template(
        self, conversation, add_generation_prompt=False, tokenize=True, **kwargs
    ):
        if getattr(self.tokenizer, "chat_template", None):
            return super().apply_chat_template(
                conversation, add_generation_prompt, tokenize, **kwargs
            )
        if kwargs.get("tools"):
            raise ValueError("DSpark text chat does not support tools")
        messages = self._normalize_text_messages(conversation)
        prompt = "<｜begin▁of▁sentence｜>"
        for msg in messages:
            content = msg["content"]
            if not isinstance(content, str) or msg["role"] not in (
                "system",
                "user",
                "assistant",
            ):
                raise ValueError("Only text chat is supported")
            if msg["role"] == "user":
                prompt += "<｜User｜>" + content
            elif msg["role"] == "assistant":
                prompt += "<｜Assistant｜></think>" + content + "<｜end▁of▁sentence｜>"
            else:
                prompt += content
        if add_generation_prompt:
            prompt += "<｜Assistant｜>" + (
                "<think>" if kwargs.get("enable_thinking", False) else "</think>"
            )
        return (
            self.tokenizer.encode(prompt, add_special_tokens=False)
            if tokenize
            else prompt
        )
