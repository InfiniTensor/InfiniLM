"""Use the checkpoint's official DeepSeek V4 prompt encoder."""

import copy
import importlib.util
import json
from pathlib import Path

from .basic_llm_processor import BasicLLMProcessor
from .history_encoding import deepseek_history_encoder


class DeepSeekV4Processor(BasicLLMProcessor):
    def __init__(self, model_dir_path: str):
        super().__init__(model_dir_path)
        self.encoding_source = Path(model_dir_path) / "encoding/encoding_dsv4.py"
        self.encode_messages = None

    def _load_chat_encoder(self):
        if self.encode_messages is not None:
            return
        if not self.encoding_source.is_file():
            raise FileNotFoundError(
                f"DeepSeek V4 chat requires the checkpoint encoder at "
                f"{self.encoding_source}. Raw text generation can use the tokenizer alone."
            )
        spec = importlib.util.spec_from_file_location(
            "deepseek_v4_encoding", self.encoding_source
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.encode_messages = deepseek_history_encoder(module.encode_messages)

    def apply_chat_template(
        self, conversation, add_generation_prompt=False, tokenize=True, **kwargs
    ):
        """Render official text, or return an unbatched token-ID list when tokenized."""
        self._load_chat_encoder()
        messages = copy.deepcopy(conversation)
        tools = kwargs.get("tools")
        if tools:
            if not messages or messages[0].get("role") != "system":
                messages.insert(0, {"role": "system", "content": ""})
            messages[0]["tools"] = tools
        for message in messages:
            if isinstance(message.get("content"), list):
                message["content"] = "".join(
                    part["text"] for part in message["content"]
                )
            for call in message.get("tool_calls") or []:
                fn = call["function"]
                if isinstance(fn.get("arguments"), dict):
                    fn["arguments"] = json.dumps(
                        fn["arguments"], ensure_ascii=False, allow_nan=False
                    )
        mode = kwargs.get(
            "thinking_mode",
            "thinking" if kwargs.get("enable_thinking", True) else "chat",
        )
        prompt = self.encode_messages(
            messages,
            thinking_mode=mode,
            reasoning_effort=kwargs.get("reasoning_effort"),
            drop_thinking=False,
        )
        if not add_generation_prompt:
            prompt = prompt.removesuffix(
                "<｜Assistant｜>" + ("<think>" if mode == "thinking" else "</think>")
            )
        return (
            self.tokenizer.encode(prompt, add_special_tokens=False)
            if tokenize
            else prompt
        )
