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
        source = Path(model_dir_path) / "encoding/encoding_dsv4.py"
        if not source.exists():
            self.encode_messages = None
            return
        spec = importlib.util.spec_from_file_location("deepseek_v4_encoding", source)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.encode_messages = deepseek_history_encoder(module.encode_messages)

    def apply_chat_template(
        self, conversation, add_generation_prompt=False, tokenize=True, **kwargs
    ):
        """Render official text, or return an unbatched token-ID list when tokenized."""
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
        if self.encode_messages is None:
            if self.tokenizer.chat_template:
                prompt = self.tokenizer.apply_chat_template(
                    conversation,
                    add_generation_prompt=add_generation_prompt,
                    tokenize=False,
                    **kwargs,
                )
            else:
                prompt = self._render_text(
                    messages, mode, add_generation_prompt, kwargs
                )
            return (
                self.tokenizer.encode(prompt, add_special_tokens=False)
                if tokenize
                else prompt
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

    def _render_text(self, messages, mode, generate, options):
        """Format plain text when the checkpoint omits both native encoders."""
        if mode not in ("chat", "thinking") or options.get("reasoning_effort"):
            raise ValueError("Advanced reasoning requires the DeepSeek V4 encoder.")
        parts = [self.tokenizer.bos_token]
        for i, message in enumerate(messages):
            content = message.get("content")
            if not isinstance(content, str) or any(
                message.get(key) for key in ("tools", "tool_calls", "task")
            ):
                raise ValueError("Only plain text messages are supported.")
            role = message["role"]
            if role == "system" and i == 0:
                parts.append(content)
            elif role == "user":
                parts.extend(("<｜User｜>", content))
            elif role == "assistant" and i and messages[i - 1]["role"] == "user":
                reasoning = message.get("reasoning_content") or ""
                parts.append("<｜Assistant｜>")
                if mode == "thinking" or reasoning:
                    parts.extend(("<think>", reasoning))
                parts.extend(("</think>", content, self.tokenizer.eos_token))
            else:
                raise ValueError("Unsupported message role or position.")
        if generate and messages and messages[-1]["role"] == "user":
            parts.append("<｜Assistant｜>")
            parts.append("<think>" if mode == "thinking" else "</think>")
        return "".join(parts)
