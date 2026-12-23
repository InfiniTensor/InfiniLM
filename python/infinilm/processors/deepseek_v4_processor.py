"""Use the checkpoint's official DeepSeek V4 prompt encoder."""

import codecs
import copy
import importlib.util
import json
from pathlib import Path

from infinilm._v4_profile import PROFILE as _v4_profile

from .basic_llm_processor import BasicLLMProcessor
from .history_encoding import deepseek_history_encoder


class DeepSeekV4Processor(BasicLLMProcessor):
    if _v4_profile == "block_fp8":
        supports_static_prefill_batching = True

        @staticmethod
        def _byte_pieces(tokenizer):
            """Invert the ByteLevel alphabet, keeping UTF-8 state per request."""
            backend = getattr(tokenizer, "backend_tokenizer", None)
            decoder = getattr(backend, "decoder", None)
            if (
                decoder is None
                or json.loads(decoder.__getstate__())["type"] != "ByteLevel"
            ):
                return None
            alphabet = {
                i: i
                for i in range(256)
                if 33 <= i <= 126 or 161 <= i <= 172 or 174 <= i <= 255
            }
            excluded = sorted(set(range(256)) - alphabet.keys())
            alphabet.update({256 + i: b for i, b in enumerate(excluded)})
            special = {
                i
                for i, tok in backend.get_added_tokens_decoder().items()
                if tok.special
            }
            pieces = {}
            for token, i in backend.get_vocab().items():
                if i in special:
                    pieces[i] = b""
                    continue
                try:
                    pieces[i] = bytes(alphabet[ord(c)] for c in token)
                except KeyError:
                    pieces[i] = token.encode("utf-8")
            return pieces

        def decode_piece(self, request, token_id):
            if not hasattr(request, "_text_decoder"):
                request._text_decoder = codecs.getincrementaldecoder("utf-8")("replace")
            return request._text_decoder.decode(self.byte_pieces.get(token_id, b""))

        @classmethod
        def native_speculative_runner(cls):
            from ..llm.model_runner.deepseek_v4_runner import (
                DeepseekV4SpeculativeRunner,
            )

            return DeepseekV4SpeculativeRunner

        @classmethod
        def checkpoint_load_options(cls, model_config):
            return {
                "tensor_batch_size": 64,
                "skip_weight_prefixes": ()
                if model_config.get("enable_mtp")
                else ("mtp.",),
            }

        _text_chat_template = """
        {{- bos_token -}}
        {%- for message in messages -%}
            {%- if tools or message.get('tools') or message.get('tool_calls') -%}
                {{- raise_exception('DeepSeek V4 text chat does not support tools.') -}}
            {%- elif message.role == 'system' -%}
                {{- message.content -}}
            {%- elif message.role == 'user' -%}
                {{- '<｜User｜>' + message.content -}}
                {%- if (loop.last and add_generation_prompt) or
                    (not loop.last and messages[loop.index].role == 'assistant') -%}
                    {{- '<｜Assistant｜></think>' -}}
                {%- endif -%}
            {%- elif message.role == 'assistant' -%}
                {{- message.content + eos_token -}}
            {%- else -%}
                {{- raise_exception('DeepSeek V4 text chat requires system, user or assistant roles.') -}}
            {%- endif -%}
        {%- endfor -%}
    """

    def __init__(self, model_dir_path: str):
        if _v4_profile == "block_fp8":
            super().__init__(model_dir_path)
            self.byte_pieces = self._byte_pieces(self.tokenizer)
            source = Path(model_dir_path) / "encoding/encoding_dsv4.py"
            if not source.is_file():
                self.encode_messages = None
                return
            spec = importlib.util.spec_from_file_location(
                "deepseek_v4_encoding", source
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self.encode_messages = deepseek_history_encoder(module.encode_messages)
        elif _v4_profile == "full_int8":
            super().__init__(model_dir_path)
            self.encoding_source = Path(model_dir_path) / "encoding/encoding_dsv4.py"
            self.encode_messages = None
        elif _v4_profile in ("channel_int8", "packed_int4"):
            from transformers import PreTrainedTokenizerFast

            # The checkpoint supplies a generic fast tokenizer. AutoTokenizer can
            # try to instantiate the unregistered DeepSeek V4 Transformers config.
            self.tokenizer = PreTrainedTokenizerFast.from_pretrained(model_dir_path)
            source = Path(model_dir_path) / "encoding/encoding_dsv4.py"
            self.encode_messages = None
            if source.is_file():
                spec = importlib.util.spec_from_file_location(
                    "deepseek_v4_encoding", source
                )
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                self.encode_messages = deepseek_history_encoder(module.encode_messages)
        elif _v4_profile == "dynamic_offset":
            super().__init__(model_dir_path)
            self._input_device = None
            source = Path(model_dir_path) / "encoding/encoding_dsv4.py"
            spec = importlib.util.spec_from_file_location(
                "deepseek_v4_encoding", source
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self.encode_messages = deepseek_history_encoder(module.encode_messages)
        else:
            super().__init__(model_dir_path)
            source = Path(model_dir_path) / "encoding/encoding_dsv4.py"
            spec = importlib.util.spec_from_file_location(
                "deepseek_v4_encoding", source
            )
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self.encode_messages = deepseek_history_encoder(module.encode_messages)

    if _v4_profile == "full_int8":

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
    elif _v4_profile == "dynamic_offset":

        def set_input_device(self, device):
            self._input_device = device

        def _tensor_from_list(self, data, dtype):
            from .. import _core as infinicore

            return infinicore.from_list_host(data, dtype=dtype)

    def apply_chat_template(
        self, conversation, add_generation_prompt=False, tokenize=True, **kwargs
    ):
        """Render official text, or return an unbatched token-ID list when tokenized."""
        if _v4_profile == "block_fp8":
            if self.encode_messages is None:
                if self.tokenizer.chat_template is None:
                    kwargs.setdefault("chat_template", self._text_chat_template)
                prompt = super().apply_chat_template(
                    conversation,
                    add_generation_prompt=add_generation_prompt,
                    tokenize=False,
                    **kwargs,
                )
                return (
                    self.tokenizer.encode(prompt, add_special_tokens=False)
                    if tokenize
                    else prompt
                )
        elif _v4_profile == "full_int8":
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
        if _v4_profile in ("channel_int8", "packed_int4"):
            if self.encode_messages is not None:
                prompt = self.encode_messages(
                    messages,
                    thinking_mode=mode,
                    reasoning_effort=kwargs.get("reasoning_effort"),
                    drop_thinking=False,
                )
            elif (
                len(messages) == 1
                and messages[0].get("role") == "user"
                and isinstance(messages[0].get("content"), str)
                and not messages[0].get("tool_calls")
                and kwargs.get("reasoning_effort") is None
                and mode in {"thinking", "chat"}
            ):
                # The W8A8 export omits the official encoder. Preserve the
                # acceptance version's plain single-turn token format.
                user, assistant = self.tokenizer.convert_ids_to_tokens([128803, 128804])
                thinking = "<think>" if mode == "thinking" else "</think>"
                prompt = (
                    self.tokenizer.bos_token
                    + user
                    + messages[0]["content"]
                    + assistant
                    + thinking
                )
            else:
                raise ValueError(
                    "DeepSeek V4 multi-turn, tools and reasoning effort require "
                    "encoding/encoding_dsv4.py in the checkpoint directory"
                )
        else:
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
