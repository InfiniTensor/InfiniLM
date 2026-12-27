from .basic_llm_processor import BasicLLMProcessor
from .processor import register_processor

# Text-only chat for checkpoints distributed without a Jinja template.
_TEXT_CHAT = """
{%- if tools -%}
    {{ raise_exception("Tool use requires a full DeepSeek V4 template.") }}
{%- endif -%}
{{- bos_token -}}
{%- for message in messages -%}
    {%- if message.tool_calls or message.task or message.content is not string -%}
        {{ raise_exception("Only plain text messages are supported.") }}
    {%- elif message.role == "system" and loop.first -%}
        {{- message.content -}}
    {%- elif message.role == "user" -%}
        {{- "<｜User｜>" + message.content -}}
    {%- elif message.role == "assistant" -%}
        {{- "<｜Assistant｜></think>" + message.content + eos_token -}}
    {%- else -%}
        {{ raise_exception("Unsupported message role or position.") }}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt and messages[-1].role == "user" -%}
    {{- "<｜Assistant｜>" + ("<think>" if enable_thinking or thinking else "</think>") -}}
{%- endif -%}
"""


@register_processor("deepseek_v4")
class DeepSeekV4Processor(BasicLLMProcessor):
    def __init__(self, model_dir_path: str):
        super().__init__(model_dir_path)
        if not self.tokenizer.chat_template:
            self.tokenizer.chat_template = _TEXT_CHAT
