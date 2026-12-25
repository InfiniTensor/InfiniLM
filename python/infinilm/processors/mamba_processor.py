from typing_extensions import override

from ..llm.scheduler import SchedulerOutput
from .basic_llm_processor import BasicLLMProcessor
from .recurrent_inputs import append_recurrent_state_inputs


class MambaProcessor(BasicLLMProcessor):
    @override
    def _build_model_input_from_batch_scheduler_output(
        self, scheduler_output: SchedulerOutput, temperature, top_p, top_k
    ) -> dict:
        model_inputs = super()._build_model_input_from_batch_scheduler_output(
            scheduler_output, temperature, top_p, top_k
        )
        append_recurrent_state_inputs(model_inputs, scheduler_output)
        return model_inputs

    @override
    def apply_chat_template(
        self,
        conversation,
        add_generation_prompt: bool = False,
        tokenize: bool = True,
        **kwargs,
    ):
        normalized_conversation = self._normalize_text_messages(conversation)

        if getattr(self.tokenizer, "chat_template", None):
            return self.tokenizer.apply_chat_template(
                conversation=normalized_conversation,
                add_generation_prompt=add_generation_prompt,
                tokenize=tokenize,
                **kwargs,
            )

        text = "\n".join(
            str(message.get("content", "")) for message in normalized_conversation
        )
        if tokenize:
            return self.tokenizer.encode(text, add_special_tokens=False)
        return text
