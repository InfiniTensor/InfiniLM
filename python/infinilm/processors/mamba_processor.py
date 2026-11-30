from typing_extensions import override

from ..llm.scheduler import SchedulerOutput
from ..llm.static_scheduler import StaticSchedulerOutput
from .basic_llm_processor import BasicLLMProcessor
from .recurrent_inputs import append_recurrent_state_inputs


class MambaProcessor(BasicLLMProcessor):
    @override
    def build_model_inputs(
        self,
        scheduler_output: SchedulerOutput | StaticSchedulerOutput,
        temperature: float = 1.0,
        top_p: float = 0.8,
        top_k: int = 1,
        **kwargs,
    ) -> dict:
        model_inputs = super().build_model_inputs(
            scheduler_output, temperature, top_p, top_k, **kwargs
        )
        if isinstance(scheduler_output, SchedulerOutput):
            append_recurrent_state_inputs(model_inputs, scheduler_output)
        else:
            from .. import _core as infinicore

            # Physical scheduler rows start at zero. Recurrent cache row zero
            # stays read-only so a new request always begins in the zero state.
            final = [row + 1 for row in scheduler_output.physical_rows]
            initial = [0] * len(final) if scheduler_output.is_prefill else final
            model_inputs["mamba_init_state_indices"] = infinicore.from_list(
                initial, dtype=infinicore.int32
            )
            model_inputs["mamba_final_state_indices"] = infinicore.from_list(
                final, dtype=infinicore.int32
            )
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
