from __future__ import annotations

from itertools import accumulate
from typing import TYPE_CHECKING

from typing_extensions import override

from infinilm._v4_profile import PROFILE as _v4_profile

from .processor import InfinilmProcessor

if TYPE_CHECKING:
    from ..llm.scheduler import SchedulerOutput
    from ..llm.static_scheduler import StaticSchedulerOutput


class BasicLLMProcessor(InfinilmProcessor):
    def __init__(self, model_dir_path: str):
        import json
        from pathlib import Path

        from transformers import AutoTokenizer

        # A converted FM9G checkpoint uses Qwen2 layers but keeps its original
        # SentencePiece-style tokenizer. Preserve the serialized backend.
        root = Path(model_dir_path)
        meta = root / "tokenizer_config.json"
        model_config = root / "config.json"
        if (
            meta.is_file()
            and (root / "tokenizer.json").is_file()
            and model_config.is_file()
            and json.loads(meta.read_text(encoding="utf-8")).get("tokenizer_class")
            == "LlamaTokenizerFast"
            and json.loads(model_config.read_text(encoding="utf-8")).get("model_type")
            == "qwen2"
        ):
            from transformers import PreTrainedTokenizerFast

            self.fm9g_decode_stream = True
            self.tokenizer = PreTrainedTokenizerFast.from_pretrained(
                model_dir_path, local_files_only=True
            )
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_dir_path, trust_remote_code=True
            )

    if _v4_profile == "dynamic_offset":

        def _tensor_from_list(self, data, dtype):
            from .. import _core as infinicore

            return infinicore.from_list(data, dtype=dtype)

    @override
    def __call__(self, prompt: str, return_tensors: str = None, **kwargs) -> dict:
        # add_special_tokens=False Prevent duplicate BOS token for Llama-3/3.1 models.
        # The `prompt` string here is already rendered by `apply_chat_template(tokenize=False)`,
        # which explicitly includes the `<|begin_of_text|>` (BOS) token at the start.
        # Since `LlamaTokenizerFast` defaults to `add_bos_token=True`, calling the tokenizer
        # with the default `add_special_tokens=True` would prepend a second BOS token.
        # This shifts the RoPE positional encodings by 1 and causes greedy decoding outputs
        # to diverge significantly from HuggingFace. We must explicitly disable it.
        if return_tensors is None:
            return self.tokenizer(prompt, add_special_tokens=False)
        if return_tensors == "infini":
            from .. import _core as infinicore

            arrays = self.tokenizer(
                prompt, return_tensors="np", add_special_tokens=False
            )
            return {key: infinicore.from_numpy(array) for key, array in arrays.items()}

        # Delegate native tokenizer formats (and their unsupported-mode errors).
        return self.tokenizer(
            prompt, return_tensors=return_tensors, add_special_tokens=False
        )

    @override
    def apply_chat_template(
        self,
        conversation,
        add_generation_prompt: bool = False,
        tokenize: bool = True,
        **kwargs,
    ):
        normalized_conversation = self._normalize_text_messages(conversation)
        return self.tokenizer.apply_chat_template(
            conversation=normalized_conversation,
            add_generation_prompt=add_generation_prompt,
            tokenize=tokenize,
            **kwargs,
        )

    @staticmethod
    def _normalize_text_messages(conversation):
        normalized_conversation = []
        for message in conversation:
            if isinstance(message["content"], list):
                assert len(message["content"]) == 1, (
                    "Only one content item supported in list"
                )
                content_item = message["content"][0]
                assert "type" in content_item and "text" in content_item, (
                    "Content dict must have 'type' and 'text' keys"
                )
                normalized_conversation.append(
                    {**message, "content": content_item["text"]}
                )
            else:
                normalized_conversation.append(message)
        return normalized_conversation

    @override
    def build_model_inputs(
        self,
        scheduler_output: SchedulerOutput | StaticSchedulerOutput,
        temperature: float = 1.0,
        top_p: float = 0.8,
        top_k: int = 1,
        **kwargs,
    ) -> dict:
        """Process a batch of data and return a dictionary of model inputs."""
        # Importing the engine during processor registration would form a cycle.
        from ..llm.scheduler import SchedulerOutput
        from ..llm.static_scheduler import StaticSchedulerOutput

        if isinstance(scheduler_output, StaticSchedulerOutput):
            return self._build_model_input_from_static_scheduler_output(
                scheduler_output, temperature, top_p, top_k
            )
        elif isinstance(scheduler_output, SchedulerOutput):
            return self._build_model_input_from_batch_scheduler_output(
                scheduler_output, temperature, top_p, top_k
            )
        else:
            raise ValueError(
                "scheduler_output must be an instance of SchedulerOutput or StaticSchedulerOutput"
            )

    def _build_model_input_from_static_scheduler_output(
        self, scheduler_output: StaticSchedulerOutput, temperature, top_p, top_k
    ) -> dict:
        """Construct model inputs for prefill or decode phase.

        Static cache model inputs:

        Prefill phase (with prefix cache reuse):
            - input_ids: Tokens after the cached prefix [1, prompt_length - prefix_hit_len]
            - position_ids: [prefix_hit_len, ..., prompt_length-1]
            - past_kv_lengths: [prefix_hit_len]  (reuse cached prefix)
            - total_kv_lengths: [prompt_length]

        Decode phase:
            - input_ids: Only the last generated token [1, 1]
            - position_ids: [current_position] (position in full sequence)
            - past_kv_lengths: [num_local_cached_tokens]
            - total_kv_lengths: [total_tokens]
        """
        from .. import _core as infinicore

        """Build model input from static scheduler output."""
        if scheduler_output.num_requests > 1:
            if _v4_profile == "block_fp8":
                pass
            else:
                if scheduler_output.is_prefill:
                    raise ValueError("static multi-row forward only supports decode")
            rows = scheduler_output.physical_rows
            count = scheduler_output.num_requests
            if (
                len(scheduler_output.scheduled_requests) != count
                or len(rows) != count
                or len(set(rows)) != count
                or any(
                    row < 0 or row >= scheduler_output.cache_capacity for row in rows
                )
                or scheduler_output.cache_row_length <= 0
            ):
                if _v4_profile == "block_fp8":
                    raise ValueError("static batch requires distinct physical rows")
                else:
                    raise ValueError(
                        "static decode requires two distinct physical rows"
                    )
            input_ids = []
            position_ids = []
            past_lengths = []
            total_lengths = []
            slots = []
            for req, row in zip(scheduler_output.scheduled_requests, rows):
                total = req.get_total_length()
                past = total - 1
                if (
                    past < 0
                    or total > scheduler_output.cache_row_length
                    or total > 2**31 - 1
                    or (not req.generated_token_ids and not req.prompt_token_ids)
                ):
                    raise ValueError(
                        "static decode length or token exceeds its cache row"
                    )
                if _v4_profile == "block_fp8":
                    if scheduler_output.is_prefill:
                        tokens = req.get_input_tokens()[
                            scheduler_output.prefix_hit_len :
                        ]
                        past = scheduler_output.prefix_hit_len
                        position_ids.append(list(range(past, total)))
                        base = row * scheduler_output.cache_row_length
                        slots.extend(range(base + past, base + total))
                    else:
                        tokens = [
                            req.generated_token_ids[-1]
                            if req.generated_token_ids
                            else req.prompt_token_ids[-1]
                        ]
                        position_ids.append([past])
                        slots.append(row * scheduler_output.cache_row_length + past)
                    input_ids.append(tokens)
                else:
                    last_token = (
                        req.generated_token_ids[-1]
                        if req.generated_token_ids
                        else req.prompt_token_ids[-1]
                    )
                    input_ids.append([last_token])
                    position_ids.append([past])
                past_lengths.append(past)
                total_lengths.append(total)
                if _v4_profile != "block_fp8":
                    slots.append(row * scheduler_output.cache_row_length + past)
            if sum(total_lengths) > 2**31 - 1:
                raise ValueError(
                    "static decode cumulative sequence length overflows int32"
                )
            if _v4_profile == "block_fp8":
                return {
                    "input_ids": infinicore.from_list(
                        input_ids, dtype=infinicore.int64
                    ),
                    "position_ids": infinicore.from_list(
                        position_ids, dtype=infinicore.int64
                    ),
                    "past_kv_lengths": infinicore.from_list(
                        past_lengths, dtype=infinicore.int32
                    ),
                    "total_kv_lengths": infinicore.from_list(
                        total_lengths, dtype=infinicore.int32
                    ),
                    "input_offsets": infinicore.from_list(
                        [i * len(input_ids[0]) for i in range(count + 1)],
                        dtype=infinicore.int32,
                    ),
                    "cu_seqlens": infinicore.from_list(
                        list(accumulate(total_lengths, initial=0)),
                        dtype=infinicore.int32,
                    ),
                    "block_tables": infinicore.from_list(
                        [[row] for row in rows], dtype=infinicore.int32
                    ),
                    "slot_mapping": infinicore.from_list(slots, dtype=infinicore.int64),
                    "temperature": temperature,
                    "top_k": top_k,
                    "top_p": top_p,
                }
            elif _v4_profile == "dynamic_offset":
                return {
                    "input_ids": self._tensor_from_list(
                        input_ids, dtype=infinicore.int64
                    ),
                    "position_ids": self._tensor_from_list(
                        position_ids, dtype=infinicore.int64
                    ),
                    "past_kv_lengths": self._tensor_from_list(
                        past_lengths, dtype=infinicore.int32
                    ),
                    "total_kv_lengths": self._tensor_from_list(
                        total_lengths, dtype=infinicore.int32
                    ),
                    "input_offsets": self._tensor_from_list(
                        list(range(count + 1)), dtype=infinicore.int32
                    ),
                    "cu_seqlens": self._tensor_from_list(
                        [0] + [sum(total_lengths[:i]) for i in range(1, count + 1)],
                        dtype=infinicore.int32,
                    ),
                    "block_tables": self._tensor_from_list(
                        [[row] for row in rows], dtype=infinicore.int32
                    ),
                    "slot_mapping": self._tensor_from_list(
                        slots, dtype=infinicore.int64
                    ),
                    "temperature": temperature,
                    "top_k": top_k,
                    "top_p": top_p,
                }
            else:
                return {
                    "input_ids": infinicore.from_list(
                        input_ids, dtype=infinicore.int64
                    ),
                    "position_ids": infinicore.from_list(
                        position_ids, dtype=infinicore.int64
                    ),
                    "past_kv_lengths": infinicore.from_list(
                        past_lengths, dtype=infinicore.int32
                    ),
                    "total_kv_lengths": infinicore.from_list(
                        total_lengths, dtype=infinicore.int32
                    ),
                    "input_offsets": infinicore.from_list(
                        list(range(count + 1)), dtype=infinicore.int32
                    ),
                    "cu_seqlens": infinicore.from_list(
                        [0] + [sum(total_lengths[:i]) for i in range(1, count + 1)],
                        dtype=infinicore.int32,
                    ),
                    "block_tables": infinicore.from_list(
                        [[row] for row in rows], dtype=infinicore.int32
                    ),
                    "slot_mapping": infinicore.from_list(slots, dtype=infinicore.int64),
                    "temperature": temperature,
                    "top_k": top_k,
                    "top_p": top_p,
                }
        if scheduler_output.num_requests != 1:
            raise ValueError("static scheduler output requires one or two requests")
        req = scheduler_output.scheduled_requests[0]

        if scheduler_output.is_prefill:
            # Prefill: only send tokens not already in cache
            tokens = req.get_input_tokens()
            prefix_hit_len = scheduler_output.prefix_hit_len
            input_tokens = tokens[prefix_hit_len:]
            input_ids = [input_tokens]
            position_ids = [list(range(prefix_hit_len, len(tokens)))]
            past_kv_len = prefix_hit_len
            total_kv_len = len(tokens)
            input_offsets = [0, len(input_tokens)]
        else:
            # Decode: send only the last generated token
            last_token = (
                req.generated_token_ids[-1]
                if req.generated_token_ids
                else req.prompt_token_ids[-1]
            )
            current_position = req.get_total_length() - 1
            input_ids = [[last_token]]
            position_ids = [[current_position]]
            past_kv_len = current_position
            total_kv_len = req.get_total_length()
            input_offsets = [0, 1]

        row = scheduler_output.physical_row
        if (
            row < 0
            or row >= scheduler_output.cache_capacity
            or scheduler_output.cache_row_length <= 0
            or past_kv_len < 0
            or not input_ids[0]
            or total_kv_len != past_kv_len + len(input_ids[0])
            or total_kv_len > scheduler_output.cache_row_length
        ):
            raise ValueError("static scheduler supplied an invalid cache row")
        slot_mapping = [
            row * scheduler_output.cache_row_length + past_kv_len + token
            for token in range(len(input_ids[0]))
        ]
        if _v4_profile == "dynamic_offset":
            return {
                "input_ids": self._tensor_from_list(input_ids, dtype=infinicore.int64),
                "position_ids": self._tensor_from_list(
                    position_ids, dtype=infinicore.int64
                ),
                "past_kv_lengths": self._tensor_from_list(
                    [past_kv_len], dtype=infinicore.int32
                ),
                "total_kv_lengths": self._tensor_from_list(
                    [total_kv_len], dtype=infinicore.int32
                ),
                "input_offsets": self._tensor_from_list(
                    input_offsets, dtype=infinicore.int32
                ),
                "cu_seqlens": self._tensor_from_list(
                    [0, total_kv_len], dtype=infinicore.int32
                ),
                "block_tables": (
                    self._tensor_from_list([[row]], dtype=infinicore.int32)
                    if scheduler_output.cache_capacity > 1
                    else None
                ),
                "slot_mapping": (
                    self._tensor_from_list(slot_mapping, dtype=infinicore.int64)
                    if scheduler_output.cache_capacity > 1
                    else None
                ),
                "temperature": temperature,
                "top_k": top_k,
                "top_p": top_p,
            }
        else:
            return {
                "input_ids": infinicore.from_list(input_ids, dtype=infinicore.int64),
                "position_ids": infinicore.from_list(
                    position_ids, dtype=infinicore.int64
                ),
                "past_kv_lengths": infinicore.from_list(
                    [past_kv_len], dtype=infinicore.int32
                ),
                "total_kv_lengths": infinicore.from_list(
                    [total_kv_len], dtype=infinicore.int32
                ),
                "input_offsets": infinicore.from_list(
                    input_offsets, dtype=infinicore.int32
                ),
                "cu_seqlens": infinicore.from_list(
                    [0, total_kv_len], dtype=infinicore.int32
                ),
                "block_tables": (
                    infinicore.from_list([[row]], dtype=infinicore.int32)
                    if scheduler_output.cache_capacity > 1
                    else None
                ),
                "slot_mapping": (
                    infinicore.from_list(slot_mapping, dtype=infinicore.int64)
                    if scheduler_output.cache_capacity > 1
                    else None
                ),
                "temperature": temperature,
                "top_k": top_k,
                "top_p": top_p,
            }

    def _build_model_input_from_batch_scheduler_output(
        self, scheduler_output: SchedulerOutput, temperature, top_p, top_k
    ) -> dict:
        """Construct model inputs for prefill or decode phase.

        Prefill phase:
            - input_ids: Flattened token list (excluding cached tokens)
            - position_ids: Position IDs for new tokens in complete sequence
            - past_kv_lengths: Number of cached tokens per request
            - total_kv_lengths: Total tokens (cached + new) per request
            - input_offsets: Start position of each request in flattened array
            - block_tables: Padded block_table for each request
            - slot_mapping: Token to slot mappings

        Decode phase:
            - input_ids: Only last generated token per request
            - position_ids: Position of last token in complete sequence
            - past_kv_lengths: Number of cached tokens per request
            - total_kv_lengths: Total sequence length per request
            - input_offsets: Offsets for each request
            - block_tables: Padded block_table for each request
            - slot_mapping: Single slot per request
        """
        from .. import _core as infinicore

        if not scheduler_output.scheduled_requests:
            raise RuntimeError(
                "build_model_inputs called with empty scheduled_requests"
            )

        tokens = []
        seq_lens = []
        seq_offsets = [0]
        block_tables = []
        if _v4_profile == "dynamic_offset":
            deepseek_v4_block_tables = {
                "ratio4_block_tables": [],
                "ratio128_block_tables": [],
                "state4_block_tables": [],
                "state128_block_tables": [],
            }
        slot_mapping = []
        cached_lens = []
        position_ids = []
        cu_seqlens = [0]

        max_block_table_len = max(
            len(req.block_table) for req in scheduler_output.scheduled_requests
        )
        current_offset = 0

        for row, req in enumerate(scheduler_output.scheduled_requests):
            num_cached = req.num_local_cached_tokens
            if _v4_profile == "dynamic_offset":
                if row >= scheduler_output.num_decode_requests:
                    # Prefill phase
                    req_tokens = req.get_prefill_tokens()
                    # A chunked prefill schedules only part of the
                    # remaining prompt; past KV covers num_cached.
                    compute_end = num_cached + (
                        req.num_scheduled_tokens
                        if req.num_scheduled_tokens is not None
                        else len(req_tokens) - num_cached
                    )
                    tokens_to_compute = req_tokens[num_cached:compute_end]
                    tokens.extend(tokens_to_compute)

                    compute_len = len(tokens_to_compute)
                    # KV total length: cached prefix plus this step's
                    # tokens (equals the full prompt for whole prefills).
                    seq_len = num_cached + compute_len
                    seq_lens.append(seq_len)

                    current_offset += compute_len
                    seq_offsets.append(current_offset)

                    slot_mapping.extend(req.slot_mapping)
                    cached_lens.append(num_cached)
                    position_ids.extend(range(num_cached, num_cached + compute_len))

                else:
                    # Decode phase
                    seq_len = req.get_total_length()
                    last_token = (
                        req.generated_token_ids[-1]
                        if req.generated_token_ids
                        else req.prompt_token_ids[-1]
                    )
                    tokens.append(last_token)
                    seq_lens.append(seq_len)

                    current_offset += 1
                    seq_offsets.append(current_offset)

                    slot_mapping.extend(req.slot_mapping)
                    cached_lens.append(num_cached)
                    position_ids.append(seq_len - 1)
            else:
                if row >= scheduler_output.num_decode_requests:
                    # Prefill phase
                    req_tokens = req.get_input_tokens()
                    # A chunked prefill schedules only part of the
                    # remaining prompt; past KV covers num_cached.
                    compute_end = num_cached + (
                        req.num_scheduled_tokens
                        if req.num_scheduled_tokens is not None
                        else len(req_tokens) - num_cached
                    )
                    tokens_to_compute = req_tokens[num_cached:compute_end]
                    tokens.extend(tokens_to_compute)

                    compute_len = len(tokens_to_compute)
                    # KV total length: cached prefix plus this step's
                    # tokens (equals the full prompt for whole prefills).
                    seq_len = num_cached + compute_len
                    seq_lens.append(seq_len)

                    current_offset += compute_len
                    seq_offsets.append(current_offset)

                    slot_mapping.extend(req.slot_mapping)
                    cached_lens.append(num_cached)
                    position_ids.extend(range(num_cached, num_cached + compute_len))

                else:
                    # Decode phase
                    seq_len = req.get_total_length()
                    last_token = (
                        req.generated_token_ids[-1]
                        if req.generated_token_ids
                        else req.prompt_token_ids[-1]
                    )
                    tokens.append(last_token)
                    seq_lens.append(seq_len)

                    current_offset += 1
                    seq_offsets.append(current_offset)

                    slot_mapping.extend(req.slot_mapping)
                    cached_lens.append(num_cached)
                    position_ids.append(seq_len - 1)

            # Pad block_table to same length
            padded_block_table = req.block_table + [-1] * (
                max_block_table_len - len(req.block_table)
            )
            block_tables.append(padded_block_table)
            if _v4_profile == "dynamic_offset":
                for field_name, tables in deepseek_v4_block_tables.items():
                    tables.append(getattr(req, field_name[:-1]))
            cu_seqlens.append(cu_seqlens[-1] + seq_len)
        if _v4_profile == "dynamic_offset":
            # Decode block IDs change only on allocation or recycling. Compare
            # every entry, including padding and recycled (-1) slots, on reuse.
            cache_tables = scheduler_output.num_decode_requests == len(
                scheduler_output.scheduled_requests
            ) and bool(deepseek_v4_block_tables["ratio4_block_tables"][0])

            def table_tensor(name, rows):
                if not cache_tables:
                    return self._tensor_from_list(rows, dtype=infinicore.int32)
                if not hasattr(self, "_v4_page_snapshots"):
                    self._v4_page_snapshots = {}
                previous = self._v4_page_snapshots.get(name)
                if previous is not None and previous[0] == rows:
                    return previous[1]
                tensor = self._tensor_from_list(rows, dtype=infinicore.int32)
                self._v4_page_snapshots[name] = ([row[:] for row in rows], tensor)
                return tensor

            def padded_deepseek_v4_table(field_name):
                tables = deepseek_v4_block_tables[field_name]
                if not tables:
                    return None
                width = max(len(table) for table in tables)
                if width == 0:
                    return None
                return table_tensor(
                    field_name,
                    [
                        table
                        if len(table) == width
                        else table + [-1] * (width - len(table))
                        for table in tables
                    ],
                )

            return {
                "input_ids": self._tensor_from_list([tokens], dtype=infinicore.int64),
                "position_ids": self._tensor_from_list(
                    position_ids, dtype=infinicore.int64
                ),
                "past_kv_lengths": self._tensor_from_list(
                    cached_lens, dtype=infinicore.int32
                ),
                "total_kv_lengths": self._tensor_from_list(
                    seq_lens, dtype=infinicore.int32
                ),
                "input_offsets": self._tensor_from_list(
                    seq_offsets, dtype=infinicore.int32
                ),
                "cu_seqlens": self._tensor_from_list(
                    cu_seqlens, dtype=infinicore.int32
                ),
                "block_tables": table_tensor("block_tables", block_tables),
                "ratio4_block_tables": padded_deepseek_v4_table("ratio4_block_tables"),
                "ratio128_block_tables": padded_deepseek_v4_table(
                    "ratio128_block_tables"
                ),
                "state4_block_tables": padded_deepseek_v4_table("state4_block_tables"),
                "state128_block_tables": padded_deepseek_v4_table(
                    "state128_block_tables"
                ),
                "slot_mapping": self._tensor_from_list(
                    slot_mapping, dtype=infinicore.int64
                ),
                "temperature": temperature,
                "top_k": top_k,
                "top_p": top_p,
            }
        else:
            return {
                "input_ids": infinicore.from_list([tokens], dtype=infinicore.int64),
                "position_ids": infinicore.from_list(
                    position_ids, dtype=infinicore.int64
                ),
                "past_kv_lengths": infinicore.from_list(
                    cached_lens, dtype=infinicore.int32
                ),
                "total_kv_lengths": infinicore.from_list(
                    seq_lens, dtype=infinicore.int32
                ),
                "input_offsets": infinicore.from_list(
                    seq_offsets, dtype=infinicore.int32
                ),
                "cu_seqlens": infinicore.from_list(cu_seqlens, dtype=infinicore.int32),
                "block_tables": infinicore.from_list(
                    block_tables, dtype=infinicore.int32
                ),
                "slot_mapping": infinicore.from_list(
                    slot_mapping, dtype=infinicore.int64
                ),
                "temperature": temperature,
                "top_k": top_k,
                "top_p": top_p,
            }

    @override
    def get_tokenizer(self):
        return self.tokenizer

    @override
    def get_mm_token_index_list(
        self, prompt_token_ids, image_ids=None, video_ids=None, audio_ids=None, **kwargs
    ):
        return []
