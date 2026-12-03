"""Generate HuggingFace greedy goldens for the Gemma4-Unified text tests.

The released checkpoint is saved with transformers 5.10, so this script must
run in an environment with transformers >= 5. The MetaX torch build used by
InfiniLM does not define ``torch.float8_e8m0fnu``, which current transformers
imports eagerly even for bf16 inference; install a placeholder before the
transformers import.

Example:
    python test/models/gemma4_unified/generate_hf_golden.py \
        --model-path /data/models/gemma-4-12B-it \
        --output test/models/gemma4_unified/fixtures/text_golden.json
"""

import argparse
import copy
import json
from pathlib import Path

import torch

# transformers >= 5 imports this dtype in finegrained_fp8.py. It is never used
# for bf16 inference, but MetaX torch 2.6 predates it.
if not hasattr(torch, "float8_e8m0fnu"):
    torch.float8_e8m0fnu = torch.uint8

from transformers import (  # noqa: E402
    AutoModelForMultimodalLM,
    AutoProcessor,
    LogitsProcessor,
    LogitsProcessorList,
)

HERE = Path(__file__).resolve().parent


class TopKRecorder(LogitsProcessor):
    """Record the reference top-k candidates for every generated position."""

    def __init__(self, k: int = 5):
        self.k = k
        self.records = []

    def __call__(self, input_ids, scores):
        top = torch.topk(scores[0].float(), self.k)
        self.records.append(
            {
                "token_ids": top.indices.tolist(),
                "logits": top.values.tolist(),
            }
        )
        return scores


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        default="/data/models/gemma-4-12B-it",
        help="Local HuggingFace model directory.",
    )
    parser.add_argument(
        "--prompts",
        default=str(HERE / "text_prompts.json"),
        help="Prompt file produced alongside this script.",
    )
    parser.add_argument(
        "--output",
        default=str(HERE / "fixtures" / "text_golden.json"),
        help="Destination for the generated golden token ids.",
    )
    parser.add_argument("--device", default="cuda", help="Torch device.")
    parser.add_argument(
        "--attn-implementation",
        default=None,
        choices=("sdpa", "eager", "flash_attention_2"),
        help="HuggingFace attention backend used to produce the reference.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Only process the first N prompts (0 means all).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    prompt_entries = json.loads(Path(args.prompts).read_text(encoding="utf-8"))[
        "prompts"
    ]
    if args.limit > 0:
        prompt_entries = prompt_entries[: args.limit]

    processor = AutoProcessor.from_pretrained(args.model_path)
    model_kwargs = {
        "dtype": torch.bfloat16,
        "low_cpu_mem_usage": True,
    }
    if args.attn_implementation is not None:
        model_kwargs["attn_implementation"] = args.attn_implementation
    model = AutoModelForMultimodalLM.from_pretrained(args.model_path, **model_kwargs)
    model.to(args.device)
    model.eval()

    generation_config = copy.deepcopy(model.generation_config)
    # Match InfiniLM's greedy sampler: argmax only, without the checkpoint's
    # special-token suppression list.
    generation_config.do_sample = False
    generation_config.suppress_tokens = None
    generation_config.pad_token_id = 0
    eos_ids = generation_config.eos_token_id
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    generation_config.eos_token_id = eos_ids

    golden = {"prompts": {}}
    with torch.inference_mode():
        for index, entry in enumerate(prompt_entries, start=1):
            text = processor.apply_chat_template(
                [{"role": "user", "content": entry["prompt"]}],
                add_generation_prompt=True,
                tokenize=False,
                enable_thinking=False,
            )
            inputs = processor(text=text, return_tensors="pt")
            inputs = {key: value.to(args.device) for key, value in inputs.items()}
            generation_config.max_new_tokens = int(entry["max_new_tokens"])
            recorder = TopKRecorder()
            output = model.generate(
                **inputs,
                generation_config=generation_config,
                logits_processor=LogitsProcessorList([recorder]),
            )
            prompt_ids = inputs["input_ids"][0].tolist()
            generated_ids = output[0, len(prompt_ids) :].tolist()
            if len(recorder.records) != len(generated_ids):
                raise RuntimeError(
                    f"{entry['id']}: recorded {len(recorder.records)} steps for "
                    f"{len(generated_ids)} generated tokens"
                )
            golden["prompts"][entry["id"]] = {
                "prompt_token_ids": prompt_ids,
                "token_ids": generated_ids,
                "top5_token_ids": [record["token_ids"] for record in recorder.records],
                "top5_logits": [record["logits"] for record in recorder.records],
            }
            print(
                f"[{index}/{len(prompt_entries)}] {entry['id']}: "
                f"prompt={len(prompt_ids)} generated={len(generated_ids)}"
            )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(golden, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
