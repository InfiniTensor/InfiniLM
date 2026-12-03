"""Generate HuggingFace greedy goldens for the Gemma4-Unified image tests.

This script mirrors ``generate_hf_golden.py`` but drives the multimodal
processor. It writes the prompt token ids, the image-token spans and the
greedy continuation, plus the bf16 patch values/positions used by the
processor alignment test.

Example:
    python test/models/gemma4_unified/generate_hf_image_golden.py \
        --model-path /data/models/gemma-4-12B-it \
        --output-json test/models/gemma4_unified/fixtures/image_golden.json \
        --output-pixels \
            test/models/gemma4_unified/fixtures/image_pixel_values_bf16.npz
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

# transformers >= 5 imports this dtype in finegrained_fp8.py. It is never used
# for bf16 inference, but MetaX torch 2.6 predates it.
if not hasattr(torch, "float8_e8m0fnu"):
    torch.float8_e8m0fnu = torch.uint8

from transformers import AutoModelForMultimodalLM, AutoProcessor  # noqa: E402

HERE = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-path",
        default="/data/models/gemma-4-12B-it",
        help="Local HuggingFace model directory.",
    )
    parser.add_argument(
        "--image",
        default=str(HERE / "fixtures" / "gemma_test_image.png"),
        help="Image used to build the reference.",
    )
    parser.add_argument(
        "--prompt",
        default="Describe this image.",
        help="User text paired with the image.",
    )
    parser.add_argument(
        "--output-json",
        default=str(HERE / "fixtures" / "image_golden.json"),
        help="Destination for prompt ids, ranges and greedy token ids.",
    )
    parser.add_argument(
        "--output-pixels",
        default=str(HERE / "fixtures" / "image_pixel_values_bf16.npz"),
        help="Destination for bf16 patch values and patch positions.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--device", default="cuda", help="Torch device.")
    parser.add_argument(
        "--attn-implementation",
        default="sdpa",
        choices=("sdpa", "eager", "flash_attention_2"),
        help="HuggingFace attention backend used to produce the reference.",
    )
    return parser.parse_args()


def image_ranges(mm_token_type_ids):
    """Return [start, end) spans of non-text token type ids."""
    ranges = []
    index = 0
    ids = mm_token_type_ids.tolist()
    while index < len(ids):
        if ids[index] == 0:
            index += 1
            continue
        start = index
        while index < len(ids) and ids[index] != 0:
            index += 1
        ranges.extend((start, index))
    return ranges


def main():
    args = parse_args()
    from PIL import Image

    processor = AutoProcessor.from_pretrained(args.model_path)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation=args.attn_implementation,
    ).to(args.device)
    model.eval()

    image = Image.open(args.image).convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": args.prompt},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = {key: value.to(args.device) for key, value in inputs.items()}
    prompt_ids = inputs["input_ids"][0].tolist()
    ranges = image_ranges(inputs["mm_token_type_ids"][0])

    pixel_values = inputs["pixel_values"][0]
    positions = inputs["image_position_ids"][0]
    valid = ~(positions == -1).all(dim=-1)
    pixel_values = pixel_values[valid].to(torch.bfloat16).contiguous()
    positions = positions[valid]

    generation_config = copy.deepcopy(model.generation_config)
    # Match InfiniLM's greedy sampler: argmax only, without the checkpoint's
    # special-token suppression list.
    generation_config.do_sample = False
    generation_config.suppress_tokens = None
    generation_config.pad_token_id = 0
    generation_config.max_new_tokens = args.max_new_tokens
    eos_ids = generation_config.eos_token_id
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    generation_config.eos_token_id = eos_ids

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            generation_config=generation_config,
        )
    generated_ids = output[0, len(prompt_ids) :].tolist()

    golden = {
        "model": args.model_path,
        "image": Path(args.image).name,
        "prompt": args.prompt,
        "reference": (
            "transformers AutoModelForMultimodalLM, "
            f"{args.attn_implementation}, bfloat16, greedy"
        ),
        "prompt_token_ids": prompt_ids,
        "visual_token_ranges": ranges,
        "token_ids": generated_ids,
    }
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(golden, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    output_pixels = Path(args.output_pixels)
    output_pixels.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_pixels,
        pixel_values=pixel_values.view(torch.uint16).cpu().numpy(),
        positions=positions.cpu().numpy(),
    )
    print(f"prompt={len(prompt_ids)} ranges={ranges} generated={len(generated_ids)}")
    print(f"wrote {output_json} and {output_pixels}")


if __name__ == "__main__":
    main()
