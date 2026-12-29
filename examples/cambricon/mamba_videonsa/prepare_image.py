"""Prepare the reference image prompt and text continuation without shipping data."""

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image
from transformers import AutoProcessor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("image", type=Path)
    parser.add_argument("context", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    question = "Describe the vehicle and route number shown in this image in detail."
    start = (
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>" + question
    )
    closing = "<|im_end|>\n<|im_start|>assistant\n"
    processor = AutoProcessor.from_pretrained(args.model)
    tok = processor.tokenizer
    image = Image.open(args.image).convert("RGB")
    inputs = processor(text=[start + closing], images=[image], return_tensors="pt")
    ids = inputs.input_ids[0].tolist()
    tail = tok.encode(closing, add_special_tokens=False)
    if ids[-len(tail) :] != tail or ids.count(151655) != 234:
        raise ValueError("Expected the reference template with 234 visual tokens")
    doc = json.loads(args.context.read_text())
    result = dict(
        base_ids=ids,
        question_end=len(ids) - len(tail),
        spacer=tok.encode("\n\n", add_special_tokens=False),
        context=tok.encode(doc["text"], add_special_tokens=False),
        image_sha256=hashlib.sha256(args.image.read_bytes()).hexdigest(),
    )
    with args.out.open("x") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main()
