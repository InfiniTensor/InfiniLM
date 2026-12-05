"""Generate HuggingFace greedy goldens for the Gemma4-Unified audio tests.

This mirrors ``generate_hf_image_golden.py`` for the encoder-free audio path:
raw 16 kHz waveform frames are projected by the language model, so the golden
contains the prompt ids, audio token span, bf16 input features and greedy
continuation with per-step top-k logits.

Example:
    python test/models/gemma4_unified/generate_hf_audio_golden.py \
        --model-path /data/models/gemma-4-12B-it \
        --audio test/models/gemma4_unified/fixtures/gemma_test_audio.wav \
        --output-json test/models/gemma4_unified/fixtures/audio_golden.json \
        --output-features \
            test/models/gemma4_unified/fixtures/audio_features_bf16.npz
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

from transformers import (  # noqa: E402
    AutoModelForMultimodalLM,
    AutoProcessor,
    LogitsProcessor,
    LogitsProcessorList,
)

HERE = Path(__file__).resolve().parent


class TopKRecorder(LogitsProcessor):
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
        "--audio",
        default=str(HERE / "fixtures" / "gemma_test_audio.wav"),
        help="Audio file used to build the reference.",
    )
    parser.add_argument(
        "--prompt",
        default="请转录并总结这段音频。",
        help="User text paired with the audio.",
    )
    parser.add_argument(
        "--output-json",
        default=str(HERE / "fixtures" / "audio_golden.json"),
        help="Destination for prompt ids, span, tokens and top-k logits.",
    )
    parser.add_argument(
        "--output-features",
        default=str(HERE / "fixtures" / "audio_features_bf16.npz"),
        help="Destination for bf16 audio waveform frames.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--device", default="cuda", help="Torch device.")
    parser.add_argument(
        "--attn-implementation",
        default="sdpa",
        choices=("sdpa", "eager", "flash_attention_2"),
        help="HuggingFace attention backend used to produce the reference.",
    )
    return parser.parse_args()


def audio_span(input_ids, audio_token_id):
    ids = input_ids.tolist()
    positions = [index for index, value in enumerate(ids) if value == audio_token_id]
    if not positions:
        raise RuntimeError("audio placeholder tokens were not found")
    return [positions[0], positions[-1] + 1]


def main():
    args = parse_args()
    processor = AutoProcessor.from_pretrained(args.model_path)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation=args.attn_implementation,
    ).to(args.device)
    model.eval()

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": args.prompt},
                {"type": "audio", "audio": str(args.audio)},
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

    features = inputs["input_features"][0]
    mask = inputs["input_features_mask"][0]
    valid = features[mask].to(torch.bfloat16).contiguous()

    generation_config = copy.deepcopy(model.generation_config)
    generation_config.do_sample = False
    generation_config.suppress_tokens = None
    generation_config.pad_token_id = 0
    generation_config.max_new_tokens = args.max_new_tokens
    eos_ids = generation_config.eos_token_id
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    generation_config.eos_token_id = eos_ids

    recorder = TopKRecorder()
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            generation_config=generation_config,
            logits_processor=LogitsProcessorList([recorder]),
        )
    generated_ids = output[0, len(prompt_ids) :].tolist()

    golden = {
        "model": args.model_path,
        "audio": Path(args.audio).name,
        "prompt": args.prompt,
        "reference": (
            "transformers AutoModelForMultimodalLM, "
            f"{args.attn_implementation}, bfloat16, greedy"
        ),
        "prompt_token_ids": prompt_ids,
        "audio_token_ranges": audio_span(inputs["input_ids"][0], 258881),
        "token_ids": generated_ids,
        "top5_token_ids": [record["token_ids"] for record in recorder.records],
        "top5_logits": [record["logits"] for record in recorder.records],
    }
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(golden, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )

    output_features = Path(args.output_features)
    output_features.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_features,
        input_features=valid.view(torch.uint16).cpu().numpy(),
    )
    print(
        f"prompt={len(prompt_ids)} span={golden['audio_token_ranges']} "
        f"generated={len(generated_ids)} features={tuple(valid.shape)}"
    )
    print(f"wrote {output_json} and {output_features}")


if __name__ == "__main__":
    main()
