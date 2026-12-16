"""Compare Gemma 4 Unified CUDA greedy outputs with Transformers.

Run with ``GEMMA4_UNIFIED_MODEL``, ``GEMMA4_UNIFIED_IMAGE``, and
``GEMMA4_UNIFIED_AUDIO`` set to the model directory and media files. The
reference and InfiniLM runs are sequential so a 32 GiB GPU can hold one 12B
model at a time.
"""

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))
DEFAULT_PROMPTS = REPO_ROOT / "test/models/gemma4_unified/gemma4_unified_prompts.jsonl"


def _read_prompts(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


TEXT_PROMPTS = _read_prompts(DEFAULT_PROMPTS)

IMAGE_PROMPT = "Describe the image in one sentence."
AUDIO_PROMPT = "Transcribe the audio in one sentence."


def _file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reference_metadata(args, cases):
    """Record inputs and runtime that determine saved HF outputs."""
    import torch

    model_dir = Path(args.model)
    if not model_dir.is_dir():
        raise SystemExit("--model must be a local checkpoint directory")
    files = sorted(
        path
        for path in model_dir.iterdir()
        if path.is_file() and (path.suffix in {".json", ".safetensors", ".model"})
    )
    if not any(path.name == "config.json" for path in files) or not any(
        path.suffix == ".safetensors" for path in files
    ):
        raise SystemExit("checkpoint must contain config.json and safetensors weights")
    media = {}
    for kind, _, media_path in cases:
        if media_path:
            path = Path(media_path)
            if not path.is_file():
                raise SystemExit(f"{kind} media does not exist: {path}")
            media[kind] = _file_sha256(path)
    return {
        "schema": 1,
        "model_files_sha256": {path.name: _file_sha256(path) for path in files},
        "media_sha256": media,
        "cases": [[kind, prompt] for kind, prompt, _ in cases],
        "max_new_tokens": args.max_new_tokens,
        "hf_audio_backend": args.hf_audio_backend,
        "transformers": importlib.metadata.version("transformers"),
        "torch": torch.__version__,
        "device_name": torch.cuda.get_device_name(0),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.environ.get("GEMMA4_UNIFIED_MODEL"))
    parser.add_argument("--image", default=os.environ.get("GEMMA4_UNIFIED_IMAGE"))
    parser.add_argument("--audio", default=os.environ.get("GEMMA4_UNIFIED_AUDIO"))
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--image-prompt", default=IMAGE_PROMPT)
    parser.add_argument("--audio-prompt", default=AUDIO_PROMPT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        choices=(1,),
        default=int(os.environ.get("GEMMA4_UNIFIED_TENSOR_PARALLEL_SIZE", "1")),
    )
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-cache-len", type=int, default=2048)
    parser.add_argument(
        "--hf-audio-backend",
        choices=("auto", "torchcodec", "librosa", "torchaudio"),
        default=os.environ.get("GEMMA4_UNIFIED_HF_AUDIO_BACKEND", "auto"),
        help="Audio decoder used only by the Transformers reference.",
    )
    parser.add_argument(
        "--reference-results",
        type=Path,
        help="Reuse saved Transformers outputs when retrying the InfiniLM run.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("gemma4_unified_cuda_bonus_results.jsonl"),
    )
    args = parser.parse_args()
    if not 0 < args.max_new_tokens < args.max_cache_len:
        parser.error("--max-cache-len must exceed a positive --max-new-tokens")
    missing = [
        name
        for name, value in (
            ("--model", args.model),
            ("--image", args.image),
            ("--audio", args.audio),
        )
        if not value
    ]
    if missing:
        parser.error(f"required inputs are missing: {', '.join(missing)}")
    return args


def _hf_messages(kind, prompt, media_path=None, processor=None, audio_backend="auto"):
    content = []
    if kind == "image":
        from PIL import Image

        content.append(
            {"type": "image", "image": Image.open(media_path).convert("RGB")}
        )
    elif kind == "audio":
        from transformers.audio_utils import load_audio

        audio_processor = getattr(processor, "_audio_processor", None)
        sampling_rate = getattr(audio_processor, "sampling_rate", 16000)
        audio = load_audio(
            media_path, sampling_rate=sampling_rate, backend=audio_backend
        )
        content.append({"type": "audio", "audio": audio})
    content.append({"type": "text", "text": prompt})
    return [{"role": "user", "content": content}]


def _infinilm_messages(kind, prompt, media_path=None):
    content = []
    if kind == "image":
        content.append({"type": "image_url", "image_url": {"url": media_path}})
    elif kind == "audio":
        content.append({"type": "audio_url", "audio_url": {"url": media_path}})
    content.append({"type": "text", "text": prompt})
    return [{"role": "user", "content": content}]


def _hf_reference(model_path, cases, max_new_tokens, audio_backend):
    import torch
    from transformers import (
        Gemma4UnifiedForConditionalGeneration,
        Gemma4UnifiedProcessor,
        cache_utils,
    )

    # Some vendor Torch builds (e.g. Mars HPCC torch 2.10) reject torch.cat
    # with negative dim=-2 when the first tensor is a 1-D empty placeholder.
    try:
        torch.cat(
            [
                torch.tensor([], dtype=torch.bfloat16, device="cuda:0"),
                torch.empty((1, 8, 10, 256), dtype=torch.bfloat16, device="cuda:0"),
            ],
            dim=-2,
        )
    except IndexError:
        dynamic_layer = getattr(cache_utils, "DynamicLayer", None)
        if dynamic_layer is not None:

            def _lazy_init_4d(self, key_states, value_states):
                self.dtype, self.device = key_states.dtype, key_states.device
                self.keys = key_states.new_empty(
                    (key_states.shape[0], key_states.shape[1], 0, key_states.shape[3])
                )
                self.values = value_states.new_empty(
                    (
                        value_states.shape[0],
                        value_states.shape[1],
                        0,
                        value_states.shape[3],
                    )
                )
                self.is_initialized = True

            dynamic_layer.lazy_initialization = _lazy_init_4d

    processor = Gemma4UnifiedProcessor.from_pretrained(model_path)
    model = Gemma4UnifiedForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
    )
    model.eval()

    outputs = []
    with torch.inference_mode():
        for kind, prompt, media_path in cases:
            messages = _hf_messages(kind, prompt, media_path, processor, audio_backend)
            inputs = processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                load_audio_backend=audio_backend,
            ).to("cuda:0")
            generated = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=max_new_tokens,
            )
            prompt_length = inputs["input_ids"].shape[-1]
            text = processor.batch_decode(
                generated[:, prompt_length:], skip_special_tokens=True
            )[0]
            outputs.append({"kind": kind, "prompt": prompt, "text": text.strip()})
            del inputs, generated

    del model, processor
    gc.collect()
    torch.cuda.empty_cache()
    return outputs


def _infinilm_outputs(
    model_path,
    cases,
    device,
    tensor_parallel_size,
    max_new_tokens,
    max_cache_len,
):
    from infinilm.llm import LLM, SamplingParams

    model = LLM(
        model_path=model_path,
        device=device,
        dtype="bfloat16",
        tensor_parallel_size=tensor_parallel_size,
        cache_type="static",
        static_cache_capacity=1,
        max_cache_len=max_cache_len,
        max_tokens=max_new_tokens,
        temperature=0.0,
        top_p=1.0,
        top_k=1,
    )
    sampling = SamplingParams(
        max_tokens=max_new_tokens,
        temperature=0.0,
        top_p=1.0,
        top_k=1,
    )
    outputs = []
    trace = os.environ.get("INFINI_OPS_TRACE_CALLS", "0") not in ("", "0")
    try:
        for index, (kind, prompt, media_path) in enumerate(cases):
            if trace:
                print(
                    f"GEMMA4_FORWARD_BEGIN {index} {kind}", file=sys.stderr, flush=True
                )
            result = model.chat(
                _infinilm_messages(kind, prompt, media_path),
                sampling_params=sampling,
                use_tqdm=False,
            )[0]
            if len(result.prompt_token_ids) + max_new_tokens > max_cache_len:
                raise RuntimeError(
                    f"{kind} case {index} exceeds the requested KV cache"
                )
            outputs.append(
                {"kind": kind, "prompt": prompt, "text": result.outputs[0].text.strip()}
            )
            if trace:
                print(f"GEMMA4_FORWARD_END {index} {kind}", file=sys.stderr, flush=True)
    finally:
        model.close()
    return outputs


def main():
    args = _arguments()
    from infinilm import _core

    text_prompts = _read_prompts(args.prompts)
    if len(text_prompts) < 20 or any(
        not isinstance(prompt, str) or not prompt.strip() for prompt in text_prompts
    ):
        raise SystemExit("--prompts must contain at least 20 JSON strings")
    cases = [
        *(("text", prompt, None) for prompt in text_prompts),
        ("image", args.image_prompt, args.image),
        ("audio", args.audio_prompt, args.audio),
    ]
    core_device = "nvidia" if args.device == "cuda" else args.device
    device_count = _core.get_device_count(core_device)
    if args.tensor_parallel_size < 1 or device_count < args.tensor_parallel_size:
        raise SystemExit(
            f"InfiniCore reports {device_count} {core_device} devices, but "
            f"tensor_parallel_size={args.tensor_parallel_size}"
        )
    print(f"InfiniCore {core_device} devices: {device_count}", flush=True)
    print(f"InfiniLM tensor parallel size: {args.tensor_parallel_size}", flush=True)
    metadata = _reference_metadata(args, cases)

    if args.reference_results:
        saved = args.reference_results.read_text(encoding="utf-8").splitlines()
        if not saved:
            raise SystemExit(f"No saved results in {args.reference_results}")
        saved_result = json.loads(saved[-1])
        if saved_result.get("reference_metadata") != metadata:
            raise SystemExit(
                "Saved reference provenance differs or is missing; regenerate "
                f"the reference instead of reusing {args.reference_results}"
            )
        references = saved_result.get("reference")
        expected_cases = [(kind, prompt) for kind, prompt, _ in cases]
        if (
            not isinstance(references, list)
            or [(row.get("kind"), row.get("prompt")) for row in references]
            != expected_cases
        ):
            raise SystemExit(
                f"Saved reference cases do not match the benchmark: {args.reference_results}"
            )
    else:
        references = _hf_reference(
            args.model, cases, args.max_new_tokens, args.hf_audio_backend
        )
    result = {"reference_metadata": metadata, "reference": references, "infinilm": None}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    outputs = _infinilm_outputs(
        args.model,
        cases,
        "cuda" if args.device == "nvidia" else args.device,
        args.tensor_parallel_size,
        args.max_new_tokens,
        args.max_cache_len,
    )
    result["infinilm"] = outputs
    args.output.write_text(
        json.dumps(result, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    mismatches = []
    for reference, output in zip(references, outputs):
        if reference["text"] != output["text"]:
            mismatches.append(
                {
                    "kind": reference["kind"],
                    "prompt": reference["prompt"],
                    "reference": reference["text"],
                    "infinilm": output["text"],
                }
            )
    if mismatches:
        raise SystemExit(
            f"{len(mismatches)}/{len(references)} greedy outputs differ; "
            f"see {args.output}"
        )
    print(
        f"Passed: {len(text_prompts)} text, one image, and one audio greedy case "
        f"match Transformers. Results: {args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
