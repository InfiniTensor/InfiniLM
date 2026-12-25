"""Benchmark one Gemma 4 request at a time using the Section 8.2 workload."""

import argparse
import json
import os
import re
import shutil
import subprocess
from contextlib import closing, contextmanager
from pathlib import Path
from statistics import median
from threading import Event, Thread
from time import perf_counter
from unittest.mock import patch
from uuid import uuid4

try:
    # Preload PyTorch before _infinilm on MetaX to avoid exit-time libtorch
    # destructor conflicts with libinfiniops (SIGABRT).
    import torch  # noqa: F401
except ImportError:
    pass

MEDIA_PROMPTS = {
    "image": "Describe the main subject of this image.",
    "audio": "Transcribe the speech in this audio clip.",
}
METRICS = {
    "generated_tokens_per_second": "generated tokens/s",
    "ttft_ms": "TTFT (ms)",
    "prefill_ms": "prefill (ms)",
    "decode_ms": "decode (ms)",
    "peak_device_memory_mib": "peak device memory (MiB)",
}
MIB = 2**20


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--device", default="metax")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument(
        "--mode",
        choices=("text", "image", "audio", "all"),
        default="text",
        help="All runs the supported modalities with one shared static cache",
    )
    parser.add_argument("--image-path", type=Path)
    parser.add_argument("--audio-path", type=Path)
    parser.add_argument(
        "--input-tokens", type=int, default=2048, help="Text input length"
    )
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    if (
        min(args.tp, args.input_tokens, args.output_tokens, args.runs) < 1
        or args.warmup < 0
    ):
        parser.error(
            "TP, token counts, and runs must be positive; warmup must be nonnegative"
        )

    args.model_path = args.model_path.expanduser().resolve()
    try:
        config = json.loads(
            (args.model_path / "config.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        parser.error(f"Cannot read model config: {exc}")
    if config.get("model_type") not in {"gemma4", "gemma4_text"}:
        parser.error("--model-path must point to a Gemma 4 checkpoint")
    supported = ["text"]
    for mode, key in (("image", "vision_config"), ("audio", "audio_config")):
        if config.get(key) is not None:
            supported.append(mode)
    modes = supported if args.mode == "all" else [args.mode]
    for mode in modes:
        if mode not in supported:
            parser.error(f"This checkpoint does not support {mode}")
        if mode != "text":
            path = getattr(args, f"{mode}_path")
            if path is None or not path.expanduser().is_file():
                parser.error(
                    f"--{mode}-path must point to a local file for {mode} mode"
                )
            setattr(args, f"{mode}_path", path.expanduser().resolve())
    return args, config, modes


def build_text_tokens(tokenizer, length):
    seed = tokenizer.encode(
        "The benchmark measures how quickly a language model generates text. ",
        add_special_tokens=False,
    )
    if not seed:
        raise ValueError("The model tokenizer returned an empty benchmark seed")
    prefix = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    repeats, rest = divmod(length - len(prefix), len(seed))
    return prefix + seed * repeats + seed[:rest]


def prepare_inputs(args, modes):
    from infinilm.multimodal.multimodal import resolve_multimodal_inputs
    from infinilm.processors import AutoInfinilmProcessor

    processor = AutoInfinilmProcessor.from_pretrained(str(args.model_path))
    inputs = {}
    for mode in modes:
        if mode == "text":
            tokens = build_text_tokens(processor.get_tokenizer(), args.input_tokens)
            inputs[mode] = (tokens, len(tokens))
            continue

        if mode == "image":
            media = {"type": "image_url", "image_url": {"url": str(args.image_path)}}
        else:
            media = {"type": "audio", "path": str(args.audio_path)}
        messages = [
            {
                "role": "user",
                "content": [media, {"type": "text", "text": MEDIA_PROMPTS[mode]}],
            }
        ]
        # Size the static cache from the fully expanded media prompt. Every
        # measured LLM.chat request still reads and preprocesses the original file.
        resolved = resolve_multimodal_inputs(messages, allow_audio=True)
        features = processor.encode_multimodal_chat_inputs(
            messages,
            images=resolved["images"],
            videos=resolved["videos"],
            audios=resolved["audios"],
            add_generation_prompt=True,
            return_tensors="pt",
        )
        inputs[mode] = (messages, features["input_ids"].shape[-1])
    return inputs


def generate_text(engine, tokens, sampling):
    from infinilm.llm.request import InferenceRequest

    # The high-level generate() accepts strings. Submitting token IDs directly
    # keeps the requested length exact without a decode/encode round trip.
    request = InferenceRequest(
        request_id=f"bench-{uuid4().hex}",
        prompt_token_ids=tokens,
        sampling_params=sampling,
        eos_token_ids=engine.eos_token_ids,
    )
    engine.add_request(request)
    while not request.is_finished():
        engine.step()
    return [request.to_request_output()]


def read_metax_memory(executable, indices):
    try:
        output = subprocess.run(
            [executable],
            capture_output=True,
            text=True,
            errors="replace",
            check=True,
            timeout=3,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None

    # C500 mx-smi prints a device header followed by its used/total MiB row.
    memory = {}
    index = None
    for line in output.splitlines():
        header = re.match(r"^\s*\|\s*(\d+)\s+MetaX\b", line)
        if header:
            index = header[1]
        used = re.search(r"\|\s*(\d+)\s*/\s*\d+\s*MiB\s*\|", line)
        if index is not None and used:
            memory[index] = int(used[1]) * MIB
            index = None
    if all(index in memory for index in indices):
        return max(memory[index] for index in indices)
    return None


@contextmanager
def peak_memory(device, tp):
    reading = {"peak_device_memory_mib": None, "memory_source": None}
    executable = shutil.which("mx-smi") if device == "metax" else None
    visible = os.getenv("MACA_VISIBLE_DEVICES") or os.getenv("CUDA_VISIBLE_DEVICES")
    indices = (
        tuple(index.strip() for index in visible.split(",")[:tp])
        if visible
        else tuple(map(str, range(tp)))
    )
    if (
        executable
        and len(indices) == tp
        and all(index.isdecimal() for index in indices)
    ):
        first = read_metax_memory(executable, indices)
        if first is not None:
            samples = [first]
            stop = Event()

            def poll():
                while not stop.wait(0.2):
                    sample = read_metax_memory(executable, indices)
                    if sample is not None:
                        samples.append(sample)

            worker = Thread(target=poll, name="mx-smi-sampler")
            worker.start()
            try:
                yield reading
            finally:
                stop.set()
                worker.join()
                last = read_metax_memory(executable, indices)
                if last is not None:
                    samples.append(last)
                reading.update(
                    peak_device_memory_mib=max(samples) / MIB,
                    memory_source="mx-smi sampled device usage",
                )
            return

    cuda = None
    if device in {"cuda", "metax"}:
        try:
            import torch

            if torch.cuda.is_available() and torch.cuda.device_count() >= tp:
                torch.cuda.init()
                for index in range(tp):
                    torch.cuda.reset_peak_memory_stats(index)
                cuda = torch.cuda
        except (ImportError, OSError, RuntimeError):
            pass
    yield reading
    if cuda is not None:
        try:
            allocated = max(cuda.max_memory_allocated(index) for index in range(tp))
        except (OSError, RuntimeError):
            return
        if allocated:
            reading.update(
                peak_device_memory_mib=allocated / MIB,
                memory_source="torch.cuda.max_memory_allocated (PyTorch allocator)",
            )


def measure_request(engine, generate, mode, input_tokens, output_tokens):
    step = engine.step
    first_started = first_finished = last_finished = None

    def timed_step():
        nonlocal first_started, first_finished, last_finished
        if first_started is None:
            first_started = perf_counter()
        completed = step()
        if not completed:
            raise RuntimeError(f"{mode} request stopped making progress")
        last_finished = perf_counter()
        if first_finished is None:
            first_finished = last_finished
        return completed

    # With one request, a static cache, and no prefix reuse, the first step
    # runs the full prefill and returns the first sampled token to the host.
    with patch.object(engine, "step", new=timed_step):
        started = perf_counter()
        (result,) = generate()
        finished = perf_counter()

    (completion,) = result.outputs
    actual_input = len(result.prompt_token_ids)
    actual_output = len(completion.token_ids)
    if (
        not result.finished
        or actual_input != input_tokens
        or actual_output != output_tokens
    ):
        raise RuntimeError(
            f"{mode} request had {actual_input} input and {actual_output} generated tokens; "
            f"expected a completed {input_tokens}/{output_tokens} request"
        )
    if first_finished is None:
        raise RuntimeError(f"{mode} request returned without running prefill")

    elapsed = finished - started
    return {
        "input_tokens": actual_input,
        "generated_tokens": actual_output,
        "elapsed_ms": elapsed * 1000,
        "generated_tokens_per_second": actual_output / elapsed,
        "ttft_ms": (first_finished - started) * 1000,
        "prefill_ms": (first_finished - first_started) * 1000,
        "decode_ms": (last_finished - first_finished) * 1000,
    }


def benchmark_mode(llm, args, mode, inputs, input_tokens, sampling):
    def generate():
        if mode == "text":
            return generate_text(llm.engine, inputs, sampling)
        return llm.chat(inputs, sampling_params=sampling, use_tqdm=False)

    for _ in range(args.warmup):
        measure_request(llm.engine, generate, mode, input_tokens, args.output_tokens)

    runs = []
    for _ in range(args.runs):
        with peak_memory(args.device, args.tp) as memory:
            run = measure_request(
                llm.engine, generate, mode, input_tokens, args.output_tokens
            )
        runs.append({**run, **memory})

    sources = {run["memory_source"] for run in runs if run["memory_source"] is not None}
    medians = {}
    print(
        f"{mode}: {input_tokens} input tokens, {runs[0]['generated_tokens']} generated tokens"
    )
    for key, label in METRICS.items():
        values = [run[key] for run in runs if run[key] is not None]
        value = median(values) if values else None
        if key == "peak_device_memory_mib" and len(sources) > 1:
            value = None  # Device usage and allocator usage are different measurements.
        medians[key] = value
        display = f"{value:.2f}" if value is not None else "unavailable"
        if key == "peak_device_memory_mib" and value is not None:
            display += f" ({next(iter(sources))}, highest TP device)"
        print(f"  median {label}: {display}")
    return {
        "median": medians,
        "memory_source": next(iter(sources)) if len(sources) == 1 else None,
        "runs": runs,
    }


def main():
    args, config, modes = parse_args()

    from infinilm import LLM, SamplingParams

    inputs = prepare_inputs(args, modes)
    cache_length = max(length for _, length in inputs.values()) + args.output_tokens
    context_limit = config.get("text_config", config).get("max_position_embeddings")
    if context_limit is not None and cache_length > context_limit:
        raise ValueError(
            f"Requested context {cache_length} exceeds the model limit {context_limit}"
        )
    sampling = SamplingParams(
        temperature=1.0,
        top_k=1,
        top_p=1.0,
        max_tokens=args.output_tokens,
        ignore_eos=True,
    )
    results = {
        "model_path": str(args.model_path),
        "device": args.device,
        "dtype": args.dtype,
        "tp": args.tp,
        "batch_size": 1,
        "static_cache_len": cache_length,
        "sampling": {"temperature": 1.0, "top_k": 1, "top_p": 1.0, "ignore_eos": True},
        "warmup": args.warmup,
        "runs": args.runs,
        "image_path": str(args.image_path) if "image" in modes else None,
        "audio_path": str(args.audio_path) if "audio" in modes else None,
        "measurement": {
            "elapsed_ms": "request start to response, including media preprocessing",
            "ttft_ms": "request start to first generated token on the host",
            "prefill_ms": "first engine step, including first token sampling",
            "decode_ms": "first to last generated token on the host",
            "peak_device_memory_mib": "highest participating device, per run",
        },
        "modes": {},
    }
    with closing(
        LLM(
            model_path=str(args.model_path),
            device=args.device,
            dtype=args.dtype,
            tensor_parallel_size=args.tp,
            cache_type="static",
            max_batch_size=1,
            max_tokens=args.output_tokens,
            max_cache_len=cache_length,
            enable_prefix_caching=False,
        )
    ) as llm:
        for mode, (payload, length) in inputs.items():
            results["modes"][mode] = benchmark_mode(
                llm, args, mode, payload, length, sampling
            )

    if args.json_out is not None:
        args.json_out.expanduser().write_text(
            json.dumps(results, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
