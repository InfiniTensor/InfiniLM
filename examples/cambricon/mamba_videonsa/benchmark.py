"""Benchmark one backend per process on identical input IDs, without prefix reuse."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch
import torch_mlu  # noqa: F401

SIZES = [(4, 1024), (4, 4096), (16, 128), (16, 1024), (16, 4096)]


def prepare_inputs(args, b, n):
    if args.kind == "mamba":
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.model)
        g = torch.Generator().manual_seed(0)
        return torch.randint(1, len(tok), (b + 1, n), generator=g)[1:].tolist()
    t = json.loads(args.tokens.read_text())
    base = t["base_ids"]
    a = t["question_end"]
    length = n + 234 - len(base) - len(t["spacer"])
    return [
        base[:a] + t["spacer"] + t["context"][i * 31 : i * 31 + length] + base[a:]
        for i in range(b)
    ]


def make_baseline(args, image):
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["VIDEONSA_TOPK_IMPL"] = "torch2"
    os.environ["VIDEONSA_INDEX_IMPL"] = ""
    os.environ["VIDEONSA_CMP_IMPL"] = "tmo"
    os.environ["VIDEONSA_WIN_IMPL"] = "tmo_fa"
    import vllm_mlu.mlu_hijack  # noqa: F401
    from vllm import LLM, ModelRegistry, SamplingParams

    is_mamba = args.kind == "mamba"
    if is_mamba:
        from recurrent_reset import mamba_attn, zero_state_decode

        mamba_attn.split_decodes_and_prefills = zero_state_decode
        opts = dict(
            max_model_len=8192,
            max_num_batched_tokens=16,
            long_prefill_token_threshold=1,
            enable_chunked_prefill=True,
            gpu_memory_utilization=0.45,
            worker_extension_cls="recurrent_reset.Reset",
        )
    else:
        ModelRegistry.register_model(
            "VideoNSAForConditionalGeneration",
            "vid_adapter:VideoNSAForConditionalGeneration",
        )
        opts = dict(
            max_model_len=8426,
            max_num_batched_tokens=8426,
            enable_chunked_prefill=False,
            limit_mm_per_prompt={"image": 1, "video": 0},
            mm_processor_cache_gb=0,
            gpu_memory_utilization=0.82,
        )
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        tensor_parallel_size=1,
        enable_prefix_caching=False,
        max_num_seqs=16,
        seed=0,
        **opts,
    )

    def generate(x, n):
        params = SamplingParams(
            temperature=0, max_tokens=n, ignore_eos=True, detokenize=False
        )
        if is_mamba:
            req = [dict(prompt_token_ids=row) for row in x]
            llm.collective_rpc("reset_mamba")
        else:
            start = x[0].index(151655)
            req = [
                dict(
                    prompt_token_ids=row[:start] + row[start + 233 :],
                    multi_modal_data={"image": image},
                )
                for row in x
            ]
        outs = llm.generate(req, params, use_tqdm=False)
        if [list(o.prompt_token_ids) for o in outs] != x:
            raise RuntimeError("Prompt token mismatch after expansion")
        return [list(o.outputs[0].token_ids) for o in outs]

    return generate


def make_candidate(args, image):
    # Direct imports support a clean source checkout without other platform SDKs.
    if args.kind == "mamba":
        from cambricon.mamba import MambaGraph

        return MambaGraph(args.model).generate
    from cambricon.videonsa import VideoGraph

    m = VideoGraph(args.model, prompt_lookup=not args.no_lookup)
    return lambda x, n: m.generate(x, [image] * len(x), n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["mamba", "videonsa"])
    parser.add_argument("engine", choices=["candidate", "compatible-vllm"])
    parser.add_argument("model")
    parser.add_argument("out", type=Path)
    parser.add_argument("--tokens", type=Path)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--no-lookup", action="store_true")
    parser.add_argument("--sizes", nargs="+", choices=[f"{b}x{n}" for b, n in SIZES])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    meta = dict(
        model=args.model, kind=args.kind, engine=args.engine, batch_latency_unit="s"
    )
    image = None
    if args.kind == "videonsa":
        from PIL import Image

        if not args.tokens or not args.image:
            parser.error("VideoNSA needs --tokens and --image")
        image = Image.open(args.image).convert("RGB")
        meta.update(
            image_sha256=hashlib.sha256(args.image.read_bytes()).hexdigest(),
            visual_tokens=234,
            prompt_lookup=args.engine == "candidate" and not args.no_lookup,
        )
    generate = (make_candidate if args.engine == "candidate" else make_baseline)(
        args, image
    )
    for b, n in SIZES:
        if args.sizes and f"{b}x{n}" not in args.sizes:
            continue
        x = prepare_inputs(args, b, n)
        if any(len(row) != n + meta.get("visual_tokens", 0) for row in x):
            raise ValueError("Input length")
        for r in range(4):
            torch.mlu.synchronize()
            start = time.perf_counter()
            z = generate(x, n)
            torch.mlu.synchronize()
            dt = time.perf_counter() - start
            if len(z) != b or any(len(row) != n for row in z):
                raise RuntimeError("Invalid completion")
            with (args.out / f"{b}-{n}-{r}.json").open("x") as f:
                json.dump(
                    dict(**meta, inputs=x, outputs=z, seconds=dt, warmup=r == 0), f
                )
            print(b, n, r, dt, flush=True)


if __name__ == "__main__":
    main()
