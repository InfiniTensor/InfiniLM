"""Offline TP8 graph benchmark for Qwen3-235B-A22B on Mars X203."""

import argparse
import hashlib
import json
import math
import os
import random
import socket
import time
from pathlib import Path

WARMUP = (4, 128)
CASES = ((16, 128), (4, 1024), (4, 4096), (16, 1024), (16, 4096))
ENGINES = ("vllm", "bf16", "w8a8")


def prompts(batch, length):
    rng = random.Random(235)
    return [[rng.randrange(1000, 30000) for _ in range(length)] for _ in range(batch)]


def digest(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def validate_model(directory, engine):
    cfg = json.loads((directory / "config.json").read_text())
    if (
        cfg.get("model_type"),
        cfg.get("num_hidden_layers"),
        cfg.get("num_experts"),
        cfg.get("hidden_size"),
    ) != ("qwen3_moe", 94, 128, 4096):
        raise ValueError("Expected Qwen3-235B-A22B")
    quant = cfg.get("quantization_config") or {}
    if engine != "w8a8":
        if quant or cfg.get("torch_dtype", cfg.get("dtype")) != "bfloat16":
            raise ValueError("Expected the BF16 checkpoint")
        return
    groups = quant.get("config_groups", {})
    if quant.get("quant_method") != "compressed-tensors" or not groups:
        raise ValueError("Expected compressed-tensors W8A8 experts")
    for group in groups.values():
        for name in ("weights", "input_activations"):
            spec = group.get(name) or {}
            if spec.get("type") != "int" or spec.get("num_bits") != 8:
                raise ValueError(f"Expected int8 {name}")


def measure(generate):
    for batch, length in (WARMUP, *CASES):
        ids = prompts(batch, length)
        start = time.perf_counter()
        outputs, steps = generate(ids, length, start)
        elapsed = time.perf_counter() - start
        if len(outputs) != batch or any(
            result.prompt_token_ids != row or len(result.outputs[0].token_ids) != length
            for row, result in zip(ids, outputs)
        ):
            raise RuntimeError(
                f"Invalid prompt or completion length at {batch} x {length}"
            )
        result = dict(
            b=batch,
            n=length,
            seconds=elapsed,
            tps=batch * length / elapsed,
            sha256=digest(ids),
            steps=steps,
            sample=outputs[0].outputs[0].text[:120],
        )
        print("RESULT", json.dumps(result), flush=True)


def startup(generate, length):
    if not length:
        return
    start = time.perf_counter()
    ids = [[10] * length]
    outputs, _ = generate(ids, 1, start)
    if (
        len(outputs) != 1
        or outputs[0].prompt_token_ids != ids[0]
        or len(outputs[0].outputs[0].token_ids) != 1
    ):
        raise RuntimeError("Invalid startup prefill")
    print("STARTUP_PREFILL", time.perf_counter() - start, flush=True)


def baseline(directory, startup_prefill):
    from vllm import LLM, SamplingParams

    model = LLM(
        model=str(directory),
        tensor_parallel_size=8,
        max_model_len=8192,
        max_num_batched_tokens=2048,
        max_num_seqs=16,
        gpu_memory_utilization=0.93,
        enable_prefix_caching=False,
        dtype="bfloat16",
        enforce_eager=False,
    )

    def generate(ids, length, start):
        return model.generate(
            [dict(prompt_token_ids=row) for row in ids],
            SamplingParams(temperature=0, ignore_eos=True, max_tokens=length),
            use_tqdm=False,
        ), None

    startup(generate, startup_prefill)
    measure(generate)


def candidate(directory, precision, prefill, blocks, startup_prefill):
    # Set these before importing the runtime or initializing HCCL.
    os.environ.update(
        INFINILM_GRAPH_BATCH_SIZES="1,4,8,16",
        INFINILM_GRAPH_MAX_BLOCKS_PER_REQUEST="32",
        INFINILM_WEIGHT_READ_MODE="buffered",
        INFINILM_MARS_TP_HEAD="1",
        INFINILM_MARS_TP_EMBEDDING="1" if precision == "bf16" else "0",
        INFINILM_MAX_NUM_BATCHED_TOKENS=str(prefill),
        INFINILM_PREFILL_BURST_LIMIT="64",
        INFINILM_MARS_BATCH_UPLOAD="1",
        INFINILM_MARS_QK_CACHE="1",
        INFINIOPS_MARS_SPLIT_KV="1",
        INFINIOPS_MARS_GROUPED_DECODE="1",
        INFINICORE_GRAPH_DEBUG="1",
    )
    if blocks:
        os.environ["HCCL_FC_MAX_BLOCKS"] = str(blocks)
    from infinilm.llm.llm import LLM, InferenceRequest, SamplingParams

    model = LLM(
        model_path=str(directory),
        device="mars",
        dtype="bfloat16",
        tensor_parallel_size=8,
        cache_type="paged",
        max_batch_size=16,
        max_tokens=4096,
        max_cache_len=8192,
        num_blocks=512,
        block_size=256,
        temperature=0,
        top_k=1,
        top_p=1,
        enable_graph=True,
        chunked_prefill_size=prefill,
        attn_backend="flash-attn",
        enable_prefix_caching=False,
    )
    engine = model.engine
    engine._cache_token_text = True

    def generate(ids, length, start):
        requests = []
        for i, row in enumerate(ids):
            engine.check_request_budget(len(row), length)
            req = InferenceRequest(
                request_id=f"{len(ids)}-{length}-{i}",
                prompt_token_ids=row,
                sampling_params=SamplingParams(
                    temperature=0, top_k=1, top_p=1, max_tokens=length, ignore_eos=True
                ),
                eos_token_ids=engine.eos_token_ids,
            )
            requests.append(req)
            engine.add_request(req)
        steps = 0
        while not all(r.is_finished() for r in requests):
            engine.step()
            steps += 1
            if steps in (2, 16, 128, 512, 1024, 2048, 4096):
                print(
                    "STEP",
                    len(ids),
                    length,
                    steps,
                    round(time.perf_counter() - start, 4),
                    flush=True,
                )
        return [r.to_request_output() for r in requests], steps

    try:
        startup(generate, startup_prefill)
        messages = [
            {
                "role": "user",
                "content": "What is the capital of France? Answer briefly.",
            }
        ]
        answer = model.chat(
            messages=messages,
            sampling_params=SamplingParams(temperature=0, max_tokens=32),
            use_tqdm=False,
        )
        print("QA", answer[0].outputs[0].text, flush=True)
        if "Paris" not in answer[0].outputs[0].text:
            raise RuntimeError("Failed single-request chat check")
        measure(generate)
        questions = [
            "What is 19 plus 23? Give the number only.",
            "Explain how a rainbow forms in two sentences.",
            "Which planet is famous for its rings?",
            "Write a short paragraph about the importance of testing software.",
        ]
        answers = model.chat(
            messages=[[{"role": "user", "content": q}] for q in questions],
            sampling_params=SamplingParams(temperature=0, max_tokens=100),
            use_tqdm=False,
        )
        for q, r in zip(questions, answers, strict=True):
            print("QA_MULTI", q, repr(r.outputs[0].text), flush=True)
        texts = [r.outputs[0].text.strip() for r in answers]
        if not all(texts) or "42" not in texts[0] or "Saturn" not in texts[2]:
            raise RuntimeError("Failed batched chat check")
    finally:
        model.close()


def expected_steps(batch, length, budget):
    # Without mixed batching, complete budget-sized chunks run alone.
    # Once every request reaches its final slice, pack whole slices only.
    chunks, tail = divmod(length, budget)
    prefills = batch * chunks
    if tail:
        prefills += math.ceil(batch / (budget // tail))
    return prefills + length - 1


def read_results(path, engine):
    records = {}
    meta = None
    complete = False
    initialized = False
    for line in path.read_text(errors="replace").splitlines():
        if line == "BENCHMARK_OK":
            if not meta or complete or len(records) != len(CASES) + 1:
                raise ValueError(f"{path}: unexpected success marker")
            complete = True
        if line.startswith("BENCHMARK "):
            if meta is not None:
                raise ValueError(f"{path}: multiple runs")
            meta = json.loads(line[10:])
            if meta["engine"] != engine:
                raise ValueError(f"{path}: wrong engine")
        if line.startswith("STARTUP_PREFILL "):
            duration = float(line.split()[1])
            if initialized or records or not math.isfinite(duration) or duration <= 0:
                raise ValueError(f"{path}: invalid startup prefill")
            initialized = True
        if not line.startswith("RESULT "):
            continue
        row = json.loads(line[7:])
        case = (row["b"], row["n"])
        if case not in (WARMUP, *CASES) or case in records:
            raise ValueError(f"{path}: unexpected or repeated case {case}")
        if row["sha256"] != digest(prompts(*case)):
            raise ValueError(f"{path}: prompt mismatch for {case}")
        seconds = row["seconds"]
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"{path}: invalid duration")
        rate = case[0] * case[1] / seconds
        if not math.isclose(rate, row["tps"], rel_tol=1e-9):
            raise ValueError(f"{path}: invalid throughput")
        if meta and engine != "vllm":
            expected = expected_steps(*case, meta["prefill"])
            if row["steps"] != expected:
                raise ValueError(f"{path}: unexpected scheduler step count at {case}")
        records[case] = rate
    if tuple(records) != (WARMUP, *CASES):
        raise ValueError(f"{path}: expected warmup and five ordered cases")
    if meta and not complete:
        raise ValueError(f"{path}: missing success marker")
    if meta and bool(meta.get("startup_prefill", 0)) != initialized:
        raise ValueError(f"{path}: inconsistent startup prefill")
    # Legacy logs contain the duration, but omit the startup prompt length.
    # Keep them distinct from older logs that had no extra warmup.
    if not meta and initialized:
        meta = dict(host=None, startup_prefill="unknown")
    return records, meta


def compare(paths):
    rows = [
        read_results(path, engine) for path, engine in zip(paths, ENGINES, strict=True)
    ]
    hosts = {meta["host"] if meta else None for _, meta in rows}
    if len(hosts) != 1:
        raise ValueError("Inconsistent host metadata")
    if len({(meta or {}).get("startup_prefill", 0) for _, meta in rows}) != 1:
        raise ValueError("Inconsistent startup prefill lengths")
    v, b, w = (rates for rates, _ in rows)
    print("|Batch|In = Out|vLLM BF16|Target|BF16|BF vs vLLM|W8A8|W vs BF|W vs vLLM|")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    passed = True
    for case in CASES:
        ref, x, y = v[case], b[case], w[case]
        print(
            f"|{case[0]}|{case[1]}|{ref:.2f}|{1.2 * ref:.2f}|{x:.2f}|{x / ref - 1:+.1%}|{y:.2f}|{y / x - 1:+.1%}|{y / ref - 1:+.1%}|"
        )
        passed &= x >= 1.2 * ref and y >= x
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("engine", choices=ENGINES)
    run.add_argument("directory", type=Path)
    run.add_argument("--prefill", type=int, choices=(1024, 2048, 3072, 3840, 4096))
    run.add_argument(
        "--startup-prefill",
        type=int,
        choices=(0, 1024, 2048, 3072, 3840, 4096),
        default=3840,
    )
    run.add_argument(
        "--fc-blocks",
        type=int,
        choices=(0, 36),
        default=36,
        help="0 keeps the HCCL default",
    )
    commands.add_parser("compare").add_argument(
        "logs", nargs=3, type=Path, metavar="LOG"
    )
    args = parser.parse_args()
    if args.command == "compare":
        return 0 if compare(args.logs) else 1
    directory = args.directory.resolve()
    validate_model(directory, args.engine)
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    os.environ.pop("HCCL_FC_MAX_BLOCKS", None)
    is_ref = args.engine == "vllm"
    if args.prefill is None:
        args.prefill = 3840 if args.engine == "bf16" else 4096
    meta = dict(
        engine=args.engine,
        startup_prefill=args.startup_prefill,
        host=socket.gethostname(),
        model=str(directory),
        prefill=2048 if is_ref else args.prefill,
        fc_blocks=0 if is_ref else args.fc_blocks,
    )
    print("BENCHMARK", json.dumps(meta), flush=True)
    if is_ref:
        baseline(directory, args.startup_prefill)
    else:
        candidate(
            directory, args.engine, args.prefill, args.fc_blocks, args.startup_prefill
        )
    print("BENCHMARK_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
