"""Run in a separate process with the staged 310P InfiniLM package."""

import argparse
import faulthandler
import json
import time
from pathlib import Path

import torch
from infinilm.llm.llm import LLM, SamplingParams


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("cases")
    p.add_argument("output")
    p.add_argument("--rounds", type=int, default=3)
    args = p.parse_args()
    torch.set_num_threads(4)
    rows = json.loads(Path(args.cases).read_text())["prose"]["ids"]
    params = SamplingParams(
        max_tokens=128, top_k=1, top_p=1.0, ignore_eos=True, detokenize=False
    )
    print(
        "loaded libraries",
        sorted(
            {
                line.split()[-1]
                for line in open("/proc/self/maps")
                if "libinfiniops.so" in line or "_infinilm." in line
            }
        ),
    )
    llm = LLM(
        model_path=args.model,
        device="npu",
        dtype="float16",
        cache_type="paged",
        block_size=128,
        num_blocks=64,
        max_batch_size=16,
        enable_graph=True,
        enable_prefix_caching=False,
    )
    print(type(llm.engine.model_runner), type(llm.engine.model_runner.model_engine))
    try:
        with open(args.output, "x", buffering=1) as f:
            for b in (1, 4, 16):
                batch = rows[:b]
                for i in range(-1, args.rounds):
                    torch.npu.synchronize()
                    start = time.perf_counter()
                    outputs = llm.generate(
                        prompts=batch, sampling_params=params, use_tqdm=False
                    )
                    torch.npu.synchronize()
                    duration = time.perf_counter() - start
                    ids = [r.outputs[0].token_ids for r in outputs]
                    if len(ids) != b or any(len(x) != 128 for x in ids):
                        raise RuntimeError("incomplete batch")
                    print("RESULT", b, i, duration)
                    print(
                        json.dumps(
                            dict(
                                task="prose",
                                policy="single",
                                b=b,
                                i=i,
                                s=duration,
                                ids=batch,
                                out=ids,
                            )
                        ),
                        file=f,
                    )
    finally:
        llm.close()
    print("DONE")


if __name__ == "__main__":
    faulthandler.enable()
    main()
