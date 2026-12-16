import os
import sys
import time

import soundfile as sf
from bench_grid import grid, trials
from history import history
from vllm import LLM, SamplingParams


def main():
    q = sys.argv[1] == "q"
    model = (
        os.path.join(
            os.getenv("ASR_MODEL_ROOT", "/data-aisoft/mechdancer/models"),
            "Qwen3-ASR-1.7B",
        )
        if q
        else "./fire"
    )
    llm = LLM(
        profiler_config=dict(
            profiler="torch",
            torch_profiler_dir="profile_" + sys.argv[1],
            torch_profiler_record_shapes=True,
        ),
        model=model,
        dtype="bfloat16",
        max_model_len=4352,
        max_num_seqs=64,
        gpu_memory_utilization=0.82,
        enable_prefix_caching=os.getenv("ASR_SHARE") == "1",
        mm_processor_cache_gb=0,
        max_num_batched_tokens=8192,
        limit_mm_per_prompt={"audio": 1},
    )
    a, s = sf.read("FireRedASR2S-main/assets/hello_zh.wav", dtype="float32")
    if "meeting" in sys.argv:
        a, s = sf.read("meeting.wav", frames=192000, dtype="float32")
    prompt = (
        "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n"
        if q
        else "<|im_start|>user\n<|AUDIO|>请转写音频为文字<|im_end|>\n<|im_start|>assistant\n"
    )
    req = dict(prompt=prompt, multi_modal_data={"audio": (a, s)})
    r = llm.generate(
        [req], SamplingParams(temperature=0, max_tokens=32), use_tqdm=False
    )[0]
    print("CHECK", r.outputs[0].text, r.prompt_token_ids)
    if os.getenv("ASR_NO_TRACE") != "1":
        llm.start_profile()
        llm.generate(
            [req], SamplingParams(temperature=0, max_tokens=12), use_tqdm=False
        )
        llm.stop_profile()
    if "smoke" in sys.argv:
        return
    tok = llm.get_tokenizer()
    ids = tok.encode(prompt, add_special_tokens=False)
    sp = SamplingParams(temperature=0, max_tokens=32, ignore_eos=True)
    if "mixed" in sys.argv:
        import numpy as np

        audio = [
            sf.read("FireRedASR2S-main/assets/hello_" + lang + ".wav", dtype="float32")[
                0
            ]
            for lang in ("zh", "en")
        ]
        width = max(map(len, audio))
        wavs = [
            np.pad(audio[i % 2], (0, width - len(audio[i % 2]))) * (1 - i / 1000)
            for i in range(8)
        ]
        probe = llm.generate(
            [dict(prompt=prompt, multi_modal_data={"audio": (wavs[0], 16000)})],
            sp,
            use_tqdm=False,
        )[0]
        for n in (1024, 4096):
            batch = [
                dict(
                    prompt_token_ids=ids[:3]
                    + history(tok, n - len(probe.prompt_token_ids))
                    + ids[3:],
                    multi_modal_data={"audio": (wav, 16000)},
                )
                for wav in wavs
            ]
            out = llm.generate(batch, sp, use_tqdm=False)
            for i, o in enumerate(out):
                assert len(o.prompt_token_ids) == n
                print("MIXED", n, i, list(o.outputs[0].token_ids))
        return
    for b in grid()[0]:
        for n in grid()[1]:
            batch = [
                dict(
                    prompt_token_ids=ids[:3]
                    + history(tok, n - len(r.prompt_token_ids))
                    + ids[3:],
                    multi_modal_data={"audio": (a * (1 - i / 1000), s)},
                )
                for i in range(b)
            ]
            for j in trials():
                if os.getenv("ASR_SHARE") == "1":
                    llm.reset_prefix_cache()
                t = time.perf_counter()
                out = llm.generate(batch, sp, use_tqdm=False)
                dt = time.perf_counter() - t
                assert all(
                    len(o.prompt_token_ids) == n and len(o.outputs[0].token_ids) == 32
                    for o in out
                )
                print("RESULT", b, n, j, dt, out[0].outputs[0].token_ids)


if __name__ == "__main__":
    main()
