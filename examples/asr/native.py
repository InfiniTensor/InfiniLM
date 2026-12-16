import glob
import os
import sys
import time
from types import SimpleNamespace

import soundfile as sf
import torch
from asr_device import ASCEND, DEVICE, backend
from bench_grid import grid, trials
from history import history
from infinilm import _core as core
from infinilm.cache import PagedKVCacheConfig
from infinilm.infer_engine import InferEngine
from infinilm.modeling_utils import load_model_state_dict_by_file
from safetensors import safe_open
from transformers import AutoTokenizer


class Speech:
    def __init__(self, name, graph=True, cap=64):
        self.q = name == "q"
        if self.q:
            from qenc import QEncoder

            self.enc = QEncoder()
            p = os.path.join(
                os.getenv("ASR_MODEL_ROOT", "/data-aisoft/mechdancer/models"),
                "Qwen3-ASR-1.7B",
            )
            self.token = 151676
            self.ids = [
                151644,
                8948,
                198,
                151645,
                198,
                151644,
                872,
                198,
                151669,
                self.token,
                151670,
                151645,
                198,
                151644,
                77091,
                198,
            ]
        else:
            from fenc import FEncoder

            self.enc = FEncoder()
            p = "fire"
        self.tok = AutoTokenizer.from_pretrained(p)
        if not self.q:
            self.token = self.tok.convert_tokens_to_ids("<|AUDIO|>")
            self.ids = self.tok.encode(
                "<|im_start|>user\n<|AUDIO|>请转写音频为文字<|im_end|>\n<|im_start|>assistant\n",
                add_special_tokens=False,
            )
        path = os.path.join(os.getenv("ASR_WEIGHT_ROOT", "."), name + "text")
        for fn in glob.glob(path + "/*.safetensors"):
            with safe_open(fn, framework="pt") as d:
                if "model.embed_tokens.weight" in d.keys():
                    self.embed = (
                        d.get_tensor("model.embed_tokens.weight").to(DEVICE).bfloat16()
                    )
        self.cap = cap
        self.engine = InferEngine(
            path,
            device=core.device(os.getenv("ASR_DEVICE", "cuda"), 0),
            cache_config=PagedKVCacheConfig(
                num_blocks=cap * 17, block_size=256, max_batch_size=cap
            ),
            enable_graph_compiling=graph and os.getenv("ASR_EAGER") != "1",
            attention_backend="flash-attn",
            pre_transpose=os.getenv("ASR_TRANSPOSE") == "1",
        )
        load_model_state_dict_by_file(
            self.engine, path, dtype=self.engine.dtype, stage_host_weights=ASCEND
        )
        print("READY", name, self.ids, flush=True)

    @torch.inference_mode()
    def generate(self, wavs, n=None, limit=128):
        b = len(wavs)
        assert len(set(map(len, wavs))) == 1 and b <= self.cap
        h = self.enc(wavs)
        length = h.shape[1] + len(self.ids) - 1
        ids = self.ids[:3] + (history(self.tok, n - length) if n else []) + self.ids[3:]
        pos = ids.index(self.token)
        ids = ids[:pos] + [self.token] * h.shape[1] + ids[pos + 1 :]
        assert (not n or n == len(ids)) and len(ids) + limit <= 4352
        x = self.embed[torch.tensor(ids, device=DEVICE)].repeat(b, 1, 1)
        x[:, pos : pos + h.shape[1]] = h
        cfg = SimpleNamespace(
            temperature=1.0,
            top_k=1,
            top_p=1.0,
            max_new_tokens=limit,
            stop_on_eos=n is None,
        )
        shared = pos if b > 1 and os.getenv("ASR_SHARE") == "1" else 0
        if ASCEND and (self.q or shared < 256):
            shared = shared // 256 * 256
        if shared or (n and b * n > 8192) or (n is None and b > 1):
            from packed import packed

            return packed(
                self.engine,
                x,
                ids,
                limit,
                int(os.getenv("ASR_CHUNK", "8192")),
                shared,
                stop=n is None,
            )
        backend.current_stream().synchronize()
        prompt = core.from_blob(
            x.data_ptr(),
            [1, b * len(ids), x.shape[-1]],
            dtype=core.bfloat16,
            device=core.device(os.getenv("ASR_DEVICE", "cuda"), 0),
            owner=x,
        )
        out = self.engine.generate(
            core.from_list([ids] * b, dtype=core.int64),
            cfg,
            pixel_values=[prompt],
        )
        return list(zip(*(v.to_numpy().reshape(-1).tolist() for v in out)))

    def transcribe(self, w):
        return self.decode(self.generate([w], limit=384)[0])

    def decode(self, row):
        ids = list(row)
        for end in (151643, 151645):
            if end in ids:
                ids = ids[: ids.index(end)]
        return self.tok.decode(ids).split("<asr_text>")[-1].strip()


if __name__ == "__main__":
    engine = Speech(
        sys.argv[1], graph="eager" not in sys.argv, cap=1 if "smoke" in sys.argv else 64
    )
    for lang in ["en", "zh"]:
        a, s = sf.read(
            "FireRedASR2S-main/assets/hello_" + lang + ".wav", dtype="float32"
        )
        print("CHECK", lang, engine.transcribe(a))
    if "smoke" not in sys.argv:
        if "meeting" in sys.argv:
            a, s = sf.read("meeting.wav", frames=192000, dtype="float32")
            print("MEETING", engine.transcribe(a))
        for b in grid()[0]:
            for n in grid()[1]:
                batch = [a * (1 - i / 1000) for i in range(b)]
                for j in trials():
                    t = time.perf_counter()
                    out = engine.generate(batch, n, 32)
                    print("RESULT", b, n, j, time.perf_counter() - t, list(out[0]))
