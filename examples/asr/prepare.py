import json
import os
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

root = Path(os.getenv("ASR_MODEL_ROOT", "/data-aisoft/mechdancer/models"))
q = root / "Qwen3-ASR-1.7B"
f = root / "FireRedASR2-LLM"


def write(p, x):
    p.write_text(json.dumps(x, indent=2))


def decoder(name, c):
    out = Path(name)
    out.mkdir(exist_ok=True)
    c.update(
        asr_projected_prompt=True,
        torch_dtype="bfloat16",
        dtype="bfloat16",
        eos_token_id=151645,
    )
    write(out / "config.json", c)
    write(out / "generation_config.json", dict(eos_token_id=[151643, 151645]))
    return out


if sys.argv[1] == "q":
    c = json.loads((q / "config.json").read_text())["thinker_config"]["text_config"]
    c.update(
        model_type="qwen3",
        architectures=["Qwen3ForCausalLM"],
        tie_word_embeddings=False,
    )
    c.pop("rope_scaling", None)
    out = decoder("qtext", c)
    for p in q.glob("*.safetensors"):
        d = load_file(p)
        save_file(
            {
                k.removeprefix("thinker."): v
                for k, v in d.items()
                if k.startswith(("thinker.model.", "thinker.lm_head."))
            },
            out / p.name,
        )
if sys.argv[1] == "f":
    import kaldiio
    from transformers import AutoTokenizer

    base = f / "Qwen2-7B-Instruct"
    out = Path("fire")
    out.mkdir(exist_ok=True)
    c = json.loads((base / "config.json").read_text())
    text = decoder("ftext", c.copy())
    c.update(
        architectures=["FireRedASR2ForConditionalGeneration"],
        audio_encoder_conf=dict(
            idim=80,
            n_layers_enc=16,
            n_head=20,
            d_model=1280,
            kernel_size=33,
            pe_maxlen=5000,
        ),
        encoder_downsample_rate=2,
    )
    tok = AutoTokenizer.from_pretrained(base)
    tok.add_special_tokens(dict(additional_special_tokens=["<|AUDIO|>"]))
    tok.save_pretrained(out)
    c["audio_token_id"] = tok.convert_tokens_to_ids("<|AUDIO|>")
    write(out / "config.json", c)
    shutil.copy(base / "generation_config.json", out)
    x = kaldiio.load_mat(str(f / "cmvn.ark"))
    mean = x[0, :-1] / x[0, -1]
    inv = (x[1, :-1] / x[0, -1] - mean**2) ** -0.5
    write(
        out / "preprocessor_config.json",
        dict(
            feature_extractor_type="FireRedASR2FeatureExtractor",
            processor_class="FireRedASR2Processor",
            means=mean.tolist(),
            inverse_std_variences=inv.tolist(),
        ),
    )
    d = torch.load(f / "model.pth.tar", map_location="cpu", weights_only=False)[
        "model_state_dict"
    ]
    save_file(
        {k: v.contiguous() for k, v in d.items() if not k.startswith("llm.")},
        out / "audio.safetensors",
    )
    count = 0
    for p in sorted(base.glob("*.safetensors")):
        w = load_file(p)
        for k, v in list(w.items()):
            prefix = "llm.base_model.model." + k.removesuffix("weight")
            a = prefix + "lora_A.default.weight"
            if a in d:
                delta = (
                    d[prefix + "lora_B.default.weight"].cuda().float()
                    @ d[a].cuda().float()
                )
                w[k] = (v.cuda().float() + delta * 0.25).bfloat16().cpu()
                count += 1
        save_file(w, text / p.name)
        save_file({"llm." + k: v for k, v in w.items()}, out / p.name)
        print(p, count)
    assert count == 196
