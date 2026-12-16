"""Extract the InfiniLM decoder from a merged FireRedASR2 vLLM export."""

import json
from pathlib import Path

from safetensors.torch import load_file, save_file


def split(src, dst):
    cfg = json.loads((src / "config.json").read_text())
    for key in ("audio_encoder_conf", "encoder_downsample_rate", "audio_token_id"):
        cfg.pop(key, None)
    cfg.update(
        architectures=["Qwen2ForCausalLM"],
        asr_projected_prompt=True,
        torch_dtype="bfloat16",
        dtype="bfloat16",
        eos_token_id=151645,
    )
    dst.mkdir(exist_ok=True)
    (dst / "config.json").write_text(json.dumps(cfg, indent=2))
    (dst / "generation_config.json").write_text(
        json.dumps({"eos_token_id": [151643, 151645]})
    )
    files = sorted(src.glob("model-*.safetensors"))
    if not files:
        raise ValueError("missing merged FireRed decoder weights")
    for path in files:
        data = load_file(path)
        if not all(key.startswith("llm.") for key in data):
            raise ValueError(f"unexpected decoder keys in {path}")
        save_file({k.removeprefix("llm."): v for k, v in data.items()}, dst / path.name)


if __name__ == "__main__":
    split(Path("fire"), Path("ftext"))
