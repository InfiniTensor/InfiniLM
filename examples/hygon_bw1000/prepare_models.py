"""Create a new local model view from authorized, read-only source checkpoints."""
import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

from smoke import PROFILES

ENCODER = "bdbd57c132a1b3725042323d02b98b9d1df28e5f388f134399555d041f5055e0"
IMAGE = "3dd98506195e4c88400a8c546178480ca1267530b599f224ef06e0d610cfca83"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def require(path):
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(path)
    return path


def view(src, dst, exclude=()):
    dst.mkdir(parents=True)
    for item in src.iterdir():
        if item.name not in exclude and item.is_file():
            (dst / item.name).symlink_to(item.resolve())


def fm_config(src, dst):
    # Normalize only the local metadata of these two Qwen2 conversions.
    config = read(src / "config.json")
    tok = read(src / "tokenizer_config.json")
    if (config.get("model_type"), config.get("hidden_size"), config.get("vocab_size")) != (
        "qwen2", 8192, 73448
    ) or tok.get("tokenizer_class") not in ("FM9GTokenizer", "LlamaTokenizerFast"):
        raise ValueError(f"Unexpected FM9G conversion in {src}")
    config.update(max_position_embeddings=8192, sliding_window=4096, use_sliding_window=False)
    tok.pop("auto_map", None)
    tok["tokenizer_class"] = "LlamaTokenizerFast"
    view(src, dst, {"config.json", "tokenizer_config.json"})
    write(dst / "config.json", config)
    write(dst / "tokenizer_config.json", tok)


def convert_fm(src, dst):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    state = torch.load(src / "pytorch_model.bin", weights_only=True, mmap=True, map_location="cpu")
    order = [k for k in state if not k.startswith("model.layers.")]
    order.extend(sorted((k for k in state if k.startswith("model.layers.")),
                        key=lambda k: (int(k.split(".")[2]), k)))
    if not order or not all(isinstance(state[k], torch.Tensor) for k in order):
        raise ValueError("Expected a flat FM9G tensor state dict")
    parts = [[]]
    size = total = 0
    for key in order:
        tensor = state[key]
        n = tensor.numel() * tensor.element_size()
        if size and size + n > 20 * 1024**3:
            parts.append([])
            size = 0
        parts[-1].append(key)
        size += n
        total += n
    if shutil.disk_usage(dst).free < total + 1024**3:
        raise OSError(f"Need at least {total / 1024**3 + 1:.1f} GiB free under {dst}")
    mapping = {}
    for i, keys in enumerate(parts, 1):
        filename = f"model-{i:05d}-of-{len(parts):05d}.safetensors"
        print("Writing", filename, flush=True)
        # Cloning breaks aliases of tied parameters without changing precision.
        save_file({k: state[k].contiguous().clone() for k in keys},
                  str(dst / filename), metadata={"format": "pt"})
        with safe_open(str(dst / filename), framework="pt", device="cpu") as shard:
            for key in keys:
                value = shard.get_tensor(key)
                if value.dtype != state[key].dtype or not torch.equal(value, state[key]):
                    raise ValueError(f"FM9G conversion mismatch: {key}")
                mapping[key] = filename
    write(dst / "model.safetensors.index.json",
          {"metadata": {"total_size": total}, "weight_map": mapping})


def prepare_reference(root):
    fm = root / "models" / PROFILES["fm9g"]
    dst = root / "fm9g"
    tok = root / "fm9g-tokenizer"
    tok.mkdir()
    dst.mkdir()
    for name in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer.model",
                 "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json"):
        if (fm / name).is_file():
            # Relative paths survive renaming the staging directory.
            (dst / name).symlink_to(Path("../models") / fm.name / name)
            if name in ("tokenizer.json", "tokenizer_config.json",
                        "special_tokens_map.json", "added_tokens.json"):
                (tok / name).symlink_to(Path("../models") / fm.name / name)

    source = root / "models" / PROFILES["videonsa"]
    video = root / "videonsa"
    require(source / "chat_template.jinja")
    view(source, video, {"config.json"})
    config = read(source / "config.json")
    if "VideoNSAForConditionalGeneration" not in config.get("architectures", []):
        raise ValueError("Expected native VideoNSA architecture")
    for section in (config, config["text_config"]):
        sections = section["rope_scaling"]["mrope_section"]
        section["rope_scaling"] = {"type": "mrope", "mrope_section": sections}
    config.update(window_size=256, block_counts=32)
    # Use the native registered implementation. No remote modeling code is required.
    write(video / "config.json", config)
    convert_fm(fm, dst)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--infini-only", action="store_true", help="Skip vLLM views and conversion")
    args = parser.parse_args()
    source = Path(os.environ["SOURCE_MODELS"]).resolve()
    final = Path(os.environ["BW_ASSETS"]).absolute()
    if final.exists() or final.is_symlink():
        raise FileExistsError(f"Choose a new BW_ASSETS directory: {final}")
    image = require(Path(os.environ["BUS_JPEG"]))
    if digest(image) != IMAGE:
        raise ValueError("Use the reference bus.jpg for comparable image requests")
    final.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"bus_sha256": IMAGE, "encoder_sha256": ENCODER, "models": {}}
    with tempfile.TemporaryDirectory(dir=final.parent, prefix=".bw-models-") as stage:
        root = Path(stage) / "assets"
        for key, name in PROFILES.items():
            print("Preparing", key, flush=True)
            src = source / name
            dst = root / "models" / name
            for file in ("config.json", "tokenizer_config.json", "tokenizer.json"):
                require(src / file)
            if key == "fm9g":
                files = ["pytorch_model.bin"]
            else:
                index = read(require(src / "model.safetensors.index.json"))
                files = sorted(set(index["weight_map"].values()))
                if not files or any(Path(f).name != f for f in files):
                    raise ValueError(f"Invalid checkpoint index in {src}")
            sizes = {f: require(src / f).stat().st_size for f in files}
            if key in ("fm9g", "fm8"):
                fm_config(src, dst)
            elif key == "ds":
                encoder = src / "encoding/encoding_dsv4.py"
                if not encoder.is_file():
                    encoder = Path(os.environ["DS_ENCODER"])
                if digest(require(encoder)) != ENCODER:
                    raise ValueError("DeepSeek encoding file digest mismatch")
                view(src, dst)
                (dst / "encoding").mkdir()
                (dst / "encoding/encoding_dsv4.py").symlink_to(encoder.resolve())
            else:
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.symlink_to(src.resolve(), target_is_directory=True)
            manifest["models"][key] = dict(
                source=str(src), weights_bytes=sizes,
                config_sha256=digest(dst / "config.json"),
                tokenizer_sha256=digest(dst / "tokenizer.json"),
                tokenizer_config_sha256=digest(dst / "tokenizer_config.json"),
            )
        if not args.infini_only:
            prepare_reference(root)
        write(root / "manifest.json", manifest)
        root.rename(final)
    print("Prepared", final)


if __name__ == "__main__":
    main()
