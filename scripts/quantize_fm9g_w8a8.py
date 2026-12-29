"""Convert the original FM9G 70B SFT MHA BF16 checkpoint to dynamic W8A8.

python quantize_fm9g_w8a8.py SOURCE OUTPUT [--reference QWEN2_DIRECTORY]
Requires torch with mmap support and safetensors. No calibration set required.
"""
import argparse
import json
import os
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def check_reference(weights, path):
    if path.is_dir():
        path = path / "model.safetensors"
    with safe_open(str(path), framework="pt", device="cpu") as ref:
        if set(ref.keys()) != set(weights):
            raise ValueError("Reference and original tensor names differ")
        for name, tensor in weights.items():
            other = ref.get_tensor(name)
            if tensor.dtype != other.dtype or not torch.equal(tensor, other):
                raise ValueError("BF16 weights differ at " + name)
    print("MATCHED", len(weights), flush=True)


def quantize(tensor):
    values = tensor.float()
    scale = values.abs().amax(1, keepdim=True).clamp_min_(1e-12).div_(127.)
    if not torch.isfinite(scale).all():
        raise ValueError("Nonfinite projection weights")
    return values.div_(scale).round_().clamp_(-127, 127).to(torch.int8), scale


def convert(src, dst, reference=None):
    src, dst = Path(src), Path(dst)
    if dst.exists() or dst.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {dst}")
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    if (cfg.get("num_hidden_layers") != 80 or cfg.get("num_key_value_heads") != 64
            or cfg.get("quantization_config")):
        raise ValueError("Expected unquantized FM9G 70B MHA")
    weights = torch.load(src / "pytorch_model.bin", map_location="cpu",
                         weights_only=True, mmap=True)
    projections = {
        f"model.layers.{i}.{module}.{op}_proj.weight"
        for i in range(80)
        for module, ops in (("self_attn", ("q", "k", "v", "o")),
                            ("mlp", ("gate", "up", "down")))
        for op in ops
    }
    if len(weights) != 963 or {k for k in weights if k.endswith("_proj.weight")} != projections:
        raise ValueError("Unexpected tensor names or count for FM9G 70B")
    for name in projections:
        if weights[name].ndim != 2 or weights[name].dtype != torch.bfloat16:
            raise ValueError(f"Expected BF16 matrix: {name}")
    if reference is not None:
        check_reference(weights, Path(reference))
    else:
        print("Reference comparison skipped", flush=True)

    dst.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fm9g-", dir=dst.parent) as tmp:
        out = Path(tmp) / "weights"
        out.mkdir(mode=0o700)
        index = {}
        size = count = 0
        for i in range(82):
            state = {}
            for name, tensor in weights.items():
                layer = re.match(r"model\.layers\.(\d+)\.", name)
                shard = int(layer[1]) + 1 if layer else (0 if name.startswith("model.embed_tokens.") else 81)
                if shard != i:
                    continue
                if name in projections:
                    state[name], state[name + "_scale"] = quantize(tensor)
                    count += 1
                else:
                    state[name] = tensor.contiguous()
            filename = f"model-{i + 1:05}-of-00082.safetensors"
            save_file(state, out / filename, metadata={"format": "pt"})
            for name, tensor in state.items():
                index[name] = filename
                size += tensor.nbytes
            print("SHARD", i + 1, len(index), count, size, flush=True)
        if len(index) != 1523 or count != 560:
            raise ValueError("Incomplete W8A8 checkpoint")
        q = dict(num_bits=8, type="int", symmetric=True, group_size=None)
        group = dict(targets=["Linear"], format="int-quantized",
                     weights=dict(q, strategy="channel", dynamic=False, observer="minmax"),
                     input_activations=dict(q, strategy="token", dynamic=True),
                     output_activations=None)
        cfg["quantization_config"] = dict(
            quant_method="compressed-tensors", quantization_status="compressed",
            format="int-quantized", config_groups={"group_0": group}, ignore=["lm_head"])
        for f in src.iterdir():
            if f.is_file() and f.suffix in (".model", ".py", ".json", ".txt") and f.name != "config.json":
                shutil.copyfile(f, out / f.name)
        metadata = {"metadata": {"total_size": size}, "weight_map": index}
        (out / "model.safetensors.index.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        if dst.exists() or dst.is_symlink():
            raise FileExistsError(dst)
        out.rename(dst)
    print("QUANTIZED", count, "BYTES", size, "OUTPUT", dst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, default=os.getenv("BF16_MODEL"))
    parser.add_argument("output", nargs="?", type=Path, default=os.getenv("W8_MODEL"))
    parser.add_argument("--reference", type=Path, help="Optional qwen2 directory or model.safetensors file")
    args = parser.parse_args()
    if not args.source or not args.output:
        parser.error("Provide SOURCE OUTPUT or set BF16_MODEL and W8_MODEL")
    convert(args.source, args.output, args.reference)

