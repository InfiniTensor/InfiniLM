import glob
import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# 通过环境变量注入三款模型目录，兼容本地开发机与 C500/C550 服务器
DEFAULT_MODEL_ENVS = {
    "e2b": ("GEMMA4_E2B_PATH", "GEMMA4_E2B_DIR"),
    "e4b": ("GEMMA4_E4B_PATH", "GEMMA4_E4B_DIR"),
    "31b": ("GEMMA4_31B_PATH", "GEMMA4_31B_DIR"),
    "26b_a4b": ("GEMMA4_26B_PATH", "GEMMA4_26B_DIR"),
}


@dataclass(frozen=True)
class LayerSpec:
    layer_idx: int
    layer_type: str  # "sliding_attention" | "full_attention"
    is_sliding: bool
    head_dim: int
    num_q_heads: int
    num_kv_heads: int
    k_eq_v: bool
    kv_shared_source_layer: int  # -1 表示不共享
    intermediate_size: int
    rope_theta: float
    partial_rotary_factor: float


def resolve_model_dir(variant: str) -> Optional[Path]:
    for env_key in DEFAULT_MODEL_ENVS[variant.lower()]:
        raw = os.environ.get(env_key)
        if raw:
            p = Path(raw).expanduser().resolve()
            if p.exists():
                return p
    return None


def load_raw_config(model_dir: Path) -> dict:
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing config.json in {model_dir}")
    with cfg_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_layer_specs(cfg: dict) -> List[LayerSpec]:
    tc = cfg["text_config"]
    num_layers = tc["num_hidden_layers"]
    layer_types = tc["layer_types"]
    assert len(layer_types) == num_layers, (
        f"layer_types len {len(layer_types)} != num_hidden_layers {num_layers}"
    )

    num_kv_shared = tc.get("num_kv_shared_layers", 0) or 0
    first_shared = num_layers - num_kv_shared
    use_double_wide = bool(tc.get("use_double_wide_mlp", False))

    # 预先找出非共享层中，最后一个 sliding 与最后一个 full 层作为 KV 共享源
    last_non_shared: Dict[str, int] = {}
    for idx in range(first_shared):
        last_non_shared[layer_types[idx]] = idx

    rope_params = tc["rope_parameters"]
    specs: List[LayerSpec] = []
    for idx, ltype in enumerate(layer_types):
        is_sliding = ltype == "sliding_attention"
        head_dim = tc["head_dim"] if is_sliding else tc["global_head_dim"]
        global_kv = tc.get("num_global_key_value_heads")
        num_kv_heads = (
            tc["num_key_value_heads"] if is_sliding or global_kv is None else global_kv
        )
        k_eq_v = (not is_sliding) and bool(tc.get("attention_k_eq_v", False))
        is_shared = idx >= first_shared
        shared_src = last_non_shared[ltype] if is_shared else -1

        base_inter = tc["intermediate_size"]
        inter = base_inter * 2 if (is_shared and use_double_wide) else base_inter

        rp = rope_params[ltype]
        specs.append(
            LayerSpec(
                layer_idx=idx,
                layer_type=ltype,
                is_sliding=is_sliding,
                head_dim=head_dim,
                num_q_heads=tc["num_attention_heads"],
                num_kv_heads=num_kv_heads,
                k_eq_v=k_eq_v,
                kv_shared_source_layer=shared_src,
                intermediate_size=inter,
                rope_theta=float(rp["rope_theta"]),
                partial_rotary_factor=float(rp.get("partial_rotary_factor", 1.0)),
            )
        )
    return specs


def inspect_safetensors_headers(model_dir: Path) -> Dict[str, Tuple[List[int], str]]:
    """零内存开销读取目录下所有 .safetensors 文件头，返回 {tensor_name: (shape, dtype)}"""
    files = sorted(glob.glob(str(model_dir / "*.safetensors")))
    if not files:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
    tensors: Dict[str, Tuple[List[int], str]] = {}
    for fp in files:
        with open(fp, "rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(header_len).decode("utf-8"))
        for k, v in header.items():
            if k == "__metadata__":
                continue
            tensors[k] = (v["shape"], v["dtype"])
    return tensors
