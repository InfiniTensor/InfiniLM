"""Load the 0731 W8A8 or W4A8 checkpoint directly into TP8 shards."""

import json
from pathlib import Path

import torch
from safetensors import safe_open


def validate(root):
    config = json.loads((Path(root) / "config.json").read_text())
    expected = dict(
        model_type="deepseek_v4",
        num_hidden_layers=43,
        hidden_size=4096,
        num_attention_heads=64,
        head_dim=512,
        num_hash_layers=3,
        n_routed_experts=256,
        num_experts_per_tok=6,
        moe_intermediate_size=2048,
        index_topk=512,
        sliding_window=128,
        vocab_size=129280,
    )
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Expected {key}={value} for Mars V4 Flash")
    if config.get("expert_dtype") not in ("int8", "int4"):
        raise ValueError("Expected int8 or int4 routed experts")
    if config["expert_dtype"] == "int4":
        groups = config.get("compression_config", {}).get("config_groups", {})
        for target, bits in (("Linear", 8), ("FusedMoE", 4)):
            specs = [g for g in groups.values() if target in g.get("targets", [])]
            if len(specs) != 1:
                raise ValueError(f"Missing or ambiguous {target} quantization")
            weight = specs[0].get("weights", {})
            act = specs[0].get("input_activations", {})
            if not (
                weight.get("num_bits") == bits
                and weight.get("strategy") == "channel"
                and weight.get("symmetric")
                and weight.get("group_size") is None
                and act.get("num_bits") == 8
                and act.get("strategy") == "token"
                and act.get("dynamic")
                and act.get("symmetric")
            ):
                raise ValueError(
                    f"Expected symmetric per-channel W{bits} and dynamic token A8 for {target}"
                )
    if config["compress_ratios"][:43] != [0, 0] + [4, 128] * 20 + [4]:
        raise ValueError("Unsupported compression ratios")
    return config


def layer(root, i, rank, draft=False, *, packed=None):
    if packed is None:
        packed = validate(root)["expert_dtype"] == "int4"
    name = f"model-mtp-{i:05}" if draft else f"model-layers-{i:05}"
    prefix = "mtp" if draft else "layers"
    with safe_open(
        str(Path(root) / f"{name}.safetensors"),
        framework="pt",
        device="cpu",
    ) as f:

        def read(name, axis=None):
            t = f.get_tensor(f"{prefix}.{i}." + name)
            if axis is not None:
                t = t.chunk(8, dim=axis)[rank]
            return t

        def get(name, axis=None):
            return read(name, axis).contiguous().cuda()

        def matrix(name, axis=None):
            return (
                get(name + ".weight", axis),
                get(name + ".weight_scale", 0 if axis == 0 else None).float(),
            )

        def pair(a, b):
            return tuple(torch.cat(parts) for parts in zip(a, b))

        def hc(kind):
            return tuple(
                get("hc_" + kind + "_" + s) for s in ("fn", "scale", "base")
            ) + (get(kind + "_norm.weight"),)

        def compressor(prefix):
            return (
                torch.cat([get(prefix + n + ".weight") for n in ("wkv", "wgate")]),
                get(prefix + "ape"),
                get(prefix + "norm.weight"),
            )

        def pack(names, axis):
            def stack(scale):
                suffix = (
                    ".weight_scale"
                    if scale
                    else (".weight_packed" if packed else ".weight")
                )
                dim = None if scale and axis == 1 else axis
                rows = [
                    read(f"ffn.experts.{e}.{name}" + suffix, dim)
                    for e in range(256)
                    for name in names
                ]
                result = torch.cat(rows).view(256, -1, rows[0].size(1)).cuda()
                if packed:
                    # Each stored word covers eight adjacent input channels.
                    # w2 is sharded on word boundaries before reinterpretation.
                    if scale:
                        return result.float().transpose(1, 2).contiguous()
                    expected = (256, 512, 512) if axis == 0 else (256, 4096, 32)
                    if result.dtype != torch.int32 or result.shape != expected:
                        raise ValueError(
                            f"Invalid INT4 expert matrix {result.shape} {result.dtype}"
                        )
                return result.float() if scale else result

            return stack(False), stack(True)

        w = dict(
            attn=hc("attn"),
            ffn=hc("ffn"),
            qkv=pair(matrix("attn.wq_a"), matrix("attn.wkv")),
            qn=get("attn.q_norm.weight"),
            kn=get("attn.kv_norm.weight"),
            qb=matrix("attn.wq_b", 0),
            sink=get("attn.attn_sink", 0),
            all_sink=get("attn.attn_sink"),
            oa=get("attn.wo_a.weight", 0),
            ob=matrix("attn.wo_b", 1),
            gate=get("ffn.gate.weight"),
            route=get("ffn.gate.tid2eid" if i < 3 and not draft else "ffn.gate.bias"),
            shared=pair(
                matrix("ffn.shared_experts.w1"), matrix("ffn.shared_experts.w3")
            ),
            shared_down=matrix("ffn.shared_experts.w2"),
            up=pack(["w1", "w3"], 0),
            down=pack(["w2"], 1),
        )
        if draft:
            if i == 0:
                if packed:
                    w["draft_embed"] = get("emb.tok_emb.weight")
                w["main_proj"] = get("main_proj.weight")
                w["main_norm"] = get("main_norm.weight")
            if i == 2:
                for key in (
                    "hc_head_fn",
                    "hc_head_scale",
                    "hc_head_base",
                    "norm.weight",
                ):
                    w[key] = get(key)
                if packed:
                    w["draft_head"] = get("head.weight", 0)
                w["markov1"] = get("markov_head.markov_w1.weight")
                w["markov2"] = get("markov_head.markov_w2.weight", 0)
        elif i >= 2:
            w["compress"] = compressor("attn.compressor.")
            if i % 2 == 0:
                w["index"] = compressor("attn.indexer.compressor.")
                w["iq"] = matrix("attn.indexer.wq_b")
                w["iw"] = get("attn.indexer.weights_proj.weight")
        return w


def globals_for_model(root, rank=None):
    with safe_open(
        str(Path(root) / "model_exclude_layers.safetensors"),
        framework="pt",
        device="cpu",
    ) as f:
        result = {}
        for k in f.keys():
            data = f.get_tensor(k)
            if k == "head.weight" and rank is not None:
                data = data.chunk(8)[rank]
            result[k] = data.cuda()
        return result
