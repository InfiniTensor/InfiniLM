"""Load the Iluvatar W4A8 checkpoint directly into TP8 shards."""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from vllm_iluvatar.custom_kernels.pack_int4 import pack_int4
from vllm_iluvatar.custom_kernels.unpack_int4 import unpack_int4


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
            raise ValueError(f"Expected {key}={value} for Iluvatar V4 Flash")
    if config["compress_ratios"][:43] != [0, 0] + [4, 128] * 20 + [4]:
        raise ValueError("Unsupported compression ratios")
    return config


def layer(root, i, rank, draft=False):
    name = f"model-{46 if draft else i + 2:05d}-of-00046"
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
            return get(name + ".weight", axis), get(
                name + ".weight_scale", 0 if axis == 0 else None
            ).float()

        def pair(a, b):
            return tuple(torch.cat(parts) for parts in zip(a, b))

        def hc(kind):
            fn = get("hc_" + kind + "_fn").view(24, 16, -1).transpose(0, 1).contiguous()
            return (
                fn,
                get("hc_" + kind + "_scale"),
                get("hc_" + kind + "_base"),
                get(kind + "_norm.weight"),
            )

        def compressor(prefix):
            return (
                torch.cat([get(prefix + n + ".weight") for n in ("wkv", "wgate")]),
                get(prefix + "ape"),
                get(prefix + "norm.weight"),
            )

        def pack(names, axis):
            def stack(scale):
                suffix = ".weight_scale" if scale else ".weight"

                def part(e, name):
                    t = read(f"ffn.experts.{e}.{name}" + suffix)
                    if scale:
                        t = t.view(-1)
                        return t.chunk(8)[rank] if axis == 0 else t
                    if t.dtype != torch.int8:
                        raise ValueError("Expected packed W4A8 expert")
                    return t.chunk(8, dim=axis)[rank]

                rows = [part(e, name) for e in range(256) for name in names]
                if scale:
                    return torch.cat(rows).view(256, 1, -1).cuda().float()
                return torch.cat(rows).view(256, -1, rows[0].size(1)).cuda()

            return stack(False), stack(True)

        w = dict(
            attn=hc("attn"),
            ffn=hc("ffn"),
            qkv=pair(matrix("attn.wq_a"), matrix("attn.wkv")),
            qn=get("attn.q_norm.weight"),
            kn=get("attn.kv_norm.weight"),
            qb=matrix("attn.wq_b", 0),
            sink=get("attn.attn_sink", 0),
            oa=matrix("attn.wo_a", 0),
            ob=matrix("attn.wo_b", 1),
            gate=get("ffn.gate.weight"),
            route=get("ffn.gate.tid2eid" if i < 3 and not draft else "ffn.gate.bias"),
            shared=pair(
                matrix("ffn.shared_experts.w1", 0), matrix("ffn.shared_experts.w3", 0)
            ),
            shared_down=matrix("ffn.shared_experts.w2", 1),
            up=pack(["w1", "w3"], 0),
            down=pack(["w2"], 1),
        )
        # Store selected projections K-major to avoid small-M TN kernels.
        for name in ("oa", "qkv", "shared"):
            data, scale = w[name]
            w[name] = (data.T.contiguous().T, scale)
        # The down projection has K=256 per rank. Change only physical
        # packing, keeping the signed INT4 values and channel scales.
        data, scale = w["down"]
        w["down"] = (
            torch.cat([pack_int4(unpack_int4(t, "TN"), "NN") for t in data.chunk(8)]),
            scale,
        )
        if draft:
            for key in (
                "hc_head_fn",
                "hc_head_base",
                "hc_head_scale",
                "norm.weight",
                "enorm.weight",
                "hnorm.weight",
            ):
                w[key] = get(key)
            w["e_proj"] = matrix("e_proj")
            w["h_proj"] = matrix("h_proj")
        elif i >= 2:
            w["compress"] = compressor("attn.compressor.")
            if i % 2 == 0:
                w["index"] = compressor("attn.indexer.compressor.")
                w["iq"] = matrix("attn.indexer.wq_b")
                w["iw"] = get("attn.indexer.weights_proj.weight")
        return w


def globals_for_model(root, rank=None):
    result = {}
    for i in (1, 45):
        with safe_open(
            str(Path(root) / f"model-{i:05d}-of-00046.safetensors"), framework="pt"
        ) as f:
            for k in f.keys():
                data = f.get_tensor(k)
                if k == "head.weight" and rank is not None:
                    data = data.chunk(8)[rank]
                result[k] = data.cuda()
    return result
