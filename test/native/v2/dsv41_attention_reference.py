"""Offline Hygon differential. Run emit, paged_latent_test CONFIG, then check
in the same scratch directory. Only use trusted source and checkpoint
directories: this executes selected Python functions from both.
"""

import argparse
import ast
import json
import math
import runpy
import typing
from pathlib import Path

import torch
from safetensors import safe_open

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("action", choices=["emit", "check"])
p.add_argument(
    "--sglang",
    type=Path,
    required=True,
    help="Trusted SGLang source tree, tested at 168f85b",
)
p.add_argument(
    "--model",
    type=Path,
    required=True,
    help="Trusted DeepSeek-V4.1 checkpoint",
)
p.add_argument(
    "--rope-source",
    type=Path,
    help="Trusted inference/model.py if omitted by the quantized checkpoint",
)
p.add_argument(
    "--trust-source",
    action="store_true",
    help="Allow execution of functions from both local source directories",
)
args = p.parse_args()
if not args.trust_source:
    p.error(
        "Review the local SGLang and checkpoint sources before passing --trust-source"
    )
root = args.model
sg = args.sglang / "python/sglang/srt"
config = json.loads((root / "config.json").read_text())["text_config"]
ref_file = (
    args.sglang
    / "test/registered/attention/unittests/dsv4/test_dsv41_opus_sparse_prefill_hip.py"
)


def read_functions(path, names, namespace=None, cls=None):
    ns = {
        "torch": torch,
        "_is_hip": True,
        "Optional": typing.Optional,
        "Sequence": typing.Sequence,
        "List": typing.List,
        **(namespace or {}),
    }
    nodes = ast.parse(path.read_text()).body
    if cls:
        nodes = next(
            x for x in nodes if isinstance(x, ast.ClassDef) and x.name == cls
        ).body
    selected = [x for x in nodes if isinstance(x, ast.FunctionDef) and x.name in names]
    assert len(selected) == len(names)
    for x in selected:
        x.decorator_list = []
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), ns)
    return ns


idx = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
channel = "layers.0.attn.wq_a.weight_scale" in idx


def cpu(key, rows=None):
    with safe_open(root / idx[key], framework="pt", device="cpu") as f:
        return f.get_slice(key)[:rows] if rows else f.get_tensor(key)


def channel_linear(x, name, tp=1, get=cpu):
    """Independent, unpacked PyTorch oracle; no HIPC packing or vendor GEMMs."""
    if name + ".weight_packed" in idx:
        packed = get(name + ".weight_packed").cuda()
        w = ((packed[..., None] >> (4 * torch.arange(8, device="cuda"))) & 15).flatten(
            1
        ) - 8
    else:
        w = get(name + ".weight").cuda()
    scales = get(name + ".weight_scale").cuda().flatten()
    parts = []
    for a, b in zip(x.float().chunk(tp, -1), w.chunk(tp, -1)):
        step = a.abs().amax(-1, keepdim=True).clamp_min(1e-7) / 127
        result = (a / step).round() @ b.float().T
        parts.append((result * step * scales).bfloat16().float())
    return sum(parts).bfloat16()


def qdq(x):
    v = x.float().unflatten(-1, (-1, 32))
    factor = torch.exp2(
        torch.ceil(torch.log2(v.abs().amax(-1, keepdim=True).clamp_min(1.0e-4) / 448))
    )
    a = (v / factor).clamp(-448, 448)
    step = torch.exp2(torch.floor(torch.log2(a.abs())).clamp_min(-6) - 3)
    return (torch.round(a / step) * step * factor).flatten(-2)


def dense(name, rows=None):
    packed = cpu(name + ".weight", rows)
    lut = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float().cuda()
    vals = lut[packed.view(torch.uint8).cuda().long()]
    sc = cpu(name + ".scale", None if rows is None else rows // 32)
    scale = torch.exp2(sc.view(torch.uint8).cuda().float() - 127)
    return (vals.view(len(vals) // 32, 32, -1, 32) * scale[:, None, :, None]).view_as(
        vals
    )


scale = 1 / math.sqrt(512)
reference = read_functions(
    ref_file, ["_attention_reference"], {"D": 512, "SCALE": scale}
)["_attention_reference"]


def csr(kv, ids):
    valid = (ids >= 0) & (ids < len(kv))
    counts = valid.flatten(1).sum(1)
    return kv.view(-1, 512), (
        ids[valid],
        torch.nn.functional.pad(counts.cumsum(0), (1, 0)),
    )


src = sg.parent / "kernels/ops"
quant = runpy.run_path(str(src / "quantization/fp4_fake_quant.py"))
rot = read_functions(
    args.rope_source or root / "inference/model.py",
    ["precompute_freqs_cis", "apply_rotary_emb"],
    {"math": math},
)
pool = read_functions(
    sg / "layers/attention/dsv4/dsv41_sparse.py",
    ["pool_pairs"],
    cls="DeepseekV41Compressor",
)["pool_pairs"]
reduce = read_functions(
    src / "attention/dsv4/index_score_reduce.py", ["reduce_head_scores"]
)["reduce_head_scores"]
sg_rope = read_functions(sg / "layers/attention/dsv4/dsv41_sparse.py", ["rope_tail"])[
    "rope_tail"
]
torch.manual_seed(887)
sg_mm = read_functions(src / "gemm/bf16_fp32.py", ["_linear_bf16_fp32_cublas"])[
    "_linear_bf16_fp32_cublas"
]


def norm(x, w=1.0):
    x = x.float()
    return (
        x * torch.rsqrt(x.square().mean(-1, keepdim=True) + config["rms_norm_eps"]) * w
    ).bfloat16()


def quant4(t, g):
    return quant["fake_quant_fp4" if g == 32 else "fake_quant_compressed_kv"](
        t.cpu()
    ).cuda()


def rel(x, y):
    return float((x.float() - y.float()).norm() / y.float().norm())


def probe(layer, tp, rank):
    ratio = config["compress_ratios"][layer]
    L = 576 * max(1, ratio) + 1
    x = norm(cpu("embed.weight", L).cuda())
    base = f"layers.{layer}.attn."
    heads = config["num_attention_heads"] // tp
    groups = config["o_groups"] // tp
    first = rank * heads
    out_width = groups * config["o_lora_rank"]
    out_slice = slice(rank * out_width, (rank + 1) * out_width)

    def w(name):
        return cpu(base + name + ".weight").cuda()

    def project(t, k, n=None):
        return (qdq(t) @ dense(base + k, n).T).bfloat16()

    rs = config["rope_scaling"]
    freq = rot["precompute_freqs_cis"](
        64,
        L,
        rs["original_max_position_embeddings"] if ratio else 0,
        config["compress_rope_theta"] if ratio else config["rope_theta"],
        rs["factor"],
        rs["beta_fast"],
        rs["beta_slow"],
    ).cuda()

    def rope(t, span=1, inv=False):
        return sg_rope(t, freq[: len(t) * span : span], 64, inv)

    directory = Path(str(layer))
    directory.mkdir(exist_ok=True)

    def save(name, tensor):
        tensor.contiguous().view(torch.uint8).cpu().numpy().tofile(directory / name)

    def get(name, dt):
        import numpy as np

        return (
            torch.from_numpy(np.fromfile(directory / name, dtype=np.uint8))
            .view(dt)
            .cuda()
        )

    if args.action == "emit":
        loader = runpy.run_path(
            str(
                Path(__file__).resolve().parents[3]
                / "python/infinilm/v2/models/deepseek_v41.py"
            )
        )["AttentionCheckpoint"]
        for name, tensor in loader(root, tp, rank, "cuda").load(layer).items():
            save(name, tensor)
        save("x", x)
        save("rope_cache", torch.cat([freq.real, freq.imag], 1).float())
        return

    # Slice the full reference projections independently of the native loader.
    qr = norm(project(x, "wq_a"), w("q_norm"))
    q = rope(
        project(qr, "wq_b").view(L, -1, 512)[:, first : first + heads].contiguous()
    )
    sink = cpu(base + "attn_sink").cuda()[first : first + heads]
    local = qdq(rope(norm(project(x, "wkv"), w("kv_norm")))).bfloat16()
    pos = torch.arange(L, dtype=torch.int32, device="cuda")
    idx = pos[:, None] - torch.arange(128, device="cuda")[None, :]
    woa = dense(base + "wo_a")[out_slice].bfloat16().reshape(groups, 1024, -1)
    wob = dense(base + "wo_b")[:, out_slice]

    def proj(t):
        z = rope(t.bfloat16().clone(), 1, True)
        grouped = qdq(z.flatten(1)).bfloat16().view(L, groups, -1)
        a = torch.einsum("tgd,grd->tgr", grouped, woa)
        return (qdq(a.flatten(1)) @ wob.T).bfloat16()

    att = get("out", torch.bfloat16).view_as(q)
    contribution = get("projection", torch.bfloat16).view_as(x)
    if not ratio:
        target = reference(q, [csr(local, idx[:, None, :].int())], sink)
        data = dict(
            layer=layer,
            attention=rel(att, target),
            projection=rel(contribution, proj(target)),
        )
        print(data, flush=True)
        (directory / "sg-result.json").write_text(json.dumps(data, indent=2))
        assert data["attention"] < 0.02 and data["projection"] < 0.03
        return
    ikq = quant4(rope(project(qr, "indexer.wq_b").view(L, 32, 128)), 32)
    weights = (x @ w("indexer.weights_proj").T) * (128**-0.5 * 32**-0.5)

    K = 512
    chunks = [1, 127, 1, 271, L - 401, 1]

    def compress(name):
        weight = w(name)
        return torch.cat([sg_mm(t, weight) for t in x.split(chunks)])

    v = compress("compressor.wkv")
    if ratio == 2:
        gate = compress("compressor.wgate")
        truth = pool(v[:-1].view(-1, 2, 512), gate[:-1].view(-1, 2, 512)).bfloat16()
    else:
        truth = v.bfloat16()

    def lat(t):
        a = norm(t, w("compressor.norm"))
        key = norm(a @ w("indexer.wk").T, w("indexer.k_norm"))
        return rope(a, ratio), rope(key, ratio)

    full, key = lat(truth)
    full = quant4(full, 16)
    key = quant4(key, 32)

    lengths = (pos + 1) // ratio
    scores = reduce(torch.einsum("thd,nd->thn", ikq, key), weights)
    scores.masked_fill_(
        torch.arange(len(key), device="cuda")[None, :] >= lengths[:, None], -torch.inf
    )
    picked = scores.topk(K, dim=1, sorted=False).indices.sort(1).values.int()
    picked[picked >= lengths[:, None]] = -1

    def gold(ids):
        return reference(
            q, [csr(local, idx[:, None, :].int()), csr(full, ids[:, None, :])], sink
        )

    ids = get("indices", torch.int32).view(L, K)
    kv = get("gathered", torch.bfloat16).view_as(full)
    k = get("keys", torch.bfloat16).view_as(key)
    assert torch.equal((ids >= 0).sum(-1), lengths.clamp_max(K))
    assert not (ids >= lengths[:, None]).any()
    assert not ((ids[:, 1:] >= 0) & (ids[:, 1:] <= ids[:, :-1])).any()
    threshold = scores.topk(K, dim=1).values[:, -1]
    score = scores.gather(1, ids.clamp_min(0).long()).masked_fill(ids < 0, torch.inf)
    deficit = (threshold - score.min(1).values).clamp_min(0)
    target = gold(picked)
    same = gold(ids)
    native_iq = get("index_query", torch.bfloat16).view_as(ikq)
    native_weights = get("head_weights", torch.bfloat16).view_as(weights)
    actual_scores = reduce(torch.einsum("thd,nd->thn", native_iq, k), native_weights)
    actual_scores.masked_fill_(
        torch.arange(len(k), device="cuda")[None, :] >= lengths[:, None], -torch.inf
    )
    actual_cutoff = actual_scores.topk(K, dim=1).values[:, -1]
    actual_picked = actual_scores.gather(1, ids.clamp_min(0).long()).masked_fill(
        ids < 0, torch.inf
    )
    actual_gap = (actual_cutoff - actual_picked.min(1).values).clamp_min(0)
    same_bank = reference(
        q, [csr(local, idx[:, None, :].int()), csr(kv, ids[:, None, :])], sink
    )
    data = dict(
        layer=layer,
        ratio=ratio,
        tokens=L,
        kv_rel=rel(kv, full),
        key_rel=rel(k, key),
        stored_key_misses=int((actual_gap > 0).sum()),
        stored_key_deficit=float(actual_gap.max()),
        same_bank=rel(att, same_bank),
        changed=int((ids != picked).any(1).sum()),
        non_tie=int((deficit > 0).sum()),
        max_deficit=float(deficit.max()),
        same_ids=rel(att, same),
        attention=rel(att, target),
        projection=rel(contribution, proj(target)),
        output_only=rel(contribution, proj(att)),
        index_query=rel(native_iq, ikq),
        head_weights=rel(native_weights, weights),
        max_err=float((att.float() - target).abs().max()),
    )
    assert data["stored_key_misses"] == 0
    assert max(data["output_only"], data["index_query"], data["head_weights"]) < 0.01
    if layer == 2:
        # One row stream is identical to the solo case. GEMM dimensions
        # change with packing, so compare floats by error and IDs exactly.
        for name, solo in [
            ("packed", contribution),
            ("packed-out", att),
            ("packed-kv", kv),
            ("packed-keys", k),
            ("packed-iq", native_iq),
            ("packed-ids", ids),
        ]:
            value = get(name, solo.dtype).view_as(solo)
            replay = get("graph-" + name, solo.dtype).view_as(solo)
            assert torch.equal(value, replay), name
            if name == "packed-ids":
                assert torch.equal(value, solo)
            else:
                data[name] = rel(value, solo)
                assert data[name] < 0.01, (name, data[name])
        assert torch.equal(
            get("packed-q", torch.bfloat16), get("graph-packed-q", torch.bfloat16)
        )
    assert (
        data["kv_rel"] < 0.005 and data["key_rel"] < 0.005 and data["projection"] < 0.02
    )
    if layer == 20:
        blocks = get("compact-graph-blocks", torch.int32).view(L, 66)
        new = get("compact-graph-indices", torch.int32).view(L, K)
        coarse = (
            torch.nn.functional.pad(actual_scores, (0, -L % 8), value=-torch.inf)
            .view(L, -1, 8)
            .amax(-1)
        )
        coarse.scatter_(1, ((lengths - 1) // 8).long()[:, None], torch.inf)
        cutoff = coarse.topk(66, dim=1).values[:, -1]

        def verify_choice(selected, score, cutoff):
            vals = score.gather(1, selected.clamp_min(0).long()).masked_fill(
                selected < 0, torch.inf
            )
            assert (vals.min(1).values >= cutoff).all()
            assert not (
                (selected[:, 1:] >= 0) & (selected[:, 1:] <= selected[:, :-1])
            ).any()

        verify_choice(blocks, coarse, cutoff)
        assert torch.equal((blocks >= 0).sum(-1), ((lengths + 7) // 8).clamp_max(66))
        mask = torch.zeros_like(coarse, dtype=torch.bool)
        row, index = (blocks >= 0).nonzero(as_tuple=True)
        mask[row, blocks[row, index].long()] = True
        allowed = mask.repeat_interleave(8, dim=1)[:, :L]
        compact = actual_scores.masked_fill(~allowed, -torch.inf)
        verify_choice(new, compact, compact.topk(K, dim=1).values[:, -1])
        assert torch.equal((new >= 0).sum(-1), lengths.clamp_max(K))
        reuse = get("compact-graph-reused", torch.bfloat16).view_as(q)
        data["compact_same_ids"] = rel(reuse, gold(new))
        assert data["compact_same_ids"] < 0.01
    print(data, flush=True)
    (directory / "sg-result.json").write_text(json.dumps(data, indent=2))
    assert (
        torch.isfinite(att).all()
        and data["same_ids"] < 0.01
        and data["attention"] < 0.02
    )


if __name__ == "__main__":
    for layer, tp, rank in [(0, 8, 7), (2, 8, 0), (20, 4, 1)]:
        probe(layer, tp, rank)
