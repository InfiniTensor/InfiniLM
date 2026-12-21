"""TP2 differential of layers 2-4 of the 1214 checkpoint (trusted sources only).

Build dsv41_decoder_test.cpp as decoder_test.so, then torchrun --standalone
--nproc-per-node=2 this script with emit; run check with a single process.
Both take the same --model, --sglang and --trust-source as the attention test.
"""

import json
import os
import runpy
from pathlib import Path

import dsv41_attention_reference as ref
import torch
from safetensors.torch import load_file, save_file

c = ref.config
layers = range(2, 5)
n = 13
h = c["hidden_size"]
s = c["hc_mult"]


def seed(tokens=None):
    if tokens is not None:
        from safetensors import safe_open

        key = "embed.weight"
        with safe_open(ref.root / ref.idx[key], framework="pt", device="cpu") as f:
            t = f.get_slice(key)
            rows = torch.cat([t[i : i + 1] for i in tokens.tolist()]).cuda()
        mixes = torch.zeros((n, s * (s + 2)), device="cuda")
        mixes[:, 0] = 1
        return rows[:, None, :].repeat(1, s, 1), mixes
    # Nonidentical streams exercise the residual mixing orientation.
    streams = ref.cpu("embed.weight", n * s).cuda().reshape(n, s, h)
    mixes = torch.zeros((n, s * (s + 2)), device="cuda")
    mixes[:, :s] = 1 / s
    return streams, mixes


def frequencies(layer=2):
    rs = c["rope_scaling"]
    compressed = c["compress_ratios"][layer]
    return ref.rot["precompute_freqs_cis"](
        c["qk_rope_head_dim"],
        n,
        rs["original_max_position_embeddings"] if compressed else 0,
        c["compress_rope_theta"] if compressed else c["rope_theta"],
        rs["factor"],
        rs["beta_fast"],
        rs["beta_slow"],
    ).cuda()


def native(layers=layers, name="block", engram=None, runner=None, resume=None):
    import decoder_test
    import torch.distributed as dist

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    if runner is None:
        runner = decoder_test.Rank(rank)
    owns_group = not dist.is_initialized()
    if owns_group:
        dist.init_process_group("gloo")
    world = dist.get_world_size()
    if world != 2:
        raise ValueError("Expected one node with two ranks")
    checkpoint = runpy.run_path(
        str(
            Path(__file__).resolve().parents[3]
            / "python/infinilm/v2/models/deepseek_v41.py"
        )
    )["AttentionCheckpoint"]
    if engram:
        checkpoint = engram.fixture(checkpoint)
    loader = checkpoint(ref.root, world, rank, "cuda")
    blocks = []
    outputs = {}
    extra = engram.inputs(loader, outputs) if engram else {}
    for j in layers:
        b = loader.load_block(j)
        if "engram_table" in b:
            b["injected"] = torch.empty((n, s, h), device="cuda", dtype=torch.bfloat16)
            outputs[f"{j}.injected"] = b["injected"]
        print("loaded", rank, j, flush=True)
        for key, dtype, shape in [
            ("ids", torch.int32, (n, c["num_experts_per_tok"])),
            ("attention", torch.bfloat16, (n, h)),
            ("expert_input", torch.bfloat16, (n, h)),
            ("moe", torch.bfloat16, (n, h)),
            ("output", torch.bfloat16, (n, s, h)),
            ("coeff", torch.float32, (n, s * (s + 2))),
        ]:
            b[key] = torch.empty(shape, device="cuda", dtype=dtype)
            outputs[f"{j}.{key}"] = b[key]
        blocks.append(b)
    freq = frequencies(layers.start)
    for mode in ("eager", "graph"):
        previous = {}
        if resume:
            previous = load_file(f"{resume}-{rank}-{mode}.safetensors")
            streams = previous[f"{layers.start - 1}.output"].cuda()
            mixes = previous[f"{layers.start - 1}.coeff"].cuda()
        else:
            streams, mixes = seed(engram.tokens if layers.start == 0 else None)
        data = dict(
            streams=streams,
            mixes=mixes,
            rope=torch.cat([freq.real, freq.imag], 1).float(),
            **extra,
        )
        torch.cuda.synchronize()
        ids = [decoder_test.unique_id() if rank == 0 else None]
        dist.broadcast_object_list(ids, src=0)
        runner.run(
            world,
            ids[0],
            json.dumps(c),
            layers.start,
            blocks,
            data,
            mode == "graph",
        )
        save_file(
            previous | {k: v.cpu() for k, v in outputs.items()},
            f"{name}-{rank}-{mode}.safetensors",
        )
        print(mode, rank, "done", flush=True)
    if owns_group:
        dist.destroy_process_group()


def attention(x, j, global_kv):
    base = f"layers.{j}.attn."
    freq = frequencies(j)

    def w(name):
        return ref.cpu(base + name + ".weight").cuda()

    def project(t, name):
        return (ref.qdq(t) @ ref.dense(base + name).T).bfloat16()

    def rope(t, inv=False):
        return ref.sg_rope(t, freq, 64, inv)

    qr = ref.norm(project(x, "wq_a"), w("q_norm"))
    q = rope(project(qr, "wq_b").view(n, -1, 512))
    local = ref.qdq(rope(ref.norm(project(x, "wkv"), w("kv_norm")))).bfloat16()
    pos = torch.arange(n, device="cuda")
    if j in c["kv_source_layer_ids"]:

        def pairs(name):
            return ref.sg_mm(x, w("compressor." + name))[: n // 2 * 2].view(-1, 2, 512)

        raw = ref.pool(pairs("wkv"), pairs("wgate")).bfloat16()
        latent = ref.norm(raw, w("compressor.norm"))
        global_kv = ref.quant4(
            ref.sg_rope(latent, freq[: n // 2 * 2 : 2], 64, False), 16
        )
    # All causally visible pairs fit top-k for this short probe.
    assert n // 2 <= c["index_topk"]
    wi = pos[:, None] - torch.arange(c["sliding_window"], device="cuda")
    gi = torch.arange(n // 2, device="cuda").expand(n, -1)
    gi = gi.masked_fill(gi >= (pos[:, None] + 1) // 2, -1)
    sources = [ref.csr(local, wi[:, None].int())]
    if c["compress_ratios"][j]:
        sources.append(ref.csr(global_kv, gi[:, None].int()))
    out = ref.reference(q, sources, ref.cpu(base + "attn_sink").cuda())
    heads = ref.qdq(rope(out.bfloat16(), True)).bfloat16().view(n, c["o_groups"], -1)
    a = ref.dense(base + "wo_a").bfloat16().view(c["o_groups"], c["o_lora_rank"], -1)
    z = torch.einsum("tgd,grd->tgr", heads, a)
    # RowParallelLinear rounds each local result to BF16 before summing.
    # Compute both halves independently from the original checkpoint.
    parts = zip(ref.qdq(z.flatten(1)).chunk(2, 1), ref.dense(base + "wo_b").chunk(2, 1))
    partials = [(x @ w.T).bfloat16().float() for x, w in parts]
    return sum(partials).bfloat16(), global_kv


def route(x, base):
    topk = ref.read_functions(
        ref.sg / "layers/moe/topk.py",
        ["biased_topk_impl"],
        {"_RENORMALIZE_SUM_EPSILON": 1e-20, "ExpertLocationDispatchInfo": object},
    )["biased_topk_impl"]
    logits = x.float() @ ref.cpu(base + "gate.weight").cuda().float().T
    return topk(
        x,
        logits,
        ref.cpu(base + "gate.bias").cuda(),
        c["num_experts_per_tok"],
        True,
        scoring_func="sqrtsoftplus",
        routed_scaling_factor=c["routed_scaling_factor"],
        apply_routed_scaling_factor_on_output=True,
    )


def experts(x, base):
    from safetensors import safe_open

    weights, ids = route(x, base)
    table = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], device="cuda"
    )

    def matrix(f, key):
        raw = f.get_tensor(key + ".weight").view(torch.uint8).cuda()
        sc = f.get_tensor(key + ".scale").view(torch.uint8).cuda()
        codes = torch.stack((raw & 15, raw >> 4), -1).flatten(1)
        return (
            table[codes.long()].view(*sc.shape, 32)
            * torch.exp2(sc.float() - 127)[..., None]
        ).flatten(1)

    def expert(rows, mat, alpha):
        rounded = ref.qdq(rows)
        g, u = [(rounded @ mat(w).T).bfloat16().float() for w in ("w1", "w3")]
        limit = c["swiglu_limit"]
        z = (
            torch.nn.functional.silu(g.clamp_max(limit))
            * u.clamp(-limit, limit)
            * alpha
        )
        return (ref.qdq(z.bfloat16()) @ mat("w2").T).bfloat16().float()

    output = expert(x, lambda w: ref.dense(base + "shared_experts." + w), 1.0)
    # The reference looks up selected experts in their original files and
    # does not consume the native packed expert arrays or rank ownership.
    from contextlib import ExitStack

    with ExitStack() as stack:
        opened = {}
        for e in ids.unique().tolist():
            prefix = base + f"experts.{e}."

            def local(w):
                key = prefix + w
                file = ref.idx[key + ".weight"]
                if file not in opened:
                    opened[file] = stack.enter_context(
                        safe_open(ref.root / file, framework="pt", device="cpu")
                    )
                return matrix(opened[file], key)

            row, k = torch.where(ids == e)
            output[row] += expert(x[row], local, weights[row, k, None])
    return output.bfloat16(), ids


def check(layers=layers, name="block", engram=None):
    from typing import Tuple

    mhc = ref.read_functions(
        ref.src / "layernorm/mhc.py",
        ["_mhc_pre_torch", "_mhc_post_torch"],
        {"Tuple": Tuple},
    )
    native = load_file(f"{name}-0-eager.safetensors", device="cuda:0")
    for rank in range(2):
        for mode in ("eager", "graph"):
            other = load_file(f"{name}-{rank}-{mode}.safetensors", device="cuda:0")
            for key, value in native.items():
                assert torch.equal(value, other[key]), (
                    rank,
                    mode,
                    key,
                    ref.rel(other[key], value),
                )
    print("rank and graph parity passed", flush=True)
    streams, mixes = seed(engram.tokens if layers.start == 0 else None)
    previous = mixes[:, :s]
    global_kv = None
    restart_kv = None
    report = []
    for j in layers:
        prefix = f"layers.{j}."
        record = {"layer": j}

        def stage(name):
            return native[f"{j}.{name}"]

        def err(name, target):
            record[name] = ref.rel(stage(name), target)

        # Two separate chains: an independent reference and a diagnostic
        # restart from native streams using native sublayer outputs.
        restart, pre = (
            (streams, previous)
            if j == layers.start
            else (native[f"{j - 1}.output"], native[f"{j - 1}.coeff"][:, :s])
        )
        if j in c["engram_layer_ids"]:
            streams = engram.verify(native, streams, restart, record)
            restart = stage("injected")
        for side in ("attn", "ffn"):
            w, bias, scale = [
                ref.cpu(prefix + "hc_" + side + "_" + k).cuda()
                for k in ("fn", "base", "scale")
            ]
            norm_weight = ref.cpu(prefix + side + "_norm.weight").cuda()

            def prepare(residual, delayed):
                post, comb, _ = mhc["_mhc_pre_torch"](
                    residual,
                    w,
                    scale,
                    bias,
                    c["rms_norm_eps"],
                    c["hc_eps"],
                    c["hc_eps"],
                    2.0,
                    c["hc_sinkhorn_iters"],
                )
                x = (residual.float() * delayed.unsqueeze(-1)).sum(1).bfloat16()
                raw = residual.flatten(1).float()
                stats = (raw @ w[:s].T) * torch.rsqrt(
                    raw.square().mean(1, keepdim=True) + c["rms_norm_eps"]
                )
                fresh = torch.sigmoid(stats * scale[0] + bias[:s]) + c["hc_eps"]
                return ref.norm(x, norm_weight), fresh, post, comb

            x, previous, post, comb = prepare(streams, previous)
            probe, pre, p, m = prepare(restart, pre)
            sublayer = stage("attention" if side == "attn" else "moe")
            restart = mhc["_mhc_post_torch"](sublayer, restart, p, m)
            if side == "attn":
                branch, global_kv = attention(x, j, global_kv)
                err("attention", branch)
                # A later layer can read the source layer's compressed KV.
                # Do not leak the independent chain's KV into this restart.
                isolated, restart_kv = attention(probe, j, restart_kv)
                record["same_state_attention"] = ref.rel(stage("attention"), isolated)
            else:
                record["same_state_ffn_input"] = ref.rel(stage("expert_input"), probe)
                record["same_branches_output"] = ref.rel(stage("output"), restart)
                record["same_branches_coeff"] = ref.rel(
                    stage("coeff"), torch.cat([pre, p.flatten(1), m.flatten(1)], dim=1)
                )
                err("expert_input", x)
                branch, ids = experts(x, prefix + "ffn.")
                err("moe", branch)
                same, matched_ids = experts(stage("expert_input"), prefix + "ffn.")
                record["same_input_moe"] = ref.rel(stage("moe"), same)

                def misses(other):
                    return int(
                        (~(stage("ids")[:, :, None] == other[:, None, :]).any(-1)).sum()
                    )

                record["route_changes"] = misses(ids)
                record["same_input_route_changes"] = misses(matched_ids)
                err(
                    "coeff",
                    torch.cat([previous, post.flatten(1), comb.flatten(1)], dim=1),
                )
            streams = mhc["_mhc_post_torch"](branch, streams, post, comb)
        err("output", streams)
        record["cosine"] = float(
            torch.nn.functional.cosine_similarity(
                streams.float().flatten(), stage("output").float().flatten(), dim=0
            )
        )
        print(record, flush=True)
        report.append(record)
    Path(f"{name}s.json").write_text(json.dumps(report, indent=2))
    for entry in report:
        assert entry["same_input_route_changes"] == 0
        assert entry["same_state_attention"] < 0.01
        assert entry["same_input_moe"] < 0.01
        assert entry["same_state_ffn_input"] < 0.005
        assert entry["same_branches_output"] < 0.005
        assert entry["same_branches_coeff"] < 0.005
        assert entry["output"] < 0.05


if __name__ == "__main__":
    if ref.args.action == "emit":
        native()
    else:
        check()
