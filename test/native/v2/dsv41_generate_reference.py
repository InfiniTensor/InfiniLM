"""Reduced text model, real weights and free-running GPU greedy feedback.

Build the dsv41_decoder_test.cpp bridge with the same prerequisites as
dsv41_decode_reference.py plus embedding and argmax. Run emit via torchrun
--standalone --nproc-per-node=4, then check with a single HCU. Both commands
take --model, --sglang and --trust-source. No reference server required.
"""

import json
import os
import runpy
from pathlib import Path

import dsv41_decoder_reference as decoder
import torch
import torch.distributed as dist
from dsv41_decoder_reference import c, n, ref
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

prompts = ("The capital of France is", "The quick brown fox jumps")
cases = [(depth, prompt) for depth in (5, 2) for prompt in prompts]
tp = 4


def emit():
    import decoder_test

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo")
    if dist.get_world_size() != tp:
        raise ValueError("expected TP4")
    runner = decoder_test.Rank(rank)
    checkpoint = runpy.run_path(
        str(
            Path(__file__).resolve().parents[3]
            / "python/infinilm/v2/models/deepseek_v41.py"
        )
    )["AttentionCheckpoint"]
    loader = checkpoint(ref.root, tp, rank, "cuda")
    weights = loader.load_text_weights()
    blocks = []
    for j in range(max(depth for depth, _ in cases)):
        blocks.append(loader.load_block(j))
        print("loaded", rank, j, torch.cuda.memory_allocated() / 2**30, flush=True)

    def table(index):
        f = decoder.frequencies(index)
        return torch.cat([f.real, f.imag], 1).float()

    tokenizer = Tokenizer.from_file(str(ref.root / "tokenizer.json"))
    state = loader.engram_state(1)

    def buf(*shape, dtype=torch.bfloat16):
        return torch.empty(shape, device="cuda", dtype=dtype)

    s, h = c["hc_mult"], c["hidden_size"]
    for case, (depth, text) in enumerate(cases):
        prompt = torch.tensor(
            tokenizer.encode(text, add_special_tokens=False).ids, device="cuda"
        )
        rounds = n - len(prompt) + 1
        for graph in (False, True):
            outs = dict(
                logits=buf(rounds, c["vocab_size"], dtype=torch.float32),
                sampled=buf(rounds, dtype=torch.int64),
                normalized=buf(rounds, h),
                residuals=buf(rounds, s, h),
                coeffs=buf(rounds, s * (s + 2), dtype=torch.float32),
                hashes=buf(
                    len(c["engram_layer_ids"]),
                    n,
                    (c["engram_max_ngram_size"] - 1) * c["engram_n_heads"],
                    dtype=torch.int64,
                ),
            )
            data = dict(
                tokens=prompt,
                local_rope=table(0),
                compressed_rope=table(2),
                **weights,
                **state,
                **outs,
            )
            torch.cuda.synchronize()
            ids = [decoder_test.unique_id() if rank == 0 else None]
            dist.broadcast_object_list(ids, src=0)
            runner.run(tp, ids[0], json.dumps(c), 0, blocks[:depth], data, graph)
            print("result", case, rank, graph, outs["sampled"].tolist(), flush=True)
            save_file(
                {
                    k: t.cpu()
                    for k, t in dict(
                        **outs, prompt=prompt, history=state["history"]
                    ).items()
                },
                f"gen-{case}-{rank}-{int(graph)}.safetensors",
            )
    dist.destroy_process_group()


class Reference:
    """Recompute each causal prefix from scratch, without native cache or IDs."""

    def __init__(self):
        from types import SimpleNamespace

        self.mhc = decoder.load_mhc()
        self.embed = ref.cpu("embed.weight").cuda()
        self.norm = ref.cpu("norm.weight").cuda()
        self.head = SimpleNamespace(weight=ref.cpu("head.weight").cuda().float())
        self.processor = SimpleNamespace(use_fp32_lm_head=True)
        self.project = ref.read_functions(
            ref.sg / "layers/logits_processor.py",
            ["_compute_lm_head"],
            {
                "VocabParallelEmbedding": object,
                "should_apply_lm_head_quant_method": lambda *_: False,
            },
            cls="LogitsProcessor",
        )["_compute_lm_head"]

    def finish(self, streams, previous):
        x = (streams.float() * previous.unsqueeze(-1)).sum(1).bfloat16()
        norm = ref.norm(x, self.norm)
        return norm, self.project(self.processor, norm, self.head)

    def forward(self, tokens, depth):
        from dsv41_engram_reference import EngramProbe

        streams = self.embed[tokens.cuda()][:, None, :].repeat(1, c["hc_mult"], 1)
        prev = torch.zeros((len(tokens), c["hc_mult"]), device="cuda")
        prev[:, 0] = 1
        kv = None
        for layer in range(depth):
            prefix = f"layers.{layer}."
            if layer in c["engram_layer_ids"]:
                probe = EngramProbe(layer, tokens)
                streams = probe.sg["engram_gate"](
                    streams, *probe.projection(), c["rms_norm_eps"], 1e-6
                )
            for side in ("attn", "ffn"):
                x, prev, post, comb = decoder.pre_mix(self.mhc, prefix, side)(
                    streams, prev
                )
                if side == "attn":
                    branch, kv = decoder.attention(x, layer, kv, tp)
                else:
                    branch, _ = decoder.experts(x, prefix + "ffn.")
                streams = self.mhc["_mhc_post_torch"](branch, streams, post, comb)
        return self.finish(streams[-1:], prev[-1:])[1][0]


def reference_case(model, case):
    tokenizer = Tokenizer.from_file(str(ref.root / "tokenizer.json"))
    depth, text = cases[case]
    prompt = tokenizer.encode(text, add_special_tokens=False).ids
    ids = list(prompt)
    logits = []
    while len(ids) <= n:
        scores = model.forward(torch.tensor(ids), depth)
        logits.append(scores.cpu())
        ids.append(int(scores.argmax()))
        print("reference", case, len(logits), ids[-1], flush=True)
    save_file(
        dict(
            prompt=torch.tensor(prompt),
            sampled=torch.tensor(ids[len(prompt) :]),
            logits=torch.stack(logits),
        ),
        f"ref-gen-{case}.safetensors",
    )


def compare(model, case):
    from dsv41_engram_reference import EngramProbe

    def native(rank, graph):
        return load_file(f"gen-{case}-{rank}-{graph}.safetensors")

    first = native(0, 0)
    for rank in range(tp):
        for graph in (0, 1):
            other = native(rank, graph)
            for key, value in first.items():
                assert torch.equal(value, other[key]), (case, rank, graph, key)

    expected = load_file(f"ref-gen-{case}.safetensors")
    assert torch.equal(first["prompt"], expected["prompt"])
    assert torch.equal(first["sampled"], first["logits"].argmax(-1))
    # Hash the actual feedback sequence independently. The last prediction
    # is returned to the client and has not entered the cache yet.
    inputs = torch.cat((first["prompt"], first["sampled"][:-1]))
    probe = EngramProbe(1, inputs)
    assert torch.equal(first["hashes"], probe.ids)
    history = probe.vocab[inputs.flip(0)[: c["engram_max_ngram_size"] - 1]]
    assert torch.equal(first["history"].flatten(), history)
    depth, text = cases[case]
    records = []
    matched_logits = []
    common = True
    for i, actual in enumerate(first["logits"]):
        # Once the free-running traces split, compare on the native prefix
        # too. Unrelated next-token distributions are not a drift metric.
        target = (
            expected["logits"][i]
            if common
            else model.forward(inputs[: len(first["prompt"]) + i], depth).cpu()
        )
        norm, head = model.finish(
            first["residuals"][i : i + 1].cuda(),
            first["coeffs"][i : i + 1, : c["hc_mult"]].cuda(),
        )
        isolated = model.project(
            model.processor, first["normalized"][i : i + 1].cuda(), model.head
        )
        vals, ids = target.topk(2)
        assert torch.isfinite(actual).all() and torch.isfinite(target).all()
        matched_logits.append(target)
        sample = int(first["sampled"][i])
        row = dict(
            step=i + 1,
            shared_history=common,
            native=sample,
            ref_free=int(expected["sampled"][i]),
            ref_same_prefix=int(ids[0]),
            ref_margin=float(vals[0] - vals[1]),
            native_rank_in_ref=int((target > target[sample]).sum()) + 1,
            relative_l2=ref.rel(actual, target),
            cosine=float(torch.nn.functional.cosine_similarity(actual, target, dim=0)),
            norm_l2=ref.rel(first["normalized"][i], norm[0].cpu()),
            head_l2=ref.rel(actual, head[0].cpu()),
            head_top1=int(head.argmax()),
            projection_l2=ref.rel(actual, isolated[0].cpu()),
        )
        print(case, row, flush=True)
        records.append(row)
        common = common and sample == int(ids[0])
    result = dict(depth=depth, prompt=text, rows=records)
    Path(f"gen-{case}.json").write_text(json.dumps(result, indent=2))
    save_file(
        dict(
            native=first["logits"],
            reference_free=expected["logits"],
            reference_same_prefix=torch.stack(matched_logits),
        ),
        f"logits-{case}.safetensors",
    )
    for row in records:
        assert row["projection_l2"] < 1e-4, row
        assert row["head_l2"] < 0.005, row
        assert row["norm_l2"] < 0.005, row
        assert row["head_top1"] == row["native"], row
    matches = sum(row["native"] == row["ref_same_prefix"] for row in records)
    print(f"{case}: same-prefix greedy {matches}/{len(records)}", flush=True)


if __name__ == "__main__":
    if ref.args.action == "emit":
        emit()
    else:
        model = Reference()
        for i in range(len(cases)):
            reference_case(model, i)
            compare(model, i)
