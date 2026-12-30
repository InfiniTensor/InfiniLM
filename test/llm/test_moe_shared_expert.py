"""Numerical MoE regression on two NVIDIA GPUs using a Qwen3-Next tokenizer."""

import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from infinilm import _core
from infinilm.infer_engine import InferEngine
from infinilm.llm.llm import LLM
from infinilm.llm.sampling_params import SamplingParams
from safetensors.torch import save_file


def _checkpoint(path, source, shared_width, overrides):
    # Zero attention and an identity LM head expose the normalized MoE residual.
    config = json.loads((source / "config.json").read_text())
    config.update(
        num_hidden_layers=1,
        layer_types=["full_attention"],
        full_attention_interval=1,
        num_experts=8,
        num_experts_per_tok=2,
        hidden_size=512,
        vocab_size=512,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=shared_width,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,
        eos_token_id=511,
        bos_token_id=510,
        norm_topk_prob=True,
    )
    config.update(overrides)
    for name in ("tokenizer.json", "tokenizer_config.json", "merges.txt", "vocab.json"):
        if (source / name).exists():
            (path / name).symlink_to(source / name)
    # Hadamard rows give X @ X.T = 512 I. Set the router weight to
    # scores.T @ X / 512 so every expert is selected and top-k has no ties.
    x = torch.ones(1, 1)
    while len(x) < 512:
        x = torch.cat((torch.cat((x, x), 1), torch.cat((x, -x), 1)))
    weights = {
        "model.embed_tokens.weight": x,
        "lm_head.weight": torch.eye(512),
        "model.norm.weight": torch.zeros(512),
    }
    layer = "model.layers.0."
    for name in ("input_layernorm", "post_attention_layernorm"):
        weights[layer + name + ".weight"] = torch.zeros(512)
    for name, width in (("q", 1024), ("k", 256), ("v", 256), ("o", 512)):
        weights[layer + "self_attn." + name + "_proj.weight"] = torch.zeros(width, 512)
    for name in ("q", "k"):
        weights[layer + "self_attn." + name + "_norm.weight"] = torch.zeros(128)
    x = x[:17]
    scores = torch.stack([torch.arange(8).roll(i) for i in range(17)]).float() / 2
    gate = torch.arange(-8, 9).float().view(-1, 1) / 4
    mlp = layer + "mlp."
    weights[mlp + "gate.weight"] = scores.T @ x / 512
    weights[mlp + "shared_expert_gate.weight"] = gate.T @ x / 512
    # Reference uses FP32 math on the same BF16 weights as the checkpoint.
    generator = torch.Generator().manual_seed(688)
    top, ids = scores.topk(2)
    routing = torch.zeros_like(scores).scatter_(1, ids, top.softmax(-1))
    routing = torch.cat((routing, gate.sigmoid()), 1)
    residual = x.clone()

    def projection(prefix, name):
        width = shared_width if prefix.endswith("shared_expert") else 512
        shape = (512, width) if name == "down" else (width, 512)
        w = (torch.randn(*shape, generator=generator) / shape[1] ** 0.5).bfloat16()
        weights[f"{prefix}.{name}_proj.weight"] = w
        return w.float().T

    for i in range(9):
        prefix = mlp + ("shared_expert" if i == 8 else f"experts.{i}")
        h = F.silu(x @ projection(prefix, "gate")) * (x @ projection(prefix, "up"))
        residual += routing[:, i : i + 1] * (h @ projection(prefix, "down"))
    save_file({k: v.bfloat16() for k, v in weights.items()}, path / "model.safetensors")
    (path / "config.json").write_text(json.dumps(config))
    return F.rms_norm(residual, (512,), eps=config["rms_norm_eps"])


def _run(path, transpose):
    llm = LLM(
        model_path=str(path),
        device="cuda",
        tensor_parallel_size=2,
        moe_ep_backend="disabled",
        moe_ep_size=1,
        cache_type="paged",
        max_batch_size=17,
        num_blocks=128,
        block_size=256,
        enable_graph=False,
        enable_prefix_caching=False,
        pre_transpose=transpose,
        attn_backend="flash-attn",
    )
    # Inspect all logits before sampling; one request per row fixes the MoE token count.
    native = InferEngine.__bases__[0]
    forward = native.forward
    logits = []

    def capture(model, inputs):
        result = forward(model, inputs)
        data = llm.engine._logits_to_numpy(_core.Tensor(result.logits))
        logits.append(torch.from_numpy(data.copy()).float().reshape(-1, 512))
        return result

    try:
        with (
            patch.object(native, "forward", capture),
            patch.object(llm.engine, "tokenize", side_effect=lambda s: [int(s)]),
        ):
            for n in (1, 16, 17):
                llm.generate(
                    prompts=list(map(str, range(n))),
                    sampling_params=SamplingParams(max_tokens=1, temperature=0),
                    use_tqdm=False,
                )
        assert [len(z) for z in logits] == [1, 16, 17]
        return logits
    finally:
        llm.close()


# A different shared width requires a separate shared MLP.
@pytest.mark.parametrize(
    "shared_width,overrides",
    [
        pytest.param(512, {}, id="fused"),
        pytest.param(768, {}, id="separate"),
        pytest.param(
            512, {"fuse_shared_expert_into_routed": False}, id="disable-shared"
        ),
        pytest.param(512, {"moe_fused_decode": False}, id="disable-decode"),
    ],
)
@pytest.mark.parametrize("transpose", [False, True])
def test_moe_shared_expert(tmp_path, shared_width, overrides, transpose):
    source = os.getenv("INFINILM_QWEN3_NEXT_MODEL")
    if not source:
        pytest.skip("Set INFINILM_QWEN3_NEXT_MODEL to a Qwen3-Next checkpoint.")
    reference = _checkpoint(tmp_path, Path(source), shared_width, overrides)
    # Dense decode accepts up to 16 rows; 17 must take the grouped path.
    for actual in _run(tmp_path, transpose):
        expected = reference[: len(actual)]
        # Allow BF16 rounding in the projections, TP reduction and final norm.
        torch.testing.assert_close(actual, expected, atol=0.025, rtol=0.005)
        assert F.cosine_similarity(actual, expected).min().item() > 0.9999
