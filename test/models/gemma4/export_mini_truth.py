"""Standalone PyTorch reference & mini safetensors truth exporter for Gemma 4.

Produces deterministic mini checkpoints matching the exact key names, shapes,
and mathematical semantics of HuggingFace transformers (modeling_gemma4.py),
without requiring transformers >= 5.5 on the target C500 server.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from mini_configs import get_mini_configs
from safetensors.torch import save_file


def rms_norm(
    x: torch.Tensor, weight: torch.Tensor | None, eps: float = 1e-6
) -> torch.Tensor:
    xf = x.float()
    normed = xf * torch.pow(xf.pow(2).mean(-1, keepdim=True) + eps, -0.5)
    if weight is not None:
        normed = normed * weight.float()
    return normed.to(x.dtype)


def gelu_pytorch_tanh(x: torch.Tensor) -> torch.Tensor:
    return F.gelu(x, approximate="tanh")


def compute_rope_cos_sin(
    seq_len: int,
    head_dim: int,
    rope_params: dict,
    dtype: torch.dtype,
    offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    theta = float(rope_params["rope_theta"])
    rope_type = rope_params.get("rope_type", "default")
    if rope_type == "proportional":
        rotary_dim = int(
            head_dim * float(rope_params.get("partial_rotary_factor", 1.0))
        )
        rope_angles = rotary_dim // 2
        inv_freq_rot = 1.0 / (
            theta
            ** (torch.arange(0, 2 * rope_angles, 2, dtype=torch.float32) / head_dim)
        )
        pad_zeros = (head_dim // 2) - rope_angles
        inv_freq = torch.cat(
            [inv_freq_rot, torch.zeros(pad_zeros, dtype=torch.float32)], dim=0
        )
    else:
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )

    pos = torch.arange(offset, offset + seq_len, dtype=torch.float32)
    freqs = pos[:, None] * inv_freq[None, :]
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, S, H, D], cos/sin: [S, D]
    c = cos[None, :, None, :]
    s = sin[None, :, None, :]
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    rot = torch.cat([-x2, x1], dim=-1)
    return (x * c) + (rot * s)


def build_mini_weights(cfg: dict, seed: int = 42) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    dtype = torch.bfloat16
    tc = cfg["text_config"]
    vc = cfg["vision_config"]
    ac = cfg.get("audio_config")

    def rand(shape, std=0.02):
        return (torch.randn(shape, generator=g, dtype=torch.float32) * std).to(dtype)

    def ones(shape):
        return torch.ones(shape, dtype=dtype)

    weights: dict[str, torch.Tensor] = {}
    h = tc["hidden_size"]
    v = tc["vocab_size"]
    n_layers = tc["num_hidden_layers"]
    n_q = tc["num_attention_heads"]
    first_kv_shared = n_layers - tc.get("num_kv_shared_layers", 0)

    weights["model.language_model.embed_tokens.weight"] = rand((v, h), std=0.05)
    weights["model.language_model.norm.weight"] = ones((h,))

    ple_dim = tc.get("hidden_size_per_layer_input", 0) or 0
    if ple_dim > 0:
        weights["model.language_model.embed_tokens_per_layer.weight"] = rand(
            (v, n_layers * ple_dim), std=0.05
        )
        weights["model.language_model.per_layer_model_projection.weight"] = rand(
            (n_layers * ple_dim, h)
        )
        weights["model.language_model.per_layer_projection_norm.weight"] = ones(
            (ple_dim,)
        )

    for i in range(n_layers):
        p = f"model.language_model.layers.{i}"
        lt = tc["layer_types"][i]
        is_sliding = lt == "sliding_attention"
        dim = tc["head_dim"] if is_sliding else tc["global_head_dim"]
        kv_heads = (
            tc["num_key_value_heads"]
            if is_sliding
            else (tc.get("num_global_key_value_heads") or tc["num_key_value_heads"])
        )
        is_kv_shared = i >= first_kv_shared
        k_eq_v = bool(tc.get("attention_k_eq_v", False)) and not is_sliding

        weights[f"{p}.layer_scalar"] = ones((1,))
        weights[f"{p}.input_layernorm.weight"] = ones((h,))
        weights[f"{p}.post_attention_layernorm.weight"] = ones((h,))
        weights[f"{p}.pre_feedforward_layernorm.weight"] = ones((h,))
        weights[f"{p}.post_feedforward_layernorm.weight"] = ones((h,))

        weights[f"{p}.self_attn.q_proj.weight"] = rand((n_q * dim, h))
        weights[f"{p}.self_attn.q_norm.weight"] = ones((dim,))
        weights[f"{p}.self_attn.o_proj.weight"] = rand((h, n_q * dim))
        if not is_kv_shared:
            weights[f"{p}.self_attn.k_proj.weight"] = rand((kv_heads * dim, h))
            weights[f"{p}.self_attn.k_norm.weight"] = ones((dim,))
            if not k_eq_v:
                weights[f"{p}.self_attn.v_proj.weight"] = rand((kv_heads * dim, h))

        mid = tc["intermediate_size"]
        if tc.get("use_double_wide_mlp", False) and is_kv_shared:
            mid *= 2
        weights[f"{p}.mlp.gate_proj.weight"] = rand((mid, h))
        weights[f"{p}.mlp.up_proj.weight"] = rand((mid, h))
        weights[f"{p}.mlp.down_proj.weight"] = rand((h, mid))

        if ple_dim > 0:
            weights[f"{p}.per_layer_input_gate.weight"] = rand((ple_dim, h))
            weights[f"{p}.per_layer_projection.weight"] = rand((h, ple_dim))
            weights[f"{p}.post_per_layer_input_norm.weight"] = ones((h,))

        if tc.get("enable_moe_block", False):
            ne = tc["num_experts"]
            moe_mid = tc["moe_intermediate_size"]
            weights[f"{p}.router.proj.weight"] = rand((ne, h))
            weights[f"{p}.router.scale"] = ones((h,))
            weights[f"{p}.router.per_expert_scale"] = ones((ne,))
            weights[f"{p}.experts.gate_up_proj"] = rand((ne, 2 * moe_mid, h))
            weights[f"{p}.experts.down_proj"] = rand((ne, h, moe_mid))
            weights[f"{p}.pre_feedforward_layernorm_2.weight"] = ones((h,))
            weights[f"{p}.post_feedforward_layernorm_1.weight"] = ones((h,))
            weights[f"{p}.post_feedforward_layernorm_2.weight"] = ones((h,))

    # Vision weights (shape & key-contract coverage)
    vh = vc["hidden_size"]
    vmid = vc["intermediate_size"]
    vdim = vc["head_dim"]
    vnq = vc["num_attention_heads"]
    weights["model.embed_vision.embedding_projection.weight"] = rand((h, vh))
    weights["model.vision_tower.patch_embedder.input_proj.weight"] = rand(
        (vh, 3 * vc["patch_size"] ** 2)
    )
    weights["model.vision_tower.patch_embedder.position_embedding_table"] = rand(
        (2, vc["position_embedding_size"], vh)
    )
    if vc.get("standardize", False):
        weights["model.vision_tower.std_bias"] = torch.zeros((vh,), dtype=dtype)
        weights["model.vision_tower.std_scale"] = ones((vh,))
    for i in range(vc["num_hidden_layers"]):
        vp = f"model.vision_tower.encoder.layers.{i}"
        for ln in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            weights[f"{vp}.{ln}.weight"] = ones((vh,))
        weights[f"{vp}.self_attn.q_norm.weight"] = ones((vdim,))
        weights[f"{vp}.self_attn.k_norm.weight"] = ones((vdim,))
        proj_specs = {
            "self_attn.q_proj": (vnq * vdim, vh),
            "self_attn.k_proj": (vnq * vdim, vh),
            "self_attn.v_proj": (vnq * vdim, vh),
            "self_attn.o_proj": (vh, vnq * vdim),
            "mlp.gate_proj": (vmid, vh),
            "mlp.up_proj": (vmid, vh),
            "mlp.down_proj": (vh, vmid),
        }
        for name, shape in proj_specs.items():
            weights[f"{vp}.{name}.linear.weight"] = rand(shape)
            if vc.get("use_clipped_linears", False):
                for sfx, val in (
                    ("input_min", -6.0),
                    ("input_max", 6.0),
                    ("output_min", -6.0),
                    ("output_max", 6.0),
                ):
                    weights[f"{vp}.{name}.{sfx}"] = torch.tensor(val, dtype=dtype)

    # Audio weights (when audio_config present)
    if ac is not None:
        ah = ac["hidden_size"]
        ap = ac["output_proj_dims"]
        c0, c1 = ac["subsampling_conv_channels"]
        weights["model.embed_audio.embedding_projection.weight"] = rand((h, ap))
        weights["model.audio_tower.subsample_conv_projection.layer0.conv.weight"] = (
            rand((c0, 1, 3, 3))
        )
        weights["model.audio_tower.subsample_conv_projection.layer0.norm.weight"] = (
            ones((c0,))
        )
        weights["model.audio_tower.subsample_conv_projection.layer1.conv.weight"] = (
            rand((c1, c0, 3, 3))
        )
        weights["model.audio_tower.subsample_conv_projection.layer1.norm.weight"] = (
            ones((c1,))
        )
        weights[
            "model.audio_tower.subsample_conv_projection.input_proj_linear.weight"
        ] = rand((ah, ah))
        weights["model.audio_tower.output_proj.weight"] = rand((ap, ah))
        weights["model.audio_tower.output_proj.bias"] = torch.zeros((ap,), dtype=dtype)
        for i in range(ac["num_hidden_layers"]):
            apfx = f"model.audio_tower.layers.{i}"
            for ffn in ("feed_forward1", "feed_forward2"):
                weights[f"{apfx}.{ffn}.pre_layer_norm.weight"] = ones((ah,))
                weights[f"{apfx}.{ffn}.post_layer_norm.weight"] = ones((ah,))
                for sub, sh in (
                    ("ffw_layer_1", (4 * ah, ah)),
                    ("ffw_layer_2", (ah, 4 * ah)),
                ):
                    weights[f"{apfx}.{ffn}.{sub}.linear.weight"] = rand(sh)
                    for sfx, val in (
                        ("input_min", -6.0),
                        ("input_max", 6.0),
                        ("output_min", -6.0),
                        ("output_max", 6.0),
                    ):
                        weights[f"{apfx}.{ffn}.{sub}.{sfx}"] = torch.tensor(
                            val, dtype=dtype
                        )
            weights[f"{apfx}.lconv1d.pre_layer_norm.weight"] = ones((ah,))
            weights[f"{apfx}.lconv1d.conv_norm.weight"] = ones((ah,))
            weights[f"{apfx}.lconv1d.depthwise_conv1d.weight"] = rand(
                (ah, 1, ac["conv_kernel_size"])
            )
            for sub, sh in (("linear_start", (2 * ah, ah)), ("linear_end", (ah, ah))):
                weights[f"{apfx}.lconv1d.{sub}.linear.weight"] = rand(sh)
                for sfx, val in (
                    ("input_min", -6.0),
                    ("input_max", 6.0),
                    ("output_min", -6.0),
                    ("output_max", 6.0),
                ):
                    weights[f"{apfx}.lconv1d.{sub}.{sfx}"] = torch.tensor(
                        val, dtype=dtype
                    )
            for ln in ("norm_pre_attn", "norm_post_attn", "norm_out"):
                weights[f"{apfx}.{ln}.weight"] = ones((ah,))
            for sub in ("q_proj", "k_proj", "v_proj", "post"):
                weights[f"{apfx}.self_attn.{sub}.linear.weight"] = rand((ah, ah))
                for sfx, val in (
                    ("input_min", -6.0),
                    ("input_max", 6.0),
                    ("output_min", -6.0),
                    ("output_max", 6.0),
                ):
                    weights[f"{apfx}.self_attn.{sub}.{sfx}"] = torch.tensor(
                        val, dtype=dtype
                    )
            weights[f"{apfx}.self_attn.relative_k_proj.weight"] = rand((ah, ah))
            weights[f"{apfx}.self_attn.per_dim_scale"] = ones(
                (ah // ac["num_attention_heads"],)
            )

    return weights


@torch.no_grad()
def forward_text_reference(
    cfg: dict,
    weights: dict[str, torch.Tensor],
    input_ids: torch.LongTensor,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    tc = cfg["text_config"]
    eps = float(tc["rms_norm_eps"])
    h = tc["hidden_size"]
    n_layers = tc["num_hidden_layers"]
    n_q = tc["num_attention_heads"]
    first_kv_shared = n_layers - tc.get("num_kv_shared_layers", 0)
    ple_dim = tc.get("hidden_size_per_layer_input", 0) or 0
    bsz, seq_len = input_ids.shape

    embed_w = weights["model.language_model.embed_tokens.weight"]
    hidden_states = F.embedding(input_ids, embed_w) * torch.tensor(
        h**0.5, dtype=embed_w.dtype
    )

    per_layer_inputs = None
    if ple_dim > 0:
        ple_tok = F.embedding(
            input_ids, weights["model.language_model.embed_tokens_per_layer.weight"]
        )
        ple_tok = ple_tok * torch.tensor(ple_dim**0.5, dtype=embed_w.dtype)
        ple_tok = ple_tok.view(bsz, seq_len, n_layers, ple_dim)
        proj = F.linear(
            hidden_states,
            weights["model.language_model.per_layer_model_projection.weight"],
        )
        proj = proj * torch.tensor(h**-0.5, dtype=embed_w.dtype)
        proj = proj.view(bsz, seq_len, n_layers, ple_dim)
        proj = rms_norm(
            proj, weights["model.language_model.per_layer_projection_norm.weight"], eps
        )
        per_layer_inputs = (proj + ple_tok) * torch.tensor(
            2.0**-0.5, dtype=embed_w.dtype
        )

    rope_cache = {}
    for lt in set(tc["layer_types"]):
        dim = tc["head_dim"] if lt == "sliding_attention" else tc["global_head_dim"]
        rope_cache[lt] = compute_rope_cos_sin(
            seq_len, dim, tc["rope_parameters"][lt], embed_w.dtype
        )

    shared_kv: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    layer_outputs: list[torch.Tensor] = []

    for i in range(n_layers):
        p = f"model.language_model.layers.{i}"
        lt = tc["layer_types"][i]
        is_sliding = lt == "sliding_attention"
        dim = tc["head_dim"] if is_sliding else tc["global_head_dim"]
        kv_heads = (
            tc["num_key_value_heads"]
            if is_sliding
            else (tc.get("num_global_key_value_heads") or tc["num_key_value_heads"])
        )
        is_kv_shared = i >= first_kv_shared
        cos, sin = rope_cache[lt]

        residual = hidden_states
        x = rms_norm(hidden_states, weights[f"{p}.input_layernorm.weight"], eps)

        q = F.linear(x, weights[f"{p}.self_attn.q_proj.weight"]).view(
            bsz, seq_len, n_q, dim
        )
        q = rms_norm(q, weights[f"{p}.self_attn.q_norm.weight"], eps)
        q = apply_rope(q, cos, sin).transpose(1, 2)  # [B, Hq, S, D]

        if is_kv_shared:
            k, v = shared_kv[lt]
        else:
            k = F.linear(x, weights[f"{p}.self_attn.k_proj.weight"]).view(
                bsz, seq_len, kv_heads, dim
            )
            v_key = f"{p}.self_attn.v_proj.weight"
            v = (
                F.linear(x, weights[v_key]).view(bsz, seq_len, kv_heads, dim)
                if v_key in weights
                else k
            )
            k = rms_norm(k, weights[f"{p}.self_attn.k_norm.weight"], eps)
            k = apply_rope(k, cos, sin).transpose(1, 2)
            v = rms_norm(v, None, eps).transpose(1, 2)
            shared_kv[lt] = (k, v)

        rep = n_q // kv_heads
        k_exp = k.repeat_interleave(rep, dim=1)
        v_exp = v.repeat_interleave(rep, dim=1)

        # Causal + optional sliding window mask, scaling=1.0
        scores = torch.matmul(q.float(), k_exp.float().transpose(-2, -1))
        idx = torch.arange(seq_len)
        causal = idx[:, None] >= idx[None, :]
        if is_sliding:
            w = tc["sliding_window"]
            causal = causal & ((idx[:, None] - idx[None, :]) < w)
        scores = scores.masked_fill(~causal[None, None, :, :], float("-inf"))
        attn_probs = F.softmax(scores, dim=-1).to(q.dtype)
        attn_out = (
            torch.matmul(attn_probs, v_exp)
            .transpose(1, 2)
            .contiguous()
            .view(bsz, seq_len, n_q * dim)
        )
        attn_out = F.linear(attn_out, weights[f"{p}.self_attn.o_proj.weight"])
        attn_out = rms_norm(
            attn_out, weights[f"{p}.post_attention_layernorm.weight"], eps
        )
        hidden_states = residual + attn_out

        residual = hidden_states
        x_ff = rms_norm(
            hidden_states, weights[f"{p}.pre_feedforward_layernorm.weight"], eps
        )
        gate = F.linear(x_ff, weights[f"{p}.mlp.gate_proj.weight"])
        up = F.linear(x_ff, weights[f"{p}.mlp.up_proj.weight"])
        mlp_out = F.linear(
            gelu_pytorch_tanh(gate) * up, weights[f"{p}.mlp.down_proj.weight"]
        )

        if tc.get("enable_moe_block", False):
            h1 = rms_norm(
                mlp_out, weights[f"{p}.post_feedforward_layernorm_1.weight"], eps
            )
            flat = residual.reshape(-1, h)
            r_in = rms_norm(flat, None, eps) * weights[f"{p}.router.scale"] * (h**-0.5)
            r_logits = F.linear(r_in, weights[f"{p}.router.proj.weight"])
            r_probs = F.softmax(r_logits.float(), dim=-1)
            topk_w, topk_idx = torch.topk(r_probs, k=tc["top_k_experts"], dim=-1)
            topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True)) * weights[
                f"{p}.router.per_expert_scale"
            ][topk_idx].float()

            e_in = rms_norm(
                flat, weights[f"{p}.pre_feedforward_layernorm_2.weight"], eps
            )
            e_out = torch.zeros_like(e_in)
            gate_up_all = weights[f"{p}.experts.gate_up_proj"]
            down_all = weights[f"{p}.experts.down_proj"]
            for tok in range(flat.shape[0]):
                for slot in range(tc["top_k_experts"]):
                    eid = int(topk_idx[tok, slot].item())
                    eg, eu = F.linear(e_in[tok : tok + 1], gate_up_all[eid]).chunk(
                        2, dim=-1
                    )
                    ed = F.linear(gelu_pytorch_tanh(eg) * eu, down_all[eid])
                    e_out[tok] += (ed[0].float() * topk_w[tok, slot]).to(e_out.dtype)
            h2 = rms_norm(
                e_out.reshape(residual.shape),
                weights[f"{p}.post_feedforward_layernorm_2.weight"],
                eps,
            )
            ff_out = h1 + h2
        else:
            ff_out = mlp_out

        ff_out = rms_norm(
            ff_out, weights[f"{p}.post_feedforward_layernorm.weight"], eps
        )
        hidden_states = residual + ff_out

        if ple_dim > 0 and per_layer_inputs is not None:
            residual = hidden_states
            g_ple = gelu_pytorch_tanh(
                F.linear(hidden_states, weights[f"{p}.per_layer_input_gate.weight"])
            )
            g_ple = g_ple * per_layer_inputs[:, :, i, :]
            p_ple = F.linear(g_ple, weights[f"{p}.per_layer_projection.weight"])
            p_ple = rms_norm(
                p_ple, weights[f"{p}.post_per_layer_input_norm.weight"], eps
            )
            hidden_states = residual + p_ple

        hidden_states = hidden_states * weights[f"{p}.layer_scalar"]
        layer_outputs.append(hidden_states.clone())

    normed = rms_norm(hidden_states, weights["model.language_model.norm.weight"], eps)
    logits = F.linear(normed, embed_w)
    cap = float(tc.get("final_logit_softcapping", 0.0) or 0.0)
    if cap > 0.0:
        logits = (torch.tanh(logits.float() / cap) * cap).to(logits.dtype)
    return layer_outputs, logits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("/data/gemma4_mini_truth"))
    args = parser.parse_args()

    configs = get_mini_configs()
    input_ids = torch.tensor([[2, 10, 25, 42, 7, 99, 13, 5]], dtype=torch.long)

    for name, cfg in configs.items():
        mdir = args.out_dir / name
        mdir.mkdir(parents=True, exist_ok=True)
        with (mdir / "config.json").open("w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
        weights = build_mini_weights(cfg)
        save_file(weights, str(mdir / "model.safetensors"))
        layer_outs, logits = forward_text_reference(cfg, weights, input_ids)
        torch.save(
            {
                "input_ids": input_ids,
                "layer_outputs": layer_outs,
                "logits": logits,
                "greedy_next_token": int(logits[0, -1].argmax().item()),
            },
            mdir / "reference_truth.pt",
        )
        print(
            f"[OK] {name:8s}: tensors={len(weights):3d}, logits={tuple(logits.shape)}, "
            f"greedy_next_token={int(logits[0, -1].argmax().item())}"
        )


if __name__ == "__main__":
    main()
