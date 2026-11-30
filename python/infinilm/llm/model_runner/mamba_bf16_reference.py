"""Single-rank Mamba v1 BF16 arithmetic with InfiniLM request-state ownership."""

from pathlib import Path

import torch
import torch.nn.functional as F

from ... import _core as infinicore
from ...infer_engine import read_hf_config, read_hf_generation_config
from ...modeling_utils import _load_pytorch_bin


def _rms_norm(x, weight, eps):
    dtype = x.dtype
    x = x.float()
    return weight * (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)).to(dtype)


class MambaBF16ReferenceEngine:
    """Use BF16 Torch operations at the rounding boundaries of Mamba v1."""

    model_type = "mamba"

    def __init__(self, config):
        self.hf_config = read_hf_config(config.model_path)
        h = self.hf_config
        if (
            h["model_type"] != "mamba"
            or config.dtype != "bfloat16"
            or config.device not in ("hygon", "cuda")
            or config.tensor_parallel_size != 1
            or config.pipeline_parallel_size != 1
            or config.moe_ep_size != 1
            or config.enable_graph
            or config.skip_load
            or config.draft_model_path
            or config.enable_deepseek_v4_mtp
            or config.enable_prefix_caching
            or (config.kv_transfer_config and config.kv_transfer_config.kv_connector)
            or not h.get("residual_in_fp32", True)
            or h.get("hidden_act", "silu") != "silu"
        ):
            raise ValueError(
                "Mamba BF16 reference requires a single-rank CUDA-compatible Mamba v1 "
                "checkpoint with FP32 residuals, Eager execution, local cache and no speculative decoding"
            )
        self.device = torch.device("cuda", 0)
        self.dtype = infinicore.bfloat16
        generation = read_hf_generation_config(config.model_path)
        self.eos_token_id = generation.get("eos_token_id", h.get("eos_token_id"))
        self.state_size = h.get("state_size", 16)
        self.conv_size = h.get("conv_kernel", 4)
        self.eps = h.get("layer_norm_epsilon", 1e-5)
        self.time_rank = h.get("time_step_rank", "auto")
        if self.time_rank == "auto":
            self.time_rank = (h["hidden_size"] + 15) // 16
        self.state_rows = (
            config.static_cache_capacity + 1 if config.cache_type == "static"
            else max(2, config.num_blocks // 4)
        )
        self.states = {}
        checkpoint = Path(config.model_path) / "pytorch_model.bin"
        raw = _load_pytorch_bin(str(checkpoint))
        embedding_key = (
            "backbone.embeddings.weight"
            if "backbone.embeddings.weight" in raw else "backbone.embedding.weight"
        )
        self.embedding = self._cast(raw[embedding_key])
        self.head = (
            self.embedding if h["tie_word_embeddings"] else self._cast(raw["lm_head.weight"])
        )
        self.final_norm = self._cast(raw["backbone.norm_f.weight"])
        self.layers = []
        for index in range(h["num_hidden_layers"]):
            prefix = f"backbone.layers.{index}."
            layer = {
                key.removeprefix(prefix): self._cast(value)
                for key, value in raw.items() if key.startswith(prefix)
            }
            # The checkpoint has already been rounded to BF16 before exponentiation.
            layer["A"] = -layer.pop("mixer.A_log").float().exp()
            self.layers.append(layer)

    def _cast(self, tensor):
        return tensor.to(device=self.device, dtype=torch.bfloat16)

    def _convolve(self, x, history, layer, prefill):
        weight = layer["mixer.conv1d.weight"]
        bias = layer.get("mixer.conv1d.bias")
        count = x.shape[-1]
        full = x if history is None else torch.cat((history, x), dim=-1)
        tail = F.pad(full, (max(0, self.conv_size - full.shape[-1]), 0))[..., -self.conv_size:].contiguous()
        if prefill:
            windows = F.pad(full.float(), (self.conv_size - 1, 0)).unfold(-1, self.conv_size, 1)
            result = (windows * weight.float().transpose(0, 1)[:, :, None, :]).sum(-1)
            if bias is not None:
                result = result + bias.float()[None, :, None]
            result = result[..., -count:].to(x.dtype)
        else:
            result = F.conv1d(full, weight, bias, groups=x.shape[1])[..., -count:]
        return F.silu(result), tail

    def _scan(self, x, gate, layer, state, prefill):
        params = F.linear(x.transpose(1, 2), layer["mixer.x_proj.weight"])
        dt, b, c = params.split((self.time_rank, self.state_size, self.state_size), dim=-1)
        dt = layer["mixer.dt_proj.weight"] @ dt.transpose(1, 2)
        dt = F.softplus(dt + layer["mixer.dt_proj.bias"][:, None])
        a, d = layer["A"], layer["mixer.D"]
        if state is None:
            state = a.new_zeros((1, *a.shape))
        if prefill:
            decay = torch.exp(a[None, :, None, :] * dt[..., None])
            update = ((dt[..., None] * b[:, None, :, :].float()) * x[..., None].float())
            outputs = []
            for step in range(x.shape[-1]):
                state = decay[:, :, step] * state + update[:, :, step]
                values = torch.matmul(state.to(c.dtype), c[:, step].unsqueeze(-1))
                outputs.append(values.squeeze(-1))
            out = torch.stack(outputs, dim=-1) + x * d.float()[None, :, None]
        else:
            dt = dt[..., 0].float()
            decay = torch.exp(dt[..., None] * a)
            update = (dt[..., None] * b[:, 0, None, :].float()) * x[..., 0, None].float()
            state = state * decay + update
            out = torch.matmul(state.to(c.dtype), c[:, 0].unsqueeze(-1)) + x * d[None, :, None]
        return out * F.silu(gate), state

    def _run_request(self, input_ids, old, prefill):
        hidden = F.embedding(input_ids, self.embedding)
        new = []
        for layer, (conv, state) in zip(self.layers, old, strict=True):
            residual = hidden.float()
            hidden = _rms_norm(hidden.to(torch.bfloat16), layer["norm.weight"], self.eps)
            projected = F.linear(
                hidden, layer["mixer.in_proj.weight"], layer.get("mixer.in_proj.bias")
            )
            x, gate = projected.transpose(1, 2).chunk(2, dim=1)
            x, conv = self._convolve(x, conv, layer, prefill)
            scanned, state = self._scan(x, gate, layer, state, prefill)
            update = F.linear(
                scanned.transpose(1, 2).to(torch.bfloat16),
                layer["mixer.out_proj.weight"], layer.get("mixer.out_proj.bias"),
            )
            hidden = residual + update
            new.append((conv, state))
        hidden = _rms_norm(hidden, self.final_norm, self.eps)
        logits = F.linear(hidden[:, -1:].to(torch.bfloat16), self.head).float()
        return logits[0, 0], new

    def _sample_greedy(self, logits):
        return infinicore.from_list(logits.argmax(dim=-1).tolist(), dtype=infinicore.int64)

    @torch.inference_mode()
    def forward(
        self, input_ids, *, input_offsets, mamba_init_state_indices, mamba_final_state_indices,
        is_prefill, sampling_rows, **_unused
    ):
        if any(temperature != 0 and top_p != 0 and top_k != 1 for temperature, top_p, top_k in sampling_rows):
            raise ValueError("Mamba BF16 reference supports greedy decoding only")
        offsets = input_offsets.to_numpy().tolist()
        initial = mamba_init_state_indices.to_numpy().tolist()
        final = mamba_final_state_indices.to_numpy().tolist()
        if (
            len(offsets) != len(initial) + 1 or len(initial) != len(final)
            or len(set(final)) != len(final)
            or any(slot <= 0 or slot >= self.state_rows for slot in final)
            or any(slot != 0 and slot not in self.states for slot in initial)
            or offsets[0] != 0 or offsets[-1] != input_ids.numel()
            or any(end <= start for start, end in zip(offsets, offsets[1:]))
            or (not is_prefill and any(end - start != 1 for start, end in zip(offsets, offsets[1:])))
        ):
            raise ValueError("Invalid Mamba BF16 request-state routing")
        tokens = torch.as_tensor(input_ids.to_numpy(), device=self.device).reshape(1, -1)
        empty = [(None, None)] * len(self.layers)
        results, updates = [], {}
        for start, end, source, destination in zip(offsets[:-1], offsets[1:], initial, final, strict=True):
            logits, state = self._run_request(tokens[:, start:end], self.states.get(source, empty), is_prefill)
            results.append(logits)
            updates[destination] = state
        sampled = self._sample_greedy(torch.stack(results))
        self.states.update(updates)
        return sampled
