"""Rank-local attention weights for DeepSeek-V4.1-Flash-1214."""

import json
from pathlib import Path

import torch
from safetensors import safe_open


class AttentionCheckpoint:
    """Slice the checkpoint before expanding 32x32 E4M3FN/UE8M0 blocks.

    The BF16 attention backend stores only this rank's output groups.
    The shared local KV and the entire indexer are replicated so each rank
    can select its own sparse rows without reducing the score matrix.
    """

    def __init__(self, root, tp_size, tp_rank, device):
        self.root = Path(root)
        self.device = device
        self.config = json.loads((self.root / "config.json").read_text())["text_config"]
        self.index = json.loads(
            (self.root / "model.safetensors.index.json").read_text()
        )["weight_map"]
        c = self.config
        if (
            not 0 <= tp_rank < tp_size
            or c["o_groups"] % tp_size
            or c["num_attention_heads"] % c["o_groups"]
        ):
            raise ValueError("TP must partition full attention output groups.")
        self.heads = c["num_attention_heads"] // tp_size
        self.groups = c["o_groups"] // tp_size
        self.rank = tp_rank
        self.tp = tp_size
        # Some Hygon PyTorch builds cannot cast the checkpoint's FP8 format.
        self.e4m3 = (
            torch.arange(256, dtype=torch.uint8)
            .view(torch.float8_e4m3fn)
            .float()
            .to(device)
        )

    def _slice(self, name, row=slice(None), col=slice(None)):
        with safe_open(self.root / self.index[name], framework="pt", device="cpu") as f:
            t = f.get_slice(name)
            return t[row] if len(t.get_shape()) == 1 else t[row, col]

    def _matrix(self, name, axis=None, length=None):
        data, scales = [slice(None)] * 2, [slice(None)] * 2
        if axis is not None:
            if length % 32:
                raise ValueError("TP shard splits an FP8 scale block.")
            lo = self.rank * length
            data[axis] = slice(lo, lo + length)
            scales[axis] = slice(lo // 32, (lo + length) // 32)
        x = self._slice(name + ".weight", *data)
        s = self._slice(name + ".scale", *scales)
        m, n = x.shape
        if (
            x.dtype != torch.float8_e4m3fn
            or s.element_size() != 1
            or (m, n) != (32 * s.shape[0], 32 * s.shape[1])
        ):
            raise ValueError(f"Invalid FP8 matrix or block scales for {name}.")
        values = self.e4m3[x.view(torch.uint8).to(self.device).long()]
        factors = torch.exp2(s.view(torch.uint8).to(self.device).float() - 127)
        values.view(m // 32, 32, n // 32, 32).mul_(factors[:, None, :, None])
        return values.bfloat16()

    def load(self, layer):
        c = self.config
        if not 0 <= layer < c["num_hidden_layers"]:
            raise ValueError("Expected a backbone layer.")
        prefix = f"layers.{layer}.attn."
        first = self.rank * self.heads
        out = self.groups * c["o_lora_rank"]

        def weight(name):
            return self._slice(prefix + name + ".weight").to(self.device)

        tensors = {
            "sink": self._slice(prefix + "attn_sink", slice(first, first + self.heads))
            .float()
            .to(self.device),
            "wq_a": self._matrix(prefix + "wq_a"),
            "q_norm": weight("q_norm"),
            "wq_b": self._matrix(prefix + "wq_b", 0, self.heads * c["head_dim"]),
            "wkv": self._matrix(prefix + "wkv"),
            "kv_norm": weight("kv_norm"),
            "wo_a": self._matrix(prefix + "wo_a", 0, out),
            "wo_b": self._matrix(prefix + "wo_b", 1, out),
        }
        if layer in c["index_source_layer_ids"]:
            tensors["index_q"] = self._matrix(prefix + "indexer.wq_b")
            tensors["index_weights"] = weight("indexer.weights_proj")
        if layer in c["kv_source_layer_ids"]:
            tensors.update(
                kw=weight("compressor.wkv"),
                norm=weight("compressor.norm"),
                iw=weight("indexer.wk"),
                knorm=weight("indexer.k_norm"),
            )
            if c["compress_ratios"][layer] == 2:
                tensors["gw"] = weight("compressor.wgate")
        return tensors

    def load_block(self, layer):
        """Load one text block. Expert shards follow the attention TP group."""
        c = self.config
        if layer in c["engram_layer_ids"]:
            raise NotImplementedError("Engram input injection is not wired yet")
        if c["n_routed_experts"] % self.tp or c["n_shared_experts"] != 1:
            raise ValueError(
                "Expected evenly sharded routed experts and one shared expert"
            )
        tensors = self.load(layer)
        prefix = f"layers.{layer}."
        for side in ("attn", "ffn"):
            key = side + "_norm"
            tensors[key] = self._slice(prefix + key + ".weight").to(self.device)
            for suffix in ("fn", "scale", "base"):
                name = f"hc_{side}_{suffix}"
                tensors[name] = self._slice(prefix + name).to(self.device)
        prefix += "ffn."
        for name in ("weight", "bias"):
            tensors["gate_" + name] = self._slice(prefix + "gate." + name).to(
                self.device, torch.float32
            )
        order = ("w1", "w3", "w2")
        if self.rank == 0:
            tensors["shared"] = torch.stack(
                [self._matrix(prefix + "shared_experts." + w).flatten() for w in order]
            )
        hidden, intermediate = c["hidden_size"], c["moe_intermediate_size"]
        local = c["n_routed_experts"] // self.tp
        # Preserve checkpoint nibbles and UE8M0 bytes. Group reads by file so
        # the safetensors header is parsed once, not once per expert matrix.
        files = {}
        for kind, block in (("weight", 2), ("scale", 32)):
            dst = torch.empty(
                (local, 3, hidden * intermediate // block),
                dtype=torch.uint8,
                device=self.device,
            )
            tensors["expert_" + kind] = dst
            for i in range(local):
                expert = self.rank * local + i
                for j, name in enumerate(order):
                    key = f"{prefix}experts.{expert}.{name}.{kind}"
                    rows, cols = (
                        (hidden, intermediate)
                        if name == "w2"
                        else (intermediate, hidden)
                    )
                    files.setdefault(self.index[key], []).append(
                        (key, dst[i, j], (rows, cols // block))
                    )
        for filename, entries in files.items():
            with safe_open(self.root / filename, framework="pt", device="cpu") as f:
                for key, target, shape in entries:
                    value = f.get_tensor(key)
                    if value.element_size() != 1 or value.shape != shape:
                        raise ValueError(f"Invalid MXFP4 matrix or scale layout: {key}")
                    target.copy_(value.view(torch.uint8).flatten())
        return tensors
