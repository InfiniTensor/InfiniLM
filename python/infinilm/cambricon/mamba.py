"""MLU590 static, rectangular BF16 batches for the state-spaces Mamba-1.4B checkpoint."""

import ctypes as ct
import json
from pathlib import Path

import torch
import torch_mlu  # noqa: F401
import torch_mlu_ops as tmo
from safetensors import safe_open
from torch.nn.functional import embedding, linear

from .recurrent import causal, scan


class MambaGraph:
    """Single-stream graph owner. Each call starts with independent empty state."""

    @torch.inference_mode()
    def __init__(self, model, kernels=None):
        path = Path(model)
        cfg = json.loads((path / "config.json").read_text())
        if [
            cfg[k]
            for k in (
                "model_type",
                "num_hidden_layers",
                "hidden_size",
                "intermediate_size",
                "state_size",
                "time_step_rank",
                "conv_kernel",
            )
        ] != ["mamba", 48, 2048, 4096, 16, 128, 4]:
            raise ValueError("Unsupported Mamba geometry")
        self.stream = torch.mlu.Stream()
        self.bang = kernels is not None
        if self.bang:
            self.conv = ct.CDLL(
                str(Path(kernels) / "libmamba.so")
            ).run_mamba_split2_conv1d_decode
            self.ssu = ct.CDLL(str(Path(kernels) / "libstate.so")).LaunchSsuVllmIndexed
            self.norm = ct.CDLL(str(Path(kernels) / "libmamba.so")).run_mamba_rms_norm
            p, i, j = ct.c_void_p, ct.c_int, ct.c_int64
            self.conv.argtypes = [p] * 6 + [i] * 6 + [p]
            self.ssu.argtypes = [
                p,
                p,
                j,
                p,
                j,
                p,
                j,
                p,
                p,
                j,
                p,
                j,
                p,
                i,
                p,
                j,
                p,
                i,
                p,
                j,
                p,
                j,
                i,
                p,
                j,
                i,
                i,
                i,
                i,
            ]
            self.norm.argtypes = [p, p, p, p, p, i, i, ct.c_float, i, p]
        self.w = {}
        index = json.loads((path / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        for file in sorted(set(index.values())):
            with safe_open(path / file, framework="pt", device="cpu") as f:
                for k in f.keys():
                    v = f.get_tensor(k)
                    if k.endswith(".A_log"):
                        v = -v.float().exp()
                    else:
                        v = v.bfloat16()
                        if k.endswith("dt_proj.bias"):
                            v = v.float()
                    self.w[k] = v.contiguous().to("mlu")
        self.emb = self.w["backbone.embeddings.weight"]
        self.layers = []
        for layer_idx in range(48):
            pref = f"backbone.layers.{layer_idx}."
            keys = ["norm.weight"] + [
                "mixer." + k
                for k in [
                    "in_proj.weight",
                    "conv1d.weight",
                    "conv1d.bias",
                    "x_proj.weight",
                    "dt_proj.weight",
                    "A_log",
                    "D",
                    "dt_proj.bias",
                    "out_proj.weight",
                ]
            ]
            row = [self.w[pref + k] for k in keys]
            if [tuple(v.shape) for v in row] != [
                (2048,),
                (8192, 2048),
                (4096, 1, 4),
                (4096,),
                (160, 4096),
                (4096, 128),
                (4096, 16),
                (4096,),
                (4096,),
                (2048, 4096),
            ]:
                raise ValueError("Unexpected layer weights")
            self.layers.append(row)
        torch.mlu.synchronize()
        self.batch = None
        self.ready = False

    def _step(self, decode):
        q = self.stream.mlu_stream
        b = self.batch
        h = embedding(self.token, self.emb)
        residual = None

        def norm(x, r, w):
            if not self.bang:
                y = tmo.fused_rms_norm(x, r, w, None, None, 1e-5, r is not None)
                return (y, x) if r is None else y
            y = torch.empty_like(x)
            s = torch.empty_like(x)
            if self.norm(
                x.data_ptr(),
                r.data_ptr() if r is not None else None,
                w.data_ptr(),
                y.data_ptr(),
                s.data_ptr(),
                b,
                2048,
                1e-5,
                1,
                q,
            ):
                raise RuntimeError("MLU norm launch failed")
            return y, x if r is None else s

        for layer_idx, (w, up, cw, cb, xw, tw, a, d, bias, down) in enumerate(
            self.layers
        ):
            x, residual = norm(h, residual, w)
            proj = linear(x, up)
            conv = torch.empty((b, 4096), dtype=h.dtype, device=h.device)
            if not self.bang:
                z = proj[:, 4096:]
                causal[(8, b)](proj, cw, cb, self.hist[layer_idx], conv, 512)
            else:
                z = torch.empty_like(conv)
                if self.conv(
                    proj.data_ptr(),
                    cw.data_ptr(),
                    cb.data_ptr(),
                    self.hist[layer_idx].data_ptr(),
                    conv.data_ptr(),
                    z.data_ptr(),
                    b,
                    8192,
                    0,
                    4096,
                    4096,
                    1,
                    q,
                ):
                    raise RuntimeError("MLU conv launch failed")
            dt, bv, cv = linear(conv, xw).split([128, 16, 16], dim=-1)
            delta = linear(dt, tw)
            y = torch.empty_like(conv)
            idx = self.slots.data_ptr()
            if not self.bang:
                scan[(16, b)](
                    conv, delta, bias, a, bv, cv, d, z, self.state[layer_idx], y, 256
                )
            elif self.ssu(
                q,
                self.state[layer_idx].data_ptr(),
                65536,
                conv.data_ptr(),
                4096,
                delta.data_ptr(),
                4096,
                a.data_ptr(),
                bv.data_ptr(),
                160,
                cv.data_ptr(),
                160,
                d.data_ptr(),
                0,
                z.data_ptr(),
                4096,
                bias.data_ptr(),
                1,
                idx,
                1,
                idx,
                1,
                -1,
                y.data_ptr(),
                4096,
                b,
                4096,
                16,
                1,
            ):
                raise RuntimeError("MLU recurrence launch failed")
            h = linear(y, down)
        if decode:
            h, _ = norm(h, residual, self.w["backbone.norm_f.weight"])
            self.token.copy_(linear(h, self.emb).argmax(-1))

    @torch.inference_mode()
    def prepare(self, b):
        if self.ready and self.batch == b:
            return
        self.ready = False
        if not 1 <= b <= 16:
            raise ValueError("Batch must be in [1,16]")
        self.stream.synchronize()
        self.graphs = []
        self.batch = b
        with torch.mlu.stream(self.stream):
            self.hist = torch.zeros(
                (48, b, 4096, 3), device="mlu", dtype=torch.bfloat16
            )
            self.state = torch.zeros(
                (48, b, 4096, 16), device="mlu", dtype=torch.bfloat16
            )
            self.slots = torch.arange(b, device="mlu", dtype=torch.int32)
            self.token = torch.zeros(b, device="mlu", dtype=torch.long)
            for decode in (False, True):
                self._step(decode)
                self.stream.synchronize()
                graph = torch.mlu.MLUGraph()
                with torch.mlu.graph(graph, stream=self.stream):
                    self._step(decode)
                self.graphs.append(graph)
        self.stream.synchronize()

        self.ready = True

    def generate(self, ids, n):
        """Return exactly n greedy output IDs per row. No prefix or EOS reuse."""
        return self._run(ids, n, None)

    def score_history(self, ids, history):
        """Diagnostic only. Predict each next token given the supplied past."""
        if len(history) != len(ids) or not history:
            raise ValueError("Expected one history per prompt")
        n = len(history[0])
        if n == 0 or any(
            len(row) != n or min(row) < 0 or max(row) >= len(self.emb)
            for row in history
        ):
            raise ValueError("Invalid continuation IDs")
        return self._run(ids, n, history)

    @torch.inference_mode()
    def _run(self, ids, n, history):
        self.prepare(len(ids))
        with torch.mlu.stream(self.stream):
            data = torch.tensor(ids, dtype=torch.long)
            if (
                data.ndim != 2
                or not data.size(1)
                or n < 1
                or data.min() < 0
                or data.max() >= len(self.emb)
            ):
                raise ValueError("Invalid prompt or length")
            seq = data.T.contiguous().to("mlu")
            outputs = torch.empty((n, self.batch), device="mlu", dtype=torch.long)
            self.state.zero_()
            self.hist.zero_()
            # Only the last prompt token needs an LM-head projection.
            for j in range(len(seq)):
                self.token.copy_(seq[j])
                if j < len(seq) - 1:
                    self.graphs[0].replay()
            previous = (
                None
                if history is None
                else torch.tensor(
                    history, device="mlu", dtype=torch.long
                ).T.contiguous()
            )
            for j in range(n):
                if previous is not None and j:
                    self.token.copy_(previous[j - 1])
                self.graphs[1].replay()
                outputs[j].copy_(self.token)
            return outputs.T.contiguous().cpu().tolist()
