"""Optional PyTorch/MLU helpers extracted from the Cambricon review experiments.

These helpers are not registered with the native InfiniLM runtime. Frozen model
weights must not be updated in place after a helper has prepared their layout.
"""

import ctypes
import hashlib
from pathlib import Path


class TransposedDecodeLinear:
    """Cache a contiguous transposed weight for BF16/FP16 decode."""

    def __init__(self, weight, bias=None):
        import torch

        if weight.ndim != 2:
            raise ValueError("The linear weight must have two dimensions.")
        self.weight = weight
        self.bias = bias
        self.transposed = None
        if bias is None and weight.dtype in (torch.bfloat16, torch.float16):
            self.transposed = weight.transpose(0, 1).contiguous()

    def __call__(self, x, *, decode):
        import torch
        import torch.nn.functional as functional

        if (
            decode
            and self.transposed is not None
            and x.ndim == 2
            and x.is_contiguous()
            and x.dtype == self.weight.dtype
            and x.device == self.weight.device
        ):
            return torch.mm(x, self.transposed)
        return functional.linear(x, self.weight, self.bias)


class Int8OutputProjection:
    """Dispatch B32 K1024 quantization to the measured MLU580 mode.

    The injected operator provider must expose the SDK-compatible
    `scaled_quantize` and `scaled_matmul` call signatures. Other layouts use
    that provider's default path. Warm up before capturing an MLU graph.
    """

    def __init__(self, ops, library, *, expected_sha256=None):
        self.ops = ops
        self.library_path = Path(library)
        self.expected_sha256 = expected_sha256
        self.library = None
        self.quantize = None

    @staticmethod
    def eligible(x, smooth, weight, weight_scale):
        import torch

        return (
            x.device.type == "mlu"
            and torch.mlu.get_device_name(x.device) == "MLU580-X4"
            and tuple(x.shape) == (32, 1024)
            and tuple(weight.shape) in ((4096, 1024), (8192, 1024))
            and tuple(smooth.shape) == (1024,)
            and tuple(weight_scale.shape) == (weight.shape[0],)
            and x.dtype == torch.bfloat16
            and weight.dtype == torch.int8
            and smooth.dtype == torch.float32
            and weight_scale.dtype == torch.float32
            and all(
                tensor.device == x.device and tensor.is_contiguous()
                for tensor in (x, smooth, weight, weight_scale)
            )
        )

    def _load(self):
        if self.expected_sha256 is not None:
            actual = hashlib.sha256(self.library_path.read_bytes()).hexdigest()
            if actual != self.expected_sha256:
                raise ValueError("The quantization library hash does not match.")
        self.library = ctypes.CDLL(str(self.library_path.resolve()))
        self.quantize = self.library.run_mtp613_scaled_quant_mode
        self.quantize.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3
        self.quantize.restype = ctypes.c_int

    def __call__(self, x, smooth, weight, weight_scale):
        import torch

        if self.eligible(x, smooth, weight, weight_scale):
            if self.quantize is None:
                if torch.mlu.is_current_stream_capturing():
                    raise RuntimeError("Warm up the projection before graph capture.")
                self._load()
            quantized = torch.empty_like(x, dtype=torch.int8)
            scale = torch.empty(x.shape[0], device=x.device, dtype=torch.float32)
            stream = torch.mlu.current_stream(x.device)
            status = self.quantize(
                stream.mlu_stream,
                x.data_ptr(),
                smooth.data_ptr(),
                quantized.data_ptr(),
                scale.data_ptr(),
                x.shape[0],
                x.shape[1],
                3,
            )
            if status:
                raise RuntimeError(f"The quantization kernel returned status {status}.")
        else:
            quantized, scale = self.ops.scaled_quantize(
                x, smooth, quant_type=torch.int8, scale_type=torch.float32
            )
        return self.ops.scaled_matmul(
            quantized,
            weight,
            scale,
            weight_scale,
            x.dtype,
            None,
            None,
            "none",
            8,
            1.0,
            1.0,
            False,
        )
