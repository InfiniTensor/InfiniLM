"""Single-owner graph for the last feature shape, with no output reuse."""

import os

import torch
from asr_device import ASCEND, backend


class EncoderGraph:
    def run_encoder(self, fn, x, *args):
        if os.getenv("ASR_ENC_GRAPH") != "1" or getattr(self, "reference", False):
            return fn(x, *args)
        key = (x.shape, x.dtype, x.device, args)
        if getattr(self, "key", None) != key:
            stream = backend.Stream()
            stream.wait_stream(backend.current_stream())
            with backend.stream(stream):
                fn(x, *args)
            backend.current_stream().wait_stream(stream)
            static = torch.empty_like(x)
            graph = backend.NPUGraph() if ASCEND else backend.CUDAGraph()
            with backend.graph(graph, stream=stream):
                result = fn(static, *args)
            self.key, self.graph, self.static, self.result = key, graph, static, result
        self.static.copy_(x)
        self.graph.replay()
        return self.result.clone()
