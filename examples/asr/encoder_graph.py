"""Single-owner graph for the last feature shape, with no output reuse."""

import os

import torch


class EncoderGraph:
    def run_encoder(self, fn, x, *args):
        if os.getenv("ASR_ENC_GRAPH") != "1" or getattr(self, "reference", False):
            return fn(x, *args)
        key = (x.shape, x.dtype, x.device, args)
        if getattr(self, "key", None) != key:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                fn(x, *args)
            torch.cuda.current_stream().wait_stream(stream)
            static = torch.empty_like(x)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                result = fn(static, *args)
            self.key, self.graph, self.static, self.result = key, graph, static, result
        self.static.copy_(x)
        self.graph.replay()
        return self.result.clone()
