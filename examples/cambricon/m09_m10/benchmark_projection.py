"""Compare default and split INT8 output projections on one MLU device."""

import argparse
import importlib
import json
from pathlib import Path
from statistics import mean

from operators import Int8OutputProjection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument(
        "--output-features", type=int, choices=(4096, 8192), default=8192
    )
    parser.add_argument("--ops-module", default="torch_mlu_ops")
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--fixture-model")
    parser.add_argument("--groups", type=int, default=30)
    parser.add_argument("--calls", type=int, default=16)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.groups < 1 or args.calls < 1:
        parser.error("The group and call counts must be positive.")

    import torch

    importlib.import_module("torch_mlu")
    ops = importlib.import_module(args.ops_module)
    torch.mlu.set_device(0)
    projection = Int8OutputProjection(ops, args.library)
    stream = torch.mlu.Stream()
    stream.wait_stream(torch.mlu.current_stream())
    with torch.inference_mode(), torch.mlu.stream(stream):
        if args.fixture:
            fixture = torch.load(args.fixture, map_location="cpu", weights_only=True)
            if args.fixture_model:
                candidates = fixture[args.fixture_model].values()
                fixture = next(
                    item
                    for item in candidates
                    if tuple(item["x"].shape) == (32, 1024)
                    and tuple(item["qw"].shape) == (args.output_features, 1024)
                )
            x = fixture["x"].to(device="mlu", dtype=torch.bfloat16).contiguous()
            smooth = fixture["sm"].to(device="mlu", dtype=torch.float32).contiguous()
            weight = fixture["qw"].to(device="mlu", dtype=torch.int8).contiguous()
            scale = fixture["pcs"].to(device="mlu", dtype=torch.float32).contiguous()
        else:
            torch.manual_seed(0)
            x = torch.randn(32, 1024, device="mlu", dtype=torch.bfloat16)
            smooth = torch.ones(1024, device="mlu", dtype=torch.float32)
            weight = torch.randint(
                -32, 32, (args.output_features, 1024), device="mlu", dtype=torch.int8
            )
            scale = torch.full(
                (args.output_features,), 0.01, device="mlu", dtype=torch.float32
            )
        if not projection.eligible(x, smooth, weight, scale):
            parser.error("This benchmark requires the supported MLU580-X4 B32 layout.")

        def default():
            q, token_scale = ops.scaled_quantize(
                x, smooth, quant_type=torch.int8, scale_type=torch.float32
            )
            return ops.scaled_matmul(
                q,
                weight,
                token_scale,
                scale,
                x.dtype,
                None,
                None,
                "none",
                8,
                1.0,
                1.0,
                False,
            )

        def split():
            return projection(x, smooth, weight, scale)

        original = x.clone()
        original_smooth = smooth.clone()
        patterns = {
            "original": original,
            "negated": -original.flip([0]),
            "zero": torch.zeros_like(x),
            "alternating": (
                torch.arange(x.numel(), device=x.device).reshape_as(x) % 7 - 3
            ).to(x.dtype),
        }

        def check(actual, expected):
            if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
                raise AssertionError("The projection produced nonfinite values.")
            if not torch.equal(
                actual.contiguous().view(torch.int16),
                expected.contiguous().view(torch.int16),
            ):
                raise AssertionError("The projection outputs differ bitwise.")

        for pattern in patterns.values():
            x.copy_(pattern)
            check(split(), default())
        x.copy_(original)
        graphs = {}
        for name, operation in (("default", default), ("split", split)):
            for _ in range(4):
                operation()
            stream.synchronize()
            graph = torch.mlu.MLUGraph()
            with torch.mlu.graph(graph, stream=stream):
                for _ in range(args.calls):
                    output = operation()
            for pattern in patterns.values():
                x.copy_(pattern)
                graph.replay()
                check(output, default())
            smooth.copy_(original_smooth.roll(1) * -0.75)
            graph.replay()
            check(output, default())
            x.copy_(original)
            smooth.copy_(original_smooth)
            graphs[name] = graph

        samples = {name: [] for name in graphs}
        for group in range(args.groups):
            order = list(graphs) if group % 2 == 0 else list(reversed(graphs))
            for name in order:
                begin, end = (torch.mlu.Event(enable_timing=True) for _ in range(2))
                begin.record(stream)
                graphs[name].replay()
                end.record(stream)
                end.synchronize()
                samples[name].append(float(begin.hardware_time(end)) / args.calls)
        means = {name: mean(values) for name, values in samples.items()}
        report = {
            "scope": "operator_projection_not_end_to_end",
            "input_source": "fixture" if args.fixture else "synthetic",
            "shape": list(x.shape),
            "weight_shape": list(weight.shape),
            "device": torch.mlu.get_device_name(),
            "bitwise_eager_and_graph": True,
            "changed_smooth_graph_check": True,
            "mean_us": means,
            "latency_reduction_pct": 100 * (1 - means["split"] / means["default"]),
            "samples_us": samples,
        }
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
