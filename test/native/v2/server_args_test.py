import json
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fastapi.testclient import TestClient
from infinilm.v2.server import inference_server
from infinilm.v2.server.inference_server import NativeServer, parse_args


class ServerArgsTest(unittest.TestCase):
    def test_deepseek_capacity(self):
        with TemporaryDirectory() as model:
            cfg = {
                "model_type": "deepseek_v41",
                "text_config": {"max_position_embeddings": 1048576},
            }
            (Path(model) / "config.json").write_text(json.dumps(cfg))
            flags = ["--model", model, "--device", "hygon", "--tp", "8"]
            args = parse_args(flags)
            self.assertEqual(args.context_length, 1048576)
            self.assertFalse(args.explicit_context or args.explicit_kv)
            self.assertEqual(args.max_batch_size, 32)
            self.assertEqual(args.engram_config, {"placement": "cpu"})
            self.assertEqual(
                (args.chunked_prefill_size, args.max_num_batched_tokens), (512, 512)
            )
            args = parse_args(
                flags + "--max-total-tokens 1048576 --max-running-requests 12".split()
            )
            self.assertEqual(
                (args.context_length, args.num_blocks, args.max_batch_size),
                (1048576, 16384, 12),
            )
            self.assertTrue(args.explicit_kv)
            args = parse_args(
                flags
                + "--context-length 4096 --num-blocks 128 --chunked-prefill-size 128".split()
            )
            self.assertEqual(
                (args.context_length, args.num_blocks, args.chunked_prefill_size),
                (4096, 128, 128),
            )
            self.assertEqual(args.model_config["text_config"], cfg["text_config"])
            for extra in [
                "--context-length 0",
                "--context-length 1025 --max-total-tokens 1025",
                "--context-length 1048577 --max-total-tokens 2097152",
            ]:
                with (
                    self.subTest(extra=extra),
                    redirect_stderr(StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    parse_args(flags + extra.split())

    def test_deepseek_reduced(self):
        with TemporaryDirectory() as model:
            flags = [
                "--model",
                model,
                "--device",
                "hygon",
                "--deepseek-num-layers",
                "5",
            ]
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse_args(flags)
            (Path(model) / "config.json").write_text('{"model_type":"deepseek_v41"}')
            args = parse_args(flags)
            self.assertEqual(args.deepseek_num_layers, 5)
            self.assertEqual(args.attn, "default")
            self.assertFalse(args.enable_graph)
            self.assertEqual(
                parse_args(flags + ["--attn", "flash-attn"]).attn, "flash-attn"
            )

    def test_engram_config(self):
        with TemporaryDirectory() as model:
            flags = ["--model", model, "--device", "hygon", "--engram-config"]
            host = '{"placement":"cpu"}'
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse_args(flags + [host])
            (Path(model) / "config.json").write_text('{"model_type":"deepseek_v41"}')
            args = parse_args(flags + [host])
            self.assertIsNone(args.deepseek_num_layers)
            self.assertEqual(args.engram_config, {"placement": "cpu"})
            for invalid in [
                "[]",
                '{"placement":"disk"}',
                '{"replication":"per_node"}',
                '{"lookup":"peer_read"}',
            ]:
                with (
                    self.subTest(value=invalid),
                    redirect_stderr(StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    parse_args(flags + [invalid])

    def test_serving_policy(self):
        config = {
            "model_type": "qwen3_moe",
            "num_hidden_layers": 94,
            "hidden_size": 4096,
            "moe_intermediate_size": 1536,
            "num_experts": 128,
            "num_experts_per_tok": 8,
            "torch_dtype": "bfloat16",
        }
        with TemporaryDirectory() as model:
            path = Path(model) / "config.json"
            path.write_text(json.dumps(config))
            flags = ["--model", model] + (
                "--device hygon --tp 16 --ep 16 --attn-dp-size 2 "
                "--nnodes 2 --dist-init-addr 10.0.0.1:20000"
            ).split()
            with self.assertLogs("infinilm.v2.server.serving_policy") as logs:
                tuned = parse_args(flags)
            self.assertIn("hygon/qwen3-235b-bf16", logs.output[0])
            self.assertEqual(tuned.moe_align_block_size, 64)
            self.assertEqual(tuned.dp_comm_strategy, "gather")
            self.assertFalse(tuned.enable_graph)
            self.assertEqual(tuned.chunked_prefill_size, 2048)
            self.assertEqual(tuned.max_num_batched_tokens, 2048)

            with self.assertLogs("infinilm.v2.server.serving_policy") as logs:
                explicit = parse_args(
                    flags
                    + (
                        "--dp-comm-strategy sum-len --moe-align-block-size 16 "
                        "--max-num-batched-tokens 16384 --chunked-prefill-size 0 "
                        "--cuda-graph-backend-decode full --cuda-graph-bs-decode 4 16"
                    ).split()
                )
            self.assertIn("sum-len (CLI, overrides", logs.output[0])
            self.assertEqual(explicit.dp_comm_strategy, "sum-len")
            self.assertEqual(explicit.moe_align_block_size, 16)
            self.assertEqual(explicit.chunked_prefill_size, 0)
            self.assertEqual(explicit.max_num_batched_tokens, 16384)
            self.assertTrue(explicit.enable_graph)
            self.assertEqual(explicit.cuda_graph_bs_decode, [4, 16])

            with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
                parse_args(flags + ["--page-size", "256"])
            self.assertIn("requires --page-size 64", err.getvalue())
            for other in (
                ["--device", "cuda"],
                ["--tp", "8", "--ep", "8"],
                ["--moe-a2a-backend", "sparse-prefill"],
            ):
                self.assertIsNone(parse_args(flags + other).moe_align_block_size)
            for change in (
                {"num_hidden_layers": 4},
                {"torch_dtype": "float16"},
                {"quantization_config": {"quant_method": "fp8"}},
            ):
                path.write_text(json.dumps({**config, **change}))
                self.assertIsNone(parse_args(flags).moe_align_block_size)

    def test_rank_executor(self):
        flags = ["--model", "x", "--device", "hygon", "--tp", "2"]
        self.assertEqual(parse_args(flags).rank_executor, "thread")
        flags.extend(["--rank-executor", "process"])
        self.assertEqual(parse_args(flags).rank_executor, "process")
        with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
            parse_args(flags + ["--moe-a2a-backend", "sparse"])
        self.assertIn("sparse EP dispatch", err.getvalue())

    def test_expert_ownership(self):
        from infinilm.v2.server.weight_ownership import owns_weight

        def owners(key):
            return [
                rank
                for rank in range(4)
                if owns_weight({"num_experts": 8}, key, rank, 4)
            ]

        self.assertEqual(owners("model.layers.2.mlp.experts.3.up_proj.weight"), [1])
        self.assertEqual(owners("model.layers.2.mlp.gate.weight"), [0, 1, 2, 3])
        with self.assertRaises(ValueError):
            owners("model.layers.2.mlp.experts.8.up_proj.weight")

    def test_multi_node(self):
        flags = (
            "--model x --nnodes 2 --node-rank 1 --tp-size 16 "
            "--ep-size 16 --attn-dp-size 2 --dist-init-addr 10.0.0.1:20000"
        ).split()
        args = parse_args(flags)
        self.assertEqual(
            (args.nnodes, args.node_rank, args.bootstrap_port), (2, 1, 20001)
        )
        for extra in (
            "--watchdog-timeout 0",
            "--watchdog-timeout nan",
            "--node-rank 2",
            "--nnodes 3",
            "--dist-init-addr invalid",
            "--dist-init-addr 10.0.0.1:65535",
            "--port 20001",
            "--enable-graph",
        ):
            with (
                self.subTest(extra=extra),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit),
            ):
                parse_args(flags + extra.split())

    def test_dp_watchdog(self):
        from unittest.mock import Mock

        from infinilm.v2.server.dp_coordinator import _watch_steps

        engine, done = Mock(), Mock()
        engine.active_cluster_step = 0
        done.wait.side_effect = [False, False, True]
        with patch("infinilm.v2.server.dp_coordinator.os._exit") as exit_process:
            _watch_steps(engine, done, 0.001, 0)
            exit_process.assert_not_called()
            done.wait.side_effect = [False, False, True]
            engine.active_cluster_step = 4
            with patch("time.monotonic", side_effect=[0, 1, 302]):
                _watch_steps(engine, done, 300, 0)
            exit_process.assert_called_once_with(86)

    def test_placement_credits(self):
        from infinilm.v2.server.dp_coordinator import Placement

        placement = Placement(["a", "b"], 2)
        self.assertEqual([placement.reserve() for _ in range(5)], [0, 1, 0, 1, None])
        placement.running[1] -= 1
        self.assertEqual(placement.reserve(), 1)

    def test_dp_attention(self):
        base = ["--model", "x", "--tp-size", "8"]
        flags = ["--dp-size", "2", "--enable-dp-attention", "--ep-size", "8"]
        args = parse_args(base + flags)
        self.assertEqual((args.tp, args.dp_size, args.ep_size), (8, 2, 8))
        sparse = ["--moe-a2a-backend", "sparse"]
        self.assertEqual(args.dp_comm_strategy, "gather")
        packed = ["--dp-comm-strategy", "sum-len"]
        self.assertEqual(parse_args(base + flags + packed).dp_comm_strategy, "sum-len")
        self.assertEqual(
            parse_args(base + flags + sparse + ["--device", "hygon"]).moe_a2a_backend,
            "sparse",
        )
        split = ["--moe-a2a-backend", "sparse-prefill", "--device", "hygon"]
        self.assertEqual(
            parse_args(base + flags + split).moe_a2a_backend, "sparse-prefill"
        )
        runner = ["--moe-runner-backend", "deep_gemm"]
        self.assertEqual(
            parse_args(base + flags + split + runner).moe_runner_backend, "deep_gemm"
        )
        for extra in ([], split, split + runner):
            args = parse_args(
                base + flags + ["--device", "hygon", "--enable-graph"] + extra
            )
            self.assertTrue(args.enable_graph)
        for bad in (
            packed,
            flags + packed + sparse + ["--device", "hygon"],
            flags + runner,
            flags
            + split
            + runner
            + ["--enable-graph", "--prefill-cuda-graph-backend", "full"],
            sparse,
            split,
            flags + sparse + ["--device", "hygon", "--enable-graph"],
            flags + sparse + ["--device", "nvidia"],
            ["--dp-size", "2"],
            ["--enable-dp-attention"],
            ["--dp", "3", "--ep", "8", "--enable-dp-attention"],
            ["--ep", "4"],
            flags + ["--enable-graph"],
        ):
            with (
                self.subTest(bad=bad),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit),
            ):
                parse_args(base + bad)

    def test_upstream_backend_names(self):
        base = "--model x --device hygon --tp-size 8".split()
        flags = "--attn-dp-size 2 --expert-parallel-size 8 --moe-a2a-backend sparse-prefill".split()
        long_form = parse_args(base + ["--attention-data-parallel-size"] + flags[1:])
        self.assertEqual(long_form.dp_size, 2)
        self.assertTrue(long_form.enable_dp_attention)
        for name in ("deep_gemm", "deepgemm"):
            args = parse_args(base + flags + ["--moe-runner-backend", name])
            self.assertEqual(
                (args.dp_size, args.ep_size, args.moe_runner_backend),
                (2, 8, "deep_gemm"),
            )
        self.assertEqual(parse_args(base).moe_runner_backend, "auto")
        full = parse_args(
            base
            + "--cuda-graph-backend-decode full --cuda-graph-backend-prefill full".split()
        )
        self.assertTrue(full.enable_graph)
        self.assertTrue(full.piecewise_cuda_graph_tokens)
        eager = parse_args(
            base
            + flags
            + "--cuda-graph-backend-decode disabled --disable-prefill-cuda-graph".split()
        )
        self.assertFalse(eager.enable_graph)
        self.assertIsNone(eager.piecewise_cuda_graph_tokens)
        for bad in (
            "--attn-dp-size 2 --dp-size 2",
            "--disable-prefill-cuda-graph --piecewise-cuda-graph-tokens 16",
            "--cuda-graph-backend-decode full --disable-cuda-graph",
        ):
            with (
                self.subTest(bad=bad),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit),
            ):
                parse_args(base + bad.split())

    def test_static_memory_budget(self):
        base = ["--model", "x", "--mem-fraction-static"]
        self.assertEqual(parse_args(base + ["0.96"]).mem_fraction_static, 0.96)
        for flags in (["0"], ["nan"], ["1"], ["0.96", "--skip-load"]):
            with (
                self.subTest(flags=flags),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit),
            ):
                parse_args(base + flags)

    def test_reference_defaults(self):
        args = parse_args(["--model-path", "/model"])
        self.assertEqual(
            (args.host, args.port, args.device), ("127.0.0.1", 30000, "cuda")
        )
        self.assertEqual(
            (
                args.schedule_policy,
                args.chunked_prefill_size,
                args.max_num_batched_tokens,
            ),
            ("fcfs", 8192, 16384),
        )
        self.assertEqual(args.sampling_defaults, "model")
        self.assertIsNone(args.temperature)
        self.assertFalse(args.ignore_eos)
        self.assertFalse(args.skip_load)
        self.assertFalse(args.enable_graph)
        self.assertIsNone(args.max_batch_size)

    def test_moe_routing_tile(self):
        base = ["--model", "x"]
        self.assertIsNone(parse_args(base).moe_align_block_size)
        for tile in (16, 32, 64):
            args = parse_args(base + ["--moe-align-block-size", str(tile)])
            self.assertEqual(args.moe_align_block_size, tile)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            parse_args(base + ["--moe-align-block-size", "48"])
        with (
            patch.object(
                inference_server, "read_hf_config", return_value={"model_type": "llama"}
            ),
            self.assertRaisesRegex(ValueError, "requires Qwen3 MoE"),
        ):
            inference_server.NativeModelEngine(args)

    def test_request_capacity(self):
        resolve = inference_server.resolve_max_running_requests
        cfg = {"max_position_embeddings": 8192}
        self.assertEqual(resolve(None, 147456, cfg), 4096)
        self.assertEqual(resolve(None, 32768, cfg), 2048)
        self.assertEqual(resolve(None, 49152, {"text_config": cfg}), 3072)
        self.assertEqual(resolve(None, 511, cfg), 255)
        self.assertEqual(resolve(32, 147456, {}), 32)
        self.assertEqual(resolve(4096, 512, cfg), 4096)
        for requested, capacity, config in (
            (None, 1, cfg),
            (None, 512, {}),
            (0, 512, cfg),
        ):
            with self.subTest(requested=requested, capacity=capacity, config=config):
                with self.assertRaises(ValueError):
                    resolve(requested, capacity, config)

    def test_aliases_feed_same_engine_settings(self):
        old = parse_args(
            "--model x --tp 2 --attn paged-attn --block-size 16 --num-blocks 20 --max-batch-size 4 --max-num-batched-tokens 256 --disable-prefix-caching --skip-load".split()
        )
        new = parse_args(
            "--model-path x --tp-size 2 --attention-backend paged-attn --page-size 16 --max-total-tokens 321 --max-running-requests 4 --max-prefill-tokens 256 --disable-radix-cache --load-format dummy".split()
        )
        self.assertEqual(new.num_blocks, 20)
        self.assertEqual(
            {k: v for k, v in vars(new).items() if k != "max_total_tokens"},
            {k: v for k, v in vars(old).items() if k != "max_total_tokens"},
        )

    def test_hygon_flash_attention_pages(self):
        base = ["--model-path", "x", "--device", "hygon", "--max-total-tokens", "1024"]
        for flags in ([], ["--page-size", "64"]):
            args = parse_args(base + flags)
            self.assertEqual((args.block_size, args.num_blocks), (64, 16))
        for size in ("1", "128", "256"):
            with (
                self.subTest(size=size),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit),
            ):
                parse_args(base + ["--block-size", size])
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            parse_args(base + ["--attn", "paged-attn", "--page-size", "16"])

    def test_reject_invalid_capacity(self):
        for flags in (
            ["--max-running-requests", "0"],
            ["--num-blocks", "1", "--max-total-tokens", "512"],
            ["--page-size", "256", "--max-total-tokens", "255"],
        ):
            with (
                self.subTest(flags=flags),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit),
            ):
                parse_args(["--model-path", "/model", *flags])

    def test_graph_coverage_independent_of_scheduler(self):
        args = parse_args(
            [
                "--model-path",
                "x",
                "--max-running-requests",
                "32",
                "--cuda-graph-max-bs-decode",
                "4",
            ]
        )
        self.assertEqual((args.max_batch_size, args.cuda_graph_max_bs_decode), (32, 4))
        defaults = parse_args(["--model-path", "x"])
        self.assertIsNone(defaults.cuda_graph_max_bs_decode)
        self.assertIsNone(defaults.cuda_graph_bs_decode)

    def test_explicit_decode_sizes(self):
        flags = "--model x --enable-graph --max-running-requests 32".split()
        args = parse_args(flags + "--cuda-graph-bs-decode 12 1 8 12".split())
        self.assertEqual(args.cuda_graph_bs_decode, [1, 8, 12])
        self.assertEqual(args.max_batch_size, 32)
        self.assertIsNone(args.cuda_graph_max_bs_decode)
        for invalid in (
            "--cuda-graph-max-bs 4",
            "--cuda-graph-max-bs-decode 0",
            "--cuda-graph-bs-decode",
            "--cuda-graph-bs-decode 1 0",
            "--cuda-graph-bs-decode 33",
            "--cuda-graph-bs-decode 8 --cuda-graph-max-bs-decode 4",
        ):
            with (
                self.subTest(invalid=invalid),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit),
            ):
                parse_args(flags + invalid.split())
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            parse_args("--model x --cuda-graph-bs-decode 1 2".split())

    def test_full_prefill_capture_policy(self):
        flags = "--model x --enable-graph --chunked-prefill-size 250 --prefill-cuda-graph-backend full".split()
        self.assertEqual(parse_args(flags).piecewise_cuda_graph_tokens, [16, 64, 250])
        self.assertEqual(
            parse_args(
                flags + ["--prefill-cuda-graph-tokens", "50"]
            ).piecewise_cuda_graph_tokens,
            [50],
        )
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            parse_args(flags + ["--attn", "paged-attn"])

    def test_no_dummy_graph(self):
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            parse_args(["--model-path", "x", "--piecewise-cuda-graph-tokens", "16"])
        args = parse_args(
            [
                "--model-path",
                "x",
                "--enable-graph",
                "--chunked-prefill-size",
                "256",
                "--piecewise-cuda-graph-tokens",
            ]
        )
        self.assertEqual(args.piecewise_cuda_graph_tokens, [256])
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            parse_args(["--model-path", "/model", "--skip-load", "--enable-graph"])

    def test_disabled_chunking_reaches_native_as_zero(self):
        for value in ("-1", "0"):
            with self.subTest(value=value):
                args = parse_args(
                    ["--model-path", "/model", "--chunked-prefill-size", value]
                )
                self.assertEqual(args.chunked_prefill_size, 0)

    def test_request_sampling_overrides(self):
        args = parse_args(
            ["--model-path", "/model", "--load-format", "dummy", "--ignore-eos"]
        )
        with (
            patch.object(inference_server, "NativeModelEngine") as factory,
            patch.object(inference_server, "AutoTokenizer"),
        ):
            engine = factory.return_value
            engine.hf_config = {"vocab_size": 100}
            engine.max_running_requests = 2
            engine.hf_generation_config = {"temperature": 0.7, "top_k": 20}
            engine.eos_token_ids = [2]
            server = NativeServer(args)
            server.tokenize = lambda _: [1]

            def finish(rid, *_):
                server.request_queues[rid].put_nowait(
                    {"token_id": 2, "finished": True, "finish_reason": "stop"}
                )

            engine.submit.side_effect = finish
            server.tokenizer.decode.return_value = ""
            client = TestClient(server.build_app())
            url = "/v1/chat/completions"
            self.assertEqual(client.post(url, json={"prompt": "hi"}).status_code, 200)
            self.assertEqual(
                engine.submit.call_args.args[2:8], (256, [2], True, 0.7, 1, 20)
            )
            response = client.post(
                url,
                json={
                    "prompt": "hi",
                    "max_tokens": 4,
                    "max_completion_tokens": 3,
                    "ignore_eos": False,
                    "temperature": 0.9,
                    "top_p": 0.8,
                    "top_k": -1,
                },
            )
            self.assertEqual(response.status_code, 200)
            self.assertEqual(
                engine.submit.call_args.args[2:8], (3, [2], False, 0.9, 0.8, 100)
            )
            engine.supports_stochastic_sampling = False
            self.assertEqual(
                client.post(url, json={"prompt": "hi", "top_k": 5}).status_code, 400
            )
            self.assertEqual(engine.submit.call_count, 2)


if __name__ == "__main__":
    unittest.main()
