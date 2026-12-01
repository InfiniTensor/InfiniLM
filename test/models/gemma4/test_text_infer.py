"""Gemma 4 纯文本推理单测：含参考真值校验、MetaX C500 端到端对齐与零 CPU fallback 审计。"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

import torch
from safetensors.torch import load_file


def assert_no_cpu_fallback(trace_text: str) -> None:
    cpu_ops = re.findall(
        r'(?i).*"device_type"\s*:\s*"cpu".*|(?i).*device\s*=\s*cpu.*', trace_text
    )
    if cpu_ops:
        raise AssertionError(
            "Detected operator-level CPU fallback:\n" + "\n".join(cpu_ops[:10])
        )


class TestGemma4TextInfer(unittest.TestCase):
    def test_zero_cpu_fallback_auditor(self) -> None:
        assert_no_cpu_fallback(
            '{"operator_name": "Gemm", "device_type": "metax", "implementation": 0}\n'
        )
        with self.assertRaises(AssertionError):
            assert_no_cpu_fallback(
                '{"operator_name": "Softmax", "device_type": "cpu", "implementation": 0}\n'
            )

    def test_reference_truth_artifacts_valid(self) -> None:
        truth_dir = Path("/data/gemma4_mini_truth")
        if not truth_dir.exists():
            self.skipTest("/data/gemma4_mini_truth not generated")
        for name in ("e2b", "e4b", "31b"):
            truth = torch.load(
                truth_dir / name / "reference_truth.pt",
                map_location="cpu",
                weights_only=False,
            )
            self.assertEqual(truth["logits"].ndim, 3)
            self.assertTrue(torch.isfinite(truth["logits"]).all())

    def test_metax_text_forward_alignment(self) -> None:
        import infinilm._core as core
        from infinilm.cache import StaticKVCacheConfig
        from infinilm.distributed import DistConfig
        from infinilm.infer_engine import InferEngine

        try:
            cnt = core.get_device_count("metax")
        except RuntimeError:
            cnt = 0
        if cnt < 1:
            self.skipTest("No MetaX GPU attached in current container (no-GPU stage)")

        for name in ("e2b", "e4b", "31b"):
            with self.subTest(model=name):
                mdir = f"/data/gemma4_mini_truth/{name}"
                truth = torch.load(
                    f"{mdir}/reference_truth.pt", map_location="cpu", weights_only=False
                )
                ref_tok = int(truth["greedy_next_token"])

                engine = InferEngine(
                    mdir,
                    device=core.device("metax", 0),
                    distributed_config=DistConfig(1),
                    cache_config=StaticKVCacheConfig(
                        max_batch_size=1, max_cache_len=64
                    ),
                )
                weights = load_file(f"{mdir}/model.safetensors", device="cpu")
                req_keys = set(engine.state_dict_keyname())
                sd = {
                    k: core.from_torch(v) for k, v in weights.items() if k in req_keys
                }
                engine.load_state_dict(sd, strict=True)
                engine.process_weights_after_loading()

                ids = truth["input_ids"].to(torch.int64)
                seq_len = ids.shape[1]
                pos = torch.arange(seq_len, dtype=torch.int64).unsqueeze(0)
                out = engine.forward(
                    input_ids=core.from_torch(ids),
                    position_ids=core.from_torch(pos),
                    past_kv_lengths=core.from_torch(
                        torch.tensor([0], dtype=torch.int32)
                    ),
                    total_kv_lengths=core.from_torch(
                        torch.tensor([seq_len], dtype=torch.int32)
                    ),
                    input_offsets=core.from_torch(
                        torch.tensor([0, seq_len], dtype=torch.int32)
                    ),
                    temperature=1.0,
                    top_k=1,
                    top_p=1.0,
                )
                out_np = (
                    out.to_numpy() if hasattr(out, "to_numpy") else core.to_numpy(out)
                )
                got_tok = int(out_np.reshape(-1)[-1])
                self.assertEqual(
                    got_tok,
                    ref_tok,
                    f"{name}: greedy token mismatch (got={got_tok}, ref={ref_tok})",
                )
                del engine


if __name__ == "__main__":
    unittest.main()
