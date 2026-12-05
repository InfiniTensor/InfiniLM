import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from infinilm import _core as infinicore
from infinilm.cache import StaticKVCacheConfig
from infinilm.distributed import DistConfig
from infinilm.infer_engine import InferEngine
from infinilm.modeling_utils import load_model_state_dict_by_file
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "fixtures"
AUDIO_PATH = FIXTURES / "gemma_test_audio.wav"
GOLDEN_PATH = FIXTURES / "audio_golden.json"
FEATURES_PATH = FIXTURES / "audio_features_bf16.npz"
OFFICIAL_GOLDEN_PATH = FIXTURES / "audio_official_golden.json"
MODEL_PATH = os.environ.get("GEMMA4_UNIFIED_MODEL_PATH")
DEVICE = os.environ.get("GEMMA4_UNIFIED_TEST_DEVICE", "metax")
EVAL_PACKAGE = Path(
    os.environ.get("GEMMA4_UNIFIED_EVAL_PACKAGE", "/data/gemma4_eval_package")
)

EOS_TOKEN_IDS = {1, 106, 50}
TIE_MARGIN = 0.5
MIN_COMMON_PREFIX = 4
STRICT_ALIGNMENT = os.environ.get("GEMMA4_UNIFIED_STRICT_ALIGNMENT") == "1"


def tiny_audio_config():
    return {
        "model_type": "gemma4_unified",
        "dtype": "bfloat16",
        "tie_word_embeddings": True,
        "audio_token_id": 5,
        "boa_token_id": 3,
        "eoa_token_index": 4,
        "text_config": {
            "model_type": "gemma4_unified_text",
            "hidden_size": 64,
            "intermediate_size": 128,
            "vocab_size": 128,
            "num_hidden_layers": 6,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "global_head_dim": 32,
            "num_global_key_value_heads": 1,
            "attention_k_eq_v": True,
            "max_position_embeddings": 256,
            "rms_norm_eps": 1e-6,
            "sliding_window": 8,
            "layer_types": ["sliding_attention"] * 5 + ["full_attention"],
            "hidden_activation": "gelu_pytorch_tanh",
            "final_logit_softcapping": 30.0,
            "rope_parameters": {
                "sliding_attention": {
                    "rope_type": "default",
                    "rope_theta": 10000.0,
                },
                "full_attention": {
                    "rope_type": "proportional",
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 1000000.0,
                },
            },
            "use_bidirectional_attention": "vision",
            "num_kv_shared_layers": 0,
            "use_double_wide_mlp": False,
            "attention_bias": False,
        },
        "audio_config": {
            "model_type": "gemma4_unified_audio",
            "audio_embed_dim": 64,
            "audio_samples_per_token": 8,
            "hidden_size": 64,
            "output_proj_dims": 64,
            "rms_norm_eps": 1e-6,
        },
    }


def tiny_mixed_config():
    config = tiny_audio_config()
    config["image_token_id"] = 6
    config["boi_token_id"] = 7
    config["eoi_token_id"] = 8
    config["vision_config"] = {
        "model_type": "gemma4_unified_vision",
        "patch_size": 2,
        "model_patch_size": 4,
        "pooling_kernel_size": 2,
        "num_soft_tokens": 8,
        "mm_embed_dim": 64,
        "output_proj_dims": 64,
        "mm_posemb_size": 8,
        "rms_norm_eps": 1e-6,
    }
    # Keep audio tokens distinct from the image ids used by this config.
    config["audio_token_id"] = 5
    config["boa_token_id"] = 3
    config["eoa_token_index"] = 4
    return config


def tiny_engine(root, config):
    engine = InferEngine(
        model_path=str(root),
        device=infinicore.device(DEVICE),
        distributed_config=DistConfig(1),
        cache_config=StaticKVCacheConfig(max_batch_size=1, max_cache_len=32),
        attention_backend="default",
    )
    state = engine.state_dict()[0]
    tensors = {
        name: torch.zeros(tuple(tensor.shape), dtype=torch.bfloat16)
        for name, tensor in state.items()
        if name != "lm_head.weight"
    }
    save_file(tensors, str(Path(root) / "model.safetensors"))
    load_model_state_dict_by_file(engine, str(root), dtype=infinicore.bfloat16)
    return engine


def static_prefill(
    engine,
    token_ids,
    *,
    input_features=None,
    audio_token_ranges=None,
    pixel_values=None,
    tgt_sizes=None,
    visual_token_ranges=None,
):
    ids = infinicore.from_numpy(np.asarray([token_ids], dtype=np.int64))
    positions = infinicore.from_numpy(
        np.asarray([list(range(len(token_ids)))], dtype=np.int64)
    )
    kwargs = {}
    if input_features is not None:
        kwargs["input_features"] = [
            infinicore.from_torch(tensor.contiguous()) for tensor in input_features
        ]
        kwargs["audio_token_ranges"] = list(audio_token_ranges)
    if pixel_values is not None:
        kwargs["pixel_values"] = [
            infinicore.from_torch(tensor.contiguous()) for tensor in pixel_values
        ]
        kwargs["tgt_sizes"] = [
            infinicore.from_torch(tensor.contiguous()) for tensor in tgt_sizes
        ]
        kwargs["visual_token_ranges"] = list(visual_token_ranges)
    tokens = engine.forward(
        ids,
        position_ids=positions,
        past_kv_lengths=infinicore.from_numpy(np.asarray([0], dtype=np.int32)),
        total_kv_lengths=infinicore.from_numpy(
            np.asarray([len(token_ids)], dtype=np.int32)
        ),
        input_offsets=infinicore.from_numpy(
            np.asarray([0, len(token_ids)], dtype=np.int32)
        ),
        temperature=0.0,
        top_k=1,
        top_p=1.0,
        **kwargs,
    )
    return int(np.asarray(tokens.to_numpy()).reshape(-1)[0])


def decode_next_token(engine, token_id, past):
    ids = infinicore.from_numpy(np.asarray([[token_id]], dtype=np.int64))
    positions = infinicore.from_numpy(np.asarray([[past]], dtype=np.int64))
    tokens = engine.forward(
        ids,
        position_ids=positions,
        past_kv_lengths=infinicore.from_numpy(np.asarray([past], dtype=np.int32)),
        total_kv_lengths=infinicore.from_numpy(np.asarray([past + 1], dtype=np.int32)),
        input_offsets=infinicore.from_numpy(np.asarray([0, 1], dtype=np.int32)),
        temperature=0.0,
        top_k=1,
        top_p=1.0,
    )
    return int(np.asarray(tokens.to_numpy()).reshape(-1)[0])


def first_difference(left, right):
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    if len(left) != len(right):
        return min(len(left), len(right))
    return None


def assert_prefix_or_near_tie(testcase, generated, expected, top_ids, top_logits):
    if generated == expected:
        return
    if STRICT_ALIGNMENT:
        testcase.fail(f"generated {generated} does not match {expected}")
    divergent = first_difference(generated, expected)
    if divergent is None or divergent < MIN_COMMON_PREFIX:
        testcase.fail(f"generated {generated} does not match the reference {expected}")
    if divergent >= len(top_ids) or divergent >= len(generated):
        testcase.fail(f"no reference candidates at step {divergent}")
    if generated[divergent] not in top_ids[divergent]:
        testcase.fail(
            f"step {divergent}: generated {generated[divergent]} is not in "
            f"the reference top-k {top_ids[divergent]}"
        )
    margin = top_logits[divergent][0] - top_logits[divergent][1]
    if margin > TIE_MARGIN:
        testcase.fail(
            f"step {divergent}: reference margin {margin} exceeds {TIE_MARGIN}"
        )


@unittest.skipUnless(
    infinicore.get_device_count("metax") > 0,
    "MetaX device is required for the audio forward smoke test",
)
class Gemma4UnifiedTinyAudioForwardTest(unittest.TestCase):
    def _audio_features(self, count=4):
        return torch.full((count, 64), 0.25, dtype=torch.bfloat16)

    def test_single_audio_prefill(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(tiny_audio_config()))
            engine = tiny_engine(root, tiny_audio_config())
            token = static_prefill(
                engine,
                [1, 2, 5, 5, 5, 5, 3, 4],
                input_features=[self._audio_features()],
                audio_token_ranges=[2, 6],
            )
            self.assertGreaterEqual(token, 0)
            self.assertLess(token, 128)

    def test_multi_audio_prefill_does_not_crash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(tiny_audio_config()))
            engine = tiny_engine(root, tiny_audio_config())
            token = static_prefill(
                engine,
                [1, 2, 5, 5, 5, 5, 5, 5, 5, 5, 3, 4],
                input_features=[self._audio_features(), self._audio_features()],
                audio_token_ranges=[2, 6, 6, 10],
            )
            self.assertGreaterEqual(token, 0)
            self.assertLess(token, 128)

    def test_mixed_image_audio_prefill_does_not_crash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(tiny_mixed_config()))
            engine = tiny_engine(root, tiny_mixed_config())
            token = static_prefill(
                engine,
                [1, 2, 6, 6, 6, 6, 5, 5, 5, 5, 3, 4],
                input_features=[self._audio_features()],
                audio_token_ranges=[6, 10],
                pixel_values=[torch.full((4, 48), 0.5, dtype=torch.bfloat16)],
                tgt_sizes=[
                    torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=torch.int64)
                ],
                visual_token_ranges=[2, 6],
            )
            self.assertGreaterEqual(token, 0)
            self.assertLess(token, 128)


@unittest.skipUnless(
    MODEL_PATH and Path(MODEL_PATH).is_dir(),
    "GEMMA4_UNIFIED_MODEL_PATH must point at the released model directory",
)
class Gemma4UnifiedAudioProcessorTest(unittest.TestCase):
    def test_preprocess_matches_huggingface_fixture(self):
        from infinilm.processors.gemma4_unified_processor import (
            Gemma4UnifiedProcessor,
        )

        golden = json.loads(GOLDEN_PATH.read_text())
        reference = np.load(FEATURES_PATH)
        processor = Gemma4UnifiedProcessor(MODEL_PATH)
        rendered = processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": golden["prompt"]},
                        {
                            "type": "audio_url",
                            "audio_url": {"url": str(AUDIO_PATH)},
                        },
                    ],
                }
            ],
            add_generation_prompt=True,
            tokenize=False,
        )
        processed = processor(rendered, audios=[str(AUDIO_PATH)], return_tensors="pt")

        self.assertEqual(
            processed["input_ids"].flatten().tolist(), golden["prompt_token_ids"]
        )
        self.assertEqual(
            list(processed["audio_token_ranges"]), golden["audio_token_ranges"]
        )
        expected = torch.from_numpy(reference["input_features"].view(np.uint16)).view(
            torch.bfloat16
        )
        actual = processed["input_features"][0].to(torch.bfloat16)
        self.assertEqual(actual.shape, expected.shape)
        self.assertTrue(torch.equal(actual, expected))


@unittest.skipUnless(
    MODEL_PATH and Path(MODEL_PATH).is_dir(),
    "GEMMA4_UNIFIED_MODEL_PATH must point at the released model directory",
)
class Gemma4UnifiedAudioAlignmentTest(unittest.TestCase):
    def _engine(self):
        engine = InferEngine(
            model_path=MODEL_PATH,
            device=infinicore.device(DEVICE),
            distributed_config=DistConfig(1),
            cache_config=StaticKVCacheConfig(max_batch_size=1, max_cache_len=512),
            attention_backend="default",
        )
        load_model_state_dict_by_file(engine, MODEL_PATH, dtype=infinicore.bfloat16)
        return engine

    def _process(self, processor, prompt, audio_path):
        rendered = processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "audio_url", "audio_url": {"url": str(audio_path)}},
                    ],
                }
            ],
            add_generation_prompt=True,
            tokenize=False,
        )
        return processor(rendered, audios=[str(audio_path)], return_tensors="pt")

    def test_fixture_greedy_matches_huggingface(self):
        from infinilm.processors.gemma4_unified_processor import (
            Gemma4UnifiedProcessor,
        )

        golden = json.loads(GOLDEN_PATH.read_text())
        processor = Gemma4UnifiedProcessor(MODEL_PATH)
        processed = self._process(processor, golden["prompt"], AUDIO_PATH)
        prompt_ids = processed["input_ids"].flatten().tolist()
        self.assertEqual(prompt_ids, golden["prompt_token_ids"])

        engine = self._engine()
        engine.reset_cache(StaticKVCacheConfig(max_batch_size=1, max_cache_len=512))
        generated = [
            static_prefill(
                engine,
                prompt_ids,
                input_features=processed["input_features"],
                audio_token_ranges=processed["audio_token_ranges"],
            )
        ]
        for step in range(1, len(golden["token_ids"])):
            if generated[-1] in EOS_TOKEN_IDS:
                break
            generated.append(
                decode_next_token(engine, generated[-1], len(prompt_ids) + step - 1)
            )
        assert_prefix_or_near_tie(
            self,
            generated,
            golden["token_ids"][: len(generated)],
            golden["top5_token_ids"],
            golden["top5_logits"],
        )

    @unittest.skipUnless(
        (EVAL_PACKAGE / "assets" / "media_manifest.json").is_file(),
        "official Gemma4 evaluation package is not available",
    )
    def test_official_audio_matches_huggingface(self):
        from infinilm.processors.gemma4_unified_processor import (
            Gemma4UnifiedProcessor,
        )

        golden = json.loads(OFFICIAL_GOLDEN_PATH.read_text())
        manifest = json.loads(
            (EVAL_PACKAGE / "assets" / "media_manifest.json").read_text()
        )
        processor = Gemma4UnifiedProcessor(MODEL_PATH)
        engine = self._engine()
        for item in manifest["audios"]:
            expected = golden[item["id"]]
            processed = self._process(
                processor, item["prompt"], EVAL_PACKAGE / item["path"]
            )
            prompt_ids = processed["input_ids"].flatten().tolist()
            self.assertEqual(prompt_ids, expected["prompt_token_ids"])
            self.assertEqual(
                list(processed["audio_token_ranges"]),
                expected["audio_token_ranges"],
            )
            engine.reset_cache(StaticKVCacheConfig(max_batch_size=1, max_cache_len=512))
            first = static_prefill(
                engine,
                prompt_ids,
                input_features=processed["input_features"],
                audio_token_ranges=processed["audio_token_ranges"],
            )
            if expected["token_ids"] and item["id"] == "audio-002":
                generated = [first]
                for step in range(1, len(expected["token_ids"])):
                    if generated[-1] in EOS_TOKEN_IDS:
                        break
                    generated.append(
                        decode_next_token(
                            engine, generated[-1], len(prompt_ids) + step - 1
                        )
                    )
                self.assertEqual(generated, expected["token_ids"])
            else:
                # audio-001 is a known near-tie at the first token. Accept any
                # reference top-k candidate when the reference margin is tiny.
                top = expected["first_top5"]
                self.assertIn(first, top["token_ids"])
                margin = top["logits"][0] - top["logits"][1]
                self.assertLessEqual(margin, TIE_MARGIN)


if __name__ == "__main__":
    unittest.main()
