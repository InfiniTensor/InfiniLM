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
IMAGE_PATH = FIXTURES / "gemma_test_image.png"
GOLDEN_PATH = FIXTURES / "image_golden.json"
PIXEL_VALUES_PATH = FIXTURES / "image_pixel_values_bf16.npz"
MODEL_PATH = os.environ.get("GEMMA4_UNIFIED_MODEL_PATH")
DEVICE = os.environ.get("GEMMA4_UNIFIED_TEST_DEVICE", "metax")

PROMPT = "Describe this image."
EOS_TOKEN_IDS = {1, 106, 50}
MAX_NEW_TOKENS = 16


def tiny_image_config():
    """A tiny Gemma4-Unified config with an encoder-free vision config."""
    return {
        "model_type": "gemma4_unified",
        "dtype": "bfloat16",
        "tie_word_embeddings": True,
        "image_token_id": 5,
        "boi_token_id": 3,
        "eoi_token_id": 4,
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
        "vision_config": {
            "model_type": "gemma4_unified_vision",
            "patch_size": 2,
            "model_patch_size": 4,
            "pooling_kernel_size": 2,
            "num_soft_tokens": 8,
            "mm_embed_dim": 64,
            "output_proj_dims": 64,
            "mm_posemb_size": 8,
            "rms_norm_eps": 1e-6,
        },
    }


def tiny_engine(root):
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


def static_prefill(engine, token_ids, pixel_values, tgt_sizes, ranges):
    ids = infinicore.from_numpy(np.asarray([token_ids], dtype=np.int64))
    positions = infinicore.from_numpy(
        np.asarray([list(range(len(token_ids)))], dtype=np.int64)
    )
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
        pixel_values=[infinicore.from_torch(t.contiguous()) for t in pixel_values],
        tgt_sizes=[infinicore.from_torch(t.contiguous()) for t in tgt_sizes],
        visual_token_ranges=list(ranges),
        temperature=0.0,
        top_k=1,
        top_p=1.0,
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


@unittest.skipUnless(
    infinicore.get_device_count("metax") > 0,
    "MetaX device is required for the image forward smoke test",
)
class Gemma4UnifiedTinyImageForwardTest(unittest.TestCase):
    def _pixels(self, count=4):
        return torch.full((count, 48), 0.5, dtype=torch.bfloat16)

    def _positions(self, count=4):
        return torch.tensor(
            [[index % 2, index // 2] for index in range(count)], dtype=torch.int64
        )

    def test_single_image_prefill(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(tiny_image_config()))
            engine = tiny_engine(root)
            token = static_prefill(
                engine,
                [1, 2, 5, 5, 5, 5, 3, 4],
                [self._pixels()],
                [self._positions()],
                [2, 6],
            )
            self.assertGreaterEqual(token, 0)
            self.assertLess(token, 128)

    def test_multi_image_prefill_does_not_crash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(tiny_image_config()))
            engine = tiny_engine(root)
            token = static_prefill(
                engine,
                [1, 2, 5, 5, 5, 5, 5, 5, 5, 5, 3, 4],
                [self._pixels(), self._pixels()],
                [self._positions(), self._positions()],
                [2, 6, 6, 10],
            )
            self.assertGreaterEqual(token, 0)
            self.assertLess(token, 128)


@unittest.skipUnless(
    MODEL_PATH and Path(MODEL_PATH).is_dir(),
    "GEMMA4_UNIFIED_MODEL_PATH must point at the released model directory",
)
class Gemma4UnifiedImageProcessorTest(unittest.TestCase):
    def _processed(self, processor):
        from PIL import Image

        image = Image.open(IMAGE_PATH).convert("RGB")
        rendered = processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": str(IMAGE_PATH)}},
                        {"type": "text", "text": PROMPT},
                    ],
                }
            ],
            add_generation_prompt=True,
            tokenize=False,
        )
        return processor(rendered, images=[image], return_tensors="pt")

    def test_preprocess_matches_huggingface_fixture(self):
        from infinilm.processors.gemma4_unified_processor import (
            Gemma4UnifiedProcessor,
        )

        golden = json.loads(GOLDEN_PATH.read_text())
        reference = np.load(PIXEL_VALUES_PATH)
        processor = Gemma4UnifiedProcessor(MODEL_PATH)
        processed = self._processed(processor)

        self.assertEqual(
            processed["input_ids"].flatten().tolist(), golden["prompt_token_ids"]
        )
        self.assertEqual(
            list(processed["visual_token_ranges"]), golden["visual_token_ranges"]
        )
        expected_positions = torch.from_numpy(reference["positions"])
        self.assertTrue(
            torch.equal(processed["tgt_sizes"][0].to(torch.int64), expected_positions)
        )

        expected_pixels = (
            torch.from_numpy(reference["pixel_values"].view(np.uint16))
            .view(torch.bfloat16)
            .float()
        )
        actual_pixels = processed["pixel_values"][0].to(torch.bfloat16).float()
        self.assertEqual(actual_pixels.shape, expected_pixels.shape)
        torch.testing.assert_close(actual_pixels, expected_pixels, atol=0.01, rtol=0.02)


@unittest.skipUnless(
    MODEL_PATH and Path(MODEL_PATH).is_dir(),
    "GEMMA4_UNIFIED_MODEL_PATH must point at the released model directory",
)
class Gemma4UnifiedImageAlignmentTest(unittest.TestCase):
    def test_greedy_generation_matches_huggingface(self):
        from infinilm.processors.gemma4_unified_processor import (
            Gemma4UnifiedProcessor,
        )
        from PIL import Image

        golden = json.loads(GOLDEN_PATH.read_text())
        processor = Gemma4UnifiedProcessor(MODEL_PATH)
        image = Image.open(IMAGE_PATH).convert("RGB")
        rendered = processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": str(IMAGE_PATH)}},
                        {"type": "text", "text": PROMPT},
                    ],
                }
            ],
            add_generation_prompt=True,
            tokenize=False,
        )
        processed = processor(rendered, images=[image], return_tensors="pt")
        prompt_ids = processed["input_ids"].flatten().tolist()
        self.assertEqual(prompt_ids, golden["prompt_token_ids"])
        self.assertEqual(
            list(processed["visual_token_ranges"]), golden["visual_token_ranges"]
        )

        required = len(prompt_ids) + MAX_NEW_TOKENS + 8
        cache_len = ((required + 255) // 256) * 256
        engine = InferEngine(
            model_path=MODEL_PATH,
            device=infinicore.device(DEVICE),
            distributed_config=DistConfig(1),
            cache_config=StaticKVCacheConfig(max_batch_size=1, max_cache_len=cache_len),
            attention_backend="default",
        )
        load_model_state_dict_by_file(engine, MODEL_PATH, dtype=infinicore.bfloat16)

        generated = [
            static_prefill(
                engine,
                prompt_ids,
                processed["pixel_values"],
                processed["tgt_sizes"],
                processed["visual_token_ranges"],
            )
        ]
        for step in range(1, MAX_NEW_TOKENS):
            if generated[-1] in EOS_TOKEN_IDS:
                break
            generated.append(
                decode_next_token(engine, generated[-1], len(prompt_ids) + step - 1)
            )
        self.assertEqual(generated, golden["token_ids"])


if __name__ == "__main__":
    unittest.main()
