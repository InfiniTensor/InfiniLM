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
PROMPTS_PATH = HERE / "text_prompts.json"
GOLDEN_PATH = Path(
    os.environ.get(
        "GEMMA4_UNIFIED_GOLDEN_PATH",
        str(HERE / "fixtures" / "text_golden.json"),
    )
)
MODEL_PATH = os.environ.get("GEMMA4_UNIFIED_MODEL_PATH")
DEVICE = os.environ.get("GEMMA4_UNIFIED_TEST_DEVICE", "metax")

# Different bf16 kernels (InfiniOps vs torch SDPA/FA2, different GEMM tiles)
# produce hidden-state differences on the order of 0.2 RMS after 48 layers.
# Greedy decoding is therefore only stable where the reference top-1 margin is
# comfortably above that noise. These thresholds keep the test meaningful while
# allowing the documented near-tie branch points.
TIE_MARGIN = 0.5
MIN_COMMON_PREFIX = 8
MIN_EXACT_MATCHES = 10
STRICT_ALIGNMENT = os.environ.get("GEMMA4_UNIFIED_STRICT_ALIGNMENT") == "1"


def first_difference(left, right):
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    if len(left) != len(right):
        return min(len(left), len(right))
    return None


def tiny_bf16_config():
    return {
        "model_type": "gemma4_unified",
        "dtype": "bfloat16",
        "tie_word_embeddings": True,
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
    }


def tiny_engine(root):
    engine = InferEngine(
        model_path=str(root),
        device=infinicore.device(DEVICE),
        distributed_config=DistConfig(1),
        cache_config=StaticKVCacheConfig(max_batch_size=1, max_cache_len=256),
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


def static_next_token(engine, token_ids, past):
    """Run one static-cache step and return the greedy sampled token."""
    ids = infinicore.from_numpy(np.asarray([token_ids], dtype=np.int64))
    positions = infinicore.from_numpy(
        np.asarray([list(range(past, past + len(token_ids)))], dtype=np.int64)
    )
    past_lengths = infinicore.from_numpy(np.asarray([past], dtype=np.int32))
    total_lengths = infinicore.from_numpy(
        np.asarray([past + len(token_ids)], dtype=np.int32)
    )
    offsets = infinicore.from_numpy(np.asarray([0, len(token_ids)], dtype=np.int32))
    tokens = engine.forward(
        ids,
        position_ids=positions,
        past_kv_lengths=past_lengths,
        total_kv_lengths=total_lengths,
        input_offsets=offsets,
        temperature=0.0,
        top_k=1,
        top_p=1.0,
    )
    return int(np.asarray(tokens.to_numpy()).reshape(-1)[0])


@unittest.skipUnless(
    infinicore.get_device_count("metax") > 0,
    "MetaX device is required for the text forward smoke test",
)
class Gemma4UnifiedTinyForwardTest(unittest.TestCase):
    def test_sliding_prefill_and_decode(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps(tiny_bf16_config()))
            engine = tiny_engine(root)
            next_token = static_next_token(engine, [1, 2, 3, 4], 0)
            self.assertGreaterEqual(next_token, 0)
            self.assertLess(next_token, 128)
            decoded = static_next_token(engine, [next_token], 4)
            self.assertGreaterEqual(decoded, 0)
            self.assertLess(decoded, 128)


@unittest.skipUnless(
    MODEL_PATH and Path(MODEL_PATH).is_dir(),
    "GEMMA4_UNIFIED_MODEL_PATH must point at the released model directory",
)
class Gemma4UnifiedTextAlignmentTest(unittest.TestCase):
    def test_prompts_match_huggingface_golden(self):
        if not GOLDEN_PATH.is_file():
            self.skipTest(
                "text_golden.json is not available; generate it with the "
                "HuggingFace reference implementation first"
            )
        from infinilm.processors.gemma4_unified_processor import (
            Gemma4UnifiedProcessor,
        )

        prompts = json.loads(PROMPTS_PATH.read_text())["prompts"]
        golden = json.loads(GOLDEN_PATH.read_text())
        processor = Gemma4UnifiedProcessor(MODEL_PATH)
        tokenizer = processor.get_tokenizer()
        generation_config = json.loads(
            (Path(MODEL_PATH) / "generation_config.json").read_text()
        )
        eos_ids = generation_config.get("eos_token_id", [])
        if isinstance(eos_ids, int):
            eos_ids = [eos_ids]

        encoded = []
        max_cache_len = 0
        for entry in prompts:
            text = processor.apply_chat_template(
                [{"role": "user", "content": entry["prompt"]}],
                add_generation_prompt=True,
                tokenize=False,
            )
            token_ids = list(processor(text)["input_ids"])
            encoded.append((entry, token_ids))
            required = len(token_ids) + int(entry["max_new_tokens"]) + 8
            max_cache_len = max(max_cache_len, required)

        # FlashAttention's static paged-cache path requires a 256-aligned
        # cache page size.
        max_cache_len = ((max_cache_len + 255) // 256) * 256
        engine = InferEngine(
            model_path=MODEL_PATH,
            device=infinicore.device(DEVICE),
            distributed_config=DistConfig(1),
            cache_config=StaticKVCacheConfig(
                max_batch_size=1, max_cache_len=max_cache_len
            ),
            attention_backend="default",
        )
        load_model_state_dict_by_file(engine, MODEL_PATH, dtype=infinicore.bfloat16)
        exact_matches = 0
        for entry, prompt_ids in encoded:
            with self.subTest(prompt=entry["id"]):
                expected = golden["prompts"][entry["id"]]
                self.assertEqual(prompt_ids, expected["prompt_token_ids"])
                generated = []
                next_token = static_next_token(engine, prompt_ids, 0)
                for step in range(int(entry["max_new_tokens"])):
                    generated.append(next_token)
                    if next_token in eos_ids:
                        break
                    next_token = static_next_token(
                        engine,
                        [next_token],
                        len(prompt_ids) + step,
                    )
                if generated == expected["token_ids"]:
                    exact_matches += 1
                elif STRICT_ALIGNMENT:
                    self.fail(
                        f"{entry['id']}: generated {generated} does not match "
                        f"the reference {expected['token_ids']}"
                    )
                else:
                    self._check_near_tie_divergence(entry["id"], generated, expected)
                # Keep the tokenizer bound; useful when debugging a mismatch.
                self.assertIsNotNone(tokenizer)
        self.assertGreaterEqual(
            exact_matches,
            MIN_EXACT_MATCHES,
            f"only {exact_matches}/{len(encoded)} prompts matched exactly",
        )

    def _check_near_tie_divergence(self, prompt_id, generated, expected):
        """Allow a branch only when the reference itself is numerically tied.

        The golden file records the HuggingFace top-5 logits at each generated
        step. A mismatch is accepted only if it happens after a meaningful
        common prefix, InfiniLM's token was one of HuggingFace's top-5
        candidates, and HuggingFace's top-1/top-2 margin was within the bf16
        kernel-to-kernel noise measured for this model family.
        """
        expected_ids = expected["token_ids"]
        divergent = first_difference(generated, expected_ids)
        if divergent is None or divergent < MIN_COMMON_PREFIX:
            self.fail(
                f"{prompt_id}: generated {generated} does not match the "
                f"reference {expected_ids}"
            )
        top_ids = expected.get("top5_token_ids")
        top_logits = expected.get("top5_logits")
        if (
            not top_ids
            or not top_logits
            or divergent >= len(generated)
            or divergent >= len(top_ids)
        ):
            self.fail(f"{prompt_id}: no comparable top-k record at step {divergent}")
        if generated[divergent] not in top_ids[divergent]:
            self.fail(
                f"{prompt_id}: diverging token {generated[divergent]} is not "
                f"among the reference top-5 {top_ids[divergent]} at step "
                f"{divergent}"
            )
        margin = float(top_logits[divergent][0]) - float(top_logits[divergent][1])
        if margin > TIE_MARGIN:
            self.fail(
                f"{prompt_id}: diverges at step {divergent} with reference "
                f"top-1 margin {margin:.4f} > {TIE_MARGIN}"
            )
        if abs(len(generated) - len(expected_ids)) > 8:
            self.fail(
                f"{prompt_id}: divergence changes the generated length from "
                f"{len(expected_ids)} to {len(generated)}"
            )


if __name__ == "__main__":
    unittest.main()
