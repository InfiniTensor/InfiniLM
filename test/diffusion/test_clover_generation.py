"""Exercise the Clover generation loop using CPU logits for two-token blocks."""

from unittest.mock import Mock, call

import pytest
import torch
from infinilm.diffusion.clover import CloverGenerator

MASK_ID = 2
# Token 0 and token 1 tie, so each proposal has confidence exactly 0.5; every
# other token, the mask included, is impossible.
TIED = torch.tensor([[0.0, 0.0, -torch.inf, -torch.inf]])


def make_generator(*, block_size=2, threshold=0.5):
    """A generator whose model is a mock: only the Python loop runs."""
    generator = CloverGenerator.__new__(CloverGenerator)
    generator.engine = Mock(eos_token_id=[])
    generator.tokenizer = Mock()
    generator.tokenizer.apply_chat_template.return_value = [9]
    generator.cache_config = None
    generator.torch = torch
    generator.torch_device = "cpu"
    generator.block_size = block_size
    generator.mask_id = MASK_ID
    generator.max_context = 5 + block_size
    # The checkpoint's `denoising_config.threshold`, read by `__init__`.
    generator.threshold = threshold
    generator._logits = lambda value: value
    return generator


def answer_previews(generator, logits):
    """Answer every preview with `logits`; the prefill and replays return nothing."""
    generator._forward = Mock(
        side_effect=lambda *args, **kwargs: (
            {"logits": logits} if kwargs.get("preview") else None
        )
    )
    return generator._forward


def preview_count(forward):
    """How many previews a run took: one per denoising iteration."""
    return sum(1 for _, kwargs in forward.call_args_list if kwargs.get("preview"))


@pytest.mark.parametrize(
    ("eos", "tokens", "iterations"),
    [([], [1, 1, 1], [1, 1]), ([1], [], [1])],
)
def test_block_handoff_replays_only_when_another_block_follows(eos, tokens, iterations):
    generator = make_generator()
    generator.engine = Mock(eos_token_id=eos)

    # Every preview is confident about token 1, so each block resolves in one
    # step: a block is replayed only to prepare the next one, and the last
    # block - or a block that ends in EOS - is not replayed.
    confident = torch.tensor([[0.0, 10.0, 0.0, -torch.inf]] * 2)
    generator._forward = Mock(
        side_effect=[
            None,
            {"logits": confident},
            None,
            {"logits": confident},
        ]
    )
    result = generator.generate("prompt", max_new_tokens=3, threshold=0.5)
    expected = [
        call([9], 0),
        call([2, 2], 1, preview=True, expert_budget=False),
    ]
    if not eos:
        expected.extend(
            [
                call([1, 1], 1),
                call([2, 2], 3, preview=True, expert_budget=False),
            ]
        )
    assert generator._forward.call_args_list == expected
    assert result.iterations == iterations
    assert result.token_ids == tokens
    assert result.prompt_token_count == 1


def test_position_exactly_on_the_threshold_stays_masked():
    """A confidence equal to the threshold does not transfer, as in the reference.

    `test/diffusion/reference_logits.py` compares with `>`. With `>=`, every
    masked position sitting on the threshold is transferred in the first round.
    """
    generator = make_generator(block_size=8, threshold=0.5)
    forward = answer_previews(generator, TIED)

    generator.generate("prompt", max_new_tokens=8)

    # Nothing clears the threshold, so each round transfers only the fallback
    # position: 7 rounds leave one masked position, which the 8th resolves.
    assert preview_count(forward) == 8


def test_default_threshold_comes_from_the_checkpoint():
    """Without an argument the loop uses the checkpoint's denoising threshold."""
    generator = make_generator(threshold=0.25)
    forward = answer_previews(generator, TIED)

    generator.generate("prompt", max_new_tokens=2)

    # Confidence 0.5 clears the checkpoint's 0.25, but not the 0.95 the loop
    # used to hard-code: the block resolves in a single round.
    assert preview_count(forward) == 1
