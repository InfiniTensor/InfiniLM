# -*- coding: utf-8 -*-
"""gemma4_unified image-text inference tests (official sections 13.3 / 16.3:
image + text is mandatory).

- A deterministic synthetic image (drawn with PIL; no external assets) goes
  through a data URI -> processor -> engine;
- Greedy decoding with a fixed output length (ignore_eos=True, max_tokens=8)
  verifies image-block expansion, the vision tower/projection/scatter and the
  decode loop end to end;
- The prompt must contain image placeholder tokens (structural evidence that
  the image path is active);
- No operator-level CPU fallback: device/log assertions (section 16.3).

Note: the "content-level" output for synthetic images is out-of-distribution
on the 12B (ledger L14: amplified implementation variance); content-level
correctness evidence lives in the acceptance records (official evaluation
package image 0 failed + white-box bit-exact injection). This test only makes
structural/plumbing-level assertions, not content assertions.
"""

import _gemma4_unified_test_utils as utils

IMAGE_PROMPT = "Describe the image in one sentence."
MAX_NEW_TOKENS = 8


def test_image_chat_generates(gemma4_engine):
    utils.assert_runs_on_device(gemma4_engine)

    llm = gemma4_engine.llm
    image_token_id = getattr(llm.engine.processor, "image_token_id", None)
    assert image_token_id is not None, "the processor did not provide image_token_id"

    png = utils.make_test_image_bytes()
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": utils.image_data_uri(png)},
                },
                {"type": "text", "text": IMAGE_PROMPT},
            ],
        }
    ]

    outputs = llm.chat(
        messages=messages,
        sampling_params=utils.greedy_params(max_tokens=MAX_NEW_TOKENS, ignore_eos=True),
        use_tqdm=False,
    )
    assert len(outputs) == 1
    result = outputs[0]
    assert result.finished
    assert result.finish_reason is not None
    assert result.finish_reason.value == "length", (
        f"fixed-length decoding with ignore_eos should stop at max_tokens, got "
        f"finish_reason={result.finish_reason.value!r}"
    )
    generated_ids = list(result.outputs[0].token_ids)
    assert len(generated_ids) == MAX_NEW_TOKENS, (
        f"generated token count {len(generated_ids)} != {MAX_NEW_TOKENS}"
    )

    prompt_token_ids = list(result.prompt_token_ids)
    span = utils.count_token(prompt_token_ids, image_token_id)
    assert span > 0, (
        "no image placeholder tokens in the prompt - the image path is not active"
        f"(first 32 tokens: {prompt_token_ids[:32]})"
    )
    assert isinstance(result.outputs[0].text, str)
