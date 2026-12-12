# -*- coding: utf-8 -*-
"""gemma4_unified audio inference tests (official sections 13.4 / 16.3:
audio + text is mandatory).

- Deterministic synthetic audio (440 Hz sine, 16 kHz mono 16-bit PCM WAV;
  generated with the stdlib, no ffmpeg or external assets) goes through a
  data URI -> processor (640 samples per frame) -> engine;
- Greedy decoding with a fixed output length (ignore_eos=True, max_tokens=8)
  verifies audio-block expansion, the audio projection/scatter and the decode
  loop end to end;
- The audio placeholder token count in the prompt must equal
  ceil(samples/640) (structural evidence that the audio path is active);
- No operator-level CPU fallback: device/log assertions (section 16.3).

Note: synthetic sine waves are out-of-distribution input (ledger L14); this
test only makes structural/plumbing-level assertions. Content-level
correctness evidence lives in the acceptance records (official evaluation
package audio 0 failed + 44.1kHz MP3 real transcription).
"""

import _gemma4_unified_test_utils as utils

AUDIO_PROMPT = "Transcribe the audio."
AUDIO_SECONDS = 1.0
MAX_NEW_TOKENS = 8


def test_audio_chat_generates(gemma4_engine):
    utils.assert_runs_on_device(gemma4_engine)

    llm = gemma4_engine.llm
    audio_token_id = getattr(llm.engine.processor, "audio_token_id", None)
    assert audio_token_id is not None, "the processor did not provide audio_token_id"

    wav = utils.make_test_wav_bytes(seconds=AUDIO_SECONDS)
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "audio_url",
                    "audio_url": {"url": utils.wav_data_uri(wav)},
                },
                {"type": "text", "text": AUDIO_PROMPT},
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
    assert len(generated_ids) == MAX_NEW_TOKENS

    prompt_token_ids = list(result.prompt_token_ids)
    span = utils.count_token(prompt_token_ids, audio_token_id)
    expected_frames = utils.audio_token_frames(AUDIO_SECONDS)
    assert span == expected_frames, (
        f"audio placeholder token count {span} != expected frames {expected_frames}"
        f"({AUDIO_SECONDS}s @ 16kHz / 640 samples per frame)"
    )
