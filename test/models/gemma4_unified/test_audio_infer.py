# -*- coding: utf-8 -*-
"""gemma4_unified 音频推理测试（官方 §13.4 / §16.3：audio + text 必测）。

- 确定性合成音频（440 Hz 正弦，16 kHz 单声道 16-bit PCM WAV；stdlib 生成，
  不依赖 ffmpeg / 外部素材）经 data URI → processor（640 采样/帧）→ 引擎；
- 贪心解码、固定输出长度（ignore_eos=True, max_tokens=8）：验证音频块展开、
  音频投影/散射与解码循环端到端工作；
- prompt 中音频占位 token 数必须等于 ceil(samples/640)（音频通路生效的结构性证据）；
- 无 operator-level CPU fallback：设备/日志断言（§16.3）。

说明：合成正弦属分布外输入（台账 L14），本测试只做结构/链路级断言；
内容级正确性证据以验收记录（官方评测包 audio 0 failed + 44.1kHz MP3 真实转录）为准。
"""

import _gemma4_unified_test_utils as utils

AUDIO_PROMPT = "Transcribe the audio."
AUDIO_SECONDS = 1.0
MAX_NEW_TOKENS = 8


def test_audio_chat_generates(gemma4_engine):
    utils.assert_runs_on_device(gemma4_engine)

    llm = gemma4_engine.llm
    audio_token_id = getattr(llm.engine.processor, "audio_token_id", None)
    assert audio_token_id is not None, "processor 未提供 audio_token_id"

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
        f"ignore_eos 固定长度解码应在 max_tokens 停止，实际 "
        f"finish_reason={result.finish_reason.value!r}"
    )
    generated_ids = list(result.outputs[0].token_ids)
    assert len(generated_ids) == MAX_NEW_TOKENS

    prompt_token_ids = list(result.prompt_token_ids)
    span = utils.count_token(prompt_token_ids, audio_token_id)
    expected_frames = utils.audio_token_frames(AUDIO_SECONDS)
    assert span == expected_frames, (
        f"音频占位 token 数 {span} != 期望帧数 {expected_frames}"
        f"（{AUDIO_SECONDS}s @ 16kHz / 640 采样每帧）"
    )
