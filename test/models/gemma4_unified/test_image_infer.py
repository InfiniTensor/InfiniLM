# -*- coding: utf-8 -*-
"""gemma4_unified 图文推理测试（官方 §13.3 / §16.3：image + text 必测）。

- 确定性合成图（PIL 绘制，不依赖外部素材文件）经 data URI → processor → 引擎；
- 贪心解码、固定输出长度（ignore_eos=True, max_tokens=8）：验证图像块展开、
  视觉塔/投影/散射与解码循环端到端工作；
- prompt 中必须出现图像占位 token（图像通路生效的结构性证据）；
- 无 operator-level CPU fallback：设备/日志断言（§16.3）。

说明：合成图的"内容级"输出在 12B 上属分布外输入（台账 L14：实现方差放大），
内容级正确性证据以验收记录（官方评测包 image 0 failed + 白盒注入 bit-exact）为准，
本测试只做结构/链路级断言，不做内容断言。
"""

import _gemma4_unified_test_utils as utils

IMAGE_PROMPT = "Describe the image in one sentence."
MAX_NEW_TOKENS = 8


def test_image_chat_generates(gemma4_engine):
    utils.assert_runs_on_device(gemma4_engine)

    llm = gemma4_engine.llm
    image_token_id = getattr(llm.engine.processor, "image_token_id", None)
    assert image_token_id is not None, "processor 未提供 image_token_id"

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
        f"ignore_eos 固定长度解码应在 max_tokens 停止，实际 "
        f"finish_reason={result.finish_reason.value!r}"
    )
    generated_ids = list(result.outputs[0].token_ids)
    assert len(generated_ids) == MAX_NEW_TOKENS, (
        f"生成 token 数 {len(generated_ids)} != {MAX_NEW_TOKENS}"
    )

    prompt_token_ids = list(result.prompt_token_ids)
    span = utils.count_token(prompt_token_ids, image_token_id)
    assert span > 0, (
        "prompt 中未出现图像占位 token —— 图像通路未生效"
        f"（前 32 个 token：{prompt_token_ids[:32]}）"
    )
    assert isinstance(result.outputs[0].text, str)
