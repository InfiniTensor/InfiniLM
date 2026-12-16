from functools import lru_cache


@lru_cache(maxsize=32)
def history(tok, length):
    if length < 0:
        raise ValueError("audio exceeds requested prompt length")
    lines = [
        f"第{i}次项目例会记录。负责人汇报了交付进度、测试安排和预算情况。请在星期五之前发出报告，下一次会议定于星期一上午九点。"
        for i in range(1, 180)
    ]
    head = tok.encode(
        "以下是之前的会议记录。\n" + "\n".join(lines), add_special_tokens=False
    )
    end = tok.encode(
        "\n以上为背景资料，请仅转写接下来的语音。\n", add_special_tokens=False
    )
    assert len(end) <= length <= len(head)
    return head[: length - len(end)] + end
