"""Regression tests for streaming tool-call parsing of long parameter blocks.

A tool call whose parameter value streams in many small chunks used to be
quadratic: every chunk re-scanned the entire accumulated buffer with a
`.*?`-based regex and a full-buffer `str.find`, even before the closing marker
had arrived. These tests pin the linear behaviour while keeping the parsed
result identical.
"""

import time

import pytest
from test_agent_protocol import (  # noqa: F401 - reuse verified wires/helpers
    WIRES,
    ToolCallParser,
    parsers,
    prepared,
    protocol,
)

_PARAM_PARSERS = [p for p in WIRES if p in parsers._PARAMETER_BLOCKS]


@pytest.mark.parametrize("parser_name", _PARAM_PARSERS)
def test_long_parameter_stream_is_linear_and_correct(parser_name):
    """A long parameter streamed one char at a time must parse correctly and
    must stay fast. Before the fix this was O(n^2): 8000 streamed bytes took
    ~1s and doubled on every length increase; after the fix it is linear."""
    _, schemas, _ = prepared()
    wire = WIRES[parser_name]

    # "123" is the string-typed label parameter in every parameter-based
    # fixture (see test_agent_protocol.WIRES), so a long letter value stays
    # schema-valid. Formats without a parameter regex are excluded above.
    long_value = "x" * 8000
    assert "123" in wire, parser_name
    wire = wire.replace("123", long_value, 1)

    parser_obj = ToolCallParser(schemas, thinking=False, parser=parser_name)
    started = time.monotonic()
    events = []
    for ch in wire:
        events += parser_obj.feed(ch)
    events += parser_obj.feed("", final=True, finish_reason="stop")
    elapsed = time.monotonic() - started

    message = protocol.collect_message(events)
    assert len(message["tool_calls"]) == 1
    assert message["tool_calls"][0]["function"]["name"] == "compute"
    assert message["tool_calls"][0]["function"]["arguments"]
    assert long_value in message["tool_calls"][0]["function"]["arguments"]

    # ~0.02s after the fix vs ~1s before it for the same input; a generous
    # ceiling keeps the test stable across machines while catching a
    # regression back to quadratic behaviour.
    assert elapsed < 0.5, "streaming a %d-char value took %.3fs (expected linear)" % (
        len(long_value),
        elapsed,
    )


def test_marker_split_across_chunks_is_still_detected():
    """The incremental end-marker search overlaps by one marker length so a
    marker delivered across two feeds is not missed."""
    _, schemas, _ = prepared()
    parser_obj = ToolCallParser(schemas, thinking=False, parser="qwen3_coder")
    wire = WIRES["qwen3_coder"]
    cut = wire.index("</tool_call>") + 3  # split inside the closing marker
    events = []
    events += parser_obj.feed(wire[:cut])
    events += parser_obj.feed(wire[cut:])
    events += parser_obj.feed("", final=True, finish_reason="stop")
    message = protocol.collect_message(events)
    assert len(message["tool_calls"]) == 1
    assert message["tool_calls"][0]["function"]["name"] == "compute"


def test_two_calls_in_one_stream_after_refresh():
    """The end-marker cursor is reset for each tool call, so two consecutive
    calls in one buffer both parse."""
    _, schemas, _ = prepared()
    parser_obj = ToolCallParser(schemas, thinking=False, parser="qwen3_coder")
    wire = WIRES["qwen3_coder"]
    events = []
    for ch in wire + wire:
        events += parser_obj.feed(ch)
    events += parser_obj.feed("", final=True, finish_reason="stop")
    message = protocol.collect_message(events)
    assert len(message["tool_calls"]) == 2
