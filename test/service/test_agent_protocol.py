"""Protocol and real HTTP-route tests; fake inference is explicitly scoped here."""

import ast
import asyncio
import copy
import importlib.util
import json
import sys
import types
from enum import Enum
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from jinja2 import Environment

SERVER = Path(__file__).resolve().parents[2] / "python/infinilm/server"


def load_module(name, path, stubs=None):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    if stubs is None:
        spec.loader.exec_module(module)
    else:
        with patch.dict(sys.modules, {name: module, **stubs}):
            spec.loader.exec_module(module)
    return module


history_encoding = load_module(
    "history_encoding_under_test", SERVER.parent / "processors/history_encoding.py"
)
protocol = load_module("agent_protocol_under_test", SERVER / "agent_protocol.py")
parsers = load_module(
    "infinilm.server.tool_parsers",
    SERVER / "tool_parsers/__init__.py",
    {
        "infinilm": types.ModuleType("infinilm"),
        "infinilm.server": types.ModuleType("infinilm.server"),
        "infinilm.server.agent_protocol": protocol,
    },
)
ToolCallParser = parsers.ToolCallParser
Error = protocol.AgentProtocolError
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "compute",
            "parameters": {
                "type": "object",
                "properties": {
                    "n": {"type": "integer"},
                    "label": {"type": "string"},
                    "options": {"type": "object"},
                },
                "required": ["n", "label"],
                "additionalProperties": False,
            },
        },
    }
]
XML = "<tool_call>\n<function=compute>\n<parameter=n>\n42\n</parameter>\n<parameter=label>\n123\n</parameter>\n</function>\n</tool_call>"


JSON_CALL = {"name": "compute", "arguments": {"n": 42, "label": "123"}}
WIRES = {
    "qwen3_coder": XML,
    "hermes": "<tool_call>" + json.dumps(JSON_CALL) + "</tool_call>",
    "llama3_json": "<|python_tag|>"
    + json.dumps({"name": "compute", "parameters": JSON_CALL["arguments"]}),
    "mistral": "[TOOL_CALLS]" + json.dumps([JSON_CALL]),
    "minicpm5": '<function name="compute"><param name="n">42</param><param name="label">123</param></function>',
    "glm5": "<tool_call>compute<arg_key>n</arg_key><arg_value>42</arg_value><arg_key>label</arg_key><arg_value>123</arg_value></tool_call>",
    "deepseek_v4": '<｜DSML｜tool_calls><｜DSML｜invoke name="compute"><｜DSML｜parameter name="n" string="false">42</｜DSML｜parameter><｜DSML｜parameter name="label" string="true">123</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>',
    "kimi_k3": '<|open|>tools<|sep|><|open|>call tool="compute" index="1"<|sep|><|open|>argument key="n" type="number"<|sep|>42<|close|>argument<|sep|><|open|>argument key="label" type="string"<|sep|>123<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|>',
}


def prepared(**fields):
    return protocol.prepare_agent_request(
        dict(messages=[{"role": "user", "content": "compute"}], tools=TOOLS, **fields),
        "qwen3_coder",
    )


def tool_history(function_name="compute", **result_fields):
    return [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_first",
                    "type": "function",
                    "function": {"name": function_name, "arguments": "{}"},
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_first",
            "content": "42",
            **result_fields,
        },
    ]


def post_chat(client, **fields):
    return client.post(
        "/v1/chat/completions",
        json={"messages": [{"role": "user", "content": "compute"}], **fields},
    )


def sse_chunks(response):
    return [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]


def read_completion(response):
    assert response.status_code == 200, response.text
    if response.headers["content-type"].startswith("text/event-stream"):
        chunks = sse_chunks(response)
        assert not any("error" in chunk for chunk in chunks)
        assert response.text.count("data: [DONE]") == 1
        choices = [c["choices"][0] for c in chunks if c.get("choices")]
        return (
            protocol.collect_message([c["delta"] for c in choices]),
            choices[-1]["finish_reason"],
            chunks[-1].get("usage"),
        )
    body = response.json()
    return (
        body["choices"][0]["message"],
        body["choices"][0]["finish_reason"],
        body.get("usage"),
    )


def tools_with(**fields):
    tools = copy.deepcopy(TOOLS)
    tools[0]["function"].update(fields)
    return tools


NATIVE_FIXTURES = json.loads(
    (Path(__file__).parent / "fixtures/native_tool_calls.json").read_text(
        encoding="utf-8"
    )
)["cases"]


@pytest.mark.parametrize("case", NATIVE_FIXTURES, ids=lambda case: case["name"])
@pytest.mark.parametrize("stream", [False, True])
def test_pinned_native_template_contracts(case, stream):
    client, _ = make_client(case["wire"], parser=case["parser"])
    message, finish, _ = read_completion(
        post_chat(
            client, tools=tools_with(parameters=case["parameters"]), stream=stream
        )
    )
    assert finish == "tool_calls"
    assert (
        json.loads(message["tool_calls"][0]["function"]["arguments"])
        == case["arguments"]
    )


@pytest.mark.parametrize(
    "literal",
    ["(1, 2)", "{1, 2}", "{1: 'value'}", "b'bytes'", "__import__('os').getcwd()"],
)
def test_minicpm_literals_reject_non_json_values(literal):
    with pytest.raises(ValueError):
        parsers._xml_value(literal, "minicpm5")


def test_cli_parser_names_match_formats_without_importing_server():
    tree = ast.parse((SERVER.parent / "base_config.py").read_text(encoding="utf-8"))
    option = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "--tool-call-parser"
    )
    choices = next(field.value for field in option.keywords if field.arg == "choices")
    assert set(ast.literal_eval(choices)) == {"none", *parsers.TOOL_CALL_FORMATS}


@pytest.mark.parametrize("parser_name", WIRES)
def test_stream_protocol_across_boundaries(parser_name):
    _, schemas, _ = prepared()
    wire = WIRES[parser_name] * 2
    if parser_name in ("mistral", "llama3_json"):
        wire = parsers.TOOL_CALL_FORMATS[parser_name][0] + json.dumps(
            [JSON_CALL, JSON_CALL]
        )
    if parser_name == "kimi_k3":
        start, end = parsers.TOOL_CALL_FORMATS[parser_name]
        call = WIRES[parser_name][len(start) : -len(end)]
        wire = start + call + call.replace('index="1"', 'index="2"') + end
        text = "<|open|>think<|sep|>reason<|close|>think<|sep|>\nanswer\n" + wire
    else:
        text = "<think>reason</think>\nanswer\n" + wire
    partitions = [list(text)] + [[text[:i], text[i:]] for i in range(len(text) + 1)]
    for parts in partitions:
        parser = ToolCallParser(schemas, thinking=False, parser=parser_name)
        events = []
        for part in parts:
            events.extend(parser.feed(part))
        message = protocol.collect_message(events + parser.feed("", final=True))
        assert message["reasoning_content"] == "reason"
        assert message["content"] == "\nanswer\n"
        calls = message["tool_calls"]
        assert len(calls) == 2 and len({c["id"] for c in calls}) == 2
        assert all(
            json.loads(c["function"]["arguments"]) == {"n": 42, "label": "123"}
            for c in calls
        )
    assert parser.finish_reason("stop") == "tool_calls"
    assert parser.finish_reason("length") == "length"


@pytest.mark.parametrize(
    "text",
    [
        XML.replace("compute", "missing"),
        XML.replace("42", "oops"),
        XML.replace("<parameter=n>", "<parameter=unknown>"),
        XML.replace("</function>", "garbage</function>"),
        XML.replace(
            "</function>", '<parameter=options>{"x":NaN}</parameter></function>'
        ),
    ],
    ids=[
        "unknown-tool",
        "wrong-type",
        "extra-parameter",
        "malformed-xml",
        "nonfinite-json",
    ],
)
def test_invalid_output_is_not_executable(text):
    _, schemas, _ = prepared()
    with pytest.raises(Error):
        ToolCallParser(schemas, thinking=False).feed(text, final=True)


def test_tool_choice_and_parallel_contract():
    data, schemas, _ = prepared(tool_choice="none")
    assert schemas == {} and not data["chat_template_kwargs"]["tools"]
    _, schemas, choice = prepared(
        tool_choice={"type": "function", "function": {"name": "compute"}}
    )
    assert choice == "required" and list(schemas) == ["compute"]
    with pytest.raises(Error):
        ToolCallParser(schemas, thinking=False, choice="required").feed(
            "answer", final=True
        )
    with pytest.raises(Error):
        ToolCallParser(schemas, thinking=False, parallel=False).feed(
            XML + XML, final=True
        )
    with pytest.raises(Error):
        ToolCallParser(schemas, thinking=True).feed(XML, final=True)


@pytest.mark.parametrize(
    "fields",
    [
        {"tools": {}},
        {"stream": "false"},
        {"stream_options": {"include_usage": "false"}},
        {"tool_choice": {"type": "function", "function": {"name": "missing"}}},
        {"chat_template_kwargs": {"tools": []}},
        {"tools": tools_with(strict=True)},
        {"tools": tools_with(parameters={"$ref": "https://example.org/schema"})},
    ],
    ids=[
        "falsy-tools",
        "stream-type",
        "usage-type",
        "unavailable-tool",
        "nested-tools",
        "strict",
        "remote-ref",
    ],
)
def test_invalid_tool_requests(fields):
    with pytest.raises(Error):
        protocol.prepare_agent_request({"tools": TOOLS, **fields}, "qwen3_coder")


@pytest.mark.parametrize(
    "messages",
    [
        tool_history()[1:],
        tool_history()[:1],
        tool_history(name="other"),
        tool_history() * 2,
        tool_history(None),
        tool_history("bad name"),
        [{"role": "assistant", "tool_calls": {}}],
    ],
    ids=[
        "orphan-result",
        "missing-result",
        "wrong-name",
        "duplicate-id",
        "missing-name",
        "invalid-name",
        "falsy-calls",
    ],
)
def test_invalid_tool_history(messages):
    with pytest.raises(Error):
        protocol.prepare_agent_request(
            {"messages": messages, "tools": TOOLS}, "qwen3_coder"
        )


@pytest.mark.parametrize(
    "spec",
    [
        {"enum": ["123"]},
        {"anyOf": [{"$ref": "#/$defs/alias"}, {"type": "null"}]},
    ],
    ids=["enum", "union-with-rooted-ref-chain"],
)
def test_string_parameter_schema_integration(spec):
    _, schemas, _ = prepared()
    schemas["compute"]["$defs"] = {
        "label": {"type": "string"},
        "alias": {"$ref": "#/$defs/label"},
    }
    schemas["compute"]["properties"]["label"] = spec
    message = protocol.collect_message(
        ToolCallParser(schemas, thinking=False).feed(XML, final=True)
    )
    assert (
        json.loads(message["tool_calls"][0]["function"]["arguments"])["label"] == "123"
    )


@pytest.mark.parametrize(
    "schema",
    [
        {"properties": {"label": {"$ref": "#/$defs/missing"}}},
        {"$ref": "#/default", "default": {"$ref": "https://example.invalid/schema"}},
    ],
)
def test_unresolved_parameter_reference_is_a_protocol_error(schema):
    with pytest.raises(Error):
        ToolCallParser({"compute": schema}).feed(XML, final=True)


@pytest.mark.parametrize(
    "shape",
    [
        "root-ref",
        "allOf",
        "additional-properties",
        "const",
        "enum",
        "anyOf",
        "oneOf",
        "conditional",
        "property-resource",
        "untyped-nested",
        "global-preference",
    ],
)
def test_xml_object_schema_string_coercion(shape):
    base = copy.deepcopy(TOOLS[0]["function"]["parameters"])
    if shape == "root-ref":
        schema = {"$ref": "#/$defs/Args", "$defs": {"Args": base}}
    elif shape == "allOf":
        schema = {"allOf": [base]}
    elif shape == "additional-properties":
        schema = {
            "type": "object",
            "properties": {"n": {"type": "integer"}},
            "additionalProperties": {"type": "string"},
            "required": ["n", "label"],
        }
    elif shape in {"const", "enum"}:
        expected = {"n": 42, "label": "123"}
        schema = {shape: [expected] if shape == "enum" else expected}
    elif shape == "conditional":
        schema = {
            "properties": {"n": {"type": "integer"}},
            "if": {"properties": {"label": {"type": "integer"}}},
            "then": {"required": ["absent"]},
            "else": {"properties": {"label": {"type": "string"}}},
        }
    elif shape == "property-resource":
        schema = {
            "properties": {
                "n": {"type": "integer"},
                "label": {
                    "$id": "urn:infinilm:label",
                    "$defs": {"S": {"type": "string"}},
                    "$ref": "#/$defs/S",
                },
            }
        }
    elif shape == "untyped-nested":
        schema = {
            "allOf": [
                {
                    "properties": {
                        "n": {"type": "integer"},
                        "label": {"properties": {"nested": {"type": "string"}}},
                    }
                }
            ]
        }
    elif shape == "global-preference":
        schema = {
            "properties": {
                "n": {"type": "integer"},
                "label": {"type": ["string", "integer"]},
            },
            "allOf": [{"properties": {"label": {"type": "integer"}}}],
        }
    else:
        schema = {
            shape: [
                {
                    "properties": {
                        "n": {"type": "string"},
                        "label": {"type": "integer"},
                    },
                    "required": ["absent"],
                },
                {"properties": {"n": {"type": "integer"}, "label": {"type": "string"}}},
            ]
        }
    wire = XML
    expected_args = {"n": 42, "label": "123"}
    if shape == "untyped-nested":
        wire = wire.replace("123", '{"nested":123}')
        expected_args["label"] = '{"nested":123}'
    elif shape == "global-preference":
        expected_args["label"] = 123
    message = protocol.collect_message(
        ToolCallParser({"compute": schema}).feed(wire, final=True)
    )
    args = json.loads(message["tool_calls"][0]["function"]["arguments"])
    assert args == expected_args and type(args["n"]) is int


def test_arbitrary_precision_integer_arguments():
    _, schemas, _ = prepared()
    value = 10**400
    message = protocol.collect_message(
        ToolCallParser(schemas, thinking=False).feed(
            XML.replace("42", str(value)), final=True
        )
    )
    assert json.loads(message["tool_calls"][0]["function"]["arguments"])["n"] == value


@pytest.mark.parametrize(
    "value,kind,expected",
    [
        (True, "boolean", True),
        (False, "boolean", False),
        (None, "null", None),
        (None, ["string", "null"], None),
        ("None", "string", "None"),
        ({"enabled": True, "value": None}, "object", {"enabled": True, "value": None}),
    ],
)
def test_qwen_template_scalar_roundtrip(value, kind, expected):
    # Match the scalar/container rendering contract of Qwen's official templates.
    template = Environment().from_string(
        "<tool_call><function=probe><parameter=value>\n"
        "{{ value | tojson if value is mapping or (value is sequence and value is not string) else value | string }}"
        "\n</parameter></function></tool_call>"
    )
    schema = {"properties": {"value": {"type": kind}}}
    message = protocol.collect_message(
        ToolCallParser({"probe": schema}).feed(template.render(value=value), final=True)
    )
    actual = json.loads(message["tool_calls"][0]["function"]["arguments"])["value"]
    assert actual == expected and type(actual) is type(expected)


@pytest.mark.parametrize("shape", ["anyOf", "oneOf"])
@pytest.mark.parametrize("stream", [False, True])
def test_qwen_native_scalar_precedence_in_schema_branches(shape, stream):
    schema = {
        shape: [
            {
                "type": "object",
                "properties": {
                    "cursor": {"type": ["string", "null"]},
                    "query": {"type": "string"},
                },
                "required": ["cursor", "query"],
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {"id": {"type": "string"}},
                "required": ["id"],
                "additionalProperties": False,
            },
        ]
    }
    wire = "<tool_call><function=compute><parameter=cursor>None</parameter><parameter=query>123</parameter></function></tool_call>"
    client, _ = make_client(wire)
    message, finish, _ = read_completion(
        post_chat(client, tools=tools_with(parameters=schema), stream=stream)
    )
    assert finish == "tool_calls"
    assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {
        "cursor": None,
        "query": "123",
    }


@pytest.mark.parametrize("stream", [False, True])
def test_explicit_types_prune_unrelated_xml_alternatives(stream):
    expected = {"pattern": "None", **{f"n{i}": i for i in range(8)}}
    schema = {
        "type": "object",
        "properties": {
            key: {"type": "string" if key == "pattern" else "integer"}
            for key in expected
        },
        "required": list(expected),
        "additionalProperties": False,
    }
    wire = (
        "<tool_call><function=compute>"
        + "".join(
            f"<parameter={key}>{value}</parameter>" for key, value in expected.items()
        )
        + "</function></tool_call>"
    )
    checks = []
    create_validator = parsers.schema_validator

    def counted_validator(schema):
        validator = create_validator(schema)

        def iter_errors(candidate):
            checks.append(candidate.copy())
            return validator.iter_errors(candidate)

        return types.SimpleNamespace(
            iter_errors=iter_errors, evolve=validator.evolve, is_type=validator.is_type
        )

    client, _ = make_client(wire)
    with patch.object(parsers, "schema_validator", side_effect=counted_validator):
        message, finish, _ = read_completion(
            post_chat(client, tools=tools_with(parameters=schema), stream=stream)
        )
    assert finish == "tool_calls"
    assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == expected
    assert len(checks) == 1


@pytest.mark.parametrize("parser", ["qwen3_coder", "glm5"])
@pytest.mark.parametrize("stream", [False, True])
def test_xml_literal_tool_close_inside_parameter(parser, stream):
    text = 'print("</tool_call>")'
    client, _ = make_client(WIRES[parser].replace("123", text), parser=parser)
    message, finish, _ = read_completion(post_chat(client, tools=TOOLS, stream=stream))
    assert finish == "tool_calls"
    assert (
        json.loads(message["tool_calls"][0]["function"]["arguments"])["label"] == text
    )


@pytest.mark.parametrize("path", ["scripts/test_perf.py", "test/service/request.py"])
@pytest.mark.parametrize("content", [True, False])
def test_benchmark_clocks_ignore_metadata(path, content, capsys):
    tree = ast.parse((SERVER.parents[2] / path).read_text(encoding="utf-8"))
    method = next(
        node
        for node in tree.body
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "benchmark_user"
    )
    now = [100.0]

    async def stream():
        for timestamp, choices in [
            (
                0.01,
                [
                    types.SimpleNamespace(
                        delta=types.SimpleNamespace(content=None), finish_reason=None
                    )
                ],
            ),
            (0.04, []),
        ] + [
            (
                timestamp,
                [
                    types.SimpleNamespace(
                        delta=types.SimpleNamespace(content=value if content else None),
                        finish_reason=reason,
                    )
                ],
            )
            for timestamp, value, reason in [
                (0.08, "a", None),
                (0.09, "b", None),
                (0.10, None, "stop"),
            ]
        ]:
            now[0] = 100.0 + timestamp
            yield types.SimpleNamespace(choices=choices)

    async def create(**kwargs):
        return stream()

    namespace = dict(
        time=types.SimpleNamespace(time=lambda: now[0]),
        PROMPTS=["hi"],
        MODEL="model",
        random=types.SimpleNamespace(choice=lambda values: values[0]),
    )
    exec(compile(ast.Module(body=[method], type_ignores=[]), path, "exec"), namespace)
    client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create))
    )
    if path.startswith("scripts/"):
        queue, results = asyncio.Queue(), []
        queue.put_nowait(1)
        queue.put_nowait(None)
        asyncio.run(
            namespace["benchmark_user"](
                client, asyncio.Semaphore(1), queue, results, 0, False
            )
        )
        assert len(results) == 1
        assert results[0][0] == (2 if content else 0)
        assert (
            results[0][3] == pytest.approx(0.08) if content else results[0][3] is None
        )
    else:
        asyncio.run(namespace["benchmark_user"](client, [], "model"))
        output = capsys.readouterr().out
        assert "❌" not in output
        assert ("TTFT: 0.080s" if content else "TTFT: N/A") in output
        assert ("ITL: 20.00 ms" if content else "ITL: N/A") in output


class FinishReason(Enum):
    EOS_TOKEN = "eos_token"
    STOP_STRING = "stop_string"
    CANCELED = "canceled"
    ERROR = "error"
    TIMEOUT = "timeout"
    LENGTH = "length"


class FakeRequest:
    finish_reason = FinishReason.EOS_TOKEN

    def is_finished(self):
        return True

    def get_prompt_length(self):
        return 12

    def get_num_generated_tokens(self):
        return 5

    def get_total_length(self):
        return 17


class FakeEngine:
    def __init__(self, text):
        self.text = text
        self.requests = []
        self.prompt = ""
        self.finish_reason = FinishReason.EOS_TOKEN

    def add_chat_request(self, **kwargs):
        self.requests.append(kwargs)
        request = FakeRequest()
        request.prompt = self.prompt
        request.finish_reason = self.finish_reason
        return request

    add_request = add_chat_request

    async def stream_request(self, *args, **kwargs):
        for char in self.text:
            yield types.SimpleNamespace(
                token_text=char, finished=False, finish_reason=None
            )
        yield types.SimpleNamespace(
            token_text="", finished=True, finish_reason=self.finish_reason
        )


def make_client(text=XML, parser="qwen3_coder"):
    stubs = {}
    for name in [
        "infinilm",
        "infinilm.base_config",
        "infinilm.config",
        "infinilm.llm",
        "infinilm.moe_config",
        "infinilm.server",
    ]:
        stubs[name] = types.ModuleType(name)
    stubs["infinilm._v4_profile"] = types.SimpleNamespace(PROFILE="")
    stubs["infinilm.base_config"].BaseConfig = object
    stubs["infinilm.config"].KVTransferConfig = object
    stubs["infinilm.llm"].AsyncLLMEngine = object
    stubs["infinilm.llm"].FinishReason = FinishReason
    stubs["infinilm.llm"].SamplingParams = lambda **kw: kw

    # The server imports RequestBudgetError from infinilm.llm.request.
    # Stub BOTH module names with one shared module: "infinilm.llm" must
    # carry __path__ so the submodule import resolves, and the request
    # module must expose the class. A fresh ValueError subclass (unrelated
    # to AgentProtocolError's builtin-ValueError base) keeps protocol
    # errors OUT of the 400 clause; the harness never exercises the real
    # budget path.
    class RequestBudgetError(ValueError):
        pass

    llm_stub = types.ModuleType("infinilm.llm")
    llm_stub.__path__ = []  # mark as package so submodule imports resolve
    llm_stub.AsyncLLMEngine = object
    llm_stub.FinishReason = FinishReason
    llm_stub.SamplingParams = lambda **kw: kw
    llm_stub.RequestBudgetError = RequestBudgetError
    stubs["infinilm.llm"] = llm_stub
    stubs["infinilm.llm.request"] = llm_stub
    stubs["infinilm.moe_config"].configure_moe_ep_backend = lambda *a: None
    stubs["infinilm.server.agent_protocol"] = protocol
    stubs["infinilm.server.tool_parsers"] = parsers
    module = load_module(
        "inference_server_under_test", SERVER / "inference_server.py", stubs
    )
    server = module.InferenceServer("/models/Qwen3.8-27B", tool_call_parser=parser)
    server.engine = FakeEngine(text)
    app = FastAPI()
    server._register_routes(app)
    return TestClient(app), server


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("parser_name", WIRES)
def test_http_tool_call_and_history_replay(stream, parser_name):
    client, server = make_client(WIRES[parser_name], parser=parser_name)
    # XML formats share type inference; exercise root schemas through every route.
    tools = TOOLS
    if parser_name in {"qwen3_coder", "minicpm5", "glm5"}:
        tools = tools_with(
            parameters={
                "$ref": "#/$defs/Args",
                "$defs": {"Args": TOOLS[0]["function"]["parameters"]},
            }
        )
    body = {
        "messages": [{"role": "user", "content": "compute"}],
        "tools": tools,
        "stream": stream,
        "max_completion_tokens": 7,
        "chat_template_kwargs": {"enable_thinking": False},
        "stream_options": {"include_usage": True},
    }
    response = post_chat(client, **body)
    message, finish, usage = read_completion(response)
    assert finish == "tool_calls" and usage["total_tokens"] == 17
    assert (
        json.loads(message["tool_calls"][0]["function"]["arguments"])
        == JSON_CALL["arguments"]
    )
    assert server.engine.requests[0]["chat_template_kwargs"]["tools"] == tools
    assert server.engine.requests[0]["sampling_params"]["max_tokens"] == 7
    call_id = message["tool_calls"][0]["id"]
    body["messages"] += [
        message,
        {"role": "tool", "tool_call_id": call_id, "content": "42"},
    ]
    server.engine.text = "The result is 42."
    response = post_chat(client, **dict(body, stream=False))
    assert response.json()["choices"][0]["message"]["content"] == "The result is 42."
    replay = server.engine.requests[-1]["messages"]
    assert replay[1]["tool_calls"][0]["function"]["arguments"]["n"] == 42
    assert replay[1]["tool_calls"][0]["id"] == call_id
    assert replay[2]["name"] == "compute" and replay[2]["tool_call_id"] == call_id


@pytest.mark.parametrize("stream", [False, True])
def test_glm_named_choice_keeps_task_tools_but_rejects_other_calls(stream):
    tools = TOOLS + tools_with(name="other")
    fields = {
        "tools": tools,
        "tool_choice": {"type": "function", "function": {"name": "compute"}},
        "stream": stream,
    }
    original = copy.deepcopy(fields)
    client, server = make_client(WIRES["glm5"], parser="glm5")
    response = post_chat(client, **fields)
    assert response.status_code == 200 and "tool_calls" in response.text
    assert server.engine.requests[-1]["chat_template_kwargs"]["tools"] == tools
    assert fields == original
    server.engine.text = WIRES["glm5"].replace("compute", "other")
    response = post_chat(client, **fields)
    if stream:
        assert "invalid_model_output" in response.text
        assert '"tool_calls"' not in response.text
    else:
        assert response.status_code == 502
    prepared_data, _, _ = protocol.prepare_agent_request(
        {"messages": [], **fields}, "qwen3_coder"
    )
    assert prepared_data["chat_template_kwargs"]["tools"] == TOOLS


@pytest.mark.parametrize("stream", [False, True])
def test_timeout_is_an_error_and_preserves_abort_reason(stream):
    client, server = make_client()
    engine = server.engine
    original_add = engine.add_chat_request
    original_stream = engine.stream_request
    aborted = []

    def add_pending(**kwargs):
        req = original_add(**kwargs)
        req.finish_reason = None
        req.is_finished = lambda: False
        return req

    async def timeout(*args, **kwargs):
        yield types.SimpleNamespace(
            token_text="", finished=True, finish_reason=FinishReason.TIMEOUT
        )

    engine.add_chat_request = add_pending
    engine.stream_request = timeout
    engine.add_aborted_req = lambda req, reason: aborted.append(reason)
    response = post_chat(client, tools=TOOLS, tool_choice="required", stream=stream)
    if stream:
        chunks = sse_chunks(response)
        assert any(c.get("error", {}).get("type") == "timeout_error" for c in chunks)
        assert chunks[-1]["choices"][0]["finish_reason"] == "timeout"
        assert '"tool_calls"' not in response.text
        assert response.text.count("data: [DONE]") == 1
    else:
        assert response.status_code == 504
        assert response.json()["error"]["type"] == "timeout_error"
        assert "choices" not in response.json()
    assert aborted and all(reason == FinishReason.TIMEOUT for reason in aborted)
    engine.add_chat_request = original_add
    engine.stream_request = original_stream
    engine.text = "recovered"
    response = post_chat(client)
    assert response.json()["choices"][0]["message"]["content"] == "recovered"


@pytest.mark.parametrize(
    "parser,fields",
    [
        ("none", {"tools": TOOLS}),
        ("qwen3_coder", {"tools": TOOLS, "tool_choice": "invalid"}),
    ],
)
def test_http_rejects_requests_before_sse(parser, fields):
    client, server = make_client(parser=parser)
    response = post_chat(client, stream=True, **fields)
    assert response.status_code == 400
    assert not server.engine.requests


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("parser_name", WIRES)
def test_http_truncated_model_output(stream, parser_name):
    client, server = make_client(WIRES[parser_name][:-4], parser=parser_name)
    server.engine.finish_reason = FinishReason.LENGTH
    response = post_chat(
        client,
        tools=TOOLS,
        stream=stream,
        chat_template_kwargs={"enable_thinking": False},
    )
    message, finish, _ = read_completion(response)
    # A cutoff inside a tool call is client-recoverable: the partial text
    # becomes content, no tool_call is emitted, and the real finish reason
    # (length) is preserved so the client knows the turn was cut short.
    assert finish == "length"
    assert not message.get("tool_calls")
    assert "invalid_model_output" not in (message.get("content") or "")


@pytest.mark.parametrize("stream", [False, True])
def test_disabled_parser_preserves_plain_chat(stream):
    client, server = make_client("plain answer", parser="none")
    response = post_chat(client, stream=stream)
    assert "tools" not in server.engine.requests[0]["chat_template_kwargs"]
    message, finish, _ = read_completion(response)
    assert message["content"] == "plain answer" and finish == "stop"


@pytest.mark.parametrize("stream", [False, True])
def test_disabled_parser_preserves_legacy_error_shape(stream):
    client, server = make_client(parser="none")

    def fail(**kwargs):
        raise RuntimeError("test execution failed")

    server.engine.add_chat_request = fail
    response = post_chat(client, stream=stream)
    if stream:
        assert response.status_code == 200
        assert "[Error: test execution failed]" in response.text
        assert '"finish_reason": "error"' in response.text
    else:
        assert response.status_code == 500
        assert response.json() == {"error": "test execution failed"}


def test_completion_token_alias_precedence():
    client, server = make_client("answer")
    response = post_chat(client, max_tokens=3, max_completion_tokens=7)
    assert response.status_code == 200
    assert server.engine.requests[0]["sampling_params"]["max_tokens"] == 3


@pytest.mark.parametrize(
    "field",
    ["max_tokens", "max_completion_tokens", "max_new_tokens"],
)
def test_request_output_length_aliases(field):
    client, server = make_client("answer")
    response = post_chat(client, **{field: 9})
    assert response.status_code == 200
    assert server.engine.requests[0]["sampling_params"]["max_tokens"] == 9


def test_top_level_generation_controls_override_nested_values():
    client, server = make_client("answer")
    response = post_chat(
        client,
        max_completion_tokens=7,
        ignore_eos=False,
        sampling_params={"max_tokens": 11, "ignore_eos": True},
    )
    assert response.status_code == 200
    sampling_params = server.engine.requests[0]["sampling_params"]
    assert sampling_params["max_tokens"] == 7
    assert sampling_params["ignore_eos"] is False


def test_nested_request_generation_controls_are_supported():
    client, server = make_client("answer")
    response = post_chat(
        client,
        sampling_params={"max_new_tokens": 13, "ignore_eos": True},
    )
    assert response.status_code == 200
    sampling_params = server.engine.requests[0]["sampling_params"]
    assert sampling_params["max_tokens"] == 13
    assert sampling_params["ignore_eos"] is True


def test_request_ignore_eos_overrides_server_default():
    client, server = make_client("answer")
    server.ignore_eos = True
    response = post_chat(client, ignore_eos=False)
    assert response.status_code == 200
    assert server.engine.requests[0]["sampling_params"]["ignore_eos"] is False

    response = post_chat(client)
    assert response.status_code == 200
    assert server.engine.requests[1]["sampling_params"]["ignore_eos"] is True


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [("ignore_eos", "true", "ignore_eos"), ("max_tokens", 0, "max_tokens")],
)
def test_invalid_request_generation_controls_return_400(field, value, message):
    client, _ = make_client("answer")
    response = post_chat(client, **{field: value})
    assert response.status_code == 400
    assert message in response.json()["error"]["message"]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("name", [None, "compute", "auto", "none"])
def test_required_calls_preserve_length_but_reject_normal_text(stream, name):
    client, server = make_client("<think>budget exhausted")
    fields = dict(
        tools=tools_with(name=name or "compute"),
        tool_choice={"type": "function", "function": {"name": name}}
        if name
        else "required",
        stream=stream,
        stream_options={"include_usage": True},
    )
    server.engine.finish_reason = FinishReason.LENGTH
    response = post_chat(client, **fields)
    message, finish, usage = read_completion(response)
    assert finish == "length" and usage["total_tokens"] == 17
    assert message["reasoning_content"] == "budget exhausted" and not message.get(
        "tool_calls"
    )
    server.engine.finish_reason = FinishReason.EOS_TOKEN
    response = post_chat(client, **fields)
    assert "invalid_model_output" in response.text
    assert stream or response.status_code == 502
    server.engine.text = XML.replace("compute", name or "compute")
    message, finish, _ = read_completion(post_chat(client, **fields))
    assert finish == "tool_calls"
    assert message["tool_calls"][0]["function"]["name"] == (name or "compute")


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "parser,text",
    [
        ("qwen3_coder", "The operator is <"),
        ("llama3_json", '{"answer":42}\nThat is the result.'),
        (
            "hermes",
            "<tool_call>"
            + json.dumps(
                {
                    "name": "compute",
                    "arguments": {
                        "n": 42,
                        "label": 'insert </tool_call> and "quotes" here',
                    },
                }
            )
            + "</tool_call>",
        ),
    ],
)
def test_http_preserves_literal_content(stream, parser, text):
    client, _ = make_client(text, parser=parser)
    response = post_chat(client, tools=TOOLS, stream=stream)
    message, finish, _ = read_completion(response)
    assert finish == ("tool_calls" if parser == "hermes" else "stop")
    if parser == "hermes":
        assert (
            json.loads(message["tool_calls"][0]["function"]["arguments"])["label"]
            == 'insert </tool_call> and "quotes" here'
        )
    else:
        assert message["content"] == text and not message.get("tool_calls")


@pytest.mark.parametrize(
    "schema",
    [
        {"properties": {"$ref": {"type": "string"}}, "required": ["$ref"]},
        {"default": {"$ref": "https://example.org/resource"}},
        {"const": {"$dynamicRef": "https://example.org/resource"}},
    ],
)
def test_schema_reference_names_in_instance_data(schema):
    protocol.prepare_agent_request(
        {"tools": tools_with(parameters=schema)}, "qwen3_coder"
    )


def test_minicpm_cdata_preserves_literal_tags():
    _, schemas, _ = prepared()
    value = "\ncode </function> and </param> & text\n"
    wire = (
        '<function name="compute"><param name="n">42</param><param name="label"><![CDATA['
        + value
        + "]]></param></function>"
    )
    parser = ToolCallParser(schemas, parser="minicpm5")
    events = []
    for char in wire:
        events.extend(parser.feed(char))
    message = protocol.collect_message(events + parser.feed("", final=True))
    assert (
        json.loads(message["tool_calls"][0]["function"]["arguments"])["label"] == value
    )


def test_json_array_validation_is_atomic():
    _, schemas, _ = prepared()
    parser = ToolCallParser(schemas, parser="mistral")
    wire = "[TOOL_CALLS]" + json.dumps(
        [JSON_CALL, {"name": "missing", "arguments": {}}]
    )
    with pytest.raises(Error):
        parser.feed(wire, final=True)
    assert not parser.calls


def test_llama_bare_json_and_ordinary_json():
    _, schemas, _ = prepared()
    for text, is_call in [(json.dumps(JSON_CALL), True), ('{"name":"Alice"}', False)]:
        message = protocol.collect_message(
            ToolCallParser(schemas, parser="llama3_json").feed(text, final=True)
        )
        assert bool(message.get("tool_calls")) == is_call
        if not is_call:
            assert message["content"] == text


@pytest.mark.parametrize("thinking", [False, True])
@pytest.mark.parametrize("parser_name", ["hermes", "kimi_k3"])
def test_http_reasoning_starts_from_rendered_prompt(thinking, parser_name):
    start, end = "<think>", "</think>"
    if parser_name == "kimi_k3":
        start, end = "<|open|>think<|sep|>", "<|close|>think<|sep|>"
    client, server = make_client(
        "reason" + end + "42" if thinking else "42", parser=parser_name
    )
    server.engine.prompt = "assistant\n" + start if thinking else "assistant\n"
    response = post_chat(
        client,
        stream=True,
        reasoning_effort="low",
        chat_template_kwargs={"enable_thinking": thinking},
    )
    message, _, _ = read_completion(response)
    assert message["content"] == "42"
    assert message.get("reasoning_content") == ("reason" if thinking else None)
    if parser_name == "kimi_k3":
        kwargs = server.engine.requests[0]["chat_template_kwargs"]
        assert kwargs["thinking"] == thinking and kwargs["thinking_effort"] == "low"


@pytest.mark.parametrize(
    "parser_name,wire",
    [
        ("kimi_k3", WIRES["kimi_k3"].replace('index="1"', 'index="2"')),
        ("kimi_k3", WIRES["kimi_k3"].replace('type="number"', 'type="unknown"')),
        (
            "deepseek_v4",
            WIRES["deepseek_v4"].replace(
                "</｜DSML｜invoke>",
                '<｜DSML｜parameter name="n" string="false">42</｜DSML｜parameter></｜DSML｜invoke>',
            ),
        ),
    ],
)
def test_typed_markup_rejects_invalid_structure(parser_name, wire):
    _, schemas, _ = prepared()
    parser = ToolCallParser(schemas, parser=parser_name)
    with pytest.raises(Error):
        parser.feed(wire, final=True)
    assert not parser.calls


def test_kimi_json_block_and_response_channels():
    _, schemas, _ = prepared()
    wire = (
        '<|open|>response<|sep|>answer<|close|>response<|sep|><|open|>tools<|sep|><|open|>call tool="compute" index="1"<|sep|><|open|>json type="object"<|sep|>'
        + json.dumps(JSON_CALL["arguments"])
        + "<|close|>json<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|>"
    )
    message = protocol.collect_message(
        ToolCallParser(schemas, parser="kimi_k3").feed(wire, final=True)
    )
    assert message["content"] == "answer"
    assert (
        json.loads(message["tool_calls"][0]["function"]["arguments"])
        == JSON_CALL["arguments"]
    )


def test_deepseek_processor_supplies_native_encoder_contract():
    base = types.ModuleType("infinilm.processors.basic_llm_processor")
    base.BasicLLMProcessor = object
    module = load_module(
        "infinilm.processors.deepseek_v4_processor",
        SERVER.parent / "processors/deepseek_v4_processor.py",
        {
            "infinilm": types.ModuleType("infinilm"),
            "infinilm.processors": types.ModuleType("infinilm.processors"),
            "infinilm._v4_profile": types.SimpleNamespace(PROFILE=""),
            "infinilm.processors.basic_llm_processor": base,
            "infinilm.processors.history_encoding": history_encoding,
        },
    )
    processor = object.__new__(module.DeepSeekV4Processor)
    captured = {}

    def encode(messages, **kwargs):
        captured.update(messages=messages, kwargs=kwargs)
        return "prompt<｜Assistant｜><think>"

    processor.encode_messages = encode
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "compute"}]},
        *tool_history(),
    ]
    original = copy.deepcopy(messages)
    assert (
        processor.apply_chat_template(
            messages, tools=TOOLS, tokenize=False, add_generation_prompt=False
        )
        == "prompt"
    )
    assert captured["messages"][0]["tools"] == TOOLS
    assert captured["messages"][1]["content"] == "compute"
    assert isinstance(
        captured["messages"][2]["tool_calls"][0]["function"]["arguments"], str
    )
    assert messages == original
    assert captured["kwargs"]["drop_thinking"] is False


def test_history_hooks_keep_current_mode_and_leave_checkpoint_globals_unchanged():
    # A checkpoint-style function must resolve the hook through its own globals.
    namespace = {}
    exec(
        "def render_message(index, messages, thinking_mode, **kwargs):\n"
        " return (index, thinking_mode, kwargs.get('reasoning_effort'))\n"
        "def encode(messages, thinking_mode, **kwargs):\n"
        " return [render_message(i, messages, thinking_mode, **kwargs) for i in range(len(messages))]\n",
        namespace,
    )
    messages = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "reasoning_content": "saved", "content": "answer"},
        {"role": "user", "content": "next"},
    ]
    original = namespace["encode"]
    adapted = history_encoding.deepseek_history_encoder(original)
    assert adapted(messages, "chat", reasoning_effort="max") == [
        (0, "thinking", None),
        (1, "thinking", None),
        (2, "chat", "max"),
    ]
    assert original(messages, "chat") == [(i, "chat", None) for i in range(3)]
    assert adapted(messages, "thinking") == [(i, "thinking", None) for i in range(3)]

    namespace = {}
    exec(
        "def _render_assistant_segments(message, image_state, thinking=True):\n"
        " return (message.get('reasoning_content'), thinking)\n"
        "def build_chat_segments(messages, *, thinking=True):\n"
        " return [_render_assistant_segments(m, None, thinking) for m in messages], thinking\n"
        "def template(self, messages, *, thinking=True):\n"
        " return build_chat_segments(messages, thinking=thinking)\n",
        namespace,
    )
    template = types.MethodType(namespace["template"], object())
    adapted = history_encoding.kimi_history_template(template)
    assert adapted(messages, thinking=False) == (
        [(None, False), ("saved", True), (None, False)],
        False,
    )
    assert template(messages, thinking=False) == (
        [(None, False), ("saved", False), (None, False)],
        False,
    )


def test_chat_inputs_use_segment_encoder_only_for_supported_text_processors():
    tree = ast.parse((SERVER.parent / "llm/llm.py").read_text())
    method = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "process"
    )
    namespace = {}
    exec(
        compile(ast.Module(body=[method], type_ignores=[]), "llm.process", "exec"),
        namespace,
    )
    calls = []

    class Processor:
        def encode_chat_inputs(self, messages, **kwargs):
            calls.append((messages, kwargs))
            return {"input_ids": [17, 18]}

        def __call__(self, prompt, **kwargs):
            return {"legacy_prompt": prompt, **kwargs}

    engine = types.SimpleNamespace(processor=Processor())
    messages = [{"role": "user", "content": "literal <|open|>"}]
    process = namespace["process"]
    assert process(
        engine,
        "rendered",
        [],
        [],
        [],
        chat_messages=messages,
        chat_template_kwargs={"thinking": False},
        return_tensors="pt",
    ) == {"input_ids": [17, 18]}
    assert calls == [
        (
            messages,
            {"thinking": False, "return_tensors": "pt", "add_generation_prompt": True},
        )
    ]
    assert process(engine, "raw", [], [], [])["legacy_prompt"] == "raw"
    assert (
        process(engine, "image", ["image"], [], [], chat_messages=messages)[
            "legacy_prompt"
        ]
        == "image"
    )
    engine.processor = lambda prompt, **kwargs: {"legacy_prompt": prompt, **kwargs}
    assert (
        process(engine, "other model", [], [], [], chat_messages=messages)[
            "legacy_prompt"
        ]
        == "other model"
    )


@pytest.mark.parametrize("parser", ["deepseek_v4", "glm5", "kimi_k3", "qwen3_coder"])
def test_turn_constraints_reach_model_without_changing_caller_history(parser):
    request = dict(
        messages=[{"role": "user", "content": "compute"}],
        tools=TOOLS,
        tool_choice={"type": "function", "function": {"name": "compute"}},
        parallel_tool_calls=False,
    )
    original = copy.deepcopy(request)
    data, schemas, choice = protocol.prepare_agent_request(request, parser)
    assert request == original
    history = data["messages"][:-1] if parser == "kimi_k3" else data["messages"][1:]
    assert history == original["messages"]
    system = data["messages"][-1 if parser == "kimi_k3" else 0]["content"]
    assert 'function "compute"' in system
    assert "at most one real tool call" in system
    assert choice == "required" and set(schemas) == {"compute"}
    disabled, _, _ = protocol.prepare_agent_request(
        dict(request, tool_choice="none"), parser
    )
    required, _, _ = protocol.prepare_agent_request(
        dict(request, tool_choice="required"), parser
    )
    if parser == "kimi_k3":
        assert data["chat_template_kwargs"]["tool_choice"] == "required"
        assert disabled["chat_template_kwargs"]["tool_choice"] == "none"
        assert required["chat_template_kwargs"]["tool_choice"] == "required"
        assert required["chat_template_kwargs"]["thinking_effort"] == "high"
        ordinary, _, _ = protocol.prepare_agent_request(
            dict(request, chat_template_kwargs={"enable_thinking": False}), parser
        )
        assert ordinary["messages"][1:] == original["messages"]
        assert ordinary["messages"][0]["content"] == system
    else:
        assert "Tools are disabled" in disabled["messages"][0]["content"]
        assert (
            "requires at least one real tool call" in required["messages"][0]["content"]
        )


def test_streamed_text_completions():
    client, server = make_client(text="AB")
    response = client.post(
        "/v1/completions",
        json={
            "prompt": "Q",
            "stream": True,
            "echo": True,
            "stream_options": {"include_usage": True},
        },
    )
    assert response.status_code == 200
    lines = [line for line in response.iter_lines() if line]
    assert lines.pop() == "data: [DONE]"
    chunks = [json.loads(line.removeprefix("data: ")) for line in lines]
    usage = chunks.pop()
    assert usage["choices"] == []
    assert usage["usage"] == {
        "prompt_tokens": 12,
        "completion_tokens": 5,
        "total_tokens": 17,
    }
    assert [c["choices"][0]["text"] for c in chunks] == ["Q", "A", "B", ""]
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize("options", [[], {"include_usage": "false"}])
def test_invalid_stream_options_do_not_submit(options):
    client, server = make_client()
    result = client.post(
        "/v1/completions",
        json={"prompt": "Q", "stream": True, "stream_options": options},
    )
    assert result.status_code == 400
    assert not server.engine.requests


@pytest.mark.parametrize("reason", [FinishReason.TIMEOUT, FinishReason.CANCELED, None])
def test_text_stream_abort(reason):
    _, server = make_client(text="AB")
    request = FakeRequest()
    request.is_finished = lambda: False
    aborted = []
    server.engine.add_aborted_req = lambda req, why: aborted.append(why)

    async def consume():
        stream = server._stream_completion(
            "test", request, echo=None, include_usage=False
        )
        if reason is None:
            await stream.__anext__()
            await stream.aclose()
        else:
            server.engine.finish_reason = reason
            events = [chunk async for chunk in stream]
            assert "error" in json.loads(events[-2].removeprefix("data: "))

    asyncio.run(consume())
    assert aborted == [reason or FinishReason.CANCELED]


def test_prompt_scoring_preserves_token_ids():
    client, server = make_client()

    class Tokenizer:
        def __len__(self):
            return 4

        def decode(self, ids):
            return "".join(map(str, ids))

    async def score(ids):
        assert ids == [1, 3, 2]
        return {
            "token_ids": ids,
            "token_logprobs": [None, -1.5, -0.75],
            "prompt_tokens": 3,
        }

    server.engine.tokenizer = Tokenizer()
    server.engine.prompt_logprobs = score
    body = {"prompt": [1, 3, 2], "echo": True, "logprobs": 0, "max_tokens": 1}
    response = client.post("/v1/completions", json=body)
    assert response.status_code == 200
    result = response.json()
    assert result["choices"][0]["text"] == "132"
    assert result["choices"][0]["logprobs"]["token_logprobs"] == [None, -1.5, -0.75]
    assert result["usage"]["completion_tokens"] == 0
    for bad in ([1, 4], [True, 1], [-1, 1]):
        body["prompt"] = bad
        assert client.post("/v1/completions", json=body).status_code == 400
