"""Tool protocols, independent of the native runtime.

Tools are emitted only after a complete, schema-validated call. Text and reasoning
stream incrementally; partial XML is never exposed as an executable tool call.
"""

import copy
import json
import re
import uuid

from jinja2 import Environment, TemplateError, meta
from jsonschema import Draft202012Validator, SchemaError, ValidationError
from referencing import Registry
from referencing.exceptions import Unresolvable


class AgentProtocolError(ValueError):
    pass


def discover_template_variables(template_source):
    """Return the variables the chat template references, or None if the
    source is missing or unparseable. Jinja AST analysis, so a variable used
    inside {% if enable_thinking is defined %} counts."""
    if not isinstance(template_source, str) or not template_source:
        return None
    try:
        parsed = Environment().parse(template_source)
    except TemplateError:
        return None
    return frozenset(meta.find_undeclared_variables(parsed))


def _object(value, label):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError as exc:
            raise AgentProtocolError(f"{label} must be a JSON object") from exc
    if not isinstance(value, dict):
        raise AgentProtocolError(f"{label} must be a JSON object")
    return value


def schema_validator(schema):
    # Local references may target annotations, which must never fetch resources.
    return Draft202012Validator(schema, registry=Registry())


def _check_refs(schema):
    if not isinstance(schema, dict):
        return
    for key, child in schema.items():
        if key in {"$ref", "$dynamicRef"} and not str(child).startswith("#"):
            raise AgentProtocolError("Only local JSON Schema references are supported")
        if key in {
            "$defs",
            "definitions",
            "properties",
            "patternProperties",
            "dependentSchemas",
            "dependencies",
        } and isinstance(child, dict):
            for subschema in child.values():
                _check_refs(subschema)
        elif key in {"allOf", "anyOf", "oneOf", "prefixItems"} and isinstance(
            child, list
        ):
            for subschema in child:
                _check_refs(subschema)
        elif key in {
            "items",
            "contains",
            "additionalProperties",
            "unevaluatedProperties",
            "unevaluatedItems",
            "propertyNames",
            "not",
            "if",
            "then",
            "else",
            "contentSchema",
        }:
            _check_refs(child)


def _function_name(fn, label="function"):
    name = fn.get("name")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", name):
        raise AgentProtocolError(f"Invalid {label} name")
    return name


# The Qwen3.5 chat template validates effort against xhigh/medium/low, while
# standard clients send low/medium/high (as accepted by the OpenAI API, vLLM
# and SGLang). 'high' has no counterpart in that template and would raise
# inside Jinja, so it aliases to the template's strongest level. Other model
# families are left untouched: their templates either take the standard
# levels already (kimi_k3) or keep the pre-existing pass-through behavior.
_QWEN_EFFORT_ALIASES = {"high": "xhigh"}
# Values the Qwen3.5 template validates against after aliasing. Rejecting
# unknown values here yields a 400 with a clear message instead of letting
# the Jinja enum check raise inside rendering (which surfaces as a 500).
# Keep in sync with the Qwen3.5 chat template's effort enum; the template
# adds a level before this whitelist does.
_QWEN_EFFORT_LEVELS = {"xhigh", "medium", "low"}


def _normalize_reasoning_effort(effort, parser):
    """Translate standard effort names into the Qwen3.5 template's vocabulary."""
    if not isinstance(effort, str):
        raise AgentProtocolError("reasoning_effort must be a string")
    if parser != "qwen3_coder":
        return effort
    effort = _QWEN_EFFORT_ALIASES.get(effort, effort)
    if effort not in _QWEN_EFFORT_LEVELS:
        raise AgentProtocolError(
            f"reasoning_effort must be one of {sorted(_QWEN_EFFORT_LEVELS)},"
            f" got {effort!r}"
        )
    return effort


def _message_text(content):
    """Extract plain text from a string or OpenAI-style content parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif (
                isinstance(part, dict)
                and part.get("type") == "text"
                and isinstance(part.get("text"), str)
            ):
                parts.append(part["text"])
        return "".join(parts)
    return ""


# Parsers whose chat template rejects any system message after the first and
# therefore need mid-conversation system entries merged upward; merging
# elsewhere would turn a mid-conversation instruction into a global prefix.
# parser="none" stays out on purpose (keeps the raw request behavior).
_HOIST_PARSERS = frozenset({"qwen3_coder"})


def _hoist_system_messages(messages, parser):
    """Merge non-leading system messages into the leading system entry for
    the parsers in _HOIST_PARSERS (text merges losslessly; empty entries are
    dropped). Every other parser keeps the message order untouched."""
    if parser not in _HOIST_PARSERS:
        return messages
    if not messages:
        return messages
    merged, rest = [], []
    for index, message in enumerate(messages):
        if index > 0 and isinstance(message, dict) and message.get("role") == "system":
            content = message.get("content", "")
            text = _message_text(content)
            if isinstance(content, list) and any(
                isinstance(part, dict) and part.get("type") != "text"
                for part in content
                if isinstance(part, dict)
            ):
                raise AgentProtocolError(
                    "mid-conversation system messages support text content only;"
                    " move non-text parts into an earlier message"
                )
            if text:
                merged.append(text)
        else:
            rest.append(message)
    if not merged:
        # Drop empty mid-conversation system entries: the template rejects any
        # system message after the first, content or not.
        return rest if len(rest) != len(messages) else messages
    extra = "\n\n".join(merged)
    if rest and isinstance(rest[0], dict) and rest[0].get("role") == "system":
        content = rest[0].get("content", "")
        if isinstance(content, list):
            # Keep the structured parts intact and append the merged text as
            # a new part; flattening would silently drop non-text parts.
            rest[0] = {
                **rest[0],
                "content": [*content, {"type": "text", "text": extra}],
            }
        else:
            text = _message_text(content)
            rest[0] = {
                **rest[0],
                "content": text + "\n\n" + extra if text else extra,
            }
    else:
        rest.insert(0, {"role": "system", "content": extra})
    return rest


# Variables that act as a thinking on/off switch in chat templates; injection
# only happens when discover_template_variables() finds one of them in the
# model's template. The fallback keeps the old behavior when the template
# source is unavailable.
_THINKING_SWITCH_VARS = frozenset({"enable_thinking", "thinking"})


def prepare_agent_request(data, parser="none", template_variables=None):
    """Validate before SSE headers or GPU submission; preserve caller data."""
    data = copy.deepcopy(data)
    if not isinstance(data.get("messages", []), list):
        raise AgentProtocolError("messages must be an array")
    messages = _hoist_system_messages(data.get("messages") or [], parser)
    if messages:
        data["messages"] = messages
    if data.get("stream_options") is None:
        data["stream_options"] = {}
    if not isinstance(data.get("stream_options", {}), dict):
        raise AgentProtocolError("stream_options must be an object")
    if not isinstance(data.get("stream", False), bool):
        raise AgentProtocolError("stream must be boolean")
    if not isinstance(data["stream_options"].get("include_usage", False), bool):
        raise AgentProtocolError("include_usage must be boolean")
    if not isinstance(data.get("parallel_tool_calls", True), bool):
        raise AgentProtocolError("parallel_tool_calls must be boolean")
    tools = data.get("tools")
    if tools is None:
        tools = []
    if not isinstance(tools, list):
        raise AgentProtocolError("tools must be an array")
    if tools and parser == "none":
        raise AgentProtocolError("Enable `--tool-call-parser` for tools")
    schemas = {}
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type") != "function":
            raise AgentProtocolError("Only function tools are supported")
        fn = _object(tool.get("function"), "function")
        name = _function_name(fn)
        if name in schemas:
            raise AgentProtocolError("Duplicate function name")
        if fn.get("strict"):
            raise AgentProtocolError(
                "strict=true requires constrained decoding, which is not supported"
            )
        schema = fn.get("parameters", {"type": "object"})
        if not isinstance(schema, dict):
            raise AgentProtocolError("parameters must be a JSON Schema object")
        _check_refs(schema)
        try:
            Draft202012Validator.check_schema(schema)
        except SchemaError as exc:
            raise AgentProtocolError("Invalid tool parameter schema") from exc
        schemas[name] = schema
    choice = data.get("tool_choice", "auto")
    if choice is None:
        choice = "auto"
    selected = None
    if isinstance(choice, dict):
        if choice.get("type") != "function":
            raise AgentProtocolError("Unsupported tool_choice")
        selected = _object(choice.get("function"), "tool_choice.function").get("name")
        if selected not in schemas:
            raise AgentProtocolError("tool_choice names an unavailable function")
    elif choice not in ("auto", "none", "required"):
        raise AgentProtocolError("Unsupported tool_choice")
    if choice == "required" and not schemas:
        raise AgentProtocolError("tool_choice=required needs tools")
    if choice == "none":
        schemas = {}
        tools = []
    elif selected:
        # GLM needs the full tool set to understand a multi-step task.
        if parser != "glm5":
            tools = [t for t in tools if t["function"]["name"] == selected]
        schemas = {selected: schemas[selected]}
    kwargs = data.get("chat_template_kwargs")
    if kwargs is None:
        kwargs = {}
    if not isinstance(kwargs, dict):
        raise AgentProtocolError("chat_template_kwargs must be an object")
    if "tools" in kwargs:
        raise AgentProtocolError("Pass tools at request top level")
    if parser != "none":
        kwargs["tools"] = tools or None
        if "reasoning_effort" in data:
            effort = data["reasoning_effort"]
            if effort == "none":
                # effort "none" disables thinking, but templates gate it on a
                # separate switch: inject only the one the template references
                # (empty/unknown template -> assume enable_thinking, the old
                # behavior). An explicit chat_template_kwargs value wins.
                kwargs.pop("reasoning_effort", None)
                if template_variables is not None:
                    variables = template_variables
                else:
                    # No template source available: assume the common
                    # enable_thinking switch (the pre-capability behavior).
                    variables = _THINKING_SWITCH_VARS
                if "enable_thinking" in variables:
                    kwargs.setdefault("enable_thinking", False)
                elif "thinking" in variables:
                    kwargs.setdefault("thinking", False)
            elif effort is not None:
                # JSON null means "not specified": passing None through would
                # defeat the template's |default('xhigh') and fail validation.
                kwargs["reasoning_effort"] = _normalize_reasoning_effort(effort, parser)
        if parser == "kimi_k3":
            if "enable_thinking" in kwargs:
                kwargs["thinking"] = kwargs.pop("enable_thinking")
            if "reasoning_effort" in kwargs:
                kwargs["thinking_effort"] = kwargs.pop("reasoning_effort")
            kwargs.pop("tool_choice", None)
            if choice == "none":
                kwargs["tool_choice"] = "none"
            elif selected or choice == "required":
                kwargs["tool_choice"] = "required"
            if kwargs.get("thinking", True):
                kwargs.setdefault("thinking_effort", "high")
        seen, pending = set(), {}
        for message in data.get("messages", []):
            if not isinstance(message, dict):
                raise AgentProtocolError("messages must contain objects")
            message.setdefault("content", "")
            if message.get("content") is None:
                message["content"] = ""
            role = message.get("role")
            if role == "tool":
                call_id = message.get("tool_call_id")
                if not isinstance(call_id, str) or call_id not in pending:
                    raise AgentProtocolError("Tool result has no pending tool_call_id")
                name = pending.pop(call_id)
                if message.get("name", name) != name:
                    raise AgentProtocolError("Tool result name does not match its call")
                message["name"] = name
            elif pending:
                raise AgentProtocolError("Missing tool results before next message")
            calls = message.get("tool_calls")
            if calls is None:
                calls = []
            if not isinstance(calls, list) or any(
                not isinstance(c, dict) for c in calls
            ):
                raise AgentProtocolError("tool_calls must be an array of objects")
            if calls and role != "assistant":
                raise AgentProtocolError("tool_calls require assistant role")
            for call in calls:
                call_id = call.get("id")
                if not isinstance(call_id, str) or not call_id or call_id in seen:
                    raise AgentProtocolError(
                        "Tool call IDs must be nonempty and unique"
                    )
                if parser == "mistral" and not re.fullmatch(r"[A-Za-z0-9]{9}", call_id):
                    raise AgentProtocolError(
                        "Mistral call IDs must be nine alphanumeric characters"
                    )
                if call.get("type") != "function":
                    raise AgentProtocolError("Only function tool calls are supported")
                fn = _object(call.get("function"), "tool_call.function")
                name = _function_name(fn, "historical function")
                fn["arguments"] = _object(fn.get("arguments", {}), "tool arguments")
                seen.add(call_id)
                pending[call_id] = name
        if pending:
            raise AgentProtocolError("Missing tool results")
        if parser == "kimi_k3":
            rules = []
            if selected:
                rules.append(
                    "This assistant turn requires a real call to function "
                    + json.dumps(selected, ensure_ascii=False)
                    + " following its provided schema. Do not replace the required call with a text answer."
                )
            if choice != "none" and tools and not data.get("parallel_tool_calls", True):
                rules.append(
                    "In this assistant turn, issue at most one real tool call. After that call, end this assistant turn and wait for its tool result before deciding or calling any next tool. Do not combine later steps or additional invocations in this turn."
                )
            if rules:
                data.setdefault("messages", []).insert(
                    len(data["messages"]) if kwargs.get("thinking", True) else 0,
                    {
                        "role": "system",
                        "content": "[Request tool-call constraints]\n"
                        + "\n".join(rules),
                    },
                )
        if parser in {"deepseek_v4", "glm5", "qwen3_coder"}:
            rules = []
            if choice == "none":
                rules.append(
                    "Tools are disabled for this assistant turn. Do not invoke any tool. Respond without a tool call."
                )
            elif tools:
                if not data.get("parallel_tool_calls", True):
                    rules.append(
                        "In this assistant turn, issue at most one real tool call. After issuing that call, end this assistant turn and wait for its tool result before deciding or calling any next tool. Do not combine later steps or additional invocations in this turn."
                    )
                if choice == "required":
                    rules.append(
                        "This request requires at least one real tool call in this assistant turn. Do not substitute a text answer for the required tool call."
                    )
                elif selected:
                    rules.append(
                        "This request requires a real call to the function "
                        + json.dumps(selected, ensure_ascii=False)
                        + " in this assistant turn, following its provided schema. Do not substitute a text answer for the required call."
                    )
            if rules:
                messages = data.setdefault("messages", [])
                if not messages or messages[0].get("role") != "system":
                    messages.insert(0, {"role": "system", "content": ""})
                content = messages[0].get("content") or ""
                if isinstance(content, list):
                    if any(
                        not isinstance(part, dict)
                        or part.get("type") != "text"
                        or not isinstance(part.get("text"), str)
                        for part in content
                    ):
                        raise AgentProtocolError(
                            "System tool constraints require text content"
                        )
                    content = "".join(part["text"] for part in content)
                if not isinstance(content, str):
                    raise AgentProtocolError(
                        "System tool constraints require text content"
                    )
                messages[0]["content"] = (
                    content + "\n\n[Request tool-call constraints]\n" + "\n".join(rules)
                )
    data["chat_template_kwargs"] = kwargs
    return data, schemas, "required" if selected else choice


def make_tool_call(name, args, schemas, parser="qwen3_coder"):
    if not isinstance(name, str) or name not in schemas:
        raise AgentProtocolError("Unknown tool call")
    args = _object(args, "tool arguments")
    try:
        schema_validator(schemas[name]).validate(args)
    except ValidationError as exc:
        raise AgentProtocolError(
            f"Invalid arguments for {name}: {exc.message}"
        ) from exc
    except Unresolvable as exc:
        raise AgentProtocolError("Unresolved local tool parameter reference") from exc
    try:
        encoded_args = json.dumps(args, ensure_ascii=False, allow_nan=False)
    except ValueError as exc:
        raise AgentProtocolError(
            "Tool arguments must contain finite JSON values"
        ) from exc
    return {
        "id": uuid.uuid4().hex[:9]
        if parser == "mistral"
        else "call_" + uuid.uuid4().hex,
        "type": "function",
        "function": {
            "name": name,
            "arguments": encoded_args,
        },
    }


def collect_message(events):
    result = {"role": "assistant", "content": ""}
    for event in events:
        for key, value in event.items():
            if key == "role":
                result[key] = value
            elif key == "tool_calls":
                result.setdefault(key, []).extend(
                    {k: v for k, v in c.items() if k != "index"} for c in value
                )
            else:
                result[key] = result.get(key, "") + value
    if result.get("tool_calls") and not result["content"].strip():
        result["content"] = None
    return result
