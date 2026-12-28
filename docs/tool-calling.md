# Tool calls through Chat Completions

Install the server dependencies with `pip install '.[server]'`. Enable the
appropriate parser with `--tool-call-parser NAME`, or set `tool_call_parser`
in the server configuration. The default is
`none`, which retains plain chat output and rejects requests declaring tools.
Use the model's own tokenizer/template. Recurrent Qwen3.5 configurations also
require prefix caching to be disabled as documented by the model backend.

| Parser | Native format | Model/template examples |
| --- | --- | --- |
| `qwen3_coder` | `<tool_call><function=...><parameter=...>` | Qwen3-Coder, Qwen3.5, Qwen4-35B-A3B |
| `hermes` | `<tool_call>{"name": ..., "arguments": {...}}</tool_call>` | Qwen2.5-Instruct, Qwen3, Hermes tool-use templates |
| `llama3_json` | JSON with `name` and `parameters`, optionally preceded by `<\|python_tag\|>` | Llama 3.1/3.3 JSON tool mode |
| `mistral` | `[TOOL_CALLS]` followed by a JSON array | Mistral-7B-Instruct-v0.3 |
| `minicpm5` | `<function name="..."><param name="...">...</param></function>` | MiniCPM5-1B/2B |
| `glm5` | `<tool_call>name<arg_key>...</arg_key><arg_value>...</arg_value>` | GLM-5.3 key/value XML |
| `deepseek_v4` | DSML `tool_calls` / `invoke` / typed `parameter` blocks | DeepSeek-V4 Flash/Pro |
| `kimi_k3` | XTML `tools` / indexed `call` / typed `argument` or JSON blocks | Kimi K3 |

Choose by the checkpoint's actual chat template, rather than its architecture
alone: Hermes and MiniCPM5 can both use `model_type=llama`, with different tool
formats. The parser does not add missing model/backend support or tool training.
Llama JSON mode excludes its Python-call and built-in code interpreter formats.
Hermes tokenizers with named templates must provide a `tool_use` template.
These adapters assume that the selected checkpoint already runs correctly on
the installed InfiniLM native backend. Adding a parser does not add C++ model
implementations or certify untested weights.

Template references: [Qwen](https://qwen.readthedocs.io/en/stable/framework/function_call.html),
[Hermes](https://huggingface.co/NousResearch/Hermes-3-Llama-3.1-8B),
[Llama](https://github.com/meta-llama/llama-models/blob/main/models/llama3_3/prompt_format.md),
[Mistral](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3), and
[MiniCPM](https://github.com/OpenBMB/MiniCPM).
Current-family references: [DeepSeek V4 encoding](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/encoding/README.md),
[Kimi K3 encoding](https://huggingface.co/moonshotai/Kimi-K3/blob/main/encoding_k3.py),
and [GLM 5.3 template](https://huggingface.co/zai-org/GLM-5.3/blob/main/chat_template.jinja).

Send function definitions in the request's top-level `tools` array. They are
forwarded to the chat template, rather than appended to a user message.
Responses contain OpenAI-style `tool_calls`: stable IDs, a function name and a
JSON-encoded `arguments` string. The serving process never executes the tool.

To continue a conversation, append the returned assistant message and one
`role: "tool"` message for each call. Each result must include the matching
`tool_call_id` and result `content`. Missing, duplicate or unrelated call IDs
are rejected before generation. Tool history fields survive message content
normalization and reach the model template. Mistral uses generated nine-character
alphanumeric IDs; replayed IDs must have the same format.

Both ordinary and SSE responses separate `reasoning_content` from answer text.
SSE calls are emitted only after a complete call passes argument schema
validation. Tagged calls can complete before the turn ends; Llama/Mistral JSON
without a closing marker is buffered until the turn ends. Chunk boundaries may
split any marker or JSON value. Normal tool
completion uses `finish_reason: "tool_calls"`; truncation and errors do not
become successful tool completion. `stream_options.include_usage` requests a
final usage chunk before `[DONE]`.

`tool_choice` supports `auto`, `none`, `required` and a named function. Required
and named choices are checked against the generated result; they do not enable
constrained decoding. This check applies to normal stops: exhausting the output
budget before a call retains `length`, generated content and usage. An incomplete
tool structure still fails validation. `parallel_tool_calls: false` rejects multiple calls.
XML arguments retain schema-declared strings, including object-level references
and applicators. Ambiguous string/JSON assignments are checked against the whole
schema with at most 256 candidate validations; exceeding this bound fails with a
protocol error. A candidate is never emitted without full schema validation.
Qwen XML accepts its official template's `True`, `False` and `None` spellings.
For these ambiguous scalars, the native boolean/null interpretation takes
precedence when the whole schema accepts it, including `string | null`; a
string-only constraint retains the literal text. Candidate search first exhausts
interpretations retaining all native scalars, then permits the fewest scalar-to-string
fallbacks within the same 256-check budget. Other XML formats keep their existing
JSON/string preference. Qwen/GLM parameter bodies may contain literal
`</tool_call>` text; the parameter's own closing delimiter remains structural.
Direct property `type` constraints prune impossible alternatives before search;
required string conversions do not compete with already-correct integer fields.

`strict: true` and non-local JSON Schema references are rejected. Property names
and instance data such as `default` or `const` are not reference keywords; schema
validation never retrieves remote resources. Malformed
generated calls return HTTP 502 for ordinary responses, or an error event for
an already-open SSE response. Clients should execute tools only after a
successful completed turn, and handle tool permissions and side effects in the
agent framework.

For GLM, a named choice retains all declared tool definitions so the model can
understand the full task; output validation still permits only the named tool.
Thinking controls follow the checkpoint: GLM-5.3 may ignore `enable_thinking`,
so allow enough output tokens for reasoning and enough context for the complete
tool history. A short output budget can truncate calls in either HTTP or SSE.
An engine timeout returns HTTP 504 or an SSE `timeout_error` followed by a
`timeout` finish. It never becomes a successful tool completion.

An open `<think>` at the end of the rendered generation prompt starts reasoning
mode; explicit `<think>`/`</think>` output is also recognized. Thinking controls
and `reasoning_effort` are passed to the native template, whose accepted values
can differ between models. MiniCPM5 CDATA string parameters preserve literal XML
tags and newlines. Hermes JSON strings preserve literal closing tags and escaped
quotes. Ordinary Llama JSON objects without a call shape stay text, including
objects followed by explanation text. A trailing marker prefix such as `<` in
ordinary text is preserved until an actual tool structure has started.
MiniCPM5 also accepts its template's Python-style boolean/null, dictionary and
list literals, limited to JSON-compatible values and string object keys. Declared
strings and CDATA retain their text. DeepSeek/Kimi parameter bodies and Kimi JSON
blocks may contain literal outer tool-container closing markers.
MiniCPM native values are not HTML-unescaped, preserving entity text inside
containers. Kimi argument and JSON blocks close only with their matching tags.

Kimi K3 uses XTML think/response channels, rather than K2's tool-section tokens.
`enable_thinking` and `reasoning_effort` are translated to its native `thinking`
and `thinking_effort` keywords. Call indices must follow call order; external
OpenAI call IDs remain opaque and are matched by the native encoder on replay.

DeepSeek V4 checkpoints must retain their official
`encoding/encoding_dsv4.py`. The registered `DeepSeekV4Processor` delegates prompt
encoding to that file, places tool definitions on a system message and serializes
historical arguments as JSON strings. It uses the checkpoint tokenizer for token
IDs and does not replace the official encoder with a Jinja approximation.
`thinking_mode` can select `chat` or `thinking`; accepted effort values follow
the installed encoder. DSML's explicit string flag and K3's argument type are
honored before shared schema validation.

Historical reasoning is retained independently of the next response's thinking
mode. DeepSeek disables history pruning; its original message renderer and K3's
original segment renderer retain the historical thinking channel while the new
generation prefix follows the requested mode. Hooks use per-processor function
globals, without modifying checkpoint files or shared module state. These paths
require the checkpoint's Python encoders (`render_message` for DeepSeek and
`build_chat_segments` for K3); custom tokenizer replacements need separate tests.
DeepSeek's `apply_chat_template(tokenize=True)` returns an unbatched token-ID list;
tensor formatting belongs to the separate input-processing step.
Text-only K3 chat inputs use that tokenizer's segment-aware encoding directly,
so literal special-token-looking user/tool text is not reinterpreted as a
structural marker. Raw text prompts and multimodal encoding retain their
existing paths and are separate validation scopes.

Qwen3.5, DeepSeek V4, GLM5 and K3 receive per-turn prompt instructions for required/named
tools, disabled tools and `parallel_tool_calls=false`. Output validation remains
mandatory: these instructions are not constrained decoding guarantees.

## Scope and layout

The first step is model-side tool protocol support, kept in the InfiniLM
repository. `server/agent_protocol.py` owns request/history validation and shared
call objects; `server/tool_parsers/` owns the native output scanners. New formats
reuse the HTTP/SSE service and argument validation.

Agent execution, browser sessions, memory stores and orchestration belong in an
agent framework or a separate integration package. They do not belong in model
processors or the native inference engine.

DeepSeek-V3, InternLM, Kimi-K2, MiniCPM4-MCP and Gemma native tool formats
are deferred: their framing, history, reasoning or model-backend requirements
need separate adapters and validation. MiniCPM4-MCP's Python-style calls are not
the MiniCPM5 XML format; vision/audio MiniCPM support is also a separate claim.

This layer provides text/tool protocol adaptation. Admission quotas, gateway
authentication, embeddings and durable memory are separate components.

The text benchmark clients measure TTFT at the first nonempty `delta.content`,
ignoring role-only, usage and finish chunks. Reasoning/tool events do not start
this text-content clock. Their existing output counts are content chunks, not
tokenizer-verified token counts; ITL and throughput remain chunk-based estimates.

## Qwen4-35B-A3B with paged attention

> **Long-context limitation.** InfiniLM uses dense causal attention in the
> Qwen4 attention layers and skips the Qwen Sparse Attention (QSA) indexer.
> With `indexer_budget=2048` and `indexer_compress_ratio=4`, QSA selects up
> to 512 complete groups plus the unfinished tail. At 2,052 visible tokens
> in one sequence, QSA first excludes a complete group. Dense attention
> still reads every visible token, so outputs and latency can differ.
> Count cached tokens, image tokens and the current query in that sequence.
> Prefill chunking does not reset this count.

For a checkpoint using Qwen4's XML function and parameter tags, select
`qwen3_coder`. This example targets two 80 GB NVIDIA A100 GPUs. Set
`INFINILM_QWEN4_MODEL` to the checkpoint directory and start the server
from the repository root.

```bash
INFINILM_GRAPH_BATCH_SIZES=1,2,4,8,16 \
INFINILM_MAX_NUM_BATCHED_TOKENS=4096 \
INFINILM_SERVER_REQUEST_TIMEOUT=7200 \
python3 python/infinilm/server/inference_server.py \
    --model "$INFINILM_QWEN4_MODEL" --device cuda --backend cpp \
    --tp 2 --ep 1 --moe-ep-backend disabled \
    --enable-paged-attn --attn flash-attn --enable-graph \
    --disable-prefix-caching --max-batch-size 16 \
    --num-blocks 512 --block-size 256 --chunked-prefill-size 256 \
    --tool-call-parser qwen3_coder --host 127.0.0.1 --port 8000
```

The 256-token block size keeps decode graphs eligible for the short and
medium (<= 16 pages) capture paths; the 512 pages hold 131,072 tokens
**across all active requests**.
Allow room for the chat template, tool definitions, tool results and generated
tokens. A near-capacity request can occupy the whole cache. The 4,096-token
prefill budget limits work per scheduling step for chunked text prompts.
Multimodal prompts bypass chunked prefill. Set the client's timeout separately
to accommodate long prefills.

To check that concurrent requests with different prompt lengths keep their
own answers, run the following with the server running and `requests` installed.

```bash
INFINILM_QWEN4_BASE_URL=http://127.0.0.1:8000/v1 \
python3 -m pytest -q test/service/test_qwen4_serving.py
```
