# Native tool calling

oi-kit-inference native tool calling accepts OpenAI-shaped function definitions and
emits protocol-neutral semantic events. Applications do not need to build a
grammar, inspect tokenizer internals, or parse a checkpoint-specific wire
format.

JSON conversations use `LoadedModel::prepare_chat`. Typed text conversations use
`LoadedModel::prepare_chat_text_input`, which also encodes and counts the prompt.
Both paths validate the request, render the selected checkpoint template
and return the prompt and its generation metadata.
Applications can encode `PreparedChat::rendered_prompt()` for raw token
generation or pass the prepared chat to `session.generate` with semantic output.
Backend authors can use the generic `LoadedModel<B, S>` surface instead.
The complete semantic-generation example is
[`oi-kit-inference/examples/native_tool_calling.rs`](../oi-kit-inference/examples/native_tool_calling.rs).

## Capability gating

Tool support is behavioral and fail-closed. oi-kit-inference selects a template, checks
the tokenizer's required special tokens, renders bounded conversations, and
independently verifies:

- tool-definition rendering;
- reasoning and visible-text framing;
- tool-call parsing;
- argument constraints; and
- stop behavior.

A repository name, model ID, architecture, template hash, or protocol-looking
substring does not grant support. An ordinary chat template can remain usable
for text even when native tool generation is unavailable.

`PreparedChat::native_tool_support()` exposes the result and the recognized
format identity. `PreparedChat` owns the rendered prompt and private executable
response plan; callers do not receive dialect parser or grammar state.

## Reasoning without native tools

Every supported reasoning protocol is usable without native tools or a constraint
compiler. Reasoning/text framing is established from tool-free template probes
and response-token evidence. Tool definitions, tool history, tool-only tokens and
argument constraints are checked separately; a rejected tool probe cannot disable
a recognized response protocol.

Supported framing includes delimited `<think>` and `<thinking>` blocks, IFM's
high/medium/low effort wrappers, Harmony analysis/final channels, Gemma thought
channels, Inkling message frames and ATEM self/user recipients. These are wire
formats, independent of architecture or model names. Unknown framing remains
explicitly unsupported. An added-token spelling or a tag in ordinary conversation
text does not establish support.

Semantic-only requests use tokenizer validity without compiling a grammar.
Native-tool requests attach their own parser and constraints and fail closed
when unavailable. Response-only declarative parsing leaves tool-envelope text
available to application emulators. Boolean and named-effort controls are also
recognized without requiring tools. Thinking controls change the prompt;
response-format recognition remains available for tool-free requests.

For admitted delimited reasoning, the actual generation suffix determines
whether the parser starts inside reasoning, expects a generated opener, or
starts in visible text after a preclosed block. Once visible output starts, later
reasoning markers remain literal text. EOS or a token limit preserves incomplete
reasoning as reasoning, including an unfinished closing marker. Cancellation
publishes no buffered delimiter lookbehind.

Declarative native tool envelopes compose with independently recognized
`<think>` and `<thinking>` framing. The semantic parser and tool grammar accept
the bare closing tag, including when the template uses a framing newline around
it. The parser consumes the template's framing newlines when present and
preserves reasoning and visible text within their channels. Response-only
parsing preserves generated whitespace.

Use semantic output when emulating tools in application text: route only
`TextDelta` to the emulator and handle `ReasoningDelta` independently. Native tool
capabilities remain separately gated. Explicitly unavailable reasoning and unsupported
delimited reasoning controls return `TextModelError::UnsupportedCapability` with
`ChatCapabilityRejection::ReasoningParsing` or `ReasoningControl`.
`OutputMode::Text` remains literal and requires the existing
`allow_unparsed_reasoning` opt-in when thinking is explicitly enabled.

## Preparation errors and emulation

`TextModelError::InvalidRequest` carries `ChatRequestError` variants for invalid
tool definitions (including their declaration index), unsafe history (including
message and call indices), malformed names, invalid options, conflicting options,
and required calls without tools. Application tool definitions and request
consistency are validated before capability rejection, including for unrecognized
templates. An unavailable native protocol cannot mask an invalid tool schema.

`TextModelError::UnsupportedCapability` carries `ChatCapabilityRejection`.
`NativeTools(NativeToolRejection::ReasoningCombinationUnsupported { .. })` means
the selected native tool protocol cannot preserve the requested reasoning.
`MissingConstraintData`, `ToolNameRulesUnavailable` and `ToolNameAliasUnavailable`
also describe native-tool limitations. `NativeToolSupport::Unsupported {
rejection }` uses the same typed reasons when preparation succeeds without an
executable native-tool plan. Tool-free preparation can also report
`ConstraintInitializationFailed` while retaining its semantic response plan.

Applications can choose emulation for explicit native-tool rejections. They keep
the typed result until making that decision, then prepare their text instructions
and rewritten history without native tool declarations, using `ToolChoice::None`.
The retry preserves the requested reasoning policy and is validated independently;
its errors propagate. Required-call semantics must be enforced by the application
when it chooses emulation. oi-kit-inference does not automatically retry or weaken a request.

`ReasoningControl` and `ReasoningParsing` rejections are independent of native
tools. Removing tool declarations does not establish support for them. Template,
tokenizer and missing-template failures, invalid requests, and
`ConstraintPreparation` failures do not authorize automatic emulation. Protocol,
structural-token and compiler failures have separate `ConstraintPreparationError`
variants; compiler initialization errors propagate when native tools are requested.
Human-readable diagnostics are for display, never fallback classification.

## Function schemas

Every preparation validates the entire tool envelope before model execution.
Function names must be unique, 1–64 bytes long, and contain ASCII letters,
digits, `_`, or `-`. Parameters accept JSON Schema objects or Boolean schemas,
including numeric bounds, `anyOf`, `oneOf`, `allOf`, nullable type arrays,
recursive references, and application annotations. An explicit top-level `type`
is optional; the tool wire protocols still carry argument objects. The original
schema is passed to the checkpoint template unchanged.

Schema validity is checked with the `jsonschema` validator. Referenced resources
must be included in the schema (for example, in `$defs`); preparation does not
fetch remote resources or read referenced files. Malformed schemas and unresolved
references fail before rendering.

The decoder applies argument constraints when its grammar engine can compile
them. Otherwise, it constrains the tool envelope, function names, call limits,
and argument syntax. Every completed argument object is validated against the
original schema before `ToolCallCompleted` is emitted. This also preserves exact
`oneOf` semantics when alternatives overlap. Invalid arguments produce a semantic
generation error; previously streamed argument fragments remain provisional.
Applications execute a call only after receiving `ToolCallCompleted { index, id,
name, arguments }`. Its name is the original application identity and its
arguments are a parsed `serde_json::Map<String, Value>`, ready for dispatch
without concatenating fragments or parsing JSON again. `ToolCallStart` and
`ToolArgumentsDelta` support incremental display and remain provisional.
Completion validates the declared schema; applications retain authorization and
execution policy.

Non-JSON protocols retain their spelling requirements, such as identifier-shaped
argument names and tagged-parameter delimiters. LFM2 argument names use
`[A-Za-z_][A-Za-z0-9_]*` and may be Python keywords, including `async`, `class`,
and `from`. These names are preserved as JSON object keys; calls are not executed
as Python. Schema acceptance cannot make a checkpoint template or wire format
represent every possible argument value.
Schemas and validators are request-specific; parser forks share immutable
validators and keep independent argument buffers.

## Generation APIs

Use `session.generate(request)` with `request.output_mode = OutputMode::Semantic`.
The loaded `PlannedModel` retains disabled, embedded or external drafting and
resolves the request against that selection. The callback and terminal result
have the same shape for all three sources; draft diagnostics are optional.
The low-level `generate_speculative_batch` operation schedules independent lanes
with a common explicit output mode.

All paths use the same tokenizer-aware byte decoder, stop matcher, token-validity
controller and semantic event pipeline. Native-tool requests add grammar constraints. Speculation and scheduler interleaving can
change uncommitted work and diagnostics, but not committed tokens, event order,
or finish reason.

Multimodal requests bind processed media to the complete placeholder emitted by
the selected checkpoint template. oi-kit-inference validates placeholder count and
order, then lets the architecture processor insert its own boundary tokens and
media tensors. Applications should not manually insert architecture media token
IDs into rendered text.

## Prefilling tool results

A text application can keep the evaluated prefix of an assistant call while
tools run. Start with a typed `ChatInputRequest` named `history`, including
the generation marker and tool declarations. Keep the original application
names. Use the same ordered history and schemas to maximize reuse. The
application authorizes and executes tools after `ToolCallCompleted`. Wait
for terminal generation before taking the handoff because more calls can
follow the first completion.

```rust,ignore
let (chat, payload) = model.prepare_chat_text_input(history.clone())?.into_parts();
let limits = DraftPrefillLimits {
    retained_bytes: 128 << 20,
    chunk: 64.try_into()?,
    tail: 12.try_into()?,
};
let draft = model.begin_managed_draft(limits.chunk);
let (output, handoff) = model.generate_retaining_draft(
    GenerationRequest {
        input: payload.into_input(&model, &chat)?,
        settings,
        output_mode: OutputMode::Semantic,
        caller_stop_sequences: &[],
        control_handle: None,
        cancellation: generation_cancel,
        on_event: handle_event,
    },
    draft,
    limits.retained_bytes,
)?;

// For a completed call, use its application ID and current result text.
let mut turn = handoff.into_tool_turn(history)?;
let mut results = [ToolResult { tool_call_id: call_id, content: partial_text }];
let progress = model.advance_tool_turn(
    &mut turn, &results, settings, limits, &draft_cancel,
)?;

// Send takes priority. The final message can differ from every revision.
results[0].content = final_text;
let next_history = turn.request(&results)?;
let (submitted, draft) = model.finish_tool_turn(turn, &results)?;
let (chat, payload) = submitted.into_parts();
let (reply, next_handoff) = model.generate_retaining_draft(
    GenerationRequest {
        input: payload.into_input(&model, &chat)?,
        settings,
        output_mode: OutputMode::Semantic,
        caller_stop_sequences: &[],
        control_handle: None,
        cancellation: send_cancel,
        on_event: handle_reply,
    },
    draft,
    limits.retained_bytes,
)?;
```

`into_tool_turn` needs a complete accepted batch and enough space for its
assistant history. A plain answer, rejected or unfinished call, or cancelled
generation supplies no tool turn. Cancelling in the final event callback also
discards the handoff. Keep the normal event handler and ordinary
history path available when retention is declined. Choose the next request's
tool choice and thinking options in the supplied history. Each revision
replaces all result messages. Supply one result per call in call order, using
empty text for a pending result. The facade checks IDs, restores the assistant
text, reasoning and parsed calls, and uses ordinary typed template preparation.
The final request must contain the application's actual authorized results.
Under memory pressure, `turn.trim_to(0)` releases decoder state and keeps
the assistant message. Drop the turn to release the conversation as well.

For speculation, use `generate_retaining_draft` or
`with_controlled_retaining_draft` on the same planned model that advances
the results with `advance_tool_turn` or `advance_tool_revision`. Prepare
the final input through `plan.model_mut().finish_tool_turn(turn, &results)`
and send it through that plan.

For a conversation or result containing media, supply
`ToolResult<Vec<ChatPart>>` with ordered parts. Use
`let mut revision = turn.multimodal_revision(&results)` and the same
`revision.advance` or `plan.advance_tool_revision` operation. The revision
keeps one materialized input until dropped. Account for those temporary
buffers separately. Submit with `model.finish_multimodal_tool_turn(turn, &results)`.
A changed or newly added media item requires preparing its ingress again.
The checkpoint template and processor must accept the requested roles and
modalities. The text-only operations remain available without media support.

For multiple chunks of one update, create `let mut revision = turn.revision(&results)`
and call `revision.advance(&mut model, settings, limits, &draft_cancel)` once
per worker step while pending. This reuses the render and IDs. Drop the
revision before editing or submitting. The tail reduces wasted work at the
end of an update. Only the exact token check on each new render establishes
reuse. A template can change whitespace, omit reasoning or reformat arguments.
An edited result can invalidate earlier tokenization. A miss falls back to
an earlier checkpoint, the prompt store or full prefill. Unsent results never
publish or produce semantic events. See [handoff limits and controlled execution](execution-control.md#from-generation-to-the-next-turn).

## Semantic events

Callbacks receive:

- reasoning deltas;
- visible-text deltas;
- tool-call start events;
- argument fragments keyed by call index;
- tool-call end events; and
- exactly one finished event.

Argument fragments may split at arbitrary token boundaries; accumulate them by
call index. An incomplete or malformed call never receives a synthetic end
event.

```rust,ignore
let mut events = Vec::new();
let output = session.generate(GenerationRequest {
    output_mode: oi_kit_inference::api::OutputMode::Semantic,
    input: PreparedChatInput::rendered_prompt(&prepared),
    settings: PreparedChatGenerationSettings::default(),
    caller_stop_sequences: &[],
    cancellation: GenerationCancellationToken::new(),
    control_handle: None,
    on_event: |event| events.push(event),
})?;
```

Finish reasons distinguish decoded stop sequences, grammar completion,
checkpoint EOS, maximum tokens, and cancellation. When several conditions
occur on one committed token, precedence is stop sequence, grammar completion,
EOS, then maximum tokens.

Grammar completion requires a terminal grammar state. With parallel Qwen XML
calls enabled, each `ToolCallCompleted` leaves generation open while another
call is allowed. The model can end the response with EOS before reaching the call
limit; reaching the limit completes the grammar.

## Cancellation and backpressure

Each request has a cloneable `GenerationCancellationToken`; each batch lane has
its own token. Event callbacks are synchronous, so writing to a bounded channel
naturally applies backpressure. If the downstream consumer closes, the callback
can cancel its request.

Cancellation emits a final cancelled event and returns exactly the committed
token prefix. It does not flush hidden stop-sequence lookbehind or partial
parser state, and it does not publish events from speculative branches. A
verification already submitted to a backend is retained until its exact safe
cache boundary, as described in [Cancellation and bounded
execution](cancellation.md).

## Recognized wire-format families

Reusable profiles cover declarative JSON object/list formats, XML-wrapped JSON,
named JSON arguments, Qwen3.6/3.8 tagged parameters, structural-token JSON,
Gemma structural channels, Inkling message frames, OpenAI Harmony channels,
and LFM2-style Python call lists. Multiple model architectures can share a
profile when their observable byte protocol is equivalent.

Qwen3.6 and Qwen3.8 calls contain a tagged function name and one repeated
`<parameter=name>` block per top-level argument. String values are raw text;
all other schema types are JSON encoded. oi-kit-inference retains the request's
schemas in the parser plan so ambiguous text such as `true` becomes either the
JSON string `"true"` or boolean `true` according to the selected parameter.
For unions that allow strings and other values, valid JSON is interpreted first,
with raw text used when it does not match the parameter schema.
Arguments are emitted to applications as one canonical JSON object. Unknown or
duplicate parameters, wrong types, unsafe names, incomplete tags, and raw
strings containing the unescaped closing delimiter fail closed. Historical
tool calls must use mapping-valued arguments; serialized argument strings are
not accepted for these templates.

This protocol also covers the official Nanbeige 4.2 template. Automatic native
constraints activate on `<tool_call>` itself, before any following whitespace.
Spaces, tabs, CR and LF are accepted between structural tags, including between
parallel calls. Parameter values may be inline or framed by one matching LF/CRLF
on each side. Only those framing line breaks are removed; spaces, tabs, additional line
breaks and Unicode inside string values are retained. The unescaped
`</parameter>` delimiter cannot occur inside a replayed raw string.

An opening marker commits generation to completing a schema-valid call; EOS is
masked until the call can end. A budget, cancellation or transport boundary may
still interrupt generation. Applications execute only after
`ToolCallCompleted`, never on an opening marker, `ToolCallStart`, or argument delta. Incomplete tagged calls
return a parsing error without publishing `ToolCallCompleted`.

Regardless of wire format, the public result is the same semantic event
vocabulary. Unsupported behavior returns a capability error rather than
falling back to unconstrained text.

## Raw generation

Raw prompts and `generate_input*` iterators intentionally bypass prepared chat.
Use them for plain completions and parity work. They do not provide native-tool
constraints or semantic tool events and should not be used as a fallback after
a tool-capability failure.

Maintainers extending the recognized protocol set should follow [Adding a
native tool protocol](tool-protocol-development.md).
