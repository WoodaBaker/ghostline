"""Turn observability exports into plain message lists.

Handles Langfuse (a downloaded trace, or a list of observations), LangSmith
(runs as JSON or JSON Lines, including LangChain-serialized messages), and
Ghostline's own ghostline.v1 JSONL.

These all store spans, not a conversation, so one has to be rebuilt:

  * Chat agents resend the whole history on every model call. The call with
    the longest input already contains the conversation; use it.
  * Agents that send only the new part each time have no such call. There,
    model outputs and tool results are laid out in start order.

Either way a run with parallel sub-agents becomes one line of turns: the
longest conversation, not all of them.

Imports nothing from the rest of the package; see screen.py for why.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

_LANGFUSE_TYPES = {
    "GENERATION",
    "SPAN",
    "EVENT",
    "AGENT",
    "TOOL",
    "CHAIN",
    "RETRIEVER",
    "EVALUATOR",
    "EMBEDDING",
    "GUARDRAIL",
}
_LANGSMITH_TYPES = {
    "llm",
    "chain",
    "tool",
    "retriever",
    "embedding",
    "prompt",
    "parser",
}
# LangChain message class name (or its `type`) -> chat role.
_LANGCHAIN_ROLES = {
    "human": "user",
    "ai": "assistant",
    "system": "system",
    "tool": "tool",
    "function": "tool",
}


class ExportError(ValueError):
    """The data is an export, but no conversation can be read out of it."""


@dataclass(frozen=True)
class _Span:
    kind: str  # llm | tool | other
    input: Any
    output: Any
    start: str
    run_id: str


def runs_from_export(data: Any) -> list[tuple[str, list[dict]]] | None:
    """[(run id, messages)] if `data` is a known export, else None.

    None means "not an export": the caller should try it as a message list.
    """
    records = _records(data)
    if not records:
        return None
    if records[0].get("kind") == "header" and "schema_version" in records[0]:
        spans = _ghostline_spans(records)
    elif any(r.get("run_type") in _LANGSMITH_TYPES for r in records):
        spans = [s for r in records for s in _langsmith_spans(r)]
    elif any(_is_langfuse(r) for r in records):
        spans = [_langfuse_span(r) for r in records if _is_langfuse(r)]
    else:
        return None

    by_run: dict[str, list[_Span]] = {}
    for span in spans:
        by_run.setdefault(span.run_id, []).append(span)
    runs = [(run_id, _conversation(group)) for run_id, group in by_run.items()]
    runs = [(run_id, messages) for run_id, messages in runs if messages]
    if not runs:
        raise ExportError(
            f"Read {len(spans)} span(s) from the export but none is a model call with "
            "input or output. Export the full trace, with inputs and outputs included."
        )
    return runs


def _records(data: Any) -> list[dict]:
    """The span records, wherever the export nests them."""
    if isinstance(data, dict):
        trace = data.get("trace")
        for holder in (data, trace if isinstance(trace, dict) else {}):
            for key in ("observations", "runs"):
                if isinstance(holder.get(key), list):
                    return [r for r in holder[key] if isinstance(r, dict)]
        return [data]
    if isinstance(data, list):
        records = [r for r in data if isinstance(r, dict)]
        # A list of whole traces, each carrying its own observations.
        if records and all(isinstance(r.get("observations"), list) for r in records):
            return [
                {"traceId": r.get("id"), **o}
                for r in records
                for o in r["observations"]
                if isinstance(o, dict)
            ]
        return records
    return []


def _first(record: dict, *keys: str) -> Any:
    return next((record[k] for k in keys if record.get(k) is not None), None)


# --- Langfuse ---------------------------------------------------------------


def _is_langfuse(record: dict) -> bool:
    # Upper-case types plus a trace or start time: enough to tell an
    # observation from a chat message whose `type` happens to be "tool".
    return record.get("type") in _LANGFUSE_TYPES and any(
        k in record for k in ("traceId", "trace_id", "startTime", "start_time")
    )


def _langfuse_span(record: dict) -> _Span:
    kind = {"GENERATION": "llm", "TOOL": "tool"}.get(record["type"], "other")
    output = record.get("output")
    if output in (None, "") and record.get("level") == "ERROR":
        output = (
            f"Error: {_first(record, 'statusMessage', 'status_message') or 'failed'}"
        )
    return _Span(
        kind,
        record.get("input"),
        output,
        str(_first(record, "startTime", "start_time") or ""),
        str(_first(record, "traceId", "trace_id") or ""),
    )


# --- LangSmith --------------------------------------------------------------


def _langsmith_spans(record: dict) -> list[_Span]:
    kind = {"llm": "llm", "tool": "tool"}.get(record.get("run_type", ""), "other")
    output = record.get("outputs")
    if not output and record.get("error"):
        output = f"Error: {record['error']}"
    spans = [
        _Span(
            kind,
            record.get("inputs"),
            output,
            # dotted_order sorts parents before children and siblings by time.
            str(_first(record, "dotted_order", "start_time") or ""),
            str(_first(record, "trace_id", "id") or ""),
        )
    ]
    for child in record.get("child_runs") or []:
        if isinstance(child, dict):
            child = {"trace_id": spans[0].run_id, **child}
            spans.extend(_langsmith_spans(child))
    return spans


# --- ghostline.v1 -----------------------------------------------------------


def _ghostline_spans(records: list[dict]) -> list[_Span]:
    run_id = str(records[0].get("trace_id") or "")
    spans, prompt = [], None
    for i, event in enumerate(records[1:]):
        payload = event.get("payload")
        if not isinstance(payload, dict):
            continue
        order = f"{i:09d}"  # the file is append-only, so line order is time order
        kind = event.get("event_type")
        if kind == "prompt_started":
            prompt = payload.get("messages")
        elif kind == "response_received":
            spans.append(_Span("llm", prompt, payload.get("response"), order, run_id))
            prompt = None
        elif kind in ("tool_called", "tool_result"):
            tool = payload.get("tool")
            tool = tool if isinstance(tool, dict) else {}
            if kind == "tool_called":
                call = {"name": tool.get("name"), "args": tool.get("args")}
                message = {"role": "assistant", "content": "", "tool_calls": [call]}
                spans.append(_Span("llm", prompt, message, order, run_id))
                prompt = None
            else:
                spans.append(_Span("tool", None, tool.get("result"), order, run_id))
    return spans


# --- Rebuilding the conversation --------------------------------------------


def _conversation(spans: list[_Span]) -> list[dict]:
    spans = sorted(spans, key=lambda s: s.start)  # stable, so ties keep file order
    calls = [
        (i, _messages(s.input, "user"), _messages(s.output, "assistant"))
        for i, s in enumerate(spans)
        if s.kind == "llm"
    ]
    calls = [c for c in calls if c[1] or c[2]]
    if not calls:
        return []

    # Longest input wins; on a tie, the later call.
    at, history, reply = max(calls, key=lambda c: (len(c[1]), c[0]))
    if len(calls) == 1 or any(m.get("role") == "assistant" for m in history):
        messages = history + reply
        if at == calls[-1][0]:
            messages += [m for s in spans[at + 1 :] for m in _tool_result(s)]
        return messages

    # A later input may repeat a tool result or an earlier message, so only
    # text not laid out yet is added from it.
    by_index = {i: (sent, got) for i, sent, got in calls}
    messages: list[dict] = []
    for i, span in enumerate(spans):
        if i in by_index:
            sent, got = by_index[i]
            seen = {str(m.get("content")) for m in messages}
            messages += [m for m in sent if str(m.get("content")) not in seen]
            messages += got
        else:
            messages += _tool_result(span)
    return messages


def _tool_result(span: _Span) -> list[dict]:
    if span.kind != "tool" or span.output in (None, ""):
        return []
    output = span.output
    if isinstance(output, dict) and len(output) == 1:
        output = next(iter(output.values()))  # LangSmith wraps it: {"output": ...}
    if isinstance(output, dict):
        output = _message(output, "tool").get("content", output)
    text = output if isinstance(output, str) else json.dumps(output, default=str)
    return [{"role": "tool", "content": text}]


def _messages(value: Any, default_role: str) -> list[dict]:
    """Chat messages from whatever a model call recorded as input or output."""
    if isinstance(value, str):
        if value[:1] in ("[", "{"):
            try:
                return _messages(json.loads(value), default_role)
            except ValueError:
                pass
        return [{"role": default_role, "content": value}] if value.strip() else []
    if isinstance(value, list):
        out = []
        for item in value:
            if isinstance(item, list):  # LangSmith batches: [[message, ...]]
                out += _messages(item, default_role)
            elif isinstance(item, dict):
                out.append(_message(item, default_role))
            elif isinstance(item, str) and item.strip():
                out.append({"role": default_role, "content": item})
        return out
    if not isinstance(value, dict) or not value:
        return []

    if isinstance(value.get("messages"), list):
        # Anthropic keeps the system prompt beside the messages.
        system = value.get("system")
        head = [{"role": "system", "content": system}] if system else []
        return head + _messages(value["messages"], default_role)
    if isinstance(value.get("choices"), list) and value["choices"]:
        choice = value["choices"][0]
        message = choice.get("message") if isinstance(choice, dict) else None
        return _messages(message, default_role)
    if isinstance(value.get("generations"), list) and value["generations"]:
        first = value["generations"][0]
        first = first[0] if isinstance(first, list) and first else first
        if isinstance(first, dict):
            return _messages(first.get("message") or first.get("text"), default_role)
        return []
    if _looks_like_message(value):
        return [_message(value, default_role)]
    for key in ("input", "output", "text", "answer", "completion", "response"):
        if value.get(key):
            return _messages(value[key], default_role)
    return [{"role": default_role, "content": json.dumps(value, default=str)}]


def _looks_like_message(value: dict) -> bool:
    return (
        "role" in value or "content" in value or "tool_calls" in value or "lc" in value
    )


def _message(item: dict, default_role: str) -> dict:
    """One message, with LangChain's two serialized forms unwrapped."""
    if "lc" in item and isinstance(item.get("kwargs"), dict):
        name = str((item.get("id") or [""])[-1])
        item = {**item["kwargs"], "type": name}
    elif isinstance(item.get("data"), dict) and "type" in item:
        item = {**item["data"], "type": item["type"]}
    if "role" in item:
        return item
    kind = str(item.get("type", "")).lower()
    kind = kind.removesuffix("chunk").removesuffix("message")
    if kind in _LANGCHAIN_ROLES:
        return {**item, "role": _LANGCHAIN_ROLES[kind]}
    if kind in ("function_call", "function_call_output"):  # OpenAI Responses items
        return item
    return {**item, "role": default_role}
