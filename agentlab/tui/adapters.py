"""Translate live and persisted events into a single UI vocabulary."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntFlag, auto
from typing import Any

from agentlab.session.models import SessionEvent

FINISHED_RUN_EVENTS = {"run_finished", "run_failed", "run_cancelled", "run_paused"}


class Region(IntFlag):
    NONE = 0
    TRANSCRIPT = auto()
    LIVE = auto()
    WORKSPACE = auto()
    COMPOSER = auto()
    QUEUE = auto()
    FOOTER = auto()
    AGENT_PANEL = auto()


@dataclass(frozen=True, slots=True)
class UiEvent:
    type: str
    payload: dict[str, Any]
    run_id: str = ""
    model_call: int | None = None
    step_key: str = ""


def adapt_runtime_event(event_type: str, payload: dict[str, Any]) -> UiEvent:
    data = dict(payload)
    run_id = str(data.get("run_id") or "")
    raw_model_call = data.get("model_call", data.get("modelCall"))
    model_call = int(raw_model_call) if raw_model_call not in {None, ""} else None
    tool_call_id = str(data.get("tool_call_id") or data.get("toolCallId") or "")
    tool_index = data.get("tool_index", data.get("tool_call_index", ""))
    if event_type == "tool_progress" and model_call is None:
        step_key = f"{run_id}:tool:{tool_call_id or tool_index}"
    elif tool_call_id or tool_index != "":
        step_key = f"{run_id}:model:{model_call or 0}:tool:{tool_call_id or tool_index}"
    else:
        step_key = f"{run_id}:model:{model_call or 0}"
    return UiEvent(event_type, data, run_id, model_call, step_key)


def adapt_session_event(event: SessionEvent, *, fallback_index: int = 0) -> UiEvent | None:
    if event.type == "runtime_event":
        record = dict(event.payload)
        event_type = str(record.pop("event", ""))
        run_id = str(record.pop("run_id", ""))
        payload = {"run_id": run_id, **record}
        return adapt_runtime_event(event_type, payload)
    if event.type == "message":
        role = str(event.payload.get("role") or "")
        content = str(event.payload.get("content") or "")
        metadata = dict(event.payload.get("metadata") or {})
        run_id = str(metadata.get("run_id") or f"restored-{fallback_index}")
        if role == "user":
            return adapt_runtime_event(
                "run_started",
                {"run_id": run_id, "user_text": str(metadata.get("display_text") or content)},
            )
        if role == "assistant":
            return adapt_runtime_event(
                "assistant_message",
                {"run_id": run_id, "model_call": metadata.get("model_call", 0), "content": content},
            )
        if role == "tool":
            return adapt_runtime_event(
                "tool_finished",
                {
                    "run_id": run_id,
                    "model_call": metadata.get("model_call", 0),
                    "tool_call_id": event.payload.get("tool_call_id", metadata.get("tool_call_id", "")),
                    "name": event.payload.get("name", metadata.get("tool_name", "tool")),
                    "arguments": metadata.get("arguments", {}),
                    "result": content,
                    "status": "error" if metadata.get("is_error") else "ok",
                    "metadata": metadata,
                },
            )
        return None
    if event.type == "compact_boundary":
        return adapt_runtime_event(
            "compaction_finished", {"run_id": str(event.payload.get("run_id") or ""), **event.payload}
        )
    if event.type == "microcompact_boundary":
        return adapt_runtime_event(
            "legacy_microcompact", {"run_id": str(event.payload.get("run_id") or ""), "legacy": True, **event.payload}
        )
    if event.type == "plan_state":
        return adapt_runtime_event("plan_replayed", {"status": event.payload.get("state", ""), **event.payload})
    if event.type == "transaction_event":
        payload = dict(event.payload)
        return adapt_runtime_event(str(payload.pop("event", "workspace_change_committed")), payload)
    if event.type == "checkpoint_created":
        return adapt_runtime_event("checkpoint_created", dict(event.payload))
    if event.type in {"team_state", "team_event"}:
        payload = dict(event.payload)
        if event.type == "team_event":
            payload.setdefault("event", payload.get("event") or "mailbox_message")
        return adapt_runtime_event(event.type, payload)
    return None
