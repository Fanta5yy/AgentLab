"""Runtime event normalization and pure AppState reduction."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntFlag, auto
from math import exp
from time import monotonic
from typing import Any

from agentlab.shell_analysis import classify_shell_display_category, normalize_shell_command
from agentlab.session_runtime import SessionEvent
from agentlab.tui.renderers import tool_activity_summary
from agentlab.tui.state import (
    ActivitySummary,
    AgentViewState,
    ActivityItem,
    AppState,
    COMPACTION_COMPLETION_SECONDS,
    COMPACTION_COMPLETE_HOLD_SECONDS,
    CompactionProgressState,
    PresentationRow,
    ToolPresentationBinding,
    TranscriptEntry,
    TranscriptKind,
    TranscriptState,
)


FILE_READ_TOOLS = {
    "Read",
    "read_file",
    "read_tool_result",
    "read_artifact",
}
FILE_SEARCH_TOOLS = {
    "Glob",
    "Grep",
    "search_text",
    "glob_files",
}
DIRECTORY_LIST_TOOLS = {
    "list_dir",
}
WEB_SEARCH_TOOLS = {"web_search"}
WEB_FETCH_TOOLS = {"web_fetch"}
AGENT_TOOLS = {"Agent", "SendMessage", "TaskStop"}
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
        return adapt_runtime_event("compaction_finished", {"run_id": str(event.payload.get("run_id") or ""), **event.payload})
    if event.type == "microcompact_boundary":
        return adapt_runtime_event("legacy_microcompact", {"run_id": str(event.payload.get("run_id") or ""), "legacy": True, **event.payload})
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


def reduce_event(state: AppState, event: UiEvent) -> Region:
    event_type = event.type
    payload = event.payload
    run_id = event.run_id
    regions = Region.FOOTER

    if event_type == "run_started":
        state.live.compaction = None
        state.live.items.clear()
        state.live.order.clear()
        state.live.narration.thinking_started_at = None
        state.live.narration.thinking_visible_until = 0.0
        state.live.narration.thought_duration_ms = None
        state.live.narration.thought_visible_until = 0.0
        if "welcome" in state.transcript.entries:
            state.transcript.entries.pop("welcome", None)
            state.transcript.order = [entry_id for entry_id in state.transcript.order if entry_id != "welcome"]
        if not payload.get("internal_notification"):
            entry = TranscriptEntry(
                id=f"{run_id}:user",
                kind=TranscriptKind.USER,
                run_id=run_id,
                title="You",
                content=str(payload.get("user_text") or ""),
                status="running",
            )
            state.transcript.upsert(entry)
        state.live.run_id = run_id
        state.live.visible = True
        state.live.phase = "waiting"
        state.live.label = "Starting run..."
        state.live.stream_chars = 0
        state.live.last_stream_at = 0.0
        state.live.run_started_at = monotonic()
        state.footer.busy = True
        return Region.TRANSCRIPT | Region.LIVE | Region.FOOTER

    if event_type == "run_auto_continued":
        state.footer.main_model_calls = int(payload.get("main_model_calls") or payload.get("model_calls") or state.footer.main_model_calls)
        state.footer.auxiliary_model_calls = int(payload.get("auxiliary_model_calls") or state.footer.auxiliary_model_calls)
        state.footer.budget_continuations = int(payload.get("budget_continuations") or state.footer.budget_continuations)
        return Region.FOOTER

    if event_type in {"model_started", "model_context_prepared"}:
        item_id = f"{run_id}:model:{event.model_call or payload.get('model_call', 0)}"
        item = state.live.items.get(item_id)
        if item is None:
            item = ActivityItem(item_id, "Thinking", "Preparing context")
            state.live.items[item_id] = item
            state.live.order.append(item_id)
        item.detail = "Waiting for model" if event_type == "model_started" else _context_detail(payload)
        item.status = "waiting"
        item.revision += 1
        state.live.visible = True
        state.live.phase = "waiting"
        state.live.label = _narration_label(
            state,
            "Preparing context..." if event_type == "model_context_prepared" else "Waiting for model...",
        )
        return Region.LIVE | Region.FOOTER

    if event_type == "model_completed":
        entry = _model_entry(state, event, TranscriptKind.THINKING)
        duration_ms = int(payload.get("duration_ms") or 0)
        entry.title = "Thinking"
        entry.status = "ok"
        entry.streaming = False
        entry.duration_ms = duration_ms
        entry.touch()
        state.transcript.model_durations_ms[entry.step_key] = duration_ms
        _sync_activity_thinking(state, entry)
        _show_completed_thought(state, duration_ms, now=monotonic())
        return Region.TRANSCRIPT | Region.LIVE

    if event_type == "full_compact_start":
        compaction_id = str(payload.get("compaction_id") or f"{run_id}:{len(state.transcript.order)}")
        progress = CompactionProgressState(
            run_id=run_id,
            compaction_id=compaction_id,
            started_at=monotonic(),
            phase="summarizing",
            input_tokens=max(0, int(payload.get("before_tokens") or 0)),
            effective_context_window_tokens=max(0, int(payload.get("effective_context_window_tokens") or 0)),
        )
        state.live.compaction = progress
        state.live.visible = False
        state.live.phase = "compacting"
        state.live.label = ""
        entry = TranscriptEntry(
            id=f"compaction:{compaction_id}",
            kind=TranscriptKind.COMPACTION,
            run_id=run_id,
            title="Compacting",
            status="running",
            metadata={**payload, "compaction_id": compaction_id},
            streaming=True,
        )
        current = state.transcript.upsert(entry)
        if current is not entry:
            current.title = entry.title
            current.status = entry.status
            current.metadata.update(entry.metadata)
            current.streaming = True
            current.touch()
        return Region.TRANSCRIPT | Region.FOOTER

    if event_type == "compact_restore_start" and state.live.compaction is not None:
        state.live.compaction.phase = "restoring"
        return Region.TRANSCRIPT | Region.FOOTER

    if event_type == "compact_restore_start":
        title, detail = "Restoring context", "Reattaching durable session state"
        item_id = f"{run_id}:compact:{event_type}"
        state.live.items[item_id] = ActivityItem(item_id, title, detail, status="waiting")
        if item_id not in state.live.order:
            state.live.order.append(item_id)
        state.live.visible = True
        state.live.phase = "waiting"
        state.live.label = detail
        return Region.LIVE | Region.FOOTER

    if event_type == "compact_restore_end" and state.live.compaction is not None:
        return Region.TRANSCRIPT | Region.FOOTER

    if event_type in {"full_compact_end", "compact_failed", "compact_circuit_breaker", "compact_cancelled"}:
        for item in state.live.items.values():
            if ":compact:" in item.id and item.status in {"waiting", "running", "preparing"}:
                item.status = "error" if event_type in {"compact_failed", "compact_circuit_breaker", "compact_cancelled"} else "done"
                item.revision += 1
        if event_type == "full_compact_end" and state.live.compaction is not None:
            progress = state.live.compaction
            now = monotonic()
            progress.phase = "completing"
            progress.completion_started_at = now
            progress.completion_from_percent = _compact_estimated_progress(now - progress.started_at)
            progress.completion_visible_until = now + COMPACTION_COMPLETION_SECONDS + COMPACTION_COMPLETE_HOLD_SECONDS
            state.live.phase = "compacting"
            state.live.label = ""
            return Region.TRANSCRIPT | Region.FOOTER
        # The failure itself is rendered as a durable system message by the
        # foreground task. Keeping this transient pane visible would look like
        # a stuck compact after its task has already ended.
        progress = state.live.compaction
        if progress is not None:
            entry_id = f"compaction:{progress.compaction_id}"
            state.transcript.entries.pop(entry_id, None)
            state.transcript.order = [item for item in state.transcript.order if item != entry_id]
        state.live.compaction = None
        state.live.label = ""
        state.live.visible = False
        state.live.phase = "idle"
        return Region.TRANSCRIPT | Region.LIVE | Region.FOOTER

    if event_type in {"thinking_delta", "thinking_message"}:
        entry = _model_entry(state, event, TranscriptKind.THINKING)
        if event_type == "thinking_delta":
            if entry.started_at is None:
                entry.started_at = monotonic()
            entry.content += str(payload.get("delta") or "")
            _count_stream_chars(state, str(payload.get("delta") or ""))
            entry.streaming = True
        else:
            thought_now = monotonic() if entry.started_at is not None else 0.0
            entry.content = str(payload.get("content") or entry.content)
            entry.streaming = False
            if entry.duration_ms is None and entry.started_at is not None:
                entry.duration_ms = max(0, round((thought_now - entry.started_at) * 1000))
            entry.status = "ok"
        entry.title = "Thinking"
        entry.touch()
        _sync_activity_thinking(state, entry)
        state.live.phase = "thinking" if event_type == "thinking_delta" or entry.started_at is not None else "waiting"
        state.live.visible = event_type == "thinking_delta" or entry.started_at is not None
        if event_type == "thinking_delta":
            if state.live.narration.thinking_started_at is None:
                state.live.narration.thinking_started_at = entry.started_at
                state.live.narration.thinking_visible_until = (entry.started_at or monotonic()) + 2.0
            state.live.narration.source = "thinking"
            state.live.label = _narration_label(state, "Thinking...")
        else:
            duration = entry.duration_ms or 0
            if thought_now:
                _show_completed_thought(state, duration, now=thought_now)
        if event_type == "thinking_message":
            _collapse_old_steps(state)
        return Region.TRANSCRIPT | Region.LIVE

    if event_type in {"assistant_delta", "assistant_progress", "assistant_message"}:
        if str(payload.get("delta") or payload.get("content") or "").strip():
            assistant_id = f"{run_id}:model:{event.model_call or 0}:assistant"
            _start_execution_segment(state, run_id, assistant_id, kind="assistant")
        entry = _model_entry(state, event, TranscriptKind.ASSISTANT)
        if event_type == "assistant_delta":
            entry.content += str(payload.get("delta") or "")
            _count_stream_chars(state, str(payload.get("delta") or ""))
            entry.streaming = True
        else:
            entry.content = str(payload.get("content") or entry.content)
            entry.streaming = event_type == "assistant_progress"
        entry.title = "AgentLab"
        entry.metadata["presentation_segment"] = _current_segment_id(state, run_id)
        entry.touch()
        state.live.phase = "composing"
        state.live.visible = entry.streaming
        state.live.label = _narration_label(state, "Writing response...") if entry.streaming else ""
        if event_type == "assistant_message":
            _collapse_old_steps(state)
        return Region.TRANSCRIPT | Region.LIVE

    if event_type == "tool_call_delta":
        entry = _tool_entry(state, event)
        entry.title = str(payload.get("name") or entry.tool_name or "Preparing tool")
        entry.tool_name = str(payload.get("name") or entry.tool_name)
        entry.arguments_text += str(payload.get("arguments_delta") or "")
        _count_stream_chars(state, str(payload.get("arguments_delta") or ""))
        entry.status = "preparing"
        entry.streaming = True
        if entry.started_at is None:
            entry.started_at = monotonic()
        entry.touch()
        _update_tool_activity(state, entry)
        _reduce_exploration_activity(state, entry, event_type, payload)
        _sync_live_tool_activity(state)
        return Region.TRANSCRIPT | Region.LIVE

    if event_type == "tool_progress":
        return _reduce_tool_progress(state, event, payload)

    if event_type in {"tool_requested", "permission_requested", "tool_started", "tool_finished"}:
        entry = _tool_entry(state, event)
        entry.tool_name = str(payload.get("name") or entry.tool_name or "unknown_tool")
        entry.title = entry.tool_name
        entry.arguments = dict(payload.get("arguments") or entry.arguments)
        entry.metadata.update(dict(payload.get("metadata") or {}))
        for key in ("source", "user_direct"):
            if key in payload:
                entry.metadata[key] = payload[key]
        for key in ("duration_ms", "error_type"):
            if payload.get(key) not in {None, ""}:
                entry.metadata[key] = payload[key]
        if event_type == "tool_progress":
            entry.metadata["progress"] = payload.get("progress")
        elif "result" in payload:
            entry.content = str(payload.get("result") or "")
        entry.status = {
            "tool_requested": "requested",
            "permission_requested": "awaiting_approval",
            "tool_started": "running",
            "tool_progress": "running",
            "tool_finished": str(payload.get("status") or "ok"),
        }[event_type]
        entry.streaming = event_type in {"tool_requested", "permission_requested", "tool_started", "tool_progress"}
        if entry.started_at is None:
            entry.started_at = monotonic()
        if payload.get("diff_preview"):
            entry.metadata["diff_preview"] = payload["diff_preview"]
        entry.touch()
        _update_tool_activity(state, entry)
        _reduce_exploration_activity(state, entry, event_type, payload)
        _sync_live_tool_activity(state)
        if event_type == "tool_finished":
            _collapse_old_steps(state)
        regions |= Region.TRANSCRIPT | Region.LIVE
        if entry.tool_name in AGENT_TOOLS:
            regions |= Region.WORKSPACE
        return regions

    if event_type == "workspace_change_prepared":
        # The immediately following tool_requested event already carries this
        # preview. Keep preparation durable, but do not project a second tool
        # row before the actual Write/Edit lifecycle begins.
        return Region.FOOTER

    if event_type in {"workspace_change_committed", "workspace_change_failed", "workspace_recovery_resolved"}:
        entry = _workspace_source_entry(state, event)
        if entry is None:
            entry = _workspace_fallback_entry(state, event)
        _merge_workspace_change(entry, event_type, payload)
        # The committed mutation still ends the preceding exploration segment;
        # only its duplicate transcript row is gone.
        _close_activity_group(state, _current_segment_id(state, run_id))
        _update_tool_activity(state, entry)
        _sync_live_tool_activity(state)
        return Region.TRANSCRIPT | Region.LIVE | Region.FOOTER

    if event_type == "run_diff_ready":
        # Run-level diffs power the T1... sources in the review screen. They
        # are aggregates, not another visible execution step in the transcript.
        return Region.FOOTER

    if event_type == "checkpoint_created":
        # Checkpoints are durable rewind state, not execution-flow content.
        return Region.FOOTER

    if event_type in {"rewind_started", "rewind_completed", "rewind_failed"}:
        # Rewind records are durable audit state. A successful conversation
        # rewind must look exactly like the point before the selected prompt.
        # Failures are rendered in the still-open rewind confirmation pane.
        return Region.FOOTER

    if event_type in {
        "sandbox_started",
        "sandbox_diff_ready",
        "sandbox_apply_requested",
        "sandbox_applied",
        "sandbox_discarded",
        "sandbox_apply_failed",
    }:
        sandbox_id = str(payload.get("sandbox_id") or "sandbox")
        entry_id = f"{run_id}:sandbox:{sandbox_id}"
        entry = state.transcript.upsert(
            TranscriptEntry(
                id=entry_id,
                kind=TranscriptKind.TOOL,
                run_id=run_id,
                step_key=f"{run_id}:sandbox",
                title="Sandbox",
                tool_call_id=sandbox_id,
                tool_name="sandbox_apply",
                expanded=state.transcript.all_steps_expanded,
            )
        )
        entry.arguments = {"changed_files": list(payload.get("changed_files") or [])}
        review = payload.get("diff_review")
        if isinstance(review, dict):
            entry.metadata["diff_review"] = review
            entry.metadata["diff_preview"] = review
        elif payload.get("diff"):
            entry.metadata["diff_preview"] = {
                "diff": str(payload.get("diff") or ""),
                "changed_files": entry.arguments["changed_files"],
            }
        entry.status = {
            "sandbox_started": "running",
            "sandbox_diff_ready": "review_ready",
            "sandbox_apply_requested": "awaiting_approval",
            "sandbox_applied": "ok",
            "sandbox_discarded": "denied",
            "sandbox_apply_failed": "error",
        }[event_type]
        entry.content = str(payload.get("error") or payload.get("reason") or "")
        entry.streaming = event_type in {"sandbox_started", "sandbox_diff_ready", "sandbox_apply_requested"}
        entry.expanded = entry.status in {"awaiting_approval", "error"}
        entry.touch()
        _update_tool_activity(state, entry)
        _sync_live_tool_activity(state)
        return Region.TRANSCRIPT | Region.LIVE | Region.FOOTER

    if event_type in {"task_created", "task_updated", "task_listed", "agent_task_updated", "subagent_task_updated"}:
        _reduce_tasks(state, payload)
        return Region.WORKSPACE | Region.TRANSCRIPT | Region.FOOTER

    if event_type == "team_state":
        state.workspace.team = dict(payload)
        return Region.WORKSPACE | Region.AGENT_PANEL | Region.FOOTER

    if event_type == "team_event":
        team = state.workspace.team or {}
        team["last_event"] = str(payload.get("event") or "mailbox_message")
        team["last_message"] = str(payload.get("message") or "")
        team["last_sender_id"] = str(payload.get("sender_id") or "")
        team["last_recipient_id"] = str(payload.get("recipient_id") or "")
        state.workspace.team = team
        return Region.WORKSPACE | Region.AGENT_PANEL | Region.FOOTER

    if event_type.startswith("agent_") or event_type.startswith("subagent_"):
        _reduce_agent(state, event, event_type, payload)
        return Region.TRANSCRIPT | Region.WORKSPACE | Region.LIVE | Region.FOOTER | Region.AGENT_PANEL

    if event_type in {"plan_proposed", "plan_reviewed", "plan_replayed", "plan_question_requested", "plan_question_answered"}:
        identity = str(payload.get("slug") or payload.get("question_id") or f"{run_id}:{event_type}")
        entry = TranscriptEntry(
            id=f"plan:{identity}",
            kind=TranscriptKind.PLAN,
            run_id=run_id,
            title=str(payload.get("title") or "Plan"),
            content=str(payload.get("markdown") or payload.get("question") or payload.get("answer") or ""),
            status=str(payload.get("status") or event_type.removeprefix("plan_")),
            metadata=dict(payload),
        )
        current = state.transcript.upsert(entry)
        if current is not entry:
            current.content = entry.content or current.content
            current.status = entry.status
            current.metadata.update(entry.metadata)
            current.touch()
        return Region.TRANSCRIPT | Region.COMPOSER

    if event_type in {"compaction_finished", "context_compacted", "legacy_microcompact"}:
        compaction_id = str(payload.get("compaction_id") or f"{run_id}:{len(state.transcript.order)}")
        legacy = event_type == "legacy_microcompact" or bool(payload.get("legacy"))
        entry = TranscriptEntry(
            id=f"compaction:{compaction_id}",
            kind=TranscriptKind.COMPACTION,
            run_id=run_id,
            title="Legacy microcompact (audit)" if legacy else "Compacted",
            content=str(payload.get("summary_markdown") or payload.get("summary") or ""),
            status=str(payload.get("strategy") or "completed"),
            metadata=dict(payload),
            streaming=bool(state.live.compaction and state.live.compaction.compaction_id == compaction_id),
            expanded=state.transcript.all_steps_expanded,
        )
        current = state.transcript.upsert(entry)
        if current is not entry:
            current.title = entry.title
            current.content = entry.content
            current.status = entry.status
            current.metadata = entry.metadata
            current.streaming = entry.streaming
            current.expanded = current.expanded or entry.expanded
            current.touch()
        return Region.TRANSCRIPT | Region.FOOTER

    if event_type in FINISHED_RUN_EVENTS:
        state.footer.busy = False
        state.live.visible = False
        state.live.phase = "idle"
        state.live.label = ""
        state.live.narration.thinking_started_at = None
        state.live.narration.thinking_visible_until = 0.0
        state.live.narration.thought_visible_until = 0.0
        active_statuses = {"waiting", "preparing", "requested", "running", "awaiting_approval", "review_ready"}
        for item in state.live.items.values():
            if item.status in active_statuses:
                item.status = "done" if event_type == "run_finished" else event_type.removeprefix("run_")
                item.revision += 1
        for entry in list(state.transcript.entries.values()):
            if entry.run_id == run_id:
                if entry.kind == TranscriptKind.TOOL and entry.status in active_statuses:
                    entry.status = "done" if event_type == "run_finished" else event_type.removeprefix("run_")
                entry.streaming = False
                entry.touch()
                if (
                    entry.kind == TranscriptKind.TOOL
                    # Ordinary execution errors remain evidence in the compact
                    # exploration row. Only a user-visible refusal, policy
                    # block, or cancellation must become structural here.
                    and entry.status in {"denied", "blocked", "cancelled"}
                    and entry.metadata.get("activity_group_id")
                ):
                    _detach_activity_member(state, entry)
        for entry in list(state.transcript.entries.values()):
            if entry.kind == TranscriptKind.ACTIVITY_GROUP and entry.run_id == run_id:
                _refresh_activity_group(state, entry)
        if event_type == "run_failed":
            state.transcript.upsert(
                TranscriptEntry(
                    id=f"{run_id}:status:run_failed",
                    kind=TranscriptKind.STATUS,
                    run_id=run_id,
                    title="Run failed",
                    content=_run_failure_content(payload),
                    status="error",
                    metadata=dict(payload),
                )
            )
        return Region.TRANSCRIPT | Region.LIVE | Region.FOOTER

    if event_type in {"run_continued", "verification_started", "verification_finished", "steer_drained"}:
        status_id = f"{run_id}:status:{event_type}:{len(state.transcript.order)}"
        content = str(payload.get("reason") or payload.get("display_text") or payload.get("status") or event_type.replace("_", " "))
        state.transcript.upsert(
            TranscriptEntry(status_id, TranscriptKind.STATUS, run_id=run_id, title=event_type.replace("_", " ").title(), content=content)
        )
        return Region.TRANSCRIPT | Region.LIVE

    if event_type == "undo_applied":
        transaction_id = str(payload.get("transaction_id") or "latest")
        state.transcript.upsert(
            TranscriptEntry(
                id=f"undo:{transaction_id}",
                kind=TranscriptKind.STATUS,
                run_id=run_id,
                title="Undo applied",
                content=transaction_id,
                status="ok",
                metadata=dict(payload),
            )
        )
        return Region.TRANSCRIPT | Region.FOOTER

    return regions


def _run_failure_content(payload: dict[str, Any]) -> str:
    error = " ".join(str(payload.get("error") or "The model request failed.").split())
    if "insufficient balance" in error.casefold():
        return "Provider balance is insufficient (HTTP 402). Check the provider balance or select another configured model."
    return error[:500]


def _current_segment_id(state: AppState, run_id: str) -> str:
    presentation = state.transcript.presentation
    current = presentation.current_segment_by_run.get(run_id)
    if current:
        return current
    segment_id = f"{run_id}:segment:0"
    presentation.current_segment_by_run[run_id] = segment_id
    presentation.segment_counts.setdefault(run_id, 0)
    return segment_id


def _start_execution_segment(state: AppState, run_id: str, anchor_id: str, *, kind: str) -> str:
    """Advance only when a new visible assistant message starts a segment."""

    presentation = state.transcript.presentation
    current = _current_segment_id(state, run_id)
    previous_anchor = presentation.assistant_entry_by_run.get(run_id)
    if previous_anchor and previous_anchor != anchor_id:
        next_seq = presentation.segment_counts.get(run_id, 0) + 1
        presentation.segment_counts[run_id] = next_seq
        old_segment = current
        presentation.active_activity_groups.pop(old_segment, None)
        current = f"{run_id}:segment:{next_seq}"
        presentation.current_segment_by_run[run_id] = current
        presentation.segment_has_content.discard(current)
        try:
            model_call = int(anchor_id.split(":model:", 1)[1].split(":", 1)[0])
        except (IndexError, ValueError):
            model_call = -1
        if model_call >= 0:
            for entry in state.transcript.entries.values():
                if entry.kind == TranscriptKind.THINKING and entry.run_id == run_id and entry.model_call == model_call:
                    entry.metadata["presentation_segment"] = current
    presentation.assistant_entry_by_run[run_id] = anchor_id
    if kind == "assistant":
        presentation.segment_has_content.add(current)
    return current


def _segment_for_entry(state: AppState, entry: TranscriptEntry) -> str:
    segment_id = str(entry.metadata.get("presentation_segment") or "")
    if segment_id:
        return segment_id
    segment_id = _current_segment_id(state, entry.run_id)
    entry.metadata["presentation_segment"] = segment_id
    return segment_id


def _tool_call_binding_key(event: UiEvent) -> str:
    tool_call_id = str(event.payload.get("tool_call_id") or event.payload.get("toolCallId") or "")
    return f"{event.run_id}:tool-call:{tool_call_id}" if tool_call_id else ""


def _tool_index_binding_keys(event: UiEvent) -> tuple[str, ...]:
    tool_index = event.payload.get("tool_index", event.payload.get("tool_call_index", ""))
    if tool_index == "":
        return ()
    keys: list[str] = []
    if event.model_call is not None:
        keys.append(f"{event.run_id}:model:{event.model_call}:tool-index:{tool_index}")
    # A progress event is allowed to omit model_call. This key is only used
    # when it has one unambiguous candidate in the raw transcript.
    keys.append(f"{event.run_id}:tool-index:{tool_index}")
    return tuple(keys)


def _tool_binding_keys(event: UiEvent) -> tuple[str, ...]:
    call_key = _tool_call_binding_key(event)
    return ((call_key,) if call_key else ()) + _tool_index_binding_keys(event)


def _bind_tool_entry(state: AppState, event: UiEvent, entry: TranscriptEntry) -> None:
    for key in _tool_binding_keys(event):
        state.transcript.presentation.bind_tool(key, entry.id)


def _take_pending_progress(state: AppState, event: UiEvent, entry: TranscriptEntry) -> dict[str, Any] | None:
    presentation = state.transcript.presentation
    for key in _tool_binding_keys(event):
        pending = presentation.pending_progress.pop(key, None)
        if pending is not None:
            return pending
    return presentation.pending_progress.pop(entry.id, None)


def _bound_tool_entry(state: AppState, event: UiEvent) -> TranscriptEntry | None:
    payload = event.payload
    presentation = state.transcript.presentation
    tool_call_id = str(payload.get("tool_call_id") or payload.get("toolCallId") or "")
    if tool_call_id:
        entry_id = presentation.tool_bindings.get(_tool_call_binding_key(event))
        entry = state.transcript.entries.get(entry_id or "")
        if entry is not None and entry.kind == TranscriptKind.TOOL:
            return entry
        entry = next(
            (
                candidate
                for candidate in state.transcript.entries.values()
                if candidate.kind == TranscriptKind.TOOL
                and candidate.run_id == event.run_id
                and candidate.tool_call_id == tool_call_id
            ),
            None,
        )
        if entry is not None:
            _bind_tool_entry(state, event, entry)
            return entry
    tool_index = payload.get("tool_index", payload.get("tool_call_index", ""))
    if tool_index != "":
        for key in _tool_index_binding_keys(event):
            entry_id = presentation.tool_bindings.get(key)
            entry = state.transcript.entries.get(entry_id or "")
            if entry is not None and entry.kind == TranscriptKind.TOOL:
                return entry
        candidates = [
            candidate
            for candidate in state.transcript.entries.values()
            if candidate.kind == TranscriptKind.TOOL
            and candidate.run_id == event.run_id
            and candidate.metadata.get("tool_index") == tool_index
            and (event.model_call is None or candidate.model_call == event.model_call)
        ]
        if len(candidates) == 1:
            _bind_tool_entry(state, event, candidates[0])
            return candidates[0]
    return None


def _reduce_tool_progress(state: AppState, event: UiEvent, payload: dict[str, Any]) -> Region:
    presentation = state.transcript.presentation
    entry = _bound_tool_entry(state, event)
    progress = payload.get("progress")
    if entry is None:
        keys = _tool_binding_keys(event)
        if keys:
            presentation.pending_progress[keys[0]] = dict(progress) if isinstance(progress, dict) else {"message": str(progress or "")}
        return Region.LIVE | Region.FOOTER
    entry.metadata["progress"] = progress
    entry.streaming = entry.status not in {"ok", "error", "failed", "denied", "blocked", "cancelled"}
    entry.touch()
    _update_tool_activity(state, entry)
    group_id = str(entry.metadata.get("activity_group_id") or "")
    group = state.transcript.entries.get(group_id)
    if group is not None and group.kind == TranscriptKind.ACTIVITY_GROUP:
        _refresh_activity_group(state, group)
    _sync_live_tool_activity(state)
    return Region.TRANSCRIPT | Region.LIVE | Region.FOOTER


def _model_entry(state: AppState, event: UiEvent, kind: TranscriptKind) -> TranscriptEntry:
    model_call = event.model_call or int(event.payload.get("model_call") or 0)
    entry_id = f"{event.run_id}:model:{model_call}:{kind.value}"
    entry = state.transcript.upsert(
        TranscriptEntry(
            id=entry_id,
            kind=kind,
            run_id=event.run_id,
            model_call=model_call,
            step_key=f"{event.run_id}:model:{model_call}",
            streaming=True,
            expanded=state.transcript.all_steps_expanded if kind == TranscriptKind.THINKING else False,
        )
    )
    entry.metadata.setdefault("presentation_segment", _current_segment_id(state, event.run_id))
    return entry


def _tool_entry(state: AppState, event: UiEvent) -> TranscriptEntry:
    payload = event.payload
    tool_call_id = str(payload.get("tool_call_id") or "")
    tool_index = payload.get("tool_call_index", payload.get("tool_index", ""))
    identity = tool_call_id or str(tool_index)
    presentation = state.transcript.presentation
    if tool_call_id:
        bound_id = presentation.tool_bindings.get(_tool_call_binding_key(event))
        bound = state.transcript.entries.get(bound_id or "")
        if bound is not None and bound.kind == TranscriptKind.TOOL:
            return bound
        existing = next(
            (
                entry
                for entry in state.transcript.entries.values()
                if entry.kind == TranscriptKind.TOOL
                and entry.run_id == event.run_id
                and entry.tool_call_id == tool_call_id
            ),
            None,
        )
        if existing is not None:
            _bind_tool_entry(state, event, existing)
            return existing
    elif tool_index != "":
        for key in _tool_index_binding_keys(event):
            bound_id = presentation.tool_bindings.get(key)
            bound = state.transcript.entries.get(bound_id or "")
            if bound is not None and bound.kind == TranscriptKind.TOOL:
                return bound

    model_call = event.model_call or int(payload.get("model_call") or 0)
    entry_id = f"{event.run_id}:model:{model_call}:tool:{identity}"
    if tool_call_id and tool_index != "":
        provisional = next(
            (
                entry
                for entry in state.transcript.entries.values()
                if entry.kind == TranscriptKind.TOOL
                and entry.run_id == event.run_id
                and entry.model_call == model_call
                and entry.metadata.get("tool_index") == tool_index
            ),
            None,
        )
        if provisional is not None and provisional.id != entry_id:
            old_id = provisional.id
            state.transcript.entries.pop(old_id, None)
            provisional.id = entry_id
            provisional.tool_call_id = tool_call_id
            state.transcript.entries[entry_id] = provisional
            state.transcript.order = [entry_id if candidate == old_id else candidate for candidate in state.transcript.order]
            state.transcript.presentation.replace_entry_id(old_id, entry_id)
            provisional.metadata.setdefault("presentation_segment", _current_segment_id(state, event.run_id))
            _bind_tool_entry(state, event, provisional)
            pending = _take_pending_progress(state, event, provisional)
            if pending is not None:
                provisional.metadata["progress"] = pending
            for group in state.transcript.entries.values():
                if group.kind == TranscriptKind.ACTIVITY_GROUP:
                    group.member_ids = [entry_id if candidate == old_id else candidate for candidate in group.member_ids]
                    _refresh_activity_group(state, group)
            return provisional
    entry = state.transcript.upsert(
        TranscriptEntry(
            id=entry_id,
            kind=TranscriptKind.TOOL,
            run_id=event.run_id,
            model_call=model_call,
            step_key=f"{event.run_id}:model:{model_call}",
            tool_call_id=tool_call_id,
            streaming=True,
            expanded=state.transcript.all_steps_expanded,
        )
    )
    if tool_index != "":
        entry.metadata["tool_index"] = tool_index
    entry.metadata.setdefault("presentation_segment", _current_segment_id(state, event.run_id))
    _bind_tool_entry(state, event, entry)
    pending = _take_pending_progress(state, event, entry)
    if pending is not None:
        entry.metadata["progress"] = pending
        entry.streaming = True
    return entry


def _workspace_source_entry(state: AppState, event: UiEvent) -> TranscriptEntry | None:
    """Find the visible tool row that owns a durable workspace transaction."""

    tool_call_id = str(event.payload.get("tool_call_id") or "")
    if not tool_call_id:
        return None
    for entry_id in reversed(state.transcript.order):
        entry = state.transcript.entries.get(entry_id)
        if (
            entry is not None
            and entry.kind == TranscriptKind.TOOL
            and entry.run_id == event.run_id
            and entry.tool_call_id == tool_call_id
            and not entry.metadata.get("workspace_fallback")
        ):
            return entry
    return None


def _workspace_fallback_entry(state: AppState, event: UiEvent) -> TranscriptEntry:
    """Retain unattributed legacy or recovery transactions as one stable row."""

    payload = event.payload
    transaction_id = str(payload.get("transaction_id") or payload.get("tool_call_id") or "workspace")
    entry = state.transcript.upsert(
        TranscriptEntry(
            id=f"{event.run_id}:workspace:{transaction_id}",
            kind=TranscriptKind.TOOL,
            run_id=event.run_id,
            step_key=f"{event.run_id}:workspace",
            title="Workspace change",
            tool_call_id=str(payload.get("tool_call_id") or transaction_id),
            tool_name=str(payload.get("name") or "workspace_change"),
            expanded=state.transcript.all_steps_expanded,
        )
    )
    entry.metadata["workspace_fallback"] = True
    return entry


def _merge_workspace_change(entry: TranscriptEntry, event_type: str, payload: dict[str, Any]) -> None:
    """Attach transaction facts to the tool row without creating another diff."""

    changed_files = list(payload.get("files_modified") or payload.get("changed_files") or [])
    if entry.metadata.get("workspace_fallback"):
        entry.arguments = {"changed_files": changed_files}
    elif changed_files:
        entry.metadata["changed_files"] = changed_files
    entry.metadata.update(dict(payload))
    review = payload.get("diff_review")
    if isinstance(review, dict):
        entry.metadata["diff_review"] = review
        entry.metadata["diff_preview"] = review

    if event_type == "workspace_change_failed":
        entry.status = "error"
        entry.content = str(payload.get("error") or entry.content)
        entry.expanded = True
    else:
        entry.status = "ok"
    entry.streaming = False
    entry.touch()


def _reduce_exploration_activity(
    state: AppState,
    entry: TranscriptEntry,
    event_type: str,
    payload: dict[str, Any],
) -> None:
    """Fold a tool lifecycle into one stable exploration presentation row."""

    presentation = state.transcript.presentation
    tool_key = entry.id
    category = _exploration_category(entry)
    binding = presentation.tool_projections.get(tool_key)

    # A streamed delta can arrive before the tool name is complete. It must not
    # mount a provisional raw row or decide a segment boundary.
    if event_type == "tool_call_delta" and category is None and binding is None:
        presentation.hide(entry.id)
        return

    if binding is None:
        entry.metadata["presentation_segment"] = _segment_for_entry(state, entry)
        segment_id = _segment_for_entry(state, entry)
        if category is None:
            presentation.tool_projections[tool_key] = ToolPresentationBinding(
                disposition="standalone",
                declared=event_type != "tool_call_delta",
            )
            _close_activity_group(state, segment_id)
            presentation.show(entry.id)
            return
        group = _activity_group_for(state, entry)
        binding = ToolPresentationBinding(
            disposition="grouped",
            group_id=group.id,
            declared=event_type != "tool_call_delta",
        )
        presentation.tool_projections[tool_key] = binding
        if entry.id not in group.member_ids:
            _add_activity_member(group, entry, category)
            entry.metadata["activity_group_id"] = group.id
            presentation.hide(entry.id)
    else:
        binding.declared = binding.declared or event_type != "tool_call_delta"
        if binding.disposition != "grouped":
            presentation.show(entry.id)
            return
        group = state.transcript.entries.get(binding.group_id)
        if category is None or group is None or group.kind != TranscriptKind.ACTIVITY_GROUP:
            _detach_activity_member(state, entry)
            binding.disposition = "standalone"
            binding.group_id = ""
            _close_activity_group(state, _segment_for_entry(state, entry))
            presentation.show(entry.id)
            return

    if event_type == "tool_finished":
        binding.terminal = True
        # Execution errors are useful exploration evidence and remain inside
        # the compact row. A denial, policy block, or cancellation is a user
        # visible outcome, so it becomes its own row and ends this segment.
        if entry.status in {"denied", "blocked", "cancelled"}:
            _detach_activity_member(state, entry)
            binding.disposition = "standalone"
            binding.group_id = ""
            _close_activity_group(state, _segment_for_entry(state, entry))
            return
    _refresh_activity_group(state, group)


def _exploration_category(entry: TranscriptEntry) -> str | None:
    if entry.tool_name in FILE_READ_TOOLS:
        return "read"
    if entry.tool_name in FILE_SEARCH_TOOLS:
        return "search"
    if entry.tool_name in DIRECTORY_LIST_TOOLS:
        return "list"
    if entry.tool_name in WEB_SEARCH_TOOLS:
        return "web_search"
    if entry.tool_name in WEB_FETCH_TOOLS:
        return "web_fetch"
    if entry.tool_name == "Bash":
        if entry.metadata.get("user_direct") or bool(
            entry.arguments.get("run_in_background", entry.arguments.get("runInBackground", False))
        ):
            return None
        return classify_shell_display_category(str(entry.arguments.get("command") or ""))
    return None


def _activity_group_for(state: AppState, entry: TranscriptEntry) -> TranscriptEntry:
    transcript = state.transcript
    presentation = transcript.presentation
    segment_id = _segment_for_entry(state, entry)
    group_id = presentation.active_activity_groups.get(segment_id)
    group = transcript.entries.get(group_id or "")
    if group is not None:
        return group

    index = presentation.activity_group_counts.get(segment_id, 0)
    presentation.activity_group_counts[segment_id] = index + 1
    # Keep the existing entry id shape for old callers while the presentation
    # row gets a segment-based identity below.
    group_id = f"{entry.step_key}:activity:{index}"
    group = TranscriptEntry(
        id=group_id,
        kind=TranscriptKind.ACTIVITY_GROUP,
        run_id=entry.run_id,
        model_call=entry.model_call,
        step_key=segment_id,
        title="Activity",
        activity=ActivitySummary(
            thought_duration_ms=transcript.model_durations_ms.get(entry.step_key),
        ),
        expanded=transcript.all_steps_expanded,
    )
    group.metadata["presentation_segment"] = segment_id
    group.metadata["presentation_row_id"] = f"{entry.run_id}:segment:{presentation.segment_counts.get(entry.run_id, 0)}:group:{index}"
    for thinking in transcript.entries.values():
        if (
            thinking.kind == TranscriptKind.THINKING
            and thinking.run_id == entry.run_id
            and thinking.model_call == entry.model_call
            and str(thinking.metadata.get("presentation_segment") or "") == segment_id
        ):
            group.member_ids.append(thinking.id)
            presentation.hide(thinking.id)
    transcript.entries[group_id] = group
    transcript.order.insert(transcript.order.index(entry.id), group_id)
    presentation.active_activity_groups[segment_id] = group_id
    presentation.register_row(
        PresentationRow(
            id=str(group.metadata["presentation_row_id"]),
            run_id=entry.run_id,
            segment_id=segment_id,
            group_seq=index,
            member_ids=group.member_ids,
            expanded=group.expanded,
        )
    )
    presentation.segment_has_content.add(segment_id)
    return group


def _add_activity_member(group: TranscriptEntry, entry: TranscriptEntry, category: str) -> None:
    assert group.activity is not None
    group.member_ids.append(entry.id)
    summary = group.activity
    if category == "read":
        if entry.tool_name == "Bash":
            summary.read_operation_count += 1
        else:
            target = _read_target(entry)
            if target:
                if target not in summary.read_targets:
                    summary.read_targets.append(target)
            else:
                summary.read_operation_count += 1
    elif category == "search":
        summary.search_count += 1
    elif category == "list":
        summary.list_count += 1
    elif category == "web_search":
        summary.web_search_count += 1
    elif category == "web_fetch":
        summary.web_fetch_count += 1
    elif category == "shell":
        summary.shell_count += 1
        if entry.started_at is not None and summary.shell_started_at is None:
            summary.shell_started_at = entry.started_at


def _read_target(entry: TranscriptEntry) -> str:
    for key in ("file_path", "path", "artifact_ref", "tool_call_id"):
        value = entry.arguments.get(key) or entry.metadata.get(key)
        if value:
            return str(value)
    return ""


def _activity_hint(entry: TranscriptEntry, category: str) -> str:
    arguments = entry.arguments
    if entry.tool_name == "Bash":
        command = normalize_shell_command(str(arguments.get("command") or ""))
        return f"$ {command}" if command else ""
    if category == "read":
        return _read_target(entry)
    if category == "search":
        return str(arguments.get("pattern") or arguments.get("query") or "")
    if category == "list":
        return str(arguments.get("path") or arguments.get("directory") or "")
    if category == "web_search":
        return str(arguments.get("query") or "web")
    if category == "web_fetch":
        return str(arguments.get("url") or "web page")
    return str(arguments.get("command") or "")


def _refresh_activity_group(state: AppState, group: TranscriptEntry) -> None:
    _rebuild_activity_counts(state, group)
    summary = group.activity
    if summary is None:
        return
    members = [state.transcript.entries[item_id] for item_id in group.member_ids if item_id in state.transcript.entries]
    thought_durations = [member.duration_ms for member in members if member.kind == TranscriptKind.THINKING and member.duration_ms is not None]
    if thought_durations:
        summary.thought_duration_ms = sum(thought_durations)
    tools = [member for member in members if member.kind == TranscriptKind.TOOL]
    active_statuses = {"preparing", "requested", "running", "awaiting_approval", "review_ready"}
    failures = {"error", "failed"}
    summary.failed_count = sum(member.status in failures for member in tools)
    summary.cancelled_count = sum(member.status == "cancelled" for member in tools)
    now = monotonic()
    summary.advance_hint(now=now)
    for member in tools:
        category = _exploration_category(member)
        if category is None:
            continue
        summary.update_hint(_activity_hint(member, category), now=now)
        if category == "shell" and member.started_at is not None and summary.shell_started_at is None:
            summary.shell_started_at = member.started_at
    active_member = next((member for member in reversed(tools) if member.streaming or member.status in active_statuses), None)
    if active_member is not None:
        summary.live_hint = summary.latest_hint
    else:
        summary.live_hint = ""
    group.streaming = any(member.streaming or member.status in active_statuses for member in tools)
    if group.streaming:
        group.status = "running"
    elif summary.failed_count:
        group.status = "error"
    elif summary.cancelled_count:
        group.status = "cancelled"
    else:
        group.status = "ok"
    group.touch()
    row_id = str(group.metadata.get("presentation_row_id") or "")
    row = state.transcript.presentation.row_for(row_id)
    if row is not None:
        row.member_ids = list(group.member_ids)
        row.status = group.status
        row.expanded = group.expanded
        row.latest_hint = summary.latest_hint
        row.hint_visible_until = summary.hint_visible_until
        row.touch()


def _sync_activity_thinking(state: AppState, thinking: TranscriptEntry) -> None:
    if thinking.duration_ms is not None:
        state.transcript.model_durations_ms[thinking.step_key] = thinking.duration_ms
    segment_id = str(thinking.metadata.get("presentation_segment") or "")
    for group in state.transcript.entries.values():
        if group.kind != TranscriptKind.ACTIVITY_GROUP or group.activity is None:
            continue
        if segment_id and str(group.metadata.get("presentation_segment") or group.step_key) != segment_id:
            continue
        if not segment_id and group.step_key != thinking.step_key:
            continue
        group.activity.thought_duration_ms = thinking.duration_ms
        if thinking.id not in group.member_ids:
            group.member_ids.append(thinking.id)
            order_index = {entry_id: index for index, entry_id in enumerate(state.transcript.order)}
            group.member_ids.sort(key=lambda entry_id: order_index.get(entry_id, len(order_index)))
            state.transcript.presentation.hide(thinking.id)
        _refresh_activity_group(state, group)


def _close_activity_group(state: AppState, step_key: str) -> None:
    state.transcript.presentation.active_activity_groups.pop(step_key, None)


def _detach_activity_member(state: AppState, entry: TranscriptEntry) -> None:
    group_id = str(entry.metadata.pop("activity_group_id", ""))
    binding = state.transcript.presentation.tool_projections.get(entry.id)
    if binding is not None:
        binding.disposition = "standalone"
        binding.group_id = ""
    state.transcript.presentation.show(entry.id)
    group = state.transcript.entries.get(group_id)
    if group is None or group.kind != TranscriptKind.ACTIVITY_GROUP:
        return
    group.member_ids = [member_id for member_id in group.member_ids if member_id != entry.id]
    tool_members = [
        member_id
        for member_id in group.member_ids
        if (member := state.transcript.entries.get(member_id)) is not None and member.kind == TranscriptKind.TOOL
    ]
    if not tool_members:
        for member_id in group.member_ids:
            state.transcript.presentation.show(member_id)
        state.transcript.entries.pop(group.id, None)
        state.transcript.order = [entry_id for entry_id in state.transcript.order if entry_id != group.id]
        row_id = str(group.metadata.get("presentation_row_id") or "")
        if row_id:
            state.transcript.presentation.rows.pop(row_id, None)
            state.transcript.presentation.row_order = [row for row in state.transcript.presentation.row_order if row != row_id]
        if state.transcript.presentation.active_activity_groups.get(group.step_key) == group.id:
            _close_activity_group(state, group.step_key)
        return
    _rebuild_activity_counts(state, group)
    _refresh_activity_group(state, group)


def _rebuild_activity_counts(state: AppState, group: TranscriptEntry) -> None:
    summary = group.activity
    if summary is None:
        return
    duration = summary.thought_duration_ms
    latest_hint = summary.latest_hint
    pending_hint = summary.pending_hint
    hint_visible_until = summary.hint_visible_until
    shell_started_at = summary.shell_started_at
    live_hint = summary.live_hint
    member_ids = list(group.member_ids)
    group.activity = ActivitySummary(
        thought_duration_ms=duration,
        latest_hint=latest_hint,
        pending_hint=pending_hint,
        hint_visible_until=hint_visible_until,
        shell_started_at=shell_started_at,
        live_hint=live_hint,
    )
    group.member_ids = []
    for member_id in member_ids:
        member = state.transcript.entries.get(member_id)
        if member is None:
            continue
        if member.kind != TranscriptKind.TOOL:
            group.member_ids.append(member_id)
            continue
        category = _exploration_category(member)
        if category is not None:
            _add_activity_member(group, member, category)


def entry_is_hidden_by_group(
    state: AppState,
    entry_id: str,
    *,
    transcript: TranscriptState | None = None,
) -> bool:
    source = transcript or state.transcript
    if entry_id in source.presentation.hidden_entry_ids:
        return True
    for entry in source.entries.values():
        if entry.kind == TranscriptKind.STEP_SUMMARY and not entry.expanded and entry_id in entry.member_ids:
            return True
    return False


def _count_stream_chars(state: AppState, delta: str) -> None:
    """累计本次 run 的流式字符数，供左下角活动行估算实时 token 数。

    与 Claude Code 一致，用流式字符数而非 API usage（usage 只在请求结束时才有）。
    delta 每批到达都刷新 last_stream_at，作为卡住检测的时间基准。
    """
    if delta:
        state.live.stream_chars += len(delta)
        state.live.last_stream_at = monotonic()


def _narration_label(state: AppState, fallback: str) -> str:
    active_tasks = [
        state.workspace.tasks[task_id]
        for task_id in state.workspace.task_order
        if task_id in state.workspace.tasks
        and str(state.workspace.tasks[task_id].get("status") or "") in {"in_progress", "running"}
    ]
    if active_tasks:
        task = active_tasks[-1]
        return str(task.get("active_form") or task.get("subject") or fallback)
    return fallback


def _compact_estimated_progress(elapsed_seconds: float) -> int:
    seconds = max(0.0, elapsed_seconds)
    return min(95, round((1 - exp(-seconds / 90.0)) * 100))


def _show_completed_thought(state: AppState, duration_ms: int, *, now: float) -> None:
    """Respect the short thinking dwell before replacing it with its duration."""

    narration = state.live.narration
    narration.thought_duration_ms = duration_ms
    if narration.thinking_started_at is not None and now < narration.thinking_visible_until:
        state.live.phase = "thinking"
        state.live.visible = True
        state.live.label = _narration_label(state, "Thinking...")
        return
    narration.thinking_started_at = None
    narration.thinking_visible_until = 0.0
    narration.thought_visible_until = now + 2.0
    state.live.phase = "thought"
    state.live.visible = True
    state.live.label = _narration_label(state, f"Thought for {max(1, (duration_ms + 999) // 1000)}s")


def _collapse_old_steps(state: AppState) -> None:
    grouped_members = {
        member_id
        for entry in state.transcript.entries.values()
        if entry.kind == TranscriptKind.ACTIVITY_GROUP
        for member_id in entry.member_ids
    }
    run_ids = {entry.run_id for entry in state.transcript.entries.values() if entry.run_id}
    for run_id in run_ids:
        steps = [
            state.transcript.entries[entry_id]
            for entry_id in state.transcript.order
            if entry_id in state.transcript.entries
            and state.transcript.entries[entry_id].run_id == run_id
            and state.transcript.entries[entry_id].kind
            in {TranscriptKind.THINKING, TranscriptKind.TOOL, TranscriptKind.ACTIVITY_GROUP}
            and entry_id not in grouped_members
            and state.transcript.entries[entry_id].status not in {"running", "requested", "preparing", "awaiting_approval"}
            and not state.transcript.entries[entry_id].streaming
        ]
        old = steps[:-30]
        summary_id = f"{run_id}:step-summary"
        summary = state.transcript.entries.get(summary_id)
        if not old:
            continue
        if summary is None:
            summary = TranscriptEntry(
                id=summary_id,
                kind=TranscriptKind.STEP_SUMMARY,
                run_id=run_id,
                title="Earlier steps",
                expanded=False,
            )
            first_index = min(state.transcript.order.index(item.id) for item in old)
            state.transcript.entries[summary_id] = summary
            state.transcript.order.insert(first_index, summary_id)
        summary.member_ids = [item.id for item in old]
        thinking = sum(item.kind == TranscriptKind.THINKING for item in old)
        tools = sum(item.kind in {TranscriptKind.TOOL, TranscriptKind.ACTIVITY_GROUP} for item in old)
        summary.content = f"thought {thinking} times, used {tools} tools"
        summary.metadata = {"thinking_count": thinking, "tool_count": tools}
        summary.touch()
        for item in old:
            item.expanded = False
            item.metadata["auto_summary"] = True


def _update_tool_activity(state: AppState, entry: TranscriptEntry) -> None:
    activity_id = f"tool:{entry.tool_call_id or entry.id}"
    item = state.live.items.get(activity_id)
    if item is None:
        item = ActivityItem(activity_id, entry.tool_name or "Tool")
        state.live.items[activity_id] = item
        state.live.order.append(activity_id)
    item.label = tool_activity_summary(entry, state)
    item.detail = _tool_detail(entry)
    item.status = entry.status
    item.revision += 1


def _sync_live_tool_activity(state: AppState) -> None:
    active_statuses = {"preparing", "requested", "running", "awaiting_approval", "review_ready"}
    active = [state.live.items[item_id] for item_id in state.live.order if state.live.items[item_id].status in active_statuses]
    if active:
        state.live.visible = True
        state.live.phase = "tool"
        state.live.narration.source = "tool"
        state.live.label = _narration_label(state, active[-1].label)
        return
    state.live.visible = False
    state.live.phase = "waiting"
    state.live.label = ""


def _reduce_tasks(state: AppState, payload: dict[str, Any]) -> None:
    items = payload.get("tasks")
    if not isinstance(items, list):
        item = payload.get("task")
        items = [item] if isinstance(item, dict) else []
    for item in items:
        if not isinstance(item, dict):
            continue
        task_id = str(item.get("id") or item.get("task_id") or "")
        if not task_id:
            continue
        if task_id not in state.workspace.task_order:
            state.workspace.task_order.append(task_id)
        state.workspace.tasks[task_id] = {**state.workspace.tasks.get(task_id, {}), **item}
    active = {"pending", "in_progress", "running", "blocked"}
    state.footer.active_tasks = sum(str(item.get("status") or "") in active for item in state.workspace.tasks.values())
    if state.live.visible and state.live.phase != "idle":
        state.live.label = _narration_label(state, state.live.label)


def _reduce_agent(state: AppState, event: UiEvent, event_type: str, payload: dict[str, Any]) -> None:
    agent_id = str(payload.get("sub_run_id") or payload.get("agent_id") or payload.get("subRunId") or payload.get("agentId") or "")
    if not agent_id:
        return
    if agent_id not in state.workspace.agent_order:
        state.workspace.agent_order.append(agent_id)
    current = state.workspace.agents.get(agent_id)
    if current is None:
        current = AgentViewState.from_payload({**payload, "agent_id": agent_id})
        current.started_at = monotonic()
        state.workspace.agents[agent_id] = current
    current.name = str(payload.get("agent_name") or payload.get("agent") or current.name)
    current.task = str(payload.get("task") or payload.get("description") or current.task)
    current.task_id = str(payload.get("task_id") or payload.get("taskId") or current.task_id)
    current.model = str(payload.get("model") or current.model)
    current.effort = str(payload.get("effort") or current.effort)
    current.parent_tool_call_id = str(payload.get("parent_tool_call_id") or current.parent_tool_call_id)
    current.step_key = current.step_key or event.step_key
    current.background = bool(payload.get("background", current.background))
    current.transcript_ref = str(payload.get("transcript_ref") or current.transcript_ref)
    current.result_ref = str(payload.get("result_ref") or payload.get("artifact_ref") or current.result_ref)
    current.parent_agent_id = str(payload.get("parent_agent_id") or current.parent_agent_id)
    current.depth = int(payload.get("depth") or current.depth)
    current.context_mode = str(payload.get("context_mode") or payload.get("contextMode") or current.context_mode)
    current.run_generation = max(current.run_generation, int(payload.get("run_generation") or payload.get("runGeneration") or current.run_generation))
    current.resume_count = max(current.resume_count, int(payload.get("resume_count") or payload.get("resumeCount") or current.resume_count))
    current.worktree_id = str(payload.get("worktree_id") or payload.get("worktreeId") or current.worktree_id)
    current.worktree_path = str(payload.get("worktree_path") or payload.get("worktreePath") or current.worktree_path)
    current.output_scan = str(payload.get("output_scan") or payload.get("outputScan") or current.output_scan)
    scan_markers = payload.get("scan_markers") or payload.get("scanMarkers")
    if isinstance(scan_markers, list):
        current.scan_markers = [str(item) for item in scan_markers]
    pending_messages = payload.get("pending_messages") or payload.get("pendingMessages")
    if isinstance(pending_messages, list):
        current.pending_messages = [str(item) for item in pending_messages]

    usage = dict(payload.get("usage") or {})
    current.input_tokens = max(current.input_tokens, int(usage.get("input_tokens") or payload.get("input_tokens") or 0))
    current.output_tokens = max(current.output_tokens, int(usage.get("output_tokens") or payload.get("output_tokens") or 0))
    current.model_calls = max(current.model_calls, int(payload.get("model_calls") or payload.get("model_call") or 0))
    current.duration_ms = max(current.duration_ms, int(payload.get("duration_ms") or 0))
    result_payload = payload.get("result")
    if isinstance(result_payload, dict):
        current.outcome = str(result_payload.get("status") or current.outcome)
        current.termination_reason = str(result_payload.get("termination_reason") or current.termination_reason)
    elif str(payload.get("status") or "") in {"ok", "partial", "blocked", "error", "paused"}:
        current.outcome = str(payload.get("status") or current.outcome)
    current.termination_reason = str(payload.get("termination_reason") or current.termination_reason)

    tool_call_id = str(payload.get("tool_call_id") or "")
    tool_name = str(payload.get("name") or "")
    if event_type.endswith("model_started"):
        current.phase = "running"
        current.latest_activity = "Waiting for model..."
    elif event_type.endswith("assistant_message"):
        current.phase = "running"
        current.latest_text = str(payload.get("content") or "").strip()
        current.latest_activity = "Response ready"
    elif event_type.endswith("permission_requested"):
        current.phase = "waiting_permission"
        current.active_tool = tool_name
        current.latest_activity = f"Waiting for permission: {tool_name or 'tool'}"
    elif event_type.endswith("permission_resolved"):
        current.phase = "running"
        current.active_tool = ""
        current.latest_activity = f"Permission resolved: {tool_name or 'tool'}"
    elif event_type.endswith("tool_requested") or event_type.endswith("tool_started"):
        waiting_for_permission = event_type.endswith("tool_requested") and str(payload.get("decision") or "") == "ask"
        current.phase = "waiting_permission" if waiting_for_permission else "running"
        current.active_tool = tool_name
        current.latest_activity = (
            f"Waiting for permission: {tool_name}" if waiting_for_permission else _agent_tool_activity(tool_name, payload)
        )
        if tool_call_id and tool_call_id not in current.tool_call_ids:
            current.tool_call_ids.append(tool_call_id)
        current.tool_count = max(current.tool_count, len(current.tool_call_ids))
    elif event_type.endswith("tool_finished"):
        if tool_call_id and tool_call_id not in current.tool_call_ids:
            current.tool_call_ids.append(tool_call_id)
        current.tool_count = max(current.tool_count, len(current.tool_call_ids))
        current.active_tool = ""
        current.latest_activity = f"Used {tool_name}" if tool_name else "Tool finished"
        if str(payload.get("status") or "") in {"error", "failed", "denied"}:
            current.error = _last_line(str(payload.get("result") or ""))
    elif event_type.endswith("finished") or event_type.endswith("completed"):
        result_status = str(payload.get("status") or "completed")
        current.phase = "blocked" if result_status == "blocked" else "completed"
        current.outcome = result_status if result_status in {"ok", "partial"} else current.outcome
        current.finished_at = monotonic()
        current.tool_count = max(current.tool_count, int(payload.get("tool_steps") or 0))
        result = payload.get("result")
        if isinstance(result, dict):
            current.result = str(result.get("headline") or result.get("summary") or current.result)
        else:
            current.result = str(payload.get("summary") or result or current.result)
        current.latest_activity = current.result or "Completed"
    elif event_type.endswith("blocked"):
        current.phase = "blocked"
        current.outcome = "blocked"
        current.finished_at = monotonic()
        current.error = str(payload.get("summary") or payload.get("error") or current.error)
        current.latest_activity = _last_line(current.error) or "Blocked"
    elif event_type.endswith("paused"):
        current.phase = "paused"
        current.outcome = "paused"
        current.finished_at = monotonic()
        current.result = str(payload.get("summary") or current.result)
        current.latest_activity = current.termination_reason or "Paused; send guidance to resume"
    elif event_type.endswith("failed"):
        status = str(payload.get("status") or "failed")
        current.phase = "cancelled" if status == "cancelled" else ("blocked" if status == "blocked" else "failed")
        current.finished_at = monotonic()
        current.error = str(payload.get("error") or payload.get("summary") or "Agent failed")
        current.outcome = "error"
        current.latest_activity = _last_line(current.error)
    elif event_type.endswith("idle"):
        current.phase = "idle"
        current.finished_at = monotonic()
        current.latest_activity = str(payload.get("last_event") or "Waiting for more work")
    else:
        current.phase = str(payload.get("status") or payload.get("phase") or current.phase or "running")
        current.latest_activity = str(payload.get("last_event") or current.latest_activity)
    current.touch()
    _link_agent_tool(state, current)
    _reduce_agent_timeline(state, current, event_type, payload)
    active = {"queued", "running", "waiting_permission"}
    state.footer.active_agents = sum(item.phase in active for item in state.workspace.agents.values())


def _reduce_agent_timeline(
    state: AppState,
    agent: AgentViewState,
    event_type: str,
    payload: dict[str, Any],
) -> None:
    """Project live child events without writing their detail into main transcript."""

    transcript = state.workspace.agent_transcripts.setdefault(agent.id, TranscriptState())
    model_call = int(payload.get("model_call") or payload.get("modelCall") or agent.model_calls or 0)
    if event_type.endswith("started") and event_type in {"agent_started", "subagent_started"}:
        entry = transcript.upsert(
            TranscriptEntry(
                id=f"{agent.id}:user",
                kind=TranscriptKind.USER,
                run_id=agent.id,
                title="Delegated task",
                content=agent.task,
                status="running",
            )
        )
        entry.content = agent.task or entry.content
        entry.status = "running"
        entry.touch()
        return
    if event_type.endswith("user_message"):
        sequence = sum(1 for item in transcript.entries.values() if item.kind == TranscriptKind.USER)
        entry = transcript.upsert(
            TranscriptEntry(
                id=f"{agent.id}:user:{sequence}",
                kind=TranscriptKind.USER,
                run_id=agent.id,
                title="You",
                content=str(payload.get("content") or ""),
                status="ok",
            )
        )
        entry.content = str(payload.get("content") or entry.content)
        entry.touch()
        return
    if event_type.endswith("model_started"):
        entry = transcript.upsert(
            TranscriptEntry(
                id=f"{agent.id}:model:{model_call}:thinking",
                kind=TranscriptKind.THINKING,
                run_id=agent.id,
                model_call=model_call,
                title="Thinking",
                content="",
                status="running",
                streaming=True,
            )
        )
        entry.status = "running"
        entry.streaming = True
        entry.touch()
        return
    if event_type.endswith("assistant_message"):
        thinking = transcript.entries.get(f"{agent.id}:model:{model_call}:thinking")
        if thinking is not None:
            thinking.streaming = False
            thinking.status = "ok"
            thinking.touch()
        entry = transcript.upsert(
            TranscriptEntry(
                id=f"{agent.id}:model:{model_call}:assistant",
                kind=TranscriptKind.ASSISTANT,
                run_id=agent.id,
                model_call=model_call,
                title=agent.name,
            )
        )
        entry.content = str(payload.get("content") or entry.content)
        entry.status = "ok"
        entry.streaming = False
        entry.touch()
        return
    if event_type.endswith(("tool_requested", "tool_started", "tool_finished")):
        tool_call_id = str(payload.get("tool_call_id") or payload.get("toolCallId") or "tool")
        entry = transcript.upsert(
            TranscriptEntry(
                id=f"{agent.id}:model:{model_call}:tool:{tool_call_id}",
                kind=TranscriptKind.TOOL,
                run_id=agent.id,
                model_call=model_call,
                step_key=f"{agent.id}:model:{model_call}",
                tool_call_id=tool_call_id,
                tool_name=str(payload.get("name") or "tool"),
                title=str(payload.get("name") or "tool"),
            )
        )
        entry.tool_name = str(payload.get("name") or entry.tool_name)
        entry.title = entry.tool_name
        entry.arguments = dict(payload.get("arguments") or entry.arguments)
        entry.metadata.update(dict(payload.get("metadata") or {}))
        if "result" in payload:
            entry.content = str(payload.get("result") or "")
        entry.status = {
            "agent_tool_requested": "requested",
            "subagent_tool_requested": "requested",
            "agent_tool_started": "running",
            "subagent_tool_started": "running",
        }.get(event_type, str(payload.get("status") or "ok"))
        entry.streaming = event_type.endswith(("tool_requested", "tool_started"))
        entry.touch()


def _link_agent_tool(state: AppState, agent: AgentViewState) -> None:
    if not agent.parent_tool_call_id:
        return
    for entry in state.transcript.entries.values():
        if entry.kind == TranscriptKind.TOOL and entry.tool_call_id == agent.parent_tool_call_id:
            entry.metadata["agent_id"] = agent.id
            agent.step_key = entry.step_key or agent.step_key
            entry.touch()
            group = state.transcript.entries.get(f"{entry.step_key}:group:agent")
            if group is not None:
                group.touch()
            return


def _agent_tool_activity(name: str, payload: dict[str, Any]) -> str:
    entry = TranscriptEntry(
        id="agent-activity",
        kind=TranscriptKind.TOOL,
        tool_name=name,
        arguments=dict(payload.get("arguments") or {}),
        metadata=dict(payload.get("metadata") or {}),
        status="running",
        streaming=True,
    )
    return tool_activity_summary(entry)


def _last_line(value: str) -> str:
    lines = [line.strip() for line in value.splitlines() if line.strip()]
    return lines[-1][:200] if lines else ""


def _context_detail(payload: dict[str, Any]) -> str:
    active = int(payload.get("estimated_input_tokens") or 0)
    total = int(payload.get("context_window_tokens") or 0)
    return f"Context {active:,}/{total:,}" if total else "Context ready"


def _tool_detail(entry: TranscriptEntry) -> str:
    progress = entry.metadata.get("progress")
    if isinstance(progress, dict):
        for key in ("message", "line", "status", "phase", "output"):
            if progress.get(key):
                return str(progress[key])[:160]
        if progress:
            return str(progress)[:160]
    for key in ("path", "query", "url", "command", "task"):
        if entry.arguments.get(key):
            return str(entry.arguments[key])[:160]
    return entry.content[:160]
