"""Runtime event normalization and pure AppState reduction."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntFlag, auto
from time import monotonic
from typing import Any

from agentlab.session_runtime import SessionEvent
from agentlab.tui.renderers import tool_activity_summary
from agentlab.tui.state import ActivitySummary, AgentViewState, ActivityItem, AppState, TranscriptEntry, TranscriptKind, TranscriptState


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
AGENT_TOOLS = {"Agent", "SendMessage"}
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
    model_call: int = 0
    step_key: str = ""


def adapt_runtime_event(event_type: str, payload: dict[str, Any]) -> UiEvent:
    data = dict(payload)
    run_id = str(data.get("run_id") or "")
    model_call = int(data.get("model_call") or data.get("modelCall") or 0)
    tool_call_id = str(data.get("tool_call_id") or data.get("toolCallId") or "")
    tool_index = data.get("tool_index", data.get("tool_call_index", ""))
    step_key = f"{run_id}:model:{model_call}:tool:{tool_call_id or tool_index}" if tool_call_id or tool_index != "" else f"{run_id}:model:{model_call}"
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
        return adapt_runtime_event("microcompaction_finished", {"run_id": str(event.payload.get("run_id") or ""), **event.payload})
    if event.type == "plan_state":
        return adapt_runtime_event("plan_replayed", {"status": event.payload.get("state", ""), **event.payload})
    if event.type == "transaction_event":
        payload = dict(event.payload)
        return adapt_runtime_event(str(payload.pop("event", "workspace_change_committed")), payload)
    if event.type == "checkpoint_created":
        return adapt_runtime_event("checkpoint_created", dict(event.payload))
    if event.type == "rewind_event":
        return adapt_runtime_event("rewind_completed", dict(event.payload))
    return None


def reduce_event(state: AppState, event: UiEvent) -> Region:
    event_type = event.type
    payload = event.payload
    run_id = event.run_id
    regions = Region.FOOTER

    if event_type == "run_started":
        state.live.items.clear()
        state.live.order.clear()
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
        state.live.label = "Preparing context..." if event_type == "model_context_prepared" else "Waiting for model..."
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
        state.live.phase = "waiting"
        state.live.visible = False
        state.live.label = ""
        return Region.TRANSCRIPT | Region.LIVE

    if event_type in {"microcompact_start", "full_compact_start", "compact_restore_start"}:
        labels = {
            "microcompact_start": ("Microcompacting", "Clearing old tool results"),
            "full_compact_start": ("Compacting conversation", "Generating handoff summary"),
            "compact_restore_start": ("Restoring context", "Reattaching durable session state"),
        }
        title, detail = labels[event_type]
        item_id = f"{run_id}:compact:{event_type}"
        state.live.items[item_id] = ActivityItem(item_id, title, detail, status="waiting")
        if item_id not in state.live.order:
            state.live.order.append(item_id)
        state.live.visible = True
        state.live.phase = "waiting"
        state.live.label = detail
        return Region.LIVE | Region.FOOTER

    if event_type in {"microcompact_end", "full_compact_end", "compact_restore_end", "compact_failed", "compact_circuit_breaker"}:
        for item in state.live.items.values():
            if ":compact:" in item.id and item.status in {"waiting", "running", "preparing"}:
                item.status = "error" if event_type in {"compact_failed", "compact_circuit_breaker"} else "done"
                item.revision += 1
        state.live.label = "" if event_type not in {"compact_failed", "compact_circuit_breaker"} else "Compaction failed"
        state.live.visible = event_type in {"compact_failed", "compact_circuit_breaker"}
        return Region.LIVE | Region.FOOTER

    if event_type in {"thinking_delta", "thinking_message"}:
        entry = _model_entry(state, event, TranscriptKind.THINKING)
        if event_type == "thinking_delta":
            if entry.started_at is None:
                entry.started_at = monotonic()
            entry.content += str(payload.get("delta") or "")
            entry.streaming = True
        else:
            entry.content = str(payload.get("content") or entry.content)
            entry.streaming = False
            if entry.duration_ms is None and entry.started_at is not None:
                entry.duration_ms = max(0, round((monotonic() - entry.started_at) * 1000))
            entry.status = "ok"
        entry.title = "Thinking"
        entry.touch()
        _sync_activity_thinking(state, entry)
        state.live.phase = "thinking"
        state.live.visible = False
        if event_type == "thinking_message":
            _collapse_old_steps(state)
        return Region.TRANSCRIPT | Region.LIVE

    if event_type in {"assistant_delta", "assistant_progress", "assistant_message"}:
        entry = _model_entry(state, event, TranscriptKind.ASSISTANT)
        if event_type == "assistant_delta":
            entry.content += str(payload.get("delta") or "")
            entry.streaming = True
        else:
            entry.content = str(payload.get("content") or entry.content)
            entry.streaming = event_type == "assistant_progress"
        entry.title = "AgentLab"
        entry.touch()
        state.live.phase = "composing"
        state.live.visible = entry.streaming
        state.live.label = "Writing response..." if entry.streaming else ""
        if event_type == "assistant_message":
            _collapse_old_steps(state)
        return Region.TRANSCRIPT | Region.LIVE

    if event_type == "tool_call_delta":
        entry = _tool_entry(state, event)
        entry.title = str(payload.get("name") or entry.tool_name or "Preparing tool")
        entry.tool_name = str(payload.get("name") or entry.tool_name)
        entry.arguments_text += str(payload.get("arguments_delta") or "")
        entry.status = "preparing"
        entry.streaming = True
        entry.touch()
        _update_tool_activity(state, entry)
        _sync_live_tool_activity(state)
        return Region.TRANSCRIPT | Region.LIVE

    if event_type in {"tool_requested", "permission_requested", "tool_started", "tool_progress", "tool_finished"}:
        entry = _tool_entry(state, event)
        entry.tool_name = str(payload.get("name") or entry.tool_name or "unknown_tool")
        entry.title = entry.tool_name
        entry.arguments = dict(payload.get("arguments") or entry.arguments)
        entry.metadata.update(dict(payload.get("metadata") or {}))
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

    if event_type in {"workspace_change_prepared", "workspace_change_committed", "workspace_change_failed", "workspace_recovery_resolved", "run_diff_ready"}:
        transaction_id = str(payload.get("transaction_id") or payload.get("tool_call_id") or "workspace")
        entry = state.transcript.upsert(
            TranscriptEntry(
                id=f"{run_id}:workspace:{transaction_id}",
                kind=TranscriptKind.TOOL,
                run_id=run_id,
                step_key=f"{run_id}:workspace",
                title="Workspace change",
                tool_call_id=str(payload.get("tool_call_id") or transaction_id),
                tool_name=str(payload.get("name") or "workspace_change"),
                expanded=state.transcript.all_steps_expanded,
            )
        )
        entry.arguments = {"changed_files": list(payload.get("files_modified") or payload.get("changed_files") or [])}
        entry.metadata.update(dict(payload))
        review = payload.get("diff_review")
        if isinstance(review, dict):
            entry.metadata["diff_review"] = review
            entry.metadata["diff_preview"] = review
        entry.status = {
            "workspace_change_prepared": "review_ready",
            "workspace_change_committed": "ok",
            "workspace_change_failed": "error",
            "workspace_recovery_resolved": "ok",
            "run_diff_ready": "ok",
        }[event_type]
        entry.content = str(payload.get("error") or "")
        entry.streaming = event_type == "workspace_change_prepared"
        entry.expanded = entry.status in {"review_ready", "error"}
        entry.touch()
        _update_tool_activity(state, entry)
        _sync_live_tool_activity(state)
        return Region.TRANSCRIPT | Region.LIVE | Region.FOOTER

    if event_type == "checkpoint_created":
        state.transcript.upsert(
            TranscriptEntry(
                id=f"checkpoint:{payload.get('checkpoint_id') or run_id}",
                kind=TranscriptKind.STATUS,
                run_id=run_id,
                title="Checkpoint created",
                content=str(payload.get("message_id") or payload.get("checkpoint_id") or ""),
                status="ok",
                metadata=dict(payload),
            )
        )
        return Region.TRANSCRIPT | Region.FOOTER

    if event_type in {"rewind_started", "rewind_completed", "rewind_failed"}:
        state.transcript.upsert(
            TranscriptEntry(
                id=f"rewind:{payload.get('checkpoint_id') or len(state.transcript.order)}",
                kind=TranscriptKind.STATUS,
                run_id=run_id,
                title="Rewind",
                content=str(payload.get("error") or payload.get("checkpoint_id") or ""),
                status="error" if event_type == "rewind_failed" else "ok",
                metadata=dict(payload),
            )
        )
        return Region.TRANSCRIPT | Region.FOOTER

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

    if event_type in {"compaction_finished", "context_compacted", "microcompaction_finished", "microcompact_end"}:
        compaction_id = str(payload.get("compaction_id") or f"{run_id}:{len(state.transcript.order)}")
        state.transcript.upsert(
            TranscriptEntry(
                id=f"compaction:{compaction_id}",
                kind=TranscriptKind.COMPACTION,
                run_id=run_id,
                title="Context microcompacted" if event_type in {"microcompaction_finished", "microcompact_end"} else "Context compacted",
                content=str(payload.get("summary_markdown") or payload.get("summary") or ""),
                status=str(payload.get("strategy") or "completed"),
                metadata=dict(payload),
                expanded=state.transcript.all_steps_expanded,
            )
        )
        return Region.TRANSCRIPT | Region.FOOTER

    if event_type in FINISHED_RUN_EVENTS:
        state.footer.busy = False
        state.live.visible = False
        state.live.phase = "idle"
        state.live.label = ""
        active_statuses = {"waiting", "preparing", "requested", "running", "awaiting_approval", "review_ready"}
        for item in state.live.items.values():
            if item.status in active_statuses:
                item.status = "done" if event_type == "run_finished" else event_type.removeprefix("run_")
                item.revision += 1
        for entry in state.transcript.entries.values():
            if entry.run_id == run_id:
                if entry.kind == TranscriptKind.TOOL and entry.status in active_statuses:
                    entry.status = "done" if event_type == "run_finished" else event_type.removeprefix("run_")
                entry.streaming = False
                entry.touch()
        for entry in state.transcript.entries.values():
            if entry.kind == TranscriptKind.ACTIVITY_GROUP and entry.run_id == run_id:
                _refresh_activity_group(state, entry)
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


def _model_entry(state: AppState, event: UiEvent, kind: TranscriptKind) -> TranscriptEntry:
    entry_id = f"{event.run_id}:model:{event.model_call}:{kind.value}"
    return state.transcript.upsert(
        TranscriptEntry(
            id=entry_id,
            kind=kind,
            run_id=event.run_id,
            model_call=event.model_call,
            step_key=f"{event.run_id}:model:{event.model_call}",
            streaming=True,
            expanded=state.transcript.all_steps_expanded if kind == TranscriptKind.THINKING else False,
        )
    )


def _tool_entry(state: AppState, event: UiEvent) -> TranscriptEntry:
    payload = event.payload
    tool_call_id = str(payload.get("tool_call_id") or "")
    tool_index = payload.get("tool_call_index", payload.get("tool_index", ""))
    identity = tool_call_id or str(tool_index)
    entry_id = f"{event.run_id}:model:{event.model_call}:tool:{identity}"
    if tool_call_id and tool_index != "":
        provisional = next(
            (
                entry
                for entry in state.transcript.entries.values()
                if entry.kind == TranscriptKind.TOOL
                and entry.run_id == event.run_id
                and entry.model_call == event.model_call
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
            for group in state.transcript.entries.values():
                if group.kind == TranscriptKind.ACTIVITY_GROUP:
                    group.member_ids = [entry_id if candidate == old_id else candidate for candidate in group.member_ids]
            return provisional
    entry = state.transcript.upsert(
        TranscriptEntry(
            id=entry_id,
            kind=TranscriptKind.TOOL,
            run_id=event.run_id,
            model_call=event.model_call,
            step_key=f"{event.run_id}:model:{event.model_call}",
            tool_call_id=tool_call_id,
            streaming=True,
            expanded=state.transcript.all_steps_expanded,
        )
    )
    if tool_index != "":
        entry.metadata["tool_index"] = tool_index
    return entry


def _reduce_exploration_activity(
    state: AppState,
    entry: TranscriptEntry,
    event_type: str,
    payload: dict[str, Any],
) -> None:
    """Fold safe exploration steps into one transcript row without hiding approvals."""

    if event_type == "permission_requested" or str(payload.get("decision") or "") == "ask":
        _detach_activity_member(state, entry)
        _close_activity_group(state, entry.step_key)
        return

    category = _exploration_category(entry)
    if category is None:
        _close_activity_group(state, entry.step_key)
        return

    group = _activity_group_for(state, entry)
    if entry.id not in group.member_ids:
        _add_activity_member(group, entry, category)
        entry.metadata["activity_group_id"] = group.id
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
    if entry.tool_name == "Bash" and not bool(
        entry.arguments.get("run_in_background", entry.arguments.get("runInBackground", False))
    ):
        return "shell"
    return None


def _activity_group_for(state: AppState, entry: TranscriptEntry) -> TranscriptEntry:
    transcript = state.transcript
    group_id = transcript.active_activity_groups.get(entry.step_key)
    group = transcript.entries.get(group_id or "")
    if group is not None:
        return group

    index = transcript.activity_group_counts.get(entry.step_key, 0)
    transcript.activity_group_counts[entry.step_key] = index + 1
    group_id = f"{entry.step_key}:activity:{index}"
    group = TranscriptEntry(
        id=group_id,
        kind=TranscriptKind.ACTIVITY_GROUP,
        run_id=entry.run_id,
        model_call=entry.model_call,
        step_key=entry.step_key,
        title="Activity",
        activity=ActivitySummary(
            thought_duration_ms=transcript.model_durations_ms.get(entry.step_key),
        ),
        expanded=transcript.all_steps_expanded,
    )
    thinking_id = f"{entry.step_key}:thinking"
    if thinking_id in transcript.entries:
        group.member_ids.append(thinking_id)
    transcript.entries[group_id] = group
    transcript.order.insert(transcript.order.index(entry.id), group_id)
    transcript.active_activity_groups[entry.step_key] = group_id
    return group


def _add_activity_member(group: TranscriptEntry, entry: TranscriptEntry, category: str) -> None:
    assert group.activity is not None
    group.member_ids.append(entry.id)
    summary = group.activity
    if category == "read":
        target = _read_target(entry)
        if target and target not in summary.read_targets:
            summary.read_targets.append(target)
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


def _read_target(entry: TranscriptEntry) -> str:
    for key in ("file_path", "path", "artifact_ref", "tool_call_id"):
        value = entry.arguments.get(key) or entry.metadata.get(key)
        if value:
            return str(value)
    return entry.tool_name


def _refresh_activity_group(state: AppState, group: TranscriptEntry) -> None:
    summary = group.activity
    if summary is None:
        return
    members = [state.transcript.entries[item_id] for item_id in group.member_ids if item_id in state.transcript.entries]
    tools = [member for member in members if member.kind == TranscriptKind.TOOL]
    active_statuses = {"preparing", "requested", "running", "awaiting_approval", "review_ready"}
    failures = {"error", "failed", "denied", "blocked"}
    summary.failed_count = sum(member.status in failures for member in tools)
    summary.cancelled_count = sum(member.status == "cancelled" for member in tools)
    group.streaming = any(member.streaming or member.status in active_statuses for member in tools)
    if group.streaming:
        group.status = "running"
    elif tools and summary.failed_count == len(tools):
        group.status = "error"
    elif summary.cancelled_count:
        group.status = "cancelled"
    else:
        group.status = "ok"
    group.touch()


def _sync_activity_thinking(state: AppState, thinking: TranscriptEntry) -> None:
    if thinking.duration_ms is not None:
        state.transcript.model_durations_ms[thinking.step_key] = thinking.duration_ms
    for group in state.transcript.entries.values():
        if group.kind != TranscriptKind.ACTIVITY_GROUP or group.step_key != thinking.step_key or group.activity is None:
            continue
        group.activity.thought_duration_ms = thinking.duration_ms
        if thinking.id not in group.member_ids:
            group.member_ids.insert(0, thinking.id)
        group.touch()


def _close_activity_group(state: AppState, step_key: str) -> None:
    state.transcript.active_activity_groups.pop(step_key, None)


def _detach_activity_member(state: AppState, entry: TranscriptEntry) -> None:
    group_id = str(entry.metadata.pop("activity_group_id", ""))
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
        state.transcript.entries.pop(group.id, None)
        state.transcript.order = [entry_id for entry_id in state.transcript.order if entry_id != group.id]
        if state.transcript.active_activity_groups.get(group.step_key) == group.id:
            _close_activity_group(state, group.step_key)
        return
    _rebuild_activity_counts(state, group)
    _refresh_activity_group(state, group)


def _rebuild_activity_counts(state: AppState, group: TranscriptEntry) -> None:
    summary = group.activity
    if summary is None:
        return
    duration = summary.thought_duration_ms
    member_ids = list(group.member_ids)
    group.activity = ActivitySummary(thought_duration_ms=duration)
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
    for entry in source.entries.values():
        if entry.kind == TranscriptKind.ACTIVITY_GROUP and entry_id in entry.member_ids:
            return True
        if entry.kind == TranscriptKind.STEP_SUMMARY and not entry.expanded and entry_id in entry.member_ids:
            return True
    return False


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
        state.live.label = active[-1].label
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
    current.parent_tool_call_id = str(payload.get("parent_tool_call_id") or current.parent_tool_call_id)
    current.step_key = current.step_key or event.step_key
    current.background = bool(payload.get("background", current.background))
    current.transcript_ref = str(payload.get("transcript_ref") or current.transcript_ref)
    current.result_ref = str(payload.get("result_ref") or payload.get("artifact_ref") or current.result_ref)
    current.parent_agent_id = str(payload.get("parent_agent_id") or current.parent_agent_id)
    current.depth = int(payload.get("depth") or current.depth)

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
