"""Runtime event normalization and pure AppState reduction."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntFlag, auto
from typing import Any

from agentlab.session import SessionEvent
from agentlab.tui.state import ActivityItem, AppState, TranscriptEntry, TranscriptKind


READ_TOOLS = {
    "read_file",
    "read_tool_result",
    "read_artifact",
    "list_dir",
    "search_text",
    "glob_files",
    "web_search",
    "web_fetch",
}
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
        run_id = str(metadata.get("run_id") or f"legacy-{fallback_index}")
        if role == "user":
            return adapt_runtime_event(
                "run_started",
                {"run_id": run_id, "user_text": str(metadata.get("display_text") or content)},
            )
        if role == "assistant":
            return adapt_runtime_event("assistant_message", {"run_id": run_id, "content": content})
        return None
    if event.type == "compaction":
        return adapt_runtime_event("compaction_finished", {"run_id": str(event.payload.get("run_id") or ""), **event.payload})
    if event.type == "plan_event":
        return adapt_runtime_event("plan_replayed", dict(event.payload))
    return None


def reduce_event(state: AppState, event: UiEvent) -> Region:
    event_type = event.type
    payload = event.payload
    run_id = event.run_id
    regions = Region.FOOTER

    if event_type == "run_started":
        if "welcome" in state.transcript.entries:
            state.transcript.entries.pop("welcome", None)
            state.transcript.order = [entry_id for entry_id in state.transcript.order if entry_id != "welcome"]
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
        state.footer.busy = True
        return Region.TRANSCRIPT | Region.LIVE | Region.FOOTER

    if event_type in {"model_started", "model_context_prepared"}:
        item_id = f"{run_id}:model:{event.model_call or payload.get('model_call', 0)}"
        item = state.live.items.get(item_id)
        if item is None:
            item = ActivityItem(item_id, "Thinking", "Preparing context")
            state.live.items[item_id] = item
            state.live.order.append(item_id)
        item.detail = "Waiting for model" if event_type == "model_started" else _context_detail(payload)
        item.status = "running"
        item.revision += 1
        state.live.visible = True
        return Region.LIVE | Region.FOOTER

    if event_type in {"thinking_delta", "thinking_message"}:
        entry = _model_entry(state, event, TranscriptKind.THINKING)
        if event_type == "thinking_delta":
            entry.content += str(payload.get("delta") or "")
            entry.streaming = True
        else:
            entry.content = str(payload.get("content") or entry.content)
            entry.streaming = False
        entry.title = "Thinking"
        entry.touch()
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
        return Region.TRANSCRIPT

    if event_type == "tool_call_delta":
        entry = _tool_entry(state, event)
        entry.title = str(payload.get("name") or entry.tool_name or "Preparing tool")
        entry.tool_name = str(payload.get("name") or entry.tool_name)
        entry.content += str(payload.get("arguments_delta") or "")
        entry.status = "preparing"
        entry.streaming = True
        entry.touch()
        return Region.TRANSCRIPT | Region.LIVE

    if event_type in {"tool_requested", "permission_requested", "tool_started", "tool_progress", "tool_finished"}:
        entry = _tool_entry(state, event)
        entry.tool_name = str(payload.get("name") or entry.tool_name or "unknown_tool")
        entry.title = entry.tool_name
        entry.arguments = dict(payload.get("arguments") or entry.arguments)
        entry.metadata.update(dict(payload.get("metadata") or {}))
        if event_type == "tool_progress":
            entry.metadata["progress"] = payload.get("progress")
        else:
            entry.content = str(payload.get("result") or entry.content)
        entry.status = {
            "tool_requested": "requested",
            "permission_requested": "awaiting_approval",
            "tool_started": "running",
            "tool_progress": "running",
            "tool_finished": str(payload.get("status") or "ok"),
        }[event_type]
        entry.streaming = event_type in {"tool_requested", "permission_requested", "tool_started", "tool_progress"}
        entry.expanded = entry.status not in {"ok", "completed"}
        if payload.get("diff_preview"):
            entry.metadata["diff_preview"] = payload["diff_preview"]
            entry.expanded = True
        entry.touch()
        _update_tool_activity(state, entry)
        _group_tool(state, entry)
        if event_type == "tool_finished":
            _collapse_old_steps(state)
        regions |= Region.TRANSCRIPT | Region.LIVE
        if entry.tool_name in AGENT_TOOLS:
            regions |= Region.WORKSPACE
        return regions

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
                expanded=False,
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
        return Region.TRANSCRIPT | Region.LIVE | Region.FOOTER

    if event_type in {"task_created", "task_updated", "task_listed", "agent_task_updated", "subagent_task_updated"}:
        _reduce_tasks(state, payload)
        return Region.WORKSPACE | Region.TRANSCRIPT | Region.FOOTER

    if event_type.startswith("agent_") or event_type.startswith("subagent_"):
        _reduce_agent(state, event_type, payload)
        return Region.WORKSPACE | Region.LIVE | Region.FOOTER

    if event_type in {"plan_proposed", "plan_reviewed", "plan_replayed", "plan_question_requested", "plan_question_answered"}:
        identity = str(payload.get("plan_id") or payload.get("question_id") or f"{run_id}:{event_type}")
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

    if event_type in {"compaction_finished", "context_compacted"}:
        compaction_id = str(payload.get("compaction_id") or f"{run_id}:{len(state.transcript.order)}")
        state.transcript.upsert(
            TranscriptEntry(
                id=f"compaction:{compaction_id}",
                kind=TranscriptKind.COMPACTION,
                run_id=run_id,
                title="Context compacted",
                content=str(payload.get("summary_markdown") or payload.get("summary") or ""),
                status=str(payload.get("strategy") or "completed"),
                metadata=dict(payload),
                expanded=False,
            )
        )
        return Region.TRANSCRIPT | Region.FOOTER

    if event_type in FINISHED_RUN_EVENTS:
        state.footer.busy = False
        state.live.visible = False
        for item in state.live.items.values():
            if item.status == "running":
                item.status = "done" if event_type == "run_finished" else event_type.removeprefix("run_")
                item.revision += 1
        for entry in state.transcript.entries.values():
            if entry.run_id == run_id:
                entry.streaming = False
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
            expanded=kind != TranscriptKind.THINKING,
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
                if group.kind == TranscriptKind.TOOL_GROUP:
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
            expanded=False,
        )
    )
    if tool_index != "":
        entry.metadata["tool_index"] = tool_index
    return entry


def _group_tool(state: AppState, entry: TranscriptEntry) -> None:
    if entry.tool_name in READ_TOOLS:
        group_name = "read"
        title = "Read"
    elif entry.tool_name in AGENT_TOOLS:
        group_name = "agent"
        title = "Agents"
    else:
        return
    group_id = f"{entry.step_key}:group:{group_name}"
    siblings = [
        candidate
        for candidate in state.transcript.entries.values()
        if candidate.kind == TranscriptKind.TOOL
        and candidate.step_key == entry.step_key
        and (candidate.tool_name in READ_TOOLS if group_name == "read" else candidate.tool_name in AGENT_TOOLS)
    ]
    if len(siblings) < 2:
        return
    group = state.transcript.entries.get(group_id)
    if group is None:
        group = TranscriptEntry(
            id=group_id,
            kind=TranscriptKind.TOOL_GROUP,
            run_id=entry.run_id,
            model_call=entry.model_call,
            step_key=entry.step_key,
            title=title,
            expanded=False,
        )
        first_index = min(state.transcript.order.index(item.id) for item in siblings)
        state.transcript.entries[group_id] = group
        state.transcript.order.insert(first_index, group_id)
    group.member_ids = [item.id for item in siblings]
    completed = sum(item.status in {"ok", "completed"} for item in siblings)
    group.content = f"{completed}/{len(siblings)} complete"
    group.status = "running" if any(item.streaming for item in siblings) else "ok"
    group.touch()


def entry_is_hidden_by_group(state: AppState, entry_id: str) -> bool:
    return any(
        entry.kind == TranscriptKind.TOOL_GROUP and entry_id in entry.member_ids
        for entry in state.transcript.entries.values()
    )


def _collapse_old_steps(state: AppState) -> None:
    steps = [
        entry
        for entry in state.transcript.entries.values()
        if entry.kind in {TranscriptKind.TOOL, TranscriptKind.TOOL_GROUP} and entry.status not in {"running", "requested", "awaiting_approval"}
    ]
    for entry in steps[:-30]:
        entry.expanded = False
        entry.metadata["auto_summary"] = True


def _update_tool_activity(state: AppState, entry: TranscriptEntry) -> None:
    activity_id = f"tool:{entry.tool_call_id or entry.id}"
    item = state.live.items.get(activity_id)
    if item is None:
        item = ActivityItem(activity_id, entry.tool_name or "Tool")
        state.live.items[activity_id] = item
        state.live.order.append(activity_id)
    item.label = entry.tool_name or "Tool"
    item.detail = _tool_detail(entry)
    item.status = entry.status
    item.revision += 1
    state.live.visible = entry.streaming or any(candidate.status == "running" for candidate in state.live.items.values())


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


def _reduce_agent(state: AppState, event_type: str, payload: dict[str, Any]) -> None:
    agent_id = str(payload.get("sub_run_id") or payload.get("agent_id") or payload.get("subRunId") or payload.get("agentId") or "")
    if not agent_id:
        return
    if agent_id not in state.workspace.agent_order:
        state.workspace.agent_order.append(agent_id)
    current = state.workspace.agents.get(agent_id, {})
    status = str(payload.get("status") or payload.get("phase") or current.get("status") or "running")
    if event_type.endswith("finished") or event_type.endswith("completed"):
        status = "completed"
    state.workspace.agents[agent_id] = {**current, **payload, "status": status, "agent_id": agent_id}
    active = {"queued", "running", "waiting_permission", "paused"}
    state.footer.active_agents = sum(str(item.get("status") or "") in active for item in state.workspace.agents.values())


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
