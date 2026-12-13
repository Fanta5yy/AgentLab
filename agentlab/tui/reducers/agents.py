"""Project task updates, worker lifecycle and timeline entries."""

from __future__ import annotations

from time import monotonic
from typing import Any

from agentlab.tui.adapters import UiEvent
from agentlab.tui.reducers.activity import _narration_label
from agentlab.tui.renderers import tool_activity_summary
from agentlab.tui.state import AgentViewState, AppState, TranscriptEntry, TranscriptKind, TranscriptState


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
    agent_id = str(
        payload.get("sub_run_id") or payload.get("agent_id") or payload.get("subRunId") or payload.get("agentId") or ""
    )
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
    current.run_generation = max(
        current.run_generation,
        int(payload.get("run_generation") or payload.get("runGeneration") or current.run_generation),
    )
    current.resume_count = max(
        current.resume_count, int(payload.get("resume_count") or payload.get("resumeCount") or current.resume_count)
    )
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
    current.output_tokens = max(
        current.output_tokens, int(usage.get("output_tokens") or payload.get("output_tokens") or 0)
    )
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
            f"Waiting for permission: {tool_name}"
            if waiting_for_permission
            else _agent_tool_activity(tool_name, payload)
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
