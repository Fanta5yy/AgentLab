"""Group exploration steps and project ongoing activity."""

from __future__ import annotations

from time import monotonic
from typing import Any

from agentlab.shell.analysis import classify_shell_display_category, normalize_shell_command
from agentlab.tui.renderers import tool_activity_summary
from agentlab.tui.state import (
    ActivityItem,
    ActivitySummary,
    AppState,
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
    group.metadata["presentation_row_id"] = (
        f"{entry.run_id}:segment:{presentation.segment_counts.get(entry.run_id, 0)}:group:{index}"
    )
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
    thought_durations = [
        member.duration_ms
        for member in members
        if member.kind == TranscriptKind.THINKING and member.duration_ms is not None
    ]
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
    active_member = next(
        (member for member in reversed(tools) if member.streaming or member.status in active_statuses), None
    )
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
            state.transcript.presentation.row_order = [
                row for row in state.transcript.presentation.row_order if row != row_id
            ]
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
            and state.transcript.entries[entry_id].status
            not in {"running", "requested", "preparing", "awaiting_approval"}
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
    active = [
        state.live.items[item_id] for item_id in state.live.order if state.live.items[item_id].status in active_statuses
    ]
    if active:
        state.live.visible = True
        state.live.phase = "tool"
        state.live.narration.source = "tool"
        state.live.label = _narration_label(state, active[-1].label)
        return
    state.live.visible = False
    state.live.phase = "waiting"
    state.live.label = ""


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
