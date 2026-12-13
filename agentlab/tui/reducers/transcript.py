"""Bind tool calls, model messages and file changes to transcript entries."""

from __future__ import annotations

from typing import Any

from agentlab.tui.adapters import Region, UiEvent
from agentlab.tui.reducers.activity import (
    _current_segment_id,
    _refresh_activity_group,
    _sync_live_tool_activity,
    _update_tool_activity,
)
from agentlab.tui.state import AppState, TranscriptEntry, TranscriptKind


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
            presentation.pending_progress[keys[0]] = (
                dict(progress) if isinstance(progress, dict) else {"message": str(progress or "")}
            )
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
            state.transcript.order = [
                entry_id if candidate == old_id else candidate for candidate in state.transcript.order
            ]
            state.transcript.presentation.replace_entry_id(old_id, entry_id)
            provisional.metadata.setdefault("presentation_segment", _current_segment_id(state, event.run_id))
            _bind_tool_entry(state, event, provisional)
            pending = _take_pending_progress(state, event, provisional)
            if pending is not None:
                provisional.metadata["progress"] = pending
            for group in state.transcript.entries.values():
                if group.kind == TranscriptKind.ACTIVITY_GROUP:
                    group.member_ids = [
                        entry_id if candidate == old_id else candidate for candidate in group.member_ids
                    ]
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
