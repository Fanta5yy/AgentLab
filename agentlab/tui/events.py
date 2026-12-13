"""Reduce one UI event into the regions that need refreshing."""

from __future__ import annotations

from math import exp
from time import monotonic
from typing import Any

from agentlab.tui.adapters import FINISHED_RUN_EVENTS, Region, UiEvent
from agentlab.tui.reducers.activity import (
    AGENT_TOOLS,
    _close_activity_group,
    _collapse_old_steps,
    _current_segment_id,
    _detach_activity_member,
    _narration_label,
    _reduce_exploration_activity,
    _refresh_activity_group,
    _start_execution_segment,
    _sync_activity_thinking,
    _sync_live_tool_activity,
    _update_tool_activity,
)
from agentlab.tui.reducers.agents import _reduce_agent, _reduce_tasks
from agentlab.tui.reducers.transcript import (
    _merge_workspace_change,
    _model_entry,
    _reduce_tool_progress,
    _tool_entry,
    _workspace_fallback_entry,
    _workspace_source_entry,
)
from agentlab.tui.state import (
    COMPACTION_COMPLETE_HOLD_SECONDS,
    COMPACTION_COMPLETION_SECONDS,
    ActivityItem,
    AppState,
    CompactionProgressState,
    TranscriptEntry,
    TranscriptKind,
)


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


def _count_stream_chars(state: AppState, delta: str) -> None:
    """累计本次 run 的流式字符数，供左下角活动行估算实时 token 数。

    与 Claude Code 一致，用流式字符数而非 API usage（usage 只在请求结束时才有）。
    delta 每批到达都刷新 last_stream_at，作为卡住检测的时间基准。
    """
    if delta:
        state.live.stream_chars += len(delta)
        state.live.last_stream_at = monotonic()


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


def _context_detail(payload: dict[str, Any]) -> str:
    active = int(payload.get("estimated_input_tokens") or 0)
    total = int(payload.get("context_window_tokens") or 0)
    return f"Context {active:,}/{total:,}" if total else "Context ready"
