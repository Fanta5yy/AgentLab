from __future__ import annotations

from io import StringIO

from rich.console import Console

from agentlab.session.models import SessionEvent
from agentlab.tui import events as tui_events
from agentlab.tui.adapters import adapt_runtime_event, adapt_session_event
from agentlab.tui.events import reduce_event
from agentlab.tui.reducers.activity import entry_is_hidden_by_group
from agentlab.tui.renderers import default_tool_renderers
from agentlab.tui.state import AppState, TranscriptEntry, TranscriptKind
from agentlab.tui.widgets.transcript import TranscriptEntryWidget


def _render_text(renderable: object) -> str:
    console = Console(width=100, record=True, file=StringIO())
    console.print(renderable)
    return console.export_text()


def test_live_and_replayed_events_use_stable_entry_ids() -> None:
    first = AppState()
    second = AppState()
    events = [
        adapt_runtime_event("run_started", {"run_id": "run-1", "user_text": "hello"}),
        adapt_runtime_event("assistant_delta", {"run_id": "run-1", "model_call": 1, "delta": "hel"}),
        adapt_runtime_event("assistant_message", {"run_id": "run-1", "model_call": 1, "content": "hello"}),
    ]

    for event in events:
        reduce_event(first, event)
    for event in events:
        reduce_event(second, event)

    assert first.transcript.order == second.transcript.order
    assert first.transcript.entries["run-1:model:1:assistant"].content == "hello"
    assert not first.transcript.entries["run-1:model:1:assistant"].streaming


def test_legacy_microcompact_boundary_replays_as_audit_not_recent_compaction() -> None:
    state = AppState()
    replayed = adapt_session_event(
        SessionEvent(
            "microcompact_boundary",
            {"run_id": "old-run", "compaction_id": "microcompact-legacy", "tokens_freed": 123},
            "2026-08-04T00:00:00+00:00",
        )
    )

    assert replayed is not None
    assert replayed.type == "legacy_microcompact"
    reduce_event(state, replayed)

    entry = state.transcript.entries["compaction:microcompact-legacy"]
    assert entry.title == "Legacy microcompact (audit)"
    assert not state.live.visible
    assert state.footer.context_last_compact == "none"


def test_completed_thinking_tracks_live_duration_without_changing_replay_projection(monkeypatch) -> None:
    live = AppState()
    timestamps = iter((10.0, 10.5, 11.2))
    monkeypatch.setattr(tui_events, "monotonic", lambda: next(timestamps))
    reduce_event(live, adapt_runtime_event("thinking_delta", {"run_id": "run", "model_call": 1, "delta": "private reasoning"}))
    reduce_event(live, adapt_runtime_event("thinking_message", {"run_id": "run", "model_call": 1, "content": "private reasoning"}))

    entry = live.transcript.entries["run:model:1:thinking"]
    assert entry.duration_ms == 1200
    assert not entry.streaming
    assert live.live.phase == "thinking"
    assert live.live.visible
    assert live.live.narration.thinking_visible_until == 12.0

    replay = AppState()
    reduce_event(replay, adapt_runtime_event("thinking_message", {"run_id": "run", "model_call": 1, "content": "private reasoning"}))
    assert replay.transcript.entries["run:model:1:thinking"].duration_ms is None


def test_model_completed_makes_thinking_duration_durable_for_replay() -> None:
    state = AppState()
    for event in (
        adapt_runtime_event("model_started", {"run_id": "run", "model_call": 1}),
        adapt_runtime_event("model_completed", {"run_id": "run", "model_call": 1, "duration_ms": 1250}),
    ):
        reduce_event(state, event)

    entry = state.transcript.entries["run:model:1:thinking"]
    assert entry.duration_ms == 1250
    assert entry.status == "ok"
    assert not entry.streaming


def test_live_activity_projects_runtime_phases_and_clears_completed_tools() -> None:
    state = AppState()
    reduce_event(state, adapt_runtime_event("run_started", {"run_id": "run", "user_text": "inspect"}))
    assert state.live.label == "Starting run..."

    reduce_event(state, adapt_runtime_event("model_started", {"run_id": "run", "model_call": 1}))
    assert state.live.label == "Waiting for model..."
    reduce_event(state, adapt_runtime_event("model_context_prepared", {"run_id": "run", "model_call": 1, "estimated_input_tokens": 100}))
    assert state.live.label == "Preparing context..."

    reduce_event(state, adapt_runtime_event("thinking_delta", {"run_id": "run", "model_call": 1, "delta": "reasoning"}))
    assert state.live.phase == "thinking"
    assert state.live.visible

    reduce_event(state, adapt_runtime_event("assistant_delta", {"run_id": "run", "model_call": 1, "delta": "answer"}))
    assert state.live.label == "Writing response..."

    tool = {"run_id": "run", "model_call": 1, "tool_call_id": "read-1", "name": "read_file", "arguments": {"path": "README.md"}}
    reduce_event(state, adapt_runtime_event("tool_started", tool))
    assert state.live.label == "Reading README.md..."

    reduce_event(state, adapt_runtime_event("tool_finished", {**tool, "status": "ok", "result": "read"}))
    assert not state.live.visible
    assert state.live.label == ""


def test_full_compact_progress_is_ephemeral_after_failure_or_cancellation() -> None:
    state = AppState()
    reduce_event(
        state,
        adapt_runtime_event(
            "full_compact_start",
            {"run_id": "compact-run", "compaction_id": "compact-1", "before_tokens": 2_600},
        ),
    )
    assert state.live.compaction is not None
    assert not state.live.visible
    assert state.live.phase == "compacting"
    assert state.transcript.entries["compaction:compact-1"].streaming

    reduce_event(state, adapt_runtime_event("compact_failed", {"run_id": "compact-run", "error": "provider unavailable"}))
    assert state.live.compaction is None
    assert not state.live.visible
    assert state.live.phase == "idle"
    assert "compaction:compact-1" not in state.transcript.entries

    reduce_event(state, adapt_runtime_event("full_compact_start", {"run_id": "compact-run", "compaction_id": "compact-2"}))
    reduce_event(state, adapt_runtime_event("compact_cancelled", {"run_id": "compact-run"}))
    assert state.live.compaction is None
    assert not state.live.visible
    assert state.live.phase == "idle"


def test_full_compact_completion_enters_a_brief_terminal_animation(monkeypatch) -> None:
    state = AppState()
    timestamps = iter((100.0, 107.5))
    monkeypatch.setattr(tui_events, "monotonic", lambda: next(timestamps))

    reduce_event(
        state,
        adapt_runtime_event(
            "full_compact_start",
            {"run_id": "compact-run", "compaction_id": "compact-1", "before_tokens": 2_600},
        ),
    )
    reduce_event(state, adapt_runtime_event("full_compact_end", {"run_id": "compact-run"}))

    progress = state.live.compaction
    assert progress is not None
    assert progress.phase == "completing"
    assert progress.completion_started_at == 107.5
    assert progress.completion_from_percent == 8
    assert abs(progress.completion_visible_until - 107.98) < 0.000_001
    assert not state.live.visible
    assert state.live.phase == "compacting"


def test_live_narration_prefers_active_task_over_tool_and_model_phase() -> None:
    state = AppState()
    reduce_event(
        state,
        adapt_runtime_event(
            "task_updated",
            {"task": {"id": "task-1", "status": "in_progress", "active_form": "Inspecting the TUI flow"}},
        ),
    )
    reduce_event(state, adapt_runtime_event("run_started", {"run_id": "run", "user_text": "inspect"}))
    reduce_event(state, adapt_runtime_event("model_started", {"run_id": "run", "model_call": 1}))
    assert state.live.label == "Inspecting the TUI flow"

    tool = {
        "run_id": "run",
        "model_call": 1,
        "tool_call_id": "read-1",
        "name": "Read",
        "arguments": {"file_path": "events.py"},
    }
    reduce_event(state, adapt_runtime_event("tool_started", tool))
    assert state.live.label == "Inspecting the TUI flow"


def test_run_completion_marks_requested_activity_inactive_before_next_run() -> None:
    state = AppState()
    request = {"run_id": "first", "model_call": 1, "tool_call_id": "shell-1", "name": "Bash", "arguments": {"command": "pytest"}}
    reduce_event(state, adapt_runtime_event("tool_requested", request))
    reduce_event(state, adapt_runtime_event("run_cancelled", {"run_id": "first"}))

    assert state.live.items["tool:shell-1"].status == "cancelled"
    assert "first:model:1:activity:0" not in state.transcript.entries
    cancelled = state.transcript.entries["first:model:1:tool:shell-1"]
    assert not entry_is_hidden_by_group(state, cancelled.id)
    reduce_event(state, adapt_runtime_event("run_started", {"run_id": "second", "user_text": "next"}))
    assert not state.live.items
    assert state.live.label == "Starting run..."


def test_run_failed_projects_provider_error_into_the_transcript() -> None:
    state = AppState()
    reduce_event(state, adapt_runtime_event("run_started", {"run_id": "run", "user_text": "hello"}))

    reduce_event(
        state,
        adapt_runtime_event(
            "run_failed",
            {
                "run_id": "run",
                "error": "Error code: 402 - {'error': {'message': 'Insufficient Balance'}}",
            },
        ),
    )

    entry = state.transcript.entries["run:status:run_failed"]
    assert entry.kind == TranscriptKind.STATUS
    assert entry.status == "error"
    assert entry.content == "Provider balance is insufficient (HTTP 402). Check the provider balance or select another configured model."
    assert not state.footer.busy
    assert not state.live.visible

    rendered = _render_text(TranscriptEntryWidget(state, entry.id, default_tool_renderers())._render_entry(entry))
    assert "✗ Run failed" in rendered
    assert "Provider balance is insufficient" in rendered

    replay = AppState()
    reduce_event(replay, adapt_runtime_event("run_started", {"run_id": "run", "user_text": "hello"}))
    replayed = adapt_session_event(
        SessionEvent(
            "runtime_event",
            {"event": "run_failed", "run_id": "run", "error": "Error code: 402 - Insufficient Balance"},
            "2026-07-30T06:00:00+00:00",
        )
    )
    assert replayed is not None
    reduce_event(replay, replayed)
    assert replay.transcript.entries["run:status:run_failed"].content.startswith("Provider balance is insufficient")


def test_thinking_defaults_to_single_line_summary_and_expands_on_demand() -> None:
    state = AppState()
    entry = TranscriptEntry(
        id="run:model:1:thinking",
        kind=TranscriptKind.THINKING,
        content="private reasoning\nthat must stay collapsed",
        duration_ms=1,
    )
    state.transcript.upsert(entry)
    widget = TranscriptEntryWidget(state, entry.id, default_tool_renderers())

    collapsed = widget._render_entry(entry).plain
    assert collapsed == "∴ Thought for 1s · ctrl+o to expand"
    assert "private reasoning" not in collapsed

    entry.expanded = True
    expanded = _render_text(widget._render_entry(entry))
    assert expanded.startswith("∴ Thought for 1s\n  private reasoning")
    assert "that must stay collapsed" in expanded


def test_expanded_tool_details_use_a_continuation_rail() -> None:
    state = AppState()
    entry = TranscriptEntry(
        id="run:model:1:tool:shell",
        kind=TranscriptKind.TOOL,
        tool_name="Bash",
        arguments={"command": "pytest -q"},
        content="first line\nsecond line",
        metadata={"exit_code": 0, "duration_ms": 1200},
        expanded=True,
    )
    state.transcript.upsert(entry)

    rendered = _render_text(TranscriptEntryWidget(state, entry.id, default_tool_renderers())._render_entry(entry))

    assert "● Bash" in rendered
    assert "Ran a command" not in rendered
    assert "  ⎿ Command: pytest -q" in rendered
    assert "    Exit status: 0" in rendered
    assert "Output:" in rendered
    assert "second line" in rendered


def test_read_tools_roll_up_into_expandable_group() -> None:
    state = AppState()
    reduce_event(state, adapt_runtime_event("run_started", {"run_id": "run-1", "user_text": "read"}))
    for index, path in enumerate(("a.py", "b.py")):
        payload = {
            "run_id": "run-1",
            "model_call": 1,
            "tool_index": index,
            "tool_call_id": f"read-{index}",
            "name": "read_file",
            "arguments": {"path": path},
            "status": "ok",
            "result": path,
        }
        reduce_event(state, adapt_runtime_event("tool_requested", payload))
        reduce_event(state, adapt_runtime_event("tool_finished", payload))

    group = state.transcript.entries["run-1:model:1:activity:0"]
    assert group.kind == TranscriptKind.ACTIVITY_GROUP
    assert group.member_ids == ["run-1:model:1:tool:read-0", "run-1:model:1:tool:read-1"]
    assert group.activity is not None
    assert group.activity.read_targets == ["a.py", "b.py"]
    assert all(entry_is_hidden_by_group(state, member_id) for member_id in group.member_ids)


def test_exploration_summary_combines_thinking_and_semantic_counts() -> None:
    state = AppState()
    reduce_event(state, adapt_runtime_event("run_started", {"run_id": "run", "user_text": "inspect"}))
    reduce_event(state, adapt_runtime_event("model_completed", {"run_id": "run", "model_call": 1, "duration_ms": 1000}))
    calls = [
        ("read-1", "read_file", {"path": "README.md"}),
        ("read-2", "read_file", {"path": "README.md"}),
        ("grep-1", "Grep", {"pattern": "ActivitySummary", "path": "."}),
        ("list-1", "list_dir", {"path": "."}),
        ("web-1", "web_search", {"query": "Textual"}),
        ("fetch-1", "web_fetch", {"url": "https://example.test"}),
        ("shell-1", "Bash", {"command": "rg --files"}),
    ]
    for index, (call_id, name, arguments) in enumerate(calls):
        payload = {
            "run_id": "run",
            "model_call": 1,
            "tool_index": index,
            "tool_call_id": call_id,
            "name": name,
            "arguments": arguments,
            "status": "ok",
            "result": "ok",
        }
        reduce_event(state, adapt_runtime_event("tool_requested", payload))
        reduce_event(state, adapt_runtime_event("tool_finished", payload))

    group = state.transcript.entries["run:model:1:activity:0"]
    assert group.activity is not None
    assert group.activity.read_targets == ["README.md"]
    assert group.activity.search_count == 2
    assert group.activity.list_count == 1
    assert group.activity.web_search_count == 1
    assert group.activity.web_fetch_count == 1
    assert group.activity.shell_count == 0
    assert entry_is_hidden_by_group(state, "run:model:1:thinking")

    rendered = TranscriptEntryWidget(state, group.id, default_tool_renderers())._render_entry(group).plain
    assert rendered.startswith(
        "● Thought for 1s, searched for 2 patterns, read 1 file, listed 1 directory, searched the web 1 time, fetched 1 page"
    )


def test_exploration_groups_break_for_writes_but_keep_approval_bash_grouped() -> None:
    state = AppState()
    reduce_event(state, adapt_runtime_event("run_started", {"run_id": "run", "user_text": "inspect"}))
    read = {"run_id": "run", "model_call": 1, "tool_call_id": "read", "name": "read_file", "arguments": {"path": "a.py"}, "status": "ok"}
    write = {"run_id": "run", "model_call": 1, "tool_call_id": "write", "name": "write_file", "arguments": {"path": "a.py", "content": "x"}, "status": "ok"}
    shell = {"run_id": "run", "model_call": 1, "tool_call_id": "shell", "name": "Bash", "arguments": {"command": "git status"}, "status": "ok"}
    for payload in (read, write, shell):
        reduce_event(state, adapt_runtime_event("tool_requested", payload))
        reduce_event(state, adapt_runtime_event("tool_finished", payload))

    assert "run:model:1:activity:0" in state.transcript.entries
    assert "run:model:1:activity:1" in state.transcript.entries
    assert not entry_is_hidden_by_group(state, "run:model:1:tool:write")

    approval = {"run_id": "run", "model_call": 2, "tool_call_id": "ask", "name": "Bash", "arguments": {"command": "curl example.test"}, "decision": "ask"}
    reduce_event(state, adapt_runtime_event("tool_requested", approval))
    reduce_event(state, adapt_runtime_event("permission_requested", approval))
    assert "run:model:1:activity:1" in state.transcript.entries
    assert entry_is_hidden_by_group(state, "run:model:2:tool:ask")


def test_expanded_group_shows_only_latest_thinking_before_tool_details() -> None:
    state = AppState()
    reduce_event(state, adapt_runtime_event("run_started", {"run_id": "run", "user_text": "inspect"}))
    reduce_event(
        state,
        adapt_runtime_event("thinking_message", {"run_id": "run", "model_call": 1, "content": "older thought"}),
    )
    reduce_event(
        state,
        adapt_runtime_event(
            "tool_finished",
            {
                "run_id": "run",
                "model_call": 1,
                "tool_call_id": "first",
                "name": "Read",
                "arguments": {"file_path": "first.py"},
                "status": "ok",
                "result": "first line",
            },
        ),
    )
    reduce_event(
        state,
        adapt_runtime_event("thinking_message", {"run_id": "run", "model_call": 2, "content": "latest thought"}),
    )
    reduce_event(
        state,
        adapt_runtime_event(
            "tool_finished",
            {
                "run_id": "run",
                "model_call": 2,
                "tool_call_id": "second",
                "name": "Read",
                "arguments": {"file_path": "second.py"},
                "status": "ok",
                "result": "second line",
            },
        ),
    )

    group = state.transcript.entries["run:model:1:activity:0"]
    group.expanded = True
    rendered = _render_text(TranscriptEntryWidget(state, group.id, default_tool_renderers())._render_entry(group))

    assert "∴ Thinking" in rendered
    assert "latest thought" in rendered
    assert "older thought" not in rendered
    assert rendered.index("latest thought") < rendered.index("● Read")
    assert "  ⎿ " in rendered


def test_tool_progress_without_model_call_updates_bound_tool_without_model_zero_entry() -> None:
    state = AppState()
    payload = {
        "run_id": "run",
        "model_call": 1,
        "tool_call_id": "read-1",
        "name": "Read",
        "arguments": {"file_path": "README.md"},
    }
    reduce_event(state, adapt_runtime_event("assistant_progress", {"run_id": "run", "model_call": 1, "content": "I will inspect the files."}))
    reduce_event(state, adapt_runtime_event("tool_requested", payload))
    reduce_event(
        state,
        adapt_runtime_event(
            "tool_progress",
            {"run_id": "run", "tool_call_id": "read-1", "name": "Read", "progress": {"message": "reading"}},
        ),
    )

    entry = state.transcript.entries["run:model:1:tool:read-1"]
    assert entry.metadata["progress"] == {"message": "reading"}
    assert not [item for item in state.transcript.entries.values() if item.kind == TranscriptKind.TOOL and item.model_call == 0]
    assert [item.id for item in state.transcript.entries.values() if item.kind == TranscriptKind.ACTIVITY_GROUP] == ["run:model:1:activity:0"]


def test_approval_lifecycle_does_not_rebuild_parallel_exploration_group() -> None:
    state = AppState()
    reduce_event(state, adapt_runtime_event("model_completed", {"run_id": "run", "model_call": 1, "duration_ms": 1000}))
    reduce_event(state, adapt_runtime_event("assistant_progress", {"run_id": "run", "model_call": 1, "content": "I will inspect the project."}))
    approval = {"run_id": "run", "model_call": 1, "tool_call_id": "shell", "name": "Bash", "arguments": {"command": "ls"}, "decision": "ask"}
    glob = {"run_id": "run", "model_call": 1, "tool_call_id": "glob", "name": "Glob", "arguments": {"pattern": "**/*.py"}}
    read = {"run_id": "run", "model_call": 1, "tool_call_id": "read", "name": "Read", "arguments": {"file_path": "README.md"}}

    reduce_event(state, adapt_runtime_event("tool_requested", approval))
    reduce_event(state, adapt_runtime_event("permission_requested", approval))
    reduce_event(state, adapt_runtime_event("tool_requested", glob))
    reduce_event(state, adapt_runtime_event("tool_requested", read))
    for payload in (approval, glob, read):
        reduce_event(state, adapt_runtime_event("tool_started", payload))
        reduce_event(state, adapt_runtime_event("tool_finished", {**payload, "status": "ok"}))

    reduce_event(state, adapt_runtime_event("model_completed", {"run_id": "run", "model_call": 2, "duration_ms": 2000}))
    later = {"run_id": "run", "model_call": 2, "tool_call_id": "later", "name": "Read", "arguments": {"file_path": "events.py"}}
    reduce_event(state, adapt_runtime_event("tool_requested", later))
    reduce_event(state, adapt_runtime_event("tool_finished", {**later, "status": "ok"}))

    groups = [item for item in state.transcript.entries.values() if item.kind == TranscriptKind.ACTIVITY_GROUP]
    assert [item.id for item in groups] == ["run:model:1:activity:0"]
    assert groups[0].member_ids == [
        "run:model:1:thinking",
        "run:model:1:tool:shell",
        "run:model:1:tool:glob",
        "run:model:1:tool:read",
        "run:model:2:thinking",
        "run:model:2:tool:later",
    ]
    assert entry_is_hidden_by_group(state, "run:model:1:tool:shell")
    assert state.transcript.presentation.tool_projections["run:model:1:tool:shell"].disposition == "grouped"


def test_approval_keeps_a_bash_previously_seen_as_a_tool_delta_grouped() -> None:
    state = AppState()
    base = {
        "run_id": "run",
        "model_call": 1,
        "tool_call_id": "shell",
        "tool_index": 0,
        "name": "Bash",
        "arguments": {"command": "ls"},
    }

    reduce_event(state, adapt_runtime_event("tool_call_delta", {**base, "arguments_delta": '{"command":"ls"}'}))
    assert entry_is_hidden_by_group(state, "run:model:1:tool:shell")

    reduce_event(state, adapt_runtime_event("tool_requested", {**base, "decision": "ask"}))

    assert "run:model:1:activity:0" in state.transcript.entries
    assert entry_is_hidden_by_group(state, "run:model:1:tool:shell")


def test_exploration_group_survives_multiple_model_calls_without_assistant_text() -> None:
    state = AppState()
    first = {"run_id": "run", "model_call": 1, "tool_call_id": "first", "name": "Read", "arguments": {"file_path": "README.md"}}
    second = {"run_id": "run", "model_call": 2, "tool_call_id": "second", "name": "Glob", "arguments": {"pattern": "**/*.py"}}

    reduce_event(state, adapt_runtime_event("model_completed", {"run_id": "run", "model_call": 1, "duration_ms": 1000}))
    reduce_event(state, adapt_runtime_event("tool_finished", {**first, "status": "ok"}))
    reduce_event(state, adapt_runtime_event("model_completed", {"run_id": "run", "model_call": 2, "duration_ms": 2000}))
    reduce_event(state, adapt_runtime_event("tool_finished", {**second, "status": "ok"}))

    group = state.transcript.entries["run:model:1:activity:0"]
    assert group.member_ids == [
        "run:model:1:thinking",
        "run:model:1:tool:first",
        "run:model:2:thinking",
        "run:model:2:tool:second",
    ]
    assert group.activity is not None
    assert group.activity.thought_duration_ms == 3000
    assert [entry.id for entry in state.transcript.entries.values() if entry.kind == TranscriptKind.ACTIVITY_GROUP] == [group.id]


def test_assistant_text_breaks_exploration_segments_and_active_summary_renders_child_hint() -> None:
    state = AppState()
    first_text = {"run_id": "run", "model_call": 1, "content": "I will inspect the first files."}
    second_text = {"run_id": "run", "model_call": 2, "content": "I will inspect the remaining files."}
    first_read = {"run_id": "run", "model_call": 1, "tool_call_id": "first", "name": "Read", "arguments": {"file_path": "README.md"}}
    second_read = {"run_id": "run", "model_call": 2, "tool_call_id": "second", "name": "Read", "arguments": {"file_path": "agent.py"}}

    reduce_event(state, adapt_runtime_event("assistant_progress", first_text))
    reduce_event(state, adapt_runtime_event("tool_started", first_read))
    reduce_event(state, adapt_runtime_event("assistant_progress", second_text))
    reduce_event(state, adapt_runtime_event("tool_started", second_read))

    groups = [item for item in state.transcript.entries.values() if item.kind == TranscriptKind.ACTIVITY_GROUP]
    assert [item.id for item in groups] == ["run:model:1:activity:0", "run:model:2:activity:0"]
    assert [item.metadata["presentation_segment"] for item in groups] == ["run:segment:0", "run:segment:1"]
    rendered = TranscriptEntryWidget(state, groups[-1].id, default_tool_renderers())._render_entry(groups[-1]).plain
    assert "\n  ⎿ agent.py" in rendered


def test_background_bash_stays_visible_as_a_shell_job() -> None:
    state = AppState()
    payload = {
        "run_id": "run",
        "model_call": 1,
        "tool_call_id": "background-shell",
        "name": "Bash",
        "arguments": {"command": "pytest", "run_in_background": True},
        "status": "ok",
    }

    reduce_event(state, adapt_runtime_event("tool_requested", payload))
    reduce_event(state, adapt_runtime_event("tool_finished", payload))

    assert not any(entry.kind == TranscriptKind.ACTIVITY_GROUP for entry in state.transcript.entries.values())
    assert not entry_is_hidden_by_group(state, "run:model:1:tool:background-shell")


def test_activity_group_keeps_failed_tool_details_behind_expansion() -> None:
    state = AppState()
    payload = {
        "run_id": "run",
        "model_call": 1,
        "tool_call_id": "shell",
        "name": "Bash",
        "arguments": {"command": "pytest"},
        "status": "error",
        "result": "tests failed",
    }
    reduce_event(state, adapt_runtime_event("tool_requested", payload))
    reduce_event(state, adapt_runtime_event("tool_finished", payload))
    assert "run:model:1:activity:0" in state.transcript.entries
    failed = state.transcript.entries["run:model:1:tool:shell"]
    assert entry_is_hidden_by_group(state, failed.id)
    group = state.transcript.entries["run:model:1:activity:0"]
    assert group.status == "error"
    assert group.activity is not None
    assert group.activity.failed_count == 1
    group.expanded = True
    rendered = _render_text(TranscriptEntryWidget(state, group.id, default_tool_renderers())._render_entry(group))
    assert "✗ Bash" in rendered
    assert "Command failed" not in rendered
    assert "tests failed" in rendered


def test_expanded_activity_group_uses_stable_search_name_and_input_order() -> None:
    state = AppState()
    payload = {
        "run_id": "run",
        "model_call": 1,
        "tool_call_id": "glob",
        "name": "Glob",
        "arguments": {"pattern": "**/*.py", "path": "agentlab"},
    }
    reduce_event(state, adapt_runtime_event("tool_requested", payload))
    reduce_event(
        state,
        adapt_runtime_event(
            "tool_finished",
            {
                **payload,
                "status": "ok",
                "result": "agentlab/tui/renderers.py",
                "metadata": {"match_count": 1, "matches": ["agentlab/tui/renderers.py"]},
            },
        ),
    )

    group = state.transcript.entries["run:model:1:activity:0"]
    group.expanded = True
    rendered = _render_text(TranscriptEntryWidget(state, group.id, default_tool_renderers())._render_entry(group))

    assert "● Search (pattern: **/*.py · path: agentlab) · Found 1 file" in rendered
    assert "Matched" not in rendered


def test_run_completion_keeps_grouped_execution_errors_in_the_summary() -> None:
    state = AppState()
    payload = {
        "run_id": "run",
        "model_call": 1,
        "tool_call_id": "read",
        "name": "Read",
        "arguments": {"file_path": "missing.py"},
        "status": "error",
        "result": "No such file",
    }

    reduce_event(state, adapt_runtime_event("tool_finished", payload))
    reduce_event(state, adapt_runtime_event("run_failed", {"run_id": "run"}))

    group = state.transcript.entries["run:model:1:activity:0"]
    failed = state.transcript.entries["run:model:1:tool:read"]
    assert group.status == "error"
    assert group.activity is not None
    assert group.activity.failed_count == 1
    assert failed.id in group.member_ids
    assert entry_is_hidden_by_group(state, failed.id)


def test_denied_exploration_tool_stays_visible_and_ends_the_current_group() -> None:
    state = AppState()
    first = {"run_id": "run", "model_call": 1, "tool_call_id": "first", "name": "Read", "arguments": {"file_path": "README.md"}}
    denied = {
        "run_id": "run",
        "model_call": 1,
        "tool_call_id": "denied",
        "name": "Bash",
        "arguments": {"command": "curl example.test"},
        "decision": "ask",
    }
    second = {"run_id": "run", "model_call": 2, "tool_call_id": "second", "name": "Read", "arguments": {"file_path": "events.py"}}

    reduce_event(state, adapt_runtime_event("tool_finished", {**first, "status": "ok"}))
    reduce_event(state, adapt_runtime_event("tool_requested", denied))
    reduce_event(state, adapt_runtime_event("permission_requested", denied))
    reduce_event(state, adapt_runtime_event("tool_finished", {**denied, "status": "denied", "result": "User denied Bash."}))
    reduce_event(state, adapt_runtime_event("tool_finished", {**second, "status": "ok"}))

    groups = [entry for entry in state.transcript.entries.values() if entry.kind == TranscriptKind.ACTIVITY_GROUP]
    assert [group.id for group in groups] == ["run:model:1:activity:0", "run:model:2:activity:1"]
    assert groups[0].member_ids == ["run:model:1:tool:first"]
    assert groups[1].member_ids == ["run:model:2:tool:second"]
    assert not entry_is_hidden_by_group(state, "run:model:1:tool:denied")
    assert state.transcript.presentation.tool_projections["run:model:1:tool:denied"].disposition == "standalone"


def test_user_direct_bash_remains_a_visible_shell_entry() -> None:
    state = AppState()
    payload = {
        "run_id": "shell-run",
        "model_call": 0,
        "tool_call_id": "shell",
        "name": "Bash",
        "arguments": {"command": "ls"},
        "source": "shell",
        "user_direct": True,
        "status": "ok",
    }

    reduce_event(state, adapt_runtime_event("tool_finished", payload))

    entry = state.transcript.entries["shell-run:model:0:tool:shell"]
    assert not any(item.kind == TranscriptKind.ACTIVITY_GROUP for item in state.transcript.entries.values())
    assert not entry_is_hidden_by_group(state, entry.id)
    assert state.transcript.presentation.tool_projections[entry.id].disposition == "standalone"


def test_approval_error_and_replay_share_one_exploration_projection() -> None:
    events = [
        adapt_runtime_event("run_started", {"run_id": "run", "user_text": "inspect"}),
        adapt_runtime_event("assistant_progress", {"run_id": "run", "model_call": 1, "content": "I will inspect the project."}),
        adapt_runtime_event("tool_requested", {"run_id": "run", "model_call": 1, "tool_call_id": "shell", "name": "Bash", "arguments": {"command": "ls"}, "decision": "ask"}),
        adapt_runtime_event("permission_requested", {"run_id": "run", "model_call": 1, "tool_call_id": "shell", "name": "Bash", "arguments": {"command": "ls"}, "decision": "ask"}),
        adapt_runtime_event("tool_finished", {"run_id": "run", "model_call": 1, "tool_call_id": "shell", "name": "Bash", "arguments": {"command": "ls"}, "status": "ok"}),
        adapt_runtime_event("tool_finished", {"run_id": "run", "model_call": 1, "tool_call_id": "missing", "name": "Read", "arguments": {"file_path": "missing.py"}, "status": "error", "result": "No such file"}),
        adapt_runtime_event("run_failed", {"run_id": "run"}),
    ]
    live = AppState()
    replay = AppState()
    for event in events:
        reduce_event(live, event)
        reduce_event(replay, event)

    live_groups = [entry for entry in live.transcript.entries.values() if entry.kind == TranscriptKind.ACTIVITY_GROUP]
    replay_groups = [entry for entry in replay.transcript.entries.values() if entry.kind == TranscriptKind.ACTIVITY_GROUP]
    assert [group.id for group in live_groups] == ["run:model:1:activity:0"]
    assert [group.id for group in replay_groups] == [group.id for group in live_groups]
    assert [group.member_ids for group in replay_groups] == [group.member_ids for group in live_groups]
    assert replay_groups[0].status == "error"
    assert replay_groups[0].activity is not None
    assert replay_groups[0].activity.failed_count == 1


def test_workspace_transaction_ends_the_current_exploration_group() -> None:
    state = AppState()
    shell = {
        "run_id": "run",
        "model_call": 1,
        "tool_call_id": "shell",
        "name": "Bash",
        "arguments": {"command": "touch changed.py"},
    }
    later_read = {
        "run_id": "run",
        "model_call": 2,
        "tool_call_id": "read",
        "name": "Read",
        "arguments": {"file_path": "changed.py"},
    }

    reduce_event(state, adapt_runtime_event("tool_finished", {**shell, "status": "ok"}))
    reduce_event(
        state,
        adapt_runtime_event(
            "workspace_change_committed",
            {"run_id": "run", "transaction_id": "change", "tool_call_id": "shell", "files_modified": ["changed.py"]},
        ),
    )
    reduce_event(state, adapt_runtime_event("tool_finished", {**later_read, "status": "ok"}))

    groups = [entry for entry in state.transcript.entries.values() if entry.kind == TranscriptKind.ACTIVITY_GROUP]
    assert [group.id for group in groups] == ["run:model:1:activity:0", "run:model:2:activity:1"]
    shell_entry = state.transcript.entries["run:model:1:tool:shell"]
    assert shell_entry.metadata["transaction_id"] == "change"
    assert "run:workspace:change" not in state.transcript.entries


def test_transcript_mounts_recent_fifteen_rounds_and_loads_older() -> None:
    state = AppState()
    for index in range(20):
        reduce_event(state, adapt_runtime_event("run_started", {"run_id": f"run-{index}", "user_text": str(index)}))

    visible = state.transcript.visible_ids()
    assert "run-0:user" not in visible
    assert "run-5:user" in visible
    assert state.transcript.load_older()
    assert "run-0:user" in state.transcript.visible_ids()


def test_old_completed_steps_are_collapsed_but_remain_expandable() -> None:
    state = AppState()
    reduce_event(state, adapt_runtime_event("run_started", {"run_id": "run", "user_text": "many"}))
    for index in range(35):
        payload = {
            "run_id": "run",
            "model_call": index + 1,
            "tool_call_id": f"write-{index}",
            "name": "write_file",
            "arguments": {"path": f"{index}.txt"},
            "status": "ok",
        }
        reduce_event(state, adapt_runtime_event("tool_finished", payload))

    oldest = state.transcript.entries["run:model:1:tool:write-0"]
    newest = state.transcript.entries["run:model:35:tool:write-34"]
    summary = state.transcript.entries["run:step-summary"]
    assert oldest.metadata["auto_summary"] is True
    assert not oldest.expanded
    assert not newest.metadata.get("auto_summary", False)
    assert summary.kind == TranscriptKind.STEP_SUMMARY
    assert summary.member_ids == [f"run:model:{index + 1}:tool:write-{index}" for index in range(5)]
    assert summary.content == "thought 0 times, used 5 tools"
    assert entry_is_hidden_by_group(state, oldest.id)
    summary.expanded = True
    assert not entry_is_hidden_by_group(state, oldest.id)


def test_agent_progress_projects_once_and_links_parent_tool() -> None:
    state = AppState()
    reduce_event(state, adapt_runtime_event("run_started", {"run_id": "run", "user_text": "delegate"}))
    reduce_event(
        state,
        adapt_runtime_event(
            "tool_requested",
            {
                "run_id": "run",
                "model_call": 1,
                "tool_call_id": "agent-call",
                "name": "Agent",
                "arguments": {"agent": "explore", "task": "inspect files"},
            },
        ),
    )
    base = {
        "run_id": "run",
        "parent_tool_call_id": "agent-call",
        "agent_id": "agent-1",
        "agent_name": "explore",
        "task": "inspect files",
    }
    reduce_event(state, adapt_runtime_event("agent_started", base))
    reduce_event(
        state,
        adapt_runtime_event(
            "agent_tool_started",
            {**base, "tool_call_id": "read-1", "name": "read_file", "arguments": {"path": "README.md"}},
        ),
    )
    reduce_event(
        state,
        adapt_runtime_event(
            "agent_assistant_message",
            {**base, "model_call": 2, "content": "README describes AgentLab.", "usage": {"input_tokens": 100, "output_tokens": 20}},
        ),
    )

    agent = state.workspace.agents["agent-1"]
    tool = state.transcript.entries["run:model:1:tool:agent-call"]
    assert agent.tool_count == 1
    assert agent.model_calls == 2
    assert agent.latest_activity == "Response ready"
    assert agent.tokens == 120
    assert tool.metadata["agent_id"] == "agent-1"


def test_parallel_background_agent_tools_remain_independent() -> None:
    state = AppState()
    reduce_event(state, adapt_runtime_event("run_started", {"run_id": "run", "user_text": "delegate"}))
    for index in (1, 2):
        call_id = f"agent-{index}"
        base = {
            "run_id": "run",
            "model_call": 1,
            "tool_call_id": call_id,
            "name": "Agent",
            "arguments": {"agent": "research", "task": f"research {index}"},
        }
        reduce_event(state, adapt_runtime_event("tool_requested", base))
        reduce_event(
            state,
            adapt_runtime_event(
                "agent_started",
                {
                    "run_id": "run",
                    "agent_id": f"worker-{index}",
                    "agent_name": "research",
                    "task": f"research {index}",
                    "background": True,
                    "status": "running",
                    "parent_tool_call_id": call_id,
                },
            ),
        )
        reduce_event(
            state,
            adapt_runtime_event(
                "tool_finished",
                {**base, "status": "ok", "result": "background worker launched", "metadata": {"background": True}},
            ),
        )

    assert not entry_is_hidden_by_group(state, "run:model:1:tool:agent-1")
    assert not entry_is_hidden_by_group(state, "run:model:1:tool:agent-2")
    assert [state.workspace.agents[f"worker-{index}"].phase for index in (1, 2)] == ["running", "running"]


def test_background_agent_events_build_child_timeline_and_hide_after_completion() -> None:
    state = AppState()
    base = {
        "run_id": "run",
        "agent_id": "agent-1",
        "agent_name": "explore",
        "task": "Inspect event flow",
        "background": True,
    }

    reduce_event(state, adapt_runtime_event("agent_started", base))
    reduce_event(
        state,
        adapt_runtime_event(
            "agent_tool_started",
            {**base, "model_call": 1, "tool_call_id": "read-1", "name": "read_file", "arguments": {"path": "README.md"}},
        ),
    )
    reduce_event(state, adapt_runtime_event("agent_user_message", {**base, "content": "Prioritize README.md"}))
    reduce_event(state, adapt_runtime_event("agent_finished", {**base, "status": "ok", "summary": "Done"}))

    timeline = state.workspace.agent_transcripts["agent-1"]
    assert timeline.entries["agent-1:user"].content == "Inspect event flow"
    assert any(entry.kind == TranscriptKind.TOOL and entry.tool_name == "read_file" for entry in timeline.entries.values())
    assert any(entry.kind == TranscriptKind.USER and entry.content == "Prioritize README.md" for entry in timeline.entries.values())
    assert state.active_background_agent_ids() == []


def test_paused_and_partial_agent_events_keep_their_distinct_tui_semantics() -> None:
    state = AppState()
    base = {"run_id": "run", "agent_id": "agent-1", "agent_name": "research", "task": "Research providers", "background": True}

    reduce_event(state, adapt_runtime_event("agent_started", base))
    reduce_event(
        state,
        adapt_runtime_event(
            "agent_paused",
            {**base, "status": "paused", "summary": "Paused before handoff", "termination_reason": "shutdown"},
        ),
    )
    paused = state.workspace.agents["agent-1"]
    assert paused.phase == "paused"
    assert paused.outcome == "paused"
    assert paused.termination_reason == "shutdown"

    reduce_event(
        state,
        adapt_runtime_event("agent_finished", {**base, "status": "partial", "summary": "Evidence gap recorded"}),
    )
    completed = state.workspace.agents["agent-1"]
    assert completed.phase == "completed"
    assert completed.outcome == "partial"


def test_app_state_rejects_future_or_widget_references() -> None:
    state = AppState()
    state.assert_pure_data()


def test_new_tools_inherit_global_verbose_state() -> None:
    state = AppState()
    state.transcript.all_steps_expanded = True

    reduce_event(
        state,
        adapt_runtime_event(
            "tool_requested",
            {
                "run_id": "run",
                "model_call": 1,
                "tool_call_id": "tool-1",
                "name": "read_file",
                "arguments": {"path": "README.md"},
            },
        ),
    )

    assert state.transcript.entries["run:model:1:tool:tool-1"].expanded


def test_sandbox_lifecycle_keeps_diff_for_replay() -> None:
    state = AppState()
    payload = {
        "run_id": "run",
        "sandbox_id": "sandbox-1",
        "changed_files": ["a.py"],
        "diff_review": {"schema_version": 2, "source": "sandbox", "files": []},
    }

    reduce_event(state, adapt_runtime_event("sandbox_diff_ready", payload))
    reduce_event(state, adapt_runtime_event("sandbox_apply_requested", payload))
    reduce_event(state, adapt_runtime_event("sandbox_applied", payload))

    entry = state.transcript.entries["run:sandbox:sandbox-1"]
    assert entry.status == "ok"
    assert entry.metadata["diff_review"]["source"] == "sandbox"
    assert not entry.streaming


def test_workspace_transaction_projects_into_one_source_tool_and_replay_is_idempotent() -> None:
    state = AppState()
    review = {
        "schema_version": 2,
        "source": "tool_preview",
        "files": [],
    }
    prepared = {
        "run_id": "run",
        "tool_call_id": "tool-1",
        "name": "Write",
        "files_modified": ["src/app.py"],
        "diff_review": review,
    }
    tool = {
        "run_id": "run",
        "model_call": 1,
        "tool_call_id": "tool-1",
        "name": "Write",
        "arguments": {"file_path": "src/app.py", "content": "print('ok')\n"},
        "diff_preview": review,
    }
    committed = {**prepared, "transaction_id": "transaction-1"}

    reduce_event(state, adapt_runtime_event("workspace_change_prepared", prepared))
    assert not [entry for entry in state.transcript.entries.values() if entry.kind == TranscriptKind.TOOL]
    for event_type, payload in (
        ("tool_requested", tool),
        ("tool_started", tool),
        ("tool_finished", {**tool, "status": "ok", "result": "Wrote file"}),
        ("workspace_change_committed", committed),
    ):
        reduce_event(state, adapt_runtime_event(event_type, payload))

    replayed = adapt_session_event(SessionEvent("transaction_event", {"event": "workspace_change_committed", **committed}, ""))
    assert replayed is not None
    reduce_event(state, replayed)

    tool_entries = [entry for entry in state.transcript.entries.values() if entry.kind == TranscriptKind.TOOL]
    assert [entry.id for entry in tool_entries] == ["run:model:1:tool:tool-1"]
    entry = tool_entries[0]
    assert entry.status == "ok"
    assert not entry.streaming
    assert entry.arguments["file_path"] == "src/app.py"
    assert entry.metadata["transaction_id"] == "transaction-1"
    assert entry.metadata["diff_preview"] == review
    assert not [entry for entry in state.transcript.entries.values() if entry.id.startswith("run:workspace:")]


def test_unattributed_workspace_transaction_uses_one_fallback_entry() -> None:
    state = AppState()
    payload = {
        "run_id": "run",
        "transaction_id": "transaction-1",
        "tool_call_id": "missing-tool",
        "files_modified": ["src/app.py"],
        "diff_review": {"schema_version": 2, "source": "tool_preview", "files": []},
    }

    reduce_event(state, adapt_runtime_event("workspace_change_committed", payload))
    replayed = adapt_session_event(SessionEvent("transaction_event", {"event": "workspace_change_committed", **payload}, ""))
    assert replayed is not None
    reduce_event(state, replayed)

    entries = [entry for entry in state.transcript.entries.values() if entry.kind == TranscriptKind.TOOL]
    assert [entry.id for entry in entries] == ["run:workspace:transaction-1"]
    assert entries[0].metadata["workspace_fallback"]
    assert entries[0].metadata["transaction_id"] == "transaction-1"


def test_workspace_transaction_and_rewind_events_stay_out_of_the_transcript() -> None:
    state = AppState()

    reduce_event(
        state,
        adapt_runtime_event("checkpoint_created", {"run_id": "run", "checkpoint_id": "checkpoint-1", "message_id": "message-1"}),
    )
    reduce_event(state, adapt_runtime_event("rewind_completed", {"run_id": "rewind", "checkpoint_id": "checkpoint-1"}))

    assert "checkpoint:checkpoint-1" not in state.transcript.entries
    assert "rewind:checkpoint-1" not in state.transcript.entries


def test_stream_chars_accumulate_across_delta_types_and_reset_on_new_run() -> None:
    state = AppState()
    reduce_event(state, adapt_runtime_event("run_started", {"run_id": "run", "user_text": "x"}))
    reduce_event(state, adapt_runtime_event("thinking_delta", {"run_id": "run", "model_call": 1, "delta": "abc"}))
    reduce_event(state, adapt_runtime_event("assistant_delta", {"run_id": "run", "model_call": 1, "delta": "de"}))
    reduce_event(
        state,
        adapt_runtime_event(
            "tool_call_delta",
            {"run_id": "run", "model_call": 1, "tool_call_id": "t", "name": "Read", "arguments_delta": '{"f": 1}'},
        ),
    )
    assert state.live.stream_chars == 3 + 2 + 8

    reduce_event(state, adapt_runtime_event("run_started", {"run_id": "run", "user_text": "x"}))
    assert state.live.stream_chars == 0
    assert state.live.last_stream_at == 0.0


def test_run_started_sets_run_started_at_timer_base(monkeypatch) -> None:
    state = AppState()
    timestamps = iter((10.0,))
    monkeypatch.setattr(tui_events, "monotonic", lambda: next(timestamps))
    reduce_event(state, adapt_runtime_event("run_started", {"run_id": "run", "user_text": "x"}))
    assert state.live.run_started_at == 10.0


def test_last_stream_at_advances_on_delta_and_clears_on_new_run(monkeypatch) -> None:
    state = AppState()
    timestamps = iter((10.0, 11.0))
    monkeypatch.setattr(tui_events, "monotonic", lambda: next(timestamps))
    reduce_event(state, adapt_runtime_event("run_started", {"run_id": "run", "user_text": "x"}))
    assert state.live.last_stream_at == 0.0

    reduce_event(state, adapt_runtime_event("assistant_delta", {"run_id": "run", "model_call": 1, "delta": "hi"}))
    assert state.live.last_stream_at == 11.0
    assert state.live.stream_chars == 2


def test_stream_chars_ignores_empty_delta_without_touching_last_stream_at(monkeypatch) -> None:
    state = AppState()
    timestamps = iter((10.0, 11.0))
    monkeypatch.setattr(tui_events, "monotonic", lambda: next(timestamps))
    reduce_event(state, adapt_runtime_event("run_started", {"run_id": "run", "user_text": "x"}))
    reduce_event(state, adapt_runtime_event("thinking_delta", {"run_id": "run", "model_call": 1, "delta": ""}))
    assert state.live.stream_chars == 0
    assert state.live.last_stream_at == 0.0
