from __future__ import annotations

from agentlab.tui import events as tui_events
from agentlab.tui.components import TranscriptEntryWidget
from agentlab.tui.events import adapt_runtime_event, entry_is_hidden_by_group, reduce_event
from agentlab.tui.renderers import default_tool_renderers
from agentlab.tui.state import AppState, TranscriptEntry, TranscriptKind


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


def test_completed_thinking_tracks_live_duration_without_changing_replay_projection(monkeypatch) -> None:
    live = AppState()
    timestamps = iter((10.0, 11.2))
    monkeypatch.setattr(tui_events, "monotonic", lambda: next(timestamps))
    reduce_event(live, adapt_runtime_event("thinking_delta", {"run_id": "run", "model_call": 1, "delta": "private reasoning"}))
    reduce_event(live, adapt_runtime_event("thinking_message", {"run_id": "run", "model_call": 1, "content": "private reasoning"}))

    entry = live.transcript.entries["run:model:1:thinking"]
    assert entry.duration_ms == 1200
    assert not entry.streaming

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
    assert not state.live.visible

    reduce_event(state, adapt_runtime_event("assistant_delta", {"run_id": "run", "model_call": 1, "delta": "answer"}))
    assert state.live.label == "Writing response..."

    tool = {"run_id": "run", "model_call": 1, "tool_call_id": "read-1", "name": "read_file", "arguments": {"path": "README.md"}}
    reduce_event(state, adapt_runtime_event("tool_started", tool))
    assert state.live.label == "Reading README.md..."

    reduce_event(state, adapt_runtime_event("tool_finished", {**tool, "status": "ok", "result": "read"}))
    assert not state.live.visible
    assert state.live.label == ""


def test_run_completion_marks_requested_activity_inactive_before_next_run() -> None:
    state = AppState()
    request = {"run_id": "first", "model_call": 1, "tool_call_id": "shell-1", "name": "Bash", "arguments": {"command": "pytest"}}
    reduce_event(state, adapt_runtime_event("tool_requested", request))
    reduce_event(state, adapt_runtime_event("run_cancelled", {"run_id": "first"}))

    assert state.live.items["tool:shell-1"].status == "cancelled"
    group = state.transcript.entries["first:model:1:activity:0"]
    assert group.status == "cancelled"
    assert "1 cancelled" in TranscriptEntryWidget(state, group.id, default_tool_renderers())._render_entry(group).plain
    reduce_event(state, adapt_runtime_event("run_started", {"run_id": "second", "user_text": "next"}))
    assert not state.live.items
    assert state.live.label == "Starting run..."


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
    assert collapsed == "● Thought for 1s"
    assert "private reasoning" not in collapsed

    entry.expanded = True
    expanded = widget._render_entry(entry).plain
    assert expanded.startswith("● Thought for 1s\n  private reasoning")
    assert "that must stay collapsed" in expanded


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
    assert group.activity.search_count == 1
    assert group.activity.list_count == 1
    assert group.activity.web_search_count == 1
    assert group.activity.web_fetch_count == 1
    assert group.activity.shell_count == 1
    assert entry_is_hidden_by_group(state, "run:model:1:thinking")

    rendered = TranscriptEntryWidget(state, group.id, default_tool_renderers())._render_entry(group).plain
    assert rendered.startswith(
        "● Thought for 1s, read 1 file, searched for 1 pattern, listed 1 directory, searched the web 1 time, fetched 1 page, ran 1 shell command"
    )


def test_exploration_groups_break_for_writes_and_keep_approvals_visible() -> None:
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
    assert "run:model:2:activity:0" not in state.transcript.entries
    assert not entry_is_hidden_by_group(state, "run:model:2:tool:ask")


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
    group = state.transcript.entries["run:model:1:activity:0"]
    widget = TranscriptEntryWidget(state, group.id, default_tool_renderers())

    assert "1 failed" in widget._render_entry(group).plain
    group.expanded = True
    expanded = widget._render_entry(group).plain
    assert "Command failed" in expanded
    assert "tests failed" in expanded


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


def test_workspace_transaction_and_rewind_events_project_without_legacy_sandbox() -> None:
    state = AppState()
    payload = {
        "run_id": "run",
        "transaction_id": "transaction-1",
        "tool_call_id": "tool-1",
        "files_modified": ["src/app.py"],
        "diff_review": {"schema_version": 2, "source": "transaction", "files": []},
    }

    reduce_event(state, adapt_runtime_event("workspace_change_prepared", payload))
    entry = state.transcript.entries["run:workspace:transaction-1"]
    assert entry.status == "review_ready"
    assert entry.streaming
    assert entry.metadata["diff_preview"]["source"] == "transaction"

    reduce_event(state, adapt_runtime_event("workspace_change_committed", payload))
    assert entry.status == "ok"
    assert not entry.streaming
    assert entry.arguments == {"changed_files": ["src/app.py"]}

    reduce_event(
        state,
        adapt_runtime_event("checkpoint_created", {"run_id": "run", "checkpoint_id": "checkpoint-1", "message_id": "message-1"}),
    )
    reduce_event(state, adapt_runtime_event("rewind_completed", {"run_id": "rewind", "checkpoint_id": "checkpoint-1"}))

    assert state.transcript.entries["checkpoint:checkpoint-1"].status == "ok"
    assert state.transcript.entries["rewind:checkpoint-1"].status == "ok"
