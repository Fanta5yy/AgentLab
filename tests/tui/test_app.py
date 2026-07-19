from __future__ import annotations

import asyncio
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentlab.session import SessionStore
from agentlab.tui.app import AgentLabApp
from agentlab.tui.components import PromptEditor, TranscriptEntryWidget, TranscriptView
from agentlab.tui.decisions import DecisionKind
from agentlab.tui.events import Region
from agentlab.tui.state import AgentViewState, PromptSubmission, QueueItem, TranscriptKind
from tests.conftest import FakeProvider, FakeTurn


@pytest.mark.asyncio
async def test_app_mounts_kimi_ordered_shell_and_submits_prompt(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([FakeTurn(content="hello")]))
    async with app.run_test(size=(80, 24)) as pilot:
        assert [widget.id for widget in app.screen.children] == ["transcript", "lower-chrome"]
        assert [widget.id for widget in app.query_one("#lower-chrome").children] == [
            "live-activity", "workspace-pane", "queue-pane", "composer-slot", "two-line-footer"
        ]
        editor = app.query_one(PromptEditor)
        editor.load_text("say hi")
        await pilot.press("enter")
        for _ in range(20):
            await pilot.pause(0.05)
            if app.current_task is None:
                break

        entries = list(app.state.transcript.entries.values())
        assert any(entry.kind == TranscriptKind.USER and entry.content == "say hi" for entry in entries)
        assert any(entry.kind == TranscriptKind.ASSISTANT and entry.content == "hello" for entry in entries)


@pytest.mark.asyncio
async def test_short_transcript_flows_and_long_transcript_preserves_lower_chrome(tmp_path: Path) -> None:
    short = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with short.run_test(size=(80, 24)) as pilot:
        await pilot.pause()
        transcript = short.query_one(TranscriptView)
        lower = short.query_one("#lower-chrome")
        assert lower.region.y == transcript.region.bottom
        assert lower.region.bottom < 24

    long = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with long.run_test(size=(80, 24)) as pilot:
        for index in range(40):
            await long._on_runtime_event("run_started", {"run_id": f"run-{index}", "user_text": f"message {index}"})
            await long._on_runtime_event("run_finished", {"run_id": f"run-{index}"})
        await pilot.pause()
        transcript = long.query_one(TranscriptView)
        lower = long.query_one("#lower-chrome")
        assert lower.region.y == transcript.region.bottom
        assert lower.region.bottom <= 24
        assert transcript.max_scroll_y > 0


@pytest.mark.asyncio
async def test_layout_reflows_decision_queue_tasks_and_resize(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test(size=(80, 24)) as pilot:
        await app._on_runtime_event(
            "task_listed",
            {
                "tasks": [
                    {"id": "task-1", "subject": "Inspect", "status": "in_progress"},
                    {"id": "task-2", "subject": "Verify", "status": "pending"},
                ]
            },
        )
        app.state.queue.items.extend(
            [QueueItem(PromptSubmission("queued prompt", "queued prompt")), QueueItem(PromptSubmission("echo hi", "echo hi", shell=True))]
        )
        app.state.footer.busy = True
        await app._refresh_regions(Region.WORKSPACE | Region.QUEUE | Region.FOOTER)
        await pilot.pause()

        lower = app.query_one("#lower-chrome")
        footer = app.query_one("#two-line-footer")
        assert lower.region.y >= 0
        assert lower.region.bottom <= 24
        assert footer.region.bottom <= 24

        decision_task = asyncio.create_task(app.broker.request_user_input({"question": "Continue?"}))
        await pilot.pause()
        await pilot.resize_terminal(40, 16)
        await pilot.pause()

        assert lower.region.y >= 0
        assert lower.region.bottom <= 16
        assert footer.region.bottom <= 16
        await app.broker.cancel_all()
        await decision_task


def test_workspace_restore_keeps_replayed_agent_metrics(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    app.store.upsert_agent_record(
        {"agent_id": "agent-1", "agent_name": "explore", "task": "inspect", "status": "completed"}
    )
    app.state.workspace.agents["agent-1"] = AgentViewState(
        id="agent-1",
        name="explore",
        task="inspect",
        phase="completed",
        tool_count=3,
        input_tokens=120,
        output_tokens=30,
        duration_ms=4200,
    )
    app.state.workspace.agent_order.append("agent-1")

    app._restore_workspace()

    restored = app.state.workspace.agents["agent-1"]
    assert restored.tool_count == 3
    assert restored.tokens == 150
    assert restored.duration_ms == 4200
    assert app.state.workspace.agent_order == ["agent-1"]


@pytest.mark.asyncio
async def test_streaming_updates_existing_transcript_widget(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test() as pilot:
        await app._on_runtime_event("run_started", {"run_id": "run", "user_text": "hello"})
        await app._on_runtime_event("assistant_delta", {"run_id": "run", "model_call": 1, "delta": "a"})
        await pilot.pause(0.06)
        view = app.query_one(TranscriptView)
        widget = view.widgets["run:model:1:assistant"]

        await app._on_runtime_event("assistant_delta", {"run_id": "run", "model_call": 1, "delta": "b"})
        await pilot.pause(0.06)

        assert view.widgets["run:model:1:assistant"] is widget
        assert app.state.transcript.entries["run:model:1:assistant"].content == "ab"


@pytest.mark.asyncio
async def test_ctrl_o_collapses_and_expands_read_group_members(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test() as pilot:
        await app._on_runtime_event("run_started", {"run_id": "run", "user_text": "read"})
        for index, path in enumerate(("a.py", "b.py")):
            payload = {
                "run_id": "run",
                "model_call": 1,
                "tool_call_id": f"read-{index}",
                "name": "read_file",
                "arguments": {"path": path},
                "status": "ok",
                "result": path,
            }
            await app._on_runtime_event("tool_requested", payload)
            await app._on_runtime_event("tool_finished", payload)
        await pilot.pause()

        group_id = "run:model:1:group:read"
        widget = app.query_one(TranscriptView).widgets[group_id]
        assert isinstance(widget, TranscriptEntryWidget)
        assert "a.py" in widget._render_entry(app.state.transcript.entries[group_id]).plain

        await app.action_toggle_details()
        await app.action_toggle_details()
        collapsed = widget._render_entry(app.state.transcript.entries[group_id])
        assert "ctrl+o to expand" in collapsed.plain
        assert "a.py" not in collapsed.plain

        await app.action_toggle_details()
        assert "a.py" in widget._render_entry(app.state.transcript.entries[group_id]).plain


@pytest.mark.asyncio
async def test_decision_replaces_composer_and_restores_draft_focus(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test() as pilot:
        editor = app.query_one(PromptEditor)
        editor.load_text("draft to preserve")
        decision_task = asyncio.create_task(app.broker.request_user_input({"question": "Continue?"}))
        await pilot.pause()

        assert app.broker.current is not None
        assert app.broker.current.kind == DecisionKind.QUESTION
        assert not editor.display
        request_id = app.broker.current.id
        await app.broker.resolve(request_id, {"answer": "yes", "selected": "yes"})
        assert await decision_task == {"answer": "yes", "selected": "yes"}
        await pilot.pause()

        assert editor.display
        assert editor.text == "draft to preserve"
        assert editor.has_focus


@pytest.mark.asyncio
async def test_external_editor_updates_draft_on_success(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test() as pilot:
        editor = app.query_one(PromptEditor)
        editor.load_text("before")
        app.tui_config.editor = "fake-editor --wait"
        monkeypatch.setattr(app, "suspend", lambda: nullcontext())

        def fake_run(argv, **_: object):
            Path(argv[-1]).write_text("after", encoding="utf-8")
            return SimpleNamespace(returncode=0)

        monkeypatch.setattr("agentlab.tui.app.subprocess.run", fake_run)
        await app.action_external_editor()
        await pilot.pause()

        assert editor.text == "after"
        assert app.state.footer.notice == "Draft updated from editor"


@pytest.mark.asyncio
async def test_external_editor_failure_preserves_draft(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test() as pilot:
        editor = app.query_one(PromptEditor)
        editor.load_text("keep this")
        app.tui_config.editor = "fake-editor"
        monkeypatch.setattr(app, "suspend", lambda: nullcontext())
        monkeypatch.setattr("agentlab.tui.app.subprocess.run", lambda *args, **kwargs: SimpleNamespace(returncode=1))

        await app.action_external_editor()
        await pilot.pause()

        assert editor.text == "keep this"
        assert "draft preserved" in app.state.footer.notice


@pytest.mark.asyncio
async def test_empty_up_recalls_latest_queued_message(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test() as pilot:
        app.state.queue.items.extend(
            [
                QueueItem(PromptSubmission("first", "first")),
                QueueItem(PromptSubmission("second", "second")),
            ]
        )
        editor = app.query_one(PromptEditor)
        editor.focus()
        await pilot.press("up")
        await pilot.pause()

        assert editor.text == "second"
        assert [item.submission.display_text for item in app.state.queue.items] == ["first"]


@pytest.mark.asyncio
async def test_resume_without_id_opens_filterable_session_completion(tmp_path: Path) -> None:
    previous = SessionStore(tmp_path)
    previous.append_message({"role": "user", "content": "previous work"})
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))

    async with app.run_test() as pilot:
        await app._cmd_resume("")
        await pilot.pause()
        editor = app.query_one(PromptEditor)

        assert editor.text == "/resume "
        assert any(previous.session_id in item["detail"] for item in app.state.composer.completion_items)


@pytest.mark.asyncio
async def test_rename_without_title_returns_focus_to_command_input(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    async with app.run_test() as pilot:
        await app._cmd_rename("")
        await pilot.pause()
        assert app.query_one(PromptEditor).text == "/rename "
        assert app.query_one(PromptEditor).has_focus
