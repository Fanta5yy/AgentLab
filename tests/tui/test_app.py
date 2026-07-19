from __future__ import annotations

import asyncio
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from agentlab.session import SessionStore
from agentlab.tui.app import AgentLabApp
from agentlab.tui.components import PromptEditor, TranscriptView
from agentlab.tui.decisions import DecisionKind
from agentlab.tui.state import PromptSubmission, QueueItem, TranscriptKind
from tests.conftest import FakeProvider, FakeTurn


@pytest.mark.asyncio
async def test_app_mounts_kimi_ordered_shell_and_submits_prompt(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([FakeTurn(content="hello")]))
    async with app.run_test(size=(80, 24)) as pilot:
        assert [widget.id for widget in app.screen.children] == [
            "transcript",
            "live-activity",
            "workspace-pane",
            "queue-pane",
            "composer-slot",
            "two-line-footer",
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
