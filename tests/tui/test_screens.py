from __future__ import annotations

from pathlib import Path

import pytest

from agentlab.core.diff import build_diff_set, build_file_diff
from agentlab.core.models import AgentEvent
from agentlab.session_runtime import RewindCandidate
from agentlab.tui.app import AgentLabApp
from agentlab.tui.components import TranscriptEntryWidget
from agentlab.tui.screens import DiffScreen, RewindCheckpointScreen, SubagentScreen
from agentlab.tui.state import AgentViewState, SubagentDetail, TranscriptEntry, TranscriptKind, TranscriptState
from tests.conftest import FakeProvider, init_git_repo


@pytest.mark.asyncio
async def test_fixed_diff_screen_navigates_files_details_and_copies_patch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first = build_file_diff(path="a.py", before="one\ntwo\nthree\nfour\n", after="ONE\ntwo\nthree\nFOUR\n", context_lines=0)
    second = build_file_diff(path="b.py", before="x\n", after="y\n")
    review = build_diff_set(source="tool_preview", files=[first, second]).to_payload()
    copied: list[str] = []
    monkeypatch.setattr("agentlab.tui.screens.copy_to_system_clipboard", lambda text: copied.append(text) or True)
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))

    async with app.run_test(size=(80, 24)) as pilot:
        screen = DiffScreen(review)
        app.push_screen(screen)
        await pilot.pause()
        assert screen.selected_file == 0
        assert screen.query_one("#diff-scroll").display

        await pilot.press("down")
        assert screen.selected_file == 1
        await pilot.press("enter")
        assert screen.detail
        await pilot.press("c")

        assert copied and "b.py" in copied[0]
        await pilot.press("escape")
        assert not screen.detail


@pytest.mark.asyncio
async def test_fixed_diff_screen_uses_single_column_on_narrow_terminal(tmp_path: Path) -> None:
    review = build_diff_set(source="tool_preview", files=[build_file_diff(path="a.py", before="x", after="y")]).to_payload()
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))

    async with app.run_test(size=(40, 16)) as pilot:
        screen = DiffScreen(review)
        app.push_screen(screen)
        await pilot.pause()
        assert screen.query_one("#diff-scroll").display
        assert "a.py" in screen.query_one("#diff-content").render().plain


@pytest.mark.asyncio
async def test_diff_screen_switches_current_and_transaction_run_sources(tmp_path: Path) -> None:
    (tmp_path / "tracked.txt").write_text("before\n", encoding="utf-8")
    init_git_repo(tmp_path)
    (tmp_path / "tracked.txt").write_text("after\n", encoding="utf-8")
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    app.store.append_runtime_event(AgentEvent("run_started", "run-1", {"user_text": "Update the transaction diff presentation"}))
    app.store.transactions.record(
        "write",
        [{"path": "generated.py", "before_exists": False, "after_exists": True, "after_content": "value = 1\n"}],
        run_id="run-1",
    )

    async with app.run_test(size=(80, 24)) as pilot:
        screen = DiffScreen(cwd=tmp_path, session=app.store)
        app.push_screen(screen)
        await pilot.pause()
        assert screen.current_source.label == "Current"
        assert any(item.path == "tracked.txt" for item in screen._source_files())

        await pilot.press("right")
        assert screen.current_source.label == "T1"
        assert "Update the transaction diff presentation" in screen.query_one("#diff-content").render().plain
        assert "generated.py" in screen.query_one("#diff-content").render().plain

        await pilot.press("enter")
        assert screen.detail
        assert screen.current_file is not None
        assert screen.current_file.hunks[0].lines[0].text == "value = 1"


@pytest.mark.asyncio
async def test_subagent_screen_closes_with_ctrl_x(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    transcript = TranscriptState()
    transcript.upsert(TranscriptEntry("agent-1:user", TranscriptKind.USER, run_id="agent-1", content="inspect"))
    transcript.upsert(
        TranscriptEntry("agent-1:assistant", TranscriptKind.ASSISTANT, run_id="agent-1", content="child result")
    )
    detail = SubagentDetail(
        agent=AgentViewState(id="agent-1", name="explore", task="inspect", phase="running"),
        transcript=transcript,
    )
    async with app.run_test() as pilot:
        app.push_screen(SubagentScreen(detail))
        await pilot.pause()
        assert isinstance(app.screen, SubagentScreen)
        child_entry = app.screen.query(".transcript-entry").last(TranscriptEntryWidget)
        assert child_entry
        assert child_entry.state.transcript.entries["agent-1:assistant"].content == "child result"
        await pilot.press("ctrl+x")
        await pilot.pause()
        assert not isinstance(app.screen, SubagentScreen)


@pytest.mark.asyncio
async def test_rewind_checkpoint_screen_navigates_and_renders_net_stats(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    candidates = [
        RewindCandidate("cp-new", "m-new", "e-new", "new prompt", "2026-01-01T00:00:00Z", 1, 2, 1, 0, True),
        RewindCandidate("cp-old", "m-old", "e-old", "old prompt", "2025-01-01T00:00:00Z", 0, 0, 0, 0, False),
    ]
    async with app.run_test(size=(80, 24)) as pilot:
        screen = RewindCheckpointScreen(candidates)
        app.push_screen(screen)
        await pilot.pause()
        assert "+2 -1" in screen.query_one("#rewind-checkpoint-items").render().plain
        await pilot.press("down")
        assert screen.selected == 1
        await pilot.press("enter")
        await pilot.pause()
        assert not isinstance(app.screen, RewindCheckpointScreen)


def test_subagent_detail_includes_provider_attempts() -> None:
    detail = SubagentDetail(
        agent=AgentViewState(id="agent-1", name="research", task="research", phase="completed", outcome="partial"),
        result={
            "headline": "Only partial evidence is available.",
            "provider_attempts": [
                {"provider": "tavily", "ok": False, "error_type": "web_provider_quota"},
                {"provider": "exa", "ok": True},
            ],
        },
    )

    rendered = SubagentScreen(detail)._result_body().plain

    assert "Provider attempts" in rendered
    assert "tavily: web_provider_quota" in rendered
    assert "exa: succeeded" in rendered
