from __future__ import annotations

from pathlib import Path

import pytest

from agentlab.core.diff import build_diff_set, build_file_diff
from agentlab.session_runtime import RewindCandidate
from agentlab.tui.app import AgentLabApp
from agentlab.tui.components import TranscriptEntryWidget
from agentlab.tui.screens import DiffScreen, RewindCheckpointScreen, SubagentScreen
from agentlab.tui.state import AgentViewState, SubagentDetail, TranscriptEntry, TranscriptKind, TranscriptState
from tests.conftest import FakeProvider


@pytest.mark.asyncio
async def test_diff_screen_navigates_files_hunks_and_copies_patch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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
        assert screen.query_one("#diff-files-scroll").display

        await pilot.press("right")
        assert screen.selected_file == 1
        await pilot.press("left")
        await pilot.press("right_square_bracket")
        assert screen.selected_hunk == 1
        await pilot.press("c")

        assert copied and "a.py" in copied[0]


@pytest.mark.asyncio
async def test_diff_screen_hides_file_sidebar_on_narrow_terminal(tmp_path: Path) -> None:
    review = build_diff_set(source="tool_preview", files=[build_file_diff(path="a.py", before="x", after="y")]).to_payload()
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))

    async with app.run_test(size=(40, 16)) as pilot:
        screen = DiffScreen(review)
        app.push_screen(screen)
        await pilot.pause()
        assert not screen.query_one("#diff-files-scroll").display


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
