from __future__ import annotations

from pathlib import Path

import pytest

from agentlab.core.models import AgentEvent
from agentlab.session.models import RewindCandidate
from agentlab.tui.app import AgentLabApp
from agentlab.tui.handlers import rewind
from agentlab.tui.overlays import CommandPanelItem, InlineDiff, OverlayRoute, SecondaryOverlayHost
from agentlab.tui.screens import SubagentScreen
from agentlab.tui.state import AgentViewState, SubagentDetail, TranscriptEntry, TranscriptKind, TranscriptState
from agentlab.tui.widgets.composer import PromptEditor
from agentlab.tui.widgets.transcript import TranscriptEntryWidget
from agentlab.workspace.diff import build_diff_set, build_file_diff
from tests.conftest import FakeProvider, init_git_repo


@pytest.mark.asyncio
async def test_inline_diff_navigates_files_details_and_copies_patch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    first = build_file_diff(path="a.py", before="one\ntwo\nthree\nfour\n", after="ONE\ntwo\nthree\nFOUR\n", context_lines=0)
    second = build_file_diff(path="b.py", before="x\n", after="y\n")
    review = build_diff_set(source="tool_preview", files=[first, second]).to_payload()
    copied: list[str] = []
    monkeypatch.setattr("agentlab.tui.overlays.copy_to_system_clipboard", lambda text: copied.append(text) or True)
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))

    async with app.run_test(size=(80, 24)) as pilot:
        app._open_inline_overlay(OverlayRoute("diff", "Diff review", data={"diff": InlineDiff(review)}))
        await pilot.pause()
        overlay = app.query_one(SecondaryOverlayHost)
        diff = overlay.current.data["diff"]
        assert diff.selected_file == 0
        assert overlay.display
        assert app.query_one("#transcript").is_mounted

        await pilot.press("down")
        assert diff.selected_file == 1
        await pilot.press("enter")
        assert diff.detail
        await pilot.press("c")

        assert copied and "b.py" in copied[0]
        await pilot.press("escape")
        assert not diff.detail


@pytest.mark.asyncio
async def test_inline_diff_uses_single_column_on_narrow_terminal(tmp_path: Path) -> None:
    review = build_diff_set(source="tool_preview", files=[build_file_diff(path="a.py", before="x", after="y")]).to_payload()
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))

    async with app.run_test(size=(40, 16)) as pilot:
        app._open_inline_overlay(OverlayRoute("diff", "Diff review", data={"diff": InlineDiff(review)}))
        await pilot.pause()
        overlay = app.query_one(SecondaryOverlayHost)
        assert overlay.display
        assert "a.py" in overlay.query_one("#secondary-overlay-body").render().plain


@pytest.mark.asyncio
async def test_inline_diff_switches_current_and_transaction_run_sources(tmp_path: Path) -> None:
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
        app._open_inline_overlay(
            OverlayRoute("diff", "Diff review", data={"diff": InlineDiff(cwd=tmp_path, session=app.store)})
        )
        await pilot.pause()
        diff = app.query_one(SecondaryOverlayHost).current.data["diff"]
        assert diff.current_source.label == "Current"
        assert any(item.path == "tracked.txt" for item in diff._source_files())

        await pilot.press("right")
        assert diff.current_source.label == "T1"
        body = app.query_one(SecondaryOverlayHost).query_one("#secondary-overlay-body").render().plain
        assert "Update the transaction diff presentation" in body
        assert "generated.py" in body

        await pilot.press("enter")
        assert diff.detail
        assert diff.current_file is not None
        assert diff.current_file.hunks[0].lines[0].text == "value = 1"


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
async def test_inline_rewind_navigates_and_renders_net_stats(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    candidates = [
        RewindCandidate("cp-new", "m-new", "e-new", "new prompt", "2026-01-01T00:00:00Z", 1, 2, 1, 0, True),
        RewindCandidate("cp-old", "m-old", "e-old", "old prompt", "2025-01-01T00:00:00Z", 0, 0, 0, 0, False),
    ]
    async with app.run_test(size=(80, 24)) as pilot:
        app._open_inline_overlay(OverlayRoute("rewind", "Rewind", candidates=candidates))
        await pilot.pause()
        overlay = app.query_one(SecondaryOverlayHost)
        assert "+2 -1" in overlay.query_one("#secondary-overlay-body").render().plain
        await pilot.press("down")
        assert overlay.current.selected == 1
        await pilot.press("enter")
        await pilot.pause()
        assert not overlay.active


@pytest.mark.asyncio
async def test_inline_selector_filters_skips_disabled_entries_and_restores_focus(tmp_path: Path) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    selected: list[str] = []

    async def choose(value: str) -> None:
        selected.append(value)

    async with app.run_test(size=(80, 24)) as pilot:
        editor = app.query_one(PromptEditor)
        editor.load_text("draft before menu")
        route = OverlayRoute(
            "selector",
            "Choose target",
            items=[
                CommandPanelItem("Beta unavailable", value="disabled", detail="not installed", disabled=True),
                CommandPanelItem("Beta ready", value="ready", detail="available now"),
                CommandPanelItem("Gamma", value="gamma", detail="different target"),
            ],
            callback=choose,
        )
        app._open_inline_overlay(route, restore_draft=True)
        await pilot.pause()
        overlay = app.query_one(SecondaryOverlayHost)
        assert route.selected == 1
        assert app.query_one("#transcript").is_mounted

        await pilot.press("b")
        await pilot.pause()
        assert route.filter_text == "b"
        assert route.selected == 1
        await pilot.press("enter")
        await pilot.pause()
        assert selected == ["ready"]
        assert not overlay.active
        assert editor.text == "draft before menu"
        assert editor.has_focus


@pytest.mark.asyncio
async def test_inline_rewind_esc_returns_through_nested_routes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = AgentLabApp(cwd=tmp_path, provider=FakeProvider([]))
    candidate = RewindCandidate("cp-1", "m-1", "e-1", "refactor the menu", "2026-01-01T00:00:00Z", 1, 2, 1, 0, True)
    monkeypatch.setattr(app.runtime, "list_rewind_candidates", lambda: [candidate])

    async with app.run_test(size=(80, 24)) as pilot:
        await rewind.open_rewind_candidates(app)
        await pilot.pause()
        overlay = app.query_one(SecondaryOverlayHost)
        assert overlay.depth == 1
        # The picker defaults to the virtual (current) row, so select the
        # real candidate before confirming a rewind scope.
        await pilot.press("up")
        await pilot.press("enter")
        await pilot.pause()
        assert overlay.depth == 2
        assert overlay.current is not None and overlay.current.kind == "rewind_confirm"

        await pilot.press("escape")
        await pilot.pause()
        assert overlay.depth == 1
        assert overlay.current is not None and overlay.current.kind == "rewind"


def test_subagent_detail_includes_provider_attempts() -> None:
    detail = SubagentDetail(
        agent=AgentViewState(id="agent-1", name="research", task="research", phase="completed", outcome="partial"),
        result={
            "headline": "Only partial evidence is available.",
            "provider_attempts": [
                {"provider": "deepseek", "ok": False, "error_type": "web_provider_quota"},
                {"provider": "deepseek", "ok": True},
            ],
        },
    )

    rendered = SubagentScreen(detail)._result_body().plain

    assert "Provider attempts" in rendered
    assert "deepseek: web_provider_quota" in rendered
    assert "deepseek: succeeded" in rendered


def test_relative_time_formats_iso_stamps() -> None:
    from datetime import datetime, timezone

    from agentlab.tui.overlays import _relative_time

    now = datetime(2026, 7, 31, 12, 0, 0, tzinfo=timezone.utc)
    assert _relative_time("2026-07-31T11:59:30Z", now=now) == "just now"
    assert _relative_time("2026-07-31T11:55:00Z", now=now) == "5 minutes ago"
    assert _relative_time("2026-07-31T10:00:00Z", now=now) == "2 hours ago"
    assert _relative_time("2026-07-28T12:00:00Z", now=now) == "3 days ago"
    assert _relative_time("2026-07-01T00:00:00Z", now=now) == "2026-07-01"
    assert _relative_time("not-a-date") == "not-a-date"


def test_rewind_prompt_lines_wraps_and_truncates() -> None:
    from agentlab.tui.overlays import _rewind_prompt_lines

    assert _rewind_prompt_lines("", 30) == ["((empty message))"]
    lines = _rewind_prompt_lines("a b c d e f g h i j k", 5, max_lines=3)
    assert len(lines) <= 3
    assert lines and all(len(line) <= 5 for line in lines)
    assert _rewind_prompt_lines("supercalifragilisticexpialidocious", 8, max_lines=1) == ["super..."]
    # A single over-wide word truncates in place rather than spanning rows.
    assert _rewind_prompt_lines("x" * 200, 20, max_lines=3) == ["xxxxxxxxxxxxxxxxx..."]
