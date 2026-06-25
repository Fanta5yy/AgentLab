from __future__ import annotations

from pathlib import Path

import pytest

from agentlab.permissions import PermissionMode
from agentlab.providers import ToolCall
from agentlab.tui.app import AgentLabApp
from agentlab.tui.models import ToolStepStatus
from tests.conftest import FakeProvider, FakeTurn


@pytest.mark.asyncio
async def test_shift_tab_cycles_permission_mode(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        assert pilot.app.permission_mode == PermissionMode.DEFAULT
        await pilot.press("shift+tab")
        assert pilot.app.permission_mode == PermissionMode.ACCEPT_EDITS


@pytest.mark.asyncio
async def test_tui_submit_uses_fake_provider(tmp_path: Path) -> None:
    provider = FakeProvider([FakeTurn(content="hello from fake")])
    async with AgentLabApp(cwd=tmp_path, provider=provider).run_test() as pilot:
        await pilot.click("#prompt")
        await pilot.press(*list("hi"))
        await pilot.press("enter")
        await pilot.pause()
        assert provider.requests
        transcript = pilot.app.query_one("#transcript")
        assert transcript.runs
        run = next(iter(transcript.runs.values()))
        assert run.user_text == "hi"
        assert run.assistant_messages == ["hello from fake"]


@pytest.mark.asyncio
async def test_inline_permission_can_deny(tmp_path: Path) -> None:
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("call-1", "write_file", {"path": "hello.py", "content": "x"})]),
            FakeTurn(content="denied"),
        ]
    )
    async with AgentLabApp(cwd=tmp_path, provider=provider).run_test() as pilot:
        await pilot.click("#prompt")
        await pilot.press(*list("write"))
        await pilot.press("enter")
        await pilot.pause()
        await pilot.press("n")
        await pilot.pause()
        assert not (tmp_path / "hello.py").exists()
        transcript = pilot.app.query_one("#transcript")
        run = next(iter(transcript.runs.values()))
        assert run.tool_steps["call-1"].status == ToolStepStatus.DENIED


@pytest.mark.asyncio
async def test_inline_permission_can_approve_and_show_diff(tmp_path: Path) -> None:
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("call-1", "write_file", {"path": "hello.py", "content": "x"})]),
            FakeTurn(content="done"),
        ]
    )
    async with AgentLabApp(cwd=tmp_path, provider=provider).run_test() as pilot:
        await pilot.click("#prompt")
        await pilot.press(*list("write"))
        await pilot.press("enter")
        await pilot.pause()
        await pilot.press("y")
        await pilot.pause()
        assert (tmp_path / "hello.py").read_text(encoding="utf-8") == "x"
        transcript = pilot.app.query_one("#transcript")
        run = next(iter(transcript.runs.values()))
        step = run.tool_steps["call-1"]
        assert step.status == ToolStepStatus.OK
        assert step.diff_preview
        assert "+x" in step.diff_preview["diff"]


@pytest.mark.asyncio
async def test_clear_command_clears_structured_transcript(tmp_path: Path) -> None:
    provider = FakeProvider([FakeTurn(content="hello")])
    async with AgentLabApp(cwd=tmp_path, provider=provider).run_test() as pilot:
        await pilot.click("#prompt")
        await pilot.press(*list("hi"))
        await pilot.press("enter")
        await pilot.pause()
        transcript = pilot.app.query_one("#transcript")
        assert transcript.runs

        await pilot.click("#prompt")
        await pilot.press("/", "c", "l", "e", "a", "r")
        await pilot.press("enter")
        await pilot.pause()

        assert not transcript.runs


@pytest.mark.asyncio
async def test_bang_command_uses_inline_permission(tmp_path: Path) -> None:
    async with AgentLabApp(cwd=tmp_path, provider=FakeProvider([])).run_test() as pilot:
        await pilot.click("#prompt")
        await pilot.press("!", "e", "c", "h", "o", " ", "h", "i")
        await pilot.press("enter")
        await pilot.pause()
        transcript = pilot.app.query_one("#transcript")
        run = next(iter(transcript.runs.values()))
        step = next(iter(run.tool_steps.values()))
        assert step.status == ToolStepStatus.AWAITING_APPROVAL

        await pilot.press("n")
        await pilot.pause()
        assert step.status == ToolStepStatus.DENIED
