from __future__ import annotations

from pathlib import Path

import pytest

from agentlab.permissions import PermissionMode
from agentlab.providers import ToolCall
from agentlab.tui.app import AgentLabApp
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


@pytest.mark.asyncio
async def test_permission_modal_can_deny(tmp_path: Path) -> None:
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

