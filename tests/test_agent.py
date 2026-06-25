from __future__ import annotations

from pathlib import Path

import pytest

from agentlab.core.agent import CodingAgent
from agentlab.permissions import PermissionMode
from agentlab.providers import ToolCall
from agentlab.session import SessionStore
from agentlab.tools import ToolRegistry, create_default_registry
from tests.conftest import FakeProvider, FakeTurn


async def approve_all(*_: object) -> bool:
    return True


async def deny_all(*_: object) -> bool:
    return False


async def emit_noop(*_: object) -> None:
    return None


def make_agent(
    tmp_path: Path,
    provider: FakeProvider,
    registry: ToolRegistry | None = None,
    mode: PermissionMode = PermissionMode.DEFAULT,
    approve=approve_all,
) -> CodingAgent:
    return CodingAgent(
        cwd=tmp_path,
        model="fake-model",
        provider=provider,
        registry=registry or create_default_registry(tmp_path),
        session=SessionStore(tmp_path),
        permission_mode=mode,
        approve=approve,
        emit=emit_noop,
    )


@pytest.mark.asyncio
async def test_agent_reads_file_with_tool_call(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("hello", encoding="utf-8")
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("call-1", "read_file", {"path": "README.md"})]),
            FakeTurn(content="README says hello."),
        ]
    )
    result = await make_agent(tmp_path, provider).run("read README")
    assert result.final_text == "README says hello."
    assert provider.requests[0]["tools"]


@pytest.mark.asyncio
async def test_default_write_requires_approval(tmp_path: Path) -> None:
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("call-1", "write_file", {"path": "hello.py", "content": "print('hi')"})]),
            FakeTurn(content="could not write"),
        ]
    )
    result = await make_agent(tmp_path, provider, approve=deny_all).run("create hello.py")
    assert result.final_text == "could not write"
    assert not (tmp_path / "hello.py").exists()


@pytest.mark.asyncio
async def test_plan_mode_exposes_only_read_tools_and_blocks_write(tmp_path: Path) -> None:
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("call-1", "write_file", {"path": "hello.py", "content": "print('hi')"})]),
            FakeTurn(content="plan only"),
        ]
    )
    await make_agent(tmp_path, provider, mode=PermissionMode.PLAN).run("make file")
    exposed = {schema["function"]["name"] for schema in provider.requests[0]["tools"]}
    assert exposed == {"read_file", "list_dir", "search_text"}
    assert not (tmp_path / "hello.py").exists()


@pytest.mark.asyncio
async def test_accept_edits_writes_and_checkpoints(tmp_path: Path) -> None:
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("call-1", "write_file", {"path": "hello.py", "content": "print('hi')"})]),
            FakeTurn(content="done"),
        ]
    )
    agent = make_agent(tmp_path, provider, mode=PermissionMode.ACCEPT_EDITS)
    await agent.run("create hello.py")
    assert (tmp_path / "hello.py").read_text(encoding="utf-8") == "print('hi')"
    assert any(event.type == "checkpoint" for event in agent.session.load())

