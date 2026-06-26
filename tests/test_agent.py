from __future__ import annotations

from pathlib import Path

import pytest

from agentlab.core.agent import CodingAgent
from agentlab.core.models import ApprovalDecision
from agentlab.permissions import PermissionMode
from agentlab.providers import ToolCall
from agentlab.session import SessionStore
from agentlab.tools import ToolRegistry, create_default_registry
from tests.conftest import FakeProvider, FakeTurn


async def approve_all(*_: object) -> ApprovalDecision:
    return ApprovalDecision(approved=True, remember="none")


async def deny_all(*_: object) -> ApprovalDecision:
    return ApprovalDecision(approved=False, remember="none")


async def emit_noop(*_: object) -> None:
    return None


async def approve_once_session(*_: object) -> ApprovalDecision:
    return ApprovalDecision(approved=True, remember="session")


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
    assert exposed == {"read_file", "list_dir", "search_text", "glob_files", "delegate_task"}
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


@pytest.mark.asyncio
async def test_agent_emits_structured_tool_event_order_for_approval(tmp_path: Path) -> None:
    events: list[tuple[str, dict]] = []

    async def capture(event_type: str, payload: dict) -> None:
        events.append((event_type, payload))

    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("call-1", "write_file", {"path": "hello.py", "content": "x"})]),
            FakeTurn(content="done"),
        ]
    )
    agent = CodingAgent(
        cwd=tmp_path,
        model="fake-model",
        provider=provider,
        registry=create_default_registry(tmp_path),
        session=SessionStore(tmp_path),
        permission_mode=PermissionMode.DEFAULT,
        approve=approve_all,
        emit=capture,
    )

    await agent.run("create hello.py")

    tool_events = [event_type for event_type, _ in events if event_type.startswith("tool_") or event_type == "approval_requested"]
    assert tool_events == ["tool_requested", "approval_requested", "tool_started", "tool_finished"]
    payload = next(payload for event_type, payload in events if event_type == "tool_requested")
    assert payload["run_id"]
    assert payload["tool_call_id"] == "call-1"
    assert payload["diff_preview"]["path"] == "hello.py"


@pytest.mark.asyncio
async def test_agent_permission_deny_skips_approval_and_execution(tmp_path: Path) -> None:
    events: list[str] = []

    async def capture(event_type: str, _: dict) -> None:
        events.append(event_type)

    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("call-1", "write_file", {"path": ".env", "content": "SECRET=x"})]),
            FakeTurn(content="blocked"),
        ]
    )
    await CodingAgent(
        cwd=tmp_path,
        model="fake-model",
        provider=provider,
        registry=create_default_registry(tmp_path),
        session=SessionStore(tmp_path),
        permission_mode=PermissionMode.PLAN,
        approve=approve_all,
        emit=capture,
    ).run("write env")

    assert "tool_requested" in events
    assert "approval_requested" not in events
    assert "tool_started" not in events
    assert not (tmp_path / ".env").exists()


@pytest.mark.asyncio
async def test_agent_approval_deny_skips_execution(tmp_path: Path) -> None:
    events: list[tuple[str, dict]] = []

    async def capture(event_type: str, payload: dict) -> None:
        events.append((event_type, payload))

    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("call-1", "write_file", {"path": "hello.py", "content": "x"})]),
            FakeTurn(content="denied"),
        ]
    )
    await CodingAgent(
        cwd=tmp_path,
        model="fake-model",
        provider=provider,
        registry=create_default_registry(tmp_path),
        session=SessionStore(tmp_path),
        permission_mode=PermissionMode.DEFAULT,
        approve=deny_all,
        emit=capture,
    ).run("create hello.py")

    assert [event_type for event_type, _ in events if event_type in {"approval_requested", "tool_started"}] == [
        "approval_requested"
    ]
    finished = [payload for event_type, payload in events if event_type == "tool_finished"]
    assert finished[-1]["status"] == "denied"
    assert not (tmp_path / "hello.py").exists()


@pytest.mark.asyncio
async def test_session_remember_skips_repeat_approval(tmp_path: Path) -> None:
    approvals = 0

    async def approve_remember(*_: object) -> ApprovalDecision:
        nonlocal approvals
        approvals += 1
        return ApprovalDecision(approved=True, remember="session")

    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("call-1", "write_file", {"path": "hello.py", "content": "x"})]),
            FakeTurn(tool_calls=[ToolCall("call-2", "write_file", {"path": "hello.py", "content": "y"})]),
            FakeTurn(content="done"),
        ]
    )
    agent = make_agent(tmp_path, provider, mode=PermissionMode.DEFAULT, approve=approve_remember)
    result = await agent.run("update hello twice")
    assert result.final_text == "done"
    assert approvals == 1


@pytest.mark.asyncio
async def test_stream_failure_before_first_event_falls_back_to_complete(tmp_path: Path) -> None:
    provider = FakeProvider([FakeTurn(content="fallback worked")], fail_before_first_event=True)
    result = await make_agent(tmp_path, provider).run("say hi")
    assert result.final_text == "fallback worked"


@pytest.mark.asyncio
async def test_stream_failure_after_delta_fails_run(tmp_path: Path) -> None:
    provider = FakeProvider([FakeTurn(content="partial then fail")], fail_after_delta=True)
    result = await make_agent(tmp_path, provider).run("say hi")
    assert result.stop_reason.value == "error"
