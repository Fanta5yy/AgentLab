from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from agentlab.core.models import AgentRunConfig
from agentlab.core.subagent import AgentWorkerSupervisor
from agentlab.providers import ProviderResponse, ToolCall
from agentlab.session import SessionStore
from agentlab.tools import ToolStatus, create_default_registry
from agentlab.tools.base import ToolExecutionContext
from tests.conftest import FakeProvider, FakeTurn


class HangingProvider(FakeProvider):
    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], model: str) -> ProviderResponse:
        self.requests.append({"messages": messages, "tools": tools, "model": model})
        await asyncio.sleep(60)
        return ProviderResponse("late", [])


@pytest.mark.asyncio
async def test_agent_foreground_returns_terminal_result(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    provider = FakeProvider([FakeTurn(content='{"status":"ok","headline":"done","findings":["read enough"]}')])

    result = await registry.run_validated(
        "Agent",
        {"task": "inspect workspace", "agent": "explore"},
        ToolExecutionContext(provider=provider, model="fake-model"),
    )

    assert result.status == ToolStatus.OK
    assert "Subagent explore ok: done" in result.content
    assert result.metadata["source"] == "agent"
    assert result.metadata["result_ref"] == "result.json"


@pytest.mark.asyncio
async def test_agent_background_and_send_message_join(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    supervisor = AgentWorkerSupervisor(session)
    progress: list[dict] = []

    async def capture(payload: dict) -> None:
        progress.append(payload)

    started = await registry.run_validated(
        "Agent",
        {"task": "inspect quickly", "background": True},
        ToolExecutionContext(
            session=session,
            provider=FakeProvider([FakeTurn(content='{"status":"ok","headline":"done","findings":["ok"]}')]),
            model="fake-model",
            emit_progress=capture,
            agent_supervisor=supervisor,
        ),
    )

    agent_id = started.metadata["agent_id"]
    joined = await registry.run_validated(
        "SendMessage",
        {"agent_id": agent_id, "wait": True, "timeout_seconds": 2},
        ToolExecutionContext(session=session, agent_supervisor=supervisor),
    )

    assert started.status == ToolStatus.OK
    assert joined.status == ToolStatus.OK
    assert session.get_agent(agent_id).status.value == "completed"
    assert (session.agents_dir / agent_id / "result.json").exists()
    assert '"headline": "done"' in joined.content
    assert any(item.get("event") == "agent_finished" and item.get("background") is True for item in progress)


@pytest.mark.asyncio
async def test_send_message_timeout_returns_status_snapshot(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    supervisor = AgentWorkerSupervisor(session)

    started = await registry.run_validated(
        "Agent",
        {"task": "inspect slowly", "background": True},
        ToolExecutionContext(session=session, provider=HangingProvider([]), model="fake-model", agent_supervisor=supervisor),
    )
    agent_id = started.metadata["agent_id"]

    status = await registry.run_validated(
        "SendMessage",
        {"agent_id": agent_id, "wait": True, "timeout_seconds": 1},
        ToolExecutionContext(session=session, agent_supervisor=supervisor),
    )

    assert status.status == ToolStatus.OK
    assert status.metadata["status"] == "running"
    assert "running" in status.content
    await supervisor.stop_all()


@pytest.mark.asyncio
async def test_send_message_new_message_is_reserved(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    session.upsert_agent_record({"agent_id": "agent-1", "agent_name": "explore", "task": "inspect", "status": "running"})

    result = await registry.run_validated(
        "SendMessage",
        {"agent_id": "agent-1", "message": "continue"},
        ToolExecutionContext(session=session),
    )

    assert result.status == ToolStatus.ERROR
    assert result.metadata["error_type"] == "agent_resume_not_implemented"


@pytest.mark.asyncio
async def test_agent_blocks_disallowed_write_tool_without_parent_approval(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    provider = FakeProvider([FakeTurn(tool_calls=[ToolCall("write-1", "write_file", {"path": "x.py", "content": "x"})])])

    result = await registry.run_validated(
        "Agent",
        {"task": "try writing", "agent": "explore"},
        ToolExecutionContext(provider=provider, model="fake-model", run_config=AgentRunConfig()),
    )

    assert result.status == ToolStatus.OK
    assert result.metadata["status"] == "blocked"
    assert "cannot use tool: write_file" in result.content


@pytest.mark.asyncio
async def test_removed_spawn_tools_are_not_registered(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)

    spawn = await registry.run_validated("spawn_subagent", {"task": "inspect"})
    parallel = await registry.run_validated("spawn_parallel_subagents", {"task_ids": []})

    assert spawn.status == ToolStatus.ERROR
    assert parallel.status == ToolStatus.ERROR
