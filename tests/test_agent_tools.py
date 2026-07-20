from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from agentlab.core.models import AgentRunConfig, ApprovalDecision
from agentlab.core.models import SandboxReviewDecision
from agentlab.core.subagent import AgentWorkerSupervisor
from agentlab.providers import ProviderResponse, ToolCall
from agentlab.session import SessionStore
from agentlab.tools import ToolStatus, create_default_registry
from agentlab.tools.base import ToolExecutionContext
from tests.conftest import FakeProvider, FakeTurn
from tests.conftest import init_git_repo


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
    assert "done" in joined.content
    assert any(item.get("event") == "agent_finished" and item.get("background") is True for item in progress)


@pytest.mark.asyncio
async def test_interactive_agent_defaults_to_background(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    supervisor = AgentWorkerSupervisor(session)
    started = await registry.run_validated(
        "Agent",
        {"task": "inspect quickly", "agent": "explore"},
        ToolExecutionContext(
            session=session,
            provider=FakeProvider([FakeTurn(content='{"status":"ok","headline":"done"}')]),
            model="fake-model",
            run_id="parent-run",
            tool_call_id="parent-agent-call",
            agent_supervisor=supervisor,
        ),
    )
    assert started.metadata["background"] is True
    await supervisor.join(started.metadata["agent_id"])
    record = session.get_agent(started.metadata["agent_id"])
    assert record.status.value == "completed"
    assert record.parent_tool_call_id == "parent-agent-call"


@pytest.mark.asyncio
async def test_terminal_worker_followup_reuses_child_transcript(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    supervisor = AgentWorkerSupervisor(session)
    provider = FakeProvider(
        [
            FakeTurn(content='{"status":"ok","headline":"first"}'),
            FakeTurn(content='{"status":"ok","headline":"follow-up"}'),
        ]
    )
    started = await registry.run_validated(
        "Agent",
        {"task": "inspect quickly", "background": True},
        ToolExecutionContext(session=session, provider=provider, model="fake-model", agent_supervisor=supervisor),
    )
    agent_id = started.metadata["agent_id"]
    await supervisor.join(agent_id)
    continued = await registry.run_validated(
        "SendMessage",
        {"agent_id": agent_id, "message": "Recheck the conclusion", "wait": True},
        ToolExecutionContext(session=session, agent_supervisor=supervisor),
    )
    assert continued.status == ToolStatus.OK
    assert "follow-up" in continued.content
    transcript = (session.agents_dir / agent_id / "transcript.jsonl").read_text(encoding="utf-8")
    assert "Recheck the conclusion" in transcript


@pytest.mark.asyncio
async def test_child_tool_error_is_recoverable_instead_of_immediate_block(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("missing", "read_file", {"path": "missing.md"})]),
            FakeTurn(content='{"status":"ok","headline":"Used available evidence"}'),
        ]
    )
    result = await registry.run_validated(
        "Agent",
        {"task": "inspect workspace", "agent": "explore", "background": False},
        ToolExecutionContext(provider=provider, model="fake-model"),
    )
    assert result.status == ToolStatus.OK
    assert result.metadata["status"] == "ok"
    assert len(provider.requests) >= 2


@pytest.mark.asyncio
async def test_background_permission_waits_and_denial_returns_to_child_model(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    supervisor = AgentWorkerSupervisor(session)
    events: list[str] = []

    async def capture(payload: dict) -> None:
        events.append(str(payload.get("event") or ""))

    async def deny(_: ToolCall, __: object) -> ApprovalDecision:
        return ApprovalDecision.deny()

    started = await registry.run_validated(
        "Agent",
        {"task": "research one source", "agent": "research", "background": True},
        ToolExecutionContext(
            session=session,
            provider=FakeProvider(
                [
                    FakeTurn(tool_calls=[ToolCall("fetch", "web_fetch", {"url": "https://unknown.example/page"})]),
                    FakeTurn(content='{"status":"partial","headline":"Used search evidence"}'),
                ]
            ),
            model="fake-model",
            approve=deny,
            emit_progress=capture,
            agent_supervisor=supervisor,
        ),
    )
    await supervisor.join(started.metadata["agent_id"])
    assert "agent_permission_requested" in events
    assert "agent_permission_resolved" in events
    assert session.get_agent(started.metadata["agent_id"]).status.value == "completed"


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
async def test_send_message_rejects_message_for_unmanaged_terminal_record(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    session.upsert_agent_record({"agent_id": "agent-1", "agent_name": "explore", "task": "inspect", "status": "running"})

    result = await registry.run_validated(
        "SendMessage",
        {"agent_id": "agent-1", "message": "continue"},
        ToolExecutionContext(session=session),
    )

    assert result.status == ToolStatus.ERROR
    assert result.metadata["error_type"] == "agent_not_running"


@pytest.mark.asyncio
async def test_send_message_delivers_direction_to_running_background_agent(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    supervisor = AgentWorkerSupervisor(session)
    progress: list[dict] = []

    async def capture(payload: dict) -> None:
        progress.append(payload)

    started = await registry.run_validated(
        "Agent",
        {"task": "inspect slowly", "background": True},
        ToolExecutionContext(
            session=session,
            provider=HangingProvider([]),
            model="fake-model",
            emit_progress=capture,
            agent_supervisor=supervisor,
        ),
    )
    agent_id = started.metadata["agent_id"]
    await asyncio.sleep(0)

    delivered = await registry.run_validated(
        "SendMessage",
        {"agent_id": agent_id, "message": "Prioritize README.md", "wait": False},
        ToolExecutionContext(session=session, agent_supervisor=supervisor),
    )

    assert delivered.status == ToolStatus.OK
    transcript = (session.agents_dir / agent_id / "transcript.jsonl").read_text(encoding="utf-8")
    assert "Prioritize README.md" in transcript
    assert any(item.get("event") == "agent_user_message" for item in progress)
    await supervisor.stop_all()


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
async def test_write_subagent_returns_worktree_candidate_without_applying_workspace(tmp_path: Path) -> None:
    init_git_repo(tmp_path)
    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("write-1", "write_file", {"path": "child.py", "content": "x = 1\n"})]),
            FakeTurn(content='{"status":"ok","headline":"candidate ready"}'),
        ]
    )

    result = await registry.run_validated(
        "Agent",
        {"task": "implement a small child change", "agent": "general-purpose"},
        ToolExecutionContext(session=session, provider=provider, model="fake-model", run_config=AgentRunConfig(), permission_mode="auto"),
    )

    assert result.status == ToolStatus.OK
    candidate_ref = result.metadata["sandbox_candidate_ref"]
    assert candidate_ref.endswith("sandbox-candidate.json")
    assert (session.session_dir / candidate_ref).exists()
    assert not (tmp_path / "child.py").exists()

    async def approve_candidate(_: dict) -> SandboxReviewDecision:
        return SandboxReviewDecision(approved=True)

    applied = await registry.run_validated(
        "apply_agent_candidate",
        {"agent_id": result.metadata["agent_id"]},
        ToolExecutionContext(session=session, run_config=AgentRunConfig(), permission_mode="default", review_sandbox=approve_candidate),
    )

    assert applied.status == ToolStatus.OK
    assert (tmp_path / "child.py").read_text(encoding="utf-8") == "x = 1\n"


@pytest.mark.asyncio
async def test_removed_spawn_tools_are_not_registered(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)

    spawn = await registry.run_validated("spawn_subagent", {"task": "inspect"})
    parallel = await registry.run_validated("spawn_parallel_subagents", {"task_ids": []})

    assert spawn.status == ToolStatus.ERROR
    assert parallel.status == ToolStatus.ERROR
