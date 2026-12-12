from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from agentlab.core.models import AgentRunConfig, ApprovalDecision
from agentlab.core.models import SandboxReviewDecision
from agentlab.core.subagent import AgentWorkerSupervisor
from agentlab.mcp import McpToolInfo
from agentlab.providers import ProviderResponse, ToolCall
from agentlab.session_runtime import SessionRuntime
from agentlab.tools import ToolStatus, create_default_registry
from agentlab.tools.base import ToolExecutionContext
from tests.conftest import FakeMcpManager, FakeProvider, FakeTurn
from tests.conftest import init_git_repo


class HangingProvider(FakeProvider):
    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], model: str) -> ProviderResponse:
        self.requests.append({"messages": messages, "tools": tools, "model": model})
        await asyncio.sleep(60)
        return ProviderResponse("late", [])


def research_manager() -> FakeMcpManager:
    return FakeMcpManager(
        [
            McpToolInfo(
                server="tavily",
                name="tavily_search",
                direct_name="mcp__tavily__tavily_search",
                description="search",
                input_schema={"type": "object", "properties": {"query": {}}},
                read_only=True,
                plan_safe=True,
            )
        ]
    )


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
    assert result.metadata["result_ref"].startswith("artifacts/")


@pytest.mark.asyncio
async def test_agent_prompt_identifies_current_worker_and_omits_own_transcript(tmp_path: Path) -> None:
    session = SessionRuntime(tmp_path)
    provider = FakeProvider([FakeTurn(content='{"status":"ok","headline":"done"}')])
    result = await create_default_registry(tmp_path).run_validated(
        "Agent",
        {"task": "inspect workspace", "agent": "explore"},
        ToolExecutionContext(session=session, provider=provider, model="fake-model"),
    )
    agent_id = result.metadata["agent_id"]
    text = "\n".join(str(message.get("content", "")) for message in provider.requests[0]["messages"])

    assert result.metadata["status"] == "ok"
    assert f"Current subagent: {agent_id}" in text
    assert f"subagents/{agent_id}.jsonl" not in text
    assert f"[running] {agent_id}" not in text
    session.close()


@pytest.mark.asyncio
async def test_agent_background_and_send_message_join(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    session = SessionRuntime(tmp_path)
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
            mcp_manager=research_manager(),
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
    result_digest = session.get_agent(agent_id).result_ref.split("/", 1)[1]
    assert session.artifacts.path_for(result_digest).exists()
    assert "done" in joined.content
    assert any(item.get("event") == "agent_finished" and item.get("background") is True for item in progress)


@pytest.mark.asyncio
async def test_interactive_agent_defaults_to_foreground(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    session = SessionRuntime(tmp_path)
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
    assert started.metadata["background"] is False
    record = session.get_agent(started.metadata["agent_id"])
    assert record.status.value == "completed"
    assert record.parent_tool_call_id == "parent-agent-call"


@pytest.mark.asyncio
async def test_terminal_worker_followup_reuses_child_transcript(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    session = SessionRuntime(tmp_path)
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
    transcript = (session.session_dir / "subagents" / f"{agent_id}.jsonl").read_text(encoding="utf-8")
    assert "Recheck the conclusion" in transcript


@pytest.mark.asyncio
async def test_child_tool_error_is_recoverable_instead_of_immediate_block(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("missing", "read_file", {"file_path": "missing.md"})]),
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
async def test_open_questions_complete_the_worker_without_marking_it_blocked(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    session = SessionRuntime(tmp_path)
    result = await registry.run_validated(
        "Agent",
        {"task": "inspect workspace", "agent": "explore", "background": False},
        ToolExecutionContext(
            session=session,
            provider=FakeProvider([FakeTurn(content='{"status":"ok","headline":"done","open_questions":["optional follow-up"]}')]),
            model="fake-model",
        ),
    )

    assert result.metadata["status"] == "ok"
    record = session.get_agent(result.metadata["agent_id"])
    assert record is not None and record.status.value == "completed"


@pytest.mark.asyncio
async def test_default_subagent_budget_does_not_stop_after_twelve_turns(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("hello", encoding="utf-8")
    turns = [FakeTurn(tool_calls=[ToolCall(f"read-{index}", "read_file", {"file_path": "README.md"})]) for index in range(13)]
    provider = FakeProvider([*turns, FakeTurn(content='{"status":"ok","headline":"completed after many turns"}')])
    registry = create_default_registry(tmp_path)

    result = await registry.run_validated(
        "Agent",
        {"task": "inspect workspace", "agent": "explore", "background": False},
        ToolExecutionContext(provider=provider, model="fake-model"),
    )

    assert result.metadata["status"] == "ok"
    assert len(provider.requests) == 14


@pytest.mark.asyncio
async def test_explicit_budget_reserves_a_final_tool_free_partial_handoff(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("hello", encoding="utf-8")
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("read", "read_file", {"file_path": "README.md"})]),
            FakeTurn(content='{"status":"ok","headline":"evidence collected"}'),
        ]
    )
    registry = create_default_registry(tmp_path)

    result = await registry.run_validated(
        "Agent",
        {"task": "inspect workspace", "agent": "explore", "background": False, "maxTurns": 2},
        ToolExecutionContext(provider=provider, model="fake-model"),
    )

    assert result.metadata["status"] == "partial"
    assert result.metadata["termination_reason"] == "max_turns"
    assert provider.requests[-1]["tools"] == []


@pytest.mark.asyncio
async def test_explicit_tool_budget_reserves_a_final_tool_free_partial_handoff(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("hello", encoding="utf-8")
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("read", "read_file", {"file_path": "README.md"})]),
            FakeTurn(content='{"status":"ok","headline":"collected one source"}'),
        ]
    )
    registry = create_default_registry(tmp_path)

    result = await registry.run_validated(
        "Agent",
        {"task": "inspect workspace", "agent": "explore", "background": False, "maxToolSteps": 1},
        ToolExecutionContext(provider=provider, model="fake-model"),
    )

    assert result.metadata["status"] == "partial"
    assert result.metadata["termination_reason"] == "max_tool_steps"
    assert provider.requests[-1]["tools"] == []


@pytest.mark.asyncio
async def test_repeated_tool_failure_forces_a_tool_free_partial_handoff(tmp_path: Path) -> None:
    missing = ToolCall("missing", "read_file", {"file_path": "does-not-exist.md"})
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[missing]),
            FakeTurn(tool_calls=[missing]),
            FakeTurn(tool_calls=[missing]),
            FakeTurn(content='{"status":"partial","headline":"The requested file is unavailable."}'),
        ]
    )
    registry = create_default_registry(tmp_path)

    result = await registry.run_validated(
        "Agent",
        {"task": "inspect a missing file", "agent": "explore", "background": False},
        ToolExecutionContext(provider=provider, model="fake-model"),
    )

    assert result.metadata["status"] == "partial"
    assert result.metadata["termination_reason"] == "no_progress"
    assert provider.requests[-1]["tools"] == []


@pytest.mark.asyncio
async def test_paused_background_worker_resumes_from_the_retained_transcript(tmp_path: Path) -> None:
    class PauseThenCompleteProvider(FakeProvider):
        def __init__(self) -> None:
            super().__init__([])
            self.resume = False

        async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], model: str) -> ProviderResponse:
            self.requests.append({"messages": messages, "tools": tools, "model": model})
            if not self.resume:
                await asyncio.sleep(60)
            return ProviderResponse('{"status":"ok","headline":"resumed successfully"}', [])

    registry = create_default_registry(tmp_path)
    session = SessionRuntime(tmp_path)
    supervisor = AgentWorkerSupervisor(session)
    provider = PauseThenCompleteProvider()
    events: list[str] = []

    async def capture(payload: dict) -> None:
        events.append(str(payload.get("event") or ""))

    started = await registry.run_validated(
        "Agent",
        {"task": "inspect slowly", "agent": "explore", "background": True},
        ToolExecutionContext(
            session=session,
            provider=provider,
            model="fake-model",
            emit_progress=capture,
            agent_supervisor=supervisor,
        ),
    )
    agent_id = started.metadata["agent_id"]
    await asyncio.sleep(0)

    await supervisor.pause_all()
    paused = session.get_agent(agent_id)
    assert paused is not None and paused.status.value == "paused"
    assert "agent_paused" in events

    provider.resume = True
    resumed = await registry.run_validated(
        "SendMessage",
        {"agent_id": agent_id, "message": "Continue and return the handoff", "wait": True, "timeout_seconds": 2},
        ToolExecutionContext(session=session, agent_supervisor=supervisor),
    )

    assert resumed.status == ToolStatus.OK
    assert "resumed successfully" in resumed.content
    assert session.get_agent(agent_id).status.value == "completed"
    transcript = (session.session_dir / "subagents" / f"{agent_id}.jsonl").read_text(encoding="utf-8")
    assert "Continue and return the handoff" in transcript


@pytest.mark.asyncio
async def test_research_returns_partial_handoff_when_all_available_search_providers_fail(tmp_path: Path) -> None:
    manager = research_manager()
    manager.call_result = {"structuredContent": {"error": "usage limit", "status": 429}, "isError": False}
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("search", "web_search", {"query": "current behavior"})]),
            FakeTurn(content='{"status":"partial","headline":"Search provider failed; no source could be verified."}'),
            FakeTurn(content='{"status":"partial","headline":"No source could be verified; configure or retry search."}'),
        ]
    )
    registry = create_default_registry(tmp_path, mcp_manager=manager)

    result = await registry.run_validated(
        "Agent",
        {"task": "research current behavior", "agent": "research", "background": False},
        ToolExecutionContext(provider=provider, model="fake-model", mcp_manager=manager),
    )

    handoff = result.metadata["result"]
    assert result.status == ToolStatus.OK
    assert result.metadata["status"] == "partial"
    assert handoff["failed_sources"] == ["tavily"]
    assert handoff["provider_attempts"][0]["error_type"] == "web_provider_quota"
    assert any("source=tavily; category=web_provider_quota" in risk for risk in handoff["risks"])


@pytest.mark.asyncio
async def test_background_permission_waits_and_denial_returns_to_child_model(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    session = SessionRuntime(tmp_path)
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
            mcp_manager=research_manager(),
        ),
    )
    await supervisor.join(started.metadata["agent_id"])
    assert "agent_permission_requested" in events
    assert "agent_permission_resolved" in events
    assert session.get_agent(started.metadata["agent_id"]).status.value == "completed"


@pytest.mark.asyncio
async def test_send_message_timeout_returns_status_snapshot(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    session = SessionRuntime(tmp_path)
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
    session = SessionRuntime(tmp_path)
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
    session = SessionRuntime(tmp_path)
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
    transcript = (session.session_dir / "subagents" / f"{agent_id}.jsonl").read_text(encoding="utf-8")
    assert "Prioritize README.md" in transcript
    assert any(item.get("event") == "agent_user_message" for item in progress)
    await supervisor.stop_all()


@pytest.mark.asyncio
async def test_agent_blocks_disallowed_write_tool_without_parent_approval(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    provider = FakeProvider([FakeTurn(tool_calls=[ToolCall("write-1", "write_file", {"file_path": "x.py", "content": "x"})])])

    result = await registry.run_validated(
        "Agent",
        {"task": "try writing", "agent": "explore"},
        ToolExecutionContext(provider=provider, model="fake-model", run_config=AgentRunConfig()),
    )

    assert result.status == ToolStatus.OK
    assert result.metadata["status"] == "blocked"
    assert "cannot use tool: write_file" in result.content


@pytest.mark.asyncio
async def test_general_purpose_inherits_parent_visible_tool_pool(tmp_path: Path) -> None:
    manager = research_manager()
    provider = FakeProvider([FakeTurn(content='{"status":"ok","headline":"Tool pool inspected"}')])
    registry = create_default_registry(tmp_path, mcp_manager=manager)

    result = await registry.run_validated(
        "Agent",
        {"task": "inspect and improve the project", "agent": "general-purpose", "background": False},
        ToolExecutionContext(
            provider=provider,
            model="fake-model",
            mcp_manager=manager,
            permission_mode="auto",
        ),
    )

    exposed = {schema["function"]["name"] for schema in provider.requests[0]["tools"]}
    assert result.status == ToolStatus.OK
    assert {"web_search", "web_fetch", "Write", "Bash"} <= exposed


@pytest.mark.asyncio
async def test_write_subagent_returns_worktree_candidate_without_applying_workspace(tmp_path: Path) -> None:
    init_git_repo(tmp_path)
    registry = create_default_registry(tmp_path)
    session = SessionRuntime(tmp_path)
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("write-1", "write_file", {"file_path": "child.py", "content": "x = 1\n"})]),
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
    assert candidate_ref.startswith("artifacts/")
    assert session.artifacts.path_for(candidate_ref.split("/", 1)[1]).exists()
    candidate = json.loads(session.artifacts.path_for(candidate_ref.split("/", 1)[1]).read_text(encoding="utf-8"))
    assert Path(candidate["sandbox_path"]).is_relative_to(session.session_dir)
    assert candidate["baseline_versions"]["child.py"]["exists"] is False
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
async def test_canonical_absolute_paths_read_and_write_isolated_child_worktree(tmp_path: Path) -> None:
    (tmp_path / "child.py").write_text("old\n")
    init_git_repo(tmp_path)
    registry = create_default_registry(tmp_path)
    session = SessionRuntime(tmp_path)
    provider = FakeProvider([
        FakeTurn(tool_calls=[ToolCall("read", "Read", {"file_path": str(tmp_path / "child.py")})]),
        FakeTurn(tool_calls=[ToolCall("write", "Write", {"file_path": str(tmp_path / "child.py"), "content": "new\n"})]),
        FakeTurn(content='{"status":"ok","headline":"ready"}'),
    ])
    try:
        result = await registry.run_validated(
            "Agent", {"prompt": "update child.py", "subagent_type": "general-purpose"},
            ToolExecutionContext(session=session, provider=provider, model="fake", run_config=AgentRunConfig(), permission_mode="default"),
        )
        assert result.status == ToolStatus.OK
        record = session.get_agent(result.metadata["agent_id"])
        assert record is not None and record.task_output_ref
        assert (tmp_path / "child.py").read_text() == "old\n"
        assert (Path(record.worktree_path) / "child.py").read_text() == "new\n"
        async def approve_candidate(_: dict) -> SandboxReviewDecision:
            return SandboxReviewDecision(approved=True)

        applied = await registry.run_validated(
            "apply_agent_candidate", {"agent_id": record.agent_id},
            ToolExecutionContext(session=session, run_config=AgentRunConfig(), permission_mode="auto", review_sandbox=approve_candidate),
        )
        assert applied.status == ToolStatus.OK
        assert (tmp_path / "child.py").read_text() == "new\n"
        assert applied.metadata["transaction_id"]
    finally:
        session.close()


@pytest.mark.asyncio
async def test_removed_spawn_tools_are_not_registered(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)

    spawn = await registry.run_validated("spawn_subagent", {"task": "inspect"})
    parallel = await registry.run_validated("spawn_parallel_subagents", {"task_ids": []})

    assert spawn.status == ToolStatus.ERROR
    assert parallel.status == ToolStatus.ERROR
