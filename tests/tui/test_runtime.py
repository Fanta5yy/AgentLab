from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentlab.core.models import AgentRunConfig, ApprovalDecision
from agentlab.permissions import PermissionMode
from agentlab.tui.runtime import AgentLabRuntime, LegacySessionError
from tests.conftest import FakeProvider, FakeTurn, init_git_repo


def test_runtime_rejects_legacy_resume_with_transcript_path(tmp_path: Path) -> None:
    session_dir = tmp_path / ".agentlab" / "sessions" / "legacy"
    session_dir.mkdir(parents=True)
    transcript = session_dir / "transcript.jsonl"
    transcript.write_text(json.dumps({"type": "message", "payload": {}, "created_at": ""}) + "\n", encoding="utf-8")

    with pytest.raises(LegacySessionError) as raised:
        AgentLabRuntime(cwd=tmp_path, provider=FakeProvider([]), resume_session="legacy")

    assert str(transcript) in str(raised.value)


@pytest.mark.asyncio
async def test_runtime_runs_prompt_and_direct_shell_through_one_event_boundary(tmp_path: Path) -> None:
    init_git_repo(tmp_path)
    events: list[tuple[str, dict]] = []

    async def emit(event: str, payload: dict) -> None:
        events.append((event, payload))

    async def approve(*_: object) -> ApprovalDecision:
        return ApprovalDecision.approve()

    runtime = AgentLabRuntime(
        cwd=tmp_path,
        provider=FakeProvider([FakeTurn(content="done")]),
        permission_mode=PermissionMode.DEFAULT,
        approve_callback=approve,
        event_sink=emit,
        run_config=AgentRunConfig(shell_sandbox_backend="auto", shell_network_policy="deny"),
    )

    result = await runtime.run_prompt("inspect @README.md", "inspect expanded README")
    shell = await runtime.run_shell("printf hello")

    assert result.final_text == "done"
    assert "STDOUT:\nhello" in shell.output
    shell_events = [name for name, payload in events if payload.get("run_id", "").startswith("shell-")]
    assert shell_events.index("tool_started") < shell_events.index("tool_finished")
    await runtime.close()


@pytest.mark.asyncio
async def test_runtime_owns_background_subagent_start_and_stop(tmp_path: Path) -> None:
    events: list[str] = []

    async def emit(event: str, payload: dict) -> None:
        events.append(event)

    runtime = AgentLabRuntime(cwd=tmp_path, provider=FakeProvider([FakeTurn(content="inspected")]), event_sink=emit)
    record = await runtime.start_subagent("explore", "Inspect the workspace")

    assert runtime.store.get_agent(record.agent_id) is not None
    assert "agent_started" in events
    assert await runtime.stop_subagent(record.agent_id) in {True, False}
    await runtime.close()
