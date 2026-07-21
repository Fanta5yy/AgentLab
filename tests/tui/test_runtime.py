from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentlab.core.models import AgentRunConfig, AgentRunRecord, ApprovalDecision, UsageInfo
from agentlab.permissions import PermissionMode
from agentlab.session import SessionStore
from agentlab.tui.runtime import AgentLabRuntime, LegacySessionError
from agentlab.tui.state import TranscriptKind
from tests.conftest import FakeProvider, FakeTurn, init_git_repo


def test_runtime_rejects_legacy_resume_with_transcript_path(tmp_path: Path) -> None:
    session_dir = tmp_path / ".agentlab" / "sessions" / "legacy"
    session_dir.mkdir(parents=True)
    transcript = session_dir / "transcript.jsonl"
    transcript.write_text(json.dumps({"type": "message", "payload": {}, "created_at": ""}) + "\n", encoding="utf-8")

    with pytest.raises(LegacySessionError) as raised:
        AgentLabRuntime(cwd=tmp_path, provider=FakeProvider([]), resume_session="legacy")

    assert str(transcript) in str(raised.value)


def test_runtime_rejects_current_schema_session_with_legacy_join_group(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    store.upsert_agent_record(AgentRunRecord(agent_id="agent-1", agent_name="explore", task="legacy", join_group_id="group-1"))

    with pytest.raises(LegacySessionError):
        AgentLabRuntime(cwd=tmp_path, provider=FakeProvider([]), resume_session=store.session_id)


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
async def test_runtime_background_notification_uses_synthetic_system_message(tmp_path: Path) -> None:
    events: list[tuple[str, dict]] = []

    async def emit(event: str, payload: dict) -> None:
        events.append((event, payload))

    runtime = AgentLabRuntime(
        cwd=tmp_path,
        provider=FakeProvider([FakeTurn(content="Background result processed.")]),
        event_sink=emit,
    )

    result = await runtime.run_background_notification(
        {"source": "background_agent_notification", "workers": [{"agent_id": "agent-1", "status": "completed"}]}
    )

    assert result.final_text == "Background result processed."
    assert any(event == "run_started" and payload.get("internal_notification") for event, payload in events)
    assert not [message for message in runtime.store.messages() if message.get("role") == "user"]
    assert any(message.get("metadata", {}).get("source") == "background_agent_notification" for message in runtime.store.messages())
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


@pytest.mark.asyncio
async def test_runtime_projects_structured_subagent_detail(tmp_path: Path) -> None:
    runtime = AgentLabRuntime(
        cwd=tmp_path,
        provider=FakeProvider(
            [FakeTurn(content="Inspected the workspace.", usage=UsageInfo(input_tokens=120, output_tokens=30))]
        ),
    )
    record = await runtime.start_subagent("explore", "Inspect the workspace")
    result = await runtime.ensure_agent().agent_supervisor.join(record.agent_id)
    assert result is not None

    detail = runtime.load_subagent_detail(record.agent_id)

    assert detail is not None
    kinds = [detail.transcript.entries[item].kind for item in detail.transcript.order]
    assert TranscriptKind.USER in kinds
    assert TranscriptKind.ASSISTANT in kinds
    assert detail.agent.transcript_ref.endswith("transcript.jsonl")
    assert detail.result.get("headline") or detail.result.get("status")
    assert detail.agent.tokens == 150
    assert detail.result["usage"]["input_tokens"] == 120
    assert "duration_ms" in detail.result
    await runtime.close()


def test_runtime_reports_malformed_subagent_transcript(tmp_path: Path) -> None:
    runtime = AgentLabRuntime(cwd=tmp_path, provider=FakeProvider([]))
    agent_id = "agent-broken"
    reference = f"agents/{agent_id}/transcript.jsonl"
    runtime.store.upsert_agent_record(
        {"agent_id": agent_id, "agent_name": "explore", "task": "inspect", "transcript_ref": reference}
    )
    transcript = runtime.store.session_dir / reference
    transcript.parent.mkdir(parents=True, exist_ok=True)
    transcript.write_text("not-json\n", encoding="utf-8")

    detail = runtime.load_subagent_detail(agent_id)

    assert detail is not None
    assert "could not be fully read" in detail.error
