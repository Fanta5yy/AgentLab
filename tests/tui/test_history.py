from __future__ import annotations

from pathlib import Path

import pytest

from agentlab.core.models import UsageInfo
from agentlab.runtime import AgentLabRuntime
from agentlab.tui.history import project_history
from agentlab.tui.state import TranscriptKind
from tests.conftest import FakeProvider, FakeTurn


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

    detail = project_history(runtime.load_subagent_detail(record.agent_id))

    assert detail is not None
    kinds = [detail.transcript.entries[item].kind for item in detail.transcript.order]
    assert TranscriptKind.USER in kinds
    assert TranscriptKind.ASSISTANT in kinds
    assert detail.agent.transcript_ref == f"subagents/{record.agent_id}.jsonl"
    assert detail.result.get("headline") or detail.result.get("status")
    assert detail.agent.tokens == 150
    assert detail.result["usage"]["input_tokens"] == 120
    assert "duration_ms" in detail.result
    await runtime.close()


def test_runtime_reports_malformed_subagent_transcript(tmp_path: Path) -> None:
    runtime = AgentLabRuntime(cwd=tmp_path, provider=FakeProvider([]))
    agent_id = "agent-broken"
    reference = f"subagents/{agent_id}.jsonl"
    runtime.store.upsert_agent_record(
        {"agent_id": agent_id, "agent_name": "explore", "task": "inspect", "transcript_ref": reference}
    )
    transcript = runtime.store.session_dir / reference
    transcript.parent.mkdir(parents=True, exist_ok=True)
    transcript.write_text("not-json\n", encoding="utf-8")

    detail = project_history(runtime.load_subagent_detail(agent_id))

    assert detail is not None
    assert "could not be fully read" in detail.error
