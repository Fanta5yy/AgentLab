from __future__ import annotations

from pathlib import Path

from agentlab.core.context import ContextManager
from agentlab.core.models import AgentRunRecord, AgentWorkerStatus
from agentlab.session import SessionStore


def message_contents(messages: list[dict]) -> str:
    return "\n\n".join(str(message.get("content", "")) for message in messages)


def test_context_injects_builtin_agent_registry(tmp_path: Path) -> None:
    context = ContextManager(tmp_path, SessionStore(tmp_path), "system")

    text = message_contents(context.build_messages())

    assert "Available subagents:" in text
    assert "Use the Agent tool with agent=<name>" in text
    assert "run in the background by default" in text
    assert "Do not poll agents/ files" in text
    assert "spawn_subagent and spawn_parallel_subagents are not available" in text
    assert "- explore [builtin, plan, readonly]:" in text
    assert "- plan [builtin, plan, readonly]:" in text
    assert "- general-purpose [builtin, auto, worktree reserved]:" in text


def test_context_injects_custom_agent_without_prompt_body(tmp_path: Path) -> None:
    agents = tmp_path / ".agentlab" / "agents"
    agents.mkdir(parents=True)
    (agents / "reviewer.md").write_text(
        """---
name: reviewer
description: Review Python changes
tools: [read_file, search_text]
permission_mode: plan
---
SECRET PROMPT BODY SHOULD NOT APPEAR
""",
        encoding="utf-8",
    )
    context = ContextManager(tmp_path, SessionStore(tmp_path), "system")

    text = message_contents(context.build_messages())

    assert "- reviewer [project, plan, readonly]: Review Python changes tools=read_file, search_text" in text
    assert "SECRET PROMPT BODY SHOULD NOT APPEAR" not in text


def test_context_injects_agent_config_warnings(tmp_path: Path) -> None:
    agents = tmp_path / ".agentlab" / "agents"
    agents.mkdir(parents=True)
    (agents / "broken.md").write_text("not frontmatter", encoding="utf-8")
    context = ContextManager(tmp_path, SessionStore(tmp_path), "system")

    text = message_contents(context.build_messages())

    assert "Subagent config warnings:" in text
    assert ".agentlab/agents/broken.md" in text
    assert "missing YAML frontmatter" in text


def test_context_injects_background_agent_snapshot(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    store.upsert_agent_record(
        AgentRunRecord(
            agent_id="agent-1",
            agent_name="explore",
            task="inspect auth",
            status=AgentWorkerStatus.RUNNING,
            transcript_ref="agents/agent-1/transcript.jsonl",
            result_ref="agents/agent-1/result.json",
            last_event="reading auth.py",
        )
    )
    context = ContextManager(tmp_path, store, "system")

    text = message_contents(context.build_messages())

    assert "Background subagents:" in text
    assert "Use SendMessage(agent_id=..., wait=true)" in text
    assert "[running] agent-1 explore: inspect auth" in text
    assert "result=agents/agent-1/result.json(pending)" in text


def test_compaction_summary_preserves_active_plan_sections(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    store.append_plan_event(
        {
            "plan_id": "plan-1",
            "run_id": "run-1",
            "prompt": "plan",
            "title": "Long task",
            "markdown": "## Goal\nShip feature\n## Validation\nuv run pytest -q\n## Done When\nTests pass\n## Risks / Questions\nNone",
            "status": "approved",
        }
    )
    store.append_message({"role": "user", "content": "Please do it"})
    context = ContextManager(tmp_path, store, "system")

    compacted = context.compact("feature")

    assert "## Active Approved Plan" in compacted.summary
    assert "plan-1" in compacted.summary
    assert "uv run pytest -q" in compacted.summary
    assert "Tests pass" in compacted.summary
