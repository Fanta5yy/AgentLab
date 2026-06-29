from __future__ import annotations

from pathlib import Path

from agentlab.core.context import ContextManager
from agentlab.core.models import SubagentRunRecord, SubagentRunStatus
from agentlab.session import SessionStore


def message_contents(messages: list[dict]) -> str:
    return "\n\n".join(str(message.get("content", "")) for message in messages)


def test_context_injects_builtin_subagent_registry(tmp_path: Path) -> None:
    context = ContextManager(tmp_path, SessionStore(tmp_path), "system")

    text = message_contents(context.build_messages())

    assert "Available subagents:" in text
    assert "Use spawn_subagent with agent=<name>" in text
    assert "Use spawn_subagent(background=true)" in text
    assert "Do not poll subagents/ files" in text
    assert "spawn_parallel_subagents is deprecated compatibility" in text
    assert "- explore [builtin, plan]:" in text
    assert "- plan [builtin, plan]:" in text
    assert "- general-purpose [builtin, auto]:" in text


def test_context_injects_custom_subagent_without_prompt_body(tmp_path: Path) -> None:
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

    assert "- reviewer [project, plan]: Review Python changes tools=read_file, search_text" in text
    assert "SECRET PROMPT BODY SHOULD NOT APPEAR" not in text


def test_context_injects_subagent_config_warnings(tmp_path: Path) -> None:
    agents = tmp_path / ".agentlab" / "agents"
    agents.mkdir(parents=True)
    (agents / "broken.md").write_text("not frontmatter", encoding="utf-8")
    context = ContextManager(tmp_path, SessionStore(tmp_path), "system")

    text = message_contents(context.build_messages())

    assert "Subagent config warnings:" in text
    assert ".agentlab/agents/broken.md" in text
    assert "missing YAML frontmatter" in text


def test_context_injects_background_subagent_snapshot(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    store.upsert_subagent_record(
        SubagentRunRecord(
            sub_run_id="subrun-1",
            agent="explore",
            task="inspect auth",
            status=SubagentRunStatus.RUNNING,
            transcript_ref="subagents/subrun-1/transcript.jsonl",
            handoff_ref="subagents/subrun-1/handoff.json",
            last_event="reading auth.py",
        )
    )
    context = ContextManager(tmp_path, store, "system")

    text = message_contents(context.build_messages())

    assert "Background subagents:" in text
    assert "Only read a handoff file after this snapshot shows status completed/blocked/failed" in text
    assert "[running] subrun-1 explore: inspect auth" in text
    assert "handoff=subagents/subrun-1/handoff.json(pending)" in text
