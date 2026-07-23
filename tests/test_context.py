from __future__ import annotations

from pathlib import Path

from agentlab.core.context import ContextManager
from agentlab.core.models import AgentRunRecord, AgentWorkerStatus
from agentlab.core.models import AgentRunConfig
from agentlab.session_runtime import SessionRuntime


def message_contents(messages: list[dict]) -> str:
    return "\n\n".join(str(message.get("content", "")) for message in messages)


def test_context_injects_builtin_agent_registry(tmp_path: Path) -> None:
    context = ContextManager(tmp_path, SessionRuntime(tmp_path), "system")

    text = message_contents(context.build_messages())

    assert "Available subagents:" in text
    assert "Use the Agent tool with agent=<name>" in text
    assert "synchronous by default" in text
    assert "Do not poll subagent files" in text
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
    context = ContextManager(tmp_path, SessionRuntime(tmp_path), "system")

    text = message_contents(context.build_messages())

    assert "- reviewer [project, plan, readonly]: Review Python changes tools=read_file, search_text" in text
    assert "SECRET PROMPT BODY SHOULD NOT APPEAR" not in text


def test_context_injects_agent_config_warnings(tmp_path: Path) -> None:
    agents = tmp_path / ".agentlab" / "agents"
    agents.mkdir(parents=True)
    (agents / "broken.md").write_text("not frontmatter", encoding="utf-8")
    context = ContextManager(tmp_path, SessionRuntime(tmp_path), "system")

    text = message_contents(context.build_messages())

    assert "Subagent config warnings:" in text
    assert ".agentlab/agents/broken.md" in text
    assert "missing YAML frontmatter" in text


def test_context_injects_background_agent_snapshot(tmp_path: Path) -> None:
    store = SessionRuntime(tmp_path)
    store.upsert_agent_record(
        AgentRunRecord(
            agent_id="agent-1",
            agent_name="explore",
            task="inspect auth",
            status=AgentWorkerStatus.RUNNING,
            transcript_ref="subagents/agent-1.jsonl",
            result_ref="artifacts/abc123",
            last_event="reading auth.py",
        )
    )
    context = ContextManager(tmp_path, store, "system")

    text = message_contents(context.build_messages())

    assert "Background subagents:" in text
    assert "Use SendMessage(agent_id=..., wait=true)" in text
    assert "[running] agent-1 explore: inspect auth" in text
    assert "result=artifacts/abc123(pending)" in text


def test_compaction_summary_preserves_active_plan_sections(tmp_path: Path) -> None:
    store = SessionRuntime(tmp_path)
    plan = store.enter_plan_mode()
    store.plans.write(
        plan.slug,
        "## Goal\nShip feature\n## Validation\nuv run pytest -q\n## Done When\nTests pass\n## Risks / Questions\nNone",
    )
    store.review_plan(approved=True)
    store.append_message({"role": "user", "content": "Please do it"})
    context = ContextManager(tmp_path, store, "system")

    compacted = context.compact("feature")

    assert "## Active Approved Plan" in compacted.summary
    assert plan.slug in compacted.summary
    assert "uv run pytest -q" in compacted.summary
    assert "Tests pass" in compacted.summary


def test_compaction_never_splits_tool_use_from_tool_result(tmp_path: Path) -> None:
    store = SessionRuntime(tmp_path)
    store.append_message({"role": "user", "content": "old " * 200})
    store.append_message(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "old-call", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
        }
    )
    store.append_message({"role": "tool", "tool_call_id": "old-call", "name": "read_file", "content": "old result"})
    store.append_message({"role": "user", "content": "recent"})
    store.append_message(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "recent-call", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
        }
    )
    store.append_message({"role": "tool", "tool_call_id": "recent-call", "name": "read_file", "content": "recent result"})
    context = ContextManager(
        tmp_path,
        store,
        "system",
        run_config=AgentRunConfig(recent_tail_tokens=20, recent_turns_to_keep=1),
    )

    compacted = context.compact()

    retained = compacted.payload["retained_message_ids"]
    by_id = {message["id"]: message for message in store.messages()}
    retained_messages = [by_id[item] for item in retained]
    assert [message["role"] for message in retained_messages] == ["user", "assistant", "tool"]
    assert retained_messages[-1]["tool_call_id"] == "recent-call"


def test_three_consecutive_compactions_resume_the_same_active_context(tmp_path: Path) -> None:
    store = SessionRuntime(tmp_path)
    store.append_message({"role": "user", "content": "turn 0 request"})
    store.append_message({"role": "assistant", "content": "turn 0 result"})
    store.append_message({"role": "user", "content": "turn 1 request"})
    store.append_message({"role": "assistant", "content": "turn 1 result"})
    context = ContextManager(
        tmp_path,
        store,
        "system",
        run_config=AgentRunConfig(recent_tail_tokens=1, recent_turns_to_keep=1),
    )

    for index in range(3):
        compacted = context.compact(f"pass {index}")
        assert compacted.payload["source_message_ids"]
        store.append_compaction(compacted.payload)
        if index < 2:
            store.append_message({"role": "user", "content": f"turn {index + 2} request"})
            store.append_message({"role": "assistant", "content": f"turn {index + 2} result"})

    expected = store.active_messages_after_compaction()
    session_id = store.session_id
    store.close()

    restored = SessionRuntime(tmp_path, session_id)

    assert len(restored.list_compactions()) == 3
    assert restored.active_messages_after_compaction() == expected
    assert restored.latest_compaction().summary
