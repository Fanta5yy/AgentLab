from __future__ import annotations

from pathlib import Path

import pytest

from agentlab.core.context import ContextManager
from agentlab.core.models import AgentRunRecord, AgentWorkerStatus
from agentlab.core.models import AgentRunConfig
from agentlab.core.prompting import MAX_PROJECT_INSTRUCTION_BYTES, PROMPT_SCHEMA_VERSION
from agentlab.session_runtime import SessionRuntime


def message_contents(messages: list[dict]) -> str:
    return "\n\n".join(str(message.get("content", "")) for message in messages)


def test_context_injects_builtin_agent_registry(tmp_path: Path) -> None:
    context = ContextManager(tmp_path, SessionRuntime(tmp_path))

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
    context = ContextManager(tmp_path, SessionRuntime(tmp_path))

    text = message_contents(context.build_messages())

    assert "- reviewer [project, plan, readonly]: Review Python changes tools=read_file, search_text" in text
    assert "SECRET PROMPT BODY SHOULD NOT APPEAR" not in text


def test_context_injects_agent_config_warnings(tmp_path: Path) -> None:
    agents = tmp_path / ".agentlab" / "agents"
    agents.mkdir(parents=True)
    (agents / "broken.md").write_text("not frontmatter", encoding="utf-8")
    context = ContextManager(tmp_path, SessionRuntime(tmp_path))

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
    context = ContextManager(tmp_path, store)

    text = message_contents(context.build_messages())

    assert "Background subagents:" in text
    assert "Use SendMessage(agent_id=..., wait=true)" in text
    assert "[running] agent-1 explore: inspect auth" in text
    assert "result=artifacts/abc123(pending)" in text


@pytest.mark.parametrize("with_sibling", [False, True])
def test_child_context_identifies_itself_without_listing_its_own_transcript(tmp_path: Path, with_sibling: bool) -> None:
    store = SessionRuntime(tmp_path)
    for agent_id in (["self", "sibling"] if with_sibling else ["self"]):
        store.upsert_agent_record(
            AgentRunRecord(
                agent_id=agent_id,
                agent_name="explore",
                task="inspect workspace",
                status=AgentWorkerStatus.RUNNING,
                transcript_ref=f"subagents/{agent_id}.jsonl",
            )
        )
    child = store.agent_store("self")
    context = ContextManager(tmp_path, child, agent_id="self")

    text = message_contents(context.build_messages())

    assert "Current subagent: self" in text
    assert "subagents/self.jsonl" not in text
    assert "[running] self explore" not in text
    if with_sibling:
        assert "[running] sibling explore" in text
        assert "transcript=subagents/sibling.jsonl" in text
        assert "Subagent quota: 2/" in text  # The current worker still uses quota.
    else:
        assert "Background subagents:" not in text
    child.close()
    store.close()


def test_compaction_summary_preserves_active_plan_sections(tmp_path: Path) -> None:
    store = SessionRuntime(tmp_path)
    plan = store.enter_plan_mode()
    store.plans.write(
        plan.slug,
        "## Goal\nShip feature\n## Validation\nuv run pytest -q\n## Done When\nTests pass\n## Risks / Questions\nNone",
    )
    store.review_plan(approved=True)
    store.append_message({"role": "user", "content": "Please do it"})
    context = ContextManager(tmp_path, store)

    compacted = context.compact(
        "feature",
        summary_override=(
            "## Primary Request and Intent\n- Ship feature.\n"
            f"## Active Approved Plan\n- {plan.slug}: uv run pytest -q; Tests pass.\n"
            "## Tests and Verification\n- uv run pytest -q; Tests pass."
        ),
    )

    assert "## Active Approved Plan" in compacted.summary
    assert plan.slug in compacted.summary
    assert "uv run pytest -q" in compacted.summary
    assert "Tests pass" in compacted.summary


def test_partial_compaction_keeps_complete_tool_rounds_together(tmp_path: Path) -> None:
    store = SessionRuntime(tmp_path)
    old_user = store.append_message({"role": "user", "content": "old " * 200})
    store.append_message(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "old-call", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
        }
    )
    store.append_message({"role": "tool", "tool_call_id": "old-call", "name": "read_file", "content": "old result"})
    recent_user = store.append_message({"role": "user", "content": "recent"})
    store.append_message(
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "recent-call", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
        }
    )
    store.append_message({"role": "tool", "tool_call_id": "recent-call", "name": "read_file", "content": "recent result"})
    context = ContextManager(tmp_path, store)

    compacted = context.compact(
        direction="up_to",
        pivot_message_id=old_user.payload["id"],
        summary_override="## Primary Request and Intent\n- Preserve complete tool call/result pairs.",
    )

    assert compacted.payload["direction"] == "up_to"
    assert compacted.payload["source_message_ids"] == [
        old_user.payload["id"],
        *[message["id"] for message in store.messages()[1:3]],
    ]
    assert compacted.payload["preserved_suffix_message_ids"] == [
        recent_user.payload["id"],
        *[message["id"] for message in store.messages()[4:6]],
    ]


def test_context_projects_legacy_direct_shell_result_without_orphan_tool_message(tmp_path: Path) -> None:
    store = SessionRuntime(tmp_path)
    store.append_message({"role": "user", "content": "!ls -la", "metadata": {"source": "shell"}})
    store.append_message(
        {
            "role": "tool",
            "tool_call_id": "shell-call-legacy",
            "name": "Bash",
            "content": "STDOUT:\nREADME.md",
        }
    )

    messages = ContextManager(tmp_path, store).build_messages()
    repaired = [
        message
        for message in messages
        if message.get("metadata", {}).get("source") == "legacy_direct_shell_result"
    ]

    assert len(repaired) == 1
    assert repaired[0]["role"] == "assistant"
    assert "STDOUT:\nREADME.md" in repaired[0]["content"]
    assert not [message for message in messages if message.get("role") == "tool" and message.get("tool_call_id") == "shell-call-legacy"]


def test_three_consecutive_compactions_resume_the_same_active_context(tmp_path: Path) -> None:
    store = SessionRuntime(tmp_path)
    store.append_message({"role": "user", "content": "turn 0 request"})
    store.append_message({"role": "assistant", "content": "turn 0 result"})
    store.append_message({"role": "user", "content": "turn 1 request"})
    store.append_message({"role": "assistant", "content": "turn 1 result"})
    context = ContextManager(tmp_path, store)

    for index in range(3):
        compacted = context.compact(
            f"pass {index}",
            summary_override=f"## Primary Request and Intent\n- Model handoff pass {index}.",
        )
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


def test_prompt_sections_are_deterministic_and_ordered(tmp_path: Path) -> None:
    context = ContextManager(tmp_path, SessionRuntime(tmp_path))

    first = context.build_messages()
    first_diagnostics = context.prompt_diagnostics()
    second = context.build_messages()
    second_diagnostics = context.prompt_diagnostics()

    assert first == second
    assert first_diagnostics == second_diagnostics
    assert first_diagnostics["prompt_schema_version"] == PROMPT_SCHEMA_VERSION
    assert first_diagnostics["prompt_section_ids"][:6] == [
        "identity",
        "scope_and_precedence",
        "action_safety",
        "tool_strategy",
        "verification",
        "communication",
    ]


def test_context_loads_only_workspace_root_agents_md(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_text("AGENTLAB ROOT RULE", encoding="utf-8")
    (tmp_path / "CLAUDE.md").write_text("CLAUDE RULE MUST NOT LOAD", encoding="utf-8")
    claude = tmp_path / ".claude"
    claude.mkdir()
    (claude / "settings.json").write_text('{"instruction": "SETTINGS MUST NOT LOAD"}', encoding="utf-8")

    context = ContextManager(tmp_path, SessionRuntime(tmp_path))
    text = message_contents(context.build_messages())

    assert "Project Instructions" in text
    assert "AGENTLAB ROOT RULE" in text
    assert "CLAUDE RULE MUST NOT LOAD" not in text
    assert "SETTINGS MUST NOT LOAD" not in text
    assert context.prompt_diagnostics()["prompt_section_sources"]["project_instructions"] == "workspace:AGENTS.md"


def test_context_truncates_large_agents_md_and_reports_diagnostics(tmp_path: Path) -> None:
    content = b"a" * (MAX_PROJECT_INSTRUCTION_BYTES + 128)
    (tmp_path / "AGENTS.md").write_bytes(content)
    context = ContextManager(tmp_path, SessionRuntime(tmp_path))

    text = message_contents(context.build_messages())
    diagnostics = context.prompt_diagnostics()

    assert "AGENTS.md was truncated to 64 KiB" in text
    assert diagnostics["project_instruction_bytes"] == len(content)
    assert diagnostics["project_instruction_truncated"] is True


def test_compaction_budget_includes_project_instructions(tmp_path: Path) -> None:
    (tmp_path / "AGENTS.md").write_text("large project rule " * 100, encoding="utf-8")
    context = ContextManager(
        tmp_path,
        SessionRuntime(tmp_path),
        run_config=AgentRunConfig(context_window_chars=400, compact_trigger_ratio=0.5),
    )

    assert context.needs_compaction() is True
    assert context.window_status(include_project_files=False).active_tokens == context.window_status().active_tokens


def test_compaction_requires_model_generated_summary(tmp_path: Path) -> None:
    store = SessionRuntime(tmp_path)
    store.append_message({"role": "user", "content": "Inspect the current behavior."})
    store.append_message({"role": "assistant", "content": "The behavior may be correct."})
    store.append_message({"role": "user", "content": "Continue with the current request."})
    store.append_message({"role": "assistant", "content": "Current work is still pending."})
    context = ContextManager(tmp_path, store)

    with pytest.raises(RuntimeError, match="model-generated summary"):
        context.compact("prompt contract")


def test_model_summary_payload_preserves_evidence_classes(tmp_path: Path) -> None:
    store = SessionRuntime(tmp_path)
    store.append_message({"role": "user", "content": "Inspect the current behavior."})
    store.append_message({"role": "assistant", "content": "The behavior may be correct."})
    store.append_message({"role": "user", "content": "Continue with the current request."})
    store.append_message({"role": "assistant", "content": "Current work is still pending."})
    context = ContextManager(tmp_path, store)

    compacted = context.compact(
        "prompt contract",
        summary_override=(
            "## Primary Request and Intent\n- Verified fact: inspect current behavior.\n"
            "## Progress\n- Model inference: work is pending.\n"
            "## Blockers\n- Pending verification: no test result yet."
        ),
    )

    assert "Verified fact" in compacted.summary
    assert "Model inference" in compacted.summary
    assert "Pending verification" in compacted.summary


def test_prompt_diagnostics_include_durable_plan_and_task_sources(tmp_path: Path) -> None:
    store = SessionRuntime(tmp_path)
    plan = store.enter_plan_mode()
    store.plans.write(plan.slug, "# Plan\n\nInspect only.")
    store.tasks.create(subject="Inspect durable state", active_form="Inspecting durable state")
    context = ContextManager(tmp_path, store, permission_mode="plan")

    text = message_contents(context.build_messages())
    diagnostics = context.prompt_diagnostics()

    assert "# Session State: Active Plan" in text
    assert "# Session State: Durable Tasks" in text
    assert "ExitPlanMode" in text
    assert diagnostics["prompt_section_sources"]["session_active_plan"] == "session:active_plan"
    assert diagnostics["prompt_section_sources"]["session_task_reminder"] == "session:task_reminder"
