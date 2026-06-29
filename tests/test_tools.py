from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from agentlab.providers import ProviderResponse
from agentlab.core.subagent import SubagentSupervisor
from agentlab.core.models import AgentRunConfig
from agentlab.session import SessionStore
from agentlab.shell_config import ShellRuleConfig
from agentlab.tools import ToolStatus, create_default_registry
from agentlab.tools.base import ToolExecutionContext
from tests.conftest import FakeMcpManager, FakeProvider, FakeTurn, init_git_repo


READ_ONLY_SCHEMA_NAMES = {
    "read_file",
    "read_tool_result",
    "list_dir",
    "search_text",
    "glob_files",
    "run_shell",
    "spawn_subagent",
    "spawn_parallel_subagents",
    "mcp_list_servers",
    "mcp_list_tools",
    "mcp_call_tool",
    "ask_user_question",
    "propose_plan",
    "task_create",
    "task_update",
    "task_replan",
    "task_list",
    "task_next",
    "task_get",
}


class HangingProvider(FakeProvider):
    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], model: str) -> ProviderResponse:
        self.requests.append({"messages": messages, "tools": tools, "model": model})
        await asyncio.sleep(60)
        return ProviderResponse("late", [])


class HangingToolProvider(FakeProvider):
    async def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]], model: str) -> ProviderResponse:
        self.requests.append({"messages": messages, "tools": tools, "model": model})
        from agentlab.providers import ToolCall

        return ProviderResponse("", [ToolCall("hang-1", "run_shell", {"command": "sleep 60", "purpose": "hang", "expected_effect": "hang"})])


class HangingMcpManager(FakeMcpManager):
    async def call_tool(self, server: str, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        self.call_tool_calls.append((server, name, dict(arguments or {})))
        await asyncio.sleep(60)
        return self.call_result


@pytest.mark.asyncio
async def test_read_and_write_file_tools(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    write = await registry.run_validated("write_file", {"path": "hello.txt", "content": "hello"})
    assert write.status == ToolStatus.OK
    read = await registry.run_validated("read_file", {"path": "hello.txt"})
    assert read.status == ToolStatus.OK
    assert read.content == "hello"


@pytest.mark.asyncio
async def test_read_tool_result_reads_session_spill_and_rejects_escape(tmp_path: Path) -> None:
    from agentlab.session import SessionStore

    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    large = "status=ok\n" + "x" * 40_000
    event = session.append_message({"role": "tool", "tool_call_id": "call/1", "name": "read_file", "content": large})
    path = event.payload["metadata"]["tool_result_path"]
    ctx = ToolExecutionContext(session=session)

    result = await registry.run_validated("read_tool_result", {"path": path, "max_bytes": 20}, ctx)
    escaped = await registry.run_validated("read_tool_result", {"path": "../secret.txt"}, ctx)
    workspace_file = await registry.run_validated("read_tool_result", {"path": "hello.txt"}, ctx)

    assert result.status == ToolStatus.OK
    assert result.content.startswith("status=ok")
    assert result.metadata["truncated"] is True
    assert escaped.status == ToolStatus.ERROR
    assert workspace_file.status == ToolStatus.ERROR


@pytest.mark.asyncio
async def test_read_tool_result_defaults_to_context_session(tmp_path: Path) -> None:
    from agentlab.session import SessionStore

    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    large = "status=ok\n" + "x" * 40_000
    event = session.append_message({"role": "tool", "tool_call_id": "call/1", "name": "read_file", "content": large})

    result = await registry.run_validated("read_tool_result", {"path": event.payload["metadata"]["tool_result_path"]}, ToolExecutionContext(session=session))

    assert result.status == ToolStatus.OK
    assert result.content == large


@pytest.mark.asyncio
async def test_tool_argument_validation(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    result = await registry.run_validated("edit_file", {"path": "x.txt", "old": "", "new": "x"})
    assert result.status == ToolStatus.ERROR
    assert "Invalid arguments" in result.content


@pytest.mark.asyncio
async def test_run_shell_requires_purpose_and_expected_effect(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    result = await registry.run_validated("run_shell", {"command": "pytest"})
    assert result.status == ToolStatus.ERROR
    assert "Invalid arguments for run_shell" in result.content
    assert "purpose" in result.content
    assert "expected_effect" in result.content


@pytest.mark.asyncio
async def test_plan_mode_schemas_are_read_only(tmp_path: Path) -> None:
    from agentlab.permissions import PermissionMode

    registry = create_default_registry(tmp_path)
    names = {schema["function"]["name"] for schema in registry.schemas(PermissionMode.PLAN)}
    assert names == READ_ONLY_SCHEMA_NAMES


@pytest.mark.asyncio
async def test_spawn_subagent_tool_returns_summary(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("hello", encoding="utf-8")
    registry = create_default_registry(tmp_path)
    result = await registry.run_validated("spawn_subagent", {"task": "inspect workspace"})
    assert result.status == ToolStatus.OK
    assert "Subagent explore ok:" in result.content
    assert "Handoff:" in result.content
    assert result.metadata and result.metadata["source"] == "subagent"
    assert result.metadata["agent"] == "explore"
    assert "files_read" in result.metadata
    assert result.metadata["handoff_ref"] == "handoff.json"


@pytest.mark.asyncio
async def test_spawn_subagent_background_returns_running_ref(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    supervisor = SubagentSupervisor(session)

    result = await registry.run_validated(
        "spawn_subagent",
        {"task": "inspect slowly", "background": True},
        ToolExecutionContext(
            session=session,
            provider=HangingProvider([]),
            model="fake-model",
            subagent_supervisor=supervisor,
        ),
    )

    assert result.status == ToolStatus.OK
    assert result.metadata["background"] is True
    assert result.metadata["subagent_status"] == "running"
    record = session.get_subagent(result.metadata["sub_run_id"])
    assert record is not None
    assert record.status.value == "running"
    assert record.transcript_ref.endswith("/transcript.jsonl")
    await supervisor.stop_all()


@pytest.mark.asyncio
async def test_spawn_subagent_background_writes_handoff_and_emits_finish(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    supervisor = SubagentSupervisor(session)
    progress: list[dict] = []

    async def capture(payload: dict) -> None:
        progress.append(payload)

    result = await registry.run_validated(
        "spawn_subagent",
        {"task": "inspect quickly", "background": True},
        ToolExecutionContext(
            session=session,
            provider=FakeProvider([FakeTurn(content='{"status":"ok","headline":"done","findings":["ok"]}')]),
            model="fake-model",
            emit_progress=capture,
            subagent_supervisor=supervisor,
        ),
    )

    sub_run_id = result.metadata["sub_run_id"]
    for _ in range(20):
        record = session.get_subagent(sub_run_id)
        if record is not None and record.status.value == "completed":
            break
        await asyncio.sleep(0.01)

    record = session.get_subagent(sub_run_id)
    assert record is not None
    assert record.status.value == "completed"
    assert (session.subagents_dir / sub_run_id / "handoff.json").exists()
    assert any(item.get("event") == "subagent_finished" and item.get("background") is True for item in progress)


def test_subagent_registry_loads_builtin_and_custom_profiles(tmp_path: Path) -> None:
    from agentlab.core.subagent import load_subagent_registry

    agents_dir = tmp_path / ".agentlab" / "agents"
    agents_dir.mkdir(parents=True)
    (agents_dir / "reviewer.md").write_text(
        """---
name: reviewer
description: Review code safely
tools: [read_file, search_text, task_list]
permission_mode: plan
max_turns: 2
---
You review code without editing files.
""",
        encoding="utf-8",
    )
    (agents_dir / "bad.md").write_text("missing frontmatter", encoding="utf-8")

    registry = load_subagent_registry(tmp_path)

    assert {"explore", "plan", "general-purpose", "reviewer"} <= set(registry.profiles)
    assert registry.profiles["reviewer"].tools == {"read_file", "search_text", "task_list"}
    assert registry.errors


@pytest.mark.asyncio
async def test_spawn_subagent_explicit_custom_agent_limits_tools(tmp_path: Path) -> None:
    agents_dir = tmp_path / ".agentlab" / "agents"
    agents_dir.mkdir(parents=True)
    (agents_dir / "reviewer.md").write_text(
        """---
name: reviewer
description: Review code safely
tools:
  - read_file
  - task_list
permission_mode: plan
---
You are a reviewer.
""",
        encoding="utf-8",
    )
    (tmp_path / "README.md").write_text("hello", encoding="utf-8")
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[], content="reviewed"),
        ]
    )
    registry = create_default_registry(tmp_path)

    result = await registry.run_validated(
        "spawn_subagent",
        {"task": "review readme", "agent": "reviewer"},
        ToolExecutionContext(provider=provider, model="fake-model"),
    )

    assert result.status == ToolStatus.OK
    assert result.metadata["agent"] == "reviewer"
    exposed = {schema["function"]["name"] for schema in provider.requests[0]["tools"]}
    assert exposed == {"read_file", "task_list"}


@pytest.mark.asyncio
async def test_spawn_subagent_rejects_general_purpose_for_read_only_research(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)

    result = await registry.run_validated(
        "spawn_subagent",
        {"task": "使用 Tavily 调研 Anthropic 最新动向", "agent": "general-purpose"},
        ToolExecutionContext(provider=FakeProvider([]), model="fake-model"),
    )

    assert result.status == ToolStatus.ERROR
    assert result.metadata["recommended_agent"] == "explore"
    assert "agent=explore" in result.content


@pytest.mark.asyncio
async def test_spawn_parallel_subagents_selects_ready_tasks_and_caps(tmp_path: Path) -> None:
    from agentlab.core.models import AgentRunConfig
    from agentlab.providers import ToolCall
    from agentlab.session import SessionStore

    (tmp_path / "README.md").write_text("hello", encoding="utf-8")
    provider = FakeProvider(
        [
            FakeTurn(tool_calls=[ToolCall("read-1", "read_file", {"path": "README.md"})]),
            FakeTurn(content="first finding"),
            FakeTurn(tool_calls=[ToolCall("read-2", "read_file", {"path": "README.md"})]),
            FakeTurn(content="second finding"),
        ]
    )
    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    for task_id, status in [
        ("task-a", "ready"),
        ("task-b", "ready"),
        ("task-c", "ready"),
        ("task-d", "blocked"),
    ]:
        session.append_task_event({"schema_version": 2, "id": task_id, "subject": f"Inspect {task_id}", "status": status, "owner": "main"})
    events: list[dict] = []

    async def emit(payload: dict) -> None:
        events.append(payload)

    result = await registry.run_validated(
        "spawn_parallel_subagents",
        {"maxAgents": 3},
        ToolExecutionContext(
            run_id="run-1",
            session=session,
            provider=provider,
            model="fake-model",
            run_config=AgentRunConfig(max_parallel_subagents=2),
            emit_progress=emit,
        ),
    )

    assert result.status == ToolStatus.OK
    assert [item["task_id"] for item in result.metadata["results"]] == ["task-a", "task-b"]
    assert {"task_id": "task-c", "reason": "max_agents_limit"} in result.metadata["skipped"]
    assert {"task_id": "task-d", "reason": "status:blocked"} in result.metadata["skipped"]
    assert session.get_task("task-a").status.value == "in_progress"
    assert session.get_task("task-a").owner.startswith("parallel:explore:")
    assert session.get_task("task-a").evidence[-1].type == "subagent"
    assert session.get_task("task-b").status.value == "in_progress"
    assert session.get_task("task-d").status.value == "blocked"
    assert any(event.get("event") == "parallel_subagents_started" for event in events)
    assert any(event.get("event") == "parallel_subagents_finished" for event in events)


@pytest.mark.asyncio
async def test_spawn_parallel_subagents_uses_research_only_tools(tmp_path: Path) -> None:
    from agentlab.core.models import AgentRunConfig
    from agentlab.mcp import McpToolInfo
    from agentlab.session import SessionStore

    provider = FakeProvider([FakeTurn(content="researched")])
    manager = FakeMcpManager(
        [
            McpToolInfo(
                server="tavily",
                name="tavily_search",
                direct_name="mcp__tavily__tavily_search",
                description="Search web",
                input_schema={"type": "object", "properties": {"query": {"type": "string"}}},
                read_only=True,
                plan_safe=True,
            ),
            McpToolInfo(
                server="github",
                name="create_issue",
                direct_name="mcp__github__create_issue",
                description="Create issue",
                input_schema={"type": "object", "properties": {}},
                destructive=True,
                plan_safe=False,
            ),
        ]
    )
    registry = create_default_registry(tmp_path, mcp_manager=manager)
    session = SessionStore(tmp_path)
    session.append_task_event({"schema_version": 2, "id": "task-a", "subject": "Inspect", "status": "ready", "owner": "main"})

    result = await registry.run_validated(
        "spawn_parallel_subagents",
        {"taskIds": ["task-a"]},
        ToolExecutionContext(session=session, provider=provider, model="fake-model", run_config=AgentRunConfig(), mcp_manager=manager),
    )

    assert result.status == ToolStatus.OK
    exposed = {schema["function"]["name"] for schema in provider.requests[0]["tools"]}
    assert exposed == {
        "read_file",
        "read_tool_result",
        "list_dir",
        "search_text",
        "glob_files",
        "task_list",
        "task_get",
        "mcp_list_servers",
        "mcp_list_tools",
        "mcp_call_tool",
        "mcp__tavily__tavily_search",
    }
    assert "mcp__github__create_issue" not in exposed
    assert session.get_task("task-a").status.value == "in_progress"
    assert "Subagent explore ok: researched" in session.get_task("task-a").evidence[-1].summary
    assert session.get_task("task-a").evidence[-1].path.endswith("/handoff.json")


@pytest.mark.asyncio
async def test_spawn_parallel_subagents_skips_non_ready_and_handles_no_ready(tmp_path: Path) -> None:
    from agentlab.core.models import AgentRunConfig
    from agentlab.session import SessionStore

    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    session.append_task_event(
        {"schema_version": 2, "id": "task-a", "subject": "Inspect", "status": "pending", "owner": "main", "depends_on": ["missing-dep"]}
    )

    result = await registry.run_validated(
        "spawn_parallel_subagents",
        {"taskIds": ["task-a", "missing"]},
        ToolExecutionContext(session=session, provider=FakeProvider([]), model="fake-model", run_config=AgentRunConfig()),
    )

    assert result.status == ToolStatus.OK
    assert result.metadata["no_ready_tasks"] is True
    assert result.metadata["results"] == []
    assert result.metadata["skipped"] == [
        {"task_id": "task-a", "reason": "status:pending"},
        {"task_id": "missing", "reason": "not_found"},
    ]


@pytest.mark.asyncio
async def test_spawn_parallel_subagents_can_take_over_explicit_main_in_progress_task(tmp_path: Path) -> None:
    from agentlab.core.models import AgentRunConfig
    from agentlab.session import SessionStore

    provider = FakeProvider([FakeTurn(content="researched")])
    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    session.append_task_event({"schema_version": 2, "id": "task-a", "subject": "Inspect", "status": "in_progress", "owner": "main"})

    result = await registry.run_validated(
        "spawn_parallel_subagents",
        {"taskIds": ["task-a"]},
        ToolExecutionContext(session=session, provider=provider, model="fake-model", run_config=AgentRunConfig()),
    )

    task = session.get_task("task-a")
    assert result.status == ToolStatus.OK
    assert result.metadata["results"][0]["status"] == "ok"
    assert result.metadata["skipped"] == []
    assert task.status.value == "in_progress"
    assert task.owner.startswith("parallel:explore:")
    assert "Subagent explore ok: researched" in task.evidence[-1].summary
    assert task.evidence[-1].path.endswith("/handoff.json")


@pytest.mark.asyncio
async def test_spawn_parallel_subagents_blocks_parent_task_on_open_questions(tmp_path: Path) -> None:
    from agentlab.core.models import AgentRunConfig
    from agentlab.session import SessionStore

    provider = FakeProvider(
        [
            FakeTurn(content="open question: which auth provider?"),
        ]
    )
    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    session.append_task_event({"schema_version": 2, "id": "task-a", "subject": "Clarify", "status": "ready", "owner": "main"})

    result = await registry.run_validated(
        "spawn_parallel_subagents",
        {"maxAgents": 1},
        ToolExecutionContext(session=session, provider=provider, model="fake-model", run_config=AgentRunConfig()),
    )

    assert result.status == ToolStatus.OK
    assert session.get_task("task-a").status.value == "blocked"
    assert session.get_task("task-a").blocker_reason == "Subagent returned open questions."


@pytest.mark.asyncio
async def test_spawn_parallel_subagents_fails_parent_task_on_subagent_error(tmp_path: Path) -> None:
    from agentlab.core.models import AgentRunConfig
    from agentlab.session import SessionStore

    provider = FakeProvider([])
    provider.fail_next_context_overflow = True
    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    session.append_task_event({"schema_version": 2, "id": "task-a", "subject": "Fail", "status": "ready", "owner": "main"})

    result = await registry.run_validated(
        "spawn_parallel_subagents",
        {"taskIds": ["task-a"]},
        ToolExecutionContext(session=session, provider=provider, model="fake-model", run_config=AgentRunConfig()),
    )

    assert result.status == ToolStatus.OK
    assert result.metadata["results"][0]["status"] == "error"
    assert session.get_task("task-a").status.value == "failed"
    assert session.get_task("task-a").evidence[-1].status == "error"


@pytest.mark.asyncio
async def test_spawn_parallel_subagents_times_out_hanging_subagent(tmp_path: Path) -> None:
    from agentlab.core.models import AgentRunConfig
    from agentlab.session import SessionStore

    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    session.append_task_event({"schema_version": 2, "id": "task-a", "subject": "Slow research", "status": "ready", "owner": "main"})

    result = await registry.run_validated(
        "spawn_parallel_subagents",
        {"taskIds": ["task-a"]},
        ToolExecutionContext(
            session=session,
            provider=HangingProvider([]),
            model="fake-model",
            run_config=AgentRunConfig(subagent_model_timeout_seconds=1),
        ),
    )

    task = session.get_task("task-a")
    assert result.status == ToolStatus.OK
    assert result.metadata["results"][0]["status"] == "error"
    assert "timed out" in result.metadata["results"][0]["summary"].lower()
    assert task.status.value == "failed"
    assert task.evidence[-1].status == "error"


@pytest.mark.asyncio
async def test_spawn_subagent_times_out_hanging_non_mcp_tool_call(tmp_path: Path) -> None:
    from agentlab.core.models import ApprovalDecision
    from agentlab.permissions import PermissionMode
    from agentlab.session import SessionStore

    async def approve(*_: object) -> ApprovalDecision:
        return ApprovalDecision.approve()

    init_git_repo(tmp_path)
    (tmp_path / ".agentlab" / "agents").mkdir(parents=True)
    (tmp_path / ".agentlab" / "agents" / "shell-research.md").write_text(
        "---\n"
        "name: shell-research\n"
        "description: Test profile with shell access\n"
        "tools: run_shell\n"
        "permission_mode: auto\n"
        "max_turns: 2\n"
        "max_tool_steps: 2\n"
        "---\n"
        "Test profile.\n",
        encoding="utf-8",
    )
    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)

    result = await registry.run_validated(
        "spawn_subagent",
        {"task": "run slow shell", "agent": "shell-research", "maxTurns": 2, "maxToolSteps": 2},
        ToolExecutionContext(
            session=session,
            provider=HangingToolProvider([]),
            model="fake-model",
            run_config=AgentRunConfig(subagent_tool_timeout_seconds=1, shell_rules=ShellRuleConfig(allow=["sleep"])),
            permission_mode=PermissionMode.AUTO,
            approve=approve,
        ),
    )

    assert result.status == ToolStatus.OK
    assert result.metadata["status"] == "blocked"
    assert "timed out" in result.content.lower() or "cancelled" in result.content.lower()


@pytest.mark.asyncio
async def test_spawn_parallel_subagents_blocks_parent_task_on_max_turns(tmp_path: Path) -> None:
    from agentlab.core.models import AgentRunConfig
    from agentlab.providers import ToolCall
    from agentlab.session import SessionStore

    provider = FakeProvider([FakeTurn(tool_calls=[ToolCall("read-1", "read_file", {"path": "missing.txt"})])])
    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    session.append_task_event({"schema_version": 2, "id": "task-a", "subject": "Research", "status": "ready", "owner": "main"})

    result = await registry.run_validated(
        "spawn_parallel_subagents",
        {"taskIds": ["task-a"], "maxTurns": 1},
        ToolExecutionContext(session=session, provider=provider, model="fake-model", run_config=AgentRunConfig()),
    )

    task = session.get_task("task-a")
    assert result.status == ToolStatus.OK
    assert result.metadata["results"][0]["status"] == "blocked"
    assert task.status.value == "blocked"
    assert task.blocker_reason == "Subagent did not finish within its turn/tool budget."
    assert task.evidence[-1].status == "blocked"


@pytest.mark.asyncio
async def test_plan_tools_use_callbacks(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)

    async def answer(payload: dict) -> dict:
        return {"answer": payload["options"][0], "selected": payload["options"][0]}

    async def review(payload: dict) -> dict:
        return {"decision": "continue_planning", "feedback": "tighten scope"}

    ctx = ToolExecutionContext(run_id="run-1", request_user_input=answer, review_plan=review)
    question = await registry.run_validated("ask_user_question", {"question": "Choose?", "options": ["A", "B"]}, ctx)
    assert question.status == ToolStatus.OK
    assert question.metadata["answer"] == "A"

    plan = await registry.run_validated("propose_plan", {"title": "Plan", "markdown": "Do it"}, ctx)
    assert plan.status == ToolStatus.OK
    assert plan.metadata["status"] == "feedback"
    assert plan.metadata["feedback"] == "tighten scope"


@pytest.mark.asyncio
async def test_task_tools_create_update_list_and_get(tmp_path: Path) -> None:
    from agentlab.session import SessionStore

    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    ctx = ToolExecutionContext(run_id="run-1", session_id=session.session_id, session=session)

    created = await registry.run_validated(
        "task_create",
        {
            "subject": "Inspect auth",
            "activeForm": "Inspecting auth",
            "executionHint": "main_serial",
            "workspaceScope": ["agentlab/tools/tasks.py"],
            "parallelGroup": "mainline",
        },
        ctx,
    )
    assert created.status == ToolStatus.OK
    task_id = created.metadata["task"]["id"]
    assert session.latest_tasks()[0].subject == "Inspect auth"
    assert session.latest_tasks()[0].execution_hint.value == "main_serial"
    assert session.latest_tasks()[0].workspace_scope == ["agentlab/tools/tasks.py"]
    assert session.latest_tasks()[0].parallel_group == "mainline"

    updated = await registry.run_validated("task_update", {"taskId": task_id, "status": "in_progress"}, ctx)
    assert updated.status == ToolStatus.OK
    assert session.get_task(task_id).status.value == "in_progress"

    listed = await registry.run_validated("task_list", {}, ctx)
    assert listed.status == ToolStatus.OK
    assert listed.metadata["tasks"][0]["id"] == task_id

    fetched = await registry.run_validated("task_get", {"id": task_id}, ctx)
    assert fetched.status == ToolStatus.OK
    assert fetched.metadata["task"]["id"] == task_id


@pytest.mark.asyncio
async def test_task_create_inherits_active_approved_plan_id(tmp_path: Path) -> None:
    from agentlab.session import SessionStore

    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    session.append_plan_event(
        {
            "plan_id": "plan-1",
            "run_id": "run-1",
            "prompt": "plan",
            "title": "Plan",
            "markdown": "Do it",
            "status": "approved",
        }
    )
    ctx = ToolExecutionContext(run_id="run-1", session_id=session.session_id, session=session)

    created = await registry.run_validated("task_create", {"subject": "Inspect auth"}, ctx)

    assert created.status == ToolStatus.OK
    assert created.metadata["task"]["plan_id"] == "plan-1"
    assert session.latest_tasks()[0].plan_id == "plan-1"


@pytest.mark.asyncio
async def test_task_list_dependencies_and_next(tmp_path: Path) -> None:
    from agentlab.session import SessionStore

    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    ctx = ToolExecutionContext(run_id="run-1", session_id=session.session_id, session=session)

    created = await registry.run_validated(
        "task_create",
        {
            "tasks": [
                {"id": "inspect-auth", "subject": "Inspect auth", "acceptanceCriteria": ["auth files identified"]},
                {"id": "patch-auth", "subject": "Patch auth", "dependsOn": ["inspect-auth"]},
            ]
        },
        ctx,
    )
    first, second = created.metadata["tasks"]

    tasks = session.latest_tasks()
    assert tasks[0].status.value == "ready"
    assert tasks[1].status.value == "pending"
    next_task = await registry.run_validated("task_next", {}, ctx)
    assert next_task.metadata["task"]["id"] == first["id"]
    assert next_task.metadata["selection_reason"] == "ready"


@pytest.mark.asyncio
async def test_task_next_prioritizes_in_progress_then_failed_then_ready(tmp_path: Path) -> None:
    from agentlab.session import SessionStore

    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    ctx = ToolExecutionContext(run_id="run-1", session_id=session.session_id, session=session)
    for task_id, status in [
        ("task-ready", "ready"),
        ("task-failed", "failed"),
        ("task-active", "in_progress"),
    ]:
        session.append_task_event({"schema_version": 2, "id": task_id, "subject": task_id, "status": status, "owner": "main"})

    selected = await registry.run_validated("task_next", {}, ctx)

    assert selected.metadata["task"]["id"] == "task-active"
    assert selected.metadata["selection_reason"] == "in_progress"

    session.append_task_event({"schema_version": 2, "id": "task-active", "subject": "task-active", "status": "completed", "owner": "main", "evidence": [{"summary": "done"}]})
    selected = await registry.run_validated("task_next", {}, ctx)

    assert selected.metadata["task"]["id"] == "task-failed"
    assert selected.metadata["selection_reason"] == "failed"


@pytest.mark.asyncio
async def test_task_update_blocks_multiple_main_in_progress_tasks(tmp_path: Path) -> None:
    from agentlab.session import SessionStore

    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    ctx = ToolExecutionContext(run_id="run-1", session_id=session.session_id, session=session)
    await registry.run_validated("task_create", {"tasks": [{"id": "task-a", "subject": "A"}, {"id": "task-b", "subject": "B"}]}, ctx)
    first = await registry.run_validated("task_update", {"taskId": "task-a", "status": "in_progress"}, ctx)
    second = await registry.run_validated("task_update", {"taskId": "task-b", "status": "in_progress"}, ctx)

    assert first.status == ToolStatus.OK
    assert second.status == ToolStatus.ERROR
    assert second.metadata["active_task_id"] == "task-a"
    assert session.get_task("task-b").status.value == "ready"


@pytest.mark.asyncio
async def test_task_update_allows_main_work_while_parallel_task_is_in_progress(tmp_path: Path) -> None:
    from agentlab.session import SessionStore

    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    ctx = ToolExecutionContext(run_id="run-1", session_id=session.session_id, session=session)
    session.append_task_event({"schema_version": 2, "id": "task-a", "subject": "A", "status": "in_progress", "owner": "parallel:explore:run"})
    session.append_task_event({"schema_version": 2, "id": "task-b", "subject": "B", "status": "ready", "owner": "main"})

    result = await registry.run_validated("task_update", {"taskId": "task-b", "status": "in_progress"}, ctx)

    assert result.status == ToolStatus.OK
    assert session.get_task("task-b").status.value == "in_progress"


@pytest.mark.asyncio
async def test_task_dependency_validation_rejects_self_and_known_cycles(tmp_path: Path) -> None:
    from agentlab.session import SessionStore

    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    ctx = ToolExecutionContext(run_id="run-1", session_id=session.session_id, session=session)

    self_dep = await registry.run_validated("task_create", {"tasks": [{"id": "task-a", "subject": "A", "dependsOn": ["task-a"]}]}, ctx)
    assert self_dep.status == ToolStatus.ERROR
    assert "depend on itself" in self_dep.content

    created = await registry.run_validated("task_create", {"tasks": [{"id": "task-a", "subject": "A"}, {"id": "task-b", "subject": "B", "dependsOn": ["task-a"]}]}, ctx)
    assert created.status == ToolStatus.OK
    cycle = await registry.run_validated("task_update", {"taskId": "task-a", "dependsOn": ["task-b"]}, ctx)

    assert cycle.status == ToolStatus.ERROR
    assert "cycle" in cycle.content


@pytest.mark.asyncio
async def test_unknown_dependency_remains_pending_and_blocked_by(tmp_path: Path) -> None:
    from agentlab.session import SessionStore

    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    ctx = ToolExecutionContext(run_id="run-1", session_id=session.session_id, session=session)

    result = await registry.run_validated("task_create", {"tasks": [{"id": "task-a", "subject": "A", "dependsOn": ["missing"]}]}, ctx)

    assert result.status == ToolStatus.OK
    task = session.get_task("task-a")
    assert task.status.value == "pending"
    assert task.blocked_by == ["missing"]


@pytest.mark.asyncio
async def test_task_completion_requires_evidence(tmp_path: Path) -> None:
    from agentlab.session import SessionStore

    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    ctx = ToolExecutionContext(run_id="run-1", session_id=session.session_id, session=session)
    created = await registry.run_validated("task_create", {"subject": "Inspect auth"}, ctx)
    task_id = created.metadata["task"]["id"]

    completed = await registry.run_validated("task_update", {"taskId": task_id, "status": "completed"}, ctx)

    assert completed.status == ToolStatus.ERROR
    assert "requires evidence" in completed.content


@pytest.mark.asyncio
async def test_task_verify_command_success_and_failure(tmp_path: Path) -> None:
    from agentlab.permissions import PermissionMode
    from agentlab.session import SessionStore

    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    async def approve(*_: object) -> bool:
        return True

    ctx = ToolExecutionContext(run_id="run-1", session_id=session.session_id, session=session, permission_mode=PermissionMode.AUTO, approve=approve)
    ok = await registry.run_validated("task_create", {"subject": "Verify ok", "verifyCommands": ["python -c 'print(1)'"]}, ctx)
    ok_id = ok.metadata["task"]["id"]
    ok_done = await registry.run_validated("task_update", {"taskId": ok_id, "status": "completed"}, ctx)
    assert ok_done.status == ToolStatus.OK
    assert session.get_task(ok_id).status.value == "completed"
    assert session.get_task(ok_id).evidence[-1].type == "command"

    bad = await registry.run_validated("task_create", {"subject": "Verify bad", "verifyCommands": ["python -c 'raise SystemExit(2)'"]}, ctx)
    bad_id = bad.metadata["task"]["id"]
    bad_done = await registry.run_validated("task_update", {"taskId": bad_id, "status": "completed"}, ctx)
    assert bad_done.status == ToolStatus.OK
    assert session.get_task(bad_id).status.value == "failed"
    assert session.get_task(bad_id).next_action


@pytest.mark.asyncio
async def test_task_replan_supersedes_task(tmp_path: Path) -> None:
    from agentlab.session import SessionStore

    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    ctx = ToolExecutionContext(run_id="run-1", session_id=session.session_id, session=session)
    created = await registry.run_validated("task_create", {"subject": "Bad plan"}, ctx)
    task_id = created.metadata["task"]["id"]

    replanned = await registry.run_validated(
        "task_replan",
        {"taskId": task_id, "reason": "Need smaller steps", "replacements": [{"subject": "Smaller step"}]},
        ctx,
    )

    assert replanned.status == ToolStatus.OK
    assert session.get_task(task_id).status.value == "cancelled"
    assert replanned.metadata["tasks"][0]["supersedes"] == [task_id]
