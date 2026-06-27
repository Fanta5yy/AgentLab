from __future__ import annotations

from pathlib import Path

import pytest

from agentlab.tools import ToolStatus, create_default_registry
from agentlab.tools.base import ToolExecutionContext
from tests.conftest import FakeProvider, FakeTurn


READ_ONLY_SCHEMA_NAMES = {
    "read_file",
    "list_dir",
    "search_text",
    "glob_files",
    "run_shell",
    "dispatch_subagent",
    "ask_user_question",
    "propose_plan",
    "task_create",
    "task_update",
    "task_list",
    "task_get",
}


@pytest.mark.asyncio
async def test_read_and_write_file_tools(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    write = await registry.run_validated("write_file", {"path": "hello.txt", "content": "hello"})
    assert write.status == ToolStatus.OK
    read = await registry.run_validated("read_file", {"path": "hello.txt"})
    assert read.status == ToolStatus.OK
    assert read.content == "hello"


@pytest.mark.asyncio
async def test_tool_argument_validation(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    result = await registry.run_validated("edit_file", {"path": "x.txt", "old": "", "new": "x"})
    assert result.status == ToolStatus.ERROR
    assert "Invalid arguments" in result.content


@pytest.mark.asyncio
async def test_plan_mode_schemas_are_read_only(tmp_path: Path) -> None:
    from agentlab.permissions import PermissionMode

    registry = create_default_registry(tmp_path)
    names = {schema["function"]["name"] for schema in registry.schemas(PermissionMode.PLAN)}
    assert names == READ_ONLY_SCHEMA_NAMES


@pytest.mark.asyncio
async def test_dispatch_subagent_tool_returns_summary(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("hello", encoding="utf-8")
    registry = create_default_registry(tmp_path)
    result = await registry.run_validated("dispatch_subagent", {"task": "inspect workspace"})
    assert result.status == ToolStatus.OK
    assert "explore task: inspect workspace" in result.content
    assert result.metadata and result.metadata["source"] == "subagent"
    assert result.metadata["agent"] == "explore"
    assert "files_read" in result.metadata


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
async def test_dispatch_subagent_explicit_custom_agent_limits_tools(tmp_path: Path) -> None:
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
        "dispatch_subagent",
        {"task": "review readme", "agent": "reviewer"},
        ToolExecutionContext(provider=provider, model="fake-model"),
    )

    assert result.status == ToolStatus.OK
    assert result.metadata["agent"] == "reviewer"
    exposed = {schema["function"]["name"] for schema in provider.requests[0]["tools"]}
    assert exposed == {"read_file", "task_list"}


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

    created = await registry.run_validated("task_create", {"subject": "Inspect auth", "activeForm": "Inspecting auth"}, ctx)
    assert created.status == ToolStatus.OK
    task_id = created.metadata["task"]["id"]
    assert session.latest_tasks()[0].subject == "Inspect auth"

    updated = await registry.run_validated("task_update", {"taskId": task_id, "status": "in_progress"}, ctx)
    assert updated.status == ToolStatus.OK
    assert session.get_task(task_id).status.value == "in_progress"

    listed = await registry.run_validated("task_list", {}, ctx)
    assert listed.status == ToolStatus.OK
    assert listed.metadata["tasks"][0]["id"] == task_id

    fetched = await registry.run_validated("task_get", {"id": task_id}, ctx)
    assert fetched.status == ToolStatus.OK
    assert fetched.metadata["task"]["id"] == task_id
