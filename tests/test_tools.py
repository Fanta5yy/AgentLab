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


PLAN_SCHEMA_NAMES = {
    "apply_patch",
    "edit_file",
    "read_file",
    "read_tool_result",
    "read_artifact",
    "list_dir",
    "search_text",
    "glob_files",
    "web_search",
    "web_fetch",
    "run_shell",
    "mcp_list_servers",
    "mcp_list_tools",
    "mcp_call_tool",
    "ask_user_question",
    "propose_plan",
    "task_list",
    "task_get",
    "write_file",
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
async def test_apply_patch_supports_multi_file_add_update_delete_and_move(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    (tmp_path / "old.txt").write_text("before\n", encoding="utf-8")
    (tmp_path / "remove.txt").write_text("remove\n", encoding="utf-8")

    patch = """*** Begin Patch
*** Update File: old.txt
*** Move to: moved.txt
@@
-before
+after
*** Add File: added.txt
+new file
*** Delete File: remove.txt
*** End Patch"""
    result = await registry.run_validated("apply_patch", {"patch": patch})

    assert result.status == ToolStatus.OK
    assert not (tmp_path / "old.txt").exists()
    assert (tmp_path / "moved.txt").read_text(encoding="utf-8") == "after\n"
    assert (tmp_path / "added.txt").read_text(encoding="utf-8") == "new file"
    assert not (tmp_path / "remove.txt").exists()
    assert {item["operation"] for item in result.metadata["file_changes"]} == {"move", "add", "delete"}


@pytest.mark.asyncio
async def test_apply_patch_is_atomic_when_a_later_hunk_fails(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    (tmp_path / "a.txt").write_text("one\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("two\n", encoding="utf-8")

    patch = """*** Begin Patch
*** Update File: a.txt
@@
-one
+ONE
*** Update File: b.txt
@@
-missing
+TWO
*** End Patch"""
    result = await registry.run_validated("apply_patch", {"patch": patch})

    assert result.status == ToolStatus.ERROR
    assert result.metadata["error_type"] == "patch_context_mismatch"
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "one\n"
    assert (tmp_path / "b.txt").read_text(encoding="utf-8") == "two\n"


@pytest.mark.asyncio
async def test_apply_patch_rejects_ambiguous_context_and_path_escape(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    (tmp_path / "a.txt").write_text("same\nsame\n", encoding="utf-8")

    ambiguous = await registry.run_validated(
        "apply_patch",
        {"patch": "*** Begin Patch\n*** Update File: a.txt\n@@\n-same\n+changed\n*** End Patch"},
    )
    escaped = await registry.run_validated(
        "apply_patch",
        {"patch": "*** Begin Patch\n*** Add File: ../outside.txt\n+x\n*** End Patch"},
    )

    assert ambiguous.metadata["error_type"] == "patch_context_ambiguous"
    assert escaped.metadata["error_type"] == "patch_path_invalid"
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "same\nsame\n"


@pytest.mark.asyncio
async def test_read_file_paginates_large_files_and_reports_next_offset(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    (tmp_path / "large.txt").write_text("\n".join(f"line-{index}" for index in range(1, 2106)), encoding="utf-8")

    result = await registry.run_validated("read_file", {"path": "large.txt", "offset_line": 11, "limit_lines": 10})

    assert result.status == ToolStatus.OK
    assert result.content.splitlines()[0] == "line-11"
    assert "line-20" in result.content
    assert result.metadata["next_offset_line"] == 21
    assert result.metadata["total_lines"] == 2105
    assert result.metadata["truncated"] is True


@pytest.mark.asyncio
async def test_read_file_rejects_binary_files(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    (tmp_path / "image.bin").write_bytes(b"\x89PNG\x00\x00")

    result = await registry.run_validated("read_file", {"path": "image.bin"})

    assert result.status == ToolStatus.ERROR
    assert result.metadata["error_type"] == "binary_file"


@pytest.mark.asyncio
async def test_read_file_rejects_invalid_utf8_after_initial_probe(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    (tmp_path / "invalid.txt").write_bytes(b"a" * 5000 + b"\xff")

    result = await registry.run_validated("read_file", {"path": "invalid.txt"})

    assert result.status == ToolStatus.ERROR
    assert result.metadata["error_type"] == "invalid_utf8"


@pytest.mark.asyncio
async def test_list_dir_paginates_and_returns_structured_entries(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    for name in ("a.txt", "b.txt", "c.txt"):
        (tmp_path / name).write_text(name, encoding="utf-8")

    result = await registry.run_validated("list_dir", {"path": ".", "offset": 2, "max_entries": 1})

    assert result.status == ToolStatus.OK
    assert result.metadata["entries"][0]["path"] == "b.txt"
    assert result.metadata["next_offset"] == 3
    assert result.metadata["truncated"] is True
    assert result.metadata["files_read"] == []


@pytest.mark.asyncio
async def test_search_text_enforces_global_limit_and_relative_paths(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    (tmp_path / "a.txt").write_text("hit\nhit\n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("hit\n", encoding="utf-8")

    result = await registry.run_validated("search_text", {"pattern": "hit", "max_results": 2})

    assert result.status == ToolStatus.OK
    assert result.metadata["match_count"] == 2
    assert result.metadata["truncated"] is True
    assert all(not Path(item["path"]).is_absolute() for item in result.metadata["matches"])


@pytest.mark.asyncio
async def test_glob_files_respects_gitignore_by_default(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    (tmp_path / ".gitignore").write_text("ignored/\n", encoding="utf-8")
    (tmp_path / "kept.py").write_text("", encoding="utf-8")
    (tmp_path / "ignored").mkdir()
    (tmp_path / "ignored" / "hidden.py").write_text("", encoding="utf-8")

    result = await registry.run_validated("glob_files", {"pattern": "*.py"})
    all_result = await registry.run_validated("glob_files", {"pattern": "*.py", "no_ignore": True})

    assert result.metadata["matches"] == ["kept.py"]
    assert "ignored/hidden.py" in all_result.metadata["matches"]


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
async def test_read_tool_result_accepts_spill_path_without_txt_suffix(tmp_path: Path) -> None:
    from agentlab.session import SessionStore

    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    large = "status=ok\n" + "x" * 40_000
    event = session.append_message({"role": "tool", "tool_call_id": "call/1", "name": "web_search", "content": large})
    path = event.payload["metadata"]["tool_result_path"]
    without_suffix = path.removesuffix(".txt")

    result = await registry.run_validated("read_tool_result", {"path": without_suffix, "max_bytes": 20}, ToolExecutionContext(session=session))

    assert result.status == ToolStatus.OK
    assert result.metadata["tool_result_path"] == path
    assert result.content.startswith("status=ok")


@pytest.mark.asyncio
async def test_read_artifact_reads_tool_result_and_agent_result(tmp_path: Path) -> None:
    from agentlab.session import SessionStore

    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    large = "status=ok\n" + "x" * 40_000
    event = session.append_message({"role": "tool", "tool_call_id": "call/1", "name": "web_search", "content": large})
    agent_dir = session.agents_dir / "agent-1"
    agent_dir.mkdir(parents=True)
    (agent_dir / "result.json").write_text('{"headline":"done"}\n', encoding="utf-8")
    (agent_dir / "transcript.jsonl").write_text('{"type":"message"}\n', encoding="utf-8")
    ctx = ToolExecutionContext(session=session)

    spill = await registry.run_validated("read_artifact", {"ref": event.payload["metadata"]["artifact_ref"], "max_bytes": 20}, ctx)
    result = await registry.run_validated("read_artifact", {"path": "agents/agent-1/result.json"}, ctx)
    transcript = await registry.run_validated("read_artifact", {"path": "agents/agent-1/transcript.jsonl"}, ctx)

    assert spill.status == ToolStatus.OK
    assert spill.metadata["artifact_ref"].startswith("tool-results/")
    assert result.status == ToolStatus.OK
    assert '"headline":"done"' in result.content
    assert transcript.status == ToolStatus.OK
    assert "message" in transcript.content


@pytest.mark.asyncio
async def test_read_artifact_rejects_workspace_and_escape_paths(tmp_path: Path) -> None:
    from agentlab.session import SessionStore

    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    (tmp_path / "README.md").write_text("hello", encoding="utf-8")
    ctx = ToolExecutionContext(session=session)

    workspace_file = await registry.run_validated("read_artifact", {"path": "README.md"}, ctx)
    escaped = await registry.run_validated("read_artifact", {"path": "../secret.txt"}, ctx)
    missing = await registry.run_validated("read_artifact", {"path": "agents/agent-1/result.json"}, ctx)

    assert workspace_file.status == ToolStatus.ERROR
    assert workspace_file.metadata["error_type"] == "artifact_path_invalid"
    assert escaped.status == ToolStatus.ERROR
    assert escaped.metadata["error_type"] == "artifact_path_invalid"
    assert missing.status == ToolStatus.ERROR
    assert missing.metadata["error_type"] == "artifact_not_found"


@pytest.mark.asyncio
async def test_read_file_escape_returns_tool_error(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)

    result = await registry.run_validated("read_file", {"path": str(tmp_path.parent / "outside.txt")})

    assert result.status == ToolStatus.ERROR
    assert result.metadata["error_type"] == "path_escape"
    assert "path escapes workspace" in result.content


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


def test_run_shell_schema_uses_long_task_timeout_bounds(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    schema = registry.get("run_shell").schema()  # type: ignore[union-attr]
    timeout_schema = schema["function"]["parameters"]["properties"]["timeout_seconds"]

    assert timeout_schema["default"] == 120
    assert timeout_schema["maximum"] == 600


@pytest.mark.asyncio
async def test_run_shell_spills_long_output_to_artifact(tmp_path: Path) -> None:
    from agentlab.permissions import PermissionMode

    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    result = await registry.run_validated(
        "run_shell",
        {
            "command": "python -c \"print('x' * 90000)\"",
            "purpose": "Generate long output",
            "expected_effect": "Print a long line",
        },
        ToolExecutionContext(
            session=session,
            artifact_session=session,
            tool_call_id="shell-long",
            output_limit=1000,
            permission_mode=PermissionMode.AUTO,
            run_config=AgentRunConfig(shell_rules=ShellRuleConfig(allow=["python"])),
        ),
    )

    assert result.status == ToolStatus.OK
    assert result.metadata["truncated_for_model"] is True
    assert result.metadata["artifact_ref"] == "tool-results/shell-long.txt"
    assert (session.session_dir / result.metadata["artifact_ref"]).read_text(encoding="utf-8").startswith("$ python -c")


@pytest.mark.asyncio
async def test_run_shell_timeout_returns_partial_output_metadata(tmp_path: Path) -> None:
    from agentlab.permissions import PermissionMode

    registry = create_default_registry(tmp_path)
    result = await registry.run_validated(
        "run_shell",
        {
            "command": "sleep 2",
            "purpose": "Exercise timeout",
            "expected_effect": "Time out",
            "timeout_seconds": 1,
        },
        ToolExecutionContext(
            permission_mode=PermissionMode.AUTO,
            run_config=AgentRunConfig(shell_rules=ShellRuleConfig(allow=["sleep"])),
        ),
    )

    assert result.status == ToolStatus.ERROR
    assert result.metadata["error_type"] == "timeout"
    assert result.metadata["timed_out"] is True
    assert "STDOUT:" in result.content


@pytest.mark.asyncio
async def test_plan_mode_schemas_include_plan_artifact_writers(tmp_path: Path) -> None:
    from agentlab.permissions import PermissionMode

    registry = create_default_registry(tmp_path)
    names = {schema["function"]["name"] for schema in registry.schemas(PermissionMode.PLAN)}
    assert names == PLAN_SCHEMA_NAMES - {"web_search"}


@pytest.mark.asyncio
async def test_agent_tool_returns_summary(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("hello", encoding="utf-8")
    registry = create_default_registry(tmp_path)
    result = await registry.run_validated("Agent", {"task": "inspect workspace"})
    assert result.status == ToolStatus.OK
    assert "Subagent explore ok:" in result.content
    assert "Result:" in result.content
    assert result.metadata and result.metadata["source"] == "agent"
    assert result.metadata["agent_name"] == "explore"
    assert "files_read" in result.metadata
    assert result.metadata["result_ref"] == "result.json"


@pytest.mark.asyncio
async def test_agent_background_returns_running_ref(tmp_path: Path) -> None:
    from agentlab.core.subagent import AgentWorkerSupervisor

    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    supervisor = AgentWorkerSupervisor(session)

    result = await registry.run_validated(
        "Agent",
        {"task": "inspect slowly", "background": True},
        ToolExecutionContext(
            session=session,
            provider=HangingProvider([]),
            model="fake-model",
            agent_supervisor=supervisor,
        ),
    )

    assert result.status == ToolStatus.OK
    assert result.metadata["background"] is True
    assert result.metadata["agent_status"] == "running"
    record = session.get_agent(result.metadata["agent_id"])
    assert record is not None
    assert record.status.value == "running"
    assert record.transcript_ref.endswith("/transcript.jsonl")
    await supervisor.stop_all()


@pytest.mark.asyncio
async def test_agent_background_writes_result_and_send_message_joins(tmp_path: Path) -> None:
    from agentlab.core.subagent import AgentWorkerSupervisor

    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    supervisor = AgentWorkerSupervisor(session)
    progress: list[dict] = []

    async def capture(payload: dict) -> None:
        progress.append(payload)

    result = await registry.run_validated(
        "Agent",
        {"task": "inspect quickly", "background": True},
        ToolExecutionContext(
            session=session,
            provider=FakeProvider([FakeTurn(content='{"status":"ok","headline":"done","findings":["ok"]}')]),
            model="fake-model",
            emit_progress=capture,
            agent_supervisor=supervisor,
        ),
    )

    agent_id = result.metadata["agent_id"]
    joined = await registry.run_validated(
        "SendMessage",
        {"agent_id": agent_id, "wait": True, "timeout_seconds": 2},
        ToolExecutionContext(session=session, agent_supervisor=supervisor),
    )

    record = session.get_agent(agent_id)
    assert joined.status == ToolStatus.OK
    assert record is not None
    assert record.status.value == "completed"
    assert (session.agents_dir / agent_id / "result.json").exists()
    assert any(item.get("event") == "agent_finished" and item.get("background") is True for item in progress)
    assert "done" in joined.content


def test_agent_definition_registry_loads_builtin_and_custom_profiles(tmp_path: Path) -> None:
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
async def test_agent_explicit_custom_agent_limits_tools(tmp_path: Path) -> None:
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
    provider = FakeProvider([FakeTurn(tool_calls=[], content="reviewed")])
    registry = create_default_registry(tmp_path)

    result = await registry.run_validated(
        "Agent",
        {"task": "review readme", "agent": "reviewer"},
        ToolExecutionContext(provider=provider, model="fake-model"),
    )

    assert result.status == ToolStatus.OK
    assert result.metadata["agent_name"] == "reviewer"
    exposed = {schema["function"]["name"] for schema in provider.requests[0]["tools"]}
    assert exposed == {"read_file", "task_list"}


@pytest.mark.asyncio
async def test_agent_allows_general_purpose_for_independent_research(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)

    result = await registry.run_validated(
        "Agent",
        {"task": "使用 Tavily 调研 Anthropic 最新动向", "agent": "general-purpose"},
        ToolExecutionContext(provider=FakeProvider([]), model="fake-model"),
    )

    assert result.status == ToolStatus.OK
    assert result.metadata["agent"] == "general-purpose"
    assert result.metadata["isolation"] == "worktree"


@pytest.mark.asyncio
async def test_write_capable_agent_times_out_hanging_non_mcp_tool_call(tmp_path: Path) -> None:
    from agentlab.permissions import PermissionMode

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
        "Agent",
        {"task": "run slow shell", "agent": "shell-research", "maxTurns": 2, "maxToolSteps": 2},
        ToolExecutionContext(
            session=session,
            provider=HangingToolProvider([]),
            model="fake-model",
            run_config=AgentRunConfig(subagent_tool_timeout_seconds=1, shell_rules=ShellRuleConfig(allow=["sleep"])),
            permission_mode=PermissionMode.AUTO,
        ),
    )

    assert result.status == ToolStatus.OK
    assert result.metadata["status"] == "partial"
    assert result.metadata["termination_reason"] == "max_turns"
    assert "Budget Reached" in result.content


@pytest.mark.asyncio
async def test_removed_spawn_tools_are_not_registered(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)
    result = await registry.run_validated("spawn_subagent", {"task": "inspect"})
    assert result.status == ToolStatus.ERROR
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
async def test_task_create_defaults_to_pending_and_keeps_dependency_metadata(tmp_path: Path) -> None:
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
    assert tasks[0].status.value == "pending"
    assert tasks[1].status.value == "pending"
    assert first["id"] == "inspect-auth"
    assert second["depends_on"] == ["inspect-auth"]


@pytest.mark.asyncio
async def test_task_next_and_replan_are_not_public_tools(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)

    assert registry.get("task_next") is None
    assert registry.get("task_replan") is None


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
    assert session.get_task("task-b").status.value == "pending"


@pytest.mark.asyncio
async def test_task_update_allows_main_work_while_parallel_task_is_in_progress(tmp_path: Path) -> None:
    from agentlab.session import SessionStore

    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    ctx = ToolExecutionContext(run_id="run-1", session_id=session.session_id, session=session)
    session.append_task_event({"schema_version": 2, "id": "task-a", "subject": "A", "status": "in_progress", "owner": "parallel:explore:run"})
    session.append_task_event({"schema_version": 2, "id": "task-b", "subject": "B", "status": "pending", "owner": "main"})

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
async def test_task_completion_allows_missing_evidence(tmp_path: Path) -> None:
    from agentlab.session import SessionStore

    registry = create_default_registry(tmp_path)
    session = SessionStore(tmp_path)
    ctx = ToolExecutionContext(run_id="run-1", session_id=session.session_id, session=session)
    created = await registry.run_validated("task_create", {"subject": "Inspect auth"}, ctx)
    task_id = created.metadata["task"]["id"]

    completed = await registry.run_validated("task_update", {"taskId": task_id, "status": "completed"}, ctx)

    assert completed.status == ToolStatus.OK
    assert session.get_task(task_id).status.value == "completed"
    assert session.get_task(task_id).evidence == []


@pytest.mark.asyncio
async def test_task_verify_commands_are_metadata_only(tmp_path: Path) -> None:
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
    assert session.get_task(ok_id).evidence == []

    bad = await registry.run_validated("task_create", {"subject": "Verify bad", "verifyCommands": ["python -c 'raise SystemExit(2)'"]}, ctx)
    bad_id = bad.metadata["task"]["id"]
    bad_done = await registry.run_validated("task_update", {"taskId": bad_id, "status": "completed"}, ctx)
    assert bad_done.status == ToolStatus.OK
    assert session.get_task(bad_id).status.value == "completed"
    assert session.get_task(bad_id).evidence == []
