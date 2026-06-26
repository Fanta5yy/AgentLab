from __future__ import annotations

from pathlib import Path

import pytest

from agentlab.tools import ToolStatus, create_default_registry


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
    assert names == {"read_file", "list_dir", "search_text", "glob_files", "delegate_task"}


@pytest.mark.asyncio
async def test_delegate_task_tool_returns_summary(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("hello", encoding="utf-8")
    registry = create_default_registry(tmp_path)
    result = await registry.run_validated("delegate_task", {"task": "inspect workspace"})
    assert result.status == ToolStatus.OK
    assert "explore task: inspect workspace" in result.content
    assert result.metadata and result.metadata["source"] == "explore"
    assert "files_read" in result.metadata
