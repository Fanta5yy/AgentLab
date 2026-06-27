from __future__ import annotations

from pathlib import Path

import pytest

from agentlab.tools.base import ToolAnnotations
from agentlab.permissions import (
    PermissionDecision,
    PermissionMode,
    classify_shell_command,
    classify_plan_shell_command,
    decide_tool_permission,
    resolve_workspace_path,
)


def test_permission_mode_cycles_without_bypass() -> None:
    mode = PermissionMode.DEFAULT
    mode = mode.next_interactive()
    assert mode == PermissionMode.ACCEPT_EDITS
    mode = mode.next_interactive()
    assert mode == PermissionMode.PLAN
    mode = mode.next_interactive()
    assert mode == PermissionMode.AUTO
    mode = mode.next_interactive()
    assert mode == PermissionMode.DEFAULT


def test_path_guard_blocks_workspace_escape(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        resolve_workspace_path(tmp_path, "../outside.txt")


def test_default_write_asks_but_read_allows(tmp_path: Path) -> None:
    assert (
        decide_tool_permission(
            mode=PermissionMode.DEFAULT,
            tool_name="read_file",
            arguments={"path": "README.md"},
            cwd=tmp_path,
        )
        == PermissionDecision.ALLOW
    )
    assert (
        decide_tool_permission(
            mode=PermissionMode.DEFAULT,
            tool_name="write_file",
            arguments={"path": "hello.py"},
            cwd=tmp_path,
        )
        == PermissionDecision.ASK
    )


def test_plan_mode_denies_writes_and_allows_safe_shell(tmp_path: Path) -> None:
    assert (
        decide_tool_permission(
            mode=PermissionMode.PLAN,
            tool_name="write_file",
            tool_annotations=ToolAnnotations(read_only=False, side_effects=True),
            arguments={"path": "hello.py"},
            cwd=tmp_path,
        )
        == PermissionDecision.DENY
    )
    assert (
        decide_tool_permission(
            mode=PermissionMode.PLAN,
            tool_name="run_shell",
            tool_annotations=ToolAnnotations(read_only=False, side_effects=True),
            arguments={"command": "pytest"},
            cwd=tmp_path,
        )
        == PermissionDecision.ALLOW
    )
    assert (
        decide_tool_permission(
            mode=PermissionMode.PLAN,
            tool_name="run_shell",
            tool_annotations=ToolAnnotations(read_only=False, side_effects=True),
            arguments={"command": "npm install"},
            cwd=tmp_path,
        )
        == PermissionDecision.DENY
    )


def test_plan_mode_allows_read_only_annotations(tmp_path: Path) -> None:
    assert (
        decide_tool_permission(
            mode=PermissionMode.PLAN,
            tool_name="dispatch_subagent",
            tool_annotations=ToolAnnotations(read_only=True, side_effects=False),
            arguments={"task": "inspect"},
            cwd=tmp_path,
        )
        == PermissionDecision.ALLOW
    )


def test_plan_only_tools_denied_outside_plan(tmp_path: Path) -> None:
    assert (
        decide_tool_permission(
            mode=PermissionMode.DEFAULT,
            tool_name="propose_plan",
            tool_annotations=ToolAnnotations(read_only=True, side_effects=False),
            arguments={"title": "Plan"},
            cwd=tmp_path,
        )
        == PermissionDecision.DENY
    )


def test_mcp_tools_are_plan_only_and_follow_annotations(tmp_path: Path) -> None:
    assert (
        decide_tool_permission(
            mode=PermissionMode.DEFAULT,
            tool_name="mcp_list_tools",
            tool_annotations=ToolAnnotations(read_only=True, side_effects=False),
            arguments={},
            cwd=tmp_path,
        )
        == PermissionDecision.DENY
    )
    assert (
        decide_tool_permission(
            mode=PermissionMode.PLAN,
            tool_name="mcp__playwright__browser_snapshot",
            tool_annotations=ToolAnnotations(read_only=True, side_effects=False),
            arguments={},
            cwd=tmp_path,
        )
        == PermissionDecision.ALLOW
    )
    assert (
        decide_tool_permission(
            mode=PermissionMode.PLAN,
            tool_name="mcp__github__create_issue",
            tool_annotations=ToolAnnotations(read_only=False, side_effects=True),
            arguments={},
            cwd=tmp_path,
        )
        == PermissionDecision.DENY
    )


def test_shell_classification() -> None:
    assert classify_shell_command("rg hello .") == PermissionDecision.ALLOW
    assert classify_shell_command("python -m pytest") == PermissionDecision.ALLOW
    assert classify_shell_command("npm install") == PermissionDecision.ASK
    assert classify_shell_command("rm -rf /") == PermissionDecision.DENY
    assert classify_plan_shell_command("rg hello .") == PermissionDecision.ALLOW
    assert classify_plan_shell_command("git diff") == PermissionDecision.ALLOW
    assert classify_plan_shell_command("pytest") == PermissionDecision.ALLOW
    assert classify_plan_shell_command("pytest > out.txt") == PermissionDecision.DENY
    assert classify_plan_shell_command("npm install") == PermissionDecision.DENY
