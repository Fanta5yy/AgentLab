from __future__ import annotations

from pathlib import Path

import pytest

from agentlab.tools.base import ToolAnnotations
from agentlab.permissions import (
    PermissionAction,
    PermissionDecision,
    PermissionMode,
    classify_shell_command,
    classify_plan_shell_command,
    decide_tool_permission,
    decide_tool_permission_outcome,
    resolve_workspace_path,
)
from agentlab.core.models import AgentRunConfig
from agentlab.shell_config import ShellRuleConfig, load_shell_config
from agentlab.permissions import shell_policy_report


def test_permission_mode_cycles_through_interactive_modes() -> None:
    mode = PermissionMode.ASK
    mode = mode.next_interactive()
    assert mode == PermissionMode.PLAN
    mode = mode.next_interactive()
    assert mode == PermissionMode.AUTO
    mode = mode.next_interactive()
    assert mode == PermissionMode.ASK


def test_path_guard_blocks_workspace_escape(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        resolve_workspace_path(tmp_path, "../outside.txt")


def test_default_write_asks_but_read_allows(tmp_path: Path) -> None:
    assert (
        decide_tool_permission(
            mode=PermissionMode.ASK,
            tool_name="read_file",
            arguments={"path": "README.md"},
            cwd=tmp_path,
        )
        == PermissionDecision.ALLOW
    )
    assert (
        decide_tool_permission(
            mode=PermissionMode.ASK,
            tool_name="read_tool_result",
            arguments={"path": "tool-results/read.txt"},
            cwd=tmp_path,
        )
        == PermissionDecision.ALLOW
    )
    assert (
        decide_tool_permission(
            mode=PermissionMode.ASK,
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
            tool_name="spawn_subagent",
            tool_annotations=ToolAnnotations(read_only=True, side_effects=False),
            arguments={"task": "inspect"},
            cwd=tmp_path,
        )
        == PermissionDecision.ALLOW
    )


def test_plan_only_tools_denied_outside_plan(tmp_path: Path) -> None:
    assert (
        decide_tool_permission(
            mode=PermissionMode.ASK,
            tool_name="propose_plan",
            tool_annotations=ToolAnnotations(read_only=True, side_effects=False),
            arguments={"title": "Plan"},
            cwd=tmp_path,
        )
        == PermissionDecision.DENY
    )


def test_mcp_tools_are_available_in_all_modes_and_follow_annotations(tmp_path: Path) -> None:
    assert (
        decide_tool_permission(
            mode=PermissionMode.ASK,
            tool_name="mcp_list_tools",
            tool_annotations=ToolAnnotations(read_only=True, side_effects=False),
            arguments={},
            cwd=tmp_path,
        )
        == PermissionDecision.ALLOW
    )
    assert (
        decide_tool_permission(
            mode=PermissionMode.ASK,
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
    assert (
        decide_tool_permission(
            mode=PermissionMode.ASK,
            tool_name="mcp__github__create_issue",
            tool_annotations=ToolAnnotations(read_only=False, side_effects=True),
            arguments={},
            cwd=tmp_path,
        )
        == PermissionDecision.ASK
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


def test_shell_policy_mode_semantics(tmp_path: Path) -> None:
    assert shell_policy_report(command="rg hello .", mode=PermissionMode.PLAN, cwd=tmp_path).permission_decision == PermissionDecision.ALLOW
    assert shell_policy_report(command="npm install", mode=PermissionMode.PLAN, cwd=tmp_path).permission_decision == PermissionDecision.DENY
    assert shell_policy_report(command="git reset --hard", mode=PermissionMode.PLAN, cwd=tmp_path).permission_decision == PermissionDecision.DENY

    default_report = shell_policy_report(command="python -c 'open(\"x\", \"w\").write(\"x\")'", mode=PermissionMode.ASK, cwd=tmp_path)
    assert default_report.permission_decision == PermissionDecision.ASK
    assert default_report.needs_worktree

    auto_report = shell_policy_report(command="python -c 'open(\"x\", \"w\").write(\"x\")'", mode=PermissionMode.AUTO, cwd=tmp_path)
    if auto_report.sandbox_available:
        assert auto_report.permission_decision == PermissionDecision.ALLOW
    else:
        assert auto_report.permission_decision == PermissionDecision.DENY

    network_config = AgentRunConfig(shell_network_policy="ask")
    assert shell_policy_report(command="curl https://example.com", mode=PermissionMode.AUTO, cwd=tmp_path, run_config=network_config).permission_decision == PermissionDecision.ASK
    dont_ask_report = shell_policy_report(command="curl https://example.com", mode=PermissionMode.AUTO, cwd=tmp_path, run_config=network_config)
    assert dont_ask_report.permission_decision == PermissionDecision.ASK


def test_shell_policy_structured_outcomes(tmp_path: Path) -> None:
    plan_install = shell_policy_report(command="npm install", mode=PermissionMode.PLAN, cwd=tmp_path)
    assert plan_install.outcome.action == PermissionAction.BLOCKED_BY_MODE
    assert "read-only" in plan_install.outcome.agent_instruction

    dangerous = shell_policy_report(command="rm -rf /", mode=PermissionMode.ASK, cwd=tmp_path)
    assert dangerous.outcome.action == PermissionAction.HARD_DENY
    assert dangerous.outcome.safer_alternative

    network_denied = shell_policy_report(command="curl https://example.com", mode=PermissionMode.ASK, cwd=tmp_path, run_config=AgentRunConfig(shell_network_policy="deny"))
    assert network_denied.outcome.action == PermissionAction.BLOCKED_BY_SANDBOX

    ask_install = shell_policy_report(command="npm install", mode=PermissionMode.ASK, cwd=tmp_path)
    assert ask_install.outcome.action == PermissionAction.REVIEW_REQUIRED

    auto_pytest = shell_policy_report(command="pytest", mode=PermissionMode.AUTO, cwd=tmp_path)
    assert auto_pytest.outcome.action == PermissionAction.ALLOW


def test_write_outcome_distinguishes_sensitive_paths(tmp_path: Path) -> None:
    outcome = decide_tool_permission_outcome(
        mode=PermissionMode.AUTO,
        tool_name="write_file",
        arguments={"path": ".env", "content": "SECRET=1"},
        cwd=tmp_path,
    )
    assert outcome.action == PermissionAction.REVIEW_REQUIRED
    assert "sensitive" in outcome.reason
    assert outcome.metadata["sensitive_path"] is True

    normal = decide_tool_permission_outcome(
        mode=PermissionMode.AUTO,
        tool_name="write_file",
        arguments={"path": "hello.py", "content": "x"},
        cwd=tmp_path,
    )
    assert normal.action == PermissionAction.ALLOW


def test_shell_rules_override_builtin_classifier(tmp_path: Path) -> None:
    config = AgentRunConfig(
        shell_rules=ShellRuleConfig(allow=["npm run lint"], ask=["rg secret"], deny=["pytest"]),
    )
    assert shell_policy_report(command="pytest", mode=PermissionMode.ASK, cwd=tmp_path, run_config=config).permission_decision == PermissionDecision.DENY
    assert shell_policy_report(command="rg secret .", mode=PermissionMode.ASK, cwd=tmp_path, run_config=config).permission_decision == PermissionDecision.ASK
    assert shell_policy_report(command="npm run lint", mode=PermissionMode.ASK, cwd=tmp_path, run_config=config).permission_decision == PermissionDecision.ALLOW


def test_load_shell_config_precedence(tmp_path: Path) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    (home / ".agentlab").mkdir(parents=True)
    (project / ".agentlab").mkdir(parents=True)
    (home / ".agentlab" / "config.toml").write_text('[shell]\nallow=["rg"]\nnetwork_policy="ask"\n', encoding="utf-8")
    (project / "agentlab.toml").write_text('[shell]\nask=["pytest"]\nsandbox_backend="seatbelt"\n', encoding="utf-8")
    (project / ".agentlab" / "local.toml").write_text('[shell]\ndeny=["curl"]\nnetwork_policy="deny"\n', encoding="utf-8")

    config = load_shell_config(project, home=home)

    assert config.sandbox_backend == "seatbelt"
    assert config.network_policy == "deny"
    assert config.rules.allow == ["rg"]
    assert config.rules.ask == ["pytest"]
    assert config.rules.deny == ["curl"]


def test_shell_config_rejects_off_backend(tmp_path: Path) -> None:
    home = tmp_path / "home"
    project = tmp_path / "project"
    project.mkdir()
    (project / "agentlab.toml").write_text('[shell]\nsandbox_backend="off"\n', encoding="utf-8")

    with pytest.raises(ValueError, match="unsupported shell sandbox backend"):
        load_shell_config(project, home=home)
