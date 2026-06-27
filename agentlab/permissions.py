"""Permission modes and local safety policy."""

from __future__ import annotations

import re
from enum import StrEnum
from pathlib import Path


class PermissionMode(StrEnum):
    DEFAULT = "default"
    ACCEPT_EDITS = "acceptEdits"
    PLAN = "plan"
    AUTO = "auto"
    BYPASS = "bypassPermissions"

    def next_interactive(self) -> "PermissionMode":
        order = [
            PermissionMode.DEFAULT,
            PermissionMode.ACCEPT_EDITS,
            PermissionMode.PLAN,
            PermissionMode.AUTO,
        ]
        try:
            index = order.index(self)
        except ValueError:
            return PermissionMode.DEFAULT
        return order[(index + 1) % len(order)]


class PermissionDecision(StrEnum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


READ_TOOLS = {
    "read_file",
    "list_dir",
    "search_text",
    "glob_files",
    "dispatch_subagent",
    "dispatch_parallel_subagents",
    "task_create",
    "task_update",
    "task_replan",
    "task_list",
    "task_next",
    "task_get",
}
PLAN_ONLY_TOOLS = {"ask_user_question", "propose_plan"}
WRITE_TOOLS = {"edit_file", "write_file", "batch_replace"}
SHELL_TOOLS = {"run_shell"}

SAFE_SHELL_RE = re.compile(r"^(ls|pwd|cat|sed|head|tail|rg|grep|find|git status|git diff|python -m pytest|pytest)(\s|$)")
PLAN_SAFE_SHELL_RE = re.compile(r"^(pwd|ls|rg|grep|find|git status|git diff|git log|git show|python -m pytest|pytest)(\s|$)")
PLAN_BLOCKED_SHELL_RE = re.compile(
    r"(^|\s)(npm|pnpm|yarn|uv|pip|poetry|ruff\s+format|black|isort|prettier|eslint\s+--fix|mypy\s+--install-types|alembic|django-admin|python\s+.*manage\.py\s+migrate|cargo\s+fmt|go\s+fmt|git\s+commit|git\s+push|git\s+reset|git\s+checkout|git\s+clean|git\s+restore|rm|mv|cp|mkdir|touch|chmod|chown)(\s|$)|[>|;&`$()]",
    re.IGNORECASE,
)
DANGEROUS_SHELL_RE = re.compile(
    r"(^|\s)(rm\s+-rf|sudo|chmod\s+777|chown|mkfs|dd\s+|shutdown|reboot|curl\s+.*\|\s*sh|wget\s+.*\|\s*sh|>\s*/dev/)",
    re.IGNORECASE,
)


SENSITIVE_NAMES = {
    ".git",
    ".agentlab",
    ".ssh",
    "id_rsa",
    "id_ed25519",
}


def resolve_workspace_path(cwd: Path, value: str | Path) -> Path:
    """Resolve a path and ensure it stays under cwd."""

    cwd = cwd.resolve()
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = cwd / candidate
    resolved = candidate.resolve()
    try:
        resolved.relative_to(cwd)
    except ValueError as exc:
        raise ValueError(f"path escapes workspace: {value}") from exc
    return resolved


def is_sensitive_path(path: Path, cwd: Path) -> bool:
    """Return true for files that should not be edited automatically."""

    try:
        relative_parts = path.resolve().relative_to(cwd.resolve()).parts
    except ValueError:
        return True
    for part in relative_parts:
        if part in SENSITIVE_NAMES:
            return True
        if part.startswith(".env"):
            return True
        if part.endswith(".pem") or part.endswith(".key"):
            return True
    return False


def classify_shell_command(command: str) -> PermissionDecision:
    from agentlab.shell_policy import classify_shell_risk

    risk, _, _, _ = classify_shell_risk(command)
    if risk == "dangerous":
        return PermissionDecision.DENY
    if risk == "read_only":
        return PermissionDecision.ALLOW
    return PermissionDecision.ASK


def classify_plan_shell_command(command: str) -> PermissionDecision:
    from agentlab.shell_policy import is_plan_safe_shell

    return PermissionDecision.ALLOW if is_plan_safe_shell(command) else PermissionDecision.DENY


def decide_tool_permission(
    *,
    mode: PermissionMode,
    tool_name: str,
    tool_annotations: object | None = None,
    arguments: dict,
    cwd: Path,
    run_config: object | None = None,
) -> PermissionDecision:
    """Classify whether a tool can run immediately, needs approval, or is denied."""

    read_only = bool(getattr(tool_annotations, "read_only", tool_name in READ_TOOLS))
    side_effects = bool(getattr(tool_annotations, "side_effects", tool_name not in READ_TOOLS))

    if tool_name in PLAN_ONLY_TOOLS and mode != PermissionMode.PLAN:
        return PermissionDecision.DENY
    if mode == PermissionMode.PLAN and tool_name in SHELL_TOOLS:
        return shell_policy_report(
            command=str(arguments.get("command", "")),
            mode=mode,
            cwd=cwd,
            run_config=run_config,
        ).permission_decision
    if mode == PermissionMode.PLAN and side_effects:
        return PermissionDecision.DENY
    if read_only:
        return PermissionDecision.ALLOW
    if mode == PermissionMode.BYPASS:
        return PermissionDecision.ALLOW

    if tool_name in WRITE_TOOLS:
        path_value = arguments.get("path")
        if not path_value:
            return PermissionDecision.DENY
        try:
            resolved = resolve_workspace_path(cwd, path_value)
        except ValueError:
            return PermissionDecision.DENY
        if is_sensitive_path(resolved, cwd):
            return PermissionDecision.ASK
        if mode in {PermissionMode.ACCEPT_EDITS, PermissionMode.AUTO}:
            return PermissionDecision.ALLOW
        return PermissionDecision.ASK

    if tool_name in SHELL_TOOLS:
        return shell_policy_report(
            command=str(arguments.get("command", "")),
            mode=mode,
            cwd=cwd,
            run_config=run_config,
        ).permission_decision

    return PermissionDecision.ASK


def shell_policy_report(*, command: str, mode: PermissionMode, cwd: Path, run_config: object | None = None):
    from agentlab.shell_config import shell_config_from_run_config
    from agentlab.shell_policy import shell_policy_for_command

    return shell_policy_for_command(command, mode=mode, cwd=cwd, config=shell_config_from_run_config(run_config))
