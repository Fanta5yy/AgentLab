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


READ_TOOLS = {"read_file", "list_dir", "search_text"}
WRITE_TOOLS = {"edit_file", "write_file"}
SHELL_TOOLS = {"run_shell"}

SAFE_SHELL_RE = re.compile(r"^(ls|pwd|cat|sed|head|tail|rg|grep|find|git status|git diff|python -m pytest|pytest)(\s|$)")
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
    if DANGEROUS_SHELL_RE.search(command):
        return PermissionDecision.DENY
    if SAFE_SHELL_RE.search(command.strip()):
        return PermissionDecision.ALLOW
    return PermissionDecision.ASK


def decide_tool_permission(
    *,
    mode: PermissionMode,
    tool_name: str,
    arguments: dict,
    cwd: Path,
) -> PermissionDecision:
    """Classify whether a tool can run immediately, needs approval, or is denied."""

    if mode == PermissionMode.PLAN and tool_name not in READ_TOOLS:
        return PermissionDecision.DENY
    if tool_name in READ_TOOLS:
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
        command = str(arguments.get("command", ""))
        shell_decision = classify_shell_command(command)
        if shell_decision == PermissionDecision.DENY:
            return PermissionDecision.DENY
        if mode in {PermissionMode.ACCEPT_EDITS, PermissionMode.AUTO} and shell_decision == PermissionDecision.ALLOW:
            return PermissionDecision.ALLOW
        return PermissionDecision.ASK

    return PermissionDecision.ASK

