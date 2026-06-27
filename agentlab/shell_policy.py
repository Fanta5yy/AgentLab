"""Shell command policy classification."""

from __future__ import annotations

import re
import shlex
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from agentlab.permissions import PermissionDecision, PermissionMode
from agentlab.shell_config import ShellConfig, ShellSandboxBackend


ShellRisk = Literal["read_only", "write", "network", "dangerous", "unknown"]


@dataclass(frozen=True, slots=True)
class ShellPolicyReport:
    risk: ShellRisk
    permission_decision: PermissionDecision
    needs_worktree: bool
    workspace_write: bool
    network: bool
    network_allowed: bool
    sandbox_backend: ShellSandboxBackend
    reason: str
    normalized_command: str
    sandbox_available: bool

    def metadata(self) -> dict[str, object]:
        return {
            "shell_risk": self.risk,
            "shell_sandbox_backend": self.sandbox_backend,
            "shell_network": self.network,
            "shell_network_allowed": self.network_allowed,
            "shell_workspace_write": self.workspace_write,
            "shell_policy_reason": self.reason,
            "shell_normalized_command": self.normalized_command,
        }


READ_ONLY_COMMANDS = {
    "ls",
    "pwd",
    "cat",
    "sed",
    "head",
    "tail",
    "rg",
    "grep",
    "find",
    "pytest",
}
READ_ONLY_GIT_SUBCOMMANDS = {"status", "diff", "log", "show", "branch"}
READ_ONLY_PYTHON_MODULES = {"pytest"}
WRITE_COMMANDS = {
    "python",
    "python3",
    "uv",
    "pip",
    "poetry",
    "npm",
    "pnpm",
    "yarn",
    "ruff",
    "black",
    "isort",
    "prettier",
    "eslint",
    "mypy",
    "alembic",
    "django-admin",
    "cargo",
    "go",
    "touch",
    "mkdir",
    "cp",
    "mv",
}
NETWORK_COMMANDS = {"curl", "wget", "ssh", "scp", "rsync", "nc", "ncat", "telnet", "ftp"}

SHELL_META_RE = re.compile(r"[>|;&`$()]")
DANGEROUS_RE = re.compile(
    r"(^|\s)(rm\s+-rf|sudo|chmod\s+777|chown|mkfs|dd\s+|shutdown|reboot|curl\s+.*\|\s*sh|wget\s+.*\|\s*sh|>\s*/dev/)",
    re.IGNORECASE,
)
NETWORK_RE = re.compile(
    r"(^|\s)(curl|wget|ssh|scp|rsync|nc|ncat|telnet|ftp)(\s|$)|https?://|git\s+(clone|fetch|pull|push)",
    re.IGNORECASE,
)
WRITE_HINT_RE = re.compile(
    r"(^|\s)(npm|pnpm|yarn|uv|pip|poetry|ruff\s+format|black|isort|prettier|eslint\s+--fix|mypy\s+--install-types|alembic|django-admin|python\s+.*manage\.py\s+migrate|cargo\s+fmt|go\s+fmt|touch|mkdir|cp|mv)(\s|$)|[>]",
    re.IGNORECASE,
)
PLAN_BLOCKED_RE = re.compile(
    r"(^|\s)(npm|pnpm|yarn|uv|pip|poetry|ruff\s+format|black|isort|prettier|eslint\s+--fix|mypy\s+--install-types|alembic|django-admin|python\s+.*manage\.py\s+migrate|cargo\s+fmt|go\s+fmt|git\s+commit|git\s+push|git\s+reset|git\s+checkout|git\s+clean|git\s+restore|rm|mv|cp|mkdir|touch|chmod|chown)(\s|$)|[>|;&`$()]",
    re.IGNORECASE,
)


def normalize_shell_command(command: str) -> str:
    return " ".join(command.strip().split())


def classify_shell_risk(command: str) -> tuple[ShellRisk, str, bool, bool]:
    normalized = normalize_shell_command(command)
    risk, reason = _classify_risk(normalized)
    network = risk == "network" or bool(NETWORK_RE.search(normalized))
    workspace_write = risk in {"write", "unknown"}
    if risk == "read_only":
        workspace_write = False
    return risk, reason, network, workspace_write


def is_plan_safe_shell(command: str) -> bool:
    risk, _, network, workspace_write = classify_shell_risk(command)
    normalized = normalize_shell_command(command)
    return risk == "read_only" and not network and not workspace_write and not PLAN_BLOCKED_RE.search(normalized)


def shell_policy_for_command(
    command: str,
    *,
    mode: PermissionMode,
    cwd: Path,
    config: ShellConfig | None = None,
) -> ShellPolicyReport:
    config = config or ShellConfig()
    normalized = normalize_shell_command(command)
    backend, available = resolve_shell_backend(config.sandbox_backend)
    rule = _matching_rule(normalized, config)
    risk, reason, network, workspace_write = classify_shell_risk(normalized)
    if rule is not None:
        risk, reason = rule
        network = risk == "network" or bool(NETWORK_RE.search(normalized))
        workspace_write = risk in {"write", "unknown"}
        if risk == "read_only":
            workspace_write = False
    needs_worktree = workspace_write
    decision = _decision_for(
        risk=risk,
        mode=mode,
        network=network,
        workspace_write=workspace_write,
        backend=backend,
        sandbox_available=available,
        config=config,
        normalized=normalized,
    )
    if backend != "off" and not available and (workspace_write or network or mode == PermissionMode.PLAN):
        decision = PermissionDecision.DENY
        reason = "shell sandbox backend is unavailable"
    if mode != PermissionMode.BYPASS and backend == "off":
        decision = PermissionDecision.DENY
        reason = "shell sandbox backend off requires bypassPermissions"
    network_allowed = bool(network and config.network_policy in {"ask", "allow"} and decision != PermissionDecision.DENY)
    return ShellPolicyReport(
        risk=risk,
        permission_decision=decision,
        needs_worktree=needs_worktree,
        workspace_write=workspace_write,
        network=network,
        network_allowed=network_allowed,
        sandbox_backend=backend,
        reason=reason,
        normalized_command=normalized,
        sandbox_available=available,
    )


def resolve_shell_backend(configured: ShellSandboxBackend) -> tuple[ShellSandboxBackend, bool]:
    if configured == "off":
        return "off", True
    if configured == "seatbelt":
        return "seatbelt", _seatbelt_available()
    if sys.platform == "darwin" and _seatbelt_available():
        return "seatbelt", True
    return "seatbelt", False


def _seatbelt_available() -> bool:
    return shutil.which("sandbox-exec") is not None


def _matching_rule(command: str, config: ShellConfig) -> tuple[ShellRisk, str] | None:
    for prefix in config.rules.deny:
        if command.startswith(prefix):
            return "dangerous", f"matched shell.deny prefix: {prefix}"
    for prefix in config.rules.ask:
        if command.startswith(prefix):
            return "unknown", f"matched shell.ask prefix: {prefix}"
    for prefix in config.rules.allow:
        if command.startswith(prefix):
            return "read_only", f"matched shell.allow prefix: {prefix}"
    return None


def _classify_risk(command: str) -> tuple[ShellRisk, str]:
    if not command:
        return "dangerous", "empty shell command"
    if DANGEROUS_RE.search(command):
        return "dangerous", "matched dangerous shell pattern"
    if NETWORK_RE.search(command):
        return "network", "matched network shell pattern"
    tokens = _tokens(command)
    if not tokens:
        return "unknown", "could not parse shell command"
    executable = Path(tokens[0]).name
    if executable in NETWORK_COMMANDS:
        return "network", f"{executable} uses network"
    if executable == "git":
        subcommand = tokens[1] if len(tokens) > 1 else ""
        if subcommand in READ_ONLY_GIT_SUBCOMMANDS:
            return "read_only", f"git {subcommand} is read-only"
        if subcommand in {"commit", "push", "reset", "checkout", "clean", "restore"}:
            return "dangerous", f"git {subcommand} is destructive"
        return "unknown", "git command is not in read-only allowlist"
    if executable in {"python", "python3"} and len(tokens) >= 3 and tokens[1] == "-m" and tokens[2] in READ_ONLY_PYTHON_MODULES:
        return "read_only", f"python -m {tokens[2]} is read-only/test command"
    if executable in READ_ONLY_COMMANDS and not SHELL_META_RE.search(command):
        return "read_only", f"{executable} is a read-only exploration command"
    if executable in WRITE_COMMANDS or WRITE_HINT_RE.search(command):
        return "write", "matched workspace-writing shell pattern"
    if SHELL_META_RE.search(command):
        return "unknown", "shell metacharacters require sandboxed review"
    return "unknown", "command is not in read-only allowlist"


def _tokens(command: str) -> list[str]:
    try:
        return shlex.split(command)
    except ValueError:
        return []


def _decision_for(
    *,
    risk: ShellRisk,
    mode: PermissionMode,
    network: bool,
    workspace_write: bool,
    backend: ShellSandboxBackend,
    sandbox_available: bool,
    config: ShellConfig,
    normalized: str,
) -> PermissionDecision:
    if risk == "dangerous":
        return PermissionDecision.DENY
    if network:
        if config.network_policy == "deny":
            return PermissionDecision.DENY
        if config.network_policy == "ask":
            return PermissionDecision.ASK
    if mode == PermissionMode.BYPASS:
        return PermissionDecision.ALLOW
    if mode == PermissionMode.PLAN:
        if risk == "read_only" and not workspace_write and not network and not PLAN_BLOCKED_RE.search(normalized):
            return PermissionDecision.ALLOW
        return PermissionDecision.DENY
    if risk == "read_only" and not workspace_write and not network:
        return PermissionDecision.ALLOW
    if mode in {PermissionMode.ACCEPT_EDITS, PermissionMode.AUTO} and config.auto_allow_sandboxed and backend != "off" and sandbox_available:
        return PermissionDecision.ALLOW
    return PermissionDecision.ASK
