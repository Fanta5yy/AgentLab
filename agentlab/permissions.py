"""Permission modes and local safety policy."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any


class PermissionMode(StrEnum):
    ASK = "ask"
    PLAN = "plan"
    AUTO = "auto"

    def next_interactive(self) -> "PermissionMode":
        order = [
            PermissionMode.ASK,
            PermissionMode.PLAN,
            PermissionMode.AUTO,
        ]
        try:
            index = order.index(self)
        except ValueError:
            return PermissionMode.ASK
        return order[(index + 1) % len(order)]


class PermissionDecision(StrEnum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


class PermissionAction(StrEnum):
    ALLOW = "allow"
    REVIEW_REQUIRED = "review_required"
    HARD_DENY = "hard_deny"
    BLOCKED_BY_MODE = "blocked_by_mode"
    BLOCKED_BY_SANDBOX = "blocked_by_sandbox"


class PermissionRisk(StrEnum):
    READ_ONLY = "read_only"
    WORKSPACE_WRITE = "workspace_write"
    NETWORK = "network"
    INSTALL = "install"
    MIGRATION = "migration"
    EXTERNAL_SIDE_EFFECT = "external_side_effect"
    DANGEROUS = "dangerous"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class PermissionOutcome:
    action: PermissionAction
    reason: str
    agent_instruction: str = ""
    user_explanation: str = ""
    safer_alternative: str = ""
    risk: PermissionRisk = PermissionRisk.UNKNOWN
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def decision(self) -> PermissionDecision:
        if self.action == PermissionAction.ALLOW:
            return PermissionDecision.ALLOW
        if self.action == PermissionAction.REVIEW_REQUIRED:
            return PermissionDecision.ASK
        return PermissionDecision.DENY

    def metadata_dict(self) -> dict[str, Any]:
        return {
            "permission_action": self.action.value,
            "permission_risk": self.risk.value,
            "permission_reason": self.reason,
            "agent_instruction": self.agent_instruction,
            "user_explanation": self.user_explanation,
            "safer_alternative": self.safer_alternative,
            **self.metadata,
        }


def _outcome(
    action: PermissionAction,
    reason: str,
    *,
    risk: PermissionRisk = PermissionRisk.UNKNOWN,
    agent_instruction: str = "",
    user_explanation: str = "",
    safer_alternative: str = "",
    metadata: dict[str, Any] | None = None,
) -> PermissionOutcome:
    return PermissionOutcome(
        action=action,
        reason=reason,
        risk=risk,
        agent_instruction=agent_instruction,
        user_explanation=user_explanation or reason,
        safer_alternative=safer_alternative,
        metadata=metadata or {},
    )


READ_TOOLS = {
    "read_file",
    "read_tool_result",
    "list_dir",
    "search_text",
    "glob_files",
    "spawn_subagent",
    "spawn_parallel_subagents",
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

    return decide_tool_permission_outcome(
        mode=mode,
        tool_name=tool_name,
        tool_annotations=tool_annotations,
        arguments=arguments,
        cwd=cwd,
        run_config=run_config,
    ).decision


def decide_tool_permission_outcome(
    *,
    mode: PermissionMode,
    tool_name: str,
    tool_annotations: object | None = None,
    arguments: dict,
    cwd: Path,
    run_config: object | None = None,
) -> PermissionOutcome:
    """Return a structured permission outcome for tool execution."""

    read_only = bool(getattr(tool_annotations, "read_only", tool_name in READ_TOOLS))
    side_effects = bool(getattr(tool_annotations, "side_effects", tool_name not in READ_TOOLS))

    if tool_name in PLAN_ONLY_TOOLS and mode != PermissionMode.PLAN:
        return _outcome(
            PermissionAction.BLOCKED_BY_MODE,
            f"{tool_name} is only available in plan mode",
            risk=PermissionRisk.READ_ONLY,
            agent_instruction="Use this planning tool only after switching to plan mode.",
            safer_alternative="Reply normally or switch to plan mode before asking planning questions.",
        )
    if mode == PermissionMode.PLAN and tool_name in SHELL_TOOLS:
        return shell_policy_report(
            command=str(arguments.get("command", "")),
            mode=mode,
            cwd=cwd,
            run_config=run_config,
        ).outcome
    if mode == PermissionMode.PLAN and side_effects:
        return _outcome(
            PermissionAction.BLOCKED_BY_MODE,
            f"{tool_name} has side effects and cannot run in plan mode",
            risk=PermissionRisk.WORKSPACE_WRITE,
            agent_instruction="Stay in read-only exploration. Propose a plan instead of modifying files or external state.",
            safer_alternative="Use read_file, search_text, glob_files, list_dir, or propose_plan.",
        )
    if read_only:
        return _outcome(PermissionAction.ALLOW, f"{tool_name} is read-only", risk=PermissionRisk.READ_ONLY)
    if tool_name in WRITE_TOOLS:
        path_value = arguments.get("path")
        if not path_value:
            return _outcome(
                PermissionAction.HARD_DENY,
                f"{tool_name} requires a workspace path",
                risk=PermissionRisk.UNKNOWN,
                agent_instruction="Call the tool again with an explicit workspace-relative path.",
            )
        try:
            resolved = resolve_workspace_path(cwd, path_value)
        except ValueError:
            return _outcome(
                PermissionAction.HARD_DENY,
                f"path escapes workspace: {path_value}",
                risk=PermissionRisk.DANGEROUS,
                agent_instruction="Do not write outside the workspace. Choose a path under the project root.",
                safer_alternative="Write to a workspace-relative path.",
            )
        if is_sensitive_path(resolved, cwd):
            return _outcome(
                PermissionAction.REVIEW_REQUIRED,
                f"{path_value} is sensitive and requires explicit review",
                risk=PermissionRisk.WORKSPACE_WRITE,
                user_explanation=f"{tool_name} wants to modify a sensitive path: {path_value}",
                agent_instruction="Explain why this sensitive path must change and wait for user approval.",
                safer_alternative="Prefer editing a non-sensitive project file or asking the user to make the sensitive change manually.",
                metadata={"sensitive_path": True, "path": str(path_value)},
            )
        if mode == PermissionMode.AUTO:
            return _outcome(PermissionAction.ALLOW, f"{tool_name} writes a normal workspace file in auto mode", risk=PermissionRisk.WORKSPACE_WRITE)
        return _outcome(
            PermissionAction.REVIEW_REQUIRED,
            f"{tool_name} writes a workspace file",
            risk=PermissionRisk.WORKSPACE_WRITE,
            user_explanation=f"{tool_name} wants to modify {path_value}",
            agent_instruction="Wait for user approval before changing workspace files.",
        )

    if tool_name in SHELL_TOOLS:
        return shell_policy_report(
            command=str(arguments.get("command", "")),
            mode=mode,
            cwd=cwd,
            run_config=run_config,
        ).outcome

    return _outcome(
        PermissionAction.REVIEW_REQUIRED,
        f"{tool_name} is not classified as read-only",
        risk=PermissionRisk.UNKNOWN,
        user_explanation=f"{tool_name} may have side effects and requires review.",
        agent_instruction="Wait for review before using unclassified tools.",
    )


def shell_policy_report(*, command: str, mode: PermissionMode, cwd: Path, run_config: object | None = None):
    from agentlab.shell_config import shell_config_from_run_config
    from agentlab.shell_policy import shell_policy_for_command

    return shell_policy_for_command(command, mode=mode, cwd=cwd, config=shell_config_from_run_config(run_config))
