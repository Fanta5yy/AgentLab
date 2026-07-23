"""Shell command policy classification."""

from __future__ import annotations

import re
import shlex
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from agentlab.permissions import PermissionAction, PermissionDecision, PermissionMode, PermissionOutcome, PermissionRisk
from agentlab.shell_config import ShellConfig, ShellSandboxBackend


ShellRisk = Literal["read_only", "verification", "workspace_write", "format_or_fix", "dependency_install", "migration", "network", "external_side_effect", "dangerous", "unknown"]


@dataclass(frozen=True, slots=True)
class ShellPolicyReport:
    risk: ShellRisk
    permission_decision: PermissionDecision
    outcome: PermissionOutcome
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
            **self.outcome.metadata_dict(),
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
WORKSPACE_WRITE_COMMANDS = {
    "python",
    "python3",
    "cargo",
    "go",
    "touch",
    "mkdir",
    "cp",
    "mv",
    "rm",
    "rmdir",
}
NETWORK_COMMANDS = {"curl", "wget", "ssh", "scp", "rsync", "nc", "ncat", "telnet", "ftp"}
INSTALL_COMMANDS = {"npm", "pnpm", "yarn", "uv", "pip", "poetry"}
FORMAT_COMMANDS = {"ruff", "black", "isort", "prettier", "eslint", "mypy", "cargo", "go"}
MIGRATION_COMMANDS = {"alembic", "django-admin"}

SHELL_META_RE = re.compile(r"[>|;&`$()]")
COMPLEX_SHELL_RE = re.compile(r"<<|\n")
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
INSTALL_RE = re.compile(r"(^|\s)(npm|pnpm|yarn)\s+(install|add|update|upgrade)|(^|\s)(uv|pip|poetry)\s+(add|install|sync|update|lock)(\s|$)", re.IGNORECASE)
FORMAT_RE = re.compile(r"(^|\s)(ruff\s+format|ruff\s+check\s+.*--fix|black|isort|prettier|eslint\s+--fix|cargo\s+fmt|go\s+fmt)(\s|$)", re.IGNORECASE)
MIGRATION_RE = re.compile(r"(^|\s)(alembic|django-admin)|python\s+.*manage\.py\s+migrate", re.IGNORECASE)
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
    workspace_write = _risk_writes_workspace(risk)
    if risk == "read_only":
        workspace_write = False
    return risk, reason, network, workspace_write


def is_plan_safe_shell(command: str) -> bool:
    risk, _, network, workspace_write = classify_shell_risk(command)
    normalized = normalize_shell_command(command)
    if risk == "verification":
        return not network
    return risk == "read_only" and not network and not workspace_write and not PLAN_BLOCKED_RE.search(normalized)


def shell_policy_for_command(
    command: str,
    *,
    mode: PermissionMode,
    cwd: Path,
    config: ShellConfig | None = None,
) -> ShellPolicyReport:
    config = config or ShellConfig()
    mode = PermissionMode.normalize(mode)
    normalized = normalize_shell_command(command)
    backend, available = resolve_shell_backend(config.sandbox_backend)
    rule = _matching_rule(normalized, config)
    risk, reason, network, workspace_write = classify_shell_risk(normalized)
    if rule is not None:
        risk, reason = rule
        network = risk == "network" or bool(NETWORK_RE.search(normalized))
        workspace_write = _risk_writes_workspace(risk)
        if risk == "read_only":
            workspace_write = False
    needs_worktree = workspace_write
    outcome = _outcome_for(
        risk=risk,
        mode=mode,
        network=network,
        workspace_write=workspace_write,
        backend=backend,
        sandbox_available=available,
        config=config,
        normalized=normalized,
    )
    decision = outcome.decision
    if not available and risk == "verification":
        outcome = _shell_outcome(
            PermissionAction.REVIEW_REQUIRED,
            "verification command needs review because the shell sandbox is unavailable",
            risk=risk,
            agent_instruction="Explain that this test would run without the OS shell sandbox and wait for explicit review.",
            safer_alternative="Use read-only inspection or ask the user to run the test manually.",
        )
        decision = PermissionDecision.ASK
        reason = outcome.reason
    elif not available and (workspace_write or network):
        outcome = _shell_outcome(
            PermissionAction.BLOCKED_BY_SANDBOX,
            "shell sandbox backend is unavailable",
            risk=risk,
            agent_instruction="Do not retry the same shell command. Use read-only tools or explain that the local shell sandbox is unavailable.",
            safer_alternative="Use read_file/search_text/glob_files, or ask the user to run the command manually.",
        )
        decision = PermissionDecision.DENY
        reason = outcome.reason
    network_allowed = bool(network and config.network_policy in {"ask", "allow"} and decision != PermissionDecision.DENY)
    return ShellPolicyReport(
        risk=risk,
        permission_decision=decision,
        outcome=outcome,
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
    if INSTALL_RE.search(command):
        return "dependency_install", "matched dependency install shell pattern"
    if MIGRATION_RE.search(command):
        return "migration", "matched migration shell pattern"
    if FORMAT_RE.search(command):
        return "format_or_fix", "matched format/fix shell pattern"
    if COMPLEX_SHELL_RE.search(command):
        return "unknown", "complex shell syntax requires review"
    if _is_verification_command(command):
        return "verification", "sandboxed test verification command"
    tokens = _tokens(command)
    if not tokens:
        return "unknown", "could not parse shell command"
    executable = Path(tokens[0]).name
    if executable in NETWORK_COMMANDS:
        return "network", f"{executable} uses network"
    if executable in INSTALL_COMMANDS:
        return "dependency_install", f"{executable} can install or update dependencies"
    if executable in MIGRATION_COMMANDS:
        return "migration", f"{executable} can run migrations"
    if executable in FORMAT_COMMANDS:
        return "format_or_fix", f"{executable} can modify files"
    if executable == "git":
        subcommand = tokens[1] if len(tokens) > 1 else ""
        if subcommand in READ_ONLY_GIT_SUBCOMMANDS:
            return "read_only", f"git {subcommand} is read-only"
        if subcommand in {"commit", "push", "reset", "checkout", "clean", "restore"}:
            return "dangerous", f"git {subcommand} is destructive"
        return "unknown", "git command is not in read-only allowlist"
    if executable in {"python", "python3"} and len(tokens) >= 3 and tokens[1] == "-m" and tokens[2] in READ_ONLY_PYTHON_MODULES:
        return "read_only", f"python -m {tokens[2]} is read-only/test command"
    if executable == "sed" and any(token == "-i" or token.startswith("-i") for token in tokens[1:]):
        return "workspace_write", "sed -i can modify files"
    if executable in READ_ONLY_COMMANDS and not SHELL_META_RE.search(command):
        return "read_only", f"{executable} is a read-only exploration command"
    if executable in WORKSPACE_WRITE_COMMANDS or WRITE_HINT_RE.search(command):
        return "workspace_write", "matched workspace-writing shell pattern"
    if SHELL_META_RE.search(command):
        return "unknown", "shell metacharacters require sandboxed review"
    return "unknown", "command is not in read-only allowlist"


def _risk_writes_workspace(risk: ShellRisk) -> bool:
    """Whether a command needs an isolated writable worktree.

    Test runners create caches and temporary files even when their intended
    effect is verification.  They therefore get a worktree and Seatbelt write
    permission, but remain a separately classified, narrow command family.
    """

    return risk in {"verification", "workspace_write", "format_or_fix", "dependency_install", "migration", "unknown"}


def _is_verification_command(command: str) -> bool:
    """Accept only a small, composable pytest command grammar.

    ``shlex`` alone cannot tell a harmless stderr redirect from an output
    redirect or a second shell command.  Keep the grammar deliberately small:
    pytest invocations may be chained with ``&&``/``||`` and may redirect
    stderr to stdout, but cannot use a pipe, command substitution, or write a
    named output file.
    """

    if not command or any(marker in command for marker in ("`", "$", ";", "\n", "<<")):
        return False
    if re.search(r"(?<!\|)\|(?!\|)", command):
        return False
    if re.search(r">(?!&)|(?:^|\s)1>&", command):
        return False
    segments = [part.strip() for part in re.split(r"\s*(?:&&|\|\|)\s*", command) if part.strip()]
    return bool(segments) and all(_is_pytest_segment(segment) for segment in segments)


def _is_pytest_segment(segment: str) -> bool:
    try:
        tokens = shlex.split(segment)
    except ValueError:
        return False
    tokens = [token for token in tokens if token == "2>&1" or token != ""]
    while "2>&1" in tokens:
        tokens.remove("2>&1")
    if not tokens:
        return False
    executable = Path(tokens[0]).name
    if executable == "pytest":
        arguments = tokens[1:]
    elif executable in {"python", "python3"} and tokens[1:3] == ["-m", "pytest"]:
        arguments = tokens[3:]
    elif executable == "uv" and tokens[1:3] == ["run", "pytest"]:
        arguments = tokens[3:]
    else:
        return False
    return all(_is_safe_pytest_argument(argument) for argument in arguments)


def _is_safe_pytest_argument(argument: str) -> bool:
    if argument.startswith("-"):
        return True
    path = Path(argument)
    if path.is_absolute() or ".." in path.parts:
        return False
    return not any(
        part in {".git", ".agentlab", ".claude"} or part.startswith(".env")
        for part in path.parts
    )


def _tokens(command: str) -> list[str]:
    try:
        return shlex.split(command)
    except ValueError:
        return []


def _permission_risk(risk: ShellRisk) -> PermissionRisk:
    return {
        "read_only": PermissionRisk.READ_ONLY,
        "verification": PermissionRisk.WORKSPACE_WRITE,
        "workspace_write": PermissionRisk.WORKSPACE_WRITE,
        "format_or_fix": PermissionRisk.WORKSPACE_WRITE,
        "dependency_install": PermissionRisk.INSTALL,
        "migration": PermissionRisk.MIGRATION,
        "network": PermissionRisk.NETWORK,
        "external_side_effect": PermissionRisk.EXTERNAL_SIDE_EFFECT,
        "dangerous": PermissionRisk.DANGEROUS,
        "unknown": PermissionRisk.UNKNOWN,
    }[risk]


def _shell_outcome(
    action: PermissionAction,
    reason: str,
    *,
    risk: ShellRisk,
    agent_instruction: str = "",
    user_explanation: str = "",
    safer_alternative: str = "",
) -> PermissionOutcome:
    return PermissionOutcome(
        action=action,
        reason=reason,
        risk=_permission_risk(risk),
        agent_instruction=agent_instruction,
        user_explanation=user_explanation or reason,
        safer_alternative=safer_alternative,
        metadata={},
    )


def _outcome_for(
    *,
    risk: ShellRisk,
    mode: PermissionMode,
    network: bool,
    workspace_write: bool,
    backend: ShellSandboxBackend,
    sandbox_available: bool,
    config: ShellConfig,
    normalized: str,
) -> PermissionOutcome:
    if risk == "dangerous":
        return _shell_outcome(
            PermissionAction.HARD_DENY,
            "matched dangerous shell pattern",
            risk=risk,
            agent_instruction="Do not retry this command. Explain the safety issue and choose a safer alternative.",
            safer_alternative="Use read-only inspection, a dry-run command, or ask the user to perform the dangerous operation manually.",
        )
    if network and config.network_policy == "deny":
        return _shell_outcome(
            PermissionAction.BLOCKED_BY_SANDBOX,
            "network access is denied by shell policy",
            risk="network",
            agent_instruction="Do not retry network shell commands. Use local evidence or enable the AgentLab sandbox policy explicitly.",
            safer_alternative="Use local files or an already approved web source.",
        )
    if mode == PermissionMode.BYPASS_PERMISSIONS:
        return _shell_outcome(
            PermissionAction.ALLOW,
            "authorized bypassPermissions mode allows this non-dangerous shell command",
            risk=risk,
        )
    if risk == "verification":
        return _shell_outcome(
            PermissionAction.ALLOW,
            "sandboxed verification command is allowed",
            risk=risk,
            agent_instruction="Run the test in the isolated worktree. Do not replace it with a broader shell command.",
        )
    if mode == PermissionMode.DONT_ASK:
        if risk == "read_only" and not workspace_write and not network:
            return _shell_outcome(PermissionAction.ALLOW, "read-only shell command", risk=risk)
        return _shell_outcome(
            PermissionAction.BLOCKED_BY_MODE,
            "shell command requires review but dontAsk mode cannot prompt",
            risk=risk,
            agent_instruction="Use read-only shell commands or an explicit allow rule in dontAsk mode.",
            safer_alternative="Use rg/git status/git diff/pytest or workspace read tools.",
        )
    if network:
        if config.network_policy == "ask":
            return _shell_outcome(
                PermissionAction.REVIEW_REQUIRED,
                "network access requires review",
                risk="network",
                user_explanation="This shell command may access the network.",
                agent_instruction="Explain why network access is needed and wait for review.",
                safer_alternative="Use local files or read-only tools if possible.",
            )
    if mode == PermissionMode.PLAN:
        if risk == "read_only" and not workspace_write and not network and not PLAN_BLOCKED_RE.search(normalized):
            return _shell_outcome(PermissionAction.ALLOW, "plan-safe read-only shell command", risk=risk)
        return _shell_outcome(
            PermissionAction.BLOCKED_BY_MODE,
            "shell command is not allowed in plan mode",
            risk=risk,
            agent_instruction="Plan mode only allows read-only exploration shell commands. Use read-only tools or propose a plan.",
            safer_alternative="Use rg/git diff/git status/pytest, read_file/search_text, or ExitPlanMode.",
        )
    if risk == "read_only" and not workspace_write and not network:
        return _shell_outcome(PermissionAction.ALLOW, "read-only shell command", risk=risk)
    if mode == PermissionMode.ACCEPT_EDITS:
        if risk == "workspace_write" and _accept_edits_shell_allowed(normalized):
            return _shell_outcome(PermissionAction.ALLOW, "acceptEdits mode allows common in-workspace filesystem shell changes", risk=risk)
        return _shell_outcome(
            PermissionAction.REVIEW_REQUIRED,
            f"{risk} shell command requires review in acceptEdits mode",
            risk=risk,
            user_explanation=f"This shell command is classified as {risk}.",
            agent_instruction="Explain why this shell command is needed and wait for review.",
            safer_alternative="Use edit_file/write_file for normal workspace edits or a read-only command if possible.",
        )
    if mode == PermissionMode.AUTO and config.auto_allow_sandboxed and sandbox_available:
        if risk in {"workspace_write", "format_or_fix"}:
            return _shell_outcome(PermissionAction.ALLOW, "auto mode allows sandbox-contained workspace shell changes", risk=risk)
        if risk in {"dependency_install", "migration", "unknown", "network", "external_side_effect"}:
            return _shell_outcome(
                PermissionAction.REVIEW_REQUIRED,
                f"{risk} shell command requires auto review",
                risk=risk,
                user_explanation=f"This shell command is classified as {risk}.",
                agent_instruction="This command needs review. Prefer a safer local/read-only alternative when possible.",
                safer_alternative="Use existing dependencies, dry-run/read-only commands, or ask the user before proceeding.",
            )
    return _shell_outcome(
        PermissionAction.REVIEW_REQUIRED,
        f"{risk} shell command requires review",
        risk=risk,
        user_explanation=f"This shell command is classified as {risk}.",
        agent_instruction="Explain the purpose and expected effect before waiting for review.",
        safer_alternative="Use a read-only or dry-run command if it would answer the question.",
    )


def _accept_edits_shell_allowed(command: str) -> bool:
    tokens = _tokens(command)
    if not tokens:
        return False
    executable = Path(tokens[0]).name
    if executable not in {"mkdir", "touch", "mv", "cp", "rm", "rmdir", "sed"}:
        return False
    if SHELL_META_RE.search(command):
        return False
    for token in tokens[1:]:
        if token.startswith("-"):
            continue
        if token in {"", ".", "--"}:
            continue
        if "://" in token:
            return False
        path = Path(token)
        parts = path.parts
        if path.is_absolute() or ".." in parts:
            return False
        if any(part in {".git", ".agentlab", ".mcp.json"} or part.startswith(".env") or part.startswith(".claude") or part.endswith(".pem") or part.endswith(".key") for part in parts):
            return False
    return True
