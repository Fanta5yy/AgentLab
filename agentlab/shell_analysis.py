"""Structured Bash analysis shared by permissions, sandboxing, and UI."""

from __future__ import annotations

import re
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse


ShellRisk = Literal[
    "read_only",
    "workspace_write",
    "dependency_install",
    "migration",
    "network",
    "dangerous",
    "unknown",
]

# This classification is deliberately presentation-only. Permission and sandbox
# decisions continue to use ``ShellCommandPlan.risk``; the TUI only needs a
# compact way to describe an already-authorized foreground command.
ShellDisplayCategory = Literal["list", "search", "read", "shell"]

MAX_SECURITY_SUBCOMMANDS = 50

_READ_ONLY = {
    "ls", "pwd", "cat", "head", "tail", "rg", "grep", "find", "printf", "echo",
    "wc", "stat", "file", "strings", "jq", "awk", "cut", "sort", "uniq", "tr",
    "true", "false", ":", "which", "whereis", "tree", "du",
    "yes", "sleep",
}
_DISPLAY_LIST_COMMANDS = {"ls", "tree", "du"}
_DISPLAY_SEARCH_COMMANDS = {"find", "grep", "rg", "ag", "ack", "locate", "which", "whereis"}
_DISPLAY_READ_COMMANDS = {
    "cat",
    "head",
    "tail",
    "less",
    "more",
    "wc",
    "stat",
    "file",
    "strings",
    "jq",
    "awk",
    "cut",
    "sort",
    "uniq",
    "tr",
}
_DISPLAY_NEUTRAL_COMMANDS = {"echo", "printf", "true", "false", ":"}
_WORKSPACE_WRITE = {"touch", "mkdir", "cp", "mv", "rm", "rmdir", "ln", "chmod", "chown", "chgrp", "sed"}
_DEPENDENCY = {"npm", "pnpm", "yarn", "uv", "pip", "pip3", "poetry"}
_MIGRATION = {"alembic", "django-admin"}
_NETWORK = {"curl", "wget", "ssh", "scp", "rsync", "nc", "ncat", "telnet", "ftp"}
_SAFE_WRAPPERS = {"time", "nice", "nohup", "stdbuf", "command", "builtin", "noglob", "timeout"}
_SAFE_ENV_VARS = {
    "CI", "DEBUG", "ENV", "LANG", "LC_ALL", "NODE_ENV", "NO_COLOR", "PYTHONPATH",
    "RUST_BACKTRACE", "TERM", "TZ", "VIRTUAL_ENV",
}
_OPERATORS = ("&&", "||", "|&", "|", ";", "&", "\n")
_URL_RE = re.compile(r"https?://[^\s'\"<>]+", re.IGNORECASE)
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_ROOT_REMOVAL_RE = re.compile(
    r"\brm\s+(?:-[A-Za-z]*r[A-Za-z]*f[A-Za-z]*|-[A-Za-z]*f[A-Za-z]*r[A-Za-z]*)\s+(?:--\s+)?(?:/|~|\$HOME)(?:\s|$)",
    re.IGNORECASE,
)
_REMOTE_SCRIPT_RE = re.compile(
    r"(?:curl|wget)\b[^|]*(?:\||\|&)\s*(?:(?:sudo|command)\s+|env(?:\s+[A-Za-z_][A-Za-z0-9_]*=[^\s]+)*\s+)*(?:sh|bash|zsh)\b",
    re.IGNORECASE | re.DOTALL,
)
_SHELL_SUBSTITUTION_RE = re.compile(r"\$\(|`|<\(|>\(")
_REDIRECT_RE = re.compile(r"(?:\d*>>?|\d*<<?|\d*<>|\d*>&\d+|&>>?)")


@dataclass(frozen=True, slots=True)
class ShellSubcommand:
    text: str
    normalized: str
    executable: str
    argv: tuple[str, ...]
    env_assignments: tuple[str, ...]
    wrappers: tuple[str, ...]
    risk: ShellRisk
    read_only: bool
    network: bool
    workspace_write: bool
    cwd_change: bool
    git_metadata_write: bool


@dataclass(frozen=True, slots=True)
class ShellCommandPlan:
    command: str
    normalized_command: str
    parse_status: Literal["ok", "error", "too_complex"]
    parser_backend: str
    parser_error_code: str
    subcommands: tuple[ShellSubcommand, ...]
    operators: tuple[str, ...]
    pipelines: tuple[str, ...]
    redirects: tuple[str, ...]
    subshells: tuple[str, ...]
    heredocs: tuple[str, ...]
    has_pipeline: bool
    has_subshell: bool
    has_heredoc: bool
    has_command_substitution: bool
    hosts: tuple[str, ...]
    risk: ShellRisk
    read_only: bool
    workspace_write: bool
    network: bool
    dangerous: bool
    unknown: bool
    cwd_change: bool
    external_cwd_change: bool
    git_metadata_write: bool
    external_path_write: bool
    environment_state_change: bool
    semantic_tags: tuple[ShellRisk, ...]

    @property
    def rule_subjects(self) -> tuple[str, ...]:
        return tuple(item.normalized for item in self.subcommands) or (self.normalized_command,)

    def metadata(self) -> dict[str, object]:
        return {
            "shell_parse_status": self.parse_status,
            "shell_parser_backend": self.parser_backend,
            "shell_parser_error_code": self.parser_error_code,
            "shell_subcommands": list(self.rule_subjects),
            "shell_operators": list(self.operators),
            "shell_pipelines": list(self.pipelines),
            "shell_redirects": list(self.redirects),
            "shell_subshells": list(self.subshells),
            "shell_heredocs": list(self.heredocs),
            "shell_hosts": list(self.hosts),
            "shell_has_pipeline": self.has_pipeline,
            "shell_has_subshell": self.has_subshell,
            "shell_has_heredoc": self.has_heredoc,
            "shell_has_command_substitution": self.has_command_substitution,
            "shell_cwd_change": self.cwd_change,
            "shell_external_cwd_change": self.external_cwd_change,
            "shell_git_metadata_write": self.git_metadata_write,
            "shell_external_path_write": self.external_path_write,
            "shell_environment_state_change": self.environment_state_change,
            "shell_semantic_tags": list(self.semantic_tags),
        }


@dataclass(frozen=True, slots=True)
class ShellParserDiagnostic:
    """Stable parser health reported by startup and ``/doctor``."""

    backend: str
    available: bool
    error_code: str = ""


def normalize_shell_command(command: str) -> str:
    return " ".join(command.strip().split())


def shell_parser_diagnostic() -> ShellParserDiagnostic:
    """Probe the same AST backend used for shell authorization without executing Bash."""

    _, status, backend, error_code, _, _ = _parse_commands(":")
    return ShellParserDiagnostic(
        backend=backend,
        available=status == "ok" and not error_code,
        error_code=error_code,
    )


def analyze_shell_command(command: str) -> ShellCommandPlan:
    normalized = normalize_shell_command(command)
    nodes, parse_status, parser_backend, parser_error_code, node_types, syntax = _parse_commands(command)
    if not nodes and normalized:
        nodes = [normalized]
    if len(nodes) > MAX_SECURITY_SUBCOMMANDS:
        nodes = nodes[:MAX_SECURITY_SUBCOMMANDS]
        parse_status = "too_complex"
    subcommands = tuple(_analyze_subcommand(text) for text in nodes if text.strip())
    operators = tuple(syntax["operators"] or (operator for operator in _OPERATORS if operator in command))
    redirects = tuple(syntax["redirects"] or (match.group(0) for match in _REDIRECT_RE.finditer(command)))
    hosts = tuple(sorted({_normalize_host(urlparse(match.group(0)).hostname or "") for match in _URL_RE.finditer(command)} - {""}))
    has_substitution = bool(_SHELL_SUBSTITUTION_RE.search(command))
    dangerous = bool(
        _protected_removal(command, subcommands)
        or _REMOTE_SCRIPT_RE.search(command)
        or _protected_git_control_write(command, subcommands)
    )
    network = bool(hosts or any(item.network for item in subcommands))
    workspace_write = any(item.workspace_write for item in subcommands) or any(token.lstrip().startswith(">") and not token.lstrip().startswith(">&") for token in redirects)
    unknown = parse_status != "ok" or not subcommands or any(item.risk == "unknown" for item in subcommands) or has_substitution
    risk = _aggregate_risk(subcommands, dangerous=dangerous, network=network, workspace_write=workspace_write, unknown=unknown)
    read_only = bool(subcommands) and not dangerous and not network and not workspace_write and not unknown and all(item.read_only for item in subcommands)
    external_path_write = _has_external_path_write(subcommands, redirects)
    environment_state_change = any(item.executable in {"export", "unset", "set", "setopt", "unsetopt", "source", "."} for item in subcommands)
    semantic_tags = tuple(
        tag
        for tag in ("dangerous", "network", "dependency_install", "migration", "workspace_write", "unknown", "read_only")
        if tag == risk or any(item.risk == tag for item in subcommands)
    )
    return ShellCommandPlan(
        command=command,
        normalized_command=normalized,
        parse_status=parse_status,
        parser_backend=parser_backend,
        parser_error_code=parser_error_code,
        subcommands=subcommands,
        operators=operators,
        pipelines=tuple(syntax["pipelines"]),
        redirects=redirects,
        subshells=tuple(syntax["subshells"]),
        heredocs=tuple(syntax["heredocs"]),
        has_pipeline="pipeline" in node_types,
        has_subshell="subshell" in node_types,
        has_heredoc="heredoc_redirect" in node_types or "<<" in command,
        has_command_substitution=has_substitution or "command_substitution" in node_types,
        hosts=hosts,
        risk=risk,
        read_only=read_only,
        workspace_write=workspace_write,
        network=network,
        dangerous=dangerous,
        unknown=unknown,
        cwd_change=any(item.cwd_change for item in subcommands),
        external_cwd_change=any(
            item.cwd_change and item.argv and _is_external_path_token(item.argv[0])
            for item in subcommands
        ),
        git_metadata_write=any(item.git_metadata_write for item in subcommands),
        external_path_write=external_path_write,
        environment_state_change=environment_state_change,
        semantic_tags=semantic_tags,
    )


def classify_shell_display_category(command: str) -> ShellDisplayCategory:
    """Classify a foreground Bash call for the compact execution transcript.

    This mirrors Claude Code's collapse labels without becoming a second
    security policy. Unparsed or mixed commands stay a generic shell command;
    they are still collapsible when the TUI chooses to group foreground Bash.
    """

    plan = analyze_shell_command(command)
    if plan.parse_status != "ok" or not plan.subcommands:
        return "shell"

    executables = [item.executable for item in plan.subcommands if item.executable not in _DISPLAY_NEUTRAL_COMMANDS]
    if not executables:
        return "shell"
    known = _DISPLAY_LIST_COMMANDS | _DISPLAY_SEARCH_COMMANDS | _DISPLAY_READ_COMMANDS
    if any(executable not in known for executable in executables):
        return "shell"
    # Claude Code gives a mixed command one compact label rather than
    # incrementing several counters. Keep the same stable priority.
    if any(executable in _DISPLAY_LIST_COMMANDS for executable in executables):
        return "list"
    if any(executable in _DISPLAY_SEARCH_COMMANDS for executable in executables):
        return "search"
    return "read"


def strip_for_rule(command: str, *, allow_rule: bool) -> str:
    try:
        tokens = shlex.split(command)
    except ValueError:
        return normalize_shell_command(command)
    index, _env, _wrappers = _prefix_index(tokens, allow_rule=allow_rule)
    remaining = tokens[index:]
    return shlex.join(remaining) if remaining else normalize_shell_command(command)


def _parse_commands(
    command: str,
) -> tuple[list[str], Literal["ok", "error", "too_complex"], str, str, set[str], dict[str, list[str]]]:
    try:
        from tree_sitter import Language, Parser
        import tree_sitter_bash

        parser = Parser(Language(tree_sitter_bash.language()))
        source = command.encode("utf-8")
        tree = parser.parse(source)
        root = tree.root_node
        commands: list[str] = []
        types: set[str] = set()
        syntax: dict[str, list[str]] = {"operators": [], "redirects": [], "pipelines": [], "subshells": [], "heredocs": []}
        stack = [root]
        while stack:
            node = stack.pop()
            types.add(node.type)
            if node.type == "command":
                text = source[node.start_byte : node.end_byte].decode("utf-8", errors="replace").strip()
                if text:
                    commands.append(text)
            elif node.type in {"file_redirect", "heredoc_redirect"}:
                text = source[node.start_byte : node.end_byte].decode("utf-8", errors="replace").strip()
                if text:
                    syntax["redirects"].append(text)
                    if node.type == "heredoc_redirect":
                        syntax["heredocs"].append(text)
            elif node.type in {"pipeline", "subshell"}:
                text = source[node.start_byte : node.end_byte].decode("utf-8", errors="replace").strip()
                if text:
                    syntax["pipelines" if node.type == "pipeline" else "subshells"].append(text)
            elif not node.is_named and node.type in _OPERATORS:
                syntax["operators"].append(node.type)
            stack.extend(reversed(node.children))
        syntax["operators"] = list(dict.fromkeys(syntax["operators"]))
        for key in syntax:
            syntax[key] = list(dict.fromkeys(syntax[key]))
        return commands, "error" if root.has_error else "ok", "tree_sitter_bash", "syntax_error" if root.has_error else "", types, syntax
    except ModuleNotFoundError:
        parser_error_code = "tree_sitter_unavailable"
    except Exception:
        parser_error_code = "tree_sitter_failure"
    # Fail closed when the parser cannot run. The diagnostic is deliberately a
    # stable category rather than an exception string, which may contain paths.
    # Import/runtime failures stay fail-safe: simple splitting is only used
    # to improve explanations, while parse_status prevents auto-approval.
    parts = [part.strip() for part in re.split(r"\s*(?:&&|\|\||\|&|[;|&]|\n)\s*", command) if part.strip()]
    return parts, "error", "tree_sitter_bash", parser_error_code, set(), {"operators": [], "redirects": [], "pipelines": [], "subshells": [], "heredocs": []}


def _analyze_subcommand(text: str) -> ShellSubcommand:
    normalized = normalize_shell_command(text)
    try:
        raw_tokens = shlex.split(text)
    except ValueError:
        raw_tokens = []
    index, env, wrappers = _prefix_index(raw_tokens, allow_rule=False)
    tokens = list(raw_tokens[index:])
    executable = Path(tokens[0]).name if tokens else ""
    argv = tuple(tokens[1:]) if tokens else ()
    risk, read_only, network, workspace_write, git_write = _classify_simple(executable, argv, normalized)
    return ShellSubcommand(
        text=text,
        normalized=strip_for_rule(text, allow_rule=False),
        executable=executable,
        argv=argv,
        env_assignments=tuple(env),
        wrappers=tuple(wrappers),
        risk=risk,
        read_only=read_only,
        network=network,
        workspace_write=workspace_write,
        cwd_change=executable in {"cd", "pushd", "popd", "chdir"},
        git_metadata_write=git_write,
    )


def _classify_simple(executable: str, argv: tuple[str, ...], normalized: str) -> tuple[ShellRisk, bool, bool, bool, bool]:
    if not executable:
        return "unknown", False, False, False, False
    if _ROOT_REMOVAL_RE.search(normalized):
        return "dangerous", False, False, True, False
    if executable in _NETWORK:
        return "network", False, True, False, False
    if executable in _DEPENDENCY:
        if executable == "uv" and argv and argv[0] == "run":
            nested = Path(argv[1]).name if len(argv) > 1 else ""
            if nested == "pytest":
                return "workspace_write", False, False, True, False
            if nested in _READ_ONLY or nested in {"python", "python3"}:
                return "read_only", True, False, False, False
        mutating = any(token in {"install", "add", "update", "upgrade", "sync", "lock"} for token in argv)
        return ("dependency_install" if mutating else "unknown"), False, False, mutating, False
    if executable in _MIGRATION or (executable in {"python", "python3"} and "migrate" in argv):
        return "migration", False, False, True, False
    if executable == "git":
        subcommand = argv[0] if argv else ""
        if subcommand in {"status", "diff", "log", "show", "branch", "rev-parse", "ls-files"}:
            return "read_only", True, False, False, False
        if subcommand in {"fetch", "pull", "push", "clone"}:
            return "network", False, True, subcommand in {"pull", "clone"}, subcommand != "push"
        if subcommand in {"commit", "add", "rm", "mv", "checkout", "switch", "merge", "rebase", "reset", "clean", "restore", "tag"}:
            return "workspace_write", False, False, True, True
        if subcommand == "config":
            read_flags = {"--get", "--get-all", "--get-regexp", "--list", "-l", "--show-origin", "--show-scope"}
            if any(token in read_flags for token in argv[1:]):
                return "read_only", True, False, False, False
            return "dangerous", False, False, True, True
        return "unknown", False, False, False, False
    if executable in {"python", "python3", "node", "ruby", "perl", "sh", "bash", "zsh"}:
        if executable in {"python", "python3"} and len(argv) >= 2 and argv[:2] == ("-m", "pytest"):
            return "workspace_write", False, False, True, False
        return "unknown", False, False, False, False
    if executable == "pytest":
        return "workspace_write", False, False, True, False
    if executable == "sed":
        write = any(token == "-i" or token.startswith("-i") for token in argv)
        return ("workspace_write" if write else "read_only"), not write, False, write, False
    if executable == "find" and any(token in {"-exec", "-execdir", "-delete"} for token in argv):
        return "unknown", False, False, True, False
    if executable in _READ_ONLY:
        return "read_only", True, False, False, False
    if executable in _WORKSPACE_WRITE:
        return "workspace_write", False, False, True, False
    if executable in {"ruff", "black", "isort", "prettier", "eslint", "cargo", "go", "make"}:
        return "workspace_write", False, False, True, False
    return "unknown", False, False, False, False


def _aggregate_risk(
    items: tuple[ShellSubcommand, ...], *, dangerous: bool, network: bool, workspace_write: bool, unknown: bool
) -> ShellRisk:
    if dangerous or any(item.risk == "dangerous" for item in items):
        return "dangerous"
    if network:
        return "network"
    if any(item.risk == "dependency_install" for item in items):
        return "dependency_install"
    if any(item.risk == "migration" for item in items):
        return "migration"
    if workspace_write:
        return "workspace_write"
    if unknown:
        return "unknown"
    return "read_only"


def _normalize_host(host: str) -> str:
    return host.strip().lower().rstrip(".")


def _prefix_index(tokens: list[str], *, allow_rule: bool) -> tuple[int, list[str], list[str]]:
    index = 0
    env: list[str] = []
    wrappers: list[str] = []
    while index < len(tokens) and _ENV_ASSIGN_RE.match(tokens[index]):
        name = tokens[index].split("=", 1)[0]
        if allow_rule and name not in _SAFE_ENV_VARS:
            return index, env, wrappers
        env.append(name)
        index += 1
    while index < len(tokens):
        wrapper = Path(tokens[index]).name
        if wrapper not in _SAFE_WRAPPERS:
            break
        wrappers.append(wrapper)
        index += 1
        if wrapper == "timeout":
            while index < len(tokens) and tokens[index].startswith("-"):
                option = tokens[index]
                index += 1
                if option in {"-k", "--kill-after", "-s", "--signal"} and index < len(tokens):
                    index += 1
            if index < len(tokens):
                index += 1
        elif wrapper == "nice":
            if index < len(tokens) and tokens[index] in {"-n", "--adjustment"}:
                index += min(2, len(tokens) - index)
            elif index < len(tokens) and tokens[index].startswith("-"):
                index += 1
        elif wrapper == "stdbuf":
            while index < len(tokens) and tokens[index].startswith("-"):
                option = tokens[index]
                index += 1
                if option in {"-i", "-o", "-e", "--input", "--output", "--error"} and index < len(tokens):
                    index += 1
        elif wrapper == "time":
            while index < len(tokens) and tokens[index] in {"-l", "-p", "--portability"}:
                index += 1
        elif wrapper in {"command", "builtin"}:
            while index < len(tokens) and tokens[index].startswith("-"):
                index += 1
    return index, env, wrappers


def _protected_removal(command: str, subcommands: tuple[ShellSubcommand, ...]) -> bool:
    if _ROOT_REMOVAL_RE.search(normalize_shell_command(command)):
        return True
    home = str(Path.home().resolve())
    for item in subcommands:
        if item.executable != "rm" or not any("r" in token for token in item.argv if token.startswith("-")):
            continue
        if _SHELL_SUBSTITUTION_RE.search(item.text):
            return True
        for token in item.argv:
            expanded = token.replace("$HOME", home)
            if expanded in {"/", "~", home}:
                return True
    return False


def _has_external_path_write(subcommands: tuple[ShellSubcommand, ...], redirects: tuple[str, ...]) -> bool:
    for redirect in redirects:
        try:
            tokens = shlex.split(redirect)
        except ValueError:
            tokens = redirect.split()
        for token in tokens[1:]:
            if _is_external_path_token(token):
                return True
    external_cwd = False
    for item in subcommands:
        if item.cwd_change and item.argv:
            external_cwd = _is_external_path_token(item.argv[0])
            continue
        if not item.workspace_write:
            continue
        if external_cwd:
            return True
        for token in item.argv:
            if _is_external_path_token(token):
                return True
    return False


def _is_external_path_token(token: str) -> bool:
    return token not in {"/dev/null", "/dev/tty"} and (
        token.startswith("/") or token == "~" or token.startswith("~/") or token.startswith("$HOME")
    )


def _protected_git_control_write(command: str, subcommands: tuple[ShellSubcommand, ...]) -> bool:
    lowered = command.lower()
    if not any(item.workspace_write for item in subcommands):
        return False
    if ".git/hooks" in lowered or bool(re.search(r"(?:^|[\s/])\.git/(?:config|config\.worktree)(?:\s|$)", lowered)):
        return True
    return any(
        item.executable != "git"
        and bool(re.search(r"(?:^|[\s'\"])(?:\./)?\.git(?:/|[\s'\"]|$)", item.text, re.IGNORECASE))
        for item in subcommands
    ) or (
        any(item.git_metadata_write for item in subcommands)
        and any(item.executable != "git" and not item.read_only for item in subcommands)
    )
