"""权限规则的语法和匹配顺序。"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from fnmatch import fnmatch
from pathlib import Path
from typing import TYPE_CHECKING

from agentlab.security.paths import resolve_workspace_path

if TYPE_CHECKING:
    from agentlab.security.models import ToolDescriptor


class PermissionRuleAction(StrEnum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


@dataclass(frozen=True, slots=True)
class PermissionRule:
    action: PermissionRuleAction
    tool: str
    specifier: str = ""
    raw: str = ""
    source: str = "runtime"
    managed: bool = False

    @classmethod
    def parse(
        cls,
        action: PermissionRuleAction | str,
        value: str,
        *,
        source: str = "runtime",
        managed: bool = False,
    ) -> "PermissionRule":
        rule_action = action if isinstance(action, PermissionRuleAction) else PermissionRuleAction(str(action))
        raw = str(value).strip()
        if raw.endswith(")") and "(" in raw:
            tool, specifier = raw[:-1].split("(", 1)
            return cls(rule_action, tool.strip(), specifier.strip(), raw, source, managed)
        return cls(rule_action, raw, "", raw, source, managed)


@dataclass(frozen=True, slots=True)
class PermissionRuleMatch:
    action: PermissionRuleAction
    rule: PermissionRule


@dataclass(frozen=True, slots=True)
class PermissionRules:
    allow: tuple[PermissionRule, ...] = ()
    ask: tuple[PermissionRule, ...] = ()
    deny: tuple[PermissionRule, ...] = ()

    @classmethod
    def from_config(cls, config: object | None) -> "PermissionRules":
        if config is None:
            return cls()
        if isinstance(config, PermissionRules):
            return config
        context = getattr(config, "permission_context", None)
        if context is not None and isinstance(getattr(context, "rules", None), PermissionRules):
            return context.rules
        return cls(
            allow=tuple(
                PermissionRule.parse(PermissionRuleAction.ALLOW, item) for item in _rule_values(config, "allow")
            ),
            ask=tuple(PermissionRule.parse(PermissionRuleAction.ASK, item) for item in _rule_values(config, "ask")),
            deny=tuple(PermissionRule.parse(PermissionRuleAction.DENY, item) for item in _rule_values(config, "deny")),
        )

    def match(self, *, descriptor: ToolDescriptor, arguments: dict, cwd: Path) -> PermissionRuleMatch | None:
        for rules in (self.deny, self.ask, self.allow):
            for rule in rules:
                if _rule_matches(rule, descriptor=descriptor, arguments=arguments, cwd=cwd):
                    return PermissionRuleMatch(rule.action, rule)
        return None


def _rule_values(config: object, name: str) -> tuple[str, ...]:
    value = getattr(config, name, None)
    if value is None and isinstance(config, dict):
        value = config.get(name)
    if value is None:
        return ()
    return tuple(str(item) for item in value)


def _rule_matches(rule: PermissionRule, *, descriptor: ToolDescriptor, arguments: dict, cwd: Path) -> bool:
    tool = rule.tool
    if tool in {"Read", "Edit", "Bash", "Agent"}:
        subject_tool, subject_value = _split_subject(descriptor.permission_subject)
        if subject_tool != tool:
            return False
        if not rule.specifier:
            return True
        if tool in {"Read", "Edit"}:
            if tool == "Edit" and descriptor.name == "apply_patch":
                return _patch_rule_matches(rule.specifier, arguments, cwd)
            return _file_rule_matches(rule.specifier, subject_value, cwd)
        if tool == "Bash":
            return _bash_rule_matches(rule, arguments)
        return _command_or_name_matches(rule.specifier, subject_value)
    if tool.startswith("mcp__") or descriptor.name.startswith("mcp__") or descriptor.name == "mcp_call_tool":
        subject = (
            descriptor.permission_subject if descriptor.permission_subject.startswith("mcp__") else descriptor.name
        )
        return _mcp_rule_matches(tool, subject)
    if not fnmatch(descriptor.name, tool):
        return False
    if not rule.specifier:
        return True
    subject_tool, subject_value = _split_subject(descriptor.permission_subject)
    if subject_tool in {"Read", "Edit"}:
        return _file_rule_matches(rule.specifier, subject_value, cwd)
    return _command_or_name_matches(rule.specifier, subject_value or descriptor.permission_subject)


def _split_subject(subject: str) -> tuple[str, str]:
    raw = str(subject or "")
    if raw.endswith(")") and "(" in raw:
        tool, value = raw[:-1].split("(", 1)
        return tool, value
    return raw, ""


def _file_rule_matches(pattern: str, value: str, cwd: Path) -> bool:
    try:
        resolved = resolve_workspace_path(cwd, value or ".")
        relative = str(resolved.relative_to(cwd.resolve()))
    except ValueError:
        return False
    normalized = pattern.strip()
    if normalized.startswith("./"):
        normalized = normalized[2:]
    elif normalized.startswith("/"):
        normalized = normalized[1:]
    if normalized in {"", "."}:
        normalized = "*"
    return fnmatch(relative, normalized) or fnmatch(f"/{relative}", pattern) or fnmatch(f"./{relative}", pattern)


def _patch_rule_matches(pattern: str, arguments: dict, cwd: Path) -> bool:
    try:
        from agentlab.workspace.patch import parse_patch

        operations = parse_patch(str(arguments.get("patch") or ""))
    except Exception:
        return False
    paths = [path for operation in operations for path in (operation.path, operation.move_path) if path]
    return bool(paths) and all(_file_rule_matches(pattern, path, cwd) for path in paths)


def _command_or_name_matches(pattern: str, value: str) -> bool:
    return value.startswith(pattern) or fnmatch(value, pattern)


def _bash_rule_matches(rule: PermissionRule, arguments: dict) -> bool:
    from agentlab.shell.analysis import analyze_shell_command

    specifier = rule.specifier.strip()
    for parameter, aliases in (("run_in_background", ("run_in_background", "runInBackground")),):
        prefix = f"{parameter}:"
        if specifier.startswith(prefix):
            expected = specifier[len(prefix) :].strip().lower()
            value = next((arguments[name] for name in aliases if name in arguments), None)
            return value is not None and (expected == "*" or str(value).lower() == expected)
    if specifier.startswith("command:"):
        return False
    plan = analyze_shell_command(str(arguments.get("command") or ""))
    if not plan.analysis_confident and rule.action == PermissionRuleAction.ALLOW:
        return False
    for subject in plan.rule_subjects:
        if not _command_or_name_matches(specifier, subject):
            return False
    return bool(plan.rule_subjects)


def _mcp_rule_matches(pattern: str, subject: str) -> bool:
    if pattern.count("__") == 1:
        return subject == pattern or subject.startswith(f"{pattern}__")
    return fnmatch(subject, pattern)
