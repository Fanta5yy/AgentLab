"""Independent Claude Code-style permission settings for AgentLab.

Only AgentLab-owned files are read.  Keeping this loader separate from the
tool evaluator makes the precedence rules observable and easy to test.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from agentlab.permissions import PermissionMode, PermissionRule, PermissionRuleAction, PermissionRules


PermissionSettingsScope = Literal["user", "project", "local", "managed"]
_SCOPES: tuple[PermissionSettingsScope, ...] = ("user", "project", "local", "managed")


@dataclass(slots=True)
class PermissionSettings:
    """The permission-relevant subset of an AgentLab settings.json file."""

    scope: PermissionSettingsScope
    path: Path
    allow: list[str] = field(default_factory=list)
    deny: list[str] = field(default_factory=list)
    ask: list[str] = field(default_factory=list)
    default_mode: PermissionMode | None = None
    disable_bypass_permissions_mode: bool = False
    disable_auto_mode: bool = False
    additional_directories: list[Path] = field(default_factory=list)
    allow_managed_permission_rules_only: bool = False
    sandbox_backend: str | None = None
    sandbox_network_policy: str | None = None
    sandbox_auto_allow_bash_if_sandboxed: bool | None = None
    auto_review_model: str = ""


@dataclass(slots=True)
class LoadedPermissionSettings:
    """Merged settings plus diagnostics suitable for a session permission context."""

    rules: PermissionRules = field(default_factory=PermissionRules)
    default_mode: PermissionMode | None = None
    disable_bypass_permissions_mode: bool = False
    disable_auto_mode: bool = False
    additional_directories: tuple[Path, ...] = ()
    sandbox_backend: str | None = None
    sandbox_network_policy: str | None = None
    sandbox_auto_allow_bash_if_sandboxed: bool | None = None
    auto_review_model: str = ""
    sources: tuple[PermissionSettings, ...] = ()
    diagnostics: tuple[str, ...] = ()


def settings_path_for_scope(cwd: Path, scope: PermissionSettingsScope, *, home: Path | None = None) -> Path:
    cwd = cwd.resolve()
    home = (home or Path.home()).expanduser().resolve()
    if scope == "user":
        return home / ".agentlab" / "settings.json"
    if scope == "project":
        return cwd / ".agentlab" / "settings.json"
    if scope == "local":
        return cwd / ".agentlab" / "settings.local.json"
    managed = os.environ.get("AGENTLAB_MANAGED_SETTINGS", "").strip()
    return Path(managed).expanduser().resolve() if managed else home / ".agentlab" / "managed-settings.json"


def load_permission_settings(cwd: Path, *, home: Path | None = None) -> LoadedPermissionSettings:
    """Load AgentLab settings without reading Claude Code configuration files."""

    cwd = cwd.resolve()
    parsed: list[PermissionSettings] = []
    diagnostics: list[str] = []
    for scope in _SCOPES:
        path = settings_path_for_scope(cwd, scope, home=home)
        item, errors = _load_one(path, scope, cwd=cwd)
        diagnostics.extend(errors)
        if item is not None:
            parsed.append(item)
    home_root = (home or Path.home()).expanduser().resolve()
    for legacy in (home_root / ".agentlab" / "config.toml", cwd / "agentlab.toml", cwd / ".agentlab" / "local.toml"):
        if legacy.exists():
            diagnostics.append(f"Legacy permission-related TOML ignored: {legacy}. Move its rules to AgentLab settings.json.")

    managed = next((item for item in parsed if item.scope == "managed"), None)
    active = [managed] if managed is not None and managed.allow_managed_permission_rules_only else parsed
    active = [item for item in active if item is not None]

    # Rules of the same behavior are retained with source metadata.  The
    # evaluator gives deny/ask/allow their global precedence afterwards.
    rule_lists: dict[PermissionRuleAction, list[PermissionRule]] = {
        PermissionRuleAction.ALLOW: [],
        PermissionRuleAction.ASK: [],
        PermissionRuleAction.DENY: [],
    }
    for item in active:
        for action, values in (
            (PermissionRuleAction.ALLOW, item.allow),
            (PermissionRuleAction.ASK, item.ask),
            (PermissionRuleAction.DENY, item.deny),
        ):
            for value in values:
                try:
                    rule_lists[action].append(PermissionRule.parse(action, value, source=item.scope, managed=item.scope == "managed"))
                except ValueError:
                    diagnostics.append(f"{item.path}: invalid {action.value} permission rule: {value!r}")

    def _last(attribute: str) -> Any:
        values = [getattr(item, attribute) for item in active if getattr(item, attribute) not in {None, ""}]
        return values[-1] if values else None

    directories: list[Path] = []
    for item in active:
        for path in item.additional_directories:
            if path not in directories:
                directories.append(path)
    return LoadedPermissionSettings(
        rules=PermissionRules(
            allow=tuple(rule_lists[PermissionRuleAction.ALLOW]),
            ask=tuple(rule_lists[PermissionRuleAction.ASK]),
            deny=tuple(rule_lists[PermissionRuleAction.DENY]),
        ),
        default_mode=_last("default_mode"),
        disable_bypass_permissions_mode=any(item.disable_bypass_permissions_mode for item in active),
        disable_auto_mode=any(item.disable_auto_mode for item in active),
        additional_directories=tuple(directories),
        sandbox_backend=_last("sandbox_backend"),
        sandbox_network_policy=_last("sandbox_network_policy"),
        sandbox_auto_allow_bash_if_sandboxed=_last("sandbox_auto_allow_bash_if_sandboxed"),
        auto_review_model=str(_last("auto_review_model") or ""),
        sources=tuple(parsed),
        diagnostics=tuple(diagnostics),
    )


def persist_permission_rule(cwd: Path, *, scope: Literal["user", "project", "local"], action: PermissionRuleAction, rule: str, home: Path | None = None) -> Path:
    """Append a deduplicated rule to an AgentLab-owned settings file."""

    path = settings_path_for_scope(cwd, scope, home=home)
    data: dict[str, Any] = {}
    if path.exists():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            data = dict(loaded) if isinstance(loaded, dict) else {}
        except (OSError, json.JSONDecodeError):
            data = {}
    permissions = data.get("permissions")
    if not isinstance(permissions, dict):
        permissions = {}
        data["permissions"] = permissions
    values = permissions.get(action.value)
    if not isinstance(values, list):
        values = []
        permissions[action.value] = values
    if rule not in values:
        values.append(rule)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def remove_permission_rule(cwd: Path, *, scope: Literal["user", "project", "local"], action: PermissionRuleAction, rule: str, home: Path | None = None) -> bool:
    """Remove one exact AgentLab-owned rule without touching managed settings."""

    path = settings_path_for_scope(cwd, scope, home=home)
    if not path.exists():
        return False
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(loaded, dict) or not isinstance(loaded.get("permissions"), dict):
        return False
    permissions = loaded["permissions"]
    values = permissions.get(action.value)
    if not isinstance(values, list) or rule not in values:
        return False
    permissions[action.value] = [item for item in values if item != rule]
    path.write_text(json.dumps(loaded, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return True


def _load_one(path: Path, scope: PermissionSettingsScope, *, cwd: Path) -> tuple[PermissionSettings | None, list[str]]:
    if not path.exists():
        return None, []
    diagnostics: list[str] = []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return None, [f"{path}: could not parse settings.json: {exc}"]
    if not isinstance(data, dict):
        return None, [f"{path}: settings root must be an object"]
    raw_permissions = data.get("permissions") or {}
    if not isinstance(raw_permissions, dict):
        return None, [f"{path}: permissions must be an object"]

    def _strings(name: str) -> list[str]:
        raw = raw_permissions.get(name, [])
        if raw is None:
            return []
        if not isinstance(raw, list) or not all(isinstance(value, str) for value in raw):
            diagnostics.append(f"{path}: permissions.{name} must be a string array")
            return []
        return [value.strip() for value in raw if value.strip()]

    default_mode = None
    if raw_permissions.get("defaultMode") is not None:
        try:
            default_mode = PermissionMode.normalize(str(raw_permissions["defaultMode"]))
        except ValueError:
            diagnostics.append(f"{path}: invalid permissions.defaultMode")
    raw_directories = raw_permissions.get("additionalDirectories", [])
    directories: list[Path] = []
    if raw_directories is not None:
        if not isinstance(raw_directories, list) or not all(isinstance(value, str) for value in raw_directories):
            diagnostics.append(f"{path}: permissions.additionalDirectories must be a string array")
        else:
            base = cwd if scope != "user" else path.parent
            for raw_path in raw_directories:
                candidate = Path(raw_path).expanduser()
                directories.append((base / candidate).resolve() if not candidate.is_absolute() else candidate.resolve())
    sandbox = data.get("sandbox") or {}
    if not isinstance(sandbox, dict):
        diagnostics.append(f"{path}: sandbox must be an object")
        sandbox = {}
    auto = raw_permissions.get("autoReview") or {}
    if not isinstance(auto, dict):
        auto = {}
    return (
        PermissionSettings(
            scope=scope,
            path=path,
            allow=_strings("allow"),
            deny=_strings("deny"),
            ask=_strings("ask"),
            default_mode=default_mode,
            disable_bypass_permissions_mode=raw_permissions.get("disableBypassPermissionsMode") == "disable",
            disable_auto_mode=raw_permissions.get("disableAutoMode") == "disable",
            additional_directories=directories,
            allow_managed_permission_rules_only=bool(data.get("allowManagedPermissionRulesOnly", False)),
            sandbox_backend=str(sandbox.get("backend") or "") or None,
            sandbox_network_policy=str(sandbox.get("networkPolicy") or "") or None,
            sandbox_auto_allow_bash_if_sandboxed=(
                bool(sandbox["autoAllowBashIfSandboxed"])
                if "autoAllowBashIfSandboxed" in sandbox
                else None
            ),
            auto_review_model=str(auto.get("model") or ""),
        ),
        diagnostics,
    )
