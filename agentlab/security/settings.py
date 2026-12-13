"""Independent Claude Code-style permission settings for AgentLab.

Only AgentLab-owned files are read.  Keeping this loader separate from the
tool evaluator makes the precedence rules observable and easy to test.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from agentlab.security.models import ApprovalPolicy, PermissionMode
from agentlab.security.rules import PermissionRule, PermissionRuleAction, PermissionRules
from agentlab.shell.config import SandboxFilesystemConfig, SandboxNetworkConfig, ShellConfig
from agentlab.storage._atomic import atomic_write_json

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
    disable_dangerous_bypass: bool = False
    disable_auto_mode: bool = False
    approval_policy: ApprovalPolicy | None = None
    additional_directories: list[Path] = field(default_factory=list)
    allow_managed_permission_rules_only: bool = False
    sandbox_enabled: bool | None = None
    sandbox_backend: str | None = None
    sandbox_allow_unsandboxed_fallback: bool | None = None
    filesystem_allow_write: tuple[str, ...] | None = None
    filesystem_deny_write: tuple[str, ...] | None = None
    filesystem_deny_read: tuple[str, ...] | None = None
    filesystem_allow_read: tuple[str, ...] | None = None
    network_allowed_domains: tuple[str, ...] | None = None
    network_denied_domains: tuple[str, ...] | None = None
    network_allowed_ports: tuple[int, ...] | None = None
    web_fetch_allowed_domains: tuple[str, ...] | None = None
    web_fetch_denied_domains: tuple[str, ...] | None = None
    shell_default_timeout_ms: int | None = None
    shell_max_timeout_ms: int | None = None
    shell_max_output_chars: int | None = None
    shell_background_on_timeout: bool | None = None
    shell_interactive_stall_ms: int | None = None
    shell_environment: str | None = None
    shell_trusted_bootstrap: bool | None = None
    auto_review_model: str = ""


@dataclass(slots=True)
class LoadedPermissionSettings:
    """Merged settings plus diagnostics suitable for a session permission context."""

    rules: PermissionRules = field(default_factory=PermissionRules)
    default_mode: PermissionMode | None = None
    disable_dangerous_bypass: bool = False
    disable_auto_mode: bool = False
    approval_policy: ApprovalPolicy = ApprovalPolicy.ON_REQUEST
    additional_directories: tuple[Path, ...] = ()
    shell_config: ShellConfig = field(default_factory=ShellConfig)
    web_fetch_allowed_domains: tuple[str, ...] = ()
    web_fetch_denied_domains: tuple[str, ...] = ()
    auto_review_model: str = ""
    sources: tuple[PermissionSettings, ...] = ()
    diagnostics: tuple[str, ...] = ()
    project_trusted: bool = False
    project_settings_digest: str = ""
    project_identity: tuple[str, str, str] = ()
    ignored_untrusted_fields: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ProjectTrustState:
    """User-owned approval for the exact workspace settings currently on disk."""

    workspace: str
    git_root: str
    git_origin: str
    settings_digest: str
    trusted_at: str = ""


def project_trust_path(*, home: Path | None = None) -> Path:
    home_root = (home or Path.home()).expanduser().resolve()
    return home_root / ".agentlab" / "security" / "trusted-workspaces.json"


def project_settings_digest(cwd: Path) -> str:
    """Hash both workspace-owned settings files without interpreting their content."""

    digest = hashlib.sha256()
    for scope in ("project", "local"):
        path = settings_path_for_scope(cwd, scope)  # type: ignore[arg-type]
        digest.update(str(path.name).encode("utf-8"))
        digest.update(b"\0")
        if path.exists() and path.is_file():
            digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def project_identity(cwd: Path) -> tuple[str, str, str]:
    """Return stable workspace identity and the Git origin when available."""

    workspace = cwd.resolve()
    git_root = ""
    git_origin = ""
    try:
        root = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=workspace,
            check=False,
            capture_output=True,
            text=True,
        )
        if root.returncode == 0:
            git_root = str(Path(root.stdout.strip()).resolve())
            origin = subprocess.run(
                ["git", "config", "--get", "remote.origin.url"],
                cwd=workspace,
                check=False,
                capture_output=True,
                text=True,
            )
            if origin.returncode == 0:
                git_origin = origin.stdout.strip()
    except OSError:
        pass
    return str(workspace), git_root, git_origin


def project_settings_are_trusted(cwd: Path, *, home: Path | None = None) -> bool:
    digest = project_settings_digest(cwd)
    identity = project_identity(cwd)
    try:
        raw = json.loads(project_trust_path(home=home).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    records = raw.get("trusted_workspaces", []) if isinstance(raw, dict) else []
    if not isinstance(records, list):
        return False
    return any(
        isinstance(item, dict)
        and (str(item.get("workspace", "")), str(item.get("git_root", "")), str(item.get("git_origin", ""))) == identity
        and str(item.get("settings_digest", "")) == digest
        for item in records
    )


def trust_project_settings(cwd: Path, *, home: Path | None = None, trusted_at: str = "") -> ProjectTrustState:
    """Persist user approval for the currently observed workspace settings only."""

    state = ProjectTrustState(
        *project_identity(cwd),
        project_settings_digest(cwd),
        trusted_at or datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
    )
    path = project_trust_path(home=home)
    try:
        raw = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except (OSError, json.JSONDecodeError):
        raw = {}
    records = raw.get("trusted_workspaces", []) if isinstance(raw, dict) else []
    if not isinstance(records, list):
        records = []
    identity = (state.workspace, state.git_root, state.git_origin)
    retained = [
        item
        for item in records
        if not isinstance(item, dict)
        or (str(item.get("workspace", "")), str(item.get("git_root", "")), str(item.get("git_origin", ""))) != identity
    ]
    retained.append(
        {
            "workspace": state.workspace,
            "git_root": state.git_root,
            "git_origin": state.git_origin,
            "settings_digest": state.settings_digest,
            "trusted_at": state.trusted_at,
        }
    )
    atomic_write_json(path, {"version": 1, "trusted_workspaces": retained})
    try:
        path.chmod(0o600)
    except OSError:
        pass
    return state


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


def load_permission_settings(
    cwd: Path,
    *,
    home: Path | None = None,
    trust_workspace_settings: bool | None = None,
) -> LoadedPermissionSettings:
    """Load AgentLab settings without reading Claude Code configuration files."""

    cwd = cwd.resolve()
    project_digest = project_settings_digest(cwd)
    identity = project_identity(cwd)
    project_trusted = (
        project_settings_are_trusted(cwd, home=home)
        if trust_workspace_settings is None
        else trust_workspace_settings
    )
    parsed: list[PermissionSettings] = []
    diagnostics: list[str] = []
    ignored_untrusted_fields: list[str] = []
    for scope in _SCOPES:
        path = settings_path_for_scope(cwd, scope, home=home)
        item, errors = _load_one(path, scope, cwd=cwd)
        diagnostics.extend(errors)
        if item is not None:
            if item.scope in {"project", "local"} and item.web_fetch_allowed_domains is not None:
                diagnostics.append(
                    f"{path}: ignored workspace setting web.fetch.allowedDomains; only user or managed settings may widen Web Fetch access."
                )
                item = replace(item, web_fetch_allowed_domains=None)
            if item.scope in {"project", "local"} and item.network_allowed_ports is not None:
                diagnostics.append(
                    f"{path}: ignored workspace setting sandbox.network.allowedPorts; only user or managed settings may extend network ports."
                )
                item = replace(item, network_allowed_ports=None)
            if item.scope in {"project", "local"} and item.shell_trusted_bootstrap is not None:
                diagnostics.append(
                    f"{path}: ignored workspace setting shell.trustedBootstrap; only user or managed settings may enable shell bootstrap replay."
                )
                item = replace(item, shell_trusted_bootstrap=None)
            if item.scope in {"project", "local"} and not project_trusted:
                item, ignored = _restrict_untrusted_workspace_settings(item)
                ignored_untrusted_fields.extend(f"{scope}.{field}" for field in ignored)
                diagnostics.extend(
                    f"{path}: ignored untrusted workspace setting {field}; trust this settings digest to enable it."
                    for field in ignored
                )
            parsed.append(item)
    home_root = (home or Path.home()).expanduser().resolve()
    for legacy in (home_root / ".agentlab" / "config.toml", cwd / "agentlab.toml", cwd / ".agentlab" / "local.toml"):
        if legacy.exists():
            diagnostics.append(f"Legacy shell TOML is inactive: {legacy}. Migrate permission rules to AgentLab settings.json.")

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

    # Project-owned settings can never open additional network ports.  The
    # baseline HTTP(S) ports remain available; user and managed settings may
    # explicitly extend that baseline.
    allowed_ports: list[int] = [80, 443]
    for item in active:
        if item.scope not in {"user", "managed"} or item.network_allowed_ports is None:
            continue
        for port in item.network_allowed_ports:
            if port not in allowed_ports:
                allowed_ports.append(port)

    directories: list[Path] = []
    for item in active:
        for path in item.additional_directories:
            if path not in directories:
                directories.append(path)
    web_fetch_denied: list[str] = []
    for item in active:
        for host in item.web_fetch_denied_domains or ():
            if host not in web_fetch_denied:
                web_fetch_denied.append(host)
    return LoadedPermissionSettings(
        rules=PermissionRules(
            allow=tuple(rule_lists[PermissionRuleAction.ALLOW]),
            ask=tuple(rule_lists[PermissionRuleAction.ASK]),
            deny=tuple(rule_lists[PermissionRuleAction.DENY]),
        ),
        default_mode=_last("default_mode"),
        disable_dangerous_bypass=any(item.disable_dangerous_bypass for item in active),
        disable_auto_mode=any(item.disable_auto_mode for item in active),
        approval_policy=_last("approval_policy") or ApprovalPolicy.ON_REQUEST,
        additional_directories=tuple(directories),
        shell_config=ShellConfig(
            enabled=_last("sandbox_enabled") if _last("sandbox_enabled") is not None else True,
            sandbox_backend=str(_last("sandbox_backend") or "seatbelt"),  # type: ignore[arg-type]
            filesystem=SandboxFilesystemConfig(
                allow_write=tuple(_last("filesystem_allow_write") or ()),
                deny_write=tuple(_last("filesystem_deny_write") or ()),
                deny_read=tuple(_last("filesystem_deny_read") or ()),
                allow_read=tuple(_last("filesystem_allow_read") or ()),
            ),
            network=SandboxNetworkConfig(
                allowed_domains=tuple(_last("network_allowed_domains") or ()),
                denied_domains=tuple(_last("network_denied_domains") or ()),
                allowed_ports=tuple(allowed_ports),
            ),
            default_timeout_ms=int(_last("shell_default_timeout_ms") or 120_000),
            max_timeout_ms=int(_last("shell_max_timeout_ms") or 600_000),
            max_output_chars=int(_last("shell_max_output_chars") or 30_000),
            background_on_timeout=(
                _last("shell_background_on_timeout")
                if _last("shell_background_on_timeout") is not None
                else True
            ),
            allow_unsandboxed_fallback=(
                _last("sandbox_allow_unsandboxed_fallback")
                if _last("sandbox_allow_unsandboxed_fallback") is not None
                else True
            ),
            interactive_stall_ms=int(_last("shell_interactive_stall_ms") or 20_000),
            environment=str(_last("shell_environment") or "safeSnapshot"),  # type: ignore[arg-type]
            trusted_bootstrap=bool(_last("shell_trusted_bootstrap") or False),
        ),
        web_fetch_allowed_domains=tuple(_last("web_fetch_allowed_domains") or ()),
        web_fetch_denied_domains=tuple(web_fetch_denied),
        auto_review_model=str(_last("auto_review_model") or ""),
        sources=tuple(parsed),
        diagnostics=tuple(diagnostics),
        project_trusted=project_trusted,
        project_settings_digest=project_digest,
        project_identity=identity,
        ignored_untrusted_fields=tuple(ignored_untrusted_fields),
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


def persist_web_fetch_allowed_domain(cwd: Path, host: str, *, home: Path | None = None) -> Path:
    """Persist a public-read Web Fetch grant without widening Shell egress."""

    from agentlab.shell.proxy import normalize_domain

    normalized = normalize_domain(host)
    if not normalized:
        raise ValueError("Invalid hostname")
    path = settings_path_for_scope(cwd, "user", home=home)
    try:
        loaded = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except (OSError, json.JSONDecodeError):
        loaded = {}
    data = dict(loaded) if isinstance(loaded, dict) else {}
    web = data.setdefault("web", {})
    if not isinstance(web, dict):
        web = {}
        data["web"] = web
    fetch = web.setdefault("fetch", {})
    if not isinstance(fetch, dict):
        fetch = {}
        web["fetch"] = fetch
    values = fetch.get("allowedDomains")
    if not isinstance(values, list):
        values = []
    if normalized not in values:
        values.append(normalized)
        values.sort()
    fetch["allowedDomains"] = values
    atomic_write_json(path, data)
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
    approval_policy = None
    if raw_permissions.get("defaultMode") is not None:
        raw_mode = str(raw_permissions["defaultMode"])
        if raw_mode in {item.value for item in PermissionMode}:
            default_mode = PermissionMode(raw_mode)
        elif raw_mode == "dontAsk":
            default_mode = PermissionMode.ACCEPT_EDITS
            approval_policy = ApprovalPolicy.NEVER
            diagnostics.append(f"{path}: legacy permissions.defaultMode=dontAsk normalized to acceptEdits with approval policy never")
        elif raw_mode == "bypassPermissions":
            diagnostics.append(f"{path}: legacy permissions.defaultMode=bypassPermissions is ignored; use --dangerously-skip-permissions explicitly")
        elif raw_mode == "ask":
            default_mode = PermissionMode.DEFAULT
            diagnostics.append(f"{path}: legacy permissions.defaultMode=ask normalized to default")
        else:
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
            if directories:
                diagnostics.append(f"{path}: legacy permissions.additionalDirectories is no longer required because ordinary local reads are broad")
    sandbox = data.get("sandbox") or {}
    if not isinstance(sandbox, dict):
        diagnostics.append(f"{path}: sandbox must be an object")
        sandbox = {}
    filesystem = sandbox.get("filesystem") or {}
    if not isinstance(filesystem, dict):
        diagnostics.append(f"{path}: sandbox.filesystem must be an object")
        filesystem = {}
    network = sandbox.get("network") or {}
    if not isinstance(network, dict):
        diagnostics.append(f"{path}: sandbox.network must be an object")
        network = {}
    shell = data.get("shell") or {}
    if not isinstance(shell, dict):
        diagnostics.append(f"{path}: shell must be an object")
        shell = {}
    web = data.get("web") or {}
    if not isinstance(web, dict):
        diagnostics.append(f"{path}: web must be an object")
        web = {}
    fetch = web.get("fetch") or {}
    if not isinstance(fetch, dict):
        diagnostics.append(f"{path}: web.fetch must be an object")
        fetch = {}

    def _string_tuple(container: dict[str, Any], name: str, label: str) -> tuple[str, ...] | None:
        if name not in container:
            return None
        raw = container.get(name)
        if not isinstance(raw, list) or not all(isinstance(value, str) for value in raw):
            diagnostics.append(f"{path}: {label} must be a string array")
            return None
        return tuple(value.strip() for value in raw if value.strip())

    def _optional_int(container: dict[str, Any], name: str, label: str) -> int | None:
        if name not in container:
            return None
        value = container.get(name)
        if isinstance(value, bool) or not isinstance(value, int):
            diagnostics.append(f"{path}: {label} must be an integer")
            return None
        return value

    def _optional_bool(container: dict[str, Any], name: str, label: str) -> bool | None:
        if name not in container:
            return None
        value = container.get(name)
        if not isinstance(value, bool):
            diagnostics.append(f"{path}: {label} must be a boolean")
            return None
        return value

    def _port_tuple(container: dict[str, Any], name: str, label: str) -> tuple[int, ...] | None:
        if name not in container:
            return None
        raw = container.get(name)
        if not isinstance(raw, list) or any(isinstance(value, bool) or not isinstance(value, int) for value in raw):
            diagnostics.append(f"{path}: {label} must be an integer array")
            return None
        invalid = [value for value in raw if not 1 <= value <= 65_535]
        if invalid:
            diagnostics.append(f"{path}: {label} must contain ports between 1 and 65535")
            return None
        if len(set(raw)) != len(raw):
            diagnostics.append(f"{path}: {label} must not contain duplicate ports")
            return None
        return tuple(raw)

    backend = str(sandbox.get("backend") or "") or None
    if backend not in {None, "seatbelt", "container"}:
        diagnostics.append(f"{path}: sandbox.backend must be seatbelt or container")
        backend = None
    environment = str(shell.get("environment") or "") or None
    if environment not in {None, "safeSnapshot", "minimal"}:
        diagnostics.append(f"{path}: shell.environment must be safeSnapshot or minimal")
        environment = None
    auto = raw_permissions.get("autoReview") or {}
    if not isinstance(auto, dict):
        auto = {}
    if "autoAllowBashIfSandboxed" in sandbox:
        diagnostics.append(f"{path}: legacy sandbox.autoAllowBashIfSandboxed is ignored; Shell behavior follows permissions.defaultMode")
    return (
        PermissionSettings(
            scope=scope,
            path=path,
            allow=_strings("allow"),
            deny=_strings("deny"),
            ask=_strings("ask"),
            default_mode=default_mode,
            disable_dangerous_bypass=raw_permissions.get("disableBypassPermissionsMode") == "disable",
            disable_auto_mode=raw_permissions.get("disableAutoMode") == "disable",
            approval_policy=approval_policy,
            additional_directories=directories,
            allow_managed_permission_rules_only=bool(data.get("allowManagedPermissionRulesOnly", False)),
            sandbox_enabled=_optional_bool(sandbox, "enabled", "sandbox.enabled"),
            sandbox_backend=backend,
            sandbox_allow_unsandboxed_fallback=_optional_bool(
                sandbox, "allowUnsandboxedFallback", "sandbox.allowUnsandboxedFallback"
            ),
            filesystem_allow_write=_string_tuple(filesystem, "allowWrite", "sandbox.filesystem.allowWrite"),
            filesystem_deny_write=_string_tuple(filesystem, "denyWrite", "sandbox.filesystem.denyWrite"),
            filesystem_deny_read=_string_tuple(filesystem, "denyRead", "sandbox.filesystem.denyRead"),
            filesystem_allow_read=_string_tuple(filesystem, "allowRead", "sandbox.filesystem.allowRead"),
            network_allowed_domains=_string_tuple(network, "allowedDomains", "sandbox.network.allowedDomains"),
            network_denied_domains=_string_tuple(network, "deniedDomains", "sandbox.network.deniedDomains"),
            network_allowed_ports=_port_tuple(network, "allowedPorts", "sandbox.network.allowedPorts"),
            web_fetch_allowed_domains=_string_tuple(fetch, "allowedDomains", "web.fetch.allowedDomains"),
            web_fetch_denied_domains=_string_tuple(fetch, "deniedDomains", "web.fetch.deniedDomains"),
            shell_default_timeout_ms=_optional_int(shell, "defaultTimeoutMs", "shell.defaultTimeoutMs"),
            shell_max_timeout_ms=_optional_int(shell, "maxTimeoutMs", "shell.maxTimeoutMs"),
            shell_max_output_chars=_optional_int(shell, "maxOutputChars", "shell.maxOutputChars"),
            shell_background_on_timeout=_optional_bool(shell, "backgroundOnTimeout", "shell.backgroundOnTimeout"),
            shell_interactive_stall_ms=_optional_int(shell, "interactiveStallMs", "shell.interactiveStallMs"),
            shell_environment=environment,
            shell_trusted_bootstrap=_optional_bool(shell, "trustedBootstrap", "shell.trustedBootstrap"),
            auto_review_model=str(auto.get("model") or ""),
        ),
        diagnostics,
    )


def _restrict_untrusted_workspace_settings(item: PermissionSettings) -> tuple[PermissionSettings, tuple[str, ...]]:
    """Keep only workspace settings that can reduce authority before trust."""

    ignored: list[str] = []
    if item.allow:
        ignored.append("permissions.allow")
    if item.additional_directories:
        ignored.append("permissions.additionalDirectories")
    if item.auto_review_model:
        ignored.append("permissions.autoReview")
    if item.sandbox_backend:
        ignored.append("sandbox.backend")
    if item.sandbox_enabled is not None:
        ignored.append("sandbox.enabled")
    if item.sandbox_allow_unsandboxed_fallback is True:
        ignored.append("sandbox.allowUnsandboxedFallback")
    if item.filesystem_allow_write is not None:
        ignored.append("sandbox.filesystem.allowWrite")
    if item.filesystem_allow_read is not None:
        ignored.append("sandbox.filesystem.allowRead")
    if item.network_allowed_domains is not None:
        ignored.append("sandbox.network.allowedDomains")
    if item.web_fetch_allowed_domains is not None:
        ignored.append("web.fetch.allowedDomains")
    if item.allow_managed_permission_rules_only:
        ignored.append("allowManagedPermissionRulesOnly")
    if item.default_mode not in {None, PermissionMode.PLAN}:
        ignored.append("permissions.defaultMode")
    return (
        PermissionSettings(
            scope=item.scope,
            path=item.path,
            deny=item.deny,
            ask=item.ask,
            default_mode=item.default_mode if item.default_mode == PermissionMode.PLAN else None,
            disable_dangerous_bypass=item.disable_dangerous_bypass,
            disable_auto_mode=item.disable_auto_mode,
            approval_policy=item.approval_policy,
            allow_managed_permission_rules_only=False,
            sandbox_allow_unsandboxed_fallback=(False if item.sandbox_allow_unsandboxed_fallback is False else None),
            filesystem_deny_write=item.filesystem_deny_write,
            filesystem_deny_read=item.filesystem_deny_read,
            network_denied_domains=item.network_denied_domains,
            web_fetch_denied_domains=item.web_fetch_denied_domains,
            shell_default_timeout_ms=item.shell_default_timeout_ms,
            shell_max_timeout_ms=item.shell_max_timeout_ms,
            shell_max_output_chars=item.shell_max_output_chars,
            shell_background_on_timeout=item.shell_background_on_timeout,
            shell_interactive_stall_ms=item.shell_interactive_stall_ms,
            shell_environment=item.shell_environment,
        ),
        tuple(ignored),
    )
