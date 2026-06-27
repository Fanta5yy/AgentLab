"""Shell security configuration loading."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

from agentlab.permissions import PermissionMode


ShellSandboxBackend = Literal["auto", "seatbelt", "off"]
ShellNetworkPolicy = Literal["deny", "ask", "allow"]


@dataclass(slots=True)
class ShellRuleConfig:
    allow: list[str] = field(default_factory=list)
    ask: list[str] = field(default_factory=list)
    deny: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ShellConfig:
    sandbox_backend: ShellSandboxBackend = "auto"
    network_policy: ShellNetworkPolicy = "deny"
    auto_allow_sandboxed: bool = True
    rules: ShellRuleConfig = field(default_factory=ShellRuleConfig)


@dataclass(slots=True)
class _LoadedShellConfig:
    sandbox_backend: ShellSandboxBackend | None = None
    network_policy: ShellNetworkPolicy | None = None
    auto_allow_sandboxed: bool | None = None
    rules: ShellRuleConfig = field(default_factory=ShellRuleConfig)


def load_shell_config(cwd: Path, *, home: Path | None = None) -> ShellConfig:
    """Load shell config from global, project, and local config files."""

    cwd = cwd.resolve()
    home = (home or Path.home()).resolve()
    config = ShellConfig()
    for path in (
        home / ".agentlab" / "config.toml",
        cwd / "agentlab.toml",
        cwd / ".agentlab" / "local.toml",
    ):
        config = _merge_shell_config(config, _read_shell_config(path))
    return config


def validate_shell_config(config: ShellConfig, mode: PermissionMode) -> None:
    if config.sandbox_backend == "off" and mode != PermissionMode.BYPASS:
        raise ValueError("shell_sandbox_backend=off requires bypassPermissions mode")


def apply_shell_config_overrides(
    config: ShellConfig,
    *,
    sandbox_backend: ShellSandboxBackend | None = None,
    network_policy: ShellNetworkPolicy | None = None,
    auto_allow_sandboxed: bool | None = None,
) -> ShellConfig:
    updated = config
    if sandbox_backend is not None:
        updated = replace(updated, sandbox_backend=sandbox_backend)
    if network_policy is not None:
        updated = replace(updated, network_policy=network_policy)
    if auto_allow_sandboxed is not None:
        updated = replace(updated, auto_allow_sandboxed=auto_allow_sandboxed)
    return updated


def shell_config_from_run_config(run_config: object | None) -> ShellConfig:
    if run_config is None:
        return ShellConfig()
    rules = getattr(run_config, "shell_rules", None)
    return ShellConfig(
        sandbox_backend=_parse_backend(getattr(run_config, "shell_sandbox_backend", "auto")),
        network_policy=_parse_network_policy(getattr(run_config, "shell_network_policy", "deny")),
        auto_allow_sandboxed=bool(getattr(run_config, "shell_auto_allow_sandboxed", True)),
        rules=rules if isinstance(rules, ShellRuleConfig) else ShellRuleConfig(),
    )


def _read_shell_config(path: Path) -> _LoadedShellConfig | None:
    if not path.exists() or not path.is_file():
        return None
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    shell = data.get("shell")
    if not isinstance(shell, dict):
        return None
    config = _LoadedShellConfig()
    backend = shell.get("sandbox_backend", shell.get("shell_sandbox_backend"))
    if backend is not None:
        config.sandbox_backend = _parse_backend(backend)
    network = shell.get("network_policy", shell.get("shell_network_policy"))
    if network is not None:
        config.network_policy = _parse_network_policy(network)
    auto_allow = shell.get("auto_allow_sandboxed", shell.get("shell_auto_allow_sandboxed"))
    if auto_allow is not None:
        config.auto_allow_sandboxed = bool(auto_allow)
    config.rules = ShellRuleConfig(
        allow=_string_list(shell.get("allow")),
        ask=_string_list(shell.get("ask")),
        deny=_string_list(shell.get("deny")),
    )
    return config


def _merge_shell_config(base: ShellConfig, override: _LoadedShellConfig | None) -> ShellConfig:
    if override is None:
        return base
    return ShellConfig(
        sandbox_backend=override.sandbox_backend or base.sandbox_backend,
        network_policy=override.network_policy or base.network_policy,
        auto_allow_sandboxed=override.auto_allow_sandboxed if override.auto_allow_sandboxed is not None else base.auto_allow_sandboxed,
        rules=ShellRuleConfig(
            allow=[*base.rules.allow, *override.rules.allow],
            ask=[*base.rules.ask, *override.rules.ask],
            deny=[*base.rules.deny, *override.rules.deny],
        ),
    )


def _parse_backend(value: object) -> ShellSandboxBackend:
    text = str(value)
    if text not in {"auto", "seatbelt", "off"}:
        raise ValueError(f"unsupported shell sandbox backend: {text}")
    return text  # type: ignore[return-value]


def _parse_network_policy(value: object) -> ShellNetworkPolicy:
    text = str(value)
    if text not in {"deny", "ask", "allow"}:
        raise ValueError(f"unsupported shell network policy: {text}")
    return text  # type: ignore[return-value]


def _string_list(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [str(item) for item in value if str(item)]
    raise ValueError(f"shell rule must be a string or list of strings: {value!r}")
