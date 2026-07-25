"""Shell security configuration loading."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from agentlab.permissions import PermissionMode


ShellSandboxBackend = Literal["auto", "seatbelt"]
ShellNetworkPolicy = Literal["deny", "ask", "allow"]


@dataclass(slots=True)
class ShellConfig:
    sandbox_backend: ShellSandboxBackend = "auto"
    network_policy: ShellNetworkPolicy = "ask"
    auto_allow_sandboxed: bool = True


def load_shell_config(cwd: Path, *, home: Path | None = None) -> ShellConfig:
    """Return defaults; legacy TOML shell rules are no longer executable.

    Settings JSON is loaded by ``permission_settings`` and becomes part of
    the run's immutable security snapshot.  This function remains so old
    integration code can start without silently re-enabling agentlab.toml.
    """

    del cwd, home
    return ShellConfig()


def validate_shell_config(config: ShellConfig, mode: PermissionMode) -> None:
    return None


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
    return ShellConfig(
        sandbox_backend=_parse_backend(getattr(run_config, "shell_sandbox_backend", "auto")),
        network_policy=_parse_network_policy(getattr(run_config, "shell_network_policy", "ask")),
        auto_allow_sandboxed=bool(getattr(run_config, "shell_auto_allow_sandboxed", True)),
    )


def _parse_backend(value: object) -> ShellSandboxBackend:
    text = str(value)
    if text not in {"auto", "seatbelt"}:
        raise ValueError(f"unsupported shell sandbox backend: {text}")
    return text  # type: ignore[return-value]


def _parse_network_policy(value: object) -> ShellNetworkPolicy:
    text = str(value)
    if text not in {"deny", "ask", "allow"}:
        raise ValueError(f"unsupported shell network policy: {text}")
    return text  # type: ignore[return-value]
