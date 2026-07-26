"""Claude Code-style Bash and Seatbelt configuration."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal


ShellSandboxBackend = Literal["seatbelt"]
ShellEnvironmentMode = Literal["safeSnapshot", "minimal"]


@dataclass(frozen=True, slots=True)
class SandboxFilesystemConfig:
    allow_write: tuple[str, ...] = ()
    deny_write: tuple[str, ...] = ()
    deny_read: tuple[str, ...] = ()
    allow_read: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SandboxNetworkConfig:
    allowed_domains: tuple[str, ...] = ()
    denied_domains: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ShellConfig:
    enabled: bool = True
    sandbox_backend: ShellSandboxBackend = "seatbelt"
    auto_allow_sandboxed: bool = True
    fail_if_unavailable: bool = True
    allow_unsandboxed_commands: bool = True
    filesystem: SandboxFilesystemConfig = field(default_factory=SandboxFilesystemConfig)
    network: SandboxNetworkConfig = field(default_factory=SandboxNetworkConfig)
    default_timeout_ms: int = 120_000
    max_timeout_ms: int = 600_000
    max_output_chars: int = 30_000
    background_on_timeout: bool = True
    environment: ShellEnvironmentMode = "safeSnapshot"


def load_shell_config(cwd: Path, *, home: Path | None = None) -> ShellConfig:
    from agentlab.permission_settings import load_permission_settings

    return load_permission_settings(cwd, home=home).shell_config


def validate_shell_config(config: ShellConfig, _mode=None) -> None:
    if config.default_timeout_ms < 1 or config.default_timeout_ms > config.max_timeout_ms:
        raise ValueError("shell.defaultTimeoutMs must be between 1 and shell.maxTimeoutMs")
    if config.max_timeout_ms > 600_000:
        raise ValueError("shell.maxTimeoutMs cannot exceed 600000")
    if config.max_output_chars < 1 or config.max_output_chars > 150_000:
        raise ValueError("shell.maxOutputChars must be between 1 and 150000")
    if config.sandbox_backend != "seatbelt":
        raise ValueError("sandbox.backend must be seatbelt")
    if config.environment not in {"safeSnapshot", "minimal"}:
        raise ValueError("shell.environment must be safeSnapshot or minimal")


def apply_shell_config_overrides(
    config: ShellConfig,
    *,
    sandbox_backend: ShellSandboxBackend | None = None,
    auto_allow_sandboxed: bool | None = None,
) -> ShellConfig:
    updated = config
    if sandbox_backend is not None:
        updated = replace(updated, sandbox_backend=sandbox_backend)
    if auto_allow_sandboxed is not None:
        updated = replace(updated, auto_allow_sandboxed=auto_allow_sandboxed)
    return updated


def shell_config_from_run_config(run_config: object | None) -> ShellConfig:
    if run_config is None:
        return ShellConfig()
    configured = getattr(run_config, "shell_config", None)
    if isinstance(configured, ShellConfig):
        return configured
    return ShellConfig()
