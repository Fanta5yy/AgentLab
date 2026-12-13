"""Bash and Seatbelt configuration."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

ShellSandboxBackend = Literal["seatbelt", "container"]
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
    allowed_ports: tuple[int, ...] = (80, 443)


@dataclass(frozen=True, slots=True)
class ShellConfig:
    enabled: bool = True
    sandbox_backend: ShellSandboxBackend = "seatbelt"
    filesystem: SandboxFilesystemConfig = field(default_factory=SandboxFilesystemConfig)
    network: SandboxNetworkConfig = field(default_factory=SandboxNetworkConfig)
    default_timeout_ms: int = 120_000
    max_timeout_ms: int = 600_000
    max_output_chars: int = 30_000
    background_on_timeout: bool = True
    allow_background: bool = True
    allow_unsandboxed_fallback: bool = True
    interactive_stall_ms: int = 20_000
    environment: ShellEnvironmentMode = "safeSnapshot"
    trusted_bootstrap: bool = False


def load_shell_config(cwd: Path, *, home: Path | None = None) -> ShellConfig:
    from agentlab.security.settings import load_permission_settings

    return load_permission_settings(cwd, home=home).shell_config


def validate_shell_config(config: ShellConfig, _mode=None) -> None:
    if config.default_timeout_ms < 1 or config.default_timeout_ms > config.max_timeout_ms:
        raise ValueError("shell.defaultTimeoutMs must be between 1 and shell.maxTimeoutMs")
    if config.max_timeout_ms > 600_000:
        raise ValueError("shell.maxTimeoutMs cannot exceed 600000")
    if config.max_output_chars < 1 or config.max_output_chars > 150_000:
        raise ValueError("shell.maxOutputChars must be between 1 and 150000")
    if config.interactive_stall_ms < 1_000 or config.interactive_stall_ms > config.max_timeout_ms:
        raise ValueError("shell.interactiveStallMs must be between 1000 and shell.maxTimeoutMs")
    if config.sandbox_backend not in {"seatbelt", "container"}:
        raise ValueError("sandbox.backend must be seatbelt or container")
    if config.environment not in {"safeSnapshot", "minimal"}:
        raise ValueError("shell.environment must be safeSnapshot or minimal")
    if not isinstance(config.trusted_bootstrap, bool):
        raise ValueError("shell.trustedBootstrap must be a boolean")
    if not isinstance(config.allow_unsandboxed_fallback, bool):
        raise ValueError("sandbox.allowUnsandboxedFallback must be a boolean")
    if any(
        isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65_535
        for port in config.network.allowed_ports
    ):
        raise ValueError("sandbox.network.allowedPorts must contain ports between 1 and 65535")
    if len(set(config.network.allowed_ports)) != len(config.network.allowed_ports):
        raise ValueError("sandbox.network.allowedPorts must not contain duplicate ports")


def apply_shell_config_overrides(
    config: ShellConfig,
    *,
    sandbox_backend: ShellSandboxBackend | None = None,
) -> ShellConfig:
    updated = config
    if sandbox_backend is not None:
        updated = replace(updated, sandbox_backend=sandbox_backend)
    return updated


def shell_config_from_run_config(run_config: object | None) -> ShellConfig:
    if run_config is None:
        return ShellConfig()
    configured = getattr(run_config, "shell_config", None)
    if isinstance(configured, ShellConfig):
        return configured
    return ShellConfig()
