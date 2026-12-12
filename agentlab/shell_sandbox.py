"""Backend-neutral policy compilation for AgentLab shell sandboxing."""

from __future__ import annotations

import re
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from agentlab.permissions import sensitive_path_roots
from agentlab.shell_config import ShellConfig
from agentlab.shell_policy import ShellPolicyReport


@dataclass(frozen=True, slots=True)
class SandboxStatus:
    """Availability and capability report for one shell sandbox backend."""

    backend: str
    available: bool
    reason: str
    capabilities: tuple[str, ...] = ()
    profile_compilation: str = "not_checked"

    def metadata(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "available": self.available,
            "reason": self.reason,
            "capabilities": list(self.capabilities),
            "profile_compilation": self.profile_compilation,
        }


@dataclass(frozen=True, slots=True)
class SandboxViolation:
    """Auditable evidence that a sandbox boundary blocked a shell action."""

    kind: str
    summary: str
    evidence: str

    def metadata(self) -> dict[str, str]:
        return {"kind": self.kind, "summary": self.summary, "evidence": self.evidence}


@dataclass(frozen=True, slots=True)
class SandboxFailure:
    """A retry-relevant sandbox block, distinct from diagnostic noise."""

    kind: str
    reason: str
    evidence: tuple[SandboxViolation, ...]

    def metadata(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "reason": self.reason,
            "evidence": [item.metadata() for item in self.evidence],
        }


def detect_sandbox_violations(
    *, sandboxed: bool, stderr: str, blocked_hosts: tuple[str, ...] = ()
) -> tuple[SandboxViolation, ...]:
    """Classify sandbox denials without changing normal shell exit semantics."""

    if not sandboxed:
        return ()
    violations: list[SandboxViolation] = []
    for host in blocked_hosts:
        violations.append(
            SandboxViolation("network", f"Network host blocked: {host}", host)
        )
    for line in stderr.splitlines():
        normalized = line.strip()
        lower = normalized.lower()
        # Apple Git may unsuccessfully refresh xcrun's optional shared cache
        # while the requested Git operation still completes.  The sandbox is
        # deliberately not allowed to grant the whole Darwin temp directory;
        # this diagnostic is therefore non-fatal compatibility noise, not a
        # blocked workspace or network operation.
        if "xcrun_db" in lower and "couldn't" in lower:
            continue
        if "operation not permitted" in lower or "permission denied" in lower:
            violations.append(
                SandboxViolation("filesystem", "Seatbelt denied a protected operation", normalized[:500])
            )
    seen: set[tuple[str, str]] = set()
    return tuple(
        violation
        for violation in violations
        if not ((key := (violation.kind, violation.evidence)) in seen or seen.add(key))
    )


def classify_sandbox_failure(*, return_code: int | None, violations: tuple[SandboxViolation, ...]) -> SandboxFailure | None:
    """Only a failed command can be retried for a sandbox boundary issue."""

    if return_code in {None, 0} or not violations:
        return None
    kinds = {item.kind for item in violations}
    if "network" in kinds:
        return SandboxFailure("network", "sandbox network policy blocked the command", violations)
    return SandboxFailure("filesystem", "Seatbelt blocked a filesystem operation", violations)


@dataclass(frozen=True, slots=True)
class EffectiveSandboxPolicy:
    """Resolved filesystem and network inputs consumed by a sandbox backend."""

    workspace: Path
    cwd: Path
    runtime_dir: Path
    config: ShellConfig
    report: ShellPolicyReport
    additional_read_directories: tuple[Path, ...] = ()
    proxy_port: int = 0

    @property
    def read_roots(self) -> tuple[Path, ...]:
        workspace = self.workspace.resolve()
        roots = [Path("/")]
        roots.extend(_resolve_setting_path(workspace, value) for value in self.config.filesystem.allow_read)
        roots.extend(self.write_roots)
        return _unique_paths(roots)

    @property
    def write_roots(self) -> tuple[Path, ...]:
        workspace = self.workspace.resolve()
        roots = [workspace, self.runtime_dir.resolve()]
        roots.extend(_resolve_setting_path(workspace, value) for value in self.config.filesystem.allow_write)
        return _unique_paths(roots)

    @property
    def metadata_roots(self) -> tuple[Path, ...]:
        """Exact ancestors needed for safe absolute-path traversal.

        ``mkdir -p /Users/.../workspace/new`` probes every existing ancestor.
        Seatbelt needs metadata access for those probes, but never write access
        outside the explicit write roots.
        """

        paths: list[Path] = [Path("/bin"), Path("/sbin"), Path("/etc"), Path("/var"), Path("/tmp")]
        for root in (*self.read_roots, *self.write_roots):
            resolved = root.resolve(strict=False)
            paths.append(resolved)
            paths.extend(resolved.parents)
        return _unique_paths(paths)

    def summary(self) -> dict[str, object]:
        return {
            "read_root_count": len(self.read_roots),
            "write_root_count": len(self.write_roots),
            "metadata_root_count": len(self.metadata_roots),
            "proxy_port": self.proxy_port,
        }


@dataclass(frozen=True, slots=True)
class SandboxExecution:
    argv: tuple[str, ...]
    sandboxed: bool
    backend: str
    profile_path: Path | None = None


class ShellSandboxBackend(Protocol):
    def status(self) -> SandboxStatus: ...

    def prepare(self, policy: EffectiveSandboxPolicy, wrapper_path: Path) -> SandboxExecution: ...


class SeatbeltBackend:
    """macOS Seatbelt implementation of the shell sandbox contract."""

    def status(self) -> SandboxStatus:
        executable = shutil.which("sandbox-exec")
        if sys.platform != "darwin":
            return SandboxStatus("seatbelt", False, "Seatbelt is only available on macOS")
        if not executable:
            return SandboxStatus("seatbelt", False, "sandbox-exec was not found on PATH")
        try:
            probe = subprocess.run(
                [executable, "-p", "(version 1) (allow default)", "/usr/bin/true"],
                check=False,
                capture_output=True,
                timeout=2,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return SandboxStatus("seatbelt", False, f"sandbox-exec profile probe failed: {exc}")
        if probe.returncode != 0:
            detail = probe.stderr.decode("utf-8", errors="replace").strip()
            return SandboxStatus("seatbelt", False, f"sandbox-exec profile probe failed: {detail or probe.returncode}")
        return SandboxStatus(
            "seatbelt",
            True,
            "sandbox-exec and generated profiles are usable",
            ("filesystem", "loopback_proxy", "process_groups"),
            "ready",
        )

    def prepare(self, policy: EffectiveSandboxPolicy, wrapper_path: Path) -> SandboxExecution:
        profile_path = policy.runtime_dir / "seatbelt.sb"
        profile_path.write_text(compile_seatbelt_profile(policy), encoding="utf-8")
        return SandboxExecution(
            ("/usr/bin/sandbox-exec", "-f", str(profile_path), "/bin/zsh", "-df", str(wrapper_path)),
            True,
            "seatbelt",
            profile_path,
        )


class ContainerBackend:
    """Use an isolation boundary provisioned by the trusted container launcher.

    This is an explicit host contract, not a container detector or fallback.
    The launcher must use an unprivileged user, drop capabilities, isolate
    networking and expose only the workspace and session output.
    """

    def status(self) -> SandboxStatus:
        available = (sys.platform == "linux" and Path("/.dockerenv").exists()
                     and os.getenv("AGENTLAB_CONTAINER_SANDBOX") == "1" and os.getuid() != 0)
        return SandboxStatus("container", available,
                             "host-provisioned unprivileged container" if available else "no trusted unprivileged container contract",
                             ("container_filesystem", "isolated_network", "process_groups") if available else (),
                             "host_provisioned" if available else "not_checked")

    def prepare(self, policy: EffectiveSandboxPolicy, wrapper_path: Path) -> SandboxExecution:
        if not self.status().available:
            raise RuntimeError("Container sandbox contract is unavailable")
        return SandboxExecution(("/bin/zsh", "-df", str(wrapper_path)), True, "container")


def shell_sandbox_backend(config: ShellConfig) -> ShellSandboxBackend:
    """Select an explicit backend; never fall back to an ordinary shell."""

    return ContainerBackend() if config.sandbox_backend == "container" else SeatbeltBackend()


def compile_seatbelt_profile(policy: EffectiveSandboxPolicy) -> str:
    """Compile one immutable, least-privilege Seatbelt profile."""

    workspace = policy.workspace.resolve()
    lines = [
        "(version 1)",
        "(deny default)",
        "(allow process*)",
        "(allow sysctl-read)",
        "(allow mach-lookup)",
        '(allow file-read-data (literal "/"))',
        '(allow file-read* (literal "/dev/null"))',
        '(allow file-read* (literal "/dev/urandom"))',
        '(allow file-write* (literal "/dev/null"))',
    ]
    for path in policy.metadata_roots:
        lines.append(f'(allow file-read-metadata (literal "{_escape_sb(path)}"))')
    for path in policy.read_roots:
        lines.append(f'(allow file-read* (subpath "{_escape_sb(path)}"))')
    for path in (Path.home() / ".gitconfig", Path.home() / ".config" / "git" / "config"):
        if path.exists():
            lines.append(f'(allow file-read* (literal "{_escape_sb(path.resolve())}"))')
    lines.append("(allow file-write*")
    for path in policy.write_roots:
        lines.append(f'  (subpath "{_escape_sb(path)}")')
    lines.append(")")
    lines.extend(_sensitive_denies(workspace, policy))
    for value in policy.config.filesystem.deny_read:
        lines.append(_deny_path("file-read*", _resolve_setting_path(workspace, value)))
    for value in policy.config.filesystem.deny_write:
        lines.append(_deny_path("file-write*", _resolve_setting_path(workspace, value)))
    lines.append("(deny network*)")
    # JVM client sockets bind an ephemeral wildcard address before connecting.
    # Binding alone grants no communication: inbound remains loopback-only
    # and outbound remains restricted to the reviewed proxy.
    lines.append('(allow network-bind)')
    lines.append('(allow network-inbound (local ip "localhost:*"))')
    if policy.proxy_port:
        lines.append(f'(allow network-outbound (remote ip "localhost:{policy.proxy_port}"))')
    for port in policy.report.approved_local_ports:
        lines.append(f'(allow network-outbound (remote ip "localhost:{port}"))')
    return "\n".join(lines) + "\n"


def _sensitive_denies(workspace: Path, policy: EffectiveSandboxPolicy) -> list[str]:
    lines: list[str] = []
    # Credential files (.env, ~/.ssh, key material, browser stores) are
    # intentionally readable: exfiltration is gated by the loopback network
    # proxy + hostname approval, mirroring Claude Code. Only AgentLab control
    # data stays denied at the OS boundary. Writes of credentials are already
    # impossible because the profile only grants writes inside the workspace
    # and the exact approved external roots.
    workspace_sensitive = {
        (workspace / ".agentlab").resolve(strict=False),
        (workspace / ".mcp.json").resolve(strict=False),
    }
    for path in sensitive_path_roots(workspace):
        resolved = path.resolve(strict=False)
        # Workspace control paths stay listable (metadata) but deny content
        # reads; HOME control data is denied wholesale.
        read_operation = "file-read-data" if resolved in workspace_sensitive else "file-read*"
        lines.append(_deny_path(read_operation, resolved))
        lines.append(_deny_path("file-write*", resolved))
    git = workspace / ".git"
    if policy.report.plan.git_metadata_write:
        lines.extend(
            [
                _deny_path("file-write*", git / "hooks"),
                _deny_path("file-write*", git / "config", literal=True),
                _deny_path("file-write*", git / "config.worktree", literal=True),
            ]
        )
    else:
        lines.append(_deny_path("file-write*", git))
    return lines


def _unique_paths(paths: list[Path] | tuple[Path, ...]) -> tuple[Path, ...]:
    """Keep lexical and canonical spellings for macOS firmlinks/symlinks."""

    variants: set[Path] = set()
    for path in paths:
        lexical = path.expanduser().absolute()
        variants.add(lexical)
        variants.add(lexical.resolve(strict=False))
    return tuple(sorted(variants, key=str))


def _deny_path(operation: str, path: Path, *, literal: bool = False) -> str:
    form = "literal" if literal or path.suffix else "subpath"
    return f'(deny {operation} ({form} "{_escape_sb(path.resolve(strict=False))}"))'


def _resolve_setting_path(workspace: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve(strict=False) if path.is_absolute() else (workspace / path).resolve(strict=False)


def _escape_sb(path: Path) -> str:
    return str(path).replace("\\", "\\\\").replace('"', '\\"')
