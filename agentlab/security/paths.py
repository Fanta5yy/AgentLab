"""工作区路径边界和敏感文件判定。"""

from __future__ import annotations

from pathlib import Path

# Read-side sensitivity is intentionally narrow: only AgentLab control data and
# MCP config are denied to file tools. Credential files (.env, ~/.ssh, key
# material, browser stores) are readable like any workspace file; exfiltration
# is gated by the network sandbox + hostname approval, and writes are protected
# by is_protected_write_path / the Seatbelt workspace boundary. This mirrors
# Claude Code, which has no credential read-deny (only .mcp.json / .claude.json
# in DANGEROUS_FILES) and relies on network gating plus prompt discipline.
_SENSITIVE_COMPONENTS = {".agentlab"}
_SENSITIVE_FILENAMES = {".mcp.json"}


def resolve_workspace_path(cwd: Path, value: str | Path) -> Path:
    """Resolve a path and ensure it stays under cwd."""

    cwd = cwd.resolve()
    candidate = Path(value)
    if not candidate.is_absolute() and ".." in candidate.parts:
        raise ValueError(f"path escapes workspace: {value}")
    if not candidate.is_absolute():
        candidate = cwd / candidate
    resolved = candidate.resolve()
    try:
        resolved.relative_to(cwd)
    except ValueError as exc:
        raise ValueError(f"path escapes workspace: {value}") from exc
    return resolved


def sensitive_path_reason(path: Path, cwd: Path | None = None) -> str:
    """Return the hard read-deny reason shared by file tools and Shell.

    Read-side denial covers only AgentLab control data: the ``.agentlab``
    directory, workspace ``.mcp.json``, and Git control files (hooks/config).
    Real credentials (``.env``, ``~/.ssh``, key material, browser stores) are
    intentionally readable — like Claude Code, the exfiltration boundary is the
    network sandbox + hostname approval, not a credential read-deny. Writes of
    control paths remain protected by :func:`is_protected_write_path` and the
    Seatbelt workspace boundary.
    """

    resolved = path.expanduser().resolve(strict=False)
    workspace = cwd.expanduser().resolve(strict=False) if cwd is not None else None
    relative_to_workspace: Path | None = None
    if workspace is not None:
        try:
            relative_to_workspace = resolved.relative_to(workspace)
        except ValueError:
            pass
    inspected_parts = relative_to_workspace.parts if relative_to_workspace is not None else resolved.parts
    lowered = tuple(part.lower() for part in inspected_parts)
    name = resolved.name.lower()
    if any(part in _SENSITIVE_COMPONENTS for part in lowered):
        return "AgentLab control directory"
    if name in _SENSITIVE_FILENAMES:
        return "AgentLab control file"
    # Git internal control files are never read by tools; the Seatbelt write
    # boundary already blocks their modification.
    if relative_to_workspace is not None:
        relative_lowered = tuple(part.lower() for part in relative_to_workspace.parts)
        if any(part in {".git"} for part in relative_lowered) and name in {
            "hooks",
            "config",
            "config.worktree",
            "config.local",
            "index",
            "HEAD",
            "objects",
            "refs",
        }:
            return "Git internal control path"

    roots = sensitive_path_roots(cwd)
    if relative_to_workspace is not None and workspace is not None:
        roots = (workspace / ".agentlab", workspace / ".mcp.json")
    for root in roots:
        root = root.resolve(strict=False)
        try:
            resolved.relative_to(root)
            return "AgentLab control data"
        except ValueError:
            continue
    return ""


def sensitive_path_roots(cwd: Path | None = None) -> tuple[Path, ...]:
    """Read-side sensitive roots — AgentLab control data only.

    Credential stores under HOME are deliberately absent: reading them is
    allowed (network egress is gated), and writing them is already impossible
    because the Seatbelt profile only grants writes inside the workspace and
    the exact approved external roots.
    """

    home = Path.home().expanduser().resolve(strict=False)
    roots = [home / ".agentlab"]
    if cwd is not None:
        workspace = cwd.expanduser().resolve(strict=False)
        roots.extend((workspace / ".agentlab", workspace / ".mcp.json"))
    return tuple(roots)


def is_sensitive_path(path: Path, cwd: Path | None = None) -> bool:
    return bool(sensitive_path_reason(path, cwd))


def is_protected_write_path(path: Path, cwd: Path) -> bool:
    resolved = path.expanduser().resolve(strict=False)
    if is_sensitive_path(resolved, cwd):
        return True
    try:
        relative_parts = tuple(part.lower() for part in resolved.relative_to(cwd.resolve()).parts)
    except ValueError:
        return False
    return any(part in {".git", ".agentlab"} for part in relative_parts)
