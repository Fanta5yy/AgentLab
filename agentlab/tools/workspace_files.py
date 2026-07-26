"""Canonical path handling shared by model-facing file tools.

The model API deliberately uses absolute paths, while the transaction layer
stores workspace-relative paths.  Keeping that translation here prevents a
tool-specific path rule from accidentally becoming a capability escalation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from agentlab.permissions import PermissionMode, is_sensitive_path, permission_context_from_run_config


@dataclass(frozen=True, slots=True)
class FileTarget:
    absolute_path: Path
    root: Path
    relative_path: str | None
    resource_id: str
    additional_directory: bool = False

    @property
    def is_workspace(self) -> bool:
        return self.relative_path is not None


class WorkspaceFileService:
    """Normalize and authorize one file-system target for every file tool."""

    def __init__(self, workspace: Path) -> None:
        self.workspace = workspace.resolve()

    def resolve(
        self,
        value: str | Path,
        *,
        ctx=None,
        write: bool = False,
        require_absolute: bool = True,
    ) -> FileTarget:
        raw = Path(value).expanduser()
        if require_absolute and not raw.is_absolute():
            raise ValueError(f"file_path must be an absolute path: {value}")
        candidate = raw if raw.is_absolute() else self.workspace / raw
        resolved = candidate.resolve(strict=False)
        try:
            relative = resolved.relative_to(self.workspace)
        except ValueError:
            relative = None
        if relative is not None:
            if is_sensitive_path(resolved, self.workspace):
                raise PermissionError(f"sensitive path is not available to file tools: {resolved}")
            return FileTarget(resolved, self.workspace, relative.as_posix(), f"workspace:{relative.as_posix()}")

        context = permission_context_from_run_config(
            getattr(ctx, "run_config", None),
            mode=getattr(ctx, "permission_mode", PermissionMode.DEFAULT),
        )
        for root in context.additional_read_directories:
            authorized_root = root.expanduser().resolve(strict=False)
            try:
                child = resolved.relative_to(authorized_root)
            except ValueError:
                continue
            if write:
                raise ValueError(f"writes outside the workspace are not allowed: {resolved}")
            # Additional roots are user-authorized, but credentials and .env
            # files inside them remain protected.
            if _sensitive_component(resolved):
                raise PermissionError(f"sensitive path is not available to file tools: {resolved}")
            return FileTarget(resolved, authorized_root, None, f"additional:{resolved}", additional_directory=True)
        raise ValueError(f"path is outside the workspace or authorized additional directories: {resolved}")


def _sensitive_component(path: Path) -> bool:
    for part in path.parts:
        if part in {".agentlab", ".ssh", ".aws", ".config", "id_rsa", "id_ed25519"}:
            return True
        if part.startswith(".env") or part.endswith((".pem", ".key")):
            return True
    return False
