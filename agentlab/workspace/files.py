"""Canonical path handling shared by model-facing file tools.

The model API deliberately uses absolute paths, while the transaction layer
stores workspace-relative paths.  Keeping that translation here prevents a
tool-specific path rule from accidentally becoming a capability escalation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from agentlab.security.models import PermissionMode, effective_permission_policy, permission_context_from_run_config
from agentlab.security.paths import is_sensitive_path, sensitive_path_reason
from agentlab.security.permissions import is_active_plan_path


@dataclass(frozen=True, slots=True)
class FileTarget:
    absolute_path: Path
    root: Path
    relative_path: str | None
    resource_id: str
    additional_directory: bool = False

    @property
    def is_workspace(self) -> bool:
        return not self.additional_directory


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
        if is_active_plan_path(
            resolved,
            mode=getattr(ctx, "permission_mode", PermissionMode.DEFAULT),
            run_config=getattr(ctx, "run_config", None),
        ):
            return FileTarget(resolved, resolved.parent, resolved.name, f"plan:{resolved}", additional_directory=True)
        try:
            relative = resolved.relative_to(self.workspace)
        except ValueError:
            relative = None
        if relative is not None:
            context = permission_context_from_run_config(
                getattr(ctx, "run_config", None),
                mode=getattr(ctx, "permission_mode", PermissionMode.DEFAULT),
            )
            if not write and is_sensitive_path(resolved, self.workspace) and not effective_permission_policy(context).dangerous_bypass:
                raise PermissionError(f"sensitive path is not available to file tools: {resolved} ({sensitive_path_reason(resolved, self.workspace)})")
            return FileTarget(resolved, self.workspace, relative.as_posix(), f"workspace:{relative.as_posix()}")

        context = permission_context_from_run_config(
            getattr(ctx, "run_config", None),
            mode=getattr(ctx, "permission_mode", PermissionMode.DEFAULT),
        )
        policy = effective_permission_policy(context)
        if write:
            tool_call_id = str(getattr(ctx, "tool_call_id", "") or "")
            if not policy.dangerous_bypass and not any(grant.permits(resolved, tool_call_id=tool_call_id) for grant in policy.external_write_grants):
                raise ValueError(f"writes outside the workspace require an exact approved grant: {resolved}")
            if is_sensitive_path(resolved, self.workspace) and not policy.dangerous_bypass:
                raise PermissionError(f"sensitive external path cannot be written: {resolved}")
            return FileTarget(resolved, resolved.parent, resolved.name, f"external:{resolved}", additional_directory=True)
        if is_sensitive_path(resolved, self.workspace) and not policy.dangerous_bypass:
            raise PermissionError(f"sensitive path is not available to file tools: {resolved} ({sensitive_path_reason(resolved, self.workspace)})")
        return FileTarget(resolved, resolved.parent, None, f"external:{resolved}", additional_directory=True)
