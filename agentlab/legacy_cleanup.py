"""Explicit cleanup for workspace-local AgentLab state that v10 no longer uses."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from agentlab.mcp.config import McpConfig
from agentlab.security.paths import resolve_workspace_path
from agentlab.storage._atomic import atomic_write_bytes, durable_unlink

_LEGACY_STATE_DIRECTORIES = ("sessions", "checkpoints", "apply_transactions")
_LEGACY_NOISE_FILES = (".DS_Store",)


@dataclass(frozen=True, slots=True)
class LegacyCleanupAction:
    kind: str
    path: Path
    target: Path | None = None


@dataclass(slots=True)
class LegacyCleanupPlan:
    workspace: Path
    actions: list[LegacyCleanupAction] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def can_apply(self) -> bool:
        return not self.errors


def plan_legacy_cleanup(workspace: Path, *, migrate_mcp: bool = False) -> LegacyCleanupPlan:
    """Return exact, non-recursive-at-the-root cleanup actions for one workspace."""

    root = workspace.expanduser().resolve()
    plan = LegacyCleanupPlan(workspace=root)
    if not root.is_dir():
        plan.errors.append(f"Refusing cleanup: {root} must be a real workspace directory.")
        return plan
    try:
        agentlab_root = _workspace_target(root, ".agentlab")
    except ValueError as exc:
        plan.errors.append(f"Refusing cleanup: {exc}")
        return plan
    if not agentlab_root.exists():
        return plan
    if agentlab_root.is_symlink() or not agentlab_root.is_dir():
        plan.errors.append(f"Refusing cleanup: {agentlab_root} must be a real directory.")
        return plan

    for name in _LEGACY_STATE_DIRECTORIES:
        path = _planned_workspace_target(plan, root, Path(".agentlab") / name)
        if path is None:
            continue
        _plan_removal(plan, path, expected_directory=True)
    for name in _LEGACY_NOISE_FILES:
        path = _planned_workspace_target(plan, root, Path(".agentlab") / name)
        if path is None:
            continue
        _plan_removal(plan, path, expected_directory=False)

    legacy_mcp = _planned_workspace_target(plan, root, Path(".agentlab") / "mcp.json")
    if legacy_mcp is None:
        return plan
    if legacy_mcp.exists() or legacy_mcp.is_symlink():
        if migrate_mcp:
            target = _planned_workspace_target(plan, root, ".mcp.json")
            if target is not None:
                _plan_mcp_migration(plan, legacy_mcp, target)
        else:
            plan.warnings.append(
                f"Legacy MCP configuration remains at {legacy_mcp}; rerun with --migrate-mcp to move it to {root / '.mcp.json'}."
            )
    return plan


def _workspace_target(workspace: Path, relative: str | Path) -> Path:
    """Validate a fixed cleanup target without resolving away a symlink."""

    candidate = workspace / relative
    resolve_workspace_path(workspace, candidate)
    return candidate


def _planned_workspace_target(plan: LegacyCleanupPlan, workspace: Path, relative: str | Path) -> Path | None:
    try:
        return _workspace_target(workspace, relative)
    except ValueError as exc:
        plan.errors.append(f"Refusing cleanup: {exc}")
        return None


def apply_legacy_cleanup(plan: LegacyCleanupPlan) -> list[Path]:
    """Apply a preflighted plan. Callers must obtain explicit user confirmation."""

    if plan.errors:
        raise ValueError("Legacy cleanup has preflight errors: " + " ".join(plan.errors))

    applied: list[Path] = []
    for action in plan.actions:
        if action.kind == "migrate_mcp":
            assert action.target is not None
            _apply_mcp_migration(action.path, action.target)
        elif action.kind == "remove_directory":
            _remove_directory(action.path)
        elif action.kind == "remove_file":
            _remove_file(action.path)
        else:  # pragma: no cover - actions are constructed internally
            raise ValueError(f"Unknown legacy cleanup action: {action.kind}")
        applied.append(action.path)
    return applied


def format_legacy_cleanup_plan(plan: LegacyCleanupPlan) -> str:
    """Render a dry-run report suitable for the Typer command."""

    lines = [f"Workspace: {plan.workspace}"]
    if plan.actions:
        lines.append("Planned actions:")
        for action in plan.actions:
            if action.kind == "migrate_mcp":
                lines.append(f"- migrate {action.path} -> {action.target}")
            else:
                lines.append(f"- {action.kind.replace('_', ' ')}: {action.path}")
    else:
        lines.append("No legacy workspace state matched the cleanup targets.")
    if plan.warnings:
        lines.append("Warnings:")
        lines.extend(f"- {message}" for message in plan.warnings)
    if plan.errors:
        lines.append("Errors:")
        lines.extend(f"- {message}" for message in plan.errors)
    return "\n".join(lines)


def _plan_removal(plan: LegacyCleanupPlan, path: Path, *, expected_directory: bool) -> None:
    if not path.exists() and not path.is_symlink():
        return
    if path.is_symlink():
        plan.errors.append(f"Refusing cleanup symlink: {path}")
        return
    if expected_directory and path.is_dir():
        plan.actions.append(LegacyCleanupAction("remove_directory", path))
        return
    if not expected_directory and path.is_file():
        plan.actions.append(LegacyCleanupAction("remove_file", path))
        return
    expected = "directory" if expected_directory else "regular file"
    plan.errors.append(f"Refusing cleanup: {path} is not the expected {expected}.")


def _plan_mcp_migration(plan: LegacyCleanupPlan, source: Path, target: Path) -> None:
    if source.is_symlink() or not source.is_file():
        plan.errors.append(f"Refusing MCP migration: {source} must be a regular file.")
        return
    try:
        source_data = json.loads(source.read_text(encoding="utf-8"))
        McpConfig.model_validate(source_data)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        plan.errors.append(f"Cannot migrate legacy MCP configuration {source}: {exc}")
        return
    if target.exists() or target.is_symlink():
        if target.is_symlink() or not target.is_file():
            plan.errors.append(f"Cannot migrate MCP configuration: target {target} is not a regular file.")
            return
        try:
            target_data = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            plan.errors.append(f"Cannot compare MCP migration target {target}: {exc}")
            return
        if _canonical_json(source_data) != _canonical_json(target_data):
            plan.errors.append(f"Cannot migrate MCP configuration: {target} already exists with different content.")
            return
    plan.actions.append(LegacyCleanupAction("migrate_mcp", source, target))


def _canonical_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _remove_directory(path: Path) -> None:
    if not path.exists():
        return
    if path.is_symlink() or not path.is_dir():
        raise ValueError(f"Refusing to remove non-directory legacy target: {path}")
    shutil.rmtree(path)


def _remove_file(path: Path) -> None:
    if not path.exists():
        return
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Refusing to remove non-file legacy target: {path}")
    durable_unlink(path)


def _apply_mcp_migration(source: Path, target: Path) -> None:
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"Refusing to migrate non-file legacy MCP configuration: {source}")
    source_bytes = source.read_bytes()
    try:
        source_data = json.loads(source_bytes.decode("utf-8"))
        McpConfig.model_validate(source_data)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"Legacy MCP configuration became invalid before migration: {exc}") from exc
    if target.exists() or target.is_symlink():
        if target.is_symlink() or not target.is_file():
            raise ValueError(f"Refusing to overwrite MCP migration target: {target}")
        target_data = json.loads(target.read_text(encoding="utf-8"))
        if _canonical_json(source_data) != _canonical_json(target_data):
            raise ValueError(f"Refusing to overwrite different MCP migration target: {target}")
    else:
        atomic_write_bytes(target, source_bytes)
    durable_unlink(source)
