"""文件工具与工作区工具共用的路径、目标和错误处理。"""

from __future__ import annotations

from pathlib import Path

from agentlab.security.models import PermissionMode
from agentlab.security.paths import resolve_workspace_path
from agentlab.tools.base import Tool, ToolExecutionContext, ToolResult, ToolStatus
from agentlab.workspace.files import FileTarget, WorkspaceFileService
from agentlab.workspace.mutations import FileSnapshot, snapshot_file

MAX_OUTPUT_BYTES = 80_000


# Device files that would hang the process (infinite output or blocking input)
# if read as a text file. Checked by path only; safe devices like /dev/null are
# intentionally omitted. Mirrors Claude Code's BLOCKED_DEVICE_PATHS (no /proc
# aliases on macOS).
BLOCKED_DEVICE_PATHS = frozenset(
    {
        "/dev/zero",
        "/dev/random",
        "/dev/urandom",
        "/dev/full",
        "/dev/stdin",
        "/dev/tty",
        "/dev/console",
        "/dev/stdout",
        "/dev/stderr",
        "/dev/fd/0",
        "/dev/fd/1",
        "/dev/fd/2",
    }
)


class WorkspaceTool(Tool):
    def __init__(self, cwd: Path) -> None:
        self.cwd = cwd.resolve()

    def effective_cwd(self, ctx: ToolExecutionContext | None = None) -> Path:
        sandbox = getattr(ctx, "sandbox", None) if ctx is not None else None
        if sandbox is not None:
            return sandbox.tool_cwd(self.cwd).resolve()
        return self.cwd

    def display_cwd(self, ctx: ToolExecutionContext | None = None) -> Path:
        return self.effective_cwd(ctx)

    def map_model_path_for_context(self, value: str | Path, ctx: ToolExecutionContext | None = None) -> str:
        """Map a main-workspace absolute path into an active child worktree.

        The model sees the parent workspace path in context. File tools execute
        against the isolated worktree, so an in-workspace absolute path must be
        translated before the common path guard evaluates it as an external
        write.
        """

        raw = Path(value).expanduser()
        sandbox = getattr(ctx, "sandbox", None) if ctx is not None else None
        sandbox_path = getattr(sandbox, "path", None) if sandbox is not None else None
        sandbox_cwd = getattr(sandbox, "cwd", None) if sandbox is not None else None
        if not raw.is_absolute() or not getattr(sandbox, "active", False) or sandbox_path is None or sandbox_cwd is None:
            return str(value)
        try:
            relative = raw.resolve(strict=False).relative_to(Path(sandbox_cwd).resolve())
        except ValueError:
            return str(value)
        return str((Path(sandbox_path).resolve() / relative).resolve(strict=False))

    def resolve(self, path: str | Path) -> Path:
        return resolve_workspace_path(self.cwd, path)

    def resolve_for_context(self, path: str | Path, ctx: ToolExecutionContext | None = None) -> Path:
        if ctx is not None and PermissionMode.normalize(ctx.permission_mode) == PermissionMode.PLAN:
            active = str(getattr(ctx.run_config, "plan_write_path", "") or "")
            if active:
                candidate = Path(path).expanduser().resolve(strict=False)
                if candidate == Path(active).expanduser().resolve(strict=False):
                    return candidate
        return resolve_workspace_path(self.effective_cwd(ctx), path)

    def resolve_read_path(self, path: str | Path, ctx: ToolExecutionContext | None = None) -> tuple[Path | None, ToolResult | None]:
        try:
            target = WorkspaceFileService(self.effective_cwd(ctx)).resolve(path, ctx=ctx, require_absolute=False)
            return target.absolute_path, None
        except (ValueError, PermissionError) as exc:
            return None, ToolResult(
                ToolStatus.DENIED if isinstance(exc, PermissionError) else ToolStatus.ERROR,
                str(exc),
                {
                    "error_type": "sensitive_path" if isinstance(exc, PermissionError) else "invalid_path_argument",
                    "model_content": f"{exc}. Session artifacts are not ordinary files; use read_artifact only with an exact artifact_ref/result_ref/transcript_ref returned by a tool.",
                },
            )

    def display_path(self, path: Path, cwd: Path) -> str:
        try:
            return path.relative_to(cwd).as_posix()
        except ValueError:
            return path.as_posix()


def _find_similar_filename(path: Path) -> str | None:
    """Return a sibling file sharing this basename but a different extension.

    Mirrors Claude Code's findSimilarFile: when the model guesses a path that
    does not exist, point it at an existing file with the same stem so the next
    Read lands on real content instead of flailing.
    """
    try:
        entries = list(path.parent.iterdir())
    except OSError:
        return None
    base = path.stem
    for entry in entries:
        try:
            if entry.is_file() and entry.stem == base and entry != path:
                return entry.name
        except OSError:
            continue
    return None


def _suggest_path_under_cwd(requested: Path, cwd: Path) -> Path | None:
    """Detect the "dropped repo folder" pattern and return a corrected path.

    Mirrors Claude Code's suggestPathUnderCwd. When the requested absolute path
    sits under cwd's parent but not under cwd itself, and re-rooting the same
    relative path under cwd exists, suggest that corrected path. This catches
    the common failure where the model builds an absolute path that is missing
    the repository directory component.
    """
    cwd = cwd.resolve()
    requested = requested.resolve(strict=False)
    if requested == cwd:
        return None
    try:
        requested.relative_to(cwd)
        return None
    except ValueError:
        pass
    try:
        relative = requested.relative_to(cwd.parent)
    except ValueError:
        return None
    corrected = cwd / relative
    if corrected.exists():
        return corrected
    return None


def _missing_file_message(display: str, absolute: Path, cwd: Path) -> str:
    """Claude Code style file-not-found message with a corrective suggestion."""
    message = f"File not found: {display}. Note: your current working directory is {cwd}."
    suggestion = _suggest_path_under_cwd(absolute, cwd)
    if suggestion is None:
        similar = _find_similar_filename(absolute)
        if similar is not None:
            suggestion = similar
    if suggestion is not None:
        message += f" Did you mean {suggestion}?"
    return message


def _missing_dir_message(display: str, absolute: Path, cwd: Path) -> str:
    """Claude Code style directory-not-found message with a corrective suggestion."""
    message = f"Directory not found: {display}. Note: your current working directory is {cwd}."
    suggestion = _suggest_path_under_cwd(absolute, cwd)
    if suggestion is not None:
        message += f" Did you mean {suggestion}?"
    return message


def _target_or_error(
    tool: WorkspaceTool,
    value: str,
    ctx: ToolExecutionContext,
    *,
    write: bool = False,
    require_absolute: bool = True,
) -> tuple[FileTarget | None, ToolResult | None]:
    try:
        value = tool.map_model_path_for_context(value, ctx)
        target = WorkspaceFileService(tool.effective_cwd(ctx)).resolve(
            value,
            ctx=ctx,
            write=write,
            require_absolute=require_absolute,
        )
    except PermissionError as exc:
        if getattr(ctx, "session", None) is not None:
            try:
                denied_path = Path(value).expanduser()
                if not denied_path.is_absolute():
                    denied_path = tool.effective_cwd(ctx) / denied_path
                ctx.session.append("security_event", {"event": "file_access_denied", "error_type": "sensitive_path", "path": str(denied_path.resolve(strict=False)), "reason": str(exc)})
            except Exception:
                pass
        return None, ToolResult(
            ToolStatus.DENIED,
            str(exc),
            {"error_type": "sensitive_path", "retryable": False, "recommended_next_action": "Choose a non-sensitive workspace file."},
        )
    except ValueError as exc:
        return None, ToolResult(
            ToolStatus.ERROR,
            str(exc),
            {
                "error_type": "invalid_path_argument",
                "retryable": True,
                "recommended_next_action": "Pass an absolute path within the workspace or an authorized additional directory.",
            },
        )
    return target, None


def _snapshot_target(target: FileTarget, *, allow_binary: bool = True) -> FileSnapshot:
    if target.relative_path is not None:
        return snapshot_file(target.root, target.relative_path, allow_binary=allow_binary)
    return snapshot_file(target.absolute_path.parent, target.absolute_path.name, allow_binary=allow_binary)
