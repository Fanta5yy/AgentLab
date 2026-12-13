"""按会话引用读取完整工具结果和子代理产物。"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from agentlab.security.models import ToolCapability
from agentlab.tools.base import ToolAnnotations, ToolExecutionContext, ToolResult, ToolStatus
from agentlab.tools.files.common import WorkspaceTool
from agentlab.tools.files.read import MAX_READ_BYTES


class ReadToolResultArgs(BaseModel):
    path: str
    max_bytes: int = Field(default=MAX_READ_BYTES, ge=1, le=500_000)


class ReadArtifactArgs(BaseModel):
    path: str = ""
    ref: str = ""
    max_bytes: int = Field(default=MAX_READ_BYTES, ge=1, le=500_000)


class ReadToolResultTool(WorkspaceTool):
    name = "read_tool_result"
    description = "Read a content-addressed tool-result artifact from the current AgentLab session."
    prompt_guidance = "Use only an exact artifacts/<sha256> ref returned by a tool. For subagent transcripts (subagents/<agent-id>.jsonl), use read_artifact instead. Do not read or poll your own transcript."
    args_model = ReadToolResultArgs
    read_only = True
    annotations = ToolAnnotations(read_only=True, side_effects=False, capabilities=(ToolCapability.READ_WORKSPACE,), path_arg="path")

    async def run(self, args: ReadToolResultArgs, ctx: ToolExecutionContext) -> ToolResult:
        session = ctx.artifact_session or ctx.session
        if session is None:
            return ToolResult(ToolStatus.ERROR, "read_tool_result requires an active session.", {"error_type": "tool_error"})
        raw_path = args.path.strip()
        target = _resolve_session_artifact(session, raw_path, artifacts_only=True)
        if target is None:
            message = "Tool result ref must look like artifacts/<sha256>. For subagent transcripts, use read_artifact with the exact subagents/<agent-id>.jsonl ref returned by a tool. Do not read or poll your own transcript."
            return ToolResult(
                ToolStatus.ERROR,
                message,
                {"error_type": "artifact_path_invalid", "model_content": message, "retryable": False},
            )
        if not target.exists() or not target.is_file():
            return ToolResult(
                ToolStatus.ERROR,
                f"Tool result not found: {raw_path}",
                {
                    "error_type": "tool_error",
                    "model_content": _artifact_path_help(session, f"Tool result not found: {raw_path}"),
                },
            )
        data = target.read_bytes()[: args.max_bytes]
        text = data.decode("utf-8", errors="replace")
        truncated = target.stat().st_size > args.max_bytes
        suffix = "\n[truncated]" if truncated else ""
        return ToolResult(
            ToolStatus.OK,
            text + suffix,
            {"files_read": [raw_path], "tool_result_path": raw_path, "truncated": truncated},
        )


class ReadArtifactTool(WorkspaceTool):
    name = "read_artifact"
    description = "Read an exact artifacts/<sha256> or subagents/<agent-id>.jsonl ref returned by a tool."
    prompt_guidance = "Read another agent's transcript only when its compact handoff is insufficient. Do not read or poll your own transcript; use SendMessage(wait=true) to join a specific running worker."
    args_model = ReadArtifactArgs
    read_only = True
    annotations = ToolAnnotations(read_only=True, side_effects=False, capabilities=(ToolCapability.READ_WORKSPACE,), permission_subject="read_artifact", plan_safe=True)

    async def run(self, args: ReadArtifactArgs, ctx: ToolExecutionContext) -> ToolResult:
        session = ctx.artifact_session or ctx.session
        if session is None:
            return ToolResult(ToolStatus.ERROR, "read_artifact requires an active session.", {"error_type": "tool_error", "retryable": False})
        raw_path = (args.ref or args.path).strip()
        if not raw_path:
            return ToolResult(ToolStatus.ERROR, "read_artifact requires path or ref.", {"error_type": "validation_error", "retryable": False})
        target = _resolve_session_artifact(session, raw_path)
        if target is None:
            return ToolResult(
                ToolStatus.ERROR,
                "Artifact ref must be artifacts/<sha256> or subagents/<agent-id>.jsonl.",
                {
                    "error_type": "artifact_path_invalid",
                    "model_content": _artifact_path_help(session, "Artifact path is not in the allowed session artifact set."),
                    "retryable": False,
                },
            )
        if not target.exists() or not target.is_file():
            return ToolResult(
                ToolStatus.ERROR,
                f"Artifact not found: {raw_path}",
                {
                    "error_type": "artifact_not_found",
                    "model_content": _artifact_path_help(session, f"Artifact not found: {raw_path}"),
                    "retryable": False,
                },
            )
        data = target.read_bytes()[: args.max_bytes]
        text = data.decode("utf-8", errors="replace")
        truncated = target.stat().st_size > args.max_bytes
        suffix = "\n[truncated]" if truncated else ""
        artifact_ref = raw_path
        return ToolResult(
            ToolStatus.OK,
            text + suffix,
            {
                "files_read": [artifact_ref],
                "artifact_ref": artifact_ref,
                "tool_result_path": artifact_ref if artifact_ref.startswith("artifacts/") else "",
                "truncated": truncated,
                "retryable": False,
            },
        )


def _resolve_session_artifact(session: object, raw_path: str, *, artifacts_only: bool = False) -> Path | None:
    path = Path(raw_path)
    if path.is_absolute() or ".." in path.parts:
        return None
    if len(path.parts) == 2 and path.parts[0] == "artifacts" and len(path.parts[1]) == 64:
        try:
            int(path.parts[1], 16)
        except ValueError:
            return None
        return session.artifacts.path_for(path.parts[1])
    if not artifacts_only and len(path.parts) == 2 and path.parts[0] == "subagents" and path.parts[1].endswith(".jsonl"):
        target = (session.session_dir / path).resolve(strict=False)
        try:
            target.relative_to(session.session_dir.resolve(strict=False))
        except ValueError:
            return None
        return target
    return None


def _artifact_path_help(session: object, message: str) -> str:
    session_dir = getattr(session, "session_dir", None)
    lines = [message, "Use read_artifact with an exact path returned as artifact_ref/result_ref/transcript_ref by a tool."]
    if not isinstance(session_dir, Path) or not session_dir.exists():
        return "\n".join(lines)
    paths: list[str] = []
    artifact_root = session_dir / "artifacts"
    if artifact_root.exists():
        paths.extend(f"artifacts/{item.name}" for item in sorted(artifact_root.iterdir())[:10] if item.is_file())
    subagents_root = session_dir / "subagents"
    if subagents_root.exists():
        paths.extend(f"subagents/{item.name}" for item in sorted(subagents_root.glob("*.jsonl"))[:10])
    if paths:
        lines.append("Available artifact paths:")
        lines.extend(f"- {path}" for path in paths[:20])
    else:
        lines.append("No current-session artifact files are available.")
    return "\n".join(lines)
