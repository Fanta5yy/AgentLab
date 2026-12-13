"""Helpers for retaining complete tool output outside the tools package graph."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from uuid import uuid4

if TYPE_CHECKING:
    from agentlab.tools.base import ToolExecutionContext


def preview_with_artifact(
    *,
    ctx: ToolExecutionContext,
    tool_name: str,
    full_content: str,
    metadata: dict[str, Any] | None = None,
    limit: int | None = None,
) -> tuple[str, dict[str, Any]]:
    """Return a model-sized preview and persist full content when truncated."""

    updated = dict(metadata or {})
    output_limit = max(1, int(limit if limit is not None else ctx.output_limit))
    if len(full_content) <= output_limit:
        updated.setdefault("truncated_for_model", False)
        return full_content, updated

    artifact_meta = write_tool_artifact(ctx=ctx, tool_name=tool_name, full_content=full_content, metadata=updated)
    updated.update(artifact_meta)
    updated["truncated"] = True
    updated["truncated_for_model"] = True
    artifact_ref = str(updated.get("artifact_ref") or "")
    suffix = "\n[truncated_for_model]"
    if artifact_ref:
        suffix += f"\nFull output retained in {artifact_ref}; use read_artifact with that exact ref if needed."
    preview_limit = max(0, output_limit - len(suffix) - 1)
    return full_content[:preview_limit].rstrip() + suffix, updated


def write_tool_artifact(
    *,
    ctx: ToolExecutionContext,
    tool_name: str,
    full_content: str,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    session = ctx.artifact_session or ctx.session
    writer = getattr(session, "write_tool_result_artifact", None)
    if writer is None:
        return {}
    tool_call_id = ctx.tool_call_id or str((metadata or {}).get("tool_call_id") or "") or f"{tool_name}-{uuid4().hex[:12]}"
    return dict(writer(tool_call_id=tool_call_id, tool_name=tool_name, content=full_content, metadata=metadata or {}))
