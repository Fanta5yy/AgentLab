"""Atomic multi-file patch tool backed by the shared mutation planner."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from agentlab.core.file_mutations import (
    FileMutationError,
    ReadReceipt,
    ReadStateCache,
    commit_prepared,
    prepare_patch,
    snapshot_file,
)
from agentlab.permissions import ToolCapability
from agentlab.tools.base import ToolAnnotations, ToolExecutionContext, ToolResult, ToolStatus
from agentlab.tools.filesystem import WorkspaceTool, _mutation_error_result, _mutation_success_result
from agentlab.tools.patch_format import PatchFormatError, parse_patch


@dataclass(slots=True)
class FileChange:
    path: str
    operation: str
    old_content: str
    new_content: str
    additions: int
    deletions: int
    diff: str
    move_path: str = ""


class ApplyPatchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    patch: str = Field(min_length=1, description="AgentLab file patch enclosed by Begin Patch and End Patch markers.")


def plan_patch(cwd: Path, patch: str) -> list[FileChange]:
    """Compatibility preview API; execution uses the returned PreparedMutation directly."""

    cache = ReadStateCache()
    try:
        operations = parse_patch(patch)
        for operation in operations:
            for path in filter(None, (operation.path, operation.move_path)):
                snapshot = snapshot_file(cwd, path)
                if snapshot.version.exists:
                    cache.register(ReadReceipt(snapshot.version, True))
        plan = prepare_patch(cwd, patch=patch, read_cache=cache)
    except FileMutationError as exc:
        raise PatchFormatError(str(exc), error_type=exc.error_type, path=exc.path) from exc
    changes: list[FileChange] = []
    by_path = {item.path: item for item in plan.diff_review.files}
    for item in plan.files:
        diff = by_path.get(item.path)
        changes.append(
            FileChange(
                item.old_path or item.path,
                item.operation,
                snapshot_file(cwd, item.old_path).text if item.old_path else item.before.text,
                item.after_text,
                diff.additions if diff else 0,
                diff.deletions if diff else 0,
                plan.diff_review.unified(),
                item.path if item.operation == "move" else "",
            )
        )
    return changes


class ApplyPatchTool(WorkspaceTool):
    name = "apply_patch"
    description = "Apply an atomic multi-file AgentLab patch after validating every operation and hunk."
    prompt_guidance = (
        "Read every existing target completely before patching. The approval diff and final commit share one "
        "prepared plan; any intervening file change rejects the entire patch."
    )
    args_model = ApplyPatchArgs
    annotations = ToolAnnotations(
        read_only=False,
        side_effects=True,
        capabilities=(ToolCapability.WRITE_WORKSPACE,),
        permission_subject="Edit",
        destructive=False,
    )

    async def run(self, args: ApplyPatchArgs, ctx: ToolExecutionContext) -> ToolResult:
        cache = ctx.read_state if isinstance(ctx.read_state, ReadStateCache) else ReadStateCache()
        ctx.read_state = cache
        try:
            plan = ctx.prepared_mutation or prepare_patch(
                self.effective_cwd(ctx),
                patch=args.patch,
                read_cache=cache,
                run_id=ctx.run_id,
                tool_call_id=ctx.tool_call_id,
            )
            transaction_id = commit_prepared(plan, session=ctx.session, read_cache=cache)
        except FileMutationError as exc:
            return _mutation_error_result(exc)
        summary = "\n".join(f"{item.operation[0].upper()} {item.path}" for item in plan.files)
        return _mutation_success_result(plan, transaction_id, "Applied patch successfully.\n\n" + summary)
