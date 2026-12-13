"""Atomic multi-file patch tool backed by the shared mutation planner."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from agentlab.security.models import ToolCapability
from agentlab.tools.base import ToolAnnotations, ToolExecutionContext, ToolResult
from agentlab.tools.files.common import WorkspaceTool
from agentlab.tools.files.edit import _mutation_error_result, _mutation_success_result
from agentlab.workspace.mutations import (
    FileMutationError,
    ReadStateCache,
    commit_prepared,
    prepare_patch,
)


class ApplyPatchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    patch: str = Field(min_length=1, description="AgentLab file patch enclosed by Begin Patch and End Patch markers.")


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
