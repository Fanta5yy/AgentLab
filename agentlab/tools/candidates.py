"""Apply isolated child changes through the parent review flow."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from agentlab.security.models import ToolCapability
from agentlab.tools.artifacts import _resolve_session_artifact
from agentlab.tools.base import ToolAnnotations, ToolExecutionContext, ToolResult, ToolStatus
from agentlab.tools.files.common import WorkspaceTool
from agentlab.workspace.diff import build_diff_set, build_file_diff
from agentlab.workspace.mutations import FileMutationError, ReadStateCache, commit_prepared, snapshot_file


class ApplyAgentCandidateArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    agent_id: str = Field(min_length=1, validation_alias=AliasChoices("agent_id", "agentId"))


class ApplyAgentCandidateTool(WorkspaceTool):
    """Apply a finished child worktree only through the parent review flow."""

    name = "apply_agent_candidate"
    description = "Review and apply a completed write-capable subagent's isolated sandbox candidate."
    args_model = ApplyAgentCandidateArgs
    annotations = ToolAnnotations(
        read_only=False,
        side_effects=True,
        capabilities=(ToolCapability.SESSION_MUTATION,),
        permission_subject="AgentCandidate",
        session_mutation=True,
    )

    async def run(self, args: ApplyAgentCandidateArgs, ctx: ToolExecutionContext) -> ToolResult:
        from agentlab.core.models import SandboxReviewDecision
        from agentlab.security.models import PermissionMode
        from agentlab.security.paths import is_sensitive_path
        from agentlab.workspace.mutations import MutationFile, PreparedMutation
        from agentlab.workspace.worktree import GitWorktreeSandbox, SandboxError

        if ctx.session is None:
            return ToolResult(
                ToolStatus.ERROR,
                "Applying a subagent candidate requires an active parent session.",
                {"error_type": "tool_error"},
            )
        record = ctx.session.get_agent(args.agent_id)
        candidate_path = (
            _resolve_session_artifact(ctx.session, record.task_output_ref, artifacts_only=True)
            if record is not None
            else None
        )
        try:
            if candidate_path is None:
                raise FileNotFoundError("candidate artifact ref is missing")
            candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            return ToolResult(
                ToolStatus.ERROR,
                f"Subagent sandbox candidate is unavailable: {exc}",
                {"error_type": "agent_candidate_missing", "agent_id": args.agent_id},
            )
        candidate_sandbox_path = Path(str(candidate.get("sandbox_path") or "")).resolve(strict=False)
        sandbox = GitWorktreeSandbox(cwd=self.cwd, session=ctx.session, run_id=args.agent_id)
        sandbox_root = (ctx.session.session_dir / "worktrees").resolve(strict=False)
        try:
            candidate_sandbox_path.relative_to(sandbox_root)
        except ValueError:
            return ToolResult(
                ToolStatus.ERROR,
                "Subagent sandbox candidate path is invalid.",
                {"error_type": "agent_candidate_stale", "agent_id": args.agent_id},
            )
        sandbox.path = candidate_sandbox_path
        sandbox.sandbox_id = str(candidate.get("sandbox_id") or sandbox.sandbox_id)
        if not sandbox.path.exists():
            return ToolResult(
                ToolStatus.ERROR,
                "Subagent sandbox candidate is stale or no longer available.",
                {"error_type": "agent_candidate_stale", "agent_id": args.agent_id},
            )
        sandbox.active = True
        try:
            diff = await sandbox.diff()
            if diff is None or not diff.changed_files:
                await sandbox.discard()
                return ToolResult(
                    ToolStatus.ERROR,
                    "Subagent sandbox candidate has no remaining changes.",
                    {"error_type": "agent_candidate_empty", "agent_id": args.agent_id},
                )
            protected = [
                path
                for path in diff.changed_files
                if is_sensitive_path(self.cwd / path, self.cwd)
                or ".agentlab" in Path(path).parts
                or ".claude" in Path(path).parts
                or Path(path).name.casefold() in {".mcp.json", "agents.md"}
            ]
            if protected:
                return ToolResult(
                    ToolStatus.DENIED,
                    "Subagent candidate touches protected paths: " + ", ".join(protected),
                    {
                        "error_type": "agent_candidate_protected_path",
                        "agent_id": args.agent_id,
                        "changed_files": diff.changed_files,
                        "candidate_retained": True,
                    },
                )
            mutation_files: list[MutationFile] = []
            mutation_diffs = []
            baselines = candidate.get("baseline_versions")
            if not isinstance(baselines, dict):
                return ToolResult(
                    ToolStatus.ERROR,
                    "Subagent candidate predates baseline validation and cannot be applied safely.",
                    {"error_type": "agent_candidate_stale", "agent_id": args.agent_id, "candidate_retained": True},
                )
            for relative in diff.changed_files:
                before = snapshot_file(self.cwd, relative, allow_binary=True)
                baseline = baselines.get(relative)
                if (
                    not isinstance(baseline, dict)
                    or bool(baseline.get("exists")) != before.version.exists
                    or (before.version.exists and str(baseline.get("sha256") or "") != before.version.sha256)
                ):
                    return ToolResult(
                        ToolStatus.ERROR,
                        f"Workspace changed since subagent sandbox started: {relative}",
                        {
                            "error_type": "agent_candidate_stale",
                            "agent_id": args.agent_id,
                            "path": relative,
                            "candidate_apply_rollback": False,
                            "candidate_retained": True,
                        },
                    )
                after = snapshot_file(sandbox.path, relative, allow_binary=True)
                after_bytes = after.raw_bytes if after.version.exists else None
                mutation_files.append(
                    MutationFile(
                        relative,
                        self.cwd / relative,
                        before,
                        after_bytes,
                        after.text,
                        "update"
                        if before.version.exists and after.version.exists
                        else "add"
                        if after.version.exists
                        else "delete",
                        after_mode=after.mode if after.version.exists else None,
                    )
                )
                mutation_diffs.append(
                    build_file_diff(
                        path=relative,
                        before=before.text,
                        after=after.text,
                        before_exists=before.version.exists,
                        after_exists=after.version.exists,
                    )
                )
            review = build_diff_set(source="tool_preview", files=mutation_diffs)
            plan = PreparedMutation(
                f"candidate-{uuid4().hex[:16]}",
                "apply_agent_candidate",
                tuple(mutation_files),
                review,
                self.cwd,
                run_id=ctx.run_id,
                tool_call_id=ctx.tool_call_id,
            )
            payload = {
                "sandbox_id": diff.sandbox_id,
                "sandbox_path": diff.sandbox_path,
                "diff": diff.diff,
                "diff_review": review.to_payload(),
                "changed_files": diff.changed_files,
                "binary_files": diff.binary_files,
                "agent_id": args.agent_id,
                "agent_name": str(candidate.get("agent_name") or "subagent"),
                "source": "subagent_candidate",
            }
            approved = PermissionMode.normalize(ctx.permission_mode) == PermissionMode.AUTO
            if not approved:
                decision = await ctx.review_sandbox(payload)
                if isinstance(decision, bool):
                    decision = SandboxReviewDecision(approved=decision)
                approved = decision.approved
            if not approved:
                return ToolResult(
                    ToolStatus.DENIED,
                    "Subagent sandbox candidate remains available; parent must explicitly merge or discard it.",
                    {"error_type": "agent_candidate_pending_review", **payload},
                )
            cache = ctx.read_state if isinstance(ctx.read_state, ReadStateCache) else ReadStateCache()
            transaction_id = commit_prepared(plan, session=ctx.session, read_cache=cache)
            await sandbox.discard()
            ctx.session.update_agent_record(
                args.agent_id,
                task_output_ref="",
                worktree_id="",
                worktree_path="",
                worktree_baseline={},
                last_event="worktree merged",
            )
            ctx.session.append(
                "worktree_event",
                {"event": "merged", "agent_id": args.agent_id, "transaction_id": transaction_id},
                force_fsync=True,
            )
            return ToolResult(
                ToolStatus.OK,
                f"Applied subagent candidate {args.agent_id}: " + ", ".join(plan.files_modified),
                {
                    "agent_id": args.agent_id,
                    "agent_name": payload["agent_name"],
                    "changed_files": plan.files_modified,
                    "files_modified": plan.files_modified,
                    "file_changes": plan.file_changes(),
                    "transaction_id": transaction_id,
                    "applied_transaction_id": transaction_id,
                    **payload,
                },
            )
        except (SandboxError, FileMutationError) as exc:
            return ToolResult(
                ToolStatus.ERROR,
                str(exc),
                {
                    "error_type": getattr(exc, "error_type", "agent_candidate_apply_failed"),
                    "agent_id": args.agent_id,
                    "candidate_apply_rollback": "Atomic file transaction failed" in str(exc),
                    "candidate_retained": True,
                },
            )
