"""文件和 Notebook 写入工具，共用变更事务。"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

from agentlab.security.models import ToolCapability
from agentlab.storage._atomic import atomic_write_bytes
from agentlab.tools.base import ToolAnnotations, ToolExecutionContext, ToolResult, ToolStatus
from agentlab.tools.files.common import WorkspaceTool, _snapshot_target, _target_or_error
from agentlab.workspace.mutations import (
    FileMutationError,
    ReadReceipt,
    ReadStateCache,
    commit_prepared,
    prepare_edit,
    prepare_write,
    snapshot_file,
    validate_prepared,
)


class WriteFileArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file_path: str
    content: str


class WriteFileTool(WorkspaceTool):
    name = "write_file"
    description = "Create or overwrite a UTF-8 text file in the workspace."
    prompt_guidance = "Use only when a new file is necessary or the user explicitly requests replacement; prefer editing an existing file otherwise."
    args_model = WriteFileArgs
    annotations = ToolAnnotations(read_only=False, side_effects=True, capabilities=(ToolCapability.WRITE_WORKSPACE,), path_arg="file_path")

    async def run(self, args: WriteFileArgs, ctx: ToolExecutionContext) -> ToolResult:
        from agentlab.security.permissions import is_active_plan_path

        if is_active_plan_path(args.file_path, mode=ctx.permission_mode, run_config=ctx.run_config):
            target = Path(args.file_path).expanduser().resolve(strict=False)
            atomic_write_bytes(target, args.content.encode("utf-8"), mode=0o600)
            return ToolResult(ToolStatus.OK, f"Wrote plan file {target}", {"files_modified": [str(target)]})
        cache = ctx.read_state if isinstance(ctx.read_state, ReadStateCache) else ReadStateCache()
        ctx.read_state = cache
        try:
            plan = ctx.prepared_mutation or prepare_write(
                self.effective_cwd(ctx),
                file_path=args.file_path,
                content=args.content,
                read_cache=cache,
                run_id=ctx.run_id,
                tool_call_id=ctx.tool_call_id,
            )
            transaction_id = commit_prepared(plan, session=ctx.session, read_cache=cache)
        except FileMutationError as exc:
            return _mutation_error_result(exc)
        return _mutation_success_result(plan, transaction_id, f"Wrote {len(args.content)} characters to {args.file_path}")


class EditFileArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file_path: str
    old_string: str = Field(description="Exact text to replace.")
    new_string: str = Field(description="Replacement text.")
    replace_all: bool = False

    @field_validator("old_string")
    @classmethod
    def old_must_not_be_empty(cls, value: str) -> str:
        if value == "":
            raise ValueError("old_string cannot be empty")
        return value


class EditFileTool(WorkspaceTool):
    name = "edit_file"
    description = "Replace exact text in a UTF-8 workspace file."
    prompt_guidance = (
        "Read the target first. Preserve the exact indentation and line endings from the file. The old text "
        "must uniquely identify one replacement unless replace_all=true."
    )
    args_model = EditFileArgs
    annotations = ToolAnnotations(read_only=False, side_effects=True, capabilities=(ToolCapability.WRITE_WORKSPACE,), path_arg="file_path")

    async def run(self, args: EditFileArgs, ctx: ToolExecutionContext) -> ToolResult:
        cache = ctx.read_state if isinstance(ctx.read_state, ReadStateCache) else ReadStateCache()
        ctx.read_state = cache
        try:
            plan = ctx.prepared_mutation or prepare_edit(
                self.effective_cwd(ctx),
                file_path=args.file_path,
                old_string=args.old_string,
                new_string=args.new_string,
                replace_all=args.replace_all,
                read_cache=cache,
                run_id=ctx.run_id,
                tool_call_id=ctx.tool_call_id,
            )
            transaction_id = commit_prepared(plan, session=ctx.session, read_cache=cache)
        except FileMutationError as exc:
            return _mutation_error_result(exc)
        replacements = int(plan.metadata.get("replacements") or 1)
        return _mutation_success_result(plan, transaction_id, f"Edited {args.file_path}; replacements={replacements}")


class WriteTool(WriteFileTool):
    name = "Write"
    description = "Create or overwrite a UTF-8 file at an absolute workspace path."
    prompt_guidance = "Use Write for a new file or a deliberate complete replacement. Use Edit for a precise existing-file change."

    async def run(self, args: WriteFileArgs, ctx: ToolExecutionContext) -> ToolResult:
        target, error = _target_or_error(self, args.file_path, ctx, write=True)
        if error is not None:
            return error
        assert target is not None and target.relative_path is not None
        if target.resource_id.startswith("plan:"):
            return await super().run(args, ctx)
        cache = ctx.read_state if isinstance(ctx.read_state, ReadStateCache) else ReadStateCache()
        ctx.read_state = cache
        try:
            plan = ctx.prepared_mutation or prepare_write(
                target.root,
                file_path=target.relative_path,
                content=args.content,
                read_cache=cache,
                run_id=ctx.run_id,
                tool_call_id=ctx.tool_call_id,
            )
            transaction_id = commit_prepared(plan, session=ctx.session, read_cache=cache)
        except FileMutationError as exc:
            return _mutation_error_result(exc)
        result = _mutation_success_result(plan, transaction_id, f"Wrote {target.absolute_path}")
        result.metadata["path"] = str(target.absolute_path)
        result.metadata["resource_id"] = target.resource_id
        return result


class EditTool(EditFileTool):
    name = "Edit"
    description = "Replace exact text in an absolute UTF-8 workspace file."
    prompt_guidance = "Use Edit after Read. old_string must be unique unless replace_all=true."

    async def run(self, args: EditFileArgs, ctx: ToolExecutionContext) -> ToolResult:
        target, error = _target_or_error(self, args.file_path, ctx, write=True)
        if error is not None:
            return error
        assert target is not None and target.relative_path is not None
        cache = ctx.read_state if isinstance(ctx.read_state, ReadStateCache) else ReadStateCache()
        ctx.read_state = cache
        try:
            plan = ctx.prepared_mutation or prepare_edit(
                target.root,
                file_path=target.relative_path,
                old_string=args.old_string,
                new_string=args.new_string,
                replace_all=args.replace_all,
                read_cache=cache,
                run_id=ctx.run_id,
                tool_call_id=ctx.tool_call_id,
            )
            if target.resource_id.startswith("plan:"):
                # Plan drafts live outside the workspace and must not enter
                # workspace rewind transactions. Keep the read/CAS contract.
                validate_prepared(plan)
                atomic_write_bytes(target.absolute_path, plan.files[0].after_bytes, mode=0o600)
                cache.update_after_write(_snapshot_target(target), tool_call_id=ctx.tool_call_id)
                return ToolResult(ToolStatus.OK, f"Edited plan file {target.absolute_path}", {"files_modified": [str(target.absolute_path)]})
            transaction_id = commit_prepared(plan, session=ctx.session, read_cache=cache)
        except FileMutationError as exc:
            return _mutation_error_result(exc)
        replacements = int(plan.metadata.get("replacements") or 1)
        result = _mutation_success_result(plan, transaction_id, f"Edited {target.absolute_path}; replacements={replacements}")
        result.metadata["path"] = str(target.absolute_path)
        result.metadata["resource_id"] = target.resource_id
        return result


class NotebookEditArgs(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    notebook_path: str = Field(validation_alias=AliasChoices("notebook_path", "file_path"))
    cell_id: str = Field(min_length=1)
    new_source: str | list[str] = Field(validation_alias=AliasChoices("new_source", "newSource"))


class NotebookEditTool(WorkspaceTool):
    name = "NotebookEdit"
    description = "Replace the source of a Jupyter notebook cell using an absolute notebook path and cell id."
    prompt_guidance = "Read the notebook first. Use the stable cell id shown by Read, not its display position."
    args_model = NotebookEditArgs
    annotations = ToolAnnotations(read_only=False, side_effects=True, capabilities=(ToolCapability.WRITE_WORKSPACE,), path_arg="notebook_path")

    async def run(self, args: NotebookEditArgs, ctx: ToolExecutionContext) -> ToolResult:
        target, error = _target_or_error(self, args.notebook_path, ctx, write=True)
        if error is not None:
            return error
        assert target is not None and target.relative_path is not None
        if target.absolute_path.suffix.lower() != ".ipynb":
            return ToolResult(ToolStatus.ERROR, "NotebookEdit requires an .ipynb file.", {"error_type": "path_kind", "retryable": False})
        try:
            before = snapshot_file(target.root, target.relative_path)
            if not before.version.exists:
                raise FileMutationError(f"File not found: {target.absolute_path}", error_type="path_kind")
            payload = json.loads(before.text)
            cells = payload.get("cells") or []
            cell = next((item for index, item in enumerate(cells) if str(item.get("id") or index) == args.cell_id), None)
            if cell is None:
                return ToolResult(ToolStatus.ERROR, f"Notebook cell not found: {args.cell_id}", {"error_type": "notebook_cell_not_found", "retryable": False})
            source = args.new_source if isinstance(args.new_source, list) else args.new_source.splitlines(keepends=True)
            cell["source"] = source
            content = json.dumps(payload, ensure_ascii=False, indent=1) + "\n"
            cache = ctx.read_state if isinstance(ctx.read_state, ReadStateCache) else ReadStateCache()
            ctx.read_state = cache
            cache.register(ReadReceipt(before.version, True, ctx.tool_call_id))
            plan = prepare_write(target.root, file_path=target.relative_path, content=content, read_cache=cache, run_id=ctx.run_id, tool_call_id=ctx.tool_call_id)
            transaction_id = commit_prepared(plan, session=ctx.session, read_cache=cache)
        except (FileMutationError, OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return _mutation_error_result(exc) if isinstance(exc, FileMutationError) else ToolResult(ToolStatus.ERROR, f"Cannot edit notebook: {exc}", {"error_type": "notebook_parse", "retryable": False})
        result = _mutation_success_result(plan, transaction_id, f"Edited notebook cell {args.cell_id} in {target.absolute_path}")
        result.metadata.update({"path": str(target.absolute_path), "resource_id": target.resource_id, "notebook": True, "cell_id": args.cell_id})
        return result


def _mutation_error_result(exc: FileMutationError) -> ToolResult:
    return ToolResult(
        ToolStatus.ERROR,
        str(exc),
        {
            "error_type": exc.error_type,
            "path": exc.path,
            "retryable": exc.retryable,
            "recommended_next_action": "Read the complete current file and prepare the edit again." if exc.error_type in {"file_not_read", "partial_read", "stale_file"} else "",
        },
    )


def _mutation_success_result(plan, transaction_id: str, content: str) -> ToolResult:
    return ToolResult(
        ToolStatus.OK,
        content,
        {
            "transaction_id": transaction_id,
            "applied_transaction_id": transaction_id,
            "files_modified": plan.files_modified,
            "file_changes": plan.file_changes(),
            "diff": plan.diff,
            "diff_review": plan.diff_review.to_payload(),
            "version_summary": [change["after"] for change in plan.file_changes()],
            "diagnostics": {},
        },
    )
