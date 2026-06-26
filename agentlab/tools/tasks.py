"""Structured task-state tools for agent progress tracking."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

from agentlab.core.models import TaskItem, TaskStatus
from agentlab.session import SessionStore, now_iso
from agentlab.tools.base import Tool, ToolAnnotations, ToolExecutionContext, ToolResult, ToolStatus


class TaskCreateArgs(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    subject: str = Field(min_length=1)
    description: str = ""
    active_form: str = Field(default="", validation_alias=AliasChoices("active_form", "activeForm"))
    owner: str = "main"

    @field_validator("owner")
    @classmethod
    def owner_must_not_be_empty(cls, value: str) -> str:
        return value or "main"


class TaskUpdateArgs(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    task_id: str = Field(min_length=1, validation_alias=AliasChoices("task_id", "taskId", "id"))
    status: TaskStatus | None = None
    subject: str | None = None
    description: str | None = None
    active_form: str | None = Field(default=None, validation_alias=AliasChoices("active_form", "activeForm"))
    owner: str | None = None


class TaskGetArgs(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    task_id: str = Field(min_length=1, validation_alias=AliasChoices("task_id", "taskId", "id"))


class TaskListArgs(BaseModel):
    owner: str = ""
    include_completed: bool = True


class TaskTool(Tool):
    annotations = ToolAnnotations(read_only=True, side_effects=False)

    def __init__(self, cwd: Path) -> None:
        self.cwd = cwd.resolve()

    def _session(self, ctx: ToolExecutionContext) -> SessionStore:
        if ctx.session is not None:
            return ctx.session
        return SessionStore(self.cwd)

    def _task_payload(self, task: TaskItem, *, run_id: str = "") -> dict:
        payload = task.to_dict()
        payload["run_id"] = run_id
        return payload


class TaskCreateTool(TaskTool):
    name = "task_create"
    description = "Create a backend task item for complex multi-step work."
    args_model = TaskCreateArgs

    async def run(self, args: TaskCreateArgs, ctx: ToolExecutionContext) -> ToolResult:
        timestamp = now_iso()
        task = TaskItem(
            id=f"task-{uuid4().hex[:8]}",
            subject=args.subject,
            description=args.description,
            status=TaskStatus.PENDING,
            active_form=args.active_form,
            owner=args.owner or "main",
            created_at=timestamp,
            updated_at=timestamp,
        )
        payload = self._task_payload(task, run_id=ctx.run_id)
        self._session(ctx).append_task_event(payload)
        return ToolResult(
            ToolStatus.OK,
            json.dumps({"task": task.to_dict()}, ensure_ascii=False),
            {"task": task.to_dict(), "event": "task_created"},
        )


class TaskUpdateTool(TaskTool):
    name = "task_update"
    description = "Update one backend task item status or text fields."
    args_model = TaskUpdateArgs

    async def run(self, args: TaskUpdateArgs, ctx: ToolExecutionContext) -> ToolResult:
        session = self._session(ctx)
        existing = session.get_task(args.task_id)
        if existing is None:
            return ToolResult(ToolStatus.ERROR, f"Task not found: {args.task_id}", {"error_type": "tool_error"})
        task = TaskItem(
            id=existing.id,
            subject=args.subject if args.subject is not None else existing.subject,
            description=args.description if args.description is not None else existing.description,
            status=args.status if args.status is not None else existing.status,
            active_form=args.active_form if args.active_form is not None else existing.active_form,
            owner=args.owner if args.owner is not None else existing.owner,
            created_at=existing.created_at,
            updated_at=now_iso(),
        )
        payload = self._task_payload(task, run_id=ctx.run_id)
        session.append_task_event(payload)
        return ToolResult(
            ToolStatus.OK,
            json.dumps({"task": task.to_dict()}, ensure_ascii=False),
            {"task": task.to_dict(), "event": "task_updated"},
        )


class TaskListTool(TaskTool):
    name = "task_list"
    description = "List backend task items for the current session."
    args_model = TaskListArgs

    async def run(self, args: TaskListArgs, ctx: ToolExecutionContext) -> ToolResult:
        tasks = self._session(ctx).latest_tasks()
        if args.owner:
            tasks = [task for task in tasks if task.owner == args.owner]
        if not args.include_completed:
            tasks = [task for task in tasks if task.status != TaskStatus.COMPLETED]
        payload = [task.to_dict() for task in tasks]
        return ToolResult(
            ToolStatus.OK,
            json.dumps({"tasks": payload}, ensure_ascii=False),
            {"tasks": payload, "event": "task_listed"},
        )


class TaskGetTool(TaskTool):
    name = "task_get"
    description = "Read one backend task item by id."
    args_model = TaskGetArgs

    async def run(self, args: TaskGetArgs, ctx: ToolExecutionContext) -> ToolResult:
        task = self._session(ctx).get_task(args.task_id)
        if task is None:
            return ToolResult(ToolStatus.ERROR, f"Task not found: {args.task_id}", {"error_type": "tool_error"})
        return ToolResult(
            ToolStatus.OK,
            json.dumps({"task": task.to_dict()}, ensure_ascii=False),
            {"task": task.to_dict(), "event": "task_read"},
        )
