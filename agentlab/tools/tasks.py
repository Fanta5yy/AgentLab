"""Claude-style task tools backed by one JSON document per task."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from agentlab.security.models import ToolCapability
from agentlab.storage.tasks import Task
from agentlab.tools.base import Tool, ToolAnnotations, ToolExecutionContext, ToolResult, ToolStatus


class TaskCreateArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subject: str = Field(min_length=1)
    description: str = ""
    activeForm: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class TaskGetArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    taskId: str = Field(min_length=1)


class TaskUpdateArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    taskId: str = Field(min_length=1)
    subject: str | None = None
    description: str | None = None
    activeForm: str | None = None
    owner: str | None = None
    status: str | None = Field(default=None, pattern="^(pending|in_progress|completed|deleted)$")
    addBlocks: list[str] = Field(default_factory=list)
    addBlockedBy: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] | None = None


class TaskListArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _payload(task: Task) -> dict[str, Any]:
    return task.to_dict()


def _session(ctx: ToolExecutionContext):
    session = ctx.session
    if session is None or not hasattr(session, "tasks"):
        raise RuntimeError("Task tools require an active session")
    return session


class TaskCreateTool(Tool):
    name = "TaskCreate"
    description = "Create one durable task in the current session task list."
    prompt_guidance = "Use for complex multi-step work, user-provided task lists, or work spanning turns. Do not create tasks for quick questions or one-step edits."
    args_model = TaskCreateArgs
    annotations = ToolAnnotations(
        read_only=False,
        side_effects=True,
        capabilities=(ToolCapability.SESSION_MUTATION,),
        session_mutation=True,
    )

    async def run(self, args: TaskCreateArgs, ctx: ToolExecutionContext) -> ToolResult:
        try:
            session = _session(ctx)
            task = session.tasks.create(
                subject=args.subject,
                description=args.description,
                active_form=args.activeForm,
                metadata=args.metadata,
            )
            session.append("task_created", {"task_id": task.id, "task": task.to_dict()})
        except (RuntimeError, ValueError) as exc:
            return ToolResult(ToolStatus.ERROR, str(exc), {"error_type": "task_error"})
        payload = _payload(task)
        return ToolResult(ToolStatus.OK, json.dumps(payload, ensure_ascii=False), {"event": "task_created", "task": payload})


class TaskGetTool(Tool):
    name = "TaskGet"
    description = "Read one task by id from the current session task list."
    args_model = TaskGetArgs
    read_only = True
    annotations = ToolAnnotations(read_only=True, side_effects=False, capabilities=(ToolCapability.READ_WORKSPACE,), plan_safe=True)

    async def run(self, args: TaskGetArgs, ctx: ToolExecutionContext) -> ToolResult:
        try:
            task = _session(ctx).tasks.get(args.taskId)
        except RuntimeError as exc:
            return ToolResult(ToolStatus.ERROR, str(exc), {"error_type": "task_error"})
        if task is None:
            return ToolResult(ToolStatus.ERROR, f"Task not found: {args.taskId}", {"error_type": "task_not_found", "taskId": args.taskId})
        payload = _payload(task)
        return ToolResult(ToolStatus.OK, json.dumps(payload, ensure_ascii=False), {"event": "task_read", "task": payload})


class TaskUpdateTool(Tool):
    name = "TaskUpdate"
    description = "Update fields, status, owner, or dependencies for one durable task."
    prompt_guidance = "Mark a task in_progress when actively working on it and completed only after its evidence is accepted by the parent agent."
    args_model = TaskUpdateArgs
    annotations = ToolAnnotations(
        read_only=False,
        side_effects=True,
        capabilities=(ToolCapability.SESSION_MUTATION,),
        session_mutation=True,
    )

    async def run(self, args: TaskUpdateArgs, ctx: ToolExecutionContext) -> ToolResult:
        try:
            session = _session(ctx)
            if args.status == "deleted":
                if not session.tasks.delete(args.taskId):
                    return ToolResult(ToolStatus.ERROR, f"Task not found: {args.taskId}", {"error_type": "task_not_found", "taskId": args.taskId})
                session.append("task_deleted", {"task_id": args.taskId})
                payload = {"taskId": args.taskId, "status": "deleted"}
                return ToolResult(ToolStatus.OK, json.dumps(payload), {"event": "task_deleted", "task_id": args.taskId})
            task = session.tasks.update(
                args.taskId,
                subject=args.subject,
                description=args.description,
                active_form=args.activeForm,
                owner=args.owner,
                status=args.status,
                add_blocks=args.addBlocks,
                add_blocked_by=args.addBlockedBy,
                metadata=args.metadata,
            )
            session.append("task_updated", {"task_id": task.id, "task": task.to_dict()})
        except KeyError as exc:
            return ToolResult(ToolStatus.ERROR, str(exc), {"error_type": "task_not_found", "taskId": args.taskId})
        except (RuntimeError, ValueError) as exc:
            return ToolResult(ToolStatus.ERROR, str(exc), {"error_type": "task_error", "taskId": args.taskId})
        payload = _payload(task)
        return ToolResult(ToolStatus.OK, json.dumps(payload, ensure_ascii=False), {"event": "task_updated", "task": payload})


class TaskListTool(Tool):
    name = "TaskList"
    description = "List the current session task list in numeric task-id order."
    args_model = TaskListArgs
    read_only = True
    annotations = ToolAnnotations(read_only=True, side_effects=False, capabilities=(ToolCapability.READ_WORKSPACE,), plan_safe=True)

    async def run(self, args: TaskListArgs, ctx: ToolExecutionContext) -> ToolResult:
        try:
            tasks = [_payload(task) for task in _session(ctx).tasks.list()]
        except RuntimeError as exc:
            return ToolResult(ToolStatus.ERROR, str(exc), {"error_type": "task_error"})
        return ToolResult(ToolStatus.OK, json.dumps(tasks, ensure_ascii=False), {"event": "task_listed", "tasks": tasks})
