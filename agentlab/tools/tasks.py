"""Structured task list tools for agent progress tracking."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

from agentlab.core.models import TaskEvidence, TaskExecutionHint, TaskItem, TaskStatus
from agentlab.permissions import ToolCapability
from agentlab.session import SessionStore, now_iso
from agentlab.tools.base import Tool, ToolAnnotations, ToolExecutionContext, ToolResult, ToolStatus


class TaskEvidenceArgs(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    type: str = Field(default="note", min_length=1)
    summary: str = Field(min_length=1)
    command: str = ""
    path: str = ""
    tool_call_id: str = Field(default="", validation_alias=AliasChoices("tool_call_id", "toolCallId"))
    status: str = ""

    def to_evidence(self) -> TaskEvidence:
        return TaskEvidence(
            type=self.type,
            summary=self.summary,
            command=self.command,
            path=self.path,
            tool_call_id=self.tool_call_id,
            status=self.status,
            created_at=now_iso(),
        )


def _normalize_execution_hint(value: TaskExecutionHint | str | None) -> TaskExecutionHint:
    if isinstance(value, TaskExecutionHint):
        return value
    if not value:
        return TaskExecutionHint.AUTO
    try:
        return TaskExecutionHint(str(value))
    except ValueError:
        return TaskExecutionHint.AUTO


class TaskSpecArgs(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    id: str = ""
    subject: str = Field(min_length=1)
    description: str = ""
    active_form: str = Field(default="", validation_alias=AliasChoices("active_form", "activeForm"))
    owner: str = "main"
    parent_id: str = Field(default="", validation_alias=AliasChoices("parent_id", "parentId"))
    depends_on: list[str] = Field(default_factory=list, validation_alias=AliasChoices("depends_on", "dependsOn"))
    execution_hint: TaskExecutionHint = Field(default=TaskExecutionHint.AUTO, validation_alias=AliasChoices("execution_hint", "executionHint"))
    workspace_scope: list[str] = Field(default_factory=list, validation_alias=AliasChoices("workspace_scope", "workspaceScope"))
    parallel_group: str = Field(default="", validation_alias=AliasChoices("parallel_group", "parallelGroup"))
    plan_id: str = Field(default="", validation_alias=AliasChoices("plan_id", "planId"))
    run_id: str = Field(default="", validation_alias=AliasChoices("run_id", "runId"))
    acceptance_criteria: list[str] = Field(default_factory=list, validation_alias=AliasChoices("acceptance_criteria", "acceptanceCriteria"))
    verify_commands: list[str] = Field(default_factory=list, validation_alias=AliasChoices("verify_commands", "verifyCommands"))

    @field_validator("owner")
    @classmethod
    def owner_must_not_be_empty(cls, value: str) -> str:
        return value or "main"


class TaskCreateArgs(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    subject: str = ""
    description: str = ""
    active_form: str = Field(default="", validation_alias=AliasChoices("active_form", "activeForm"))
    owner: str = "main"
    parent_id: str = Field(default="", validation_alias=AliasChoices("parent_id", "parentId"))
    depends_on: list[str] = Field(default_factory=list, validation_alias=AliasChoices("depends_on", "dependsOn"))
    execution_hint: TaskExecutionHint = Field(default=TaskExecutionHint.AUTO, validation_alias=AliasChoices("execution_hint", "executionHint"))
    workspace_scope: list[str] = Field(default_factory=list, validation_alias=AliasChoices("workspace_scope", "workspaceScope"))
    parallel_group: str = Field(default="", validation_alias=AliasChoices("parallel_group", "parallelGroup"))
    plan_id: str = Field(default="", validation_alias=AliasChoices("plan_id", "planId"))
    run_id: str = Field(default="", validation_alias=AliasChoices("run_id", "runId"))
    acceptance_criteria: list[str] = Field(default_factory=list, validation_alias=AliasChoices("acceptance_criteria", "acceptanceCriteria"))
    verify_commands: list[str] = Field(default_factory=list, validation_alias=AliasChoices("verify_commands", "verifyCommands"))
    tasks: list[TaskSpecArgs] = Field(default_factory=list)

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
    parent_id: str | None = Field(default=None, validation_alias=AliasChoices("parent_id", "parentId"))
    depends_on: list[str] | None = Field(default=None, validation_alias=AliasChoices("depends_on", "dependsOn"))
    execution_hint: TaskExecutionHint | None = Field(default=None, validation_alias=AliasChoices("execution_hint", "executionHint"))
    workspace_scope: list[str] | None = Field(default=None, validation_alias=AliasChoices("workspace_scope", "workspaceScope"))
    parallel_group: str | None = Field(default=None, validation_alias=AliasChoices("parallel_group", "parallelGroup"))
    plan_id: str | None = Field(default=None, validation_alias=AliasChoices("plan_id", "planId"))
    acceptance_criteria: list[str] | None = Field(default=None, validation_alias=AliasChoices("acceptance_criteria", "acceptanceCriteria"))
    verify_commands: list[str] | None = Field(default=None, validation_alias=AliasChoices("verify_commands", "verifyCommands"))
    evidence: list[TaskEvidenceArgs] = Field(default_factory=list)
    blocker_reason: str | None = Field(default=None, validation_alias=AliasChoices("blocker_reason", "blockerReason"))
    blocked_by: list[str] | None = Field(default=None, validation_alias=AliasChoices("blocked_by", "blockedBy"))
    next_action: str | None = Field(default=None, validation_alias=AliasChoices("next_action", "nextAction"))


class TaskReplanArgs(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    task_id: str = Field(min_length=1, validation_alias=AliasChoices("task_id", "taskId", "id"))
    reason: str = Field(min_length=1)
    replacements: list[TaskSpecArgs] = Field(min_length=1)
    evidence: list[TaskEvidenceArgs] = Field(default_factory=list)


class TaskGetArgs(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    task_id: str = Field(min_length=1, validation_alias=AliasChoices("task_id", "taskId", "id"))


class TaskListArgs(BaseModel):
    owner: str = ""
    include_completed: bool = True
    include_blocked: bool = True


class TaskTool(Tool):
    annotations = ToolAnnotations(read_only=True, side_effects=False, capabilities=(ToolCapability.READ_WORKSPACE,))

    def __init__(self, cwd: Path) -> None:
        self.cwd = cwd.resolve()

    def _session(self, ctx: ToolExecutionContext) -> SessionStore:
        if ctx.session is not None:
            return ctx.session
        return SessionStore(self.cwd)

    def _task_payload(self, task: TaskItem, *, run_id: str = "") -> dict:
        payload = task.to_dict()
        if run_id:
            payload["run_id"] = task.run_id or run_id
        return payload

    def _new_task(self, spec: TaskSpecArgs, *, run_id: str, task_id: str | None = None, timestamp: str | None = None) -> TaskItem:
        created = timestamp or now_iso()
        return TaskItem(
            id=task_id or spec.id or f"task-{uuid4().hex[:8]}",
            subject=spec.subject,
            description=spec.description,
            status=TaskStatus.PENDING,
            active_form=spec.active_form,
            owner=spec.owner or "main",
            parent_id=spec.parent_id,
            depends_on=list(spec.depends_on),
            execution_hint=_normalize_execution_hint(spec.execution_hint),
            workspace_scope=list(spec.workspace_scope),
            parallel_group=spec.parallel_group,
            plan_id=spec.plan_id,
            run_id=spec.run_id or run_id,
            acceptance_criteria=list(spec.acceptance_criteria),
            verify_commands=list(spec.verify_commands),
            created_at=created,
            updated_at=created,
        )

    def _append_task(self, ctx: ToolExecutionContext, task: TaskItem) -> None:
        self._session(ctx).append_task_event(self._task_payload(task, run_id=ctx.run_id))

    def _validate_dependencies(self, session: SessionStore, tasks: list[TaskItem], *, existing_task_id: str = "") -> str:
        existing = {task.id: task for task in session.latest_tasks() if task.id}
        proposed = {task.id: task for task in tasks if task.id}
        graph: dict[str, list[str]] = {task_id: list(task.depends_on) for task_id, task in existing.items()}
        graph.update({task_id: list(task.depends_on) for task_id, task in proposed.items()})
        for task in tasks:
            if task.id and task.id in task.depends_on:
                return f"Task {task.id} cannot depend on itself."
        known = set(graph)
        for task in tasks:
            if not task.id:
                continue
            if self._has_dependency_cycle(task.id, graph, known):
                return f"Task dependency cycle detected for {task.id}."
        if existing_task_id and existing_task_id in graph and self._has_dependency_cycle(existing_task_id, graph, known):
            return f"Task dependency cycle detected for {existing_task_id}."
        return ""

    def _has_dependency_cycle(self, task_id: str, graph: dict[str, list[str]], known: set[str]) -> bool:
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(node: str) -> bool:
            if node in visiting:
                return True
            if node in visited:
                return False
            visiting.add(node)
            for dep in graph.get(node, []):
                if dep not in known:
                    continue
                if visit(dep):
                    return True
            visiting.remove(node)
            visited.add(node)
            return False

        return visit(task_id)

    def _is_main_owned_task(self, task: TaskItem) -> bool:
        owner = (task.owner or "main").strip().lower()
        return owner in {"", "main", "auto"}


class TaskCreateTool(TaskTool):
    name = "task_create"
    description = "Create one v2 backend task or a small dependency task list for complex work."
    args_model = TaskCreateArgs
    annotations = ToolAnnotations(
        read_only=False,
        side_effects=True,
        capabilities=(ToolCapability.SESSION_MUTATION,),
        session_mutation=True,
    )

    async def run(self, args: TaskCreateArgs, ctx: ToolExecutionContext) -> ToolResult:
        timestamp = now_iso()
        if not args.tasks and not args.subject.strip():
            return ToolResult(ToolStatus.ERROR, "task_create requires subject or tasks.", {"error_type": "validation_error"})
        session = self._session(ctx)
        active_plan = session.latest_approved_plan()
        default_plan_id = active_plan.plan_id if active_plan is not None else ""
        specs = args.tasks or [
            TaskSpecArgs(
                subject=args.subject,
                description=args.description,
                active_form=args.active_form,
                owner=args.owner,
                parent_id=args.parent_id,
                depends_on=args.depends_on,
                execution_hint=args.execution_hint,
                workspace_scope=args.workspace_scope,
                parallel_group=args.parallel_group,
                plan_id=args.plan_id or default_plan_id,
                run_id=args.run_id,
                acceptance_criteria=args.acceptance_criteria,
                verify_commands=args.verify_commands,
            )
        ]
        if args.tasks and default_plan_id:
            specs = [
                spec if spec.plan_id else spec.model_copy(update={"plan_id": default_plan_id})
                for spec in specs
            ]
        tasks = [self._new_task(spec, run_id=ctx.run_id, timestamp=timestamp) for spec in specs]
        validation_error = self._validate_dependencies(session, tasks)
        if validation_error:
            return ToolResult(ToolStatus.ERROR, validation_error, {"error_type": "validation_error"})
        task_ids = {task.id for task in tasks}
        for task in tasks:
            task.blocks = [other.id for other in tasks if task.id in other.depends_on]
            missing = [dep for dep in task.depends_on if dep not in task_ids and session.get_task(dep) is None]
            if missing:
                task.blocked_by = missing
                task.status = TaskStatus.PENDING
            self._append_task(ctx, task)
        payload = [task.to_dict() for task in tasks]
        event_name = "task_list_created" if len(payload) > 1 else "task_created"
        return ToolResult(
            ToolStatus.OK,
            json.dumps({"tasks": payload, "task": payload[0]}, ensure_ascii=False),
            {"task": payload[0], "tasks": payload, "event": event_name},
        )


class TaskUpdateTool(TaskTool):
    name = "task_update"
    description = "Update one structured task ledger item for planning and progress tracking."
    args_model = TaskUpdateArgs
    annotations = ToolAnnotations(
        read_only=False,
        side_effects=True,
        capabilities=(ToolCapability.SESSION_MUTATION,),
        session_mutation=True,
    )

    async def run(self, args: TaskUpdateArgs, ctx: ToolExecutionContext) -> ToolResult:
        session = self._session(ctx)
        existing = session.get_task(args.task_id)
        if existing is None:
            return ToolResult(ToolStatus.ERROR, f"Task not found: {args.task_id}", {"error_type": "tool_error"})
        status = args.status if args.status is not None else existing.status
        evidence = [*existing.evidence, *(item.to_evidence() for item in args.evidence)]
        verify_commands = list(args.verify_commands) if args.verify_commands is not None else list(existing.verify_commands)
        timestamp = now_iso()
        attempts = existing.attempts + (1 if status == TaskStatus.IN_PROGRESS else 0)
        task = TaskItem(
            id=existing.id,
            subject=args.subject if args.subject is not None else existing.subject,
            description=args.description if args.description is not None else existing.description,
            status=status,
            active_form=args.active_form if args.active_form is not None else existing.active_form,
            owner=args.owner if args.owner is not None else existing.owner,
            parent_id=args.parent_id if args.parent_id is not None else existing.parent_id,
            depends_on=list(args.depends_on) if args.depends_on is not None else list(existing.depends_on),
            blocks=list(existing.blocks),
            execution_hint=args.execution_hint if args.execution_hint is not None else existing.execution_hint,
            workspace_scope=list(args.workspace_scope) if args.workspace_scope is not None else list(existing.workspace_scope),
            parallel_group=args.parallel_group if args.parallel_group is not None else existing.parallel_group,
            plan_id=args.plan_id if args.plan_id is not None else existing.plan_id,
            run_id=existing.run_id or ctx.run_id,
            acceptance_criteria=list(args.acceptance_criteria) if args.acceptance_criteria is not None else list(existing.acceptance_criteria),
            verify_commands=verify_commands,
            evidence=evidence,
            blocker_reason=args.blocker_reason if args.blocker_reason is not None else existing.blocker_reason,
            blocked_by=list(args.blocked_by) if args.blocked_by is not None else list(existing.blocked_by),
            next_action=args.next_action if args.next_action is not None else existing.next_action,
            attempts=attempts,
            supersedes=list(existing.supersedes),
            replan_reason=existing.replan_reason,
            created_at=existing.created_at,
            updated_at=timestamp,
            completed_at=timestamp if status == TaskStatus.COMPLETED else existing.completed_at,
        )
        validation_error = self._validate_dependencies(session, [task], existing_task_id=task.id)
        if validation_error:
            return ToolResult(ToolStatus.ERROR, validation_error, {"error_type": "validation_error"})
        if task.status == TaskStatus.IN_PROGRESS and self._is_main_owned_task(task):
            active = [
                item
                for item in session.latest_tasks()
                if item.id != task.id and item.status == TaskStatus.IN_PROGRESS and self._is_main_owned_task(item)
            ]
            if active:
                current = active[0]
                return ToolResult(
                    ToolStatus.ERROR,
                    (
                        "Another main-owned task is already in_progress: "
                        f"{current.id}. Complete, cancel, or move it back to pending before starting {task.id}."
                    ),
                    {"error_type": "validation_error", "active_task_id": current.id},
                )
        self._append_task(ctx, task)
        return ToolResult(
            ToolStatus.OK,
            json.dumps({"task": task.to_dict()}, ensure_ascii=False),
            {"task": task.to_dict(), "event": "task_updated"},
        )


class TaskReplanTool(TaskTool):
    name = "task_replan"
    description = "Supersede one unfinished v2 task with replacement tasks and a replan reason."
    args_model = TaskReplanArgs
    annotations = ToolAnnotations(
        read_only=False,
        side_effects=True,
        capabilities=(ToolCapability.SESSION_MUTATION,),
        session_mutation=True,
    )

    async def run(self, args: TaskReplanArgs, ctx: ToolExecutionContext) -> ToolResult:
        session = self._session(ctx)
        existing = session.get_task(args.task_id)
        if existing is None:
            return ToolResult(ToolStatus.ERROR, f"Task not found: {args.task_id}", {"error_type": "tool_error"})
        timestamp = now_iso()
        replacements = [
            self._new_task(spec, run_id=ctx.run_id, timestamp=timestamp)
            for spec in args.replacements
        ]
        validation_error = self._validate_dependencies(session, replacements)
        if validation_error:
            return ToolResult(ToolStatus.ERROR, validation_error, {"error_type": "validation_error"})
        cancelled = TaskItem(
            id=existing.id,
            subject=existing.subject,
            description=existing.description,
            status=TaskStatus.CANCELLED,
            active_form=existing.active_form,
            owner=existing.owner,
            parent_id=existing.parent_id,
            depends_on=list(existing.depends_on),
            blocks=list(existing.blocks),
            execution_hint=existing.execution_hint,
            workspace_scope=list(existing.workspace_scope),
            parallel_group=existing.parallel_group,
            plan_id=existing.plan_id,
            run_id=existing.run_id or ctx.run_id,
            acceptance_criteria=list(existing.acceptance_criteria),
            verify_commands=list(existing.verify_commands),
            evidence=[*existing.evidence, *(item.to_evidence() for item in args.evidence)],
            blocker_reason=existing.blocker_reason,
            blocked_by=list(existing.blocked_by),
            next_action="Use replacement task list.",
            attempts=existing.attempts,
            supersedes=list(existing.supersedes),
            replan_reason=args.reason,
            created_at=existing.created_at,
            updated_at=timestamp,
            completed_at=existing.completed_at,
        )
        cancelled.supersedes = [task.id for task in replacements]
        self._append_task(ctx, cancelled)
        for task in replacements:
            task.supersedes = [existing.id]
            task.replan_reason = args.reason
            self._append_task(ctx, task)
        payload = [task.to_dict() for task in replacements]
        return ToolResult(
            ToolStatus.OK,
            json.dumps({"superseded": cancelled.to_dict(), "tasks": payload}, ensure_ascii=False),
            {"task": cancelled.to_dict(), "tasks": payload, "event": "task_replanned"},
        )


class TaskListTool(TaskTool):
    name = "task_list"
    description = "List v2 backend task list items for the current session."
    args_model = TaskListArgs

    async def run(self, args: TaskListArgs, ctx: ToolExecutionContext) -> ToolResult:
        tasks = self._session(ctx).latest_tasks()
        if args.owner:
            tasks = [task for task in tasks if task.owner == args.owner]
        if not args.include_completed:
            tasks = [task for task in tasks if task.status not in {TaskStatus.COMPLETED, TaskStatus.CANCELLED}]
        payload = [task.to_dict() for task in tasks]
        return ToolResult(
            ToolStatus.OK,
            json.dumps({"tasks": payload}, ensure_ascii=False),
            {"tasks": payload, "event": "task_listed"},
        )


class TaskGetTool(TaskTool):
    name = "task_get"
    description = "Read one v2 backend task item by id."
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
