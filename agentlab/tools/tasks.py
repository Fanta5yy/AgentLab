"""Structured task list tools for agent progress tracking and verification."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator

from agentlab.core.models import ApprovalAction, ApprovalDecision, TaskEvidence, TaskExecutionHint, TaskItem, TaskStatus
from agentlab.permissions import PermissionDecision, PermissionMode, ToolCapability, decide_tool_permission_outcome
from agentlab.providers.base import ToolCall
from agentlab.session import SessionStore, now_iso
from agentlab.tools.base import Tool, ToolAnnotations, ToolExecutionContext, ToolResult, ToolStatus
from agentlab.tools.filesystem import RunShellArgs, RunShellTool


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


class TaskNextArgs(BaseModel):
    owner: str = ""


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
            status=TaskStatus.PENDING if spec.depends_on else TaskStatus.READY,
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
    description = "Update one v2 backend task. Completed tasks require evidence and run configured verification commands."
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
        if status == TaskStatus.COMPLETED and not evidence and not verify_commands:
            return ToolResult(
                ToolStatus.ERROR,
                "Completing a v2 task requires evidence: provide curated evidence or verify_commands.",
                {"error_type": "validation_error"},
            )
        timestamp = now_iso()
        attempts = existing.attempts + (1 if status in {TaskStatus.IN_PROGRESS, TaskStatus.FAILED} else 0)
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
                        f"{current.id}. Complete, block, fail, or replan it before starting {task.id}."
                    ),
                    {"error_type": "validation_error", "active_task_id": current.id},
                )
        if status == TaskStatus.COMPLETED and task.verify_commands:
            verification = await self._run_verify_commands(task, ctx)
            task.evidence.extend(verification)
            failed = [item for item in verification if item.status != "ok"]
            if failed:
                task.status = TaskStatus.FAILED
                task.completed_at = ""
                task.next_action = task.next_action or "Fix the task or replan after the verification command failure."
        self._append_task(ctx, task)
        if task.status == TaskStatus.COMPLETED:
            self._unlock_dependents(ctx, task.id)
        return ToolResult(
            ToolStatus.OK,
            json.dumps({"task": task.to_dict()}, ensure_ascii=False),
            {"task": task.to_dict(), "event": "task_updated"},
        )

    async def _run_verify_commands(self, task: TaskItem, ctx: ToolExecutionContext) -> list[TaskEvidence]:
        evidence: list[TaskEvidence] = []
        shell = RunShellTool(self.cwd)
        for command in task.verify_commands:
            tool_args = {
                "command": command,
                "purpose": f"Verify task {task.id}",
                "expected_effect": "Run the configured verification command and collect its output as task evidence",
            }
            tool_call = ToolCall(f"verify-{uuid4().hex[:8]}", "run_shell", tool_args)
            outcome = decide_tool_permission_outcome(
                mode=PermissionMode.normalize(ctx.permission_mode),
                tool_name="run_shell",
                tool_annotations=shell.tool_annotations,
                arguments=tool_call.arguments,
                cwd=self.cwd,
                run_config=ctx.run_config,
            )
            decision = outcome.decision
            if decision == PermissionDecision.ASK:
                if ctx.approve is None:
                    result = ToolResult(ToolStatus.DENIED, f"Verification command requires approval: {command}", {"error_type": "permission_denied", **outcome.metadata_dict()})
                else:
                    approval = await ctx.approve(tool_call, decision)
                    if isinstance(approval, bool):
                        approval = ApprovalDecision(approved=approval, remember="none")
                    if approval.action == ApprovalAction.GUIDANCE:
                        result = ToolResult(
                            ToolStatus.DENIED,
                            f"User provided guidance instead of approving verification command: {approval.feedback}",
                            {"error_type": "needs_user_guidance", "status": "needs_user_guidance", "feedback": approval.feedback, "original_command": command, **outcome.metadata_dict()},
                        )
                    elif not approval.approved:
                        result = ToolResult(ToolStatus.DENIED, f"User denied verification command: {command}", {"error_type": "user_denied", **outcome.metadata_dict()})
                    else:
                        if ctx.sandbox is not None:
                            await ctx.sandbox.prepare_tool("run_shell", tool_args, permission_mode=PermissionMode.normalize(ctx.permission_mode), run_config=ctx.run_config)
                        result = await shell.run(RunShellArgs(**tool_args), ctx)
            elif decision == PermissionDecision.DENY:
                content = "\n\n".join(
                    part
                    for part in (
                        f"Permission blocked verification command: {outcome.reason}",
                        f"Agent instruction: {outcome.agent_instruction}" if outcome.agent_instruction else "",
                        f"Safer alternative: {outcome.safer_alternative}" if outcome.safer_alternative else "",
                    )
                    if part
                )
                result = ToolResult(ToolStatus.DENIED, content, {"error_type": outcome.action.value, **outcome.metadata_dict()})
            else:
                if ctx.sandbox is not None:
                    await ctx.sandbox.prepare_tool("run_shell", tool_args, permission_mode=PermissionMode.normalize(ctx.permission_mode), run_config=ctx.run_config)
                result = await shell.run(RunShellArgs(**tool_args), ctx)
            summary = _summarize_command_result(result)
            evidence.append(
                TaskEvidence(
                    type="command",
                    summary=summary,
                    command=command,
                    tool_call_id=tool_call.id,
                    status="ok" if result.status == ToolStatus.OK else "failed",
                    created_at=now_iso(),
                )
            )
        return evidence

    def _unlock_dependents(self, ctx: ToolExecutionContext, completed_task_id: str) -> None:
        session = self._session(ctx)
        completed = {task.id for task in session.latest_tasks() if task.status == TaskStatus.COMPLETED}
        completed.add(completed_task_id)
        for task in session.latest_tasks():
            if completed_task_id not in task.depends_on or task.status != TaskStatus.PENDING:
                continue
            missing = [dep for dep in task.depends_on if dep not in completed]
            if missing:
                continue
            unlocked = TaskItem(
                id=task.id,
                subject=task.subject,
                description=task.description,
                status=TaskStatus.READY,
                active_form=task.active_form,
                owner=task.owner,
                parent_id=task.parent_id,
                depends_on=list(task.depends_on),
                blocks=list(task.blocks),
                execution_hint=task.execution_hint,
                workspace_scope=list(task.workspace_scope),
                parallel_group=task.parallel_group,
                plan_id=task.plan_id,
                run_id=task.run_id,
                acceptance_criteria=list(task.acceptance_criteria),
                verify_commands=list(task.verify_commands),
                evidence=list(task.evidence),
                blocker_reason=task.blocker_reason,
                blocked_by=[],
                next_action=task.next_action,
                attempts=task.attempts,
                supersedes=list(task.supersedes),
                replan_reason=task.replan_reason,
                created_at=task.created_at,
                updated_at=now_iso(),
                completed_at=task.completed_at,
            )
            self._append_task(ctx, unlocked)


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
        if not args.include_blocked:
            tasks = [task for task in tasks if task.status != TaskStatus.BLOCKED]
        payload = [task.to_dict() for task in tasks]
        return ToolResult(
            ToolStatus.OK,
            json.dumps({"tasks": payload}, ensure_ascii=False),
            {"tasks": payload, "event": "task_listed"},
        )


class TaskNextTool(TaskTool):
    name = "task_next"
    description = "Return the next ready v2 task to work on, ordered by dependency readiness and creation order."
    args_model = TaskNextArgs

    async def run(self, args: TaskNextArgs, ctx: ToolExecutionContext) -> ToolResult:
        tasks = self._session(ctx).latest_tasks()
        if args.owner:
            tasks = [task for task in tasks if task.owner == args.owner]
        in_progress = [task for task in tasks if task.status == TaskStatus.IN_PROGRESS]
        failed = [task for task in tasks if task.status == TaskStatus.FAILED]
        ready = [task for task in tasks if task.status == TaskStatus.READY]
        if in_progress:
            task = in_progress[0]
            selection_reason = "in_progress"
        elif failed:
            task = failed[0]
            selection_reason = "failed"
        elif ready:
            task = ready[0]
            selection_reason = "ready"
        else:
            task = None
            selection_reason = "none"
        payload = task.to_dict() if task else None
        return ToolResult(
            ToolStatus.OK,
            json.dumps({"task": payload, "selection_reason": selection_reason}, ensure_ascii=False),
            {"task": payload, "selection_reason": selection_reason, "event": "task_next"},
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


def _summarize_command_result(result: ToolResult) -> str:
    stdout = " ".join(str(result.metadata.get("stdout") or "").split())[:300]
    stderr = " ".join(str(result.metadata.get("stderr") or "").split())[:300]
    parts = [f"verification {result.status.value}"]
    if stdout:
        parts.append(f"stdout: {stdout}")
    if stderr:
        parts.append(f"stderr: {stderr}")
    if not stdout and not stderr:
        parts.append(result.content[:300])
    return " | ".join(parts)
