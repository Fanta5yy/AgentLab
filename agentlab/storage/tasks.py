"""Claude-style per-task JSON persistence."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentlab.storage._atomic import atomic_write_bytes, atomic_write_json, durable_unlink, exclusive_lock
from agentlab.storage.paths import StoragePaths


TASK_STATUSES = {"pending", "in_progress", "completed"}
TASK_FIELDS = {"id", "subject", "description", "activeForm", "owner", "status", "blocks", "blockedBy", "metadata"}


@dataclass(slots=True)
class Task:
    id: str
    subject: str
    description: str = ""
    active_form: str = ""
    owner: str = ""
    status: str = "pending"
    blocks: list[str] = field(default_factory=list)
    blocked_by: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "subject": self.subject,
            "description": self.description,
            "activeForm": self.active_form,
            "owner": self.owner,
            "status": self.status,
            "blocks": list(dict.fromkeys(self.blocks)),
            "blockedBy": list(dict.fromkeys(self.blocked_by)),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Task":
        if set(raw) != TASK_FIELDS:
            missing = sorted(TASK_FIELDS - set(raw))
            extra = sorted(set(raw) - TASK_FIELDS)
            raise ValueError(f"Task schema fields do not match v4: missing={missing}, extra={extra}")
        if not isinstance(raw["blocks"], list) or not isinstance(raw["blockedBy"], list) or not isinstance(raw["metadata"], dict):
            raise ValueError("Task blocks, blockedBy, and metadata have invalid types")
        return cls(
            id=str(raw["id"]),
            subject=str(raw["subject"]),
            description=str(raw["description"]),
            active_form=str(raw["activeForm"]),
            owner=str(raw["owner"]),
            status=str(raw["status"]),
            blocks=[str(item) for item in raw["blocks"]],
            blocked_by=[str(item) for item in raw["blockedBy"]],
            metadata=dict(raw["metadata"]),
        )


@dataclass(frozen=True, slots=True)
class TaskClaim:
    """Result of an atomic task claim attempt."""

    success: bool
    reason: str = ""
    task: Task | None = None
    blocked_by: tuple[str, ...] = ()
    busy_with: tuple[str, ...] = ()


class TaskStore:
    def __init__(self, paths: StoragePaths, task_list_id: str) -> None:
        self.paths = paths
        self.paths.ensure_roots()
        self.task_list_id = paths._validate_id(task_list_id, label="task list id")
        self.root = paths.task_list_root(self.task_list_id)
        self.lock_path = self.root / ".lock"
        self.high_water_path = self.root / ".high-water"
        self.journal_path = self.root / ".journal.json"
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            self.root.chmod(0o700)
        except OSError:
            pass
        with exclusive_lock(self.lock_path):
            self._recover_journal()

    def _recover_journal(self) -> None:
        if not self.journal_path.exists():
            return
        try:
            journal = json.loads(self.journal_path.read_text(encoding="utf-8"))
            for item in journal.get("writes", []):
                task_id = self._validate_task_id(str(item["task_id"]))
                atomic_write_json(self.paths.task_path(self.task_list_id, task_id), item["value"])
            durable_unlink(self.journal_path)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            raise RuntimeError(f"Task store journal cannot be recovered: {self.journal_path}") from exc

    def _read(self, task_id: str) -> Task | None:
        task_id = self._validate_task_id(task_id)
        path = self.paths.task_path(self.task_list_id, task_id)
        if not path.exists():
            return None
        try:
            task = Task.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError) as exc:
            raise RuntimeError(f"Invalid task file: {path}") from exc
        if task.id != task_id or task.status not in TASK_STATUSES:
            raise RuntimeError(f"Invalid task schema: {path}")
        return task

    def _list_all(self) -> list[Task]:
        tasks: list[Task] = []
        for path in self.root.glob("[0-9]*.json"):
            if not path.stem.isdigit():
                continue
            task = self._read(path.stem)
            if task is not None:
                tasks.append(task)
        return sorted(tasks, key=lambda item: int(item.id) if item.id.isdigit() else item.id)

    def list(self) -> list[Task]:
        tasks = {task.id: task for task in self._list_all()}
        visible: list[Task] = []
        for task in tasks.values():
            if task.metadata.get("_internal"):
                continue
            task.blocked_by = [dep for dep in task.blocked_by if tasks.get(dep) is None or tasks[dep].status != "completed"]
            visible.append(task)
        return sorted(visible, key=lambda item: int(item.id) if item.id.isdigit() else item.id)

    def get(self, task_id: str) -> Task | None:
        return self._read(str(task_id))

    def restore_snapshot(self, values: list[dict[str, Any]]) -> None:
        """Replace durable task state from a checkpoint after schema validation."""

        tasks = {task.id: task for task in (Task.from_dict(dict(item)) for item in values)}
        self._validate_graph(tasks)
        with exclusive_lock(self.lock_path):
            existing = {task.id for task in self.list()}
            for task_id in existing - set(tasks):
                durable_unlink(self.paths.task_path(self.task_list_id, task_id))
            self._write_many_locked({self.paths.task_path(self.task_list_id, task_id): task.to_dict() for task_id, task in tasks.items()})

    @staticmethod
    def _validate_task_id(task_id: str) -> str:
        if not task_id.isdecimal() or int(task_id) < 1:
            raise ValueError("Task id must be a positive decimal string")
        return task_id

    def _next_id_locked(self) -> str:
        high = 0
        if self.high_water_path.exists():
            try:
                high = int(self.high_water_path.read_text(encoding="utf-8").strip() or "0")
            except ValueError as exc:
                raise RuntimeError("Task high-water mark is corrupt") from exc
        disk_high = max((int(task.id) for task in self.list() if task.id.isdigit()), default=0)
        high = max(high, disk_high) + 1
        atomic_write_bytes(self.high_water_path, (str(high) + "\n").encode("ascii"))
        return str(high)

    @staticmethod
    def _validate_graph(tasks: dict[str, Task]) -> None:
        for task in tasks.values():
            if task.id in task.blocks or task.id in task.blocked_by:
                raise ValueError("A task cannot depend on itself")
            for dependency in [*task.blocks, *task.blocked_by]:
                if dependency not in tasks:
                    raise ValueError(f"Task dependency does not exist: {dependency}")
        graph = {task.id: set(task.blocked_by) for task in tasks.values()}
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(node: str) -> None:
            if node in visiting:
                raise ValueError("Task dependency cycle detected")
            if node in visited:
                return
            visiting.add(node)
            for dep in graph[node]:
                visit(dep)
            visiting.remove(node)
            visited.add(node)

        for node in graph:
            visit(node)

    def _write_many_locked(self, values: dict[Path, dict[str, Any]]) -> None:
        writes: list[dict[str, Any]] = []
        for path, value in values.items():
            resolved = self.paths.assert_within(path, self.root)
            task_id = self._validate_task_id(resolved.stem)
            if resolved != self.paths.task_path(self.task_list_id, task_id).resolve(strict=False):
                raise ValueError(f"Invalid task journal target: {path}")
            writes.append({"task_id": task_id, "value": value})
        journal = {"writes": writes}
        atomic_write_json(self.journal_path, journal)
        for path, value in values.items():
            atomic_write_json(path, value)
        durable_unlink(self.journal_path)

    def create(
        self,
        *,
        subject: str,
        description: str = "",
        active_form: str = "",
        owner: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> Task:
        subject = subject.strip()
        if not subject:
            raise ValueError("Task subject cannot be empty")
        with exclusive_lock(self.lock_path):
            task = Task(
                id=self._next_id_locked(),
                subject=subject,
                description=description,
                active_form=active_form,
                owner=owner,
                metadata=dict(metadata or {}),
            )
            atomic_write_json(self.paths.task_path(self.task_list_id, task.id), task.to_dict())
            return task

    def update(
        self,
        task_id: str,
        *,
        subject: str | None = None,
        description: str | None = None,
        active_form: str | None = None,
        owner: str | None = None,
        status: str | None = None,
        add_blocks: list[str] | None = None,
        add_blocked_by: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Task:
        with exclusive_lock(self.lock_path):
            tasks = {task.id: task for task in self._list_all()}
            current = tasks.get(str(task_id))
            if current is None:
                raise KeyError(f"Task not found: {task_id}")
            if subject is not None:
                current.subject = subject.strip()
                if not current.subject:
                    raise ValueError("Task subject cannot be empty")
            if description is not None:
                current.description = description
            if active_form is not None:
                current.active_form = active_form
            if owner is not None:
                current.owner = owner
            if status is not None:
                if status not in TASK_STATUSES:
                    raise ValueError(f"Invalid task status: {status}")
                current.status = status
            if metadata is not None:
                merged = dict(current.metadata)
                for key, value in metadata.items():
                    if value is None:
                        merged.pop(key, None)
                    else:
                        merged[key] = value
                current.metadata = merged
            for target_id in add_blocks or []:
                if target_id not in tasks:
                    raise ValueError(f"Task dependency does not exist: {target_id}")
                if target_id not in current.blocks:
                    current.blocks.append(target_id)
                if current.id not in tasks[target_id].blocked_by:
                    tasks[target_id].blocked_by.append(current.id)
            for source_id in add_blocked_by or []:
                if source_id not in tasks:
                    raise ValueError(f"Task dependency does not exist: {source_id}")
                if source_id not in current.blocked_by:
                    current.blocked_by.append(source_id)
                if current.id not in tasks[source_id].blocks:
                    tasks[source_id].blocks.append(current.id)
            self._validate_graph(tasks)
            if current.status in {"in_progress", "completed"}:
                incomplete = [dep for dep in current.blocked_by if tasks[dep].status != "completed"]
                if incomplete:
                    raise ValueError(f"Task is blocked by: {', '.join(incomplete)}")
            values = {self.paths.task_path(self.task_list_id, task.id): task.to_dict() for task in tasks.values()}
            self._write_many_locked(values)
            return tasks[current.id]

    def delete(self, task_id: str) -> bool:
        """Delete a task and clean reverse dependency references."""

        task_id = self._validate_task_id(str(task_id))
        with exclusive_lock(self.lock_path):
            tasks = {task.id: task for task in self._list_all()}
            if task_id not in tasks:
                return False
            del tasks[task_id]
            for task in tasks.values():
                task.blocks = [item for item in task.blocks if item != task_id]
                task.blocked_by = [item for item in task.blocked_by if item != task_id]
            durable_unlink(self.paths.task_path(self.task_list_id, task_id))
            if tasks:
                self._write_many_locked({self.paths.task_path(self.task_list_id, task.id): task.to_dict() for task in tasks.values()})
            return True

    def claim(self, task_id: str, agent_id: str, *, check_agent_busy: bool = False) -> TaskClaim:
        """Atomically claim an executable task for an agent."""

        task_id = self._validate_task_id(str(task_id))
        agent_id = agent_id.strip()
        if not agent_id:
            raise ValueError("Agent id cannot be empty")
        with exclusive_lock(self.lock_path):
            tasks = {task.id: task for task in self._list_all()}
            task = tasks.get(task_id)
            if task is None:
                return TaskClaim(False, "task_not_found")
            if task.status == "completed":
                return TaskClaim(False, "already_resolved", task)
            # ``main``/``leader`` are legacy leader placeholders used when a
            # task is created before delegation. They are not a worker claim;
            # concrete teammate owners remain exclusive.
            if task.owner and task.owner != agent_id and task.owner not in {"main", "leader"}:
                return TaskClaim(False, "already_claimed", task)
            blocked = tuple(dep for dep in task.blocked_by if tasks[dep].status != "completed")
            if blocked:
                return TaskClaim(False, "blocked", task, blocked_by=blocked)
            busy = tuple(item.id for item in tasks.values() if item.id != task_id and item.owner == agent_id and item.status != "completed")
            if check_agent_busy and busy:
                return TaskClaim(False, "agent_busy", task, busy_with=busy)
            task.owner = agent_id
            task.status = "in_progress"
            self._write_many_locked({self.paths.task_path(self.task_list_id, item.id): item.to_dict() for item in tasks.values()})
            return TaskClaim(True, task=task)

    def reminder(self) -> list[dict[str, Any]]:
        return [
            {"id": task.id, "subject": task.subject, "owner": task.owner, "status": task.status, "blockedBy": list(task.blocked_by)}
            for task in self.list()
            if task.status != "completed"
        ]
