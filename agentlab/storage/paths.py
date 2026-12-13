"""Path resolution and validation for user-scoped AgentLab data."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path


_SAFE_COMPONENT = re.compile(r"[^A-Za-z0-9._-]+")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _safe_component(value: str, *, fallback: str) -> str:
    value = _SAFE_COMPONENT.sub("-", value).strip("-.")
    return (value or fallback)[:48]


@dataclass(frozen=True, slots=True)
class StoragePaths:
    """All user-scoped storage paths are derived here and remain root-bound."""

    workspace: Path
    home: Path | None = None
    hosted: bool = False

    def __post_init__(self) -> None:
        workspace = self.workspace.expanduser().resolve(strict=False)
        home = (self.home or Path.home()).expanduser().resolve(strict=False)
        object.__setattr__(self, "workspace", workspace)
        object.__setattr__(self, "home", home)

    @property
    def root(self) -> Path:
        base = self.home / ".agentlab"
        return base / "hosted" if self.hosted else base

    @property
    def project_key(self) -> str:
        digest = hashlib.sha256(str(self.workspace).encode("utf-8")).hexdigest()[:16]
        return f"{_safe_component(self.workspace.name, fallback='workspace')}-{digest}"

    @property
    def project_root(self) -> Path:
        return self.root / "projects" / self.project_key

    @property
    def plans_root(self) -> Path:
        return self.root / "plans"

    @property
    def tasks_root(self) -> Path:
        return self.root / "tasks"

    @property
    def prompt_history_root(self) -> Path:
        return self.root / "prompt-history"

    def ensure_roots(self) -> None:
        for path in (self.root, self.root / "projects", self.project_root, self.plans_root, self.tasks_root, self.prompt_history_root):
            path.mkdir(parents=True, exist_ok=True)
            try:
                path.chmod(0o700)
            except OSError:
                pass

    @staticmethod
    def _validate_id(value: str, *, label: str) -> str:
        if not value or value in {".", ".."} or "/" in value or "\\" in value or "\x00" in value:
            raise ValueError(f"Invalid {label}")
        return value

    def transcript_path(self, session_id: str) -> Path:
        return self.project_root / f"{self._validate_id(session_id, label='session id')}.jsonl"

    def session_root(self, session_id: str) -> Path:
        return self.project_root / self._validate_id(session_id, label="session id")

    def session_lock_path(self, session_id: str) -> Path:
        return self.project_root / f".{self._validate_id(session_id, label='session id')}.lock"

    def subagent_root(self, session_id: str, agent_id: str) -> Path:
        return self.session_root(session_id) / "subagents" / self._validate_id(agent_id, label="agent id")

    def artifact_path(self, session_id: str, digest: str) -> Path:
        if not _SHA256.fullmatch(digest):
            raise ValueError("Invalid artifact digest")
        return self.session_root(session_id) / "artifacts" / digest

    def transaction_path(self, session_id: str, transaction_id: str) -> Path:
        return self.session_root(session_id) / "transactions" / f"{self._validate_id(transaction_id, label='transaction id')}.json"

    def plan_path(self, slug: str) -> Path:
        return self.plans_root / f"{self._validate_id(slug, label='plan slug')}.md"

    def task_list_root(self, task_list_id: str) -> Path:
        return self.tasks_root / self._validate_id(task_list_id, label="task list id")

    def task_path(self, task_list_id: str, task_id: str) -> Path:
        return self.task_list_root(task_list_id) / f"{self._validate_id(task_id, label='task id')}.json"

    def prompt_history_path(self) -> Path:
        return self.prompt_history_root / f"{self.project_key}.jsonl"

    def prompt_history_lock_path(self) -> Path:
        return self.prompt_history_root / f".{self.project_key}.lock"

    def is_plan_path(self, path: Path, slug: str) -> bool:
        try:
            return path.expanduser().resolve(strict=False) == self.plan_path(slug).resolve(strict=False)
        except (OSError, ValueError):
            return False

    def assert_within(self, path: Path, root: Path) -> Path:
        resolved = path.expanduser().resolve(strict=False)
        try:
            resolved.relative_to(root.resolve(strict=False))
        except ValueError as exc:
            raise ValueError(f"Path escapes storage root: {path}") from exc
        return resolved
