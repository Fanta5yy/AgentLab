"""Global Markdown plan files referenced by transcript state records."""

from __future__ import annotations

import hashlib
import secrets
from dataclasses import dataclass
from pathlib import Path

from agentlab.storage._atomic import atomic_write_bytes
from agentlab.storage.paths import StoragePaths


_ADJECTIVES = ("clear", "steady", "focused", "durable", "careful", "direct")
_NOUNS = ("bridge", "ledger", "context", "runtime", "session", "workflow")


@dataclass(frozen=True, slots=True)
class PlanDocument:
    slug: str
    path: Path
    markdown: str
    sha256: str


class PlanStore:
    def __init__(self, paths: StoragePaths) -> None:
        self.paths = paths
        self.paths.ensure_roots()
        self.paths.plans_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        try:
            self.paths.plans_root.chmod(0o700)
        except OSError:
            pass

    def create(self) -> PlanDocument:
        for _ in range(32):
            slug = f"{secrets.choice(_ADJECTIVES)}-{secrets.choice(_NOUNS)}-{secrets.token_hex(3)}"
            path = self.paths.plan_path(slug)
            try:
                fd = path.open("x", encoding="utf-8")
            except FileExistsError:
                continue
            with fd:
                fd.write("")
            try:
                path.chmod(0o600)
            except OSError:
                pass
            return self.read(slug)
        raise RuntimeError("Could not allocate a unique plan slug")

    def read(self, slug: str) -> PlanDocument:
        path = self.paths.plan_path(slug)
        if not path.exists():
            raise FileNotFoundError(f"Plan not found: {slug}")
        markdown = path.read_text(encoding="utf-8")
        return PlanDocument(slug, path, markdown, hashlib.sha256(markdown.encode("utf-8")).hexdigest())

    def write(self, slug: str, markdown: str, *, approved: bool = False) -> PlanDocument:
        if approved:
            raise PermissionError("Approved plans are immutable; enter plan mode to create a new plan")
        path = self.paths.plan_path(slug)
        if not path.exists():
            raise FileNotFoundError(f"Plan not found: {slug}")
        if not path.stat().st_mode & 0o200:
            raise PermissionError("Approved plans are immutable; enter plan mode to create a new plan")
        atomic_write_bytes(path, markdown.encode("utf-8"))
        return self.read(slug)

    def seal(self, slug: str) -> PlanDocument:
        document = self.read(slug)
        document.path.chmod(0o400)
        return self.read(slug)

    def unseal(self, slug: str) -> PlanDocument:
        document = self.read(slug)
        document.path.chmod(0o600)
        return self.read(slug)

    def verify(self, slug: str, expected_sha256: str) -> bool:
        return self.read(slug).sha256 == expected_sha256
