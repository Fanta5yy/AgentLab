"""Discovery and validation of evaluation case manifests."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from agentlab.evals.models import EvalCaseManifest


@dataclass(frozen=True, slots=True)
class EvalCase:
    manifest: EvalCaseManifest
    root: Path
    task: str
    fixture_dir: Path
    verifier_path: Path


class EvalCatalog:
    def __init__(self, cases_root: Path) -> None:
        self.cases_root = cases_root.resolve()

    @classmethod
    def default(cls) -> "EvalCatalog":
        project_root = Path(__file__).resolve().parents[2]
        source_cases = project_root / "evals" / "cases"
        if source_cases.exists():
            return cls(source_cases)
        return cls(Path(__file__).resolve().parent / "cases")

    def list_cases(self) -> list[EvalCase]:
        if not self.cases_root.exists():
            return []
        return [self.load(path.name) for path in sorted(self.cases_root.iterdir()) if path.is_dir() and (path / "case.toml").exists()]

    def load(self, case_id: str) -> EvalCase:
        root = (self.cases_root / case_id).resolve()
        if root.parent != self.cases_root or not root.is_dir():
            raise ValueError(f"Unknown eval case: {case_id}")
        manifest_path = root / "case.toml"
        task_path = root / "task.md"
        fixture_dir = root / "fixture"
        verifier_path = root / "verify.py"
        missing = [path.name for path in (manifest_path, task_path, fixture_dir, verifier_path) if not path.exists()]
        if missing:
            raise ValueError(f"Eval case {case_id} is missing: {', '.join(missing)}")
        try:
            manifest = EvalCaseManifest.model_validate(tomllib.loads(manifest_path.read_text(encoding="utf-8")))
        except (tomllib.TOMLDecodeError, ValidationError) as exc:
            raise ValueError(f"Invalid eval case manifest {manifest_path}: {exc}") from exc
        if manifest.id != case_id:
            raise ValueError(f"Eval case directory {case_id} does not match manifest id {manifest.id}")
        task = task_path.read_text(encoding="utf-8").strip()
        if not task:
            raise ValueError(f"Eval case {case_id} has an empty task.md")
        return EvalCase(manifest=manifest, root=root, task=task, fixture_dir=fixture_dir, verifier_path=verifier_path)
