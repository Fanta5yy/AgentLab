"""Only fixture and natural-language instructions enter the workspace."""

from dataclasses import dataclass
from pathlib import Path
import tomllib

from agentlab.evals.live_eval.models import CaseSpec


@dataclass(frozen=True)
class LiveCase:
    spec: CaseSpec
    root: Path

    @property
    def task(self) -> str:
        return (self.root / "task.md").read_text(encoding="utf-8").strip()


class LiveCatalog:
    def __init__(self, root: Path | None = None):
        self.root = (root or Path(__file__).parent / "cases").resolve()

    def load(self, case_id: str) -> LiveCase:
        root = (self.root / case_id).resolve()
        if root.parent != self.root or not root.is_dir():
            raise ValueError(f"未知 live_eval 任务：{case_id}")
        spec = CaseSpec.model_validate(tomllib.loads((root / "case.toml").read_text(encoding="utf-8")))
        if spec.id != case_id:
            raise ValueError("任务目录与 id 不一致")
        for name in ("fixture", "task.md", "hidden_tests.py"):
            if not (root / name).exists():
                raise ValueError(f"任务缺少 {name}")
        if any(path.is_symlink() for path in root.rglob("*")):
            raise ValueError("任务源文件不得含符号链接")
        return LiveCase(spec, root)

    def list(self) -> list[LiveCase]:
        return [self.load(path.name) for path in sorted(self.root.iterdir()) if (path / "case.toml").is_file()]
