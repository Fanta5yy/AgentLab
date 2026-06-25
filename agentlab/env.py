"""Environment loading helpers."""

from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv


def load_agentlab_env(cwd: Path | None = None) -> None:
    """Load .env files without overriding already-exported variables.

    Search order:
    1. current workspace, so each project can keep its own key/config
    2. AgentLab project root, useful while developing this editable install
    """

    candidates: list[Path] = []
    if cwd is not None:
        candidates.append(cwd.resolve() / ".env")
    candidates.append(Path(__file__).resolve().parents[1] / ".env")

    for path in candidates:
        if path.exists():
            load_dotenv(path, override=False)

