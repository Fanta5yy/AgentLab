"""Environment loading helpers."""

from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv


def load_agentlab_env(cwd: Path | None = None) -> None:
    """Load .env files without overriding already-exported variables.

    Search order:
    1. current workspace, so a project can provide a local credential
    2. AgentLab source root .env when running from a local/editable checkout
    3. ~/.agentlab/.env as a fallback for packaged `uv tool` installs

    The source-root fallback preserves the development workflow where one
    AgentLab checkout provides credentials for launches from arbitrary
    workspaces. A wheel has no source-root .env, so it naturally falls back to
    the stable user-level location instead.
    """

    candidates: list[Path] = []
    if cwd is not None:
        candidates.append(cwd.resolve() / ".env")
    candidates.append(Path(__file__).resolve().parents[2] / ".env")
    candidates.append(Path.home() / ".agentlab" / ".env")

    for path in candidates:
        if path.exists():
            load_dotenv(path, override=False)
