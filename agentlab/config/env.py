"""Environment loading helpers."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import dotenv_values, load_dotenv
from dotenv.variables import parse_variables


def _env_paths(cwd: Path | None) -> list[Path]:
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

    return [path for path in dict.fromkeys(candidates) if path.is_file()]


def read_agentlab_env(cwd: Path) -> dict[str, str]:
    """按终端的优先级展开变量。托管会话只读取快照，不修改进程环境。"""
    values = dict(os.environ)
    for path in _env_paths(cwd):
        local = {}
        for key, raw in dotenv_values(path, interpolate=False).items():
            if raw is not None:
                scope = local | values
                local[key] = "".join(atom.resolve(scope) for atom in parse_variables(raw))
        values = local | values
    return values


def load_agentlab_env(cwd: Path | None = None) -> None:
    for path in _env_paths(cwd):
        load_dotenv(path, override=False)
