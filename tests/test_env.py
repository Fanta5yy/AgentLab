from __future__ import annotations

import os
from pathlib import Path

from agentlab.env import load_agentlab_env


def test_load_agentlab_env_from_workspace(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    (tmp_path / ".env").write_text("DEEPSEEK_API_KEY=workspace-key\n", encoding="utf-8")

    load_agentlab_env(tmp_path)

    assert os.environ["DEEPSEEK_API_KEY"] == "workspace-key"


def test_load_agentlab_env_does_not_override_exported_value(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "exported-key")
    (tmp_path / ".env").write_text("DEEPSEEK_API_KEY=workspace-key\n", encoding="utf-8")

    load_agentlab_env(tmp_path)

    assert os.environ["DEEPSEEK_API_KEY"] == "exported-key"

