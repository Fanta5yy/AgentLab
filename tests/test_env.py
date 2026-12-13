from __future__ import annotations

import os
from pathlib import Path

import agentlab.config.env
from agentlab.config.env import load_agentlab_env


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


def test_load_agentlab_env_falls_back_to_source_root_from_any_workspace(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    package_root = tmp_path / "agentlab-source"
    module_path = package_root / "agentlab" / "config" / "env.py"
    module_path.parent.mkdir(parents=True)
    module_path.touch()
    (package_root / ".env").write_text("DEEPSEEK_API_KEY=source-key\n", encoding="utf-8")
    monkeypatch.setattr(agentlab.config.env, "__file__", str(module_path))

    load_agentlab_env(tmp_path / "unrelated-workspace")

    assert os.environ["DEEPSEEK_API_KEY"] == "source-key"
