from __future__ import annotations

import stat
from pathlib import Path

import agentlab.shell_environment as shell_environment
from agentlab.session_runtime import SessionRuntime
from agentlab.shell_environment import ShellEnvironmentSnapshot


def test_shell_environment_capture_filters_secret_names(monkeypatch) -> None:
    shell_environment._SNAPSHOT_CACHE.clear()
    monkeypatch.setenv("AGENTLAB_TEST_TOKEN", "do-not-copy")
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setattr(
        shell_environment,
        "_capture_login_environment",
        lambda _shell: {
            "PATH": "/opt/tool/bin:/usr/bin:/bin",
            "VIRTUAL_ENV": "/workspace/.venv",
            "SERVICE_PASSWORD": "hidden",
        },
    )
    monkeypatch.setattr(shell_environment, "_capture_bootstrap", lambda _shell: "alias ll='ls -l'\n")

    snapshot = ShellEnvironmentSnapshot.capture()

    assert snapshot.environment["PATH"].startswith("/opt/tool/bin")
    assert snapshot.environment["VIRTUAL_ENV"] == "/workspace/.venv"
    assert "AGENTLAB_TEST_TOKEN" not in snapshot.environment
    assert "SERVICE_PASSWORD" not in snapshot.environment
    assert "alias ll=" in snapshot.bootstrap


def test_session_persists_read_only_shell_bootstrap(tmp_path: Path, monkeypatch) -> None:
    shell_environment._SNAPSHOT_CACHE.clear()
    monkeypatch.setattr(shell_environment, "_capture_login_environment", lambda _shell: {"PATH": "/usr/bin:/bin"})
    monkeypatch.setattr(shell_environment, "_capture_bootstrap", lambda _shell: "alias ll='ls -l'\n")
    session = SessionRuntime(tmp_path, storage_home=tmp_path / "storage")
    runtime_root = Path(session.session_dir) / "shell-runtime"

    assert (runtime_root / "environment.json").exists()
    bootstrap = runtime_root / "bootstrap.zsh"
    assert bootstrap.read_text(encoding="utf-8") == "alias ll='ls -l'\n"
    assert stat.S_IMODE(bootstrap.stat().st_mode) == 0o400
    assert session.shell_environment.runtime_env(tmp_path / "runtime")["HOME"].endswith("runtime/home")
    session.close()
