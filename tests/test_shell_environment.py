from __future__ import annotations

import json
import stat
from pathlib import Path

import pytest

import agentlab.shell_environment as shell_environment
from agentlab.session_runtime import SessionRuntime
from agentlab.shell_environment import ShellEnvironmentSnapshot


@pytest.fixture(autouse=True)
def clear_shell_environment_snapshot_cache() -> None:
    """Capture monkeypatches must not leak a synthetic PATH into later tests."""

    shell_environment._SNAPSHOT_CACHE.clear()
    yield
    shell_environment._SNAPSHOT_CACHE.clear()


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
    assert snapshot.bootstrap == ""


def test_shell_environment_capture_replays_bootstrap_only_when_explicitly_trusted(monkeypatch) -> None:
    shell_environment._SNAPSHOT_CACHE.clear()
    monkeypatch.setattr(shell_environment, "_capture_login_environment", lambda _shell: {"PATH": "/usr/bin:/bin"})
    monkeypatch.setattr(shell_environment, "_capture_bootstrap", lambda _shell: "alias ll='ls -l'\n")

    snapshot = ShellEnvironmentSnapshot.capture(trusted_bootstrap=True)

    assert snapshot.bootstrap == "alias ll='ls -l'\n"


def test_session_persists_empty_bootstrap_by_default(tmp_path: Path, monkeypatch) -> None:
    shell_environment._SNAPSHOT_CACHE.clear()
    monkeypatch.setattr(shell_environment, "_capture_login_environment", lambda _shell: {"PATH": "/usr/bin:/bin"})
    monkeypatch.setattr(shell_environment, "_capture_bootstrap", lambda _shell: "alias ll='ls -l'\n")
    session = SessionRuntime(tmp_path, storage_home=tmp_path / "storage")
    runtime_root = Path(session.session_dir) / "shell-runtime"

    assert (runtime_root / "environment.json").exists()
    bootstrap = runtime_root / "bootstrap.zsh"
    assert bootstrap.read_text(encoding="utf-8") == ""
    assert stat.S_IMODE(bootstrap.stat().st_mode) == 0o400
    metadata = json.loads((runtime_root / "environment.json").read_text(encoding="utf-8"))
    assert metadata["trusted_bootstrap"] is False
    assert metadata["bootstrap_ref"] == ""
    assert session.shell_environment.runtime_env(tmp_path / "runtime")["HOME"].endswith("runtime/home")
    session.close()


def test_session_migrates_legacy_bootstrap_to_empty_by_default(tmp_path: Path, monkeypatch) -> None:
    shell_environment._SNAPSHOT_CACHE.clear()
    monkeypatch.setattr(shell_environment, "_capture_login_environment", lambda _shell: {"PATH": "/usr/bin:/bin"})
    session = SessionRuntime(tmp_path, storage_home=tmp_path / "storage")
    runtime_root = Path(session.session_dir) / "shell-runtime"
    metadata_path = runtime_root / "environment.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata.pop("trusted_bootstrap")
    metadata["environment"]["SERVICE_PASSWORD"] = "legacy-secret"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    bootstrap = runtime_root / "bootstrap.zsh"
    bootstrap.chmod(0o600)
    bootstrap.write_text("alias legacy='unsafe'\n", encoding="utf-8")

    snapshot = ShellEnvironmentSnapshot.for_session(session)

    assert snapshot.bootstrap == ""
    assert "SERVICE_PASSWORD" not in snapshot.environment
    assert bootstrap.read_text(encoding="utf-8") == ""
    persisted = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert persisted["trusted_bootstrap"] is False
    assert "SERVICE_PASSWORD" not in persisted["environment"]
    session.close()


def test_session_recaptures_bootstrap_after_explicit_trust(tmp_path: Path, monkeypatch) -> None:
    shell_environment._SNAPSHOT_CACHE.clear()
    monkeypatch.setattr(shell_environment, "_capture_login_environment", lambda _shell: {"PATH": "/usr/bin:/bin"})
    monkeypatch.setattr(shell_environment, "_capture_bootstrap", lambda _shell: "alias ll='ls -l'\n")
    session = SessionRuntime(tmp_path, storage_home=tmp_path / "storage")
    runtime_root = Path(session.session_dir) / "shell-runtime"

    snapshot = ShellEnvironmentSnapshot.for_session(session, trusted_bootstrap=True)

    assert snapshot.bootstrap == "alias ll='ls -l'\n"
    assert (runtime_root / "bootstrap.zsh").read_text(encoding="utf-8") == "alias ll='ls -l'\n"
    assert json.loads((runtime_root / "environment.json").read_text(encoding="utf-8"))["trusted_bootstrap"] is True
    session.close()
