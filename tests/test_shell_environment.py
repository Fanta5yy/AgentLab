from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

import agentlab.shell.environment as shell_environment
from agentlab.session.session import SessionRuntime
from agentlab.shell.environment import ShellEnvironmentSnapshot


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


@pytest.mark.parametrize("variable", ["VIRTUAL_ENV", "CONDA_PREFIX"])
def test_login_shell_keeps_activated_python_environment(tmp_path: Path, monkeypatch, variable: str) -> None:
    prefix = tmp_path / "active-python"
    monkeypatch.delenv("VIRTUAL_ENV", raising=False)
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.setenv(variable, str(prefix))
    monkeypatch.setenv("PATH", os.pathsep.join([str(prefix / "bin"), "/usr/bin", "/bin"]))
    monkeypatch.setattr(shell_environment, "_capture_login_environment", lambda _shell: {"PATH": "/opt/tools/bin:/usr/bin:/bin", variable: "/old/env"})

    snapshot = ShellEnvironmentSnapshot.capture()

    assert snapshot.environment[variable] == str(prefix)
    assert snapshot.environment["PATH"].split(os.pathsep) == [str(prefix / "bin"), "/opt/tools/bin", "/usr/bin", "/bin"]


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


def test_java_and_maven_use_runtime_home_and_reviewed_proxy(tmp_path: Path) -> None:
    from xml.etree import ElementTree

    snapshot = ShellEnvironmentSnapshot.minimal()
    runtime = tmp_path / "runtime with spaces"
    environment = snapshot.runtime_env(runtime, proxy_url="http://127.0.0.1:12345")
    options = environment["JAVA_TOOL_OPTIONS"]
    assert f'-Duser.home="{runtime / "home"}"' in options
    assert "-Dhttps.proxyHost=127.0.0.1 -Dhttps.proxyPort=12345" in options
    settings = ElementTree.parse(runtime / "home" / ".m2" / "settings.xml")
    assert settings.findtext("proxies/proxy/host") == "127.0.0.1"
    assert settings.findtext("proxies/proxy/port") == "12345"
    assert "JAVA_TOOL_OPTIONS" not in snapshot.runtime_env(tmp_path / "no-proxy")
