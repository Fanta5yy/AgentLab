from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from agentlab.cli import app
from agentlab.security.models import PermissionMode
from agentlab.session.session import SessionRuntime
from agentlab.tui.app import AgentLabApp


def test_cli_defaults_to_auto_and_preserves_explicit_default(tmp_path: Path, monkeypatch) -> None:
    modes = []

    def fake_run(self: AgentLabApp) -> None:
        modes.append(self.runtime.permission_mode)
        self.store.close()

    monkeypatch.setattr(AgentLabApp, "run", fake_run)
    assert CliRunner().invoke(app, ["--cwd", str(tmp_path)]).exit_code == 0
    assert CliRunner().invoke(app, ["--cwd", str(tmp_path), "--permission-mode", "default"]).exit_code == 0
    assert modes == [PermissionMode.AUTO, PermissionMode.DEFAULT]


def test_cli_resume_does_not_discover_project_local_legacy_session(tmp_path: Path) -> None:
    session_dir = tmp_path / ".agentlab" / "sessions" / "legacy"
    session_dir.mkdir(parents=True)
    transcript = session_dir / "transcript.jsonl"
    transcript.write_text("", encoding="utf-8")

    result = CliRunner().invoke(app, ["--cwd", str(tmp_path), "--resume", "legacy"])

    assert result.exit_code == 2
    assert "Session not found: legacy" in result.output
    assert str(transcript) not in result.output


def test_cli_continue_selects_latest_v6_session(tmp_path: Path, monkeypatch) -> None:
    first = SessionRuntime(tmp_path)
    first.append_message({"role": "user", "content": "first"})
    first.close()
    second = SessionRuntime(tmp_path)
    second.append_message({"role": "user", "content": "second"})
    second_id = second.session_id
    second.close()
    opened: list[str] = []

    def fake_run(self: AgentLabApp) -> None:
        opened.append(self.store.session_id)
        self.store.close()

    monkeypatch.setattr(AgentLabApp, "run", fake_run)

    result = CliRunner().invoke(app, ["--cwd", str(tmp_path), "--continue"])

    assert result.exit_code == 0
    assert opened == [second_id]


def test_cli_continue_requires_a_session_and_excludes_resume(tmp_path: Path) -> None:
    missing = CliRunner().invoke(app, ["--cwd", str(tmp_path), "--continue"])
    conflict = CliRunner().invoke(app, ["--cwd", str(tmp_path), "--continue", "--resume", "session-id"])

    assert missing.exit_code == 2
    assert "No resumable v11 session found" in missing.output
    assert conflict.exit_code == 2
    assert "either --resume or --continue" in conflict.output
