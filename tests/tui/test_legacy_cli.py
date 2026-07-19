from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from agentlab.cli import app


def test_cli_resume_reports_legacy_transcript_path(tmp_path: Path) -> None:
    session_dir = tmp_path / ".agentlab" / "sessions" / "legacy"
    session_dir.mkdir(parents=True)
    transcript = session_dir / "transcript.jsonl"
    transcript.write_text("", encoding="utf-8")

    result = CliRunner().invoke(app, ["--cwd", str(tmp_path), "--resume", "legacy"])

    assert result.exit_code == 2
    assert "legacy schema" in result.output
    assert str(transcript) in result.output
