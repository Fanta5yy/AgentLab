"""Typer entrypoint for AgentLab."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from agentlab.config import DEFAULT_MODEL
from agentlab.permissions import PermissionMode
from agentlab.tui.app import AgentLabApp

app = typer.Typer(
    name="agentlab",
    help="AgentLab: a Claude Code-inspired terminal coding agent.",
    no_args_is_help=False,
)


@app.callback(invoke_without_command=True)
def main(
    cwd: Path = typer.Option(
        Path.cwd(),
        "--cwd",
        help="Workspace directory AgentLab can operate in.",
        resolve_path=True,
        exists=True,
        file_okay=False,
        dir_okay=True,
    ),
    model: str = typer.Option(DEFAULT_MODEL, "--model", "-m", help="DeepSeek model name."),
    permission_mode: PermissionMode = typer.Option(
        PermissionMode.DEFAULT,
        "--permission-mode",
        help="Initial permission mode.",
        case_sensitive=False,
    ),
    resume: Optional[str] = typer.Option(None, "--resume", help="Resume a session id."),
    debug: bool = typer.Option(False, "--debug", help="Show provider/tool debug details in the transcript."),
) -> None:
    """Launch the terminal UI."""

    AgentLabApp(
        cwd=cwd,
        model=model,
        permission_mode=permission_mode,
        resume_session=resume,
        debug=debug,
    ).run()


if __name__ == "__main__":
    app()

