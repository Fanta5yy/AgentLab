"""Typer entrypoint for AgentLab."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from agentlab.config import DEFAULT_MODEL
from agentlab.permissions import PermissionMode
from agentlab.shell_config import ShellNetworkPolicy, ShellSandboxBackend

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
    shell_sandbox_backend: ShellSandboxBackend | None = typer.Option(None, "--shell-sandbox-backend", help="Shell sandbox backend override: auto or seatbelt."),
    shell_network_policy: ShellNetworkPolicy | None = typer.Option(None, "--shell-network-policy", help="Shell network policy override: deny, ask, or allow."),
    shell_auto_allow_sandboxed: bool | None = typer.Option(None, "--shell-auto-allow-sandboxed/--no-shell-auto-allow-sandboxed", help="Auto-allow sandbox-contained shell commands in auto mode."),
    dangerously_skip_permissions: bool = typer.Option(False, "--dangerously-skip-permissions", help="Enable session-only bypassPermissions mode. This bypasses review prompts but not hard safety boundaries."),
) -> None:
    """Launch the terminal UI."""

    if dangerously_skip_permissions:
        confirmed = typer.confirm(
            "bypassPermissions suppresses normal approval prompts for this session. Hard safety boundaries remain. Continue?",
            default=False,
        )
        if not confirmed:
            raise typer.Exit(2)

    try:
        from agentlab.tui.app import AgentLabApp
    except ModuleNotFoundError as exc:
        if exc.name == "mcp":
            typer.echo(
                "AgentLab is missing the Python package 'mcp'.\n"
                "Run from the project with `uv run agentlab`, or reinstall/sync dependencies with `uv sync`.",
                err=True,
            )
            raise typer.Exit(1) from exc
        raise

    try:
        AgentLabApp(
            cwd=cwd,
            model=model,
            permission_mode=permission_mode,
            resume_session=resume,
            debug=debug,
            shell_sandbox_backend=shell_sandbox_backend,
            shell_network_policy=shell_network_policy,
            shell_auto_allow_sandboxed=shell_auto_allow_sandboxed,
            dangerously_skip_permissions=dangerously_skip_permissions,
        ).run()
    except Exception as exc:
        from agentlab.tui.runtime import LegacySessionError

        if isinstance(exc, LegacySessionError):
            typer.echo(str(exc), err=True)
            raise typer.Exit(2) from exc
        raise


if __name__ == "__main__":
    app()
