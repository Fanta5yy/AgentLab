"""Typer entrypoint for AgentLab."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from agentlab.permissions import PermissionMode
from agentlab.shell_config import ShellSandboxBackend

app = typer.Typer(
    name="agentlab",
    help="AgentLab: a Claude Code-inspired terminal coding agent.",
    no_args_is_help=False,
)


@app.command("cleanup-legacy")
def cleanup_legacy(
    cwd: Path = typer.Option(
        Path.cwd(),
        "--cwd",
        help="Workspace whose legacy .agentlab state should be inspected.",
        resolve_path=True,
        exists=True,
        file_okay=False,
        dir_okay=True,
    ),
    delete: bool = typer.Option(False, "--delete", help="Apply the planned removals after confirmation."),
    yes: bool = typer.Option(False, "--yes", help="Skip the interactive confirmation; requires --delete."),
    migrate_mcp: bool = typer.Option(False, "--migrate-mcp", help="Move .agentlab/mcp.json to .mcp.json when it is safe."),
) -> None:
    """Dry-run or remove workspace-local state that current sessions no longer use."""

    from agentlab.legacy_cleanup import apply_legacy_cleanup, format_legacy_cleanup_plan, plan_legacy_cleanup

    if yes and not delete:
        typer.echo("--yes requires --delete.", err=True)
        raise typer.Exit(2)
    plan = plan_legacy_cleanup(cwd, migrate_mcp=migrate_mcp)
    typer.echo(format_legacy_cleanup_plan(plan))
    if plan.errors:
        raise typer.Exit(2)
    if not delete:
        typer.echo("Dry run only. Re-run with --delete to apply these actions.")
        return
    if not plan.actions:
        return
    if not yes and not typer.confirm("Delete the listed legacy state?", default=False):
        typer.echo("Legacy cleanup cancelled.")
        raise typer.Exit(1)
    applied = apply_legacy_cleanup(plan)
    typer.echo(f"Removed or migrated {len(applied)} legacy path(s).")


@app.callback(invoke_without_command=True)
def main(
    ctx: typer.Context,
    cwd: Path = typer.Option(
        Path.cwd(),
        "--cwd",
        help="Workspace directory AgentLab can operate in.",
        resolve_path=True,
        exists=True,
        file_okay=False,
        dir_okay=True,
    ),
    model: str | None = typer.Option(None, "--model", "-m", help="Provider-qualified or unique catalog model override for this launch."),
    agent: str | None = typer.Option(None, "--agent", help="Use a named subagent profile for the whole session."),
    agents: list[Path] | None = typer.Option(None, "--agents", help="Session-only agent profile Markdown file or directory; repeatable."),
    permission_mode: PermissionMode | None = typer.Option(
        None,
        "--permission-mode",
        help="Initial permission mode (defaults to auto unless settings override it).",
        case_sensitive=False,
    ),
    resume: Optional[str] = typer.Option(None, "--resume", help="Resume a session id."),
    continue_session: bool = typer.Option(False, "--continue", help="Continue the most recently updated v10 session for this workspace."),
    debug: bool = typer.Option(False, "--debug", help="Show provider/tool debug details in the transcript."),
    shell_sandbox_backend: ShellSandboxBackend | None = typer.Option(None, "--shell-sandbox-backend", help="Shell sandbox backend override: seatbelt or trusted container."),
    dangerously_skip_permissions: bool = typer.Option(False, "--dangerously-skip-permissions", help="Disable approvals and the Shell sandbox for this session."),
) -> None:
    """Launch the terminal UI."""

    if ctx.invoked_subcommand is not None:
        return

    if dangerously_skip_permissions:
        confirmed = typer.confirm(
            "This disables approval prompts and the Shell sandbox for this session. Continue?",
            default=False,
        )
        if not confirmed:
            raise typer.Exit(2)

    if resume and continue_session:
        typer.echo("Use either --resume or --continue, not both.", err=True)
        raise typer.Exit(2)
    if continue_session:
        from agentlab.session_runtime import SessionRuntime
        from agentlab.storage.transcript import SCHEMA_VERSION

        summaries = [item for item in SessionRuntime.list_session_summaries(cwd) if item.schema_version == SCHEMA_VERSION]
        if not summaries:
            typer.echo(
                "No resumable v10 session found for this workspace. "
                "No resumable v9 session found: v4-v9 sessions are legacy read-only.",
                err=True,
            )
            raise typer.Exit(2)
        resume = summaries[0].session_id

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
            startup_agent=agent,
            agent_definitions=tuple(agents or ()),
            permission_mode=permission_mode,
            resume_session=resume,
            debug=debug,
            shell_sandbox_backend=shell_sandbox_backend,
            dangerously_skip_permissions=dangerously_skip_permissions,
        ).run()
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc
    except RuntimeError as exc:
        # Legacy v4-v9 transcripts are intentionally view-only.  Surface a
        # concise CLI error instead of leaking a writer/lock traceback when a
        # caller attempts ``--resume`` on one of them.
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc


if __name__ == "__main__":
    app()
