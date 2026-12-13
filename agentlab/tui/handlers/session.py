"""Conversation and input commands."""

from __future__ import annotations

from typing import TYPE_CHECKING

from agentlab.security.models import PermissionMode
from agentlab.tui.adapters import Region
from agentlab.tui.overlays import CommandPanelItem
from agentlab.tui.widgets.composer import PromptEditor

if TYPE_CHECKING:
    from agentlab.tui.app import AgentLabApp


async def cmd_help(app: AgentLabApp, _: str) -> None:
    items = [
        CommandPanelItem(
            item.label,
            value=item.name,
            detail=(item.description + (" · planned" if not item.implemented else "")),
            disabled=not item.implemented,
        )
        for item in app.commands.all()
    ]
    app._open_command_panel("Commands", items, app._select_help_command)


async def cmd_clear(app: AgentLabApp, _: str) -> None:
    await app.broker.cancel_all()
    await app.runtime.start_new_session()
    app._shell_job_completions.clear()
    await app._reset_session_projection()


async def cmd_goal(app: AgentLabApp, rest: str) -> None:
    value = rest.strip()
    if value == "clear":
        goal = app.runtime.clear_goal()
        await app._add_system("Goal cleared" if goal else "No active Goal")
        return
    goal = app.store.current_goal()
    if not value:
        if goal is None:
            await app._add_system("Goal: none")
            return
        await app._add_system(
            f"Goal {goal.goal_id} [{goal.status.value}]\n{goal.condition}\n"
            f"started {goal.started_at} · evaluations {goal.evaluated_turns} · token spend {goal.token_spend}\n"
            f"last verdict {goal.last_verdict.value if goal.last_verdict else 'none'} · {goal.last_reason or 'none'}"
        )
        return
    try:
        goal = app.runtime.set_goal(value)
    except ValueError as exc:
        await app._add_system(str(exc))
        return
    await app._add_system(f"Goal set: {goal.condition}")
    await app.submissions.submit(
        "Begin working toward the active Goal.",
        message_metadata={"synthetic": True, "source": "goal_set", "goal_id": goal.goal_id},
    )
    app.runtime.set_permission_mode(PermissionMode.PLAN)
    app.state.footer.mode = PermissionMode.PLAN.value
    if rest:
        await app.submissions.submit(rest)
    else:
        await app._add_system("mode plan")


async def cmd_resume(app: AgentLabApp, rest: str) -> None:
    session_id = rest.strip()
    if not session_id:
        sessions = [summary for summary in app.runtime.list_sessions() if summary.session_id != app.store.session_id]
        items = [
            CommandPanelItem(
                summary.title,
                value=summary.session_id,
                detail=f"v{summary.schema_version} · {summary.session_id} · updated {summary.updated_at[:19].replace('T', ' ')}",
            )
            for summary in sessions
        ]
        if not items:
            await app._add_system("No previous sessions in this workspace.")
            return
        app._open_resume_session_picker(items)
        return
    await app._resume_session(session_id)


async def cmd_rename(app: AgentLabApp, rest: str) -> None:
    if not rest:
        editor = app.query_one(PromptEditor)
        editor.load_text("/rename ")
        editor.focus()
        app.state.footer.notice = "Enter a new session title"
        await app._refresh_regions(Region.COMPOSER | Region.FOOTER)
        return
    try:
        title = app.runtime.rename_session(rest)
    except ValueError as exc:
        await app._add_system(str(exc))
        return
    await app._add_system(f"session renamed: {title}")


async def cmd_steer(app: AgentLabApp, rest: str) -> None:
    text = rest.strip()
    if not text:
        await app._add_system("usage: /steer MESSAGE")
        return
    if app.runtime.request_steer(text):
        await app._add_system("Steer sent to the active run")
    else:
        await app._add_system("No active run to steer")


async def cmd_btw(app: AgentLabApp, rest: str) -> None:
    app._open_btw(rest.strip())


async def cmd_status(app: AgentLabApp, _: str) -> None:
    active, window = app.runtime.context_usage()
    await app._add_system(
        f"cwd {app.cwd}\nmodel {app.model}\neffort {app.runtime.effort}\ncredential {app.runtime.credential_source}\nmode {app.permission_mode.value}\n"
        f"session {app.store.session_id}\ncontext {active:,}/{window:,}\n"
        f"queue {len(app.state.queue.items)}\ntasks {len(app.state.workspace.tasks)}\nagents {len(app.state.workspace.agents)}"
    )


async def cmd_exit(app: AgentLabApp, _: str) -> None:
    app.exit()
