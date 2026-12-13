"""Agent, shell, workspace and integration commands."""

from __future__ import annotations

from typing import TYPE_CHECKING

from agentlab.shell.config import shell_config_from_run_config
from agentlab.tui.adapters import Region
from agentlab.tui.overlays import CommandPanelItem
from agentlab.tui.widgets.common import _safe_error

if TYPE_CHECKING:
    from agentlab.tui.app import AgentLabApp


async def cmd_diff(app: AgentLabApp, rest: str) -> None:
    if rest:
        await app._add_system("usage: /diff")
        return
    await app.action_open_diff()


async def cmd_tasks(app: AgentLabApp, _: str) -> None:
    tasks = app.store.tasks.list()
    jobs = app.store.shell_jobs.list()
    items = [CommandPanelItem("Tasks", detail=f"{len(tasks)} total", disabled=True)]
    items.extend(CommandPanelItem(item.subject, detail=f"[{item.status}] {item.id}", disabled=True) for item in tasks)
    items.append(CommandPanelItem("Shell Jobs", detail=f"{len(jobs)} total", disabled=True))
    items.extend(
        CommandPanelItem(item.command[:72], value=item.job_id, detail=f"[{item.status}] {item.job_id}") for item in jobs
    )
    app._open_command_panel(
        "Tasks",
        items,
        app._select_shell_job,
    )


async def cmd_bashes(app: AgentLabApp, _: str) -> None:
    jobs = app.store.shell_jobs.list()
    app._open_command_panel(
        "Shell Jobs",
        [
            CommandPanelItem(item.command[:72], value=item.job_id, detail=f"[{item.status}] {item.job_id}")
            for item in jobs
        ]
        or [CommandPanelItem("No shell jobs", disabled=True)],
        app._select_shell_job,
    )


async def cmd_sandbox(app: AgentLabApp, _: str) -> None:
    shell = shell_config_from_run_config(app.runtime.run_config)
    context = app.runtime.run_config.permission_context
    app._open_command_panel(
        "Sandbox",
        [
            CommandPanelItem(
                "Mode",
                detail=f"backend={shell.sandbox_backend}; enabled={shell.enabled}; behavior follows {app.permission_mode.value}",
                disabled=True,
            ),
            CommandPanelItem(
                "Filesystem",
                detail=f"allowWrite={list(shell.filesystem.allow_write) or ['workspace']}; denyWrite={list(shell.filesystem.deny_write)}; denyRead={list(shell.filesystem.deny_read)}",
                disabled=True,
            ),
            CommandPanelItem(
                "Network",
                detail=f"ports={list(shell.network.allowed_ports)}; allow={list(shell.network.allowed_domains)}; deny={list(shell.network.denied_domains)}; session={sorted(app.runtime.run_config.shell_session_allowed_domains)}",
                disabled=True,
            ),
            CommandPanelItem(
                "Runtime",
                detail=f"fail-closed; unsandboxedFallback={shell.allow_unsandboxed_fallback}; interactiveStallMs={shell.interactive_stall_ms}; trustedBootstrap={shell.trusted_bootstrap}; projectTrusted={getattr(context, 'project_trusted', False)}",
                disabled=True,
            ),
        ],
    )


async def cmd_dock(app: AgentLabApp, rest: str) -> None:
    target = rest or "toggle"
    if target == "tasks":
        app.state.workspace.tasks_expanded = not app.state.workspace.tasks_expanded
    elif target == "all":
        app.state.workspace.pane_visible = True
        app.state.workspace.tasks_expanded = True
    elif target == "none":
        app.state.workspace.pane_visible = False
    elif target == "toggle":
        app.state.workspace.pane_visible = not app.state.workspace.pane_visible
    else:
        await app._add_system("usage: /dock tasks|all|none|toggle")
        return
    await app._refresh_regions(Region.WORKSPACE)


async def cmd_parallel(app: AgentLabApp, rest: str) -> None:
    if not rest.startswith("research"):
        await app._add_system("usage: /parallel research [task_id ...] [--max N] [--focus TEXT]")
        return
    prompt = (
        "The user explicitly requested parallel subagent research. Use background Agent calls, join every result, then summarize with evidence.\n"
        + rest
    )
    await app.submissions.submit(prompt)


async def cmd_agents(app: AgentLabApp, rest: str) -> None:
    parts = rest.split(maxsplit=1)
    if parts and parts[0] == "show" and len(parts) > 1:
        await app._open_subagent(parts[1])
        return
    if parts and parts[0] == "stop" and len(parts) > 1:
        stopped = await app.runtime.stop_subagent(parts[1])
        await app._add_system(f"stop requested: {parts[1]}" if stopped else f"subagent not running: {parts[1]}")
        return
    if parts and parts[0] == "resume" and len(parts) > 1:
        try:
            record = await app.runtime.start_subagent("", "", resume_agent_id=parts[1])
        except ValueError as exc:
            await app._add_system(str(exc))
            return
        await app._add_system(f"resumed subagent {record.agent_id} ({record.agent_name})")
        return
    if parts and parts[0] == "merge" and len(parts) > 1:
        result = await app.runtime.merge_subagent(parts[1])
        await app._add_system(result.content)
        return
    if parts and parts[0] == "discard" and len(parts) > 1:
        ok = await app.runtime.discard_subagent(parts[1])
        await app._add_system(
            f"discarded subagent worktree {parts[1]}" if ok else f"unable to discard subagent worktree {parts[1]}"
        )
        return
    if parts and parts[0] == "run" and len(parts) > 1:
        run_parts = parts[1].split(maxsplit=1)
        if len(run_parts) != 2:
            await app._add_system("usage: /agents run <agent> <task>")
            return
        try:
            record = await app.runtime.start_subagent(run_parts[0], run_parts[1])
        except ValueError as exc:
            await app._add_system(str(exc))
            return
        await app._add_system(f"started background subagent {record.agent_id} ({record.agent_name})")
        return
    records = app.store.latest_agents()
    profiles = app.runtime.agent_profiles()
    lines = [
        "Agents:",
        *(
            f"- {item.name} ({item.permission_mode.value}): {item.description or 'custom subagent'}"
            for item in profiles.list_profiles()
        ),
    ]
    if records:
        lines.append("Workers:")
        lines.extend(f"- [{item.status}] {item.agent_id} {item.task}" for item in records)
    team = app.store.current_team()
    if team is not None and team.enabled:
        lines.append(f"Team {team.team_id} [{team.team_status}] ({team.display_mode}):")
        lines.extend(
            f"- member {member_id} {team.member_names.get(member_id, '')}".rstrip() for member_id in team.member_ids
        )
    if profiles.errors:
        lines.append("Errors:")
        lines.extend(f"- {error}" for error in profiles.errors)
    if not rest and records:
        app._open_command_panel(
            "Subagents",
            [
                CommandPanelItem(
                    item.task or item.agent_name, value=item.agent_id, detail=f"[{item.status}] {item.agent_name}"
                )
                for item in records
            ],
            app._select_agent,
        )
        return
    await app._add_system("\n".join(lines))


async def cmd_subtask(app: AgentLabApp, rest: str) -> None:
    from agentlab.core.models import AgentIsolation

    value = rest.strip()
    isolation = AgentIsolation.SHARED
    try:
        if value.startswith("--isolation="):
            raw, _, value = value.partition(" ")
            isolation = AgentIsolation(raw.split("=", 1)[1])
        elif value.startswith("--isolation "):
            _, _, remainder = value.partition(" ")
            raw, _, value = remainder.partition(" ")
            isolation = AgentIsolation(raw)
        elif value.startswith("isolation="):
            raw, _, value = value.partition(" ")
            isolation = AgentIsolation(raw.split("=", 1)[1])
        record = await app.runtime.start_fork_subtask(value, isolation=isolation)
    except (ValueError, KeyError) as exc:
        await app._add_system(str(exc))
        return
    await app._add_system(f"started fork subtask {record.agent_id}")


async def cmd_mcp(app: AgentLabApp, rest: str) -> None:
    manager = app.runtime.mcp_manager
    try:
        if rest.startswith("refresh"):
            server = rest.partition(" ")[2]
            await manager.refresh(server)
        if rest.startswith("tools"):
            server = rest.partition(" ")[2]
            tools = await manager.list_tools(server)
            await app._add_system("MCP tools:\n" + "\n".join(f"- {item.direct_name}" for item in tools))
            return
        statuses = manager.server_statuses()
        if not statuses:
            await app._add_system("MCP: none")
            return
        if not rest:
            items: list[CommandPanelItem] = []
            for item in statuses:
                name = str(item.get("name") or "")
                status = str(item.get("status") or "unknown")
                transport = str(item.get("transport") or "")
                items.append(
                    CommandPanelItem(f"{name} tools", value=f"tools:{name}", detail=f"{status} {transport}".strip())
                )
                items.append(
                    CommandPanelItem(f"{name} refresh", value=f"refresh:{name}", detail="refresh server metadata")
                )
            app._open_command_panel("MCP", items, app._select_mcp)
            return
        await app._add_system(
            "MCP:\n" + "\n".join(f"- {item.get('name')}: {item.get('status', 'unknown')}" for item in statuses)
        )
    except Exception as exc:
        await app._add_system(f"MCP failed: {_safe_error(exc)}")
