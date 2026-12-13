"""Register built-in commands and user-defined skills."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from agentlab.tui.commands import CommandAvailability, CommandKind, CommandSource
from agentlab.tui.handlers import context, jobs, rewind, session, settings
from agentlab.tui.overlays import CommandPanelItem

if TYPE_CHECKING:
    from agentlab.tui.app import AgentLabApp


def register_commands(app: AgentLabApp) -> None:
    register = app.commands.register
    register(
        "help",
        "Browse commands and workflows",
        partial(session.cmd_help, app),
        category="Session",
        kind=CommandKind.PANEL,
    )
    register(
        "clear",
        "Start a fresh resumable session",
        partial(session.cmd_clear, app),
        aliases=("reset", "new"),
        category="Session",
    )
    register(
        "resume",
        "Resume a previous conversation",
        partial(session.cmd_resume, app),
        aliases=("continue",),
        argument_hint="[SESSION_ID]",
        category="Session",
        kind=CommandKind.PANEL,
    )
    register(
        "rename",
        "Rename the current session",
        partial(session.cmd_rename, app),
        argument_hint="TITLE",
        argument_required=True,
        category="Session",
    )
    register("status", "Show runtime status", partial(session.cmd_status, app), category="Session")
    register("exit", "Exit AgentLab", partial(session.cmd_exit, app), category="Session")
    register(
        "config",
        "Open configuration controls",
        partial(settings.cmd_config, app),
        aliases=("settings",),
        category="Configuration",
        kind=CommandKind.PANEL,
    )
    register(
        "model",
        "Show or set the session model",
        partial(settings.cmd_model, app),
        argument_hint="[NAME]",
        category="Configuration",
        kind=CommandKind.PANEL,
    )
    register(
        "providers",
        "Manage official providers and custom connections",
        partial(settings.cmd_providers, app),
        category="Configuration",
        kind=CommandKind.PANEL,
    )
    register(
        "effort",
        "Choose the current model's reasoning level",
        partial(settings.cmd_effort, app),
        argument_hint="[off|low|high|xhigh|max|auto]",
        category="Configuration",
        kind=CommandKind.PANEL,
    )
    register(
        "theme",
        "Choose a visual color theme",
        partial(settings.cmd_theme, app),
        argument_hint="[claude|codex|opencode|dracula|kimi]",
        category="Configuration",
        kind=CommandKind.PANEL,
    )
    register(
        "permissions",
        "Manage permission mode and rules",
        partial(context.cmd_permissions, app),
        aliases=("allowed-tools",),
        category="Configuration",
        kind=CommandKind.PANEL,
    )
    register(
        "mcp",
        "Inspect MCP servers and tools",
        partial(jobs.cmd_mcp, app),
        argument_hint="[refresh|tools]",
        category="Configuration",
        kind=CommandKind.PANEL,
    )
    register("doctor", "Run local configuration checks", partial(settings.cmd_doctor, app), category="Configuration")
    register(
        "plan",
        "Enter plan mode or inspect the current plan",
        partial(context.cmd_plan, app),
        argument_hint="[show|open]",
        category="Context",
    )
    register(
        "goal",
        "Set, inspect, or clear the active session goal",
        partial(session.cmd_goal, app),
        argument_hint="[CONDITION|clear]",
        category="Context",
    )
    register(
        "context",
        "Inspect context usage and compaction",
        partial(context.cmd_context, app),
        category="Context",
        kind=CommandKind.PANEL,
    )
    register(
        "compact",
        "Compact or inspect context",
        partial(context.cmd_compact, app),
        argument_hint="[list|show|FOCUS]",
        category="Context",
    )
    register(
        "memory",
        "Manage project instruction files",
        partial(context.cmd_memory, app),
        argument_hint="[AGENTS.md]",
        category="Context",
        kind=CommandKind.PANEL,
    )
    register(
        "diff",
        "Review current Git and session diffs",
        partial(jobs.cmd_diff, app),
        category="Context",
        kind=CommandKind.PANEL,
    )
    register("init", "Create or update project instructions", partial(context.cmd_init, app), category="Work")
    register(
        "tasks",
        "List backend tasks and shell jobs",
        partial(jobs.cmd_tasks, app),
        category="Work",
        kind=CommandKind.PANEL,
    )
    register("bashes", "Open shell jobs", partial(jobs.cmd_bashes, app), category="Work", kind=CommandKind.PANEL)
    register(
        "sandbox",
        "Inspect Bash sandbox policy",
        partial(jobs.cmd_sandbox, app),
        category="Configuration",
        kind=CommandKind.PANEL,
    )
    register(
        "agents",
        "Inspect or control subagents",
        partial(jobs.cmd_agents, app),
        argument_hint="[show|stop|run]",
        category="Work",
        kind=CommandKind.PANEL,
    )
    register(
        "subtask",
        "Fork the current context into a background subagent",
        partial(jobs.cmd_subtask, app),
        argument_hint="PROMPT",
        argument_required=True,
        category="Work",
        source=CommandSource.AGENTLAB,
    )
    register(
        "skills",
        "Browse AgentLab Markdown workflows",
        partial(context.cmd_skills, app),
        argument_hint="[reload]",
        category="Work",
        kind=CommandKind.PANEL,
    )
    register(
        "undo",
        "Undo an apply transaction",
        partial(rewind.cmd_undo, app),
        argument_hint="[latest|ID]",
        category="AgentLab",
        source=CommandSource.AGENTLAB,
    )
    register(
        "rewind",
        "Restore a previous message checkpoint",
        partial(rewind.cmd_rewind, app),
        argument_hint="[MESSAGE_OR_CHECKPOINT]",
        category="AgentLab",
        kind=CommandKind.PANEL,
        source=CommandSource.AGENTLAB,
    )
    register(
        "recovery",
        "Resolve blocked workspace transactions",
        partial(rewind.cmd_recovery, app),
        category="AgentLab",
        kind=CommandKind.PANEL,
        source=CommandSource.AGENTLAB,
    )
    register(
        "parallel",
        "Run explicit parallel research",
        partial(jobs.cmd_parallel, app),
        argument_hint="research ...",
        category="AgentLab",
        source=CommandSource.AGENTLAB,
    )
    register(
        "steer",
        "Send an immediate direction to the running agent",
        partial(session.cmd_steer, app),
        argument_hint="MESSAGE",
        argument_required=True,
        category="AgentLab",
        source=CommandSource.AGENTLAB,
    )
    register(
        "vim",
        "Enable or disable Vim input mode",
        partial(settings.cmd_vim, app),
        argument_hint="[on|off]",
        category="Configuration",
    )
    register(
        "btw",
        "Ask an ephemeral side question",
        partial(session.cmd_btw, app),
        argument_hint="[QUESTION]",
        category="Session",
    )
    for name, description, reason in (
        ("hooks", "Inspect hook configuration", "Hook execution is not implemented yet."),
        ("statusline", "Configure a status line", "AgentLab has no external status-line protocol yet."),
        ("cost", "Show provider cost", "The active provider does not expose a reliable pricing catalog yet."),
        ("export", "Export the current conversation", "Transcript export formats are not implemented yet."),
        (
            "add-dir",
            "Add another workspace directory",
            "Additional writable workspace roots need an explicit safety design.",
        ),
        ("files", "List files in active context", "Per-turn context file accounting is not implemented yet."),
        ("plugin", "Manage AgentLab plugins", "Plugin packaging is outside the current extension scope."),
    ):

        async def placeholder(_: str, feature: str = name, detail: str = reason) -> None:
            app._open_command_panel(feature, [CommandPanelItem(feature, detail=detail, disabled=True)])

        register(
            name,
            description,
            placeholder,
            category="Planned",
            kind=CommandKind.PLACEHOLDER,
            availability=CommandAvailability.PLANNED,
            disabled_reason=reason,
        )
