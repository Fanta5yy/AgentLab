"""Prompt, plan, memory, workflow and permission commands."""

from __future__ import annotations

import shlex
import subprocess
from functools import partial
from typing import TYPE_CHECKING

from agentlab.extensions.skills import LoadedSkill, SkillCatalog, SkillDiagnostic
from agentlab.runtime.dispatch import PromptSubmission
from agentlab.security.models import PermissionMode
from agentlab.security.paths import resolve_workspace_path
from agentlab.security.rules import PermissionRuleAction
from agentlab.security.settings import persist_permission_rule, remove_permission_rule
from agentlab.tui.commands import CommandSource, skill_command
from agentlab.tui.config import configured_editor
from agentlab.tui.overlays import CommandPanelItem
from agentlab.tui.widgets.common import _safe_error

if TYPE_CHECKING:
    from agentlab.tui.app import AgentLabApp


async def cmd_skill(app: AgentLabApp, skill: LoadedSkill, arguments: str) -> None:
    try:
        workflow = skill.render(arguments)
    except ValueError as exc:
        await app._add_system(str(exc))
        return
    raw = f"/{skill.name}{' ' + arguments if arguments else ''}"
    submission = PromptSubmission(
        display_text=raw,
        model_text="Follow this user-invoked AgentLab workflow.\n\n" + workflow,
        message_metadata={"slash_command": skill.name, "command_source": skill.source.value},
        tool_allowlist=skill.tool_allowlist,
    )
    await app.submissions.submit_submission(submission)


async def cmd_mode(app: AgentLabApp, rest: str) -> None:
    if not rest or rest == "next":
        await app.action_cycle_mode()
        return
    try:
        mode = app.runtime.set_permission_mode(rest)
    except ValueError:
        await app._add_system(f"Unknown mode: {rest}")
        return
    app.state.footer.mode = mode.value
    await app._add_system(f"mode {mode.value}")


async def cmd_plan(app: AgentLabApp, rest: str) -> None:
    if rest == "show":
        plan = app.store.latest_plan()
        await app._add_system(
            "Plan: none" if plan is None else f"Plan {plan.slug}\n{plan.title}\n{plan.status}\n{plan.markdown}"
        )
        return
    if rest == "open":
        plan = app.store.latest_plan()
        await app._add_system("Plan file: none" if plan is None else str(app.store.plans.read(plan.slug).path))
        return


async def cmd_init(app: AgentLabApp, _: str) -> None:
    await app.submissions.submit(
        "Create or update AGENTS.md with concise project instructions for future coding agents."
    )


async def cmd_context(app: AgentLabApp, _: str) -> None:
    details = app.runtime.context_details()
    records = app.store.list_compactions()
    context_line = (
        f"effective window {details['effective_window']:,}; active {details['active_tokens']:,}; "
        f"remaining {details['remaining_tokens']:,}"
    )
    app._open_command_panel(
        "Context",
        [
            CommandPanelItem("Context usage", detail=context_line, disabled=True),
            CommandPanelItem(
                "Compaction thresholds",
                detail=(
                    f"auto {details['auto_compact_threshold']:,}; warning {details['warning_threshold']:,}; "
                    f"blocking {details['blocking_threshold']:,}"
                ),
                disabled=True,
            ),
            CommandPanelItem(
                "Automatic compaction",
                detail=f"{details['until_auto_percent']}% until auto-compact",
                disabled=True,
            ),
            CommandPanelItem(
                "Prompt sources",
                detail=", ".join(details["prompt_diagnostics"].get("prompt_section_ids", [])) or "none",
                disabled=True,
            ),
            CommandPanelItem("Last compact", detail=details["last_compact_type"], disabled=True),
            CommandPanelItem("Compactions", detail=str(len(records)), disabled=True),
            CommandPanelItem("Compact now", value="compact", detail="generate a model handoff summary"),
        ],
        lambda value: cmd_compact(app, "") if value == "compact" else cmd_context(app, ""),
    )


async def cmd_memory(app: AgentLabApp, rest: str) -> None:
    allowed = ("AGENTS.md",)
    create, _, requested = rest.partition(" ")
    if create == "create":
        if requested not in allowed:
            await app._add_system("usage: /memory create AGENTS.md")
            return
        path = resolve_workspace_path(app.cwd, requested)
        if path.exists():
            await app._add_system(f"{requested} already exists.")
            return
        command = configured_editor(app.tui_config)
        if not command:
            await app._add_system("Set $VISUAL, $EDITOR, or /config editor COMMAND before creating project memory.")
            return
        try:
            argv = shlex.split(command)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# Project instructions\n", encoding="utf-8")
            with app.suspend():
                completed = subprocess.run([*argv, str(path)], cwd=app.cwd, check=False)
            await app._add_system(
                f"Created {requested}"
                if completed.returncode == 0
                else f"Editor exited with status {completed.returncode}; {requested} was created."
            )
        except (OSError, ValueError) as exc:
            await app._add_system(f"Could not create project memory: {_safe_error(exc)}")
        return
    if rest:
        if rest not in allowed:
            await app._add_system("usage: /memory AGENTS.md | /memory create AGENTS.md")
            return
        path = resolve_workspace_path(app.cwd, rest)
        if not path.exists():
            await app._add_system(f"{rest} does not exist. Select it from /memory only when ready to create it.")
            return
        await app._add_system(f"Project instruction file: {path}")
        return
    app._open_command_panel(
        "Project memory",
        [
            CommandPanelItem(
                name,
                value=name,
                detail="loaded when present" if resolve_workspace_path(app.cwd, name).exists() else "not created",
            )
            for name in allowed
        ],
        lambda value: cmd_memory(app, value),
    )


async def cmd_permissions(app: AgentLabApp, rest: str) -> None:
    parts = rest.split(maxsplit=3)
    if len(parts) == 4 and parts[0] in {"add", "remove"} and parts[1] in {"user", "project", "local"}:
        try:
            action = PermissionRuleAction(parts[2])
            if parts[0] == "add":
                path = persist_permission_rule(app.cwd, scope=parts[1], action=action, rule=parts[3])
                message = f"Added {action.value} rule in {path}"
            else:
                removed = remove_permission_rule(app.cwd, scope=parts[1], action=action, rule=parts[3])
                message = "Removed permission rule" if removed else "Permission rule was not found"
            app.runtime.reload_configuration()
            await app._add_system(message)
        except (ValueError, OSError) as exc:
            await app._add_system(f"Permission update failed: {_safe_error(exc)}")
        return
    if rest:
        await cmd_mode(app, rest)
        return
    context = app.runtime.run_config.permission_context
    rules = getattr(context, "rules", None)
    detail = (
        "no persisted rules"
        if rules is None
        else f"{len(rules.allow)} allow, {len(rules.ask)} ask, {len(rules.deny)} deny"
    )
    sources = ", ".join(getattr(context, "settings_sources", ()) or ()) or "defaults"
    trusted = bool(getattr(context, "project_trusted", False))
    digest = str(getattr(context, "project_settings_digest", ""))[:16]
    ignored = list(getattr(context, "ignored_untrusted_fields", ()) or ())
    sandbox_status = str(getattr(context, "sandbox_backend_status", "unknown") or "unknown")
    app._open_command_panel(
        "Permissions",
        [
            CommandPanelItem(mode.value, value=mode.value, detail="current" if mode == app.permission_mode else "")
            for mode in (PermissionMode.DEFAULT, PermissionMode.ACCEPT_EDITS, PermissionMode.PLAN, PermissionMode.AUTO)
        ]
        + [
            CommandPanelItem("Rules", detail=detail, disabled=True),
            CommandPanelItem("Effective sources", detail=sources, disabled=True),
            CommandPanelItem(
                "Project trust", detail=(f"trusted ({digest})" if trusted else f"restricted ({digest})"), disabled=True
            ),
            CommandPanelItem(
                "Ignored workspace fields", detail=", ".join(ignored) if ignored else "none", disabled=True
            ),
            CommandPanelItem("Shell sandbox", detail=sandbox_status, disabled=True),
        ],
        partial(cmd_mode, app),
    )


async def cmd_skills(app: AgentLabApp, rest: str) -> None:
    if rest == "reload":
        reload_skills(app)
        await app._add_system(
            f"Skills reloaded: {len(app.skills.skills)} available, {len(app.skills.diagnostics)} diagnostics"
        )
        return
    items = [
        CommandPanelItem(
            f"/{skill.name}", value=skill.name, detail=f"{skill.source.value}: {skill.frontmatter.description}"
        )
        for skill in app.skills.skills.values()
    ]
    items.extend(
        CommandPanelItem("Invalid skill", detail=f"{item.path.name}: {item.message}", disabled=True)
        for item in app.skills.diagnostics
    )
    app._open_command_panel("Skills", items or [CommandPanelItem("No user-invocable skills", disabled=True)])


async def cmd_compact(app: AgentLabApp, rest: str) -> None:
    if rest == "list":
        records = app.store.list_compactions()
        micro = app.store.list_microcompactions()
        lines = [
            f"- {item.compaction_id} {item.strategy} {item.before_tokens}->{item.after_tokens}" for item in records
        ]
        lines.extend(
            f"- {item.get('compaction_id', 'microcompact')} legacy microcompact (audit) freed={item.get('tokens_freed', 0)}"
            for item in micro
        )
        await app._add_system("Compactions:\n" + "\n".join(lines))
        return
    if rest.startswith("show"):
        target = rest.partition(" ")[2] or "latest"
        record = app.store.latest_compaction() if target == "latest" else app.store.get_compaction(target)
        if record is None:
            await app._add_system("Compaction: none")
            return
        warnings = ", ".join(record.restore_warnings or record.quality_warnings) or "none"
        await app._add_system(
            "\n".join(
                [
                    f"Compaction {record.compaction_id} ({record.strategy})",
                    f"initiation={record.initiation} cause={record.cause} direction={record.direction} phase={record.phase}",
                    f"tokens={record.before_tokens:,}->{record.after_tokens:,} freed={record.tokens_freed:,} summary={record.summary_tokens:,}",
                    f"messages={record.messages_summarized} source={len(record.source_message_ids)} prefix={len(record.preserved_prefix_message_ids)} suffix={len(record.preserved_suffix_message_ids)}",
                    f"projection={record.active_projection}",
                    f"summary_message_id={record.summary_message_id}",
                    f"restore_warning={warnings}",
                    "",
                    record.summary_markdown or record.summary,
                ]
            )
        )
        return
    await app._launch_compaction(rest)


def reload_skills(app: AgentLabApp) -> None:
    app.commands.unregister_source(CommandSource.USER_SKILL)
    app.commands.unregister_source(CommandSource.PROJECT_SKILL)
    builtin_names = {item.name for item in app.commands.all()}
    app.skills = SkillCatalog.load(app.cwd, builtin_names=builtin_names)
    for skill in app.skills.skills.values():

        async def run(arguments: str, loaded: LoadedSkill = skill) -> None:
            await cmd_skill(app, loaded, arguments)

        try:
            app.commands.register_spec(skill_command(skill).model_copy(update={"handler": run}))
        except ValueError as exc:
            app.skills.diagnostics.append(SkillDiagnostic(skill.path, str(exc)))
