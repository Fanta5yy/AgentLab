"""Provider selection, display preferences and diagnostics."""

from __future__ import annotations

from typing import TYPE_CHECKING

from agentlab.providers.catalog import resolve_model
from agentlab.providers.connections import CUSTOM_PROVIDER_ID
from agentlab.shell import analysis
from agentlab.shell.config import shell_config_from_run_config
from agentlab.shell.sandbox import shell_sandbox_backend
from agentlab.tui.adapters import Region
from agentlab.tui.config import configured_editor, parse_theme_name
from agentlab.tui.overlays import CommandPanelItem, OverlayRoute
from agentlab.tui.palette import THEME_DETAILS
from agentlab.tui.state import ThemeName, VimMode
from agentlab.tui.widgets.composer import PromptEditor

if TYPE_CHECKING:
    from agentlab.tui.app import AgentLabApp


async def cmd_model(app: AgentLabApp, rest: str) -> None:
    command = rest.strip()
    if command == "refresh":
        _, notice = await app.runtime.refresh_models()
        await app._add_system(notice or "Model catalog refreshed")
        return
    if command:
        try:
            app.runtime.set_model(command)
        except (ValueError, RuntimeError) as exc:
            await app._add_system(str(exc))
            return
        app.state.footer.model = app.runtime.model
        await app._add_system(f"model {app.runtime.model}")
        if app.runtime.credential_source == "missing":
            if app.runtime.model_selection.provider_id == CUSTOM_PROVIDER_ID:
                app._open_text_input(
                    "Configure custom connection API key",
                    "API key",
                    provider_id=CUSTOM_PROVIDER_ID,
                    field="custom_profile_key",
                    custom_profile_id=app.runtime.model_selection.custom_profile_id or "",
                )
            else:
                app._open_secret(app.runtime.model_selection.provider_id)
        return
    app._open_model_picker()


async def cmd_providers(app: AgentLabApp, _: str) -> None:
    app._open_providers()


async def cmd_effort(app: AgentLabApp, rest: str) -> None:
    value = rest.strip().lower()
    if value == "auto":
        value = ""
    if value:
        try:
            selection = app.runtime.set_effort(value)
        except (ValueError, RuntimeError) as exc:
            await app._add_system(str(exc))
            return
        await app._add_system(f"effort {selection.effort or 'auto'}")
        return
    spec = resolve_model(
        app.runtime.model,
        app.runtime.model_selection.provider_id,
        custom_profile_id=app.runtime.model_selection.custom_profile_id,
    )
    app._open_command_panel(
        f"Effort · {spec.label}",
        [
            CommandPanelItem(
                option.label, value=option.id, detail=f"{option.detail} · effective: {option.effective_label}"
            )
            for option in spec.effort_options
        ],
        app._select_effort,
    )


async def cmd_vim(app: AgentLabApp, rest: str) -> None:
    value = rest.strip().casefold()
    if value not in {"", "on", "off"}:
        await app._add_system("usage: /vim [on|off]")
        return
    composer = app.state.composer
    if not value:
        await app._add_system(f"vim {'on' if composer.vim_enabled else 'off'}")
        return
    composer.vim_enabled = value == "on"
    composer.vim_mode = VimMode.NORMAL if composer.vim_enabled else VimMode.INSERT
    app.tui_config.vim_mode = composer.vim_enabled
    try:
        app.tui_config.save()
    except OSError:
        pass
    editor = app.query_one(PromptEditor)
    editor.set_class(composer.vim_enabled, "vim-enabled")
    editor.set_class(composer.vim_mode == VimMode.NORMAL, "vim-normal")
    app.state.footer.notice = f"Vim mode {'enabled' if composer.vim_enabled else 'disabled'}"
    await app._refresh_regions(Region.COMPOSER | Region.FOOTER)


async def cmd_doctor(app: AgentLabApp, _: str) -> None:
    key = app.runtime.credential_source
    parser = analysis.shell_parser_diagnostic()
    shell = shell_config_from_run_config(app.runtime.run_config)
    sandbox = shell_sandbox_backend(shell).status()
    permission_context = app.runtime.run_config.permission_context
    ignored_settings = list(getattr(permission_context, "ignored_untrusted_fields", ()) or ())
    violations = [violation for job in app.store.shell_jobs.list() for violation in job.sandbox_violations]
    parser_status = (
        f"ready ({parser.backend})"
        if parser.available
        else f"unavailable ({parser.error_code or 'tree_sitter_failure'}); run uv sync"
    )
    await app._add_system(
        f"Doctor:\n- workspace: {app.cwd}\n- provider: {app.runtime.model_selection.provider_id}\n- model: {app.runtime.model}\n- effort: {app.runtime.effort}\n- API key source: {key}\n"
        f"- shell AST parser: {parser_status}\n- session schema: {app.store.schema_version}\n"
        f"- sandbox: {sandbox.backend} {'available' if sandbox.available else 'unavailable'} ({sandbox.reason})\n"
        f"- sandbox profile: {sandbox.profile_compilation}; capabilities: {', '.join(sandbox.capabilities) or 'none'}\n"
        f"- shell environment: {shell.environment}; fallback: {'on' if shell.allow_unsandboxed_fallback else 'off'}; interactive stall: {shell.interactive_stall_ms}ms; trusted bootstrap: {'on' if getattr(shell, 'trusted_bootstrap', False) else 'off'}\n"
        f"- sandbox network: ports {', '.join(str(port) for port in getattr(shell.network, 'allowed_ports', (80, 443)))}; "
        f"domains {len(shell.network.allowed_domains)} allow / {len(shell.network.denied_domains)} deny\n"
        f"- ignored untrusted sandbox settings: {', '.join(ignored_settings) or 'none'}\n"
        f"- sandbox violations in session: {len(violations)}\n"
        f"- MCP: {len(app.runtime.mcp_manager.server_statuses())} servers\n"
        f"- TUI keybindings: {', '.join(app.tui_config.diagnostics) or 'valid'}"
    )


async def cmd_theme(app: AgentLabApp, rest: str) -> None:
    if not rest:
        app._open_inline_overlay(
            OverlayRoute(
                "theme",
                "Theme",
                items=[
                    CommandPanelItem(
                        ("* " if name == app.tui_config.theme else "  ") + THEME_DETAILS[name][0],
                        value=name.value,
                        detail=THEME_DETAILS[name][1],
                    )
                    for name in ThemeName
                ],
                data={
                    "original_theme": app.tui_config.theme,
                    "original_syntax_highlighting": app.state.theme.syntax_highlighting,
                },
                selected=list(ThemeName).index(app.tui_config.theme),
            )
        )
        return
    configured = parse_theme_name(rest)
    if configured is None:
        await app._add_system("usage: /theme absolutely|gippity|sesame|dracula|moonlit")
        return
    await app._apply_theme(configured, persist=True)


async def cmd_editor(app: AgentLabApp, rest: str) -> None:
    if not rest:
        await app._add_system(f"editor {configured_editor(app.tui_config) or 'not configured'}")
        return
    app.tui_config.editor = "" if rest in {"clear", "default"} else rest
    app.tui_config.save()
    await app._add_system(f"editor {configured_editor(app.tui_config) or 'environment default'}")


async def cmd_config_syntax(app: AgentLabApp, value: str) -> None:
    enabled = value.casefold().strip()
    if enabled not in {"on", "off"}:
        await app._add_system("usage: /config syntax on|off")
        return
    app.tui_config.syntax_highlighting = enabled == "on"
    app.tui_config.save()
    app.state.theme.syntax_highlighting = app.tui_config.syntax_highlighting
    for entry in app.state.transcript.entries.values():
        entry.touch()
    app.state.footer.notice = f"Syntax highlighting {enabled}"
    await app._refresh_regions(Region.TRANSCRIPT | Region.FOOTER)


async def cmd_config(app: AgentLabApp, rest: str) -> None:
    if not rest:
        app._open_command_panel(
            "Configuration",
            [
                CommandPanelItem("Theme", value="theme", detail=THEME_DETAILS[app.tui_config.theme][0]),
                CommandPanelItem(
                    "External editor", value="editor", detail=configured_editor(app.tui_config) or "environment default"
                ),
                CommandPanelItem(
                    "Syntax highlighting", value="syntax", detail="on" if app.tui_config.syntax_highlighting else "off"
                ),
            ],
            app._select_config,
        )
        return
    key, _, value = rest.partition(" ")
    if key == "theme":
        await cmd_theme(app, value)
    elif key == "editor":
        await cmd_editor(app, value)
    elif key == "syntax":
        await cmd_config_syntax(app, value)
    else:
        await app._add_system("usage: /config theme VALUE | /config editor COMMAND | /config syntax on|off")
