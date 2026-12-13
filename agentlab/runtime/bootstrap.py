"""解析项目设置，构造运行配置。"""

from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

from agentlab.core.models import AgentRunConfig
from agentlab.security.models import PermissionContext, PermissionMode
from agentlab.security.settings import load_permission_settings
from agentlab.session.models import SessionEvent, restored_shell_domains
from agentlab.shell.config import ShellSandboxBackend, apply_shell_config_overrides, validate_shell_config
from agentlab.shell.sandbox import SeatbeltBackend
from agentlab.web.config import load_web_config
from agentlab.web.trust import WebReadGrantStore


def load_run_config(
    cwd: Path,
    permission_mode: PermissionMode,
    sandbox_backend: ShellSandboxBackend | None,
) -> AgentRunConfig:
    loaded = load_permission_settings(cwd)
    shell = apply_shell_config_overrides(
        loaded.shell_config,
        sandbox_backend=sandbox_backend,
    )
    validate_shell_config(shell, permission_mode)
    teams_enabled = teams_feature_flag_enabled(cwd)
    return AgentRunConfig(
        shell_config=shell,
        permission_rules=loaded.rules,
        permission_context=PermissionContext(
            mode=loaded.default_mode or permission_mode,
            rules=loaded.rules,
            additional_read_directories=loaded.additional_directories,
            settings_sources=tuple(item.scope for item in loaded.sources),
            diagnostics=loaded.diagnostics,
            disable_dangerous_bypass=loaded.disable_dangerous_bypass,
            disable_auto_mode=loaded.disable_auto_mode,
            approval_policy=loaded.approval_policy,
            auto_review_model=loaded.auto_review_model,
            project_trusted=loaded.project_trusted,
            project_settings_digest=loaded.project_settings_digest,
            project_identity=loaded.project_identity,
            ignored_untrusted_fields=loaded.ignored_untrusted_fields,
            sandbox_backend_status=("available" if SeatbeltBackend().status().available else "unavailable"),
        ),
        auto_review_model=loaded.auto_review_model,
        web_config=load_web_config(cwd),
        teams_enabled=teams_enabled,
        web_fetch_allowed_domains=loaded.web_fetch_allowed_domains,
        web_fetch_denied_domains=loaded.web_fetch_denied_domains,
    )


def teams_feature_flag_enabled(cwd: Path) -> bool:
    """Resolve the explicit Teams opt-in from env and settings."""

    enabled = os.getenv("AGENTLAB_ENABLE_TEAMS", "").strip().lower() in {"1", "true", "yes", "on"}
    # Match settings precedence: user defaults first, then project-local
    # settings win when both explicitly specify a value.
    for settings_path in (Path.home() / ".agentlab" / "settings.json", cwd / ".agentlab" / "settings.json"):
        try:
            raw_settings = json.loads(settings_path.read_text(encoding="utf-8"))
            teams_value = raw_settings.get("enableTeams")
            if teams_value is None and isinstance(raw_settings.get("teams"), dict):
                teams_value = raw_settings["teams"].get("enabled")
            if isinstance(teams_value, bool):
                enabled = teams_value
        except (OSError, ValueError, TypeError):
            continue
    return enabled


def config_for_session(config: AgentRunConfig, events: list[SessionEvent]) -> AgentRunConfig:
    """Share workspace settings, rebuild grants only from the target session."""
    context = config.permission_context
    if isinstance(context, PermissionContext):
        context = replace(context, external_write_grants=())
    return replace(
        config,
        permission_context=context,
        plan_write_path="",
        shell_session_allowed_domains=restored_shell_domains(events),
        shell_call_allowed_domains={},
        shell_session_allowed_local_ports=set(),
        shell_call_allowed_local_ports={},
        web_fetch_session_allowed_domains=set(),
        web_fetch_call_allowed_domains={},
        web_read_grants=WebReadGrantStore(),
    )
