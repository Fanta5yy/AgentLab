from __future__ import annotations

import json
from pathlib import Path

import pytest

from agentlab.core.models import AgentRunConfig
from agentlab.runtime import AgentLabRuntime
from agentlab.security.models import PermissionAction, PermissionContext, PermissionDecision, PermissionMode
from agentlab.security.permissions import decide_tool_permission, decide_tool_permission_outcome
from agentlab.security.rules import PermissionRuleAction
from agentlab.security.settings import (
    load_permission_settings,
    persist_permission_rule,
    persist_web_fetch_allowed_domain,
    project_settings_are_trusted,
    remove_permission_rule,
    trust_project_settings,
)
from agentlab.shell.config import SandboxNetworkConfig, ShellConfig, validate_shell_config
from agentlab.tools import create_default_registry
from agentlab.tools.base import ToolExecutionContext, ToolStatus


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_settings_are_agentlab_owned_and_preserve_rule_sources(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _write_json(home / ".claude" / "settings.json", {"permissions": {"deny": ["Edit(*)"]}})
    _write_json(
        home / ".agentlab" / "settings.json",
        {"permissions": {"allow": ["Read(src/**)"], "defaultMode": "acceptEdits"}},
    )
    _write_json(
        tmp_path / ".agentlab" / "settings.local.json",
        {"permissions": {"ask": ["Bash(npm *)"]}},
    )

    loaded = load_permission_settings(tmp_path, home=home)

    assert loaded.default_mode == PermissionMode.ACCEPT_EDITS
    assert [rule.source for rule in loaded.rules.allow] == ["user"]
    assert [rule.source for rule in loaded.rules.ask] == ["local"]
    assert not loaded.rules.deny


def test_managed_only_rules_exclude_other_sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    managed = tmp_path / "managed.json"
    monkeypatch.setenv("AGENTLAB_MANAGED_SETTINGS", str(managed))
    _write_json(home / ".agentlab" / "settings.json", {"permissions": {"allow": ["Edit(*)"]}})
    _write_json(
        managed,
        {"allowManagedPermissionRulesOnly": True, "permissions": {"deny": ["Edit(.env)"]}},
    )

    loaded = load_permission_settings(tmp_path, home=home)

    assert not loaded.rules.allow
    assert loaded.rules.deny[0].managed is True


def test_persist_permission_rule_only_writes_agentlab_scope(tmp_path: Path) -> None:
    home = tmp_path / "home"
    path = persist_permission_rule(tmp_path, scope="project", action=PermissionRuleAction.ALLOW, rule="Edit(src/**)", home=home)

    assert path == tmp_path / ".agentlab" / "settings.json"
    assert json.loads(path.read_text(encoding="utf-8"))["permissions"]["allow"] == ["Edit(src/**)"]
    assert not (tmp_path / ".claude" / "settings.json").exists()


def test_remove_permission_rule_only_removes_exact_rule(tmp_path: Path) -> None:
    home = tmp_path / "home"
    persist_permission_rule(tmp_path, scope="local", action=PermissionRuleAction.ALLOW, rule="Read(src/**)", home=home)
    persist_permission_rule(tmp_path, scope="local", action=PermissionRuleAction.ALLOW, rule="Read(tests/**)", home=home)

    assert remove_permission_rule(tmp_path, scope="local", action=PermissionRuleAction.ALLOW, rule="Read(src/**)", home=home)
    data = json.loads((tmp_path / ".agentlab" / "settings.local.json").read_text(encoding="utf-8"))
    assert data["permissions"]["allow"] == ["Read(tests/**)"]


def test_web_fetch_settings_widen_only_from_user_or_managed_and_never_shell(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    managed = tmp_path / "managed.json"
    monkeypatch.setenv("AGENTLAB_MANAGED_SETTINGS", str(managed))
    _write_json(home / ".agentlab" / "settings.json", {"web": {"fetch": {"allowedDomains": ["user.example"], "deniedDomains": ["user-deny.example"]}}})
    _write_json(managed, {"web": {"fetch": {"allowedDomains": ["managed.example"]}}})
    _write_json(
        tmp_path / ".agentlab" / "settings.json",
        {"web": {"fetch": {"allowedDomains": ["project-open.example"], "deniedDomains": ["project-deny.example"]}}},
    )
    trust_project_settings(tmp_path, home=home)

    loaded = load_permission_settings(tmp_path, home=home)

    assert loaded.web_fetch_allowed_domains == ("managed.example",)
    assert loaded.web_fetch_denied_domains == ("user-deny.example", "project-deny.example")
    assert loaded.shell_config.network.allowed_domains == ()
    assert any("web.fetch.allowedDomains" in diagnostic for diagnostic in loaded.diagnostics)


def test_persist_web_fetch_allow_does_not_write_sandbox_network(tmp_path: Path) -> None:
    home = tmp_path / "home"
    path = persist_web_fetch_allowed_domain(tmp_path, "HTTPS://Docs.Example.com/path", home=home)

    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["web"]["fetch"]["allowedDomains"] == ["docs.example.com"]
    assert "sandbox" not in data


def test_untrusted_workspace_settings_only_tighten_and_digest_trust_expires(tmp_path: Path) -> None:
    home = tmp_path / "home"
    extra = tmp_path.parent / "outside"
    _write_json(
        tmp_path / ".agentlab" / "settings.json",
        {
            "allowManagedPermissionRulesOnly": True,
            "permissions": {
                "allow": ["Bash(*)", "mcp__example__write"],
                "ask": ["Bash(npm *)"],
                "deny": ["Edit(.env*)"],
                "defaultMode": "auto",
                "additionalDirectories": [str(extra)],
                "autoReview": {"model": "untrusted-model"},
                "disableAutoMode": "disable",
            },
            "sandbox": {
                "backend": "seatbelt",
                "autoAllowBashIfSandboxed": True,
                "network": {
                    "allowedDomains": ["example.com"],
                    "deniedDomains": ["blocked.example"],
                },
            },
        },
    )
    _write_json(
        tmp_path / ".agentlab" / "settings.local.json",
        {
            "permissions": {"defaultMode": "plan"},
            "sandbox": {"network": {"deniedDomains": ["local-blocked.example"]}},
        },
    )

    restricted = load_permission_settings(tmp_path, home=home)

    assert restricted.project_trusted is False
    assert not restricted.rules.allow
    assert [rule.raw for rule in restricted.rules.ask] == ["Bash(npm *)"]
    assert [rule.raw for rule in restricted.rules.deny] == ["Edit(.env*)"]
    assert restricted.default_mode == PermissionMode.PLAN
    assert restricted.disable_auto_mode is True
    assert not restricted.additional_directories
    assert restricted.shell_config.network.allowed_domains == ()
    assert restricted.shell_config.network.denied_domains == ("local-blocked.example",)
    assert "project.permissions.allow" in restricted.ignored_untrusted_fields
    assert "project.permissions.additionalDirectories" in restricted.ignored_untrusted_fields
    assert "project.sandbox.network.allowedDomains" in restricted.ignored_untrusted_fields

    state = trust_project_settings(tmp_path, home=home)
    trusted = load_permission_settings(tmp_path, home=home)
    assert state.settings_digest == trusted.project_settings_digest
    assert trusted.project_trusted is True
    assert [rule.raw for rule in trusted.rules.allow] == ["Bash(*)", "mcp__example__write"]
    assert trusted.additional_directories == (extra.resolve(),)
    assert trusted.shell_config.network.allowed_domains == ("example.com",)
    assert trusted.shell_config.network.denied_domains == ("local-blocked.example",)

    settings = tmp_path / ".agentlab" / "settings.json"
    settings.write_text(settings.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert project_settings_are_trusted(tmp_path, home=home) is False
    assert load_permission_settings(tmp_path, home=home).project_trusted is False


def test_network_port_extensions_and_trusted_bootstrap_require_user_or_managed_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    managed = tmp_path / "managed.json"
    monkeypatch.setenv("AGENTLAB_MANAGED_SETTINGS", str(managed))
    _write_json(
        home / ".agentlab" / "settings.json",
        {
            "sandbox": {"network": {"allowedPorts": [8443]}},
            "shell": {"trustedBootstrap": True},
        },
    )
    _write_json(
        tmp_path / ".agentlab" / "settings.json",
        {
            "sandbox": {"network": {"allowedPorts": [8080]}},
            "shell": {"trustedBootstrap": False},
        },
    )
    _write_json(managed, {"sandbox": {"network": {"allowedPorts": [9443]}}})
    trust_project_settings(tmp_path, home=home)

    loaded = load_permission_settings(tmp_path, home=home)

    assert loaded.project_trusted is True
    assert loaded.shell_config.network.allowed_ports == (80, 443, 8443, 9443)
    assert loaded.shell_config.trusted_bootstrap is True
    assert any("sandbox.network.allowedPorts" in diagnostic for diagnostic in loaded.diagnostics)
    assert any("shell.trustedBootstrap" in diagnostic for diagnostic in loaded.diagnostics)


def test_trusted_workspace_settings_cannot_enable_trusted_bootstrap(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _write_json(tmp_path / ".agentlab" / "settings.json", {"shell": {"trustedBootstrap": True}})
    trust_project_settings(tmp_path, home=home)

    loaded = load_permission_settings(tmp_path, home=home)

    assert loaded.project_trusted is True
    assert loaded.shell_config.trusted_bootstrap is False
    assert any("shell.trustedBootstrap" in diagnostic for diagnostic in loaded.diagnostics)


def test_invalid_network_allowed_ports_are_ignored_and_config_validation_rejects_invalid_values(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _write_json(home / ".agentlab" / "settings.json", {"sandbox": {"network": {"allowedPorts": [80, 0, 80]}}})

    loaded = load_permission_settings(tmp_path, home=home)

    assert loaded.shell_config.network.allowed_ports == (80, 443)
    assert any("allowedPorts must contain ports between 1 and 65535" in diagnostic for diagnostic in loaded.diagnostics)
    with pytest.raises(ValueError, match="duplicate ports"):
        validate_shell_config(ShellConfig(network=SandboxNetworkConfig(allowed_ports=(80, 80))))
    with pytest.raises(ValueError, match="trustedBootstrap"):
        validate_shell_config(ShellConfig(trusted_bootstrap="true"))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="interactiveStallMs"):
        validate_shell_config(ShellConfig(interactive_stall_ms=10))


def test_shell_fallback_and_stall_settings_follow_trust_rules(tmp_path: Path) -> None:
    home = tmp_path / "home"
    _write_json(
        home / ".agentlab" / "settings.json",
        {"sandbox": {"allowUnsandboxedFallback": False}, "shell": {"interactiveStallMs": 12_000}},
    )
    _write_json(
        tmp_path / ".agentlab" / "settings.json",
        {"sandbox": {"allowUnsandboxedFallback": True}},
    )

    loaded = load_permission_settings(tmp_path, home=home)

    assert loaded.shell_config.allow_unsandboxed_fallback is False
    assert loaded.shell_config.interactive_stall_ms == 12_000
    assert "project.sandbox.allowUnsandboxedFallback" in loaded.ignored_untrusted_fields


def test_project_trust_expires_when_git_identity_changes(tmp_path: Path) -> None:
    import subprocess

    home = tmp_path / "home"
    _write_json(tmp_path / ".agentlab" / "settings.json", {"permissions": {"allow": ["Read(src/**)"]}})
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    subprocess.run(["git", "remote", "add", "origin", "https://example.test/one.git"], cwd=tmp_path, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    trust_project_settings(tmp_path, home=home)
    assert project_settings_are_trusted(tmp_path, home=home)

    subprocess.run(["git", "remote", "set-url", "origin", "https://example.test/two.git"], cwd=tmp_path, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    assert project_settings_are_trusted(tmp_path, home=home) is False


def test_dangerous_bypass_is_a_modifier_and_keeps_protected_paths_blocked(tmp_path: Path) -> None:
    (tmp_path / ".agentlab").mkdir()
    unauthorized = AgentRunConfig(
        permission_context=PermissionContext(mode=PermissionMode.DEFAULT),
    )
    # default 模式对齐 Codex workspace-write：非破坏性 workspace 写直接放行。
    allowed = decide_tool_permission_outcome(
        mode=PermissionMode.DEFAULT,
        tool_name="write_file",
        arguments={"file_path": "normal.py", "content": "x"},
        cwd=tmp_path,
        run_config=unauthorized,
    )
    assert allowed.action == PermissionAction.ALLOW

    authorized = AgentRunConfig(
        permission_context=PermissionContext(mode=PermissionMode.DEFAULT, dangerous_bypass=True),
    )
    assert (
        decide_tool_permission(
            mode=PermissionMode.DEFAULT,
            tool_name="write_file",
            arguments={"file_path": "normal.py", "content": "x"},
            cwd=tmp_path,
            run_config=authorized,
        )
        == PermissionDecision.ALLOW
    )
    # Control paths stay protected even under dangerous bypass: the review is
    # suppressed to blocked_by_mode because bypass forces approval_policy=never.
    protected = decide_tool_permission_outcome(
        mode=PermissionMode.DEFAULT,
        tool_name="write_file",
        arguments={"file_path": ".agentlab/settings.json", "content": "{}"},
        cwd=tmp_path,
        run_config=authorized,
    )
    assert protected.action == PermissionAction.BLOCKED_BY_MODE


@pytest.mark.asyncio
async def test_read_file_allows_ordinary_workspace_external_sources(tmp_path: Path) -> None:
    extra = tmp_path.parent / "shared-docs"
    extra.mkdir(exist_ok=True)
    source = extra / "notes.txt"
    source.write_text("shared", encoding="utf-8")
    config = AgentRunConfig(
        permission_context=PermissionContext(
            additional_read_directories=(extra,),
        )
    )
    registry = create_default_registry(tmp_path)

    result = await registry.run_validated(
        "read_file",
        {"file_path": str(source)},
        ToolExecutionContext(run_config=config, permission_mode=PermissionMode.DEFAULT),
    )

    assert result.status == ToolStatus.OK
    assert result.content.endswith("shared")
    assert result.metadata["path"] == str(source)


def test_disable_auto_mode_falls_back_and_skips_mode_cycle(tmp_path: Path) -> None:
    _write_json(tmp_path / ".agentlab" / "settings.json", {"permissions": {"disableAutoMode": "disable"}})

    runtime = AgentLabRuntime(cwd=tmp_path)

    assert runtime.permission_mode == PermissionMode.DEFAULT
    assert runtime.cycle_permission_mode() == PermissionMode.ACCEPT_EDITS
    assert runtime.cycle_permission_mode() == PermissionMode.PLAN
    assert runtime.cycle_permission_mode() == PermissionMode.DEFAULT


def test_dangerous_session_keeps_bypass_out_of_the_shift_tab_cycle(tmp_path: Path) -> None:
    runtime = AgentLabRuntime(cwd=tmp_path, permission_mode=PermissionMode.DEFAULT, dangerously_skip_permissions=True)

    assert runtime.cycle_permission_mode() == PermissionMode.ACCEPT_EDITS
    assert runtime.cycle_permission_mode() == PermissionMode.PLAN
    assert runtime.cycle_permission_mode() == PermissionMode.AUTO
    assert runtime.cycle_permission_mode() == PermissionMode.DEFAULT
