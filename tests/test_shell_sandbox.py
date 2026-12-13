from __future__ import annotations

from pathlib import Path

from agentlab.security.models import PermissionMode
from agentlab.shell.config import ShellConfig
from agentlab.shell.policy import shell_policy_for_command
from agentlab.shell.sandbox import EffectiveSandboxPolicy, compile_seatbelt_profile, detect_sandbox_violations


def _policy(workspace: Path) -> EffectiveSandboxPolicy:
    config = ShellConfig()
    report = shell_policy_for_command("mkdir -p generated/assets", mode=PermissionMode.AUTO, cwd=workspace, config=config)
    return EffectiveSandboxPolicy(
        workspace=workspace,
        cwd=workspace,
        runtime_dir=Path("/tmp/agentlab-runtime"),
        config=config,
        report=report,
    )


def test_profile_grants_metadata_for_every_workspace_ancestor_but_never_write_access() -> None:
    workspace = Path("/Users/example/Projects/agentlab-workspace")
    profile = compile_seatbelt_profile(_policy(workspace))

    for ancestor in (Path("/Users"), Path("/Users/example"), Path("/Users/example/Projects"), workspace):
        assert f'(allow file-read-metadata (literal "{ancestor}"))' in profile
    assert f'  (subpath "{workspace}")' in profile
    assert '(allow file-write* (literal "/Users"))' not in profile
    assert '(allow file-write* (subpath "/Users"))' not in profile


def test_profile_sensitive_denies_override_workspace_write_root(tmp_path: Path) -> None:
    profile = compile_seatbelt_profile(_policy(tmp_path))

    # Control paths are denied for both read and write; .env / key material are
    # no longer read-denied (network egress is gated).
    assert "(deny file-read*" in profile
    assert "(deny file-write*" in profile
    assert ".agentlab" in profile
    assert ".env" not in profile


def test_profile_allows_loopback_servers_without_public_bind_or_egress(tmp_path: Path) -> None:
    profile = compile_seatbelt_profile(_policy(tmp_path))
    assert '(allow network-bind)' in profile
    assert '(allow network-inbound (local ip "localhost:*"))' in profile
    assert '(allow network-outbound' not in profile
    assert '0.0.0.0' not in profile


def test_loopback_client_grant_opens_only_the_reviewed_port(tmp_path: Path) -> None:
    from dataclasses import replace

    policy = _policy(tmp_path)
    policy = replace(policy, report=replace(policy.report, approved_local_ports=(18081,)))
    profile = compile_seatbelt_profile(policy)
    assert '(allow network-outbound (remote ip "localhost:18081"))' in profile
    assert '(allow network-outbound (remote ip "localhost:*"))' not in profile
    assert '(allow network-outbound (remote ip "localhost:18082"))' not in profile


def test_sandbox_violation_detection_reports_masked_filesystem_failure_and_blocked_host() -> None:
    violations = detect_sandbox_violations(
        sandboxed=True,
        stderr="mkdir: /Users: Operation not permitted\ncomplete\n",
        blocked_hosts=("private.example",),
    )

    assert [(item.kind, item.evidence) for item in violations] == [
        ("network", "private.example"),
        ("filesystem", "mkdir: /Users: Operation not permitted"),
    ]


def test_sandbox_violation_detection_ignores_nonfatal_apple_git_cache_noise() -> None:
    assert detect_sandbox_violations(
        sandboxed=True,
        stderr="git: error: couldn't create cache file '/var/folders/a/T/xcrun_db-abc' (errno=Operation not permitted)",
    ) == ()
