from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from agentlab.core.models import AgentRunConfig
from agentlab.security.models import PermissionAction, PermissionContext, PermissionMode
from agentlab.security.permissions import decide_tool_permission_outcome, shell_policy_report
from agentlab.session.session import SessionRuntime
from agentlab.shell.config import SandboxNetworkConfig, ShellConfig
from agentlab.shell.policy import ShellAuthorization, ShellExecutionRoute
from agentlab.shell.runner import ShellExecutionOrigin, ShellRunner, ShellRunRequest
from agentlab.shell.sandbox import SandboxStatus, SeatbeltBackend
from agentlab.tools import create_default_registry
from agentlab.tools.base import ToolExecutionContext, ToolStatus

pytestmark = pytest.mark.skipif(sys.platform != "darwin" or shutil.which("sandbox-exec") is None, reason="macOS Seatbelt sandbox required")


def _session(tmp_path: Path) -> SessionRuntime:
    return SessionRuntime(tmp_path, storage_home=tmp_path.parent / f"{tmp_path.name}-storage")


def _context(session: SessionRuntime, config: AgentRunConfig) -> ToolExecutionContext:
    return ToolExecutionContext(
        session=session,
        artifact_session=session,
        run_config=config,
        permission_mode=PermissionMode.AUTO,
        output_limit=4_000,
    )


@pytest.mark.asyncio
async def test_seatbelt_allows_workspace_write_and_records_transaction(tmp_path: Path) -> None:
    session = _session(tmp_path)
    config = AgentRunConfig(shell_config=ShellConfig())
    result = await create_default_registry(tmp_path).run_validated(
        "Bash",
        {"command": "printf hello > created.txt"},
        _context(session, config),
    )

    assert result.status == ToolStatus.OK
    assert (tmp_path / "created.txt").read_text(encoding="utf-8") == "hello"
    assert result.metadata["sandboxed"] is True
    assert result.metadata["transaction_id"]
    assert result.metadata["rewindable"] is True
    await session.shell_jobs.stop_all()
    session.close()


@pytest.mark.asyncio
async def test_seatbelt_allows_mkdir_p_for_an_absolute_workspace_path(tmp_path: Path) -> None:
    session = _session(tmp_path)
    target = tmp_path / "generated" / "assets"
    result = await create_default_registry(tmp_path).run_validated(
        "Bash",
        {"command": f"mkdir -p {target}"},
        _context(session, AgentRunConfig(shell_config=ShellConfig())),
    )

    assert result.status == ToolStatus.OK, result.content
    assert target.is_dir()
    assert result.metadata["sandbox_violations"] == []
    session.close()


@pytest.mark.asyncio
async def test_seatbelt_violation_is_a_partial_result_when_the_main_command_succeeds(tmp_path: Path) -> None:
    session = _session(tmp_path)
    outside = tmp_path.parent / f"{tmp_path.name}-blocked-root"
    outside.mkdir()
    result = await create_default_registry(tmp_path).run_validated(
        "Bash",
        {"command": f"mkdir -p {outside}/nested; printf complete"},
        _context(session, AgentRunConfig(shell_config=ShellConfig())),
    )

    assert result.status == ToolStatus.OK
    assert result.metadata["return_code"] == 0
    assert result.metadata["shell_outcome"] == "partial"
    assert result.metadata["error_type"] is None
    assert result.metadata["partial_execution"] is True
    assert any(item["kind"] == "filesystem" for item in result.metadata["sandbox_violations"])
    assert not (outside / "nested").exists()
    assert any(entry.type == "sandbox_violation" for entry in session.reader.iter_entries())
    session.close()


@pytest.mark.asyncio
async def test_background_job_persists_sandbox_violation_metadata(tmp_path: Path) -> None:
    session = _session(tmp_path)
    outside = tmp_path.parent / f"{tmp_path.name}-background-blocked-root"
    outside.mkdir()
    started = await create_default_registry(tmp_path).run_validated(
        "Bash",
        {"command": f"mkdir -p {outside}/nested; printf complete", "run_in_background": True},
        _context(session, AgentRunConfig(shell_config=ShellConfig())),
    )

    job_id = started.metadata["background_job_id"]
    record = session.shell_jobs.read(job_id)
    for _ in range(40):
        if record is not None and record.status not in {"queued", "running"}:
            break
        await asyncio.sleep(0.05)
        record = session.shell_jobs.read(job_id)

    assert record is not None
    assert record.partial_execution is True
    assert any(item["kind"] == "filesystem" for item in record.sandbox_violations)
    assert not (outside / "nested").exists()
    assert any(entry.type == "sandbox_violation" and entry.payload.get("job_id") == job_id for entry in session.reader.iter_entries())
    session.close()


@pytest.mark.asyncio
async def test_shell_result_semantics_keep_no_match_out_of_the_error_path(tmp_path: Path) -> None:
    session = _session(tmp_path)
    result = await create_default_registry(tmp_path).run_validated(
        "Bash",
        {"command": "rg token-that-does-not-exist ."},
        _context(session, AgentRunConfig(shell_config=ShellConfig())),
    )

    assert result.status == ToolStatus.OK, f"{result.content}\nmetadata={result.metadata}"
    assert result.metadata["return_code"] == 1
    assert result.metadata["shell_outcome"] == "informational"
    session.close()


@pytest.mark.asyncio
async def test_host_issued_one_shot_retry_can_run_without_seatbelt(tmp_path: Path) -> None:
    session = _session(tmp_path)
    config = AgentRunConfig(shell_config=ShellConfig())
    primary = shell_policy_report(command="printf retry-ok", mode=PermissionMode.AUTO, cwd=tmp_path, run_config=config)
    retry_policy = replace(
        primary,
        sandboxed=False,
        authorization=ShellAuthorization(ShellExecutionRoute.UNSANDBOXED_RETRY, "test-grant"),
    )
    result = await ShellRunner().run(
        ShellRunRequest(
            command="printf retry-ok",
            cwd=tmp_path,
            workspace=tmp_path,
            timeout_ms=5_000,
            policy=retry_policy,
            config=config.shell_config,
            permission_mode=PermissionMode.AUTO,
        ),
        ToolExecutionContext(session=session, artifact_session=session, run_config=config, permission_mode=PermissionMode.AUTO),
    )

    assert result.status == ToolStatus.OK
    assert result.metadata["sandboxed"] is False
    assert "retry-ok" in result.content
    session.close()


@pytest.mark.asyncio
async def test_background_prompt_is_stopped_as_awaiting_input(tmp_path: Path) -> None:
    session = _session(tmp_path)
    config = AgentRunConfig(shell_config=ShellConfig(interactive_stall_ms=1_000))
    started = await create_default_registry(tmp_path).run_validated(
        "Bash",
        {"command": "printf 'Password:'; sleep 3", "run_in_background": True},
        _context(session, config),
    )
    job_id = started.metadata["background_job_id"]
    record = None
    for _ in range(50):
        await asyncio.sleep(0.05)
        record = session.shell_jobs.read(job_id)
        if record is not None and record.status == "awaiting_input":
            break

    assert record is not None
    assert record.status == "awaiting_input"
    assert record.awaiting_input is True
    session.close()


@pytest.mark.asyncio
async def test_seatbelt_allows_env_reads_but_blocks_git_control_writes(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("SECRET=1\n", encoding="utf-8")
    (tmp_path / ".git" / "hooks").mkdir(parents=True)
    session = _session(tmp_path)
    config = AgentRunConfig(shell_config=ShellConfig())
    registry = create_default_registry(tmp_path)

    secret = await registry.run_validated("Bash", {"command": "cat .env"}, _context(session, config))
    hook = await registry.run_validated("Bash", {"command": "touch .git/hooks/pre-commit"}, _context(session, config))

    # .env is readable like any workspace file (network egress gates exfiltration).
    assert secret.status == ToolStatus.OK, secret.content
    assert "SECRET=1" in secret.content
    # Git internal control paths remain hard-denied.
    assert hook.status == ToolStatus.DENIED
    await session.shell_jobs.stop_all()
    session.close()


@pytest.mark.asyncio
async def test_seatbelt_blocks_control_path_reads_writes_but_allows_env_writes(tmp_path: Path) -> None:
    (tmp_path / ".env").write_text("SECRET=1\n", encoding="utf-8")
    agentlab_dir = tmp_path / ".agentlab"
    agentlab_dir.mkdir()
    (agentlab_dir / "legacy.jsonl").write_text("private history\n", encoding="utf-8")
    session = _session(tmp_path)
    config = AgentRunConfig(shell_config=ShellConfig())
    registry = create_default_registry(tmp_path)
    context = _context(session, config)

    listing = await registry.run_validated("Bash", {"command": "ls -la"}, context)
    secret = await registry.run_validated("Bash", {"command": "cat .agentlab/legacy.jsonl"}, context)
    write = await registry.run_validated("Bash", {"command": "printf x > .agentlab/blocked.txt"}, context)
    dynamic_env_write = await registry.run_validated("Bash", {"command": "printf x > .env.generated"}, context)

    assert listing.status == ToolStatus.OK, listing.content
    assert listing.metadata["return_code"] == 0
    assert ".agentlab" in listing.content
    assert ".env" in listing.content
    # AgentLab control data stays hard-denied for both read and write.
    assert secret.status == ToolStatus.DENIED
    assert "private history" not in secret.content
    assert secret.metadata["shell_sensitive_path_reference"] is True
    assert write.status == ToolStatus.DENIED
    assert not (agentlab_dir / "blocked.txt").exists()
    # .env is a normal workspace file now — writable and rewindable.
    assert dynamic_env_write.status == ToolStatus.OK, dynamic_env_write.content
    assert (tmp_path / ".env.generated").exists()
    await session.shell_jobs.stop_all()
    session.close()


@pytest.mark.asyncio
async def test_git_add_and_commit_use_reviewed_git_metadata_profile(tmp_path: Path) -> None:
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "agentlab@example.invalid"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "AgentLab Test"], cwd=tmp_path, check=True)
    (tmp_path / "tracked.txt").write_text("tracked\n", encoding="utf-8")
    session = _session(tmp_path)
    config = AgentRunConfig(shell_config=ShellConfig())
    registry = create_default_registry(tmp_path)
    context = _context(session, config)

    added = await registry.run_validated("Bash", {"command": "git add tracked.txt"}, context)
    committed = await registry.run_validated("Bash", {"command": "git commit -m initial"}, context)

    assert added.status == ToolStatus.OK
    assert committed.status == ToolStatus.OK
    assert added.metadata["rewindable"] is False
    assert committed.metadata["rewindable"] is False
    assert "Git metadata" in " ".join(committed.metadata["external_effects"])
    session.close()


@pytest.mark.asyncio
async def test_seatbelt_allows_ordinary_reads_outside_workspace(tmp_path: Path) -> None:
    outside = tmp_path.parent / f"{tmp_path.name}-outside.txt"
    outside.write_text("outside-secret", encoding="utf-8")
    session = _session(tmp_path)
    config = AgentRunConfig(shell_config=ShellConfig())

    result = await create_default_registry(tmp_path).run_validated(
        "Bash",
        {"command": f"cat {outside}"},
        _context(session, config),
    )

    assert result.status == ToolStatus.OK
    assert "outside-secret" in result.content
    session.close()


@pytest.mark.asyncio
async def test_seatbelt_denies_direct_socket_even_for_an_approved_domain(tmp_path: Path) -> None:
    session = _session(tmp_path)
    config = AgentRunConfig(
        shell_config=ShellConfig(network=SandboxNetworkConfig(allowed_domains=("example.com",)))
    )
    registry = create_default_registry(tmp_path)
    direct = await registry.run_validated(
        "Bash",
        {"command": "python3 -c \"import socket; socket.create_connection(('example.com', 80), timeout=1)\""},
        _context(session, config),
    )

    assert direct.status == ToolStatus.ERROR
    await session.shell_jobs.stop_all()
    session.close()


@pytest.mark.asyncio
async def test_timeout_moves_process_to_background_and_job_read_is_incremental(tmp_path: Path) -> None:
    session = _session(tmp_path)
    config = AgentRunConfig(shell_config=ShellConfig())
    registry = create_default_registry(tmp_path)
    context = _context(session, config)
    result = await registry.run_validated(
        "Bash",
        {"command": "sleep 0.3; printf done", "timeout": 50},
        context,
    )

    assert result.status == ToolStatus.OK
    assert result.metadata["timed_out"] is True
    job_id = result.metadata["background_job_id"]
    await asyncio.sleep(0.5)
    read = await registry.run_validated("ShellJobRead", {"job_id": job_id, "offset": 0}, context)
    assert read.status == ToolStatus.OK
    assert "status=completed" in read.content
    assert "done" in read.content
    assert session.shell_jobs.read(job_id).output_ref
    await session.shell_jobs.stop_all()
    session.close()


@pytest.mark.asyncio
async def test_timeout_can_stop_instead_of_backgrounding(tmp_path: Path) -> None:
    session = _session(tmp_path)
    config = AgentRunConfig(shell_config=ShellConfig(background_on_timeout=False))
    result = await create_default_registry(tmp_path).run_validated(
        "Bash",
        {"command": "sleep 1", "timeout": 25},
        _context(session, config),
    )

    assert result.status == ToolStatus.ERROR
    assert result.metadata["timed_out"] is True
    assert result.metadata["background_job_id"] is None
    assert result.metadata["error_type"] == "timeout"
    session.close()


@pytest.mark.asyncio
async def test_shell_job_stop_terminates_process_group(tmp_path: Path) -> None:
    session = _session(tmp_path)
    config = AgentRunConfig(shell_config=ShellConfig())
    registry = create_default_registry(tmp_path)
    context = _context(session, config)
    started = await registry.run_validated(
        "Bash",
        {"command": "sleep 10", "run_in_background": True},
        context,
    )
    job_id = started.metadata["background_job_id"]
    pid = session.shell_jobs.read(job_id).pid

    stopped = await registry.run_validated("ShellJobStop", {"job_id": job_id}, context)

    assert stopped.status == ToolStatus.OK
    assert session.shell_jobs.read(job_id).status == "stopped"
    with pytest.raises(ProcessLookupError):
        os.killpg(pid, 0)
    session.close()


@pytest.mark.asyncio
async def test_empty_foreground_output_still_has_immutable_artifact(tmp_path: Path) -> None:
    session = _session(tmp_path)
    result = await create_default_registry(tmp_path).run_validated(
        "Bash",
        {"command": "true"},
        _context(session, AgentRunConfig(shell_config=ShellConfig())),
    )

    assert result.status == ToolStatus.OK
    assert result.metadata["output_ref"].startswith("artifacts/")
    digest = result.metadata["output_ref"].split("/", 1)[1]
    assert session.artifacts.read(digest) == b""
    session.close()


@pytest.mark.asyncio
async def test_background_transaction_degrades_when_another_transaction_overlaps(tmp_path: Path) -> None:
    session = _session(tmp_path)
    config = AgentRunConfig(shell_config=ShellConfig())
    registry = create_default_registry(tmp_path)
    context = _context(session, config)
    background = await registry.run_validated(
        "Bash",
        {"command": "sleep 0.2; printf bg > background.txt", "run_in_background": True},
        context,
    )
    await registry.run_validated("Bash", {"command": "printf fg > foreground.txt"}, context)
    job_id = background.metadata["background_job_id"]
    for _ in range(40):
        record = session.shell_jobs.read(job_id)
        if record.status not in {"queued", "running"}:
            break
        await asyncio.sleep(0.025)

    assert record.status == "completed"
    assert record.transaction_state == "non_rewindable_concurrent"
    assert record.rewindable is False
    session.close()


@pytest.mark.asyncio
async def test_legacy_additional_directory_does_not_expand_shell_cwd_or_resume(tmp_path: Path) -> None:
    additional = tmp_path.parent / f"{tmp_path.name}-additional"
    additional.mkdir()
    (additional / "marker.txt").write_text("additional-ok", encoding="utf-8")
    storage_home = tmp_path.parent / f"{tmp_path.name}-storage"
    session = SessionRuntime(tmp_path, storage_home=storage_home)
    session.set_shell_cwd(additional)
    permission_context = PermissionContext(
        mode=PermissionMode.AUTO,
        additional_read_directories=(additional.resolve(),),
    )
    config = AgentRunConfig(shell_config=ShellConfig(), permission_context=permission_context)
    result = await create_default_registry(tmp_path).run_validated(
        "Bash",
        {"command": "pwd; cat marker.txt"},
        _context(session, config),
    )
    session_id = session.session_id

    assert result.status == ToolStatus.ERROR
    assert result.metadata["cwd_reset"] is True
    assert str(tmp_path.resolve()) in result.metadata["stdout"]
    assert "additional-ok" not in result.metadata["stdout"]
    session.close()

    restored = SessionRuntime(tmp_path, session_id, storage_home=storage_home)
    assert restored.shell_cwd == tmp_path.resolve()
    restored.close()


@pytest.mark.asyncio
async def test_foreground_cwd_persists_but_boundary_and_background_do_not(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    session = _session(tmp_path)
    config = AgentRunConfig(shell_config=ShellConfig())
    registry = create_default_registry(tmp_path)
    context = _context(session, config)

    changed = await registry.run_validated("Bash", {"command": "cd sub"}, context)
    assert changed.status == ToolStatus.OK
    assert session.shell_cwd == (tmp_path / "sub").resolve()
    escaped = await registry.run_validated("Bash", {"command": "cd /tmp"}, context)
    assert escaped.metadata["cwd_reset"] is True
    assert session.shell_cwd == tmp_path.resolve()
    background = await registry.run_validated("Bash", {"command": "cd sub", "run_in_background": True}, context)
    await asyncio.sleep(0.2)
    assert background.metadata["background_job_id"]
    assert session.shell_cwd == tmp_path.resolve()
    await session.shell_jobs.stop_all()
    session.close()


@pytest.mark.asyncio
async def test_missing_seatbelt_blocks_all_shell_execution_including_legacy_unsandboxed_requests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(SeatbeltBackend, "status", lambda _self: SandboxStatus("seatbelt", False, "test backend unavailable"))
    config = AgentRunConfig(shell_config=ShellConfig())
    for command in ("pwd", "pytest -q", "touch blocked.txt", "find . -exec touch bypass.txt +"):
        outcome = decide_tool_permission_outcome(
            mode=PermissionMode.AUTO,
            tool_name="Bash",
            arguments={"command": command},
            cwd=tmp_path,
            run_config=config,
        )
        assert outcome.action == PermissionAction.BLOCKED_BY_SANDBOX

    unsandboxed_policy = shell_policy_report(
        command="printf direct",
        mode=PermissionMode.DEFAULT,
        cwd=tmp_path,
        run_config=config,
        dangerously_disable_sandbox=True,
    )
    assert unsandboxed_policy.outcome.action == PermissionAction.BLOCKED_BY_SANDBOX
    session = _session(tmp_path)
    direct = await ShellRunner().run(
        ShellRunRequest(
            command="printf direct",
            cwd=tmp_path,
            workspace=tmp_path,
            timeout_ms=5_000,
            policy=unsandboxed_policy,
            config=config.shell_config,
            permission_mode=PermissionMode.DEFAULT,
            origin=ShellExecutionOrigin.USER_DIRECT,
        ),
        ToolExecutionContext(session=session, run_config=config, permission_mode=PermissionMode.DEFAULT),
    )
    assert direct.status == ToolStatus.ERROR
    assert direct.metadata["sandboxed"] is False
    session.close()
