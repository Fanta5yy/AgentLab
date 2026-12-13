from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path

import pytest

from agentlab.core.models import AgentRunConfig
from agentlab.security.models import PermissionMode
from agentlab.session.session import SessionRuntime
from agentlab.tools.base import ToolExecutionContext, ToolStatus
from agentlab.tools.defaults import create_default_registry
from agentlab.workspace.mutations import FileMutationError, ReadStateCache, commit_prepared, prepare_edit
from tests.conftest import init_git_repo


def test_shell_checkpoint_excludes_maven_outputs_and_cache_but_keeps_source_budget(tmp_path: Path) -> None:
    from agentlab.workspace.mutations import FileMutationError, snapshot_write_roots

    (tmp_path / "pom.xml").write_text("<project/>")
    (tmp_path / "App.java").write_text("class App {}")
    for directory in ("target", ".cache/maven"):
        root = tmp_path / directory
        root.mkdir(parents=True)
        (root / "large.jar").write_bytes(b"x" * 100)
    _, captured = snapshot_write_roots(tmp_path, ["."], max_file_bytes=30, allow_workspace_root=True)
    assert set(captured) == {"pom.xml", "App.java"}
    (tmp_path / "ordinary.bin").write_bytes(b"x" * 100)
    with pytest.raises(FileMutationError, match="ordinary.bin"):
        snapshot_write_roots(tmp_path, ["."], max_file_bytes=30, allow_workspace_root=True)


def test_shell_checkpoint_does_not_assume_arbitrary_target_directory_is_generated(tmp_path: Path) -> None:
    from agentlab.workspace.mutations import FileMutationError, snapshot_write_roots

    (tmp_path / "target").mkdir()
    (tmp_path / "target" / "data.bin").write_bytes(b"x" * 100)
    with pytest.raises(FileMutationError, match="data.bin"):
        snapshot_write_roots(tmp_path, ["."], max_file_bytes=30, allow_workspace_root=True)


@pytest.fixture
def runtime_context(tmp_path: Path):
    session = SessionRuntime(tmp_path, storage_home=tmp_path / "home")
    context = ToolExecutionContext(
        cwd=tmp_path,
        session=session,
        run_config=AgentRunConfig(),
        permission_mode=PermissionMode.AUTO,
        run_id="run-v5",
    )
    yield session, context
    session.close()


def test_file_tool_schemas_are_strict_and_use_claude_style_names(tmp_path: Path) -> None:
    registry = create_default_registry(tmp_path)

    read = registry.get("read_file").args_model
    write = registry.get("write_file").args_model
    edit = registry.get("edit_file").args_model
    bash = registry.get("Bash").args_model

    assert read.model_validate({"file_path": "a.py"}).file_path == "a.py"
    assert write.model_validate({"file_path": "a.py", "content": "x"}).file_path == "a.py"
    assert edit.model_validate({"file_path": "a.py", "old_string": "x", "new_string": "y"}).old_string == "x"
    assert "dangerouslyDisableSandbox" not in bash.model_json_schema()["properties"]
    for model, value in (
        (read, {"path": "a.py"}),
        (read, {"file_path": "a.py", "offset_line": 1}),
        (write, {"path": "a.py", "content": "x"}),
        (edit, {"file_path": "a.py", "old": "x", "new": "y"}),
        (bash, {"command": "pwd", "dangerouslyDisableSandbox": True}),
    ):
        with pytest.raises(Exception):
            model.model_validate(value)


@pytest.mark.asyncio
async def test_read_receipt_rejects_unread_partial_and_stale_files(tmp_path: Path, runtime_context) -> None:
    session, context = runtime_context
    registry = create_default_registry(tmp_path)
    target = tmp_path / "large.txt"
    target.write_text("\n".join(f"line-{index}" for index in range(2101)), encoding="utf-8")

    unread = await registry.run_validated(
        "edit_file",
        {"file_path": "large.txt", "old_string": "line-0", "new_string": "zero"},
        context,
    )
    partial_read = await registry.run_validated("read_file", {"file_path": "large.txt"}, context)
    partial_edit = await registry.run_validated(
        "edit_file",
        {"file_path": "large.txt", "old_string": "line-0", "new_string": "zero"},
        context,
    )
    explicit_limit = await registry.run_validated("read_file", {"file_path": "large.txt", "limit": 2000}, context)
    target.write_text("small", encoding="utf-8")
    await registry.run_validated("read_file", {"file_path": "large.txt"}, context)
    target.write_text("external", encoding="utf-8")
    stale = await registry.run_validated(
        "edit_file",
        {"file_path": "large.txt", "old_string": "line-0", "new_string": "zero"},
        context,
    )

    assert unread.metadata["error_type"] == "file_not_read"
    assert partial_read.metadata["complete_read"] is False
    assert partial_edit.metadata["error_type"] == "partial_read"
    assert explicit_limit.metadata["complete_read"] is False  # an explicit limit never grants a receipt
    assert stale.metadata["error_type"] == "stale_file"
    assert session.latest_apply_transaction() is None


@pytest.mark.asyncio
async def test_explicit_zero_offset_does_not_authorize_an_edit(tmp_path: Path, runtime_context) -> None:
    _session, context = runtime_context
    registry = create_default_registry(tmp_path)
    target = tmp_path / "offset.txt"
    target.write_text("before\n", encoding="utf-8")

    paged = await registry.run_validated("read_file", {"file_path": "offset.txt", "offset": 0}, context)
    denied = await registry.run_validated(
        "edit_file",
        {"file_path": "offset.txt", "old_string": "before", "new_string": "after"},
        context,
    )
    complete = await registry.run_validated("read_file", {"file_path": "offset.txt"}, context)
    allowed = await registry.run_validated(
        "edit_file",
        {"file_path": "offset.txt", "old_string": "before", "new_string": "after"},
        context,
    )

    assert paged.metadata["complete_read"] is False
    assert denied.metadata["error_type"] == "partial_read"
    assert complete.metadata["complete_read"] is True
    assert allowed.status == ToolStatus.OK


@pytest.mark.asyncio
async def test_parent_symlink_resolving_inside_workspace_is_readable(tmp_path: Path, runtime_context) -> None:
    _session, context = runtime_context
    registry = create_default_registry(tmp_path)
    real = tmp_path / "real"
    real.mkdir()
    (real / "target.txt").write_text("before", encoding="utf-8")
    (tmp_path / "linked").symlink_to(real, target_is_directory=True)

    result = await registry.run_validated("read_file", {"file_path": "linked/target.txt"}, context)

    assert result.status == ToolStatus.OK
    assert result.content.endswith("before")


@pytest.mark.asyncio
async def test_successful_write_refreshes_receipt_and_preserves_encoding_and_endings(tmp_path: Path, runtime_context) -> None:
    _session, context = runtime_context
    registry = create_default_registry(tmp_path)
    target = tmp_path / "utf16.txt"
    target.write_bytes(b"\xff\xfe" + "one\r\ntwo\r\n".encode("utf-16-le"))

    read = await registry.run_validated("read_file", {"file_path": "utf16.txt"}, context)
    first = await registry.run_validated(
        "edit_file",
        {"file_path": "utf16.txt", "old_string": "one", "new_string": "three"},
        context,
    )
    second = await registry.run_validated(
        "edit_file",
        {"file_path": "utf16.txt", "old_string": "two", "new_string": "four"},
        context,
    )
    raw = target.read_bytes()

    assert read.metadata["complete_read"] is True
    assert first.status == second.status == ToolStatus.OK
    assert raw.startswith(b"\xff\xfe")
    assert raw[2:].decode("utf-16-le") == "three\r\nfour\r\n"


@pytest.mark.asyncio
async def test_edit_matches_curly_quotes_and_keeps_style(tmp_path: Path, runtime_context) -> None:
    _session, context = runtime_context
    registry = create_default_registry(tmp_path)
    target = tmp_path / "quotes.txt"
    target.write_text("say \u201chello\u201d\n", encoding="utf-8")

    await registry.run_validated("read_file", {"file_path": "quotes.txt"}, context)
    result = await registry.run_validated(
        "edit_file",
        {"file_path": "quotes.txt", "old_string": 'say "hello"', "new_string": 'say "world"'},
        context,
    )

    assert result.status == ToolStatus.OK
    assert target.read_text(encoding="utf-8") == "say \u201cworld\u201d\n"


@pytest.mark.asyncio
async def test_prepared_mutation_cas_rejects_external_change(runtime_context, tmp_path: Path) -> None:
    session, _context = runtime_context
    target = tmp_path / "cas.txt"
    target.write_text("before", encoding="utf-8")
    cache = ReadStateCache()
    registry = create_default_registry(tmp_path)
    context = ToolExecutionContext(session=session, read_state=cache, permission_mode=PermissionMode.AUTO)
    await registry.run_validated("read_file", {"file_path": "cas.txt"}, context)
    plan = prepare_edit(tmp_path, file_path="cas.txt", old_string="before", new_string="after", replace_all=False, read_cache=cache)
    target.write_text("external", encoding="utf-8")

    with pytest.raises(FileMutationError, match="changed") as raised:
        commit_prepared(plan, session=session, read_cache=cache)

    assert raised.value.error_type == "stale_file"
    assert target.read_text(encoding="utf-8") == "external"


@pytest.mark.asyncio
async def test_failed_shell_change_is_transactional_and_undoable(tmp_path: Path, runtime_context) -> None:
    session, context = runtime_context
    registry = create_default_registry(tmp_path)
    message = session.append_message({"role": "user", "content": "shell"})
    session.create_checkpoint(message, permission_mode="auto")
    result = await registry.run_validated(
        "Bash",
        {"command": "printf changed > failed.txt; exit 7"},
        context,
    )

    assert result.status == ToolStatus.ERROR
    assert result.metadata["transaction_id"]
    assert (tmp_path / "failed.txt").read_text(encoding="utf-8") == "changed"
    session.undo_apply_transaction(result.metadata["transaction_id"])
    assert not (tmp_path / "failed.txt").exists()


@pytest.mark.asyncio
async def test_non_git_and_dirty_workspace_do_not_block_direct_write(tmp_path: Path, runtime_context) -> None:
    session, context = runtime_context
    registry = create_default_registry(tmp_path)
    target = tmp_path / "dirty.txt"
    target.write_text("dirty", encoding="utf-8")

    await registry.run_validated("read_file", {"file_path": "dirty.txt"}, context)
    result = await registry.run_validated("write_file", {"file_path": "dirty.txt", "content": "updated"}, context)

    assert result.status == ToolStatus.OK
    assert target.read_text(encoding="utf-8") == "updated"
    assert result.metadata["transaction_id"]
    assert session.latest_apply_transaction() is not None


def test_recovery_conflict_can_only_safely_keep_current_workspace(tmp_path: Path) -> None:
    session = SessionRuntime(tmp_path, storage_home=tmp_path / "home")
    target = tmp_path / "mixed.txt"
    target.write_text("before", encoding="utf-8")
    transaction = session.transactions.prepare(
        "fault-injection",
        [
            {
                "path": "mixed.txt",
                "before_exists": True,
                "before_content": b"before",
                "before_digest": hashlib.sha256(b"before").hexdigest(),
                "after_exists": True,
                "after_content": b"after",
                "after_digest": hashlib.sha256(b"after").hexdigest(),
            }
        ],
    )
    session.transactions.set_status(transaction.transaction_id, "applying")
    target.write_text("external", encoding="utf-8")

    recovered = session.transactions.recover_pending()
    resolved = session.resolve_recovery_keep_workspace(transaction.transaction_id)

    assert recovered[0].status == "recovery_required"
    assert resolved.status == "recovery_abandoned"
    assert target.read_text(encoding="utf-8") == "external"
    assert not session.recovery_required_transactions()
    session.close()


def test_read_receipt_carries_offset_limit_and_epoch() -> None:
    from agentlab.workspace.mutations import FileVersion, ReadReceipt

    cache = ReadStateCache()
    version = FileVersion("a.py", True, "abc")
    cache.register(ReadReceipt(version, True, "t1", 10, 20))

    receipt = cache.get("a.py")
    assert receipt is not None
    assert receipt.offset == 10
    assert receipt.limit == 20
    assert receipt.epoch == cache.epoch == 0

    # Stamping rewrites the epoch to the cache's current generation.
    cache.bump_epoch()
    cache.register(ReadReceipt(version, False, "t2"))
    re_stamped = cache.get("a.py")
    assert re_stamped is not None
    assert re_stamped.epoch == 1
