"""Read baselines, prepared file mutations, and atomic workspace commits."""

from __future__ import annotations

import hashlib
import os
import stat
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable
from uuid import uuid4

from agentlab.security.paths import is_sensitive_path, resolve_workspace_path
from agentlab.storage._atomic import atomic_write_bytes, durable_unlink
from agentlab.workspace.diff import DiffSet, build_diff_set, build_file_diff
from agentlab.workspace.patch import PatchFormatError, apply_operations, parse_patch

MAX_EDIT_BYTES = 32 * 1024 * 1024
SUPPORTED_ENCODINGS = {"utf-8", "utf-8-bom", "utf-16-le-bom"}


class FileMutationError(RuntimeError):
    def __init__(self, message: str, *, error_type: str, path: str = "", retryable: bool = False) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.path = path
        self.retryable = retryable


@dataclass(frozen=True, slots=True)
class FileVersion:
    path: str
    exists: bool
    sha256: str = ""
    size: int = 0
    mtime_ns: int = 0
    inode: int = 0
    encoding: str = "utf-8"
    line_ending: str = "\n"

    def summary(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "exists": self.exists,
            "sha256": self.sha256,
            "size": self.size,
            "mtime_ns": self.mtime_ns,
            "inode": self.inode,
            "encoding": self.encoding,
            "line_ending": "crlf" if self.line_ending == "\r\n" else "lf",
        }


@dataclass(frozen=True, slots=True)
class FileSnapshot:
    version: FileVersion
    raw_bytes: bytes = b""
    text: str = ""
    mode: int = 0o600


@dataclass(frozen=True, slots=True)
class ReadReceipt:
    version: FileVersion
    complete: bool
    created_for_tool_call: str = ""
    # Read range the receipt covers. offset is None for receipts written by
    # Edit/Write (which never participate in Read dedup), a line number for
    # paged reads from Read. epoch is the compact generation that stamped this
    # receipt; dedup is only valid within the same epoch.
    offset: int | None = None
    limit: int | None = None
    epoch: int = 0


class ReadStateCache:
    """Agent-local LRU of read baselines; receipts are never shared implicitly."""

    def __init__(self, capacity: int = 100) -> None:
        self.capacity = max(1, capacity)
        self._receipts: OrderedDict[str, ReadReceipt] = OrderedDict()
        self.epoch = 0

    def register(self, receipt: ReadReceipt) -> None:
        key = receipt.version.path
        self._receipts.pop(key, None)
        self._receipts[key] = replace(receipt, epoch=self.epoch)
        while len(self._receipts) > self.capacity:
            self._receipts.popitem(last=False)

    def bump_epoch(self) -> None:
        """Invalidate Read dedup after a compaction boundary.

        Compacted tool results are no longer in model context, so a dedup stub
        would point the model at content it can no longer see. Bumping the epoch
        forces the next Read of the same range to return real content again.
        """
        self.epoch += 1

    def get(self, path: str) -> ReadReceipt | None:
        receipt = self._receipts.get(path)
        if receipt is not None:
            self._receipts.move_to_end(path)
        return receipt

    def authorize(self, snapshot: FileSnapshot) -> None:
        if not snapshot.version.exists:
            return
        receipt = self.get(snapshot.version.path)
        if receipt is None:
            raise FileMutationError(
                f"Read the complete current file before editing: {snapshot.version.path}",
                error_type="file_not_read",
                path=snapshot.version.path,
                retryable=True,
            )
        if not receipt.complete:
            raise FileMutationError(
                f"Only a partial read is available for {snapshot.version.path}; read the complete file before editing.",
                error_type="partial_read",
                path=snapshot.version.path,
                retryable=True,
            )
        if not same_version(receipt.version, snapshot.version):
            raise FileMutationError(
                f"File changed after it was read: {snapshot.version.path}",
                error_type="stale_file",
                path=snapshot.version.path,
                retryable=True,
            )

    def update_after_write(self, snapshot: FileSnapshot, *, tool_call_id: str = "") -> None:
        self.register(ReadReceipt(snapshot.version, True, tool_call_id))


@dataclass(frozen=True, slots=True)
class MutationFile:
    path: str
    target: Path
    before: FileSnapshot
    after_bytes: bytes | None
    after_text: str
    operation: str
    old_path: str | None = None
    after_mode: int | None = None


@dataclass(slots=True)
class PreparedMutation:
    mutation_id: str
    tool_name: str
    files: tuple[MutationFile, ...]
    diff_review: DiffSet
    workspace: Path
    run_id: str = ""
    tool_call_id: str = ""
    transaction_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def files_modified(self) -> list[str]:
        return [item.path for item in self.files]

    @property
    def diff(self) -> str:
        return self.diff_review.unified()

    def file_changes(self) -> list[dict[str, Any]]:
        changes: list[dict[str, Any]] = []
        for item in self.files:
            after_digest = _digest(item.after_bytes) if item.after_bytes is not None else ""
            changes.append(
                {
                    "path": item.path,
                    "old_path": item.old_path,
                    "operation": item.operation,
                    "before": item.before.version.summary(),
                    "after": {
                        "exists": item.after_bytes is not None,
                        "sha256": after_digest,
                        "size": len(item.after_bytes or b""),
                        "encoding": item.before.version.encoding,
                        "mode": item.after_mode if item.after_mode is not None else (item.before.mode if item.before.version.exists else 0o600),
                        "line_ending": (
                            "crlf"
                            if self.tool_name != "write_file"
                            and item.before.version.exists
                            and item.before.version.line_ending == "\r\n"
                            and item.after_bytes is not None
                            else "lf"
                        ),
                    },
                }
            )
        return changes


def _digest(data: bytes | None) -> str:
    return hashlib.sha256(data or b"").hexdigest() if data is not None else ""


def _relative_path(workspace: Path, file_path: str | Path) -> tuple[str, Path]:
    value = Path(file_path)
    if value.is_absolute():
        raise FileMutationError("path escapes workspace: file_path must be workspace-relative", error_type="path_escape", path=str(file_path))
    workspace = workspace.resolve()
    cursor = workspace
    for part in value.parts:
        cursor = cursor / part
        if cursor.is_symlink():
            raise FileMutationError(f"Symlinks are not supported: {file_path}", error_type="path_kind", path=str(file_path))
    try:
        target = resolve_workspace_path(workspace, value)
    except ValueError as exc:
        raise FileMutationError(str(exc), error_type="path_escape", path=str(file_path)) from exc
    return target.relative_to(workspace).as_posix(), target


def snapshot_file(
    workspace: Path,
    file_path: str | Path,
    *,
    max_bytes: int = MAX_EDIT_BYTES,
    allow_binary: bool = False,
) -> FileSnapshot:
    relative, target = _relative_path(workspace, file_path)
    if not target.exists():
        return FileSnapshot(FileVersion(relative, False))
    if target.is_symlink() or not target.is_file():
        raise FileMutationError(f"Path is not a regular file: {relative}", error_type="path_kind", path=relative)
    info = target.stat()
    if info.st_size > max_bytes:
        raise FileMutationError(
            f"File exceeds the {max_bytes // (1024 * 1024)} MiB editing limit: {relative}",
            error_type="file_too_large",
            path=relative,
        )
    raw = target.read_bytes()
    try:
        text, encoding = decode_text(raw, relative)
    except FileMutationError:
        if not allow_binary:
            raise
        text, encoding = "", "binary"
    normalized = normalize_newlines(text)
    ending = detect_line_ending(text)
    version = FileVersion(relative, True, _digest(raw), len(raw), info.st_mtime_ns, info.st_ino, encoding, ending)
    return FileSnapshot(version, raw, normalized, stat.S_IMODE(info.st_mode))


def decode_text(raw: bytes, path: str) -> tuple[str, str]:
    try:
        if raw.startswith(b"\xff\xfe"):
            return raw[2:].decode("utf-16-le"), "utf-16-le-bom"
        if raw.startswith(b"\xfe\xff"):
            raise UnicodeDecodeError("utf-16-be", raw, 0, 2, "UTF-16BE is unsupported")
        if raw.startswith(b"\xef\xbb\xbf"):
            return raw[3:].decode("utf-8"), "utf-8-bom"
        if b"\x00" in raw[:8192]:
            raise UnicodeDecodeError("utf-8", raw, 0, 1, "NUL byte")
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError as exc:
        raise FileMutationError(
            f"Unsupported or binary file encoding: {path}",
            error_type="unsupported_encoding",
            path=path,
        ) from exc


def encode_text(text: str, encoding: str, line_ending: str) -> bytes:
    value = normalize_newlines(text)
    if line_ending == "\r\n":
        value = value.replace("\n", "\r\n")
    if encoding == "utf-8-bom":
        return b"\xef\xbb\xbf" + value.encode("utf-8")
    if encoding == "utf-16-le-bom":
        return b"\xff\xfe" + value.encode("utf-16-le")
    if encoding == "utf-8":
        return value.encode("utf-8")
    raise FileMutationError(f"Unsupported encoding: {encoding}", error_type="unsupported_encoding")


def normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def detect_line_ending(text: str) -> str:
    return "\r\n" if "\r\n" in text else "\n"


def same_version(expected: FileVersion, actual: FileVersion) -> bool:
    return expected.path == actual.path and expected.exists == actual.exists and (
        not expected.exists or expected.sha256 == actual.sha256
    )


def prepare_write(
    workspace: Path,
    *,
    file_path: str,
    content: str,
    read_cache: ReadStateCache,
    run_id: str = "",
    tool_call_id: str = "",
) -> PreparedMutation:
    before = snapshot_file(workspace, file_path)
    read_cache.authorize(before)
    encoding = before.version.encoding if before.version.exists else "utf-8"
    after_text = normalize_newlines(content)
    after_bytes = encode_text(after_text, encoding, "\n")
    if before.version.exists and after_bytes == before.raw_bytes:
        raise FileMutationError(f"Write would not change {before.version.path}", error_type="transaction_conflict", path=before.version.path)
    return _prepared(workspace, "write_file", [(before, after_bytes, after_text, "update" if before.version.exists else "add", None)], run_id, tool_call_id)


_QUOTE_CANONICAL = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'})


def _replace_text(source: str, old: str, new: str, *, replace_all: bool) -> tuple[str, int]:
    count = source.count(old)
    needle = old
    canonical = False
    if count == 0:
        normalized_source = source.translate(_QUOTE_CANONICAL)
        needle = old.translate(_QUOTE_CANONICAL)
        count = normalized_source.count(needle)
        canonical = count > 0
    if count == 0:
        raise FileMutationError("old_string was not found", error_type="transaction_conflict", retryable=True)
    if count > 1 and not replace_all:
        raise FileMutationError(
            f"old_string matched {count} times; set replace_all=true",
            error_type="transaction_conflict",
            retryable=True,
        )
    if not canonical:
        return source.replace(old, new, -1 if replace_all else 1), count if replace_all else 1

    canonical_source = source.translate(_QUOTE_CANONICAL)
    positions: list[int] = []
    start = 0
    while True:
        index = canonical_source.find(needle, start)
        if index < 0:
            break
        positions.append(index)
        start = index + len(needle)
        if not replace_all:
            break
    updated = source
    for index in reversed(positions):
        matched = source[index : index + len(needle)]
        replacement = _preserve_quote_style(new, matched)
        updated = updated[:index] + replacement + updated[index + len(needle) :]
    return updated, len(positions)


def _preserve_quote_style(value: str, matched: str) -> str:
    if not any(char in matched for char in "\u2018\u2019\u201c\u201d"):
        return value
    use_curly_double = any(char in matched for char in "\u201c\u201d")
    use_curly_single = any(char in matched for char in "\u2018\u2019")
    double_open = True
    single_open = True
    output: list[str] = []
    for char in value:
        if char == '"' and use_curly_double:
            output.append("\u201c" if double_open else "\u201d")
            double_open = not double_open
        elif char == "'" and use_curly_single:
            output.append("\u2018" if single_open else "\u2019")
            single_open = not single_open
        else:
            output.append(char)
    return "".join(output)


def prepare_edit(
    workspace: Path,
    *,
    file_path: str,
    old_string: str,
    new_string: str,
    replace_all: bool,
    read_cache: ReadStateCache,
    run_id: str = "",
    tool_call_id: str = "",
) -> PreparedMutation:
    if file_path.endswith(".ipynb"):
        raise FileMutationError("Notebook files require a dedicated notebook editor.", error_type="path_kind", path=file_path)
    if not old_string:
        raise FileMutationError("old_string cannot be empty", error_type="transaction_conflict", path=file_path)
    before = snapshot_file(workspace, file_path)
    if not before.version.exists:
        raise FileMutationError(f"File not found: {file_path}", error_type="path_kind", path=file_path)
    read_cache.authorize(before)
    updated, replacements = _replace_text(before.text, normalize_newlines(old_string), normalize_newlines(new_string), replace_all=replace_all)
    if updated == before.text:
        raise FileMutationError("Replacement would not change the file", error_type="transaction_conflict", path=before.version.path)
    after_bytes = encode_text(updated, before.version.encoding, before.version.line_ending)
    plan = _prepared(workspace, "edit_file", [(before, after_bytes, updated, "update", None)], run_id, tool_call_id)
    plan.metadata["replacements"] = replacements
    return plan


def prepare_patch(
    workspace: Path,
    *,
    patch: str,
    read_cache: ReadStateCache,
    run_id: str = "",
    tool_call_id: str = "",
) -> PreparedMutation:
    try:
        operations = parse_patch(patch)
    except PatchFormatError as exc:
        raise FileMutationError(str(exc), error_type=exc.error_type, path=exc.path, retryable=True) from exc
    before: dict[str, FileSnapshot] = {}
    contents: dict[str, str] = {}
    exists: set[str] = set()
    for operation in operations:
        for relative in filter(None, (operation.path, operation.move_path)):
            if relative in before:
                continue
            snapshot = snapshot_file(workspace, relative)
            before[relative] = snapshot
            if snapshot.version.exists:
                exists.add(relative)
                contents[relative] = snapshot.text
                read_cache.authorize(snapshot)
    try:
        after = apply_operations(operations, contents, exists)
    except PatchFormatError as exc:
        raise FileMutationError(str(exc), error_type=exc.error_type, path=exc.path, retryable=True) from exc
    touched = {path for operation in operations for path in filter(None, (operation.path, operation.move_path))}
    move_sources = {operation.path: operation.move_path for operation in operations if operation.operation == "move"}
    rows: list[tuple[FileSnapshot, bytes | None, str, str, str | None]] = []
    for relative in sorted(touched):
        prior = before[relative]
        value = after.get(relative)
        old_path = next((source for source, destination in move_sources.items() if destination == relative), None)
        if value is None:
            after_bytes = None
            operation = "delete"
            after_text = ""
        else:
            style_source = before[old_path] if old_path else prior
            encoding = style_source.version.encoding if style_source.version.exists else "utf-8"
            ending = style_source.version.line_ending if style_source.version.exists else "\n"
            after_text = normalize_newlines(value)
            after_bytes = encode_text(after_text, encoding, ending)
            operation = "update" if prior.version.exists else "add"
        if (after_bytes is None and not prior.version.exists) or after_bytes == prior.raw_bytes:
            continue
        rows.append((prior, after_bytes, after_text, "move" if old_path else operation, old_path))
    if not rows:
        raise FileMutationError("Patch would not change any files", error_type="transaction_conflict")
    plan = _prepared(workspace, "apply_patch", rows, run_id, tool_call_id)
    visual_diffs = []
    for item in plan.files:
        if item.path in move_sources:
            continue
        visual_before = before[item.old_path] if item.old_path else item.before
        visual_diffs.append(
            build_file_diff(
                path=item.path,
                old_path=item.old_path,
                before=visual_before.text,
                after=item.after_text,
                before_exists=visual_before.version.exists,
                after_exists=item.after_bytes is not None,
                status="moved" if item.old_path else None,
            )
        )
    plan.diff_review = build_diff_set(source="tool_preview", files=visual_diffs)
    plan.metadata["patch_id"] = hashlib.sha256(patch.encode("utf-8")).hexdigest()
    return plan


def _prepared(
    workspace: Path,
    tool_name: str,
    rows: Iterable[tuple[FileSnapshot, bytes | None, str, str, str | None]],
    run_id: str,
    tool_call_id: str,
) -> PreparedMutation:
    files: list[MutationFile] = []
    diffs = []
    for before, after_bytes, after_text, operation, old_path in rows:
        _, target = _relative_path(workspace, before.version.path)
        files.append(MutationFile(before.version.path, target, before, after_bytes, after_text, operation, old_path))
        diffs.append(
            build_file_diff(
                path=before.version.path,
                old_path=old_path,
                before=before.text,
                after=after_text,
                before_exists=before.version.exists,
                after_exists=after_bytes is not None,
                status="moved" if operation == "move" else None,
            )
        )
    return PreparedMutation(
        uuid4().hex,
        tool_name,
        tuple(files),
        build_diff_set(source="tool_preview", files=diffs),
        workspace.resolve(),
        run_id,
        tool_call_id,
    )


def validate_prepared(plan: PreparedMutation) -> None:
    for item in plan.files:
        current = snapshot_file(
            plan.workspace,
            item.path,
            allow_binary=item.before.version.encoding == "binary",
        )
        if not same_version(item.before.version, current.version):
            raise FileMutationError(
                f"File changed after the edit was prepared: {item.path}",
                error_type="stale_file",
                path=item.path,
                retryable=True,
            )


def commit_prepared(plan: PreparedMutation, *, session: Any, read_cache: ReadStateCache) -> str:
    """Commit one prepared plan after a final all-path CAS check."""

    if session is None or not hasattr(session, "transactions"):
        raise FileMutationError(
            "Workspace writes require an active session transaction store.",
            error_type="checkpoint_incomplete",
        )
    validate_prepared(plan)
    if hasattr(session, "capture_checkpoint_before"):
        session.capture_checkpoint_before([item.before for item in plan.files])
    try:
        transaction = session.transactions.prepare(
            f"{plan.tool_name}:{plan.tool_call_id or plan.mutation_id}",
            [
                {
                    "path": item.path,
                    "before_exists": item.before.version.exists,
                    "before_content": item.before.raw_bytes,
                    "before_digest": item.before.version.sha256,
                    "after_exists": item.after_bytes is not None,
                    "after_content": item.after_bytes or b"",
                    "after_digest": _digest(item.after_bytes),
                    "mode": item.after_mode if item.after_mode is not None else item.before.mode,
                }
                for item in plan.files
            ],
            run_id=plan.run_id,
            tool_call_id=plan.tool_call_id,
            checkpoint_id=str(getattr(session, "active_checkpoint_id", "") or ""),
            diff_review=plan.diff_review.to_payload(),
            files_modified=plan.files_modified,
        )
    except RuntimeError as exc:
        raise FileMutationError(str(exc), error_type="transaction_conflict", retryable=True) from exc
    plan.transaction_id = transaction.transaction_id
    session.transactions.set_status(transaction.transaction_id, "applying")
    try:
        for item in plan.files:
            if item.after_bytes is None:
                durable_unlink(item.target)
            else:
                mode = item.after_mode if item.after_mode is not None else (item.before.mode if item.before.version.exists else 0o600)
                atomic_write_bytes(item.target, item.after_bytes, mode=mode)
        session.transactions.set_status(transaction.transaction_id, "applied")
    except BaseException as exc:
        rollback_error: BaseException | None = None
        # A low-level write can fail after os.replace but before directory fsync.
        # Reconcile every planned path so that boundary still rolls back.
        for item in reversed(plan.files):
            try:
                if item.before.version.exists:
                    atomic_write_bytes(item.target, item.before.raw_bytes, mode=item.before.mode)
                else:
                    durable_unlink(item.target)
            except BaseException as rollback_exc:  # pragma: no cover - fault injection boundary
                rollback_error = rollback_exc
        status = "recovery_required" if rollback_error else "rolled_back"
        session.transactions.set_status(transaction.transaction_id, status, error=str(rollback_error or exc))
        error_type = "transaction_conflict" if rollback_error else "transaction_conflict"
        raise FileMutationError(f"Atomic file transaction failed: {exc}", error_type=error_type) from exc

    after_snapshots: list[FileSnapshot] = []
    for item in plan.files:
        after = snapshot_file(
            plan.workspace,
            item.path,
            allow_binary=item.before.version.encoding == "binary" or item.after_mode is not None,
        )
        after_snapshots.append(after)
        read_cache.update_after_write(after, tool_call_id=plan.tool_call_id)
    if hasattr(session, "workspace_transaction_committed"):
        session.workspace_transaction_committed(transaction, plan, after_snapshots)
    return transaction.transaction_id


def _generated_checkpoint_directories(directory: Path) -> set[str]:
    """Regenerable build output is not source-code rewind data."""

    names = {".cache"}
    if (directory / "pom.xml").is_file() or (directory / "Cargo.toml").is_file():
        names.add("target")
    if any((directory / name).is_file() for name in ("build.gradle", "build.gradle.kts")):
        names.update({"build", ".gradle"})
    if any((directory / name).is_file() for name in ("pyproject.toml", "setup.py", "package.json")):
        names.update({"build", "dist"})
    return names


def snapshot_write_roots(
    workspace: Path,
    write_paths: Iterable[str],
    *,
    max_file_bytes: int = 64 * 1024 * 1024,
    max_total_bytes: int = 512 * 1024 * 1024,
    max_files: int = 20_000,
    allow_test_caches: bool = False,
    allow_environment_paths: bool = False,
    allow_workspace_root: bool = False,
) -> tuple[list[Path], dict[str, FileSnapshot]]:
    """Capture ordinary files, excluding dependency caches and known build outputs."""

    workspace = workspace.resolve()
    roots: list[Path] = []
    for value in write_paths:
        raw = str(value)
        raw_path = Path(raw)
        is_workspace_root = raw in {".", "./"}
        if not raw or raw_path.is_absolute() or (is_workspace_root and not allow_workspace_root) or ".." in raw_path.parts:
            raise FileMutationError(
                f"Shell write path must be a non-root workspace-relative path: {raw or '<empty>'}",
                error_type="checkpoint_incomplete",
                path=raw,
            )
        relative, target = _relative_path(workspace, value)
        protected = {".git", ".agentlab"}
        if not allow_environment_paths:
            protected.update({".venv", "node_modules"})
        if not allow_test_caches:
            protected.update({"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"})
        if is_sensitive_path(target, workspace) or any(part in protected for part in Path(relative).parts):
            raise FileMutationError(f"Shell writes to protected path are not allowed: {relative}", error_type="transaction_conflict", path=relative)
        roots.append(target if target.exists() and target.is_dir() else target.parent)
    roots = sorted({root.resolve() for root in roots}, key=lambda item: str(item))
    captured: dict[str, FileSnapshot] = {}
    total = 0
    for root in roots:
        if not root.exists():
            continue
        try:
            root_relative_parts = root.relative_to(workspace).parts
        except ValueError:
            root_relative_parts = ()
        if allow_environment_paths and any(part in {".venv", "node_modules"} for part in root_relative_parts):
            # Environment trees are authorized for an explicitly approved
            # install, but intentionally remain outside rewind/checkpoint data.
            continue
        excluded = {".git", ".agentlab", ".venv", "node_modules"}
        if not allow_test_caches:
            excluded.update({"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"})
        for current, directories, filenames in os.walk(root, followlinks=False):
            current_path = Path(current)
            generated = _generated_checkpoint_directories(current_path)
            directories[:] = [
                name
                for name in directories
                if name not in excluded | generated and not is_sensitive_path(current_path / name, workspace)
            ]
            for filename in filenames:
                candidate = current_path / filename
                relative = candidate.relative_to(workspace).as_posix()
                if is_sensitive_path(candidate, workspace) or any(part in excluded for part in Path(relative).parts):
                    continue
                if candidate.is_symlink():
                    raise FileMutationError(f"Symlinks are not supported in shell checkpoint: {candidate}", error_type="checkpoint_incomplete")
                if not candidate.is_file():
                    continue
                if len(captured) >= max_files:
                    raise FileMutationError(
                        f"Shell checkpoint exceeds {max_files} files",
                        error_type="checkpoint_incomplete",
                    )
                info = candidate.stat()
                if info.st_size > max_file_bytes:
                    raise FileMutationError(f"Shell checkpoint file exceeds {max_file_bytes} bytes: {relative}", error_type="checkpoint_incomplete", path=relative)
                total += info.st_size
                if total > max_total_bytes:
                    raise FileMutationError(f"Shell checkpoint exceeds {max_total_bytes} bytes", error_type="checkpoint_incomplete")
                raw = candidate.read_bytes()
                try:
                    text, encoding = decode_text(raw, relative)
                    text = normalize_newlines(text)
                except FileMutationError:
                    # Shell can checkpoint a binary artifact even when basic file
                    # editing correctly refuses to operate on it.
                    text, encoding = "", "binary"
                version = FileVersion(relative, True, _digest(raw), len(raw), info.st_mtime_ns, info.st_ino, encoding, detect_line_ending(text))
                captured[relative] = FileSnapshot(version, raw, text, stat.S_IMODE(info.st_mode))
    return roots, captured
