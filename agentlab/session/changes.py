"""以文件事务为依据查看运行差异、撤销已提交的修改。"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from agentlab.session.models import ApplyTransactionFile, ApplyTransactionRecord, RunDiffSummary
from agentlab.workspace.diff import DiffSet, build_diff_set, build_file_diff
from agentlab.workspace.mutations import FileMutationError, FileSnapshot, FileVersion, decode_text, normalize_newlines

if TYPE_CHECKING:
    from agentlab.session.session import SessionRuntime


def list_run_diff_summaries(session: SessionRuntime) -> list[RunDiffSummary]:
    """Return applied transaction groups without loading snapshot artifacts."""

    grouped: dict[str, list[Any]] = {}
    for item in session.transactions.list():
        if item.status != "applied" or item.label.startswith("undo:"):
            continue
        key = item.run_id or f"legacy:{item.transaction_id}"
        grouped.setdefault(key, []).append(item)
    prompts = {
        event.run_id: str(event.payload.get("user_text") or "")
        for event in session.load_runtime_events()
        if event.event == "run_started" and not event.payload.get("internal_notification")
    }
    summaries: list[RunDiffSummary] = []
    for run_id, transactions in grouped.items():
        files: set[str] = set()
        additions = deletions = 0
        for transaction in transactions:
            files.update(item.path for item in transaction.files)
            review = DiffSet.from_payload(transaction.diff_review)
            if review is not None:
                additions += review.additions
                deletions += review.deletions
        prompt = prompts.get(run_id, "") if not run_id.startswith("legacy:") else "Legacy workspace change"
        summaries.append(
            RunDiffSummary(
                run_id=run_id,
                prompt=prompt,
                changed_files=len(files),
                additions=additions,
                deletions=deletions,
                transaction_ids=tuple(item.transaction_id for item in transactions),
            )
        )
    # T1 is the most recent reviewable run, matching the conversation flow.
    return list(reversed(summaries))


def run_diff(session: SessionRuntime, run_id: str) -> dict[str, Any] | None:
    """Build the net diff for one selected run by loading its artifacts."""

    applied = [
        item for item in session.transactions.list() if item.status == "applied" and not item.label.startswith("undo:")
    ]
    if run_id.startswith("legacy:"):
        transaction_id = run_id.removeprefix("legacy:")
        grouped = [item for item in applied if item.transaction_id == transaction_id]
    else:
        grouped = [item for item in applied if item.run_id == run_id]
    if not grouped:
        return None
    first: dict[str, Any] = {}
    last: dict[str, Any] = {}
    for transaction in grouped:
        for item in transaction.files:
            first.setdefault(item.path, item)
            last[item.path] = item
    diffs = []
    for path in sorted(set(first) | set(last)):
        before_item = first[path]
        after_item = last[path]
        before_raw = session.artifacts.read(before_item.before_artifact) if before_item.before_exists else b""
        after_raw = session.artifacts.read(after_item.after_artifact) if after_item.after_exists else b""
        try:
            before_text = normalize_newlines(decode_text(before_raw, path)[0]) if before_item.before_exists else ""
        except FileMutationError:
            before_text = ""
        try:
            after_text = normalize_newlines(decode_text(after_raw, path)[0]) if after_item.after_exists else ""
        except FileMutationError:
            after_text = ""
        diffs.append(
            build_file_diff(
                path=path,
                before=before_text,
                after=after_text,
                before_exists=before_item.before_exists,
                after_exists=after_item.after_exists,
            )
        )
    review = build_diff_set(source="tool_preview", files=diffs)
    return {**review.to_payload(), "run_id": run_id, "transaction_ids": [item.transaction_id for item in grouped]}


def latest_run_diff(session: SessionRuntime) -> dict[str, Any] | None:
    summaries = session.list_run_diff_summaries()
    return session.run_diff(summaries[0].run_id) if summaries else None


def get_apply_transaction(session: SessionRuntime, transaction_id: str) -> ApplyTransactionRecord | None:
    transaction = session.transactions.get(transaction_id)
    return transaction_record(session, transaction) if transaction else None


def undo_apply_transaction(session: SessionRuntime, transaction_id: str) -> ApplyTransactionRecord:
    transaction = session.transactions.undo(transaction_id)
    snapshots: list[FileSnapshot] = []
    for item in transaction.files:
        raw = session.artifacts.read(item.before_artifact) if item.before_exists else b""
        if item.before_exists:
            try:
                text, encoding = decode_text(raw, item.path)
                text = normalize_newlines(text)
            except FileMutationError:
                text, encoding = "", "binary"
            version = FileVersion(item.path, True, item.before_digest, len(raw), encoding=encoding)
            snapshots.append(FileSnapshot(version, raw, text, item.mode))
        else:
            snapshots.append(FileSnapshot(FileVersion(item.path, False)))
    session.checkpoints.update_head(snapshots)
    session.writer.append(
        "transaction_event",
        {
            "event": "undone",
            "transaction_id": transaction_id,
            "undo_transaction_id": transaction.undo_transaction_id,
            "files_modified": [item.path for item in transaction.files],
        },
        force_fsync=True,
    )
    return transaction_record(session, transaction)


def transaction_record(session: SessionRuntime, transaction) -> ApplyTransactionRecord:
    files: list[ApplyTransactionFile] = []
    for item in transaction.files:
        before = (
            session.artifacts.read(item.before_artifact).decode("utf-8", errors="replace")
            if item.before_exists and item.before_artifact
            else ""
        )
        after = (
            session.artifacts.read(item.after_artifact).decode("utf-8", errors="replace")
            if item.after_exists and item.after_artifact
            else ""
        )
        files.append(
            ApplyTransactionFile(
                item.path, item.before_exists, before, item.before_digest, item.after_exists, after, item.after_digest
            )
        )
    return ApplyTransactionRecord(
        transaction.transaction_id,
        transaction.label,
        files,
        transaction.created_at,
        transaction.status,
        transaction.undone_at,
    )
