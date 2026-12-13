"""基于活动分支和检查点清单计算回滚范围，按需恢复文件及会话分支。"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
from uuid import uuid4

from agentlab.session.models import RewindCandidate
from agentlab.storage import Checkpoint, CheckpointFile, TranscriptEntry
from agentlab.workspace.diff import build_diff_set, build_file_diff
from agentlab.workspace.mutations import (
    FileMutationError,
    MutationFile,
    PreparedMutation,
    ReadStateCache,
    commit_prepared,
    decode_text,
    normalize_newlines,
    snapshot_file,
)

if TYPE_CHECKING:
    from agentlab.session.session import SessionRuntime


def list_rewind_candidates(session: SessionRuntime) -> list[RewindCandidate]:
    """Project rewindable user turns from the active logical transcript branch.

    This deliberately uses only transcript, checkpoint, and artifact state.  A
    rewind menu must remain safe to browse even if the workspace changed
    outside AgentLab; CAS checks happen only when a code action is chosen.
    """

    lineage = session.reader.logical_entries(repair=True)
    messages = {
        entry.entry_id: entry.payload
        for entry in lineage
        if entry.type == "message" and str(entry.payload.get("role") or "") == "user"
    }
    positions = {entry.entry_id: index for index, entry in enumerate(lineage)}
    checkpoints = [item for item in session.checkpoints.list() if item.entry_id in messages]
    checkpoints.sort(key=lambda item: positions.get(item.entry_id, -1))
    head = session.checkpoints.head_manifest()
    candidates: list[RewindCandidate] = []
    for index, checkpoint in enumerate(checkpoints):
        if checkpoint.finalized_at:
            end_manifest = checkpoint.end_manifest
        elif index + 1 < len(checkpoints):
            # Compatibility for v7 checkpoints written before turn-end
            # manifests existed.  The next user turn starts from this one.
            end_manifest = checkpoints[index + 1].manifest
        else:
            end_manifest = head
        changed_files, additions, deletions, binary_files = manifest_diff_stats(
            session,
            checkpoint.manifest,
            end_manifest,
        )
        message = messages[checkpoint.entry_id]
        metadata = message.get("metadata")
        display = metadata.get("display_text") if isinstance(metadata, dict) else ""
        prompt = str(display or message.get("content") or "")
        created_at = str(message.get("created_at") or checkpoint.created_at)
        candidates.append(
            RewindCandidate(
                checkpoint_id=checkpoint.checkpoint_id,
                message_id=checkpoint.message_id,
                entry_id=checkpoint.entry_id,
                prompt=prompt,
                created_at=created_at,
                changed_files=changed_files,
                additions=additions,
                deletions=deletions,
                binary_files=binary_files,
                has_code_changes=bool(changed_files),
            )
        )
    return list(reversed(candidates))


def manifest_diff_stats(
    session: SessionRuntime,
    before_manifest: dict[str, CheckpointFile],
    after_manifest: dict[str, CheckpointFile],
) -> tuple[int, int, int, int]:
    changed_files = 0
    additions = 0
    deletions = 0
    binary_files = 0
    for path in sorted(set(before_manifest) | set(after_manifest)):
        before = before_manifest.get(path, CheckpointFile(path, False))
        after = after_manifest.get(path, CheckpointFile(path, False))
        if before.exists == after.exists and before.digest == after.digest and before.mode == after.mode:
            continue
        changed_files += 1
        before_text = manifest_text(session, before)
        after_text = manifest_text(session, after)
        if before_text is None or after_text is None:
            binary_files += 1
            continue
        diff = build_file_diff(
            path=path,
            before=before_text,
            after=after_text,
            before_exists=before.exists,
            after_exists=after.exists,
        )
        if diff is not None:
            additions += diff.additions
            deletions += diff.deletions
    return changed_files, additions, deletions, binary_files


def manifest_text(session: SessionRuntime, item: CheckpointFile) -> str | None:
    if not item.exists:
        return ""
    if not item.artifact:
        return None
    try:
        raw = session.artifacts.read(item.artifact)
        text, _encoding = decode_text(raw, item.path)
    except (FileMutationError, OSError, RuntimeError, ValueError):
        return None
    return normalize_newlines(text)


def rewind_preview(session: SessionRuntime, checkpoint_id: str) -> dict[str, Any]:
    checkpoint = session.checkpoints.get(checkpoint_id)
    if checkpoint is None:
        raise FileMutationError("Checkpoint not found", error_type="rewind_conflict")
    head = session.checkpoints.head_manifest()
    for path, expected in head.items():
        current = snapshot_file(session.cwd, path)
        if current.version.exists != expected.exists or (expected.exists and current.version.sha256 != expected.digest):
            raise FileMutationError(
                f"Workspace changed outside AgentLab at {path}", error_type="rewind_conflict", path=path, retryable=True
            )
    diffs = []
    for path in sorted(set(head) | set(checkpoint.manifest)):
        before = snapshot_file(session.cwd, path)
        target = checkpoint.manifest.get(path, CheckpointFile(path, False))
        after_text = ""
        if target.exists:
            after_text = normalize_newlines(decode_text(session.artifacts.read(target.artifact), path)[0])
        diffs.append(
            build_file_diff(
                path=path,
                before=before.text,
                after=after_text,
                before_exists=before.version.exists,
                after_exists=target.exists,
            )
        )
    return build_diff_set(source="tool_preview", files=diffs).to_payload()


def rewind_message_entry(
    session: SessionRuntime, checkpoint: Checkpoint
) -> tuple[TranscriptEntry, dict[str, TranscriptEntry]]:
    """Return the durable user message that owns a rewind checkpoint.

    Also returns an entry_id -> entry map so the caller can resolve the
    conversation branch point without a second transcript read.
    """

    all_entries = session.reader.read_all(repair=True)
    entry = next(
        (item for item in all_entries if item.entry_id == checkpoint.entry_id),
        None,
    )
    if entry is None:
        raise FileMutationError("Checkpoint message is missing", error_type="rewind_conflict")
    if entry.type != "message" or str(entry.payload.get("role") or "") != "user":
        raise FileMutationError("Checkpoint does not reference a user message", error_type="rewind_conflict")
    if not entry.parent_id:
        raise FileMutationError("Checkpoint message has no rewind parent", error_type="rewind_conflict")
    return entry, {item.entry_id: item for item in all_entries}


def rewind_branch_parent(message_entry: TranscriptEntry, by_id: dict[str, TranscriptEntry]) -> str:
    """Return the parent that a conversation rewind branch should attach to.

    The live run path parents a user message directly to its own
    ``run_started`` runtime event. Rewinding to that message must also
    discard the run header, otherwise the orphaned run_started stays on the
    active lineage and replays as a ghost user row (with a busy footer that
    never clears) on restore.
    """

    parent = by_id.get(message_entry.parent_id)
    if (
        parent is not None
        and parent.type == "session_metadata"
        and str(parent.payload.get("kind") or "") == "runtime_event"
        and str(parent.payload.get("event") or "") == "run_started"
        and parent.parent_id
    ):
        return parent.parent_id
    return message_entry.parent_id


def user_visible_input(message: dict[str, Any]) -> str:
    """Recover the user-visible prompt without replaying expanded context."""

    metadata = message.get("metadata")
    if isinstance(metadata, dict) and isinstance(metadata.get("display_text"), str):
        return str(metadata["display_text"])
    return str(message.get("content") or "")


def rewind_checkpoint(
    session: SessionRuntime, checkpoint_id: str, *, restore_code: bool, restore_conversation: bool
) -> dict[str, Any]:
    """Restore a tracked code checkpoint and optionally branch transcript history."""

    checkpoint = session.checkpoints.get(checkpoint_id)
    if checkpoint is None:
        raise FileMutationError("Checkpoint not found", error_type="rewind_conflict")
    message_entry, message_by_id = rewind_message_entry(session, checkpoint) if restore_conversation else (None, {})
    head: dict[str, CheckpointFile] = {}
    if restore_code:
        session.rewind_preview(checkpoint_id)
        head = session.checkpoints.head_manifest()
    transaction_id = ""
    if restore_code:
        files: list[MutationFile] = []
        diffs = []
        for path in sorted(set(head) | set(checkpoint.manifest)):
            before = snapshot_file(session.cwd, path)
            target = checkpoint.manifest.get(path, CheckpointFile(path, False))
            after_bytes = session.artifacts.read(target.artifact) if target.exists else None
            if before.version.exists == target.exists and (not target.exists or before.version.sha256 == target.digest):
                continue
            after_text = ""
            if after_bytes is not None:
                decoded, _encoding = decode_text(after_bytes, path)
                after_text = normalize_newlines(decoded)
            files.append(MutationFile(path, session.cwd / path, before, after_bytes, after_text, "rewind"))
            diffs.append(
                build_file_diff(
                    path=path,
                    before=before.text,
                    after=after_text,
                    before_exists=before.version.exists,
                    after_exists=target.exists,
                )
            )
        if files:
            plan = PreparedMutation(
                f"rewind-{uuid4().hex[:16]}",
                "rewind",
                tuple(files),
                build_diff_set(source="tool_preview", files=diffs),
                session.cwd,
                tool_call_id=f"rewind:{checkpoint_id}",
            )
            transaction_id = commit_prepared(plan, session=session, read_cache=ReadStateCache())
        session.checkpoints.set_head_to_checkpoint(checkpoint)
    if restore_conversation:
        assert message_entry is not None
        session.tasks.restore_snapshot(checkpoint.task_state)
        if checkpoint.plan_state.get("slug") and checkpoint.plan_state.get("markdown"):
            slug = str(checkpoint.plan_state["slug"])
            try:
                session.plans.write(slug, str(checkpoint.plan_state["markdown"]))
            except PermissionError:
                # An approved sealed plan remains durable in the transcript;
                # rewind must not silently unseal it.
                pass
        entry = session.writer.append(
            "rewind_event",
            {
                "checkpoint_id": checkpoint.checkpoint_id,
                "message_id": checkpoint.message_id,
                "restore_code": restore_code,
                "restore_conversation": restore_conversation,
                "transaction_id": transaction_id,
                "permission_mode": checkpoint.permission_mode,
                "external_effects_preserved": True,
            },
            # The selected message itself is retried from the composer, so
            # the new logical branch must begin immediately before it. When
            # the message was parented to its own run_started header, that
            # header goes into the discarded branch too.
            parent_id=rewind_branch_parent(message_entry, message_by_id),
            force_fsync=True,
        )
        logical_entry_id = entry.entry_id
        replay_input = user_visible_input(message_entry.payload)
        if not restore_code:
            session.checkpoints.set_current(checkpoint.checkpoint_id)
    else:
        logical_entry_id = ""
        replay_input = ""
    session.active_checkpoint_id = checkpoint.checkpoint_id
    result = {
        "checkpoint_id": checkpoint.checkpoint_id,
        "transaction_id": transaction_id,
        "logical_entry_id": logical_entry_id,
        "permission_mode": checkpoint.permission_mode,
        "task_state": checkpoint.task_state,
        "plan_state": checkpoint.plan_state,
    }
    if restore_conversation:
        result["replay_input"] = replay_input
    return result
