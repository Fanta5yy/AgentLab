"""Undo, transaction recovery and checkpoint selection."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from agentlab.session.models import RewindCandidate
from agentlab.tui.overlays import CommandPanelItem, OverlayRoute, SecondaryOverlayHost
from agentlab.tui.widgets.common import _safe_error
from agentlab.tui.widgets.composer import PromptEditor

if TYPE_CHECKING:
    from agentlab.tui.app import AgentLabApp


async def cmd_undo(app: AgentLabApp, rest: str) -> None:
    try:
        record = app.runtime.undo(rest or "latest")
    except Exception as exc:
        await app._add_system(f"undo failed: {_safe_error(exc)}")
        return
    await app._add_system(f"undone {record.transaction_id}")


async def cmd_recovery(app: AgentLabApp, _rest: str) -> None:
    records = app.runtime.recovery_required_transactions()
    if not records:
        await app._add_system("recovery: no blocked workspace transactions")
        return
    app._open_command_panel(
        "Workspace recovery",
        [
            CommandPanelItem(
                record.transaction_id,
                value=record.transaction_id,
                detail=record.error or "unknown mixed workspace state",
            )
            for record in records
        ],
        partial(select_recovery_transaction, app),
    )


async def select_recovery_transaction(app: AgentLabApp, transaction_id: str) -> None:
    app._open_command_panel(
        "Recovery action",
        [
            CommandPanelItem(
                "Keep current workspace",
                value=transaction_id,
                detail="does not overwrite files; preserves the journal for audit",
            ),
            CommandPanelItem("Cancel", value="cancel"),
        ],
        partial(confirm_recovery_keep_workspace, app),
    )


async def confirm_recovery_keep_workspace(app: AgentLabApp, transaction_id: str) -> None:
    if transaction_id == "cancel":
        return
    try:
        transaction = app.runtime.resolve_recovery_keep_workspace(transaction_id)
    except Exception as exc:
        await app._add_system(f"recovery failed: {_safe_error(exc)}")
        return
    await app._add_system(f"recovery resolved: kept workspace and retained journal {transaction.transaction_id}")


async def cmd_rewind(app: AgentLabApp, rest: str) -> None:
    parts = rest.split()
    if len(parts) == 2 and parts[1] in {"both", "code", "conversation"}:
        target = app.store.checkpoints.get(parts[0]) or app.store.checkpoint_for_message(parts[0])
        if target is None:
            await app._add_system(f"rewind: checkpoint or message not found: {parts[0]}")
            return
        error = await run_rewind(app, target.checkpoint_id, parts[1])
        if error:
            await app._add_system(error)
        return
    if parts:
        target = app.store.checkpoints.get(parts[0]) or app.store.checkpoint_for_message(parts[0])
        if target is None:
            await app._add_system(f"rewind: checkpoint or message not found: {parts[0]}")
            return
        open_rewind_actions(app, target.checkpoint_id)
        return
    await open_rewind_candidates(app)


async def open_rewind_candidates(app: AgentLabApp) -> None:
    if app._rewind_in_progress:
        return
    try:
        # Claude Code shows the six latest historical user turns in
        # chronological order plus a selected virtual current prompt.
        candidates = list(reversed(app.runtime.list_rewind_candidates()[:6]))
    except Exception as exc:
        await app._add_system(f"rewind: could not list checkpoints: {_safe_error(exc)}")
        return
    candidates.append(RewindCandidate("", "", "", "", "", 0, 0, 0, 0, False))

    app._open_inline_overlay(
        OverlayRoute(
            "rewind",
            "Rewind",
            candidates=candidates,
            callback=partial(open_rewind_actions, app),
            selected=len(candidates) - 1,
            data={"description": "Restore the code and/or conversation to the point before..."},
        ),
    )


async def select_rewind_checkpoint(app: AgentLabApp, checkpoint_id: str) -> None:
    open_rewind_actions(app, checkpoint_id)


def open_rewind_actions(app: AgentLabApp, checkpoint_id: str) -> None:
    try:
        candidate = next(item for item in app.runtime.list_rewind_candidates() if item.checkpoint_id == checkpoint_id)
    except Exception as exc:
        host = app.query_one(SecondaryOverlayHost)
        if host.current is not None:
            host.current.notice = f"Message not found: {_safe_error(exc)}"
            host.refresh_view()
        return
    items = [
        CommandPanelItem("Restore conversation", value="conversation"),
    ]
    if candidate.has_code_changes:
        items = [
            CommandPanelItem("Restore code and conversation", value="both"),
            *items,
            CommandPanelItem("Restore code", value="code"),
        ]
    items.extend(
        [
            CommandPanelItem("Summarize from here", value="summarize"),
            CommandPanelItem("Never mind", value="nevermind"),
        ]
    )
    app._open_inline_overlay(
        OverlayRoute(
            "rewind_confirm",
            "Rewind",
            items=items,
            callback=partial(select_rewind_action, app),
            data={"candidate": candidate, "checkpoint_id": checkpoint_id},
        )
    )


async def select_rewind_action(app: AgentLabApp, mode: str) -> bool:
    host = app.query_one(SecondaryOverlayHost)
    route = host.current
    if route is None or route.kind != "rewind_confirm":
        return False
    checkpoint_id = str(route.data.get("checkpoint_id") or "")
    candidate = route.data.get("candidate")
    if not checkpoint_id or not isinstance(candidate, RewindCandidate):
        route.notice = "Message not found."
        host.refresh_view()
        return False
    if mode == "nevermind":
        host.dismiss_current()
        return False
    if mode == "summarize":
        app.query_one(SecondaryOverlayHost).close_all(cancelled=False)
        await app._launch_compaction(direction="from", pivot_message_id=candidate.message_id)
        return False
    error = await run_rewind(app, checkpoint_id, mode)
    if error:
        route.notice = error
        host.refresh_view()
        return False
    return True


async def run_rewind(app: AgentLabApp, target: str, mode: str) -> str | None:
    if app._rewind_in_progress:
        return "Rewind is already in progress."
    app._rewind_in_progress = True
    try:
        result = await app.runtime.rewind(target, mode=mode)
    except Exception as exc:
        return f"Failed to restore: {_safe_error(exc)}"
    else:
        if mode in {"both", "conversation"}:
            await app._reset_session_projection(announce_restore=False)
            replay_input = result.get("replay_input")
            if isinstance(replay_input, str):
                editor = app.query_one(PromptEditor)
                editor.load_text(replay_input)
                editor.focus()
        return None
    finally:
        app._rewind_in_progress = False
