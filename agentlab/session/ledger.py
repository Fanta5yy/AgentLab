"""识别中断的工具调用与运行，按用户轮次归并账本。"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from agentlab.session.session import SessionRuntime


def repair_interrupted_tool_uses(session: SessionRuntime) -> None:
    pending: dict[str, str] = {}
    for entry in session.reader.active_entries(repair=True):
        if entry.type != "message":
            continue
        message = entry.payload
        if message.get("role") == "assistant":
            for call in message.get("tool_calls", []) or []:
                function = dict(call.get("function") or {})
                call_id = str(call.get("id") or "")
                if call_id:
                    pending[call_id] = str(function.get("name") or "unknown")
        elif message.get("role") == "tool":
            pending.pop(str(message.get("tool_call_id") or ""), None)
    for call_id, name in pending.items():
        session.append_message(
            {
                "role": "tool",
                "tool_call_id": call_id,
                "name": name,
                "content": "Tool execution was interrupted before a durable result was recorded. The tool was not retried.",
                "metadata": {"synthetic": True, "source": "interrupted_tool_use", "is_error": True},
            },
            force_fsync=True,
        )


def repair_interrupted_runs(session: SessionRuntime) -> None:
    """Close run-ledger attempts left open by a process crash.

    This is a recovery marker only. It never schedules work; a later user
    prompt is required to create a new turn.
    """

    entries = session.reader.logical_entries(repair=True)
    started: dict[str, dict[str, Any]] = {}
    terminal: set[str] = set()
    for entry in entries:
        if entry.type == "run_started":
            run_id = str(entry.payload.get("run_id") or "")
            if run_id:
                started[run_id] = dict(entry.payload)
            continue
        if entry.type in {"run_finished", "run_paused", "run_interrupted"}:
            run_id = str(entry.payload.get("run_id") or "")
            if run_id:
                terminal.add(run_id)
            continue
        if entry.type == "session_metadata" and entry.payload.get("kind") == "runtime_event":
            event = str(entry.payload.get("event") or "")
            run_id = str(entry.payload.get("run_id") or "")
            if event == "run_started" and run_id:
                started[run_id] = dict(entry.payload)
            elif event in {"run_finished", "run_paused", "run_interrupted", "run_failed", "run_cancelled"} and run_id:
                terminal.add(run_id)
    for run_id, payload in started.items():
        if run_id in terminal:
            continue
        session.append_run_ledger_event(
            "run_interrupted",
            {
                "run_id": run_id,
                "turn_id": str(payload.get("turn_id") or ""),
                "reason": "process ended before the run reached a durable terminal event",
            },
            force_fsync=True,
        )


def run_ledger_snapshot(session: SessionRuntime, turn_id: str = "") -> dict[str, Any]:
    """Replay v11 facts into a prompt/UI projection.

    Checkpoints are useful diagnostics but deliberately not used as input:
    an interrupted write must not make a stale aggregate authoritative.
    """

    entries = [
        entry for entry in session.reader.logical_entries(repair=True) if entry.type in session.RUN_LEDGER_EVENTS
    ]
    if not entries:
        return {}
    if not turn_id:
        starts = [entry for entry in entries if entry.type == "run_started" and entry.payload.get("turn_id")]
        turn_id = str(starts[-1].payload.get("turn_id") or "") if starts else ""
    facts = [entry for entry in entries if str(entry.payload.get("turn_id") or "") == turn_id]
    if not facts:
        return {}

    usage = {
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "cost_usd": 0.0,
        "provider_attempts": 0,
        "retry_attempts": 0,
        "wall_time_ms": 0,
        "usage_known": True,
        "auxiliary_calls": 0,
    }
    run_ids: list[str] = []
    started_tools: set[tuple[str, str]] = set()
    counted_attempts: set[tuple[str, str, int, str]] = set()
    model_calls = tool_steps = continuations = 0
    latest_terminal = None
    last_attempt: dict[str, Any] = {}
    goal: dict[str, Any] = {}

    def add_usage(value: Any, *, required: bool = True) -> None:
        if not isinstance(value, dict):
            if required:
                usage["usage_known"] = False
            return
        input_tokens = int(value.get("input_tokens") or 0)
        output_tokens = int(value.get("output_tokens") or 0)
        usage["input_tokens"] += input_tokens
        usage["output_tokens"] += output_tokens
        usage["total_tokens"] += input_tokens + output_tokens
        usage["cost_usd"] += float(value.get("cost_usd") or 0.0)
        usage["usage_known"] = bool(usage["usage_known"]) and bool(value.get("usage_known", True))

    for entry in facts:
        payload = entry.payload
        run_id = str(payload.get("run_id") or "")
        if run_id and run_id not in run_ids:
            run_ids.append(run_id)
        if entry.type == "provider_attempt_finished":
            component = str(payload.get("component") or "main")
            attempt = int(payload.get("attempt") or 1)
            attempt_key = (run_id, component, attempt, str(payload.get("model_call") or ""))
            if attempt_key not in counted_attempts:
                counted_attempts.add(attempt_key)
                usage["provider_attempts"] += 1
                if attempt > 1:
                    usage["retry_attempts"] += 1
            usage["wall_time_ms"] += max(0, int(payload.get("duration_ms") or 0))
            last_attempt = {
                "run_id": run_id,
                "component": component,
                "status": payload.get("status"),
                "error_type": payload.get("error_type", ""),
            }
            if payload.get("status") == "success":
                if component == "main":
                    model_calls += 1
                else:
                    usage["auxiliary_calls"] += 1
                # Goal evaluation records its response usage in its own
                # durable fact, so do not mark the callback event unknown.
                if component != "goal_evaluator":
                    add_usage(payload.get("usage"))
        elif entry.type == "tool_step_started":
            started_tools.add((run_id, str(payload.get("tool_step_id") or payload.get("tool_call_id") or "")))
        elif entry.type == "tool_step_finished":
            tool_id = str(payload.get("tool_step_id") or payload.get("tool_call_id") or "")
            if (run_id, tool_id) in started_tools and str(payload.get("error_type") or "") != "tool_budget_exceeded":
                tool_steps += 1
                usage["wall_time_ms"] += max(0, int(payload.get("duration_ms") or 0))
        elif entry.type == "goal_evaluation":
            goal = {
                "verdict": payload.get("verdict"),
                "reason": payload.get("reason", ""),
                "goal_id": payload.get("goal_id", ""),
            }
            add_usage(payload.get("usage"))
            usage["auxiliary_calls"] += 1
        elif entry.type == "run_auto_continued":
            continuations = max(
                continuations,
                int(payload.get("continuation_index") or payload.get("budget_continuations") or continuations + 1),
            )
        elif entry.type in {"run_paused", "run_finished", "run_interrupted"}:
            latest_terminal = entry

    terminal_payload = latest_terminal.payload if latest_terminal is not None else {}
    return {
        "turn_id": turn_id,
        "run_ids": run_ids,
        "model_calls": model_calls,
        "tool_steps": tool_steps,
        "continuation_count": continuations,
        "stop_reason": str(terminal_payload.get("stop_reason") or terminal_payload.get("reason") or ""),
        "paused_reason": str(terminal_payload.get("reason") or ""),
        "last_attempt": last_attempt,
        "goal": goal,
        "usage": usage,
        "legacy": False,
    }
