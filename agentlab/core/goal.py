"""Small, durable goal controller kept outside the ordinary agent loop.

Goals are deliberately not tasks: a goal describes the condition that ends a
multi-turn run, while tasks remain the execution ledger chosen by the leader.
"""

from __future__ import annotations

import inspect
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Awaitable, Callable
from uuid import uuid4
from datetime import timedelta

from agentlab.providers.base import complete_with_retry


class GoalStatus(StrEnum):
    ACTIVE = "active"
    ACHIEVED = "achieved"
    IMPOSSIBLE = "impossible"
    CLEARED = "cleared"
    ERROR_CLEARED = "error_cleared"


class GoalVerdict(StrEnum):
    MET = "met"
    NOT_YET = "not_yet"
    IMPOSSIBLE = "impossible"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(slots=True)
class GoalState:
    goal_id: str
    condition: str
    status: GoalStatus = GoalStatus.ACTIVE
    started_at: str = ""
    evaluated_turns: int = 0
    token_spend: int = 0
    last_verdict: GoalVerdict | None = None
    last_reason: str = ""
    last_evaluated_at: str = ""
    checkin_interval_minutes: int = 30
    idle_checkins_since_prompt: int = 0

    def __post_init__(self) -> None:
        self.condition = self.condition.strip()
        if not self.condition or len(self.condition) > 4000:
            raise ValueError("Goal condition must contain 1-4000 characters")
        if not self.started_at:
            self.started_at = _now()

    @property
    def active(self) -> bool:
        return self.status == GoalStatus.ACTIVE

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["status"] = self.status.value
        value["last_verdict"] = self.last_verdict.value if self.last_verdict else ""
        return value

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "GoalState":
        status = GoalStatus(str(value.get("status") or GoalStatus.ACTIVE.value))
        raw_verdict = str(value.get("last_verdict") or "")
        verdict = GoalVerdict(raw_verdict) if raw_verdict else None
        return cls(
            goal_id=str(value.get("goal_id") or value.get("goalId") or ""),
            condition=str(value.get("condition") or ""),
            status=status,
            started_at=str(value.get("started_at") or value.get("startedAt") or ""),
            evaluated_turns=int(value.get("evaluated_turns") or value.get("evaluatedTurns") or 0),
            token_spend=int(value.get("token_spend") or value.get("tokenSpend") or 0),
            last_verdict=verdict,
            last_reason=str(value.get("last_reason") or value.get("lastReason") or ""),
            last_evaluated_at=str(value.get("last_evaluated_at") or value.get("lastEvaluatedAt") or ""),
            checkin_interval_minutes=max(1, int(value.get("checkin_interval_minutes") or 30)),
            idle_checkins_since_prompt=int(value.get("idle_checkins_since_prompt") or 0),
        )


class GoalEvaluator:
    """Evaluate only transcript evidence, with no tool access."""

    def __init__(self, provider: Any | None = None, *, model: str = "", judge: Callable[..., Any] | None = None) -> None:
        self.provider = provider
        self.model = model
        self.judge = judge
        self.last_usage = None
        self.last_attempts = 0
        self.last_duration_ms = 0

    async def evaluate(self, condition: str, evidence: list[dict[str, Any]], *, attempt_callback=None, deadline_monotonic: float | None = None) -> tuple[GoalVerdict, str, int]:
        if self.judge is not None:
            value = self.judge(condition, evidence)
            value = await value if inspect.isawaitable(value) else value
            self.last_usage = None
            self.last_attempts = 0
            self.last_duration_ms = 0
            return self._parse(value)
        if self.provider is None:
            raise RuntimeError("Goal evaluator requires a judge or provider")
        prompt = (
            "Judge whether the goal condition is satisfied using only the supplied transcript evidence. "
            "Do not infer unshown file contents and do not call tools. Return exactly one of met, not_yet, impossible "
            "on the first line, followed by one short reason.\n\n"
            f"GOAL:\n{condition}\n\nEVIDENCE:\n{self._evidence_text(evidence)}"
        )
        self.last_attempts = 0
        self.last_duration_ms = 0

        async def tracked_attempt(attempt) -> None:
            if attempt.status != "started":
                self.last_attempts = max(self.last_attempts, attempt.attempt)
                self.last_duration_ms += max(0, attempt.duration_ms)
            if attempt_callback is not None:
                await attempt_callback(attempt)

        response = await complete_with_retry(
            lambda: self.provider.complete_with_config(
                messages=[{"role": "system", "content": "You are a fast, tool-free goal evaluator."}, {"role": "user", "content": prompt}],
                tools=[],
                model=self.model,
                run_config=None,
            ),
            on_attempt=tracked_attempt,
            deadline_monotonic=deadline_monotonic,
        )
        usage = getattr(response, "usage", None)
        self.last_usage = usage
        tokens = int(getattr(usage, "input_tokens", 0) or 0) + int(getattr(usage, "output_tokens", 0) or 0)
        verdict, reason, _ = self._parse(response.content)
        return verdict, reason, tokens

    @staticmethod
    def _evidence_text(evidence: list[dict[str, Any]]) -> str:
        lines: list[str] = []
        for item in evidence[-80:]:
            role = str(item.get("role") or item.get("type") or "event")
            content = str(item.get("content") or item.get("summary") or "")
            if content:
                lines.append(f"[{role}] {content[:4000]}")
        return "\n".join(lines) or "(no evidence)"

    @staticmethod
    def _parse(value: Any) -> tuple[GoalVerdict, str, int]:
        text = str(getattr(value, "content", value) or "").strip()
        first, _, rest = text.partition("\n")
        token = first.strip().lower().strip("`* .:")
        for candidate in GoalVerdict:
            if token == candidate.value or token.startswith(candidate.value + " "):
                return candidate, rest.strip() or first.strip(), 0
        raise ValueError("Goal evaluator returned an invalid verdict; expected met, not_yet, or impossible")


@dataclass(slots=True)
class GoalController:
    state: GoalState | None = None
    max_idle_checkins: int = 3

    def set(self, condition: str) -> GoalState:
        self.state = GoalState(goal_id=f"goal-{uuid4().hex[:12]}", condition=condition)
        return self.state

    def clear(self, *, error: bool = False, reason: str = "") -> GoalState | None:
        if self.state is None:
            return None
        self.state.status = GoalStatus.ERROR_CLEARED if error else GoalStatus.CLEARED
        self.state.last_reason = reason
        return self.state

    async def evaluate(self, evaluator: GoalEvaluator, evidence: list[dict[str, Any]]) -> tuple[GoalVerdict, GoalState]:
        if self.state is None or not self.state.active:
            raise RuntimeError("No active goal")
        verdict, reason, tokens = await evaluator.evaluate(self.state.condition, evidence)
        self.state.evaluated_turns += 1
        self.state.token_spend += tokens
        self.state.last_verdict = verdict
        self.state.last_reason = reason
        self.state.last_evaluated_at = _now()
        if verdict == GoalVerdict.MET:
            self.state.status = GoalStatus.ACHIEVED
        elif verdict == GoalVerdict.IMPOSSIBLE:
            self.state.status = GoalStatus.IMPOSSIBLE
        return verdict, self.state

    def continuation_directive(self) -> str:
        if self.state is None or not self.state.active:
            return ""
        return (
            "Continue working toward the active Goal. Use the existing transcript as evidence, make durable progress, "
            "and stop only when the condition is met or genuinely impossible.\n"
            f"Goal: {self.state.condition}\nLatest evaluator reason: {self.state.last_reason}"
        )

    def checkin_due(self, elapsed_minutes: float) -> bool:
        state = self.state
        return bool(state and state.active and elapsed_minutes >= state.checkin_interval_minutes and state.idle_checkins_since_prompt < self.max_idle_checkins)

    def record_checkin(self) -> GoalState | None:
        if self.state is None:
            return None
        self.state.idle_checkins_since_prompt += 1
        self.state.checkin_interval_minutes *= 2
        return self.state


@dataclass(slots=True)
class GoalSupervisor:
    """Event-driven wrapper for GoalController used by autonomous runtimes."""

    controller: GoalController = field(default_factory=GoalController)
    last_progress_at: datetime | None = None
    no_progress_events: int = 0

    def set_goal(self, condition: str) -> GoalState:
        state = self.controller.set(condition)
        self.last_progress_at = datetime.now(timezone.utc)
        self.no_progress_events = 0
        return state

    def record_progress(self) -> None:
        self.last_progress_at = datetime.now(timezone.utc)
        self.no_progress_events = 0

    def record_no_progress(self) -> None:
        self.no_progress_events += 1

    def checkin_due(self, *, now: datetime | None = None) -> bool:
        state = self.controller.state
        if state is None or not state.active:
            return False
        now = now or datetime.now(timezone.utc)
        try:
            started = datetime.fromisoformat(state.started_at)
        except (TypeError, ValueError):
            started = now
        reference = self.last_progress_at or started
        return now - reference >= timedelta(minutes=state.checkin_interval_minutes)

    async def evaluate_if_due(self, evaluator: GoalEvaluator, evidence: list[dict[str, Any]], *, force: bool = False) -> tuple[GoalVerdict, GoalState] | None:
        if self.controller.state is None or not self.controller.state.active:
            return None
        if not force and not self.checkin_due():
            return None
        result = await self.controller.evaluate(evaluator, evidence[-40:])
        self.controller.record_checkin()
        return result
