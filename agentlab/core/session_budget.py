"""Run-scoped usage accounting and opt-in budget decisions.

The old implementation treated a session-wide counter as a hard gate. Long
interactive sessions should instead be open-ended by default: this module
records usage for diagnostics and only enforces a caller-supplied
``RunBudgetPolicy`` plus a deliberately wide liveness backstop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from agentlab.core.models import RunBackstopPolicy, RunBudgetPolicy, RunUsage, UsageInfo


def _now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True, slots=True)
class BudgetDecision:
    allowed: bool
    reason: str = ""
    kind: str = ""
    metric: str = ""
    used: int | float | None = None
    limit: int | float | None = None


@dataclass(slots=True)
class RunUsageLedger:
    """Mutable projection for one logical user turn.

    Events remain the source of truth. This object is cheap to rebuild from
    provider and tool completion events after a process restart.
    """

    policy: RunBudgetPolicy | None = None
    backstop: RunBackstopPolicy = field(default_factory=RunBackstopPolicy)
    started_at: str = ""
    provider_calls: int = 0
    model_turns: int = 0
    auxiliary_calls: int = 0
    provider_attempts: int = 0
    retry_attempts: int = 0
    tool_steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    wall_time_ms: int = 0
    usage_known: bool = True
    no_progress_windows: int = 0
    window_model_turns: int = 0
    window_tool_steps: int = 0
    window_started_at: str = ""
    progress_seen_in_window: bool = False
    paused_reason: str = ""
    paused_kind: str = ""

    def __post_init__(self) -> None:
        if not self.started_at:
            self.started_at = _now().isoformat()
        if not self.window_started_at:
            self.window_started_at = self.started_at

    @classmethod
    def from_payload(
        cls,
        payload: dict[str, Any] | None,
        *,
        policy: RunBudgetPolicy | None = None,
        backstop: RunBackstopPolicy | None = None,
    ) -> "RunUsageLedger":
        value = dict(payload or {})
        fields = cls.__dataclass_fields__
        kwargs = {name: value[name] for name in fields if name in value and name not in {"policy", "backstop"}}
        return cls(policy=policy, backstop=backstop or RunBackstopPolicy(), **kwargs)

    @property
    def usage(self) -> RunUsage:
        return RunUsage(
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            total_tokens=self.total_tokens,
            cost_usd=self.cost_usd,
            model_turns=self.model_turns,
            provider_attempts=self.provider_attempts,
            retry_attempts=self.retry_attempts,
            tool_steps=self.tool_steps,
            auxiliary_calls=self.auxiliary_calls,
            wall_time_ms=self.wall_time_ms,
            usage_known=self.usage_known,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy.to_dict() if self.policy else None,
            "backstop": {
                "max_wall_seconds": self.backstop.max_wall_seconds,
                "progress_check_turns": self.backstop.progress_check_turns,
                "progress_check_tool_steps": self.backstop.progress_check_tool_steps,
                "progress_check_interval_seconds": self.backstop.progress_check_interval_seconds,
                "max_no_progress_windows": self.backstop.max_no_progress_windows,
            },
            "started_at": self.started_at,
            "provider_calls": self.provider_calls,
            "model_turns": self.model_turns,
            "auxiliary_calls": self.auxiliary_calls,
            "provider_attempts": self.provider_attempts,
            "retry_attempts": self.retry_attempts,
            "tool_steps": self.tool_steps,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": self.cost_usd,
            "wall_time_ms": self.wall_time_ms,
            "usage_known": self.usage_known,
            "no_progress_windows": self.no_progress_windows,
            "window_model_turns": self.window_model_turns,
            "window_tool_steps": self.window_tool_steps,
            "window_started_at": self.window_started_at,
            "progress_seen_in_window": self.progress_seen_in_window,
            "paused_reason": self.paused_reason,
            "paused_kind": self.paused_kind,
        }

    def _elapsed_seconds(self, now: datetime | None = None) -> float:
        now = now or _now()
        try:
            return max(0.0, (now - datetime.fromisoformat(self.started_at)).total_seconds())
        except (TypeError, ValueError):
            return 0.0

    def _window_elapsed_seconds(self, now: datetime | None = None) -> float:
        now = now or _now()
        try:
            return max(0.0, (now - datetime.fromisoformat(self.window_started_at)).total_seconds())
        except (TypeError, ValueError):
            return 0.0

    def _decision(
        self,
        reason: str,
        kind: str,
        metric: str = "",
        used: int | float | None = None,
        limit: int | float | None = None,
    ) -> BudgetDecision:
        self.paused_reason = reason
        self.paused_kind = kind
        return BudgetDecision(False, reason, kind, metric, used, limit)

    def check(
        self,
        *,
        now: datetime | None = None,
        next_model_turns: int = 0,
        next_tool_steps: int = 0,
        require_usage: bool = False,
    ) -> BudgetDecision:
        """Check whether the next operation may start."""

        if self.paused_reason:
            return BudgetDecision(False, self.paused_reason, self.paused_kind)
        policy = self.policy
        if policy is not None:
            if policy.max_turns is not None and self.model_turns + next_model_turns > policy.max_turns:
                return self._decision("explicit model-turn budget exhausted", "explicit_budget", "max_turns", self.model_turns, policy.max_turns)
            if policy.max_tool_steps is not None and self.tool_steps + next_tool_steps > policy.max_tool_steps:
                return self._decision("explicit tool-step budget exhausted", "explicit_budget", "max_tool_steps", self.tool_steps, policy.max_tool_steps)
            if policy.max_input_tokens is not None and self.input_tokens >= policy.max_input_tokens:
                return self._decision("explicit input-token budget exhausted", "explicit_budget", "max_input_tokens", self.input_tokens, policy.max_input_tokens)
            if policy.max_output_tokens is not None and self.output_tokens >= policy.max_output_tokens:
                return self._decision("explicit output-token budget exhausted", "explicit_budget", "max_output_tokens", self.output_tokens, policy.max_output_tokens)
            if policy.max_total_tokens is not None and self.total_tokens >= policy.max_total_tokens:
                return self._decision("explicit token budget exhausted", "explicit_budget", "max_total_tokens", self.total_tokens, policy.max_total_tokens)
            if policy.max_cost_usd is not None and self.cost_usd >= policy.max_cost_usd:
                return self._decision("explicit cost budget exhausted", "explicit_budget", "max_cost_usd", self.cost_usd, policy.max_cost_usd)
            if require_usage and not self.usage_known and (
                policy.max_total_tokens is not None
                or policy.max_input_tokens is not None
                or policy.max_output_tokens is not None
                or policy.max_cost_usd is not None
            ):
                return self._decision("provider usage is unavailable for the configured budget", "measurement_unavailable")
        deadline = self.backstop.max_wall_seconds
        if policy is not None and policy.max_wall_seconds is not None:
            deadline = min(deadline, policy.max_wall_seconds)
        if self._elapsed_seconds(now) >= deadline:
            explicit = policy is not None and policy.max_wall_seconds is not None and policy.max_wall_seconds <= self.backstop.max_wall_seconds
            kind = "explicit_budget" if explicit else "backstop"
            reason = "explicit wall-time budget exhausted" if explicit else "run backstop wall-clock deadline reached"
            return self._decision(reason, kind, "max_wall_seconds", self._elapsed_seconds(now), deadline)
        self._close_progress_window_if_due(now=now)
        if self.no_progress_windows >= self.backstop.max_no_progress_windows:
            return self._decision("consecutive progress windows made no durable progress", "backstop", "no_progress_windows", self.no_progress_windows, self.backstop.max_no_progress_windows)
        return BudgetDecision(True)

    def can_dispatch(self, *, now: datetime | None = None) -> BudgetDecision:
        """Compatibility method; never applies a session-wide default gate."""

        return self.check(now=now)

    def record_provider_usage(
        self,
        usage: UsageInfo | None,
        *,
        model_turn: bool = False,
        auxiliary: bool = False,
        attempts: int = 1,
        retries: int = 0,
        duration_ms: int = 0,
    ) -> BudgetDecision:
        self.provider_calls += 1
        self.model_turns += 1 if model_turn else 0
        self.auxiliary_calls += 1 if auxiliary else 0
        self.provider_attempts += max(0, attempts)
        self.retry_attempts += max(0, retries)
        self.window_model_turns += 1 if model_turn else 0
        self.wall_time_ms += max(0, duration_ms)
        if usage is None:
            self.usage_known = False
        else:
            self.input_tokens += usage.input_tokens
            self.output_tokens += usage.output_tokens
            self.total_tokens += usage.input_tokens + usage.output_tokens
            self.cost_usd += usage.cost_usd
            self.usage_known = self.usage_known and usage.usage_known
        return self.check(require_usage=True)

    def record_tool_step(self, *, progress: bool = False, duration_ms: int = 0, count: int = 1) -> BudgetDecision:
        amount = max(0, count)
        self.tool_steps += amount
        self.window_tool_steps += amount
        self.wall_time_ms += max(0, duration_ms)
        if progress:
            self.mark_progress()
        return self.check()

    def mark_progress(self) -> None:
        self.progress_seen_in_window = True
        self.no_progress_windows = 0
        self.window_model_turns = 0
        self.window_tool_steps = 0
        self.window_started_at = _now().isoformat()
        if self.paused_kind == "backstop" and self.paused_reason == "consecutive progress windows made no durable progress":
            self.paused_reason = ""
            self.paused_kind = ""

    def _close_progress_window_if_due(self, *, now: datetime | None = None) -> None:
        if self.progress_seen_in_window:
            self.no_progress_windows = 0
            self.progress_seen_in_window = False
            self.window_model_turns = 0
            self.window_tool_steps = 0
            self.window_started_at = (now or _now()).isoformat()
            return
        if (
            self.window_model_turns < self.backstop.progress_check_turns
            and self.window_tool_steps < self.backstop.progress_check_tool_steps
            and self._window_elapsed_seconds(now) < self.backstop.progress_check_interval_seconds
        ):
            return
        self.no_progress_windows += 1
        self.window_model_turns = 0
        self.window_tool_steps = 0
        self.window_started_at = (now or _now()).isoformat()

    def record_usage(
        self,
        usage: Any | None = None,
        *,
        provider_calls: int = 1,
        tool_steps: int = 0,
        progress: bool = False,
    ) -> BudgetDecision:
        """Legacy boundary adapter for a complete AgentRunResult."""

        self.provider_calls += max(0, provider_calls)
        self.model_turns += max(0, provider_calls)
        self.tool_steps += max(0, tool_steps)
        if usage is None:
            self.usage_known = False
        else:
            self.input_tokens += int(getattr(usage, "input_tokens", 0) or 0)
            self.output_tokens += int(getattr(usage, "output_tokens", 0) or 0)
            self.total_tokens += int(getattr(usage, "input_tokens", 0) or 0) + int(getattr(usage, "output_tokens", 0) or 0)
            self.cost_usd += float(getattr(usage, "cost_usd", 0.0) or 0.0)
            self.usage_known = self.usage_known and bool(getattr(usage, "usage_known", True))
        self.window_model_turns += max(0, provider_calls)
        self.window_tool_steps += max(0, tool_steps)
        if progress:
            self.mark_progress()
        return self.check(require_usage=True)


class SessionBudgetController(RunUsageLedger):
    """Compatibility facade for old runtime imports.

    Legacy snapshots are diagnostic data only; they never become a live
    session-wide policy after restart.
    """

    @classmethod
    def from_payload(cls, payload: dict[str, Any] | None, **limits: Any) -> "SessionBudgetController":
        value = dict(payload or {})
        return cls(
            policy=None,
            started_at=str(value.get("started_at") or ""),
            provider_calls=int(value.get("provider_calls") or 0),
            model_turns=int(value.get("model_turns") or value.get("provider_calls") or 0),
            tool_steps=int(value.get("tool_steps") or 0),
            input_tokens=int(value.get("input_tokens") or 0),
            output_tokens=int(value.get("output_tokens") or 0),
            total_tokens=int(value.get("total_tokens") or (int(value.get("input_tokens") or 0) + int(value.get("output_tokens") or 0))),
            cost_usd=float(value.get("cost_usd") or 0.0),
            no_progress_windows=int(value.get("no_progress_windows") or value.get("no_progress") or 0),
            paused_reason="",
            paused_kind="",
        )
