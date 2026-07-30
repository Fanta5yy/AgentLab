"""Post-compaction durable state restoration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from agentlab.session_runtime import SessionRuntime


@dataclass(frozen=True, slots=True)
class ReinjectionSource:
    """One durable context source that is rebuilt after a compact boundary."""

    name: str
    budget_tokens: int
    loader: Callable[[], Any]


@dataclass(slots=True)
class PostCompactStateRestorer:
    session: SessionRuntime
    sources: tuple[ReinjectionSource, ...] = ()
    warnings: list[str] = field(default_factory=list)
    diagnostics: list[dict[str, Any]] = field(default_factory=list)

    def restore(self) -> list[dict[str, Any]]:
        injections: list[dict[str, Any]] = []
        # Keep source order and budgets explicit. The next ContextManager
        # request owns the actual prompt construction; restore probes every
        # source so a durable boundary can report a missing plan, tool state,
        # or runtime snapshot without rolling the boundary back.
        sources = self.sources or (
            ReinjectionSource("plan_and_tasks", 12_000, self.session.context_injections),
        )
        for source in sources:
            try:
                value = source.loader()
                self.diagnostics.append(
                    {
                        "source": source.name,
                        "budget_tokens": source.budget_tokens,
                        "available": bool(value),
                    }
                )
                if value:
                    if isinstance(value, list):
                        injections.extend(dict(item) for item in value if isinstance(item, dict))
            except Exception as exc:
                self.warnings.append(f"{source.name}: {exc}")
        return injections
