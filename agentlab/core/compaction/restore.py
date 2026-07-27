"""Post-compaction durable state restoration."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agentlab.session_runtime import SessionRuntime


@dataclass(slots=True)
class PostCompactStateRestorer:
    session: SessionRuntime
    warnings: list[str] = field(default_factory=list)

    def restore(self) -> list[dict[str, Any]]:
        injections: list[dict[str, Any]] = []
        # Keep the order stable so a compacted request is reconstructed with
        # the same precedence as a fresh session.  ContextManager supplies the
        # workspace instructions and runtime snapshots; this restorer handles
        # durable/session-owned state and optional provider integrations.
        sources = (
            ("project_instructions", getattr(self.session, "project_context_injections", None)),
            ("plan_and_tasks", getattr(self.session, "context_injections", None)),
            ("mcp", getattr(self.session, "mcp_context_injections", None)),
            ("tools", getattr(self.session, "tool_context_injections", None)),
            ("agents", getattr(self.session, "agent_context_injections", None)),
            ("skills", getattr(self.session, "skill_context_injections", None)),
            ("permissions", getattr(self.session, "permission_context_injections", None)),
        )
        for name, source in sources:
            if source is None:
                continue
            try:
                value = source()
                if value:
                    injections.extend(dict(item) for item in value if isinstance(item, dict))
            except Exception as exc:
                self.warnings.append(f"{name}: {exc}")
        return injections
