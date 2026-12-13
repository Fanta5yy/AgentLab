"""只读加载子代理历史，避免为查看详情打开第二个会话写入器。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentlab.core.models import AgentRunRecord
from agentlab.session.models import SessionEvent
from agentlab.session.session import SessionRuntime


@dataclass(slots=True)
class SubagentHistory:
    record: AgentRunRecord
    events: list[SessionEvent] = field(default_factory=list)
    result: dict[str, Any] = field(default_factory=dict)
    error: str = ""


def read_history(store: SessionRuntime, agent_id: str) -> SubagentHistory | None:
    record = store.get_agent(agent_id)
    if record is None:
        return None
    history = SubagentHistory(record)
    transcript = _reference_path(store, record.transcript_ref)
    if transcript is None or not transcript.exists():
        history.error = "Child transcript is unavailable."
    else:
        try:
            with transcript.open(encoding="utf-8") as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    raw = json.loads(line)
                    if not isinstance(raw, dict):
                        raise ValueError("Invalid transcript entry")
                    history.events.append(
                        SessionEvent(
                            str(raw.get("type") or ""),
                            dict(raw.get("payload") or {}),
                            str(raw.get("created_at") or ""),
                        )
                    )
        except (OSError, ValueError, TypeError) as exc:
            history.error = f"Child transcript could not be fully read: {str(exc) or exc.__class__.__name__}"
    result = _reference_path(store, record.result_ref)
    if result is not None and result.exists():
        try:
            value = json.loads(result.read_text(encoding="utf-8"))
            if isinstance(value, dict):
                history.result = value
        except (OSError, ValueError, TypeError):
            history.error = history.error or "Subagent result is unavailable."
    return history


def _reference_path(store: SessionRuntime, reference: str) -> Path | None:
    if not reference:
        return None
    path = Path(reference)
    if len(path.parts) == 2 and path.parts[0] == "artifacts":
        try:
            return store.artifacts.path_for(path.parts[1])
        except ValueError:
            return None
    candidate = (store.session_dir / path).resolve()
    root = store.session_dir.resolve()
    if not candidate.is_relative_to(root):
        return None
    return candidate
