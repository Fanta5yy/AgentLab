"""Cheap tool-result compaction that runs before full summarization."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from agentlab.core.models import AgentRunConfig
from agentlab.session_runtime import estimate_tokens


COMPACTABLE_TOOLS = frozenset(
    {
        "read_file",
        "Read",
        "Bash",
        "search_text",
        "Grep",
        "Glob",
        "glob_files",
        "web_search",
        "web_fetch",
        "write_file",
        "Write",
        "edit_file",
        "Edit",
        "apply_patch",
    }
)
CLEARED_MARKER = "[Old tool result content cleared]"


@dataclass(slots=True)
class MicroCompactionResult:
    cleared_message_ids: list[str] = field(default_factory=list)
    cleared_tool_call_ids: list[str] = field(default_factory=list)
    tokens_freed: int = 0
    reason: str = ""
    trigger: str = "auto"

    @property
    def changed(self) -> bool:
        return bool(self.cleared_message_ids or self.cleared_tool_call_ids)

    def payload(self) -> dict[str, Any]:
        return {
            "trigger": self.trigger,
            "phase": "pre_model",
            "reason": self.reason,
            "cleared_message_ids": list(self.cleared_message_ids),
            "cleared_tool_call_ids": list(self.cleared_tool_call_ids),
            "tokens_freed": self.tokens_freed,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }


class MicroCompactor:
    """Select old tool results for projection-time clearing.

    The transcript remains append-only.  The selected ids are persisted in a
    microcompact boundary and ContextManager applies the index-card projection
    on subsequent provider requests.
    """

    def __init__(self, run_config: AgentRunConfig) -> None:
        self.run_config = run_config

    def select(
        self,
        messages: list[dict[str, Any]],
        *,
        now: datetime | None = None,
        already_cleared: set[str] | None = None,
    ) -> MicroCompactionResult:
        already_cleared = already_cleared or set()
        candidates: list[dict[str, Any]] = []
        for message in messages:
            if message.get("role") != "tool":
                continue
            name = str(message.get("name") or (message.get("metadata") or {}).get("tool_name") or "")
            if name not in COMPACTABLE_TOOLS:
                continue
            if str(message.get("id") or message.get("tool_call_id") or "") in already_cleared:
                continue
            if message.get("metadata", {}).get("microcompact_cleared"):
                continue
            candidates.append(message)

        keep = max(0, int(self.run_config.microcompact_keep_recent))
        # ``items[:-0]`` is an empty list in Python.  Treat zero as the
        # explicit "retain nothing" configuration instead.
        clear = candidates if keep == 0 else candidates[:-keep]
        reason = "count"
        if self.run_config.time_based_microcompact_enabled:
            current = now or datetime.now(timezone.utc)
            assistants = [item for item in messages if item.get("role") == "assistant" and item.get("created_at")]
            if assistants:
                try:
                    timestamp = datetime.fromisoformat(str(assistants[-1]["created_at"]))
                    gap = (current - timestamp).total_seconds() / 60
                except (TypeError, ValueError):
                    gap = 0
                if gap >= max(1, int(self.run_config.time_based_microcompact_gap_minutes)):
                    reason = "time"
                    clear = candidates if keep == 0 else candidates[:-keep]
                else:
                    clear = []
        result = MicroCompactionResult(reason=reason)
        for message in clear:
            content = str(message.get("content") or "")
            if not content or content == CLEARED_MARKER or content.startswith("context_cleared_tool_result="):
                continue
            message_id = str(message.get("id") or message.get("tool_call_id") or "")
            if not message_id:
                continue
            result.cleared_message_ids.append(message_id)
            result.cleared_tool_call_ids.append(str(message.get("tool_call_id") or message.get("id") or ""))
            # Report net savings, including the structured index card that is
            # injected in place of the original result.
            result.tokens_freed += max(0, estimate_tokens(content) - estimate_tokens(self.index_card(message)))
        return result

    @staticmethod
    def index_card(message: dict[str, Any]) -> str:
        content = str(message.get("content") or "")
        metadata = dict(message.get("metadata") or {})
        summary = {
            "tool": message.get("name") or metadata.get("tool_name") or "",
            "tool_call_id": message.get("tool_call_id") or metadata.get("tool_call_id") or "",
            "status": content.strip().splitlines()[0][:160] if content.strip() else "",
            "chars": len(content),
            "lines": content.count("\n") + (1 if content else 0),
            "sha256": hashlib.sha256(content.encode("utf-8", errors="replace")).hexdigest()[:16],
            "artifact_ref": metadata.get("artifact_ref") or metadata.get("tool_result_path") or "",
            "files_read": metadata.get("files_read", []),
            "files_modified": metadata.get("files_modified", []),
            "note": "Older tool result cleared from active context; full content remains in the transcript or artifact store.",
        }
        return "context_cleared_tool_result=" + json.dumps(summary, ensure_ascii=False, sort_keys=True)
