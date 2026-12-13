"""Full compact contract shared by the agent loop and tests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Awaitable, Callable


@dataclass(slots=True)
class FullCompactor:
    """Adapter around the mandatory model-summary callback.

    The provider-specific call remains owned by CodingAgent so permission,
    model-call budgets, and overflow classification stay in one place.
    """

    summarize: Callable[[str], Awaitable[str]]

    async def compact(self, focus: str = "") -> str:
        summary = (await self.summarize(focus)).strip()
        if not summary:
            raise RuntimeError("full compact returned an empty summary")
        return summary


__all__ = ["FullCompactor"]
