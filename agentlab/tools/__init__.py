"""Built-in tool public API without eager registry imports.

Core services import narrow helper modules such as ``tools.patch_format``.  Loading
the registry here would recreate the shell/filesystem dependency cycle.
"""

from agentlab.tools.base import Tool, ToolResult, ToolStatus

__all__ = ["Tool", "ToolRegistry", "ToolResult", "ToolStatus", "create_default_registry"]


def __getattr__(name: str):
    if name in {"ToolRegistry", "create_default_registry"}:
        from agentlab.tools.registry import ToolRegistry, create_default_registry

        return {"ToolRegistry": ToolRegistry, "create_default_registry": create_default_registry}[name]
    raise AttributeError(name)
