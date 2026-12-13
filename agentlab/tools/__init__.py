"""Built-in tool public API without eager registry imports.

Tool implementations depend on the base types. Only load the registry and
the concrete tool set when a caller explicitly requests them.
"""

from agentlab.tools.base import Tool, ToolResult, ToolStatus

__all__ = ["Tool", "ToolRegistry", "ToolResult", "ToolStatus", "create_default_registry"]


def __getattr__(name: str):
    if name == "ToolRegistry":
        from agentlab.tools.registry import ToolRegistry
        return ToolRegistry
    if name == "create_default_registry":
        from agentlab.tools.defaults import create_default_registry
        return create_default_registry
    raise AttributeError(name)
