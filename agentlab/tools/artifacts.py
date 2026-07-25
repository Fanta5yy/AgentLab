"""Compatibility import for artifact helpers.

The implementation lives outside ``agentlab.tools`` so shell execution can use it
without importing the tool registry through the package initializer.
"""

from agentlab.tool_artifacts import preview_with_artifact, write_tool_artifact

__all__ = ["preview_with_artifact", "write_tool_artifact"]
