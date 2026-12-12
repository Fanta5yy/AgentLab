"""Local dummy MCP server. No network, credentials, or user files."""

from mcp.server.fastmcp import FastMCP


server = FastMCP("runtime-eval")


@server.tool()
def echo(text: str) -> str:
    return text


@server.tool()
def fail() -> str:
    raise ValueError("intentional dummy MCP error")


if __name__ == "__main__":
    server.run(transport="stdio")
