"""Zero-dependency standard MCP (Model Context Protocol) stdio server for KyMem."""

from __future__ import annotations

from kymem.mcp.server import (
    SUPPORTED_PROTOCOL_VERSIONS,
    TOOL_DEFINITIONS,
    McpStdioServer,
    run_mcp_stdio,
)

__all__ = [
    "SUPPORTED_PROTOCOL_VERSIONS",
    "TOOL_DEFINITIONS",
    "McpStdioServer",
    "run_mcp_stdio",
]
