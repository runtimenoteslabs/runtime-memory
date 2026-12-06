"""Runtime Memory Server Module.

This module provides server implementations for multi-agent access:
- MCP (Model Context Protocol) server for AI agent communication
- REST API server for HTTP access (optional extra ``server``)
"""

from __future__ import annotations

from typing import Any

from runtime_memory.server.mcp import (
    TOOL_SCHEMAS,
    MCPError,
    MCPErrorCode,
    MCPRequest,
    MCPResponse,
    MCPServer,
    MCPToolSchema,
    run_mcp_server,
)
from runtime_memory.server.mcp import (
    RateLimiter as MCPRateLimiter,
)

_API_EXPORTS = frozenset({
    "APIConfig",
    "ContextResponse",
    "ErrorResponse",
    "HealthResponse",
    "IngestRequest",
    "MemoryCreateRequest",
    "MemoryListResponse",
    "MemoryResponse",
    "MemoryUpdateRequest",
    "OutcomeRequest",
    "OutcomeResponse",
    "SearchRequest",
    "SearchResponse",
    "SearchResultResponse",
    "StatsResponse",
    "create_app",
    "run_server",
})


def __getattr__(name: str) -> Any:
    """Load REST/UI symbols only when asked, so MCP works without FastAPI."""
    if name in _API_EXPORTS:
        from runtime_memory.server import api as _api

        return getattr(_api, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    # MCP Types
    "MCPError",
    "MCPErrorCode",
    "MCPRequest",
    "MCPResponse",
    "MCPToolSchema",
    # MCP Server
    "MCPServer",
    "MCPRateLimiter",
    "TOOL_SCHEMAS",
    "run_mcp_server",
    # REST API (loaded lazily)
    "APIConfig",
    "create_app",
    "run_server",
    "MemoryCreateRequest",
    "MemoryUpdateRequest",
    "SearchRequest",
    "OutcomeRequest",
    "IngestRequest",
    "MemoryResponse",
    "SearchResultResponse",
    "SearchResponse",
    "MemoryListResponse",
    "ContextResponse",
    "StatsResponse",
    "HealthResponse",
    "ErrorResponse",
    "OutcomeResponse",
]
