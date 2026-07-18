"""FastMCP server exposing voice_retrieve.

Sibling to DreamForge (facts); this serves prose exemplars for voice
matching over MCP.



Run:
  python -m voiceforge.serve_mcp                    # stdio (Claude Code type:"stdio")
  VOICEFORGE_MCP_TRANSPORT=http VOICEFORGE_MCP_PORT=8712 python -m voiceforge.serve_mcp
"""
from __future__ import annotations

import os

from fastmcp import FastMCP

from . import config
from .lint import lint as _lint
from .retrieve import retrieve as _retrieve
from .store import get_store

_cfg = config.load()
_store = get_store(_cfg)

mcp = FastMCP("VoiceForge")


@mcp.tool(description=config.PROFILE.TOOL_DESCRIPTION)
def voice_retrieve(query: str, granularity: str = "auto", k: int = 8,
                   mode: str = "hybrid") -> dict:
    return _retrieve(_cfg, _store, query, granularity=granularity, k=k, mode=mode)


@mcp.tool(description=(
    f"Lint a draft against {config.PROFILE.OWNER_NAME}'s voice rules: the "
    "owner-maintained list of banned and discouraged words, phrases, and "
    "punctuation (voice-rules.yaml in the vault). Returns every match with "
    "line, excerpt, reason, and any documented exception ('unless'). `ok` is "
    "false when any banned rule matches. Run this over every draft written on "
    "the owner's behalf before rewriting or sending."))
def voice_lint(text: str) -> dict:
    return _lint(_cfg, text)


def main():
    transport = os.environ.get("VOICEFORGE_MCP_TRANSPORT", "stdio")
    if transport == "http":
        host = os.environ.get("VOICEFORGE_MCP_HOST", "127.0.0.1")
        port = int(os.environ.get("VOICEFORGE_MCP_PORT", "8714"))
        token = os.environ.get("VOICEFORGE_MCP_TOKEN", "")
        if not token:
            mcp.run(transport="http", host=host, port=port)
            return

        # Bearer-gated variant:
        # wrap the streamable-http app so every request needs the token.
        import uvicorn
        from starlette.middleware.base import BaseHTTPMiddleware
        from starlette.responses import JSONResponse

        class _Bearer(BaseHTTPMiddleware):
            async def dispatch(self, request, call_next):
                if request.headers.get("authorization") != f"Bearer {token}":
                    return JSONResponse({"error": "unauthorized"}, status_code=401)
                return await call_next(request)

        app = mcp.http_app()
        app.add_middleware(_Bearer)
        uvicorn.run(app, host=host, port=port, log_level="info")
    else:
        mcp.run()


if __name__ == "__main__":
    main()
