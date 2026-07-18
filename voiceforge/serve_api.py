"""VoiceForge HTTP service: exposes /retrieve so agents (companion tools, or any
HTTP caller) can query voice exemplars WITHOUT speaking MCP. Separate service
from serve_mcp (REST endpoint
and MCP server are distinct units on distinct ports).

Private-network, bearer-gated. Reads the
DB password + API token from the environment.

Run:  python -m voiceforge.serve_api    (VOICEFORGE_API_HOST / VOICEFORGE_API_PORT / VOICEFORGE_API_TOKEN)
"""
from __future__ import annotations

import os

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

from . import config
from .lint import lint as _lint
from .retrieve import retrieve as _retrieve
from .store import get_store

app = FastAPI(title="VoiceForge", version="0.1")
_cfg = config.load()
_store = get_store(_cfg)
_TOKEN = os.environ.get("VOICEFORGE_API_TOKEN", "")


class RetrieveRequest(BaseModel):
    query: str
    granularity: str = "auto"
    k: int = 8
    mode: str = "hybrid"


def _auth(authorization: str | None) -> None:
    if _TOKEN and authorization != f"Bearer {_TOKEN}":
        raise HTTPException(status_code=401, detail="unauthorized")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "VoiceForge", "owner": config.PROFILE.OWNER}


@app.post("/retrieve")
def retrieve(req: RetrieveRequest, authorization: str | None = Header(None)) -> dict:
    _auth(authorization)
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="empty query")
    if req.mode not in ("hybrid", "semantic", "style"):
        raise HTTPException(status_code=400, detail="mode must be hybrid|semantic|style")
    if req.granularity not in ("auto", "sentence", "paragraph"):
        raise HTTPException(status_code=400, detail="granularity must be auto|sentence|paragraph")
    return _retrieve(_cfg, _store, req.query, granularity=req.granularity,
                     k=min(50, max(1, req.k)), mode=req.mode)


class LintRequest(BaseModel):
    text: str


@app.post("/lint")
def lint(req: LintRequest, authorization: str | None = Header(None)) -> dict:
    _auth(authorization)
    return _lint(_cfg, req.text)


def main() -> None:
    import uvicorn
    uvicorn.run(app,
                host=os.environ.get("VOICEFORGE_API_HOST", "127.0.0.1"),
                port=int(os.environ.get("VOICEFORGE_API_PORT", "8715")),
                log_level="info")


if __name__ == "__main__":
    main()
