"""Embedding client for an Ollama-compatible /api/embed backend.

Adapted from DreamForge's graph/embed_client.py. Stdlib urllib only,
so no extra dependency and it runs anywhere. Additions for VoiceForge:
  - optional Authorization: Bearer header (Ollama Cloud / LiteLLM)
  - a health() probe used as the wedge-safety preflight
  - embed_batch returns (vectors, latency_ms) so the caller can back off when a
    shared GPU starts to slow down.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request


class EmbedError(RuntimeError):
    pass


class EmbedBadRequest(EmbedError):
    """A 4xx from the embed endpoint: malformed/oversized input. Not retryable."""


def _headers(token: str) -> dict:
    h = {"Content-Type": "application/json"}
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


def embed_batch(
    base_url: str,
    model: str,
    texts: list[str],
    token: str = "",
    timeout: int = 120,
    retries: int = 3,
) -> tuple[list[list[float]], float]:
    """Embed a batch. Returns (embeddings, latency_ms). Retries with backoff on
    transient errors; 4xx raises EmbedBadRequest (retrying the same body fails
    the same way)."""
    if not texts:
        return [], 0.0
    url = base_url.rstrip("/") + "/api/embed"
    body = json.dumps({"model": model, "input": texts}).encode()
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=body, headers=_headers(token))
            t0 = time.time()
            with urllib.request.urlopen(req, timeout=timeout) as r:
                d = json.loads(r.read().decode())
            latency_ms = (time.time() - t0) * 1000.0
            embs = d.get("embeddings")
            if not embs or len(embs) != len(texts):
                raise EmbedError(f"expected {len(texts)} embeddings, got {len(embs or [])}")
            return embs, latency_ms
        except urllib.error.HTTPError as e:
            if 400 <= e.code < 500:
                raise EmbedBadRequest(f"HTTP {e.code} on batch of {len(texts)}") from e
            last = e
            time.sleep(2 * (attempt + 1))
        except (urllib.error.URLError, TimeoutError, EmbedError) as e:
            last = e
            time.sleep(2 * (attempt + 1))
    raise EmbedError(f"embed failed after {retries} retries: {last}")


def health(base_url: str, model: str, token: str = "", timeout: int = 20,
           expect_dim: int | None = None) -> dict:
    """Wedge-safe preflight: one tiny embed. Returns
    {ok, dim, latency_ms, error}. Never raises."""
    try:
        vecs, latency_ms = embed_batch(base_url, model, ["VoiceForge health check"],
                                       token=token, timeout=timeout, retries=1)
        dim = len(vecs[0]) if vecs else 0
        ok = bool(dim) and (expect_dim is None or dim == expect_dim)
        return {"ok": ok, "dim": dim, "latency_ms": round(latency_ms, 1),
                "error": None if ok else f"unexpected dim {dim} (want {expect_dim})"}
    except Exception as e:  # noqa: BLE001 - health must never raise
        return {"ok": False, "dim": 0, "latency_ms": None,
                "error": f"{type(e).__name__}: {e}"}
