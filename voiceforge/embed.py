"""Embedding stage.

Semantic vectors may come from a shared GPU, so this is wedge-safe by
construction: a health() preflight, strictly sequential single-flight batches
(no parallelism), small batches with inter-batch pacing, and latency-aware
backoff that widens pacing if the endpoint slows down. Stylometric vectors are
computed locally (no GPU). Resumable: chunks that already carry an embedding are
skipped, so a throttled/interrupted run continues where it left off.
"""
from __future__ import annotations

import time

from . import embed_client, stylometry
from .config import Config
from .models import Chunk


class WedgeGuardError(RuntimeError):
    pass


def preflight(cfg: Config, log=print) -> dict:
    e = cfg.embed
    h = embed_client.health(e.base_url, e.model, token=e.token(), expect_dim=e.dim)
    log(f"[embed] preflight {e.base_url} model={e.model}: {h}")
    return h


def embed_semantic(cfg: Config, chunks: list[Chunk], log=print) -> dict:
    """Fill ch.embedding for every chunk missing one. Wedge-safe on shared GPUs."""
    e = cfg.embed
    h = preflight(cfg, log)
    if not h["ok"]:
        raise WedgeGuardError(f"embed backend not healthy: {h['error']}")

    todo = [c for c in chunks if c.embedding is None]
    log(f"[embed] {len(todo)}/{len(chunks)} chunks need embedding "
        f"(batch={e.batch}, pacing={e.pacing_ms}ms, backoff>{e.max_latency_ms}ms)")
    if not todo:
        return {"embedded": 0, "skipped": len(chunks)}

    token = e.token()
    pacing = e.pacing_ms / 1000.0
    extra_backoff = 0.0
    done = 0
    slow_batches = 0
    t0 = time.time()

    for i in range(0, len(todo), e.batch):        # strictly sequential
        batch = todo[i:i + e.batch]
        texts = [c.text[:e.max_embed_chars] for c in batch]
        try:
            vecs, latency_ms = embed_client.embed_batch(
                e.base_url, e.model, texts, token=token,
                timeout=e.timeout_s, retries=e.retries)
        except embed_client.EmbedBadRequest as ex:
            # skip the whole batch's bad content item-by-item rather than die
            log(f"[embed] bad batch at {i}: {ex}; retrying item-by-item")
            vecs = []
            for t in texts:
                try:
                    v, _ = embed_client.embed_batch(e.base_url, e.model, [t],
                                                    token=token, timeout=e.timeout_s, retries=1)
                    vecs.append(v[0])
                except embed_client.EmbedError:
                    vecs.append(None)
            latency_ms = 0.0
        for c, v in zip(batch, vecs):
            c.embedding = v
        done += sum(1 for v in vecs if v is not None)

        # latency-aware backoff: if the backend slows, widen the gap and yield the GPU.
        if latency_ms and latency_ms > e.max_latency_ms:
            slow_batches += 1
            extra_backoff = min(extra_backoff + 0.25, 5.0)
            log(f"[embed] backend latency {latency_ms:.0f}ms > {e.max_latency_ms}ms; "
                f"backing off +{extra_backoff:.2f}s")
        elif extra_backoff > 0 and latency_ms and latency_ms < e.max_latency_ms * 0.5:
            extra_backoff = max(0.0, extra_backoff - 0.25)   # recover when it frees up

        if (i // e.batch) % 20 == 0:
            rate = done / max(0.1, time.time() - t0)
            log(f"[embed] {done}/{len(todo)} ({rate:.0f}/s)")

        sleep = pacing + extra_backoff
        if sleep > 0:
            time.sleep(sleep)

    stats = {"embedded": done, "skipped": len(chunks) - len(todo),
             "slow_batches": slow_batches, "seconds": round(time.time() - t0, 1)}
    log(f"[embed] semantic done: {stats}")
    return stats


def compute_style(chunks: list[Chunk], log=print) -> None:
    """Local stylometric feature vectors. No GPU."""
    for c in chunks:
        c.style = stylometry.style_vector(c.text)
        c.style_names = stylometry.STYLE_FEATURE_NAMES
    log(f"[embed] computed style vectors for {len(chunks)} chunks "
        f"(dim {stylometry.STYLE_DIM})")
