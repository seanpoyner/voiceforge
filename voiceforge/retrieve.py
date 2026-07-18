"""Hybrid voice retrieval.

Adapts a relevance x salience scoring shape (
gate-before-return) to voice exemplars. A query passage is:
  1. embedded (semantic) and kNN'd against the corpus -> topically-near candidates
  2. each candidate scored for STYLE similarity (rhythm/punctuation/function-word
     habits) against the query
  3. ranked by semantic x style x weight, where weight favors recent (08-09) and
     published prose.
Semantic anchors relevance; style is what makes it *voice*-matching, not just
topic-matching. A style-primary mode ignores topic (match shape regardless).
"""
from __future__ import annotations

from . import embed_client, stylometry
from .config import Config
from .firewall import is_walled


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def infer_granularity(query: str) -> str:
    return "sentence" if len(query.split()) <= 25 else "paragraph"


def retrieve(cfg, store, query: str, granularity: str = "auto", k: int = 8,
             mode: str = "hybrid", w_semantic: float = 1.0, w_style: float = 1.0,
             w_weight: float = 0.5, pool: int = 40) -> dict:
    """Return top-k in-voice exemplars for a query passage.

    mode: 'hybrid' (semantic-anchored, style-reranked), 'semantic', or 'style'.
    """
    if granularity == "auto":
        granularity = infer_granularity(query)

    qstyle = stylometry.style_vector(query)

    if mode == "style":
        results = store.style_knn(qstyle, granularity, k=pool)
        for r in results:
            r["semantic_sim"] = None
            r["score"] = _clamp01((r.get("style_sim", 0.0) + 1) / 2) ** w_style \
                * (r["weight"] ** w_weight)
    else:
        e = cfg.embed
        qvec, _ = embed_client.embed_batch(e.base_url, e.model, [query],
                                           token=e.token(), timeout=e.timeout_s,
                                           retries=e.retries)
        cands = store.semantic_knn(qvec[0], granularity, k=pool)
        cids = [c["cid"] for c in cands]
        style_sims = ({} if mode == "semantic"
                      else store.style_sim_for(cids, qstyle, granularity))
        for c in cands:
            sem = _clamp01(c.get("semantic_sim", 0.0))
            sty01 = _clamp01((style_sims.get(c["cid"], 0.0) + 1) / 2)
            c["style_sim"] = style_sims.get(c["cid"])
            if mode == "semantic":
                c["score"] = (sem ** w_semantic) * (c["weight"] ** w_weight)
            else:
                c["score"] = (sem ** w_semantic) * (sty01 ** w_style) \
                    * (c["weight"] ** w_weight)
        results = cands

    # gate-before-return: nothing walled should ever be here, but never emit it.
    results = [r for r in results if not (r.get("source_rel") and is_walled(r["source_rel"]))]
    results.sort(key=lambda r: r["score"], reverse=True)
    top = results[:k]

    for r in top:
        r["protected"] = stylometry.protected_flags(r["text"])
        for key in ("semantic_sim", "style_sim", "score", "weight", "voice_recency"):
            if isinstance(r.get(key), float):
                r[key] = round(r[key], 4)

    return {
        "query": query,
        "granularity": granularity,
        "mode": mode,
        "exemplars": top,
        "meta": {"pool": pool, "returned": len(top)},
    }
