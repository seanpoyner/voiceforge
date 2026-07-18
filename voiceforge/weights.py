"""Per-chunk weighting. Geometric blend adapted from DreamForge's graph/weights.py
SalienceWeights, reduced to the two axes that matter for voice exemplars:

    weight = (voice_recency ** recency_exp) * (tier_weight ** tier_exp)

Recency favors the current voice (papers 08-09, active drafts) because the voice
evolves monotonically; tier favors published prose over drafts over inbox essays.
No PageRank/Leiden/graph -- the voice corpus is not a citation graph.
"""
from __future__ import annotations

from .config import Config, TIER_WEIGHT
from .models import Chunk


def chunk_weight(cfg: Config, ch: Chunk) -> float:
    w = cfg.weights
    recency = max(w.floor, ch.voice_recency)
    tier = max(w.floor, TIER_WEIGHT.get(ch.tier, 0.4))
    return (recency ** w.recency_exp) * (tier ** w.tier_exp)


def apply_weights(cfg: Config, chunks: list[Chunk]) -> None:
    for ch in chunks:
        ch.weight = chunk_weight(cfg, ch)
