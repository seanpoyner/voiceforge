"""Shared record types."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field


def content_id(granularity: str, text: str) -> str:
    """Content-addressed id -> dedup is free and the pipeline is idempotent."""
    h = hashlib.sha1(f"{granularity}|{text}".encode("utf-8")).hexdigest()
    return h[:16]


@dataclass
class Chunk:
    cid: str
    source_rel: str        # forward-slash rel path ("" for extra PDFs)
    source_name: str       # basename, always present
    kind: str              # "pdf" | "md"
    tier: str
    voice_recency: float
    paper_num: int | None
    iso_date: str | None
    granularity: str       # "paragraph" | "sentence"
    ordinal: int           # position within the source
    text: str
    # filled downstream
    embedding: list[float] | None = None
    style: list[float] | None = None
    weight: float = 1.0
    style_names: list[str] = field(default_factory=list)
