"""Ingest: read the firewalled corpus and produce multi-granularity Chunks.

PDFs via PyMuPDF (fitz), markdown via file read. Each source yields sentence-
and paragraph-level chunks with full provenance metadata.
"""
from __future__ import annotations

import os

import fitz  # PyMuPDF

from . import chunk as C
from .config import Config
from .firewall import SourceFile, classify_path, iter_sources
from .models import Chunk, content_id


def _read_pdf_text(path: str) -> str:
    doc = fitz.open(path)
    try:
        return "\n".join(page.get_text() for page in doc)
    finally:
        doc.close()


def _chunks_for_source(sf: SourceFile) -> list[Chunk]:
    name = os.path.basename(sf.abs_path)
    if sf.kind == "pdf":
        raw = _read_pdf_text(sf.abs_path)
        text = C.normalize_pdf_text(raw)
        sentences = C.split_sentences(text)
        paragraphs = C.sentence_windows(sentences, n=4)   # PDFs lose blank-line structure
    else:
        with open(sf.abs_path, "r", encoding="utf-8", errors="replace") as f:
            raw = f.read()
        if sf.body_mode == "email_raw":
            raw = C.extract_email_body(raw)
        text = C.clean_md_body(raw)
        sentences = C.split_sentences(text)
        paragraphs = C.split_paragraphs(text)

    out: list[Chunk] = []

    def mk(granularity: str, items: list[str]) -> None:
        for i, t in enumerate(items):
            t = t.strip()
            if not t:
                continue
            out.append(Chunk(
                cid=content_id(granularity, t),
                source_rel=sf.rel_path,
                source_name=name,
                kind=sf.kind,
                tier=sf.tier,
                voice_recency=sf.voice_recency,
                paper_num=sf.paper_num,
                iso_date=sf.iso_date,
                granularity=granularity,
                ordinal=i,
                text=t,
            ))

    mk("sentence", sentences)
    mk("paragraph", paragraphs)
    return out


def chunks_for_path(cfg: Config, abs_path: str) -> tuple[str | None, list[Chunk]]:
    """(source_key, chunks) for one path, or (None, []) if the firewall rejects it.
    source_key is the rel_path (or basename for extra PDFs) used to scope upserts."""
    sf = classify_path(cfg, abs_path)
    if sf is None:
        return None, []
    key = sf.rel_path or os.path.basename(sf.abs_path)
    return key, _chunks_for_source(sf)


def build_chunks(cfg: Config, log=print) -> list[Chunk]:
    """The full firewalled, multi-granularity chunk set. Deduped by content id."""
    sources = iter_sources(cfg)
    log(f"[ingest] {len(sources)} firewalled sources")
    by_cid: dict[str, Chunk] = {}
    per_source_counts = []
    for sf in sources:
        try:
            chunks = _chunks_for_source(sf)
        except Exception as e:  # noqa: BLE001 - one bad file must not kill the run
            log(f"[ingest] SKIP {sf.rel_path or sf.abs_path}: {type(e).__name__}: {e}")
            continue
        per_source_counts.append((sf.rel_path or os.path.basename(sf.abs_path), len(chunks)))
        for ch in chunks:
            # content-addressed dedup: identical text across sources collapses,
            # keeping the higher-recency provenance.
            prev = by_cid.get(ch.cid)
            if prev is None or ch.voice_recency > prev.voice_recency:
                by_cid[ch.cid] = ch
    chunks = list(by_cid.values())
    n_sent = sum(1 for c in chunks if c.granularity == "sentence")
    n_para = sum(1 for c in chunks if c.granularity == "paragraph")
    log(f"[ingest] {len(chunks)} unique chunks ({n_sent} sentence, {n_para} paragraph)")
    return chunks
