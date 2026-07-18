"""Firewall: resolve exactly which corpus files may be indexed.

HARD CONSTRAINT. Walled content (categories the owner excludes
personas; Sean: personal-admin email) must never be embedded -- we use an
ALLOWLIST (walk only permitted roots) plus path-based walled exclusions and a
defense-in-depth is_walled() check. We never match on file *body* keywords,
because legitimate files discuss walled subjects and would false-positive.

All owner-specific rules come from the active profile (config.PROFILE):
walled/operational globs, include roots (optionally with a path_glob filter,
a frontmatter_require predicate, and a body_mode extraction directive), the
papers directory, and PAPER_META.
"""
from __future__ import annotations

import fnmatch
import os
import re
from dataclasses import dataclass

from .config import Config, PAPER_META, DEFAULT_RECENCY, PROFILE


@dataclass(frozen=True)
class SourceFile:
    abs_path: str
    rel_path: str          # forward-slash, relative to vault_root ("" for extra PDFs)
    kind: str              # "pdf" | "md"
    tier: str
    voice_recency: float
    iso_date: str | None
    paper_num: int | None
    body_mode: str = "md"  # "md" | "email_raw" — how ingest extracts the text


def _rel(vault_root: str, abs_path: str) -> str:
    return os.path.relpath(abs_path, vault_root).replace("\\", "/")


def is_walled(rel_path: str) -> bool:
    """Defense-in-depth walled check on a forward-slash relative path."""
    p = rel_path.replace("\\", "/")
    segments = p.split("/")
    if any(seg.startswith(".") for seg in segments):   # dotfolders
        return True
    for seg in segments:
        if seg in PROFILE.WALLED_SEGMENTS:
            return True
        if any(fnmatch.fnmatch(seg, g) for g in PROFILE.WALLED_SEGMENT_GLOBS):
            return True
    return any(fnmatch.fnmatch(p, g) for g in PROFILE.WALLED_GLOBS)


def _is_operational(rel_path: str) -> bool:
    p = rel_path.replace("\\", "/")
    return any(fnmatch.fnmatch(p, g) for g in PROFILE.OPERATIONAL_GLOBS)


def _frontmatter_matches(abs_path: str, require: dict[str, str]) -> bool:
    """True when the file's YAML frontmatter contains every key: value pair.
    Light line-based parse (no yaml dep); values may be quoted."""
    try:
        with open(abs_path, "r", encoding="utf-8", errors="replace") as f:
            head = f.read(2048)
    except OSError:
        return False
    if not head.startswith("---"):
        return False
    end = head.find("\n---", 3)
    if end < 0:
        return False
    block = head[3:end]
    for key, want in require.items():
        m = re.search(rf'^{re.escape(key)}:\s*"?(.*?)"?\s*$', block, re.MULTILINE)
        if not m or m.group(1) != want:
            return False
    return True


def _match_md_rule(rel: str) -> tuple[str, dict] | None:
    """First include-root rule whose root prefixes `rel` and whose filters pass
    (path_glob only — frontmatter needs the abs path and is checked by callers).
    Returns (tier, opts) or None."""
    p = rel.replace("\\", "/")
    for entry in PROFILE.INCLUDE_MD_ROOTS:
        root, tier = entry[0], entry[1]
        opts = entry[2] if len(entry) > 2 else {}
        if not (p == root or p.startswith(root.rstrip("/") + "/")):
            continue
        glob = opts.get("path_glob")
        if glob and not fnmatch.fnmatch(p, glob):
            continue
        return tier, opts
    return None


def _paper_source(vault_root: str, abs_path: str) -> SourceFile | None:
    stem = os.path.splitext(os.path.basename(abs_path))[0]
    meta = PAPER_META.get(stem)
    if not meta:
        return None
    num, tier, recency, iso = meta
    return SourceFile(abs_path=abs_path, rel_path=_rel(vault_root, abs_path),
                      kind="pdf", tier=tier, voice_recency=recency,
                      iso_date=iso, paper_num=num)


def classify_path(cfg: Config, abs_path: str) -> SourceFile | None:
    """Classify a single path the same way iter_sources would. Returns None if
    the file is walled, operational, or outside the include set. Used by the live
    watcher so a changed file passes the identical firewall."""
    root = cfg.corpus.vault_root
    abs_path = os.path.abspath(abs_path)
    if not os.path.isfile(abs_path):
        return None

    # extra PDFs (outside the vault)
    for extra in cfg.corpus.extra_pdfs:
        if extra and os.path.abspath(extra) == abs_path:
            stem = os.path.splitext(os.path.basename(abs_path))[0]
            meta = PAPER_META.get(stem)
            num, tier, recency, iso = meta if meta else (None, "published",
                                                         DEFAULT_RECENCY["published"], None)
            return SourceFile(abs_path=abs_path, rel_path="", kind="pdf", tier=tier,
                              voice_recency=recency, iso_date=iso, paper_num=num)

    # must live under the vault root
    try:
        rel = _rel(root, abs_path)
    except ValueError:
        return None
    if rel.startswith(".."):
        return None
    if is_walled(rel) or _is_operational(rel):
        return None

    low = abs_path.lower()
    if low.endswith(".pdf"):
        if rel.replace("\\", "/").startswith(PROFILE.PAPERS_DIR.rstrip("/") + "/"):
            return _paper_source(root, abs_path)
        return None
    if low.endswith(".md"):
        rule = _match_md_rule(rel)
        if not rule:
            return None
        tier, opts = rule
        require = opts.get("frontmatter_require")
        if require and not _frontmatter_matches(abs_path, require):
            return None
        return SourceFile(abs_path=abs_path, rel_path=rel, kind="md", tier=tier,
                          voice_recency=DEFAULT_RECENCY.get(tier, 0.5),
                          iso_date=None, paper_num=None,
                          body_mode=opts.get("body_mode", "md"))
    return None


def iter_sources(cfg: Config) -> list[SourceFile]:
    """The complete, firewalled corpus. Only files returned here are ever read."""
    root = cfg.corpus.vault_root
    out: list[SourceFile] = []
    seen: set[str] = set()

    # 1) Paper PDFs in the profile's papers directory.
    papers_dir = os.path.join(root, *PROFILE.PAPERS_DIR.split("/"))
    if os.path.isdir(papers_dir):
        for name in sorted(os.listdir(papers_dir)):
            if not name.lower().endswith(".pdf"):
                continue
            ab = os.path.join(papers_dir, name)
            rel = _rel(root, ab)
            if is_walled(rel):
                continue
            sf = _paper_source(root, ab)
            if sf and sf.abs_path not in seen:
                out.append(sf)
                seen.add(sf.abs_path)

    # 2) Extra PDFs outside the vault (optional).
    for ab in cfg.corpus.extra_pdfs:
        if not ab or not os.path.isfile(ab):
            continue
        stem = os.path.splitext(os.path.basename(ab))[0]
        meta = PAPER_META.get(stem)
        if meta:
            num, tier, recency, iso = meta
        else:
            num, tier, recency, iso = None, "published", DEFAULT_RECENCY["published"], None
        if ab not in seen:
            out.append(SourceFile(abs_path=ab, rel_path="", kind="pdf", tier=tier,
                                  voice_recency=recency, iso_date=iso, paper_num=num))
            seen.add(ab)

    # 3) Markdown under the include roots, firewalled + rule-filtered.
    for entry in PROFILE.INCLUDE_MD_ROOTS:
        rootname = entry[0]
        base = os.path.join(root, *rootname.split("/"))
        if not os.path.isdir(base):
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            # Prune dotfolders (and thus never descend into them).
            dirnames[:] = [d for d in dirnames if not d.startswith(".")]
            for name in sorted(filenames):
                if not name.lower().endswith(".md"):
                    continue
                ab = os.path.join(dirpath, name)
                if ab in seen:
                    continue
                rel = _rel(root, ab)
                if is_walled(rel) or _is_operational(rel):
                    continue
                rule = _match_md_rule(rel)
                if not rule:
                    continue
                tier, opts = rule
                require = opts.get("frontmatter_require")
                if require and not _frontmatter_matches(ab, require):
                    continue
                out.append(SourceFile(abs_path=ab, rel_path=rel, kind="md", tier=tier,
                                      voice_recency=DEFAULT_RECENCY.get(tier, 0.5),
                                      iso_date=None, paper_num=None,
                                      body_mode=opts.get("body_mode", "md")))
                seen.add(ab)

    return out
