"""Template profile: a starting point matching the BrainForge starter vault
(github.com/seanpoyner/brainforge). Copy this file, rename it, and tune every
constant to your own corpus.

The firewall contract, in one paragraph: indexing walks ONLY the include
roots; walled patterns are never read, never embedded, and filtered again at
serving (defense in depth); exclusion matches paths and frontmatter, never
body keywords, because legitimate notes discuss excluded subjects. Tests in
tests/test_firewall.py assert both directions. Never relax them.
"""
from __future__ import annotations

OWNER = "template"
OWNER_NAME = "Your Name"

DEFAULT_VAULT_ROOT = "~/brain"
DEFAULT_EXTRA_PDFS: tuple[str, ...] = ()

# PDFs in this vault directory are classified via PAPER_META below.
PAPERS_DIR = "Docs/papers"

# Papers by canonical PDF filename stem -> (paper_num, tier, voice_recency, iso_date).
# voice_recency is NOT calendar time: it is a hand-assigned position in the
# evolution of YOUR voice (1.0 = your current register).
PAPER_META: dict[str, tuple[int, str, float, str]] = {
    "example-first-essay":  (1, "published", 0.70, "2025-01-01"),
    "example-latest-essay": (2, "published", 1.00, "2026-01-01"),
}

# Tier -> weight in the geometric blend. Higher = preferred exemplar source.
TIER_WEIGHT: dict[str, float] = {
    "published": 1.00,   # finished papers and essays, the reference voice
    "email":     0.80,   # sent mail, the everyday register
    "draft":     0.70,   # working notes and essays in progress
    "assisted":  0.40,   # AI-drafted, owner-reviewed material (discounted)
}

# Default voice_recency by tier when a source has no PAPER_META entry.
DEFAULT_RECENCY: dict[str, float] = {
    "published": 0.60,
    "email":     0.90,
    "draft":     0.95,
    "assisted":  0.60,
}

# --- Walled: NEVER indexed, at any tier, ever. Path patterns only. ----------
WALLED_GLOBS = (
    "_private/*",
    "Emails/private/*",
)
# Defense in depth: any path segment matching these is walled, wherever it sits.
WALLED_SEGMENTS = ("_private",)
WALLED_SEGMENT_GLOBS: tuple[str, ...] = ()

# --- Operational noise: excluded, but not a safety wall. --------------------
OPERATIONAL_GLOBS = (
    "*.py",
    "CLAUDE.md",
)

# Include roots: (root, tier, opts). opts may carry:
#   path_glob            extra fnmatch filter on the rel path
#   frontmatter_require  {key: value} the YAML frontmatter must match
#   body_mode            "md" (default) | "email_raw" (extract ## Body,
#                        truncate quoted replies, strip signatures/boilerplate)
INCLUDE_MD_ROOTS = (
    ("Notebooks", "draft", {}),
    ("Docs/essays", "draft", {}),
    ("Reports", "assisted", {}),
    ("Emails", "email", {
        "path_glob": "*/Raw/*",                       # raw messages only;
                                                      # enrichment notes never indexed
        "frontmatter_require": {"from": "[[Your Name]]"},
        "body_mode": "email_raw",
    }),
)

TOOL_DESCRIPTION = (
    "Retrieve in-voice exemplars from the owner's writing corpus for a draft "
    "passage, to guide a voice-matched rewrite. Returns prose ranked by "
    "semantic relevance x stylometric (rhythm/punctuation/function-word) "
    "similarity x recency/tier weight: sentences shaped like the owner's about "
    "the query's topic. This is NOT fact retrieval (use DreamForge's "
    "vault_retrieve_context for facts).\n\n"
    "Args:\n"
    "  query: the draft sentence or paragraph to find exemplars for.\n"
    '  granularity: "auto" (infer from length), "sentence", or "paragraph".\n'
    "  k: number of exemplars to return.\n"
    '  mode: "hybrid" (semantic-anchored, style-reranked; default), '
    '"semantic" (topic only), or "style" (rhythm/shape only, topic-agnostic).\n\n'
    "Each exemplar carries: text, source_name, tier, paper_num, semantic_sim, "
    "style_sim, weight, score, and protected-construction flags."
)
