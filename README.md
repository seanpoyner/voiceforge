# VoiceForge

**Retrieval by style, not topic.** VoiceForge is a live, multi-granularity
voice-exemplar index over a personal writing corpus. Given a draft passage, it
returns real passages of the owner's own prose that are *shaped like* the
draft should be, so a drafting model can imitate concrete exemplars instead of
adjectives.

![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![Status](https://img.shields.io/badge/status-personal_project-purple)

Part of the Forge family with
[LiteForge](https://github.com/seanpoyner/liteforge),
[DreamForge](https://github.com/seanpoyner/dreamforge) (its sibling: facts vs
voice), and [BrainForge](https://github.com/seanpoyner/brainforge) (the
starter vault both tools understand). The design is described in the paper
*Two Retrievals for a Personal AI*.

## Why not just embeddings

Semantic embeddings retrieve by **topic**, not **voice**. Voice is mostly
rhythm, punctuation, function-word habits, and construction. So retrieval is
**hybrid**:

1. **Semantic**: embeddings (bge-m3 by default) anchor candidates near the
   query's subject.
2. **Stylometric**: a deterministic 68-dimension style vector (sentence-length
   stats, punctuation ratios, first-person density, function-word
   frequencies, clause markers), standardized and compared by cosine. Topic
   blind; this is what carries voice.
3. **Weight**: `voice_recency^0.5 x tier^0.5`, encoding which *era* and
   *register* of the owner's voice to prefer (published > sent email >
   drafts > AI-assisted material).

Score = semantic x style x weight, gate-before-return.

## The firewall (hard safety constraint)

Indexing walks an **allowlist** of roots; walled path patterns are never read,
never embedded, and filtered again at serving. Exclusion matches paths and
frontmatter, never body keywords. Authorship purity is enforced structurally:
only raw notes whose frontmatter names the owner enter the email tier, quoted
reply chains and signatures are stripped, and assistant-written enrichment
notes are never indexed at any tier. `tests/test_firewall.py` ships running
against a bundled fixture vault; gate your deployments on a full pass, and
never relax it.

## Quickstart

```bash
git clone https://github.com/seanpoyner/brainforge ~/brain   # starter vault
git clone https://github.com/seanpoyner/voiceforge
cd voiceforge && python -m venv .venv && .venv/bin/pip install -e .

python tests/test_firewall.py                    # safety gate (bundled fixture)
python -m voiceforge.cli health                  # embed-backend preflight
python -m voiceforge.cli build --pacing-ms 40    # ingest -> embed -> style -> store
python -m voiceforge.cli query "your draft sentence" --k 8 --mode hybrid
python -m voiceforge.cli watch                   # live incremental re-index
python -m voiceforge.serve_mcp                   # MCP tool: voice_retrieve
python -m voiceforge.serve_api                   # REST endpoint (separate service)
python -m voiceforge.cli lint draft.md           # voice rules check (voice-rules.yaml)
```

`voice_lint` (also an MCP tool and REST `POST /lint`) checks any draft against
your own banned and discouraged words in `voice-rules.yaml` at the vault root:
per-match line, excerpt, reason, and documented exceptions. Retrieval answers
how you sound; the linter answers what you never say.

Then copy `voiceforge/profiles/template.py` to your own profile, point the
include roots and walled rules at your corpus, and set
`VOICEFORGE_OWNER=<yourname>`.

## Configuration

| Env | Default | Meaning |
|---|---|---|
| `VOICEFORGE_OWNER` | `template` | which profile (corpus rules) to load |
| `VOICEFORGE_VAULT_ROOT` | `~/brain` | corpus source (see BrainForge) |
| `VOICEFORGE_EMBED_URL` / `_MODEL` | `http://localhost:11434` / bge-m3 | Ollama-compatible embeddings |
| `VOICEFORGE_EMBED_BATCH` / `_PACING_MS` / `_MAX_LATENCY_MS` | 16 / 0 / 4000 | wedge-safety knobs for shared GPUs |
| `VOICEFORGE_STORE_BACKEND` | `sqlite` | `sqlite` (default) or `pg` (Postgres + pgvector) |
| `VOICEFORGE_PG_HOST` / `_PORT` / `_DB` / `_USER` / `_SCHEMA` | `127.0.0.1` / 5433 / voiceforge / voiceforge / voice | pg backend |
| `VOICEFORGE_PG_PASSWORD` | env-only | never in code |
| `VOICEFORGE_MCP_TRANSPORT` / `_HOST` / `_PORT` / `_TOKEN` | stdio / 127.0.0.1 / 8714 / empty | MCP server |
| `VOICEFORGE_API_HOST` / `_PORT` / `_TOKEN` | 127.0.0.1 / 8715 / empty | REST endpoint |

Wedge safety: bulk embedding preflights the backend, sends strictly
sequential small batches, paces between them, and backs off when latency
crosses the threshold, so a shared GPU never wedges under a corpus build.

## Contributing

1. Fork and branch. 2. The firewall semantics (allowlist, path/frontmatter
matching, never body keywords, gate-before-return) are the point; keep them
intact. 3. Add tests. 4. Conventional commits. 5. Open a PR.

## License

MIT. Copyright (c) 2026 Sean Poyner. Architecture patterns adapted with
attribution from DreamForge.
