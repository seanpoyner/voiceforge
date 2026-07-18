"""Central configuration for VoiceForge.

Env-driven dataclasses, env-driven dataclasses. Nothing
secret here; the embed bearer token (Ollama Cloud / LiteLLM) is read from the
environment at call time, never stored.

The whole point of routing every environment-specific knob through here is that
a move between environments is a re-point (change env), not a rewrite:
  - corpus source: any local vault checkout (see the BrainForge starter vault)
  - embed backend: local Ollama (default) / Ollama Cloud / any OpenAI-compatible
  - store: SQLite+sqlite-vec (default) -> Postgres+pgvector (scale)
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


# --------------------------------------------------------------------------
# Owner profile: all corpus-specific constants (papers, tiers, firewall rules,
# include roots) live in voiceforge/profiles/<owner>.py, selected by
# VOICEFORGE_OWNER (default "template"). Re-exported here
# so the rest of the code keeps importing them from config.
# --------------------------------------------------------------------------
from .profiles import get_profile

PROFILE = get_profile()
PAPER_META = PROFILE.PAPER_META
TIER_WEIGHT = PROFILE.TIER_WEIGHT
DEFAULT_RECENCY = PROFILE.DEFAULT_RECENCY


def _extra_pdfs_default() -> tuple[str, ...]:
    multi = os.environ.get("VOICEFORGE_EXTRA_PDFS")
    if multi is not None:
        return tuple(p for p in multi.split(":") if p)
    if "VOICEFORGE_EXTRA_PDF" in os.environ:   # single-PDF convenience form
        single = os.environ["VOICEFORGE_EXTRA_PDF"]
        return (single,) if single else ()
    return tuple(PROFILE.DEFAULT_EXTRA_PDFS)


@dataclass(frozen=True)
class CorpusConfig:
    # The corpus vault root (see BrainForge for the expected layout).
    # Override with VOICEFORGE_VAULT_ROOT.
    vault_root: str = os.path.expanduser(_env("VOICEFORGE_VAULT_ROOT", PROFILE.DEFAULT_VAULT_ROOT))
    # Extra PDFs outside the vault (optional).
    extra_pdfs: tuple[str, ...] = field(default_factory=_extra_pdfs_default)


@dataclass(frozen=True)
class EmbedConfig:
    # Configurable Ollama-API backend (use the same model as your fact layer so
    # uses, so shared vector space). Override to Ollama Cloud / LiteLLM by env.
    base_url: str = _env("VOICEFORGE_EMBED_URL", "http://localhost:11434")
    model: str = _env("VOICEFORGE_EMBED_MODEL", "bge-m3")
    dim: int = _env_int("VOICEFORGE_EMBED_DIM", 1024)
    # Bearer token env var name (Ollama Cloud / LiteLLM). Empty => no auth header.
    token_env: str = _env("VOICEFORGE_EMBED_TOKEN_ENV", "VOICEFORGE_EMBED_TOKEN")
    # --- wedge-safety: the embed host may be a shared GPU; never monopolize it. ---
    batch: int = _env_int("VOICEFORGE_EMBED_BATCH", 16)          # small batches
    pacing_ms: int = _env_int("VOICEFORGE_EMBED_PACING_MS", 0)   # sleep between batches
    max_latency_ms: int = _env_int("VOICEFORGE_EMBED_MAX_LATENCY_MS", 4000)  # backoff trigger
    timeout_s: int = _env_int("VOICEFORGE_EMBED_TIMEOUT_S", 120)
    retries: int = _env_int("VOICEFORGE_EMBED_RETRIES", 3)
    # bge-m3 context is 8192 tokens; cap chars so a giant blob can't 400 the call.
    max_embed_chars: int = _env_int("VOICEFORGE_EMBED_MAX_CHARS", 6000)

    def token(self) -> str:
        return os.environ.get(self.token_env, "")


@dataclass(frozen=True)
class StoreConfig:
    # 'sqlite' (default) or 'pg' (Postgres+pgvector, schema 'voice').
    backend: str = _env("VOICEFORGE_STORE_BACKEND", "sqlite")
    sqlite_path: str = _env(
        "VOICEFORGE_STORE_PATH",
        os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "VoiceForge.db"),
    )
    # pg — password from env only, never in code.
    pg_host: str = _env("VOICEFORGE_PG_HOST", "127.0.0.1")
    pg_port: int = _env_int("VOICEFORGE_PG_PORT", 5433)
    pg_db: str = _env("VOICEFORGE_PG_DB", "voiceforge")
    pg_user: str = _env("VOICEFORGE_PG_USER", "voiceforge")
    pg_password_env: str = "VOICEFORGE_PG_PASSWORD"
    pg_schema: str = _env("VOICEFORGE_PG_SCHEMA", "voice")


@dataclass(frozen=True)
class WeightsConfig:
    # Geometric blend:
    #   weight = (voice_recency ** recency_exp) * (tier_weight ** tier_exp)
    recency_exp: float = _env_float("VOICEFORGE_W_RECENCY", 0.5)
    tier_exp: float = _env_float("VOICEFORGE_W_TIER", 0.5)
    floor: float = 1e-3


@dataclass(frozen=True)
class Config:
    corpus: CorpusConfig = field(default_factory=CorpusConfig)
    embed: EmbedConfig = field(default_factory=EmbedConfig)
    store: StoreConfig = field(default_factory=StoreConfig)
    weights: WeightsConfig = field(default_factory=WeightsConfig)


def load() -> Config:
    """Build a Config from the current environment."""
    return Config()
