"""Storage + nearest-neighbor indexes.

Dev backend: SQLite + sqlite-vec (semantic kNN) + an in-memory scikit-learn
NearestNeighbors over standardized style vectors (stylometric kNN) + a JSON blob
for corpus diction. Postgres+pgvector backend (schema 'voice') is a
drop-in behind the same interface.

The corpus is small (~11k chunks), so everything is fast and mostly in-memory.
"""
from __future__ import annotations

import json
import os
import sqlite3
import struct

import numpy as np
import sqlite_vec
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from .config import Config
from .models import Chunk


def _serialize_f32(vec) -> bytes:
    return struct.pack("%sf" % len(vec), *vec)


class SqliteStore:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.path = cfg.store.sqlite_path
        self.dim = cfg.embed.dim
        self._style_cache: dict[str, tuple] = {}   # granularity -> (cids, scaler, nn)

    # -- connection -----------------------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        db = sqlite3.connect(self.path)
        db.enable_load_extension(True)
        sqlite_vec.load(db)
        db.enable_load_extension(False)
        return db

    # -- build ----------------------------------------------------------------
    def build(self, chunks: list[Chunk], diction: dict, log=print) -> dict:
        db = self._connect()
        try:
            db.execute("DROP TABLE IF EXISTS chunks")
            db.execute("DROP TABLE IF EXISTS vec_chunks")
            db.execute("DROP TABLE IF EXISTS meta")
            db.execute("""
                CREATE TABLE chunks(
                    id INTEGER PRIMARY KEY,
                    cid TEXT UNIQUE, source_rel TEXT, source_name TEXT, kind TEXT,
                    tier TEXT, voice_recency REAL, paper_num INTEGER, iso_date TEXT,
                    granularity TEXT, ordinal INTEGER, text TEXT, weight REAL,
                    style TEXT)
            """)
            db.execute(
                f"CREATE VIRTUAL TABLE vec_chunks USING vec0("
                f"embedding float[{self.dim}], granularity text)")
            db.execute("CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT)")

            embedded = 0
            for ch in chunks:
                if ch.embedding is None:
                    continue
                cur = db.execute(
                    "INSERT INTO chunks(cid,source_rel,source_name,kind,tier,"
                    "voice_recency,paper_num,iso_date,granularity,ordinal,text,weight,style) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (ch.cid, ch.source_rel, ch.source_name, ch.kind, ch.tier,
                     ch.voice_recency, ch.paper_num, ch.iso_date, ch.granularity,
                     ch.ordinal, ch.text, ch.weight, json.dumps(ch.style)))
                rid = cur.lastrowid
                db.execute("INSERT INTO vec_chunks(rowid,embedding,granularity) VALUES(?,?,?)",
                           (rid, _serialize_f32(ch.embedding), ch.granularity))
                embedded += 1

            db.execute("INSERT OR REPLACE INTO meta(key,value) VALUES('diction',?)",
                       (json.dumps(diction),))
            db.execute("INSERT OR REPLACE INTO meta(key,value) VALUES('embed_model',?)",
                       (self.cfg.embed.model,))
            db.execute("INSERT OR REPLACE INTO meta(key,value) VALUES('dim',?)",
                       (str(self.dim),))
            db.commit()
            log(f"[store] built {self.path}: {embedded} chunks indexed")
            return {"indexed": embedded}
        finally:
            db.close()

    # -- incremental upsert (live watcher) ------------------------------------
    def upsert_source(self, source_key: str, chunks: list[Chunk], log=print) -> dict:
        """Replace all chunks for one source with a freshly-embedded set."""
        db = self._connect()
        try:
            rows = db.execute(
                "SELECT id FROM chunks WHERE source_rel=? OR (source_rel='' AND source_name=?)",
                (source_key, source_key)).fetchall()
            ids = [r[0] for r in rows]
            for rid in ids:
                db.execute("DELETE FROM vec_chunks WHERE rowid=?", (rid,))
            db.execute(
                "DELETE FROM chunks WHERE source_rel=? OR (source_rel='' AND source_name=?)",
                (source_key, source_key))
            added = 0
            for ch in chunks:
                if ch.embedding is None:
                    continue
                cur = db.execute(
                    "INSERT INTO chunks(cid,source_rel,source_name,kind,tier,"
                    "voice_recency,paper_num,iso_date,granularity,ordinal,text,weight,style) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (ch.cid, ch.source_rel, ch.source_name, ch.kind, ch.tier,
                     ch.voice_recency, ch.paper_num, ch.iso_date, ch.granularity,
                     ch.ordinal, ch.text, ch.weight, json.dumps(ch.style)))
                db.execute("INSERT INTO vec_chunks(rowid,embedding,granularity) VALUES(?,?,?)",
                           (cur.lastrowid, _serialize_f32(ch.embedding), ch.granularity))
                added += 1
            db.commit()
        finally:
            db.close()
        self._style_cache.clear()   # style NN must be refit after a change
        log(f"[store] upsert {source_key}: -{len(ids)} +{added}")
        return {"removed": len(ids), "added": added}

    # -- semantic knn ---------------------------------------------------------
    def semantic_knn(self, qvec, granularity: str | None, k: int) -> list[dict]:
        db = self._connect()
        try:
            if granularity:
                rows = db.execute(
                    "SELECT v.rowid, v.distance FROM vec_chunks v "
                    "WHERE v.embedding MATCH ? AND k = ? AND v.granularity = ? "
                    "ORDER BY v.distance",
                    (_serialize_f32(qvec), k, granularity)).fetchall()
            else:
                rows = db.execute(
                    "SELECT v.rowid, v.distance FROM vec_chunks v "
                    "WHERE v.embedding MATCH ? AND k = ? ORDER BY v.distance",
                    (_serialize_f32(qvec), k)).fetchall()
            out = []
            for rid, dist in rows:
                # cosine similarity from L2 distance on normalized vectors is not
                # guaranteed; sqlite-vec default distance is L2. Convert to a
                # bounded similarity in (0,1].
                sim = 1.0 / (1.0 + float(dist))
                r = db.execute("SELECT cid,source_rel,source_name,tier,voice_recency,"
                               "paper_num,granularity,text,weight FROM chunks WHERE id=?",
                               (rid,)).fetchone()
                if r:
                    out.append(self._row_to_dict(r, semantic_sim=sim))
            return out
        finally:
            db.close()

    # -- style knn (in-memory, per granularity) -------------------------------
    def _style_index(self, granularity: str):
        if granularity in self._style_cache:
            return self._style_cache[granularity]
        db = self._connect()
        try:
            rows = db.execute(
                "SELECT cid, style FROM chunks WHERE granularity=?",
                (granularity,)).fetchall()
        finally:
            db.close()
        cids = [r[0] for r in rows]
        mat = np.array([json.loads(r[1]) for r in rows], dtype=np.float64)
        scaler = StandardScaler().fit(mat)
        nn = NearestNeighbors(metric="cosine").fit(scaler.transform(mat))
        self._style_cache[granularity] = (cids, scaler, nn)
        return cids, scaler, nn

    def style_knn(self, style_vec, granularity: str, k: int) -> list[dict]:
        cids, scaler, nn = self._style_index(granularity)
        if not cids:
            return []
        q = scaler.transform(np.array([style_vec], dtype=np.float64))
        k = min(k, len(cids))
        dist, idx = nn.kneighbors(q, n_neighbors=k)
        picked = [cids[i] for i in idx[0]]
        sims = {cids[i]: 1.0 - float(d) for i, d in zip(idx[0], dist[0])}  # cosine sim
        return self.get_chunks(picked, style_sim=sims)

    def style_sim_for(self, cids: list[str], qstyle_raw, granularity: str) -> dict:
        """Cosine similarity (in the standardized style space) between the query
        style vector and each candidate's stored style vector. Lets us give a
        semantic-anchored candidate its style score."""
        if not cids:
            return {}
        _cids, scaler, _nn = self._style_index(granularity)
        db = self._connect()
        try:
            qs = ",".join("?" * len(cids))
            rows = db.execute(
                f"SELECT cid, style FROM chunks WHERE cid IN ({qs})", cids).fetchall()
        finally:
            db.close()
        if not rows:
            return {}
        mat = np.array([json.loads(r[1]) for r in rows], dtype=np.float64)
        q = scaler.transform(np.array([qstyle_raw], dtype=np.float64))[0]
        m = scaler.transform(mat)
        qn = np.linalg.norm(q) or 1.0
        out = {}
        for (cid, _), row in zip(rows, m):
            rn = np.linalg.norm(row) or 1.0
            out[cid] = float(np.dot(q, row) / (qn * rn))
        return out

    # -- fetch ----------------------------------------------------------------
    def get_chunks(self, cids: list[str], style_sim: dict | None = None) -> list[dict]:
        if not cids:
            return []
        db = self._connect()
        try:
            qs = ",".join("?" * len(cids))
            rows = db.execute(
                f"SELECT cid,source_rel,source_name,tier,voice_recency,paper_num,"
                f"granularity,text,weight FROM chunks WHERE cid IN ({qs})", cids).fetchall()
        finally:
            db.close()
        by = {r[0]: r for r in rows}
        out = []
        for c in cids:
            if c in by:
                d = self._row_to_dict(by[c])
                if style_sim and c in style_sim:
                    d["style_sim"] = style_sim[c]
                out.append(d)
        return out

    def get_diction(self) -> dict:
        db = self._connect()
        try:
            r = db.execute("SELECT value FROM meta WHERE key='diction'").fetchone()
            return json.loads(r[0]) if r else {}
        finally:
            db.close()

    def stats(self) -> dict:
        db = self._connect()
        try:
            n = db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            by_g = dict(db.execute(
                "SELECT granularity, COUNT(*) FROM chunks GROUP BY granularity").fetchall())
            by_t = dict(db.execute(
                "SELECT tier, COUNT(*) FROM chunks GROUP BY tier").fetchall())
            return {"chunks": n, "by_granularity": by_g, "by_tier": by_t}
        finally:
            db.close()

    @staticmethod
    def _row_to_dict(r, semantic_sim=None) -> dict:
        d = {"cid": r[0], "source_rel": r[1], "source_name": r[2], "tier": r[3],
             "voice_recency": r[4], "paper_num": r[5], "granularity": r[6],
             "text": r[7], "weight": r[8]}
        if semantic_sim is not None:
            d["semantic_sim"] = semantic_sim
        return d


class PgStore:
    """Postgres + pgvector backend, schema `voice` (default).

    Same interface as SqliteStore. Semantic kNN is pgvector cosine
    (`1 - (embedding <=> q)`; sim scale differs from
    the sqlite L2 transform but retrieve() clamps to [0,1] either way). Style
    kNN stays in-process sklearn over the stored style vectors (~11k rows),
    identical to the sqlite backend.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.dim = cfg.embed.dim
        schema = cfg.store.pg_schema
        if not schema.replace("_", "").isalnum():
            raise ValueError(f"unsafe schema name {schema!r}")
        self.schema = schema
        self._style_cache: dict[str, tuple] = {}   # granularity -> (cids, scaler, nn)

    # -- connection -----------------------------------------------------------
    def _connect(self):
        import psycopg
        s = self.cfg.store
        return psycopg.connect(
            host=s.pg_host, port=s.pg_port, dbname=s.pg_db, user=s.pg_user,
            password=os.environ.get(s.pg_password_env, ""))

    @staticmethod
    def _vec_literal(vec) -> str:
        return "[" + ",".join(f"{float(x):.6g}" for x in vec) + "]"

    _CHUNK_COLS = ("cid,source_rel,source_name,kind,tier,voice_recency,"
                   "paper_num,iso_date,granularity,ordinal,text,weight,style,embedding")

    def _chunk_row(self, ch: Chunk) -> tuple:
        from psycopg.types.json import Json
        return (ch.cid, ch.source_rel, ch.source_name, ch.kind, ch.tier,
                ch.voice_recency, ch.paper_num, ch.iso_date, ch.granularity,
                ch.ordinal, ch.text, ch.weight, Json(ch.style),
                self._vec_literal(ch.embedding))

    # -- build ----------------------------------------------------------------
    def build(self, chunks: list[Chunk], diction: dict, log=print) -> dict:
        sch = self.schema
        with self._connect() as db, db.cursor() as cur:
            # IF NOT EXISTS still requires CREATE on the database even when the
            # schema is already there; prod pre-provisions the schema, so only
            # attempt creation when it's genuinely missing.
            cur.execute("SELECT 1 FROM information_schema.schemata "
                        "WHERE schema_name = %s", (sch,))
            if cur.fetchone() is None:
                cur.execute(f"CREATE SCHEMA {sch}")
            cur.execute(f"DROP TABLE IF EXISTS {sch}.chunks")
            cur.execute(f"DROP TABLE IF EXISTS {sch}.meta")
            cur.execute(f"""
                CREATE TABLE {sch}.chunks(
                    id bigserial PRIMARY KEY,
                    cid text UNIQUE NOT NULL,
                    source_rel text NOT NULL DEFAULT '',
                    source_name text NOT NULL,
                    kind text, tier text, voice_recency real,
                    paper_num integer, iso_date text,
                    granularity text NOT NULL, ordinal integer,
                    text text NOT NULL, weight real NOT NULL,
                    style jsonb NOT NULL,
                    embedding vector({self.dim}) NOT NULL)
            """)
            cur.execute(f"CREATE INDEX ON {sch}.chunks (granularity)")
            cur.execute(f"CREATE INDEX ON {sch}.chunks (source_rel, source_name)")
            cur.execute(f"CREATE INDEX ON {sch}.chunks "
                        f"USING hnsw (embedding vector_cosine_ops)")
            cur.execute(f"CREATE TABLE {sch}.meta(key text PRIMARY KEY, value text NOT NULL)")

            rows = [self._chunk_row(ch) for ch in chunks if ch.embedding is not None]
            cur.executemany(
                f"INSERT INTO {sch}.chunks({self._CHUNK_COLS}) "
                f"VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::vector)", rows)
            cur.executemany(
                f"INSERT INTO {sch}.meta(key,value) VALUES (%s,%s) "
                f"ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
                [("diction", json.dumps(diction)),
                 ("embed_model", self.cfg.embed.model),
                 ("dim", str(self.dim))])
        self._style_cache.clear()
        log(f"[store] built pg {self.cfg.store.pg_db}.{sch}: {len(rows)} chunks indexed")
        return {"indexed": len(rows)}

    # -- incremental upsert (live watcher) ------------------------------------
    def upsert_source(self, source_key: str, chunks: list[Chunk], log=print) -> dict:
        sch = self.schema
        with self._connect() as db, db.cursor() as cur:
            cur.execute(
                f"DELETE FROM {sch}.chunks "
                f"WHERE source_rel=%s OR (source_rel='' AND source_name=%s)",
                (source_key, source_key))
            removed = cur.rowcount
            rows = [self._chunk_row(ch) for ch in chunks if ch.embedding is not None]
            cur.executemany(
                f"INSERT INTO {sch}.chunks({self._CHUNK_COLS}) "
                f"VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::vector) "
                f"ON CONFLICT (cid) DO NOTHING", rows)
        self._style_cache.clear()   # style NN must be refit after a change
        log(f"[store] upsert {source_key}: -{removed} +{len(rows)}")
        return {"removed": removed, "added": len(rows)}

    # -- semantic knn ---------------------------------------------------------
    def semantic_knn(self, qvec, granularity: str | None, k: int) -> list[dict]:
        sch = self.schema
        q = self._vec_literal(qvec)
        where = "WHERE granularity = %s" if granularity else ""
        params = ([q, granularity, q, k] if granularity else [q, q, k])
        with self._connect() as db, db.cursor() as cur:
            cur.execute(
                f"SELECT cid,source_rel,source_name,tier,voice_recency,paper_num,"
                f"granularity,text,weight, 1 - (embedding <=> %s::vector) AS sim "
                f"FROM {sch}.chunks {where} "
                f"ORDER BY embedding <=> %s::vector LIMIT %s", params)
            return [_row_to_dict(r[:9], semantic_sim=float(r[9])) for r in cur.fetchall()]

    # -- style knn (in-memory, per granularity) -------------------------------
    def _style_index(self, granularity: str):
        if granularity in self._style_cache:
            return self._style_cache[granularity]
        with self._connect() as db, db.cursor() as cur:
            cur.execute(f"SELECT cid, style FROM {self.schema}.chunks "
                        f"WHERE granularity=%s", (granularity,))
            rows = cur.fetchall()
        cids = [r[0] for r in rows]
        if not cids:
            self._style_cache[granularity] = ([], None, None)
            return [], None, None
        mat = np.array([r[1] for r in rows], dtype=np.float64)
        scaler = StandardScaler().fit(mat)
        nn = NearestNeighbors(metric="cosine").fit(scaler.transform(mat))
        self._style_cache[granularity] = (cids, scaler, nn)
        return cids, scaler, nn

    def style_knn(self, style_vec, granularity: str, k: int) -> list[dict]:
        cids, scaler, nn = self._style_index(granularity)
        if not cids:
            return []
        q = scaler.transform(np.array([style_vec], dtype=np.float64))
        k = min(k, len(cids))
        dist, idx = nn.kneighbors(q, n_neighbors=k)
        picked = [cids[i] for i in idx[0]]
        sims = {cids[i]: 1.0 - float(d) for i, d in zip(idx[0], dist[0])}  # cosine sim
        return self.get_chunks(picked, style_sim=sims)

    def style_sim_for(self, cids: list[str], qstyle_raw, granularity: str) -> dict:
        if not cids:
            return {}
        _cids, scaler, _nn = self._style_index(granularity)
        if scaler is None:
            return {}
        with self._connect() as db, db.cursor() as cur:
            cur.execute(f"SELECT cid, style FROM {self.schema}.chunks "
                        f"WHERE cid = ANY(%s)", (cids,))
            rows = cur.fetchall()
        if not rows:
            return {}
        mat = np.array([r[1] for r in rows], dtype=np.float64)
        q = scaler.transform(np.array([qstyle_raw], dtype=np.float64))[0]
        m = scaler.transform(mat)
        qn = np.linalg.norm(q) or 1.0
        out = {}
        for (cid, _), row in zip(rows, m):
            rn = np.linalg.norm(row) or 1.0
            out[cid] = float(np.dot(q, row) / (qn * rn))
        return out

    # -- fetch ----------------------------------------------------------------
    def get_chunks(self, cids: list[str], style_sim: dict | None = None) -> list[dict]:
        if not cids:
            return []
        with self._connect() as db, db.cursor() as cur:
            cur.execute(
                f"SELECT cid,source_rel,source_name,tier,voice_recency,paper_num,"
                f"granularity,text,weight FROM {self.schema}.chunks "
                f"WHERE cid = ANY(%s)", (cids,))
            by = {r[0]: r for r in cur.fetchall()}
        out = []
        for c in cids:
            if c in by:
                d = _row_to_dict(by[c])
                if style_sim and c in style_sim:
                    d["style_sim"] = style_sim[c]
                out.append(d)
        return out

    def get_diction(self) -> dict:
        with self._connect() as db, db.cursor() as cur:
            cur.execute(f"SELECT value FROM {self.schema}.meta WHERE key='diction'")
            r = cur.fetchone()
            return json.loads(r[0]) if r else {}

    def stats(self) -> dict:
        sch = self.schema
        with self._connect() as db, db.cursor() as cur:
            cur.execute(f"SELECT COUNT(*) FROM {sch}.chunks")
            n = cur.fetchone()[0]
            cur.execute(f"SELECT granularity, COUNT(*) FROM {sch}.chunks "
                        f"GROUP BY granularity")
            by_g = dict(cur.fetchall())
            cur.execute(f"SELECT tier, COUNT(*) FROM {sch}.chunks GROUP BY tier")
            by_t = dict(cur.fetchall())
        return {"chunks": n, "by_granularity": by_g, "by_tier": by_t}


def _row_to_dict(r, semantic_sim=None) -> dict:
    d = {"cid": r[0], "source_rel": r[1], "source_name": r[2], "tier": r[3],
         "voice_recency": r[4], "paper_num": r[5], "granularity": r[6],
         "text": r[7], "weight": r[8]}
    if semantic_sim is not None:
        d["semantic_sim"] = semantic_sim
    return d


def get_store(cfg: Config):
    if cfg.store.backend == "sqlite":
        return SqliteStore(cfg)
    if cfg.store.backend == "pg":
        return PgStore(cfg)
    raise NotImplementedError(f"unknown store backend {cfg.store.backend!r}")
