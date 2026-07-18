"""Live incremental re-index.

Watches the vault for changes and re-embeds only the changed file, through the
same firewall (walled files are ignored). This is the "live" part; steady-state
load on the embed host is one small file at a time. A webhook or a
shared timer swaps in behind the same reindex_path() call

"""
from __future__ import annotations

import os
import threading
import time

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from . import embed, ingest, weights
from .config import Config
from .store import get_store

_WATCH_EXT = (".md", ".pdf")
_DEBOUNCE_S = 0.75


def reindex_path(cfg: Config, store, abs_path: str, log=print) -> None:
    key, chunks = ingest.chunks_for_path(cfg, abs_path)
    if key is None:
        log(f"[watch] ignore (firewalled/out-of-set): {abs_path}")
        return
    if not chunks:
        store.upsert_source(key, [], log=log)   # emptied file -> clear its chunks
        return
    weights.apply_weights(cfg, chunks)
    embed.embed_semantic(cfg, chunks, log=log)   # tiny, wedge-safe
    embed.compute_style(chunks, log=log)
    store.upsert_source(key, chunks, log=log)


class _Handler(FileSystemEventHandler):
    def __init__(self, pending: dict, lock: threading.Lock):
        self.pending = pending
        self.lock = lock

    def _note(self, path: str):
        if path.lower().endswith(_WATCH_EXT) and "/." not in path.replace("\\", "/"):
            with self.lock:
                self.pending[os.path.abspath(path)] = time.time()

    def on_modified(self, event):
        if not event.is_directory:
            self._note(event.src_path)

    def on_created(self, event):
        if not event.is_directory:
            self._note(event.src_path)

    def on_moved(self, event):
        if not event.is_directory:
            self._note(event.dest_path)


def run_watch(cfg: Config, log=print) -> int:
    store = get_store(cfg)
    root = cfg.corpus.vault_root
    pending: dict[str, float] = {}
    lock = threading.Lock()

    obs = Observer()
    obs.schedule(_Handler(pending, lock), root, recursive=True)
    obs.start()
    log(f"[watch] watching {root} (Ctrl-C to stop)")
    try:
        while True:
            time.sleep(0.3)
            now = time.time()
            ready = []
            with lock:
                for p, t in list(pending.items()):
                    if now - t >= _DEBOUNCE_S:
                        ready.append(p)
                        del pending[p]
            for p in ready:
                try:
                    reindex_path(cfg, store, p, log=log)
                except Exception as e:  # noqa: BLE001
                    log(f"[watch] error on {p}: {type(e).__name__}: {e}")
    except KeyboardInterrupt:
        log("[watch] stopping")
    finally:
        obs.stop()
        obs.join()
    return 0
