"""Command-line entry point.

  python -m voiceforge.cli health
  python -m voiceforge.cli build [--pacing-ms N]
  python -m voiceforge.cli stats
  python -m voiceforge.cli query "some passage" [--granularity auto|sentence|paragraph]
                                                [--k 8] [--mode hybrid|semantic|style]
  python -m voiceforge.cli watch          # live incremental re-embed
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import config, embed, ingest, stylometry, weights
from .retrieve import retrieve
from .store import get_store


def cmd_health(args):
    cfg = config.load()
    h = embed.preflight(cfg)
    print(json.dumps(h, indent=2))
    return 0 if h["ok"] else 1


def cmd_build(args):
    cfg = config.load()
    if args.pacing_ms is not None:
        os.environ["VOICEFORGE_EMBED_PACING_MS"] = str(args.pacing_ms)
        cfg = config.load()   # re-read with the override
    chunks = ingest.build_chunks(cfg)
    weights.apply_weights(cfg, chunks)
    embed.embed_semantic(cfg, chunks)
    embed.compute_style(chunks)
    diction = stylometry.diction_stats([c.text for c in chunks])
    store = get_store(cfg)
    result = store.build(chunks, diction)
    print(json.dumps({**result, **store.stats()}, indent=2))
    return 0


def cmd_stats(args):
    cfg = config.load()
    store = get_store(cfg)
    print(json.dumps(store.stats(), indent=2))
    return 0


def cmd_query(args):
    cfg = config.load()
    store = get_store(cfg)
    res = retrieve(cfg, store, args.query, granularity=args.granularity,
                   k=args.k, mode=args.mode)
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    print(f"query: {res['query']!r}")
    print(f"granularity={res['granularity']} mode={res['mode']} "
          f"returned={res['meta']['returned']}\n")
    for i, ex in enumerate(res["exemplars"], 1):
        flags = [k for k, v in ex["protected"].items() if v]
        tag = f" [{','.join(flags)}]" if flags else ""
        src = ex["source_name"]
        print(f"{i}. score={ex['score']} sem={ex.get('semantic_sim')} "
              f"sty={ex.get('style_sim')} w={ex['weight']} "
              f"({ex['tier']}/p{ex.get('paper_num')}){tag}")
        print(f"   {ex['text'][:220]}")
        print(f"   -- {src}")
    return 0


def cmd_watch(args):
    from .watch import run_watch
    return run_watch(config.load())


def cmd_lint(args):
    import json as _json
    import sys as _sys
    from .lint import lint
    text = _sys.stdin.read() if args.path == "-" else open(args.path, encoding="utf-8").read()
    result = lint(config.load(), text)
    print(_json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


def main(argv=None):
    p = argparse.ArgumentParser(prog="voiceforge")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("health").set_defaults(fn=cmd_health)

    pb = sub.add_parser("build")
    pb.add_argument("--pacing-ms", type=int, default=None,
                    help="inter-batch sleep to stay gentle on shared GPU")
    pb.set_defaults(fn=cmd_build)

    sub.add_parser("stats").set_defaults(fn=cmd_stats)

    pq = sub.add_parser("query")
    pq.add_argument("query")
    pq.add_argument("--granularity", default="auto",
                    choices=["auto", "sentence", "paragraph"])
    pq.add_argument("--k", type=int, default=8)
    pq.add_argument("--mode", default="hybrid",
                    choices=["hybrid", "semantic", "style"])
    pq.add_argument("--json", action="store_true")
    pq.set_defaults(fn=cmd_query)

    sub.add_parser("watch").set_defaults(fn=cmd_watch)

    pl = sub.add_parser("lint", help="lint a draft against the owner's voice rules")
    pl.add_argument("path", nargs="?", default="-", help="file to lint, or - for stdin")
    pl.set_defaults(fn=cmd_lint)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
