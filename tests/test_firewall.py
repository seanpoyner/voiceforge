"""Firewall safety tests for the template profile, run against the bundled
fixture vault (tests/fixture-brain, a miniature BrainForge).

Run:  python tests/test_firewall.py

The firewall is the safety-critical gate: walled content must never enter the
index, and only owner-authored raw email prose may enter the email tier. If
you build your own profile, copy this suite and point it at YOUR walled paths;
deployment should gate on a full pass.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault("VOICEFORGE_OWNER", "template")
os.environ["VOICEFORGE_VAULT_ROOT"] = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "fixture-brain")

from voiceforge import config, firewall  # noqa: E402
from voiceforge.chunk import extract_email_body  # noqa: E402


def _sources():
    return firewall.iter_sources(config.load())


def test_no_walled_path_in_index():
    for s in _sources():
        assert not (s.rel_path and firewall.is_walled(s.rel_path)), s.rel_path
        assert "_private" not in (s.rel_path or ""), s.rel_path


def test_walled_file_exists_and_excluded():
    cfg = config.load()
    walled = os.path.join(cfg.corpus.vault_root, "_private", "never-index-me.md")
    assert os.path.isfile(walled), "fixture walled file missing on disk"
    assert walled not in {s.abs_path for s in _sources()}, "walled file leaked"


def test_only_owner_authored_raw_emails():
    saw_email = False
    for s in _sources():
        if s.rel_path.startswith("Emails/"):
            saw_email = True
            assert "/Raw/" in s.rel_path, f"enrichment note leaked: {s.rel_path}"
            assert s.tier == "email" and s.body_mode == "email_raw", s.rel_path
    assert saw_email, "expected the fixture raw email in the corpus"


def test_enrichment_note_never_indexed():
    for s in _sources():
        assert not (s.rel_path.startswith("Emails/") and "/Raw/" not in s.rel_path), \
            f"non-Raw email note leaked: {s.rel_path}"


def test_tiers_assigned_by_root():
    tiers = {s.rel_path.split("/")[0]: s.tier for s in _sources() if s.kind == "md"}
    assert tiers.get("Notebooks") == "draft"
    assert tiers.get("Docs") == "draft"
    assert tiers.get("Reports") == "assisted"
    assert tiers.get("Emails") == "email"


def test_email_body_extraction():
    cfg = config.load()
    raw = open(os.path.join(
        cfg.corpus.vault_root, "Emails", "work", "Raw",
        "2026-01-15 - Email - Example thread - Raw.md"),
        encoding="utf-8").read()
    body = extract_email_body(raw)
    assert "prose that should be indexed" in body, body
    assert "quoted original" not in body, body
    assert "Headers" not in body, body


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {fn.__name__}: {e}")
    print(f"\n{len(fns)-failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
