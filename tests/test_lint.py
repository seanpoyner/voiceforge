"""Voice-rules linter tests. Run:  python tests/test_lint.py"""
from __future__ import annotations

import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

RULES = """
banned:
  - pattern: "\\u2014"
    reason: "no em dashes, ever"
  - pattern: "\\\\bcontract(s|ual|ually)?\\\\b"
    unless: "a literal legal contract"
    reason: "not a term the owner uses figuratively"
discouraged:
  - pattern: "\\\\bleverage\\\\b"
    reason: "say use"
"""


def _lint(text: str):
    from voiceforge import config
    from voiceforge.lint import lint
    return lint(config.load(), text)


def setup():
    d = tempfile.mkdtemp()
    path = os.path.join(d, "voice-rules.yaml")
    with open(path, "w", encoding="utf-8") as f:
        f.write(RULES)
    os.environ["VOICEFORGE_RULES_PATH"] = path


def test_clean_text_passes():
    r = _lint("Two things. First, this reads fine. Second, it stays plain.")
    assert r["ok"] and not r["findings"], r


def test_banned_em_dash():
    r = _lint("This looks fine — until it does not.")
    assert not r["ok"] and r["counts"]["banned"] == 1, r
    assert r["findings"][0]["line"] == 1


def test_banned_word_with_exception_carried():
    r = _lint("The layout is the contract between the tools.")
    assert not r["ok"], r
    f = r["findings"][0]
    assert f["unless"] == "a literal legal contract"
    assert "figuratively" in f["reason"]


def test_discouraged_does_not_fail():
    r = _lint("We should leverage the pattern.")
    assert r["ok"] and r["counts"]["discouraged"] == 1, r


def test_missing_rules_file_is_explicit():
    os.environ["VOICEFORGE_RULES_PATH"] = "/nonexistent/voice-rules.yaml"
    r = _lint("anything")
    assert r["ok"] and r["rules_file_missing"], r


if __name__ == "__main__":
    setup()
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        if fn.__name__ == "test_missing_rules_file_is_explicit":
            pass  # runs last by sort order anyway; mutates env
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL {fn.__name__}: {e}")
    print(f"\n{len(fns)-failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
