"""Voice rules linter.

The retrieval side of VoiceForge answers "how does the owner sound"; this
module answers the negative half: "what does the owner never say." Rules are
owner-editable YAML living in the vault (so the owner maintains them in
Obsidian like any other note), read fresh on every lint call.

Rules file (default `<vault_root>/voice-rules.yaml`, override VOICEFORGE_RULES_PATH):

    banned:                        # findings with severity "banned"
      - pattern: "\\u2014"         # regex, case-insensitive
        reason: "no em dashes, ever"
      - pattern: "\\\\bcontract\\\\b"
        unless: "a literal legal contract"   # documented exception, human judged
        reason: "not a term I use figuratively"
    discouraged:                   # findings with severity "discouraged"
      - pattern: "\\\\bleverage\\\\b"
        reason: "say use"

`lint(text)` returns every match with line number and excerpt. `ok` is true
when there are zero banned findings; discouraged findings never fail a draft
on their own. The `unless` field is carried through so the caller (or the
human) can waive documented exceptions.
"""
from __future__ import annotations

import os
import re

import yaml

from .config import Config

_EXCERPT = 60


def rules_path(cfg: Config) -> str:
    return os.environ.get(
        "VOICEFORGE_RULES_PATH",
        os.path.join(cfg.corpus.vault_root, "voice-rules.yaml"))


def load_rules(cfg: Config) -> dict:
    path = rules_path(cfg)
    if not os.path.isfile(path):
        return {"banned": [], "discouraged": [], "path": path, "missing": True}
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    out = {"banned": [], "discouraged": [], "path": path, "missing": False}
    for severity in ("banned", "discouraged"):
        for rule in raw.get(severity) or []:
            if not rule or "pattern" not in rule:
                continue
            out[severity].append({
                "pattern": str(rule["pattern"]),
                "reason": str(rule.get("reason", "")),
                "unless": str(rule["unless"]) if rule.get("unless") else None,
            })
    return out


def lint(cfg: Config, text: str) -> dict:
    rules = load_rules(cfg)
    findings = []
    lines = text.splitlines() or [""]
    for severity in ("banned", "discouraged"):
        for rule in rules[severity]:
            try:
                rx = re.compile(rule["pattern"], re.IGNORECASE)
            except re.error as e:
                findings.append({"severity": "error", "pattern": rule["pattern"],
                                 "reason": f"bad regex in rules file: {e}",
                                 "line": None, "excerpt": None, "unless": None})
                continue
            for i, line in enumerate(lines, 1):
                for m in rx.finditer(line):
                    start = max(0, m.start() - _EXCERPT // 2)
                    findings.append({
                        "severity": severity,
                        "pattern": rule["pattern"],
                        "reason": rule["reason"],
                        "unless": rule["unless"],
                        "line": i,
                        "excerpt": line[start:start + _EXCERPT].strip(),
                    })
    banned = sum(1 for f in findings if f["severity"] == "banned")
    discouraged = sum(1 for f in findings if f["severity"] == "discouraged")
    return {
        "ok": banned == 0,
        "counts": {"banned": banned, "discouraged": discouraged},
        "findings": findings,
        "rules_file": rules["path"],
        "rules_file_missing": rules["missing"],
    }
