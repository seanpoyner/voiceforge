"""Owner profiles: per-corpus constants (papers, tiers, firewall rules, roots).

`VOICEFORGE_OWNER` selects the profile (default: template). A profile module
holds everything corpus-specific: paper metadata, tier weights, walled and
operational path rules, and the include roots (optionally with frontmatter
predicates and body-extraction modes). config.py re-exports the active
profile's constants so the rest of the code is owner-agnostic.

To index your own corpus: copy template.py to <yourname>.py, edit the rules,
register it below, and set VOICEFORGE_OWNER=<yourname>. Keep private profiles
out of public forks; the firewall rules in a profile describe what you index
and, more sensitively, what you refuse to.
"""
from __future__ import annotations

import os


def get_profile():
    owner = os.environ.get("VOICEFORGE_OWNER", "template")
    if owner == "template":
        from . import template
        return template
    raise ValueError(
        f"unknown VOICEFORGE_OWNER {owner!r} (register your profile in "
        "voiceforge/profiles/__init__.py)")
