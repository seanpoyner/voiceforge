"""Stylometric + diction signal — the part semantic embeddings can't give.

Semantic vectors match *topic*; voice is mostly *rhythm, punctuation, function-
word habits, and construction*. This module computes, with pure-Python
deterministic stats (no GPU, no model):

  - style_vector(text): a fixed-length feature vector (structural features +
    function-word frequencies) that is topic-agnostic. Function-word frequency
    is the classic authorship/style signal (Burrows-style).
  - diction_stats(texts): corpus n-gram frequencies + the word-after-"I" counter
    from voice-calibration.md §7 ("am"-dominant is healthy; method verbs signal
    assistant drafting).
  - protected-construction detectors: the signature moves that look like
    violations and are hers.
"""
from __future__ import annotations

import re
from collections import Counter

# Classic English function-word set (topic-independent style signal).
FUNCTION_WORDS = [
    "the", "of", "and", "to", "a", "in", "that", "is", "it", "for", "as", "with",
    "not", "on", "but", "by", "this", "are", "or", "an", "be", "at", "which",
    "from", "they", "you", "i", "we", "he", "she", "its", "their", "what", "no",
    "so", "than", "then", "because", "if", "when", "who", "how", "there", "here",
    "one", "does", "did", "has", "have", "had", "would", "can", "will", "about",
]
_FW_INDEX = {w: k for k, w in enumerate(FUNCTION_WORDS)}

_SUBORDINATORS = {"because", "although", "though", "since", "while", "whereas",
                  "which", "that", "if", "when", "unless", "until", "as"}

_WORD = re.compile(r"[A-Za-z']+")

STYLE_FEATURE_NAMES = [
    "n_words", "mean_word_len", "comma_ratio", "semicolon_ratio", "colon_ratio",
    "period_ratio", "question_ratio", "exclaim_ratio", "paren_ratio", "dash_ratio",
    "firstperson_ratio", "upper_ratio", "digit_ratio", "subordinator_ratio",
] + [f"fw_{w}" for w in FUNCTION_WORDS]

STYLE_DIM = len(STYLE_FEATURE_NAMES)

_FIRST_PERSON = {"i", "me", "my", "mine", "myself", "we", "us", "our"}


def style_vector(text: str) -> list[float]:
    """Topic-agnostic style features for one unit (sentence or paragraph)."""
    words = _WORD.findall(text.lower())
    n = len(words) or 1
    nchars = len(text) or 1
    counts = Counter(words)
    feats = [
        float(len(words)),
        sum(len(w) for w in words) / n,
        text.count(",") / n,
        text.count(";") / n,
        text.count(":") / n,
        text.count(".") / n,
        text.count("?") / n,
        text.count("!") / n,
        (text.count("(") + text.count(")")) / n,
        (text.count("—") + text.count("–") + text.count(" - ")) / n,
        sum(counts[w] for w in _FIRST_PERSON) / n,
        sum(c.isupper() for c in text) / nchars,
        sum(c.isdigit() for c in text) / nchars,
        sum(counts[w] for w in _SUBORDINATORS) / n,
    ]
    fw = [0.0] * len(FUNCTION_WORDS)
    for w, c in counts.items():
        k = _FW_INDEX.get(w)
        if k is not None:
            fw[k] = c / n
    return feats + fw


# --- protected constructions (look like violations; are hers) ---------------
_NEG_POS_FIRST = re.compile(r"\bI am not\b.*?\.\s+I am\b", re.IGNORECASE)      # I am not X. I am Y.
_NEG_POS_NOTCLAIM = re.compile(r"\bI am not (arguing|claiming|saying)\b", re.IGNORECASE)
_X_IS_NOT = re.compile(r"\bis not\b.*?\.\s+(It is|This is|That is|It's)\b", re.IGNORECASE)


def protected_flags(text: str) -> dict:
    return {
        "neg_pos_first_person": bool(_NEG_POS_FIRST.search(text) or _NEG_POS_NOTCLAIM.search(text)),
        "x_is_not_y": bool(_X_IS_NOT.search(text)),
    }


# --- diction ----------------------------------------------------------------
_TOKEN = re.compile(r"[A-Za-z']+")
# assistant-tic method verbs vs the owner's stance verbs
STANCE_VERBS = {"am", "argue", "refuse", "state", "name", "decline", "defend",
                "claim", "hold", "reject", "take"}  # 'take' is borderline; tracked
METHOD_VERBS = {"take", "read", "treat", "note", "use", "see", "find", "look"}


def word_after_I(text: str) -> Counter:
    """Counter of the token following each standalone 'I'. Healthy corpus is
    'am'-dominant; method-verb-dominant signals assistant drafting."""
    toks = _TOKEN.findall(text)
    c: Counter = Counter()
    for i, t in enumerate(toks[:-1]):
        if t == "I":
            c[toks[i + 1].lower()] += 1
    return c


def diction_stats(texts: list[str]) -> dict:
    uni: Counter = Counter()
    bi: Counter = Counter()
    after_i: Counter = Counter()
    total = 0
    for t in texts:
        toks = [w.lower() for w in _TOKEN.findall(t)]
        total += len(toks)
        uni.update(toks)
        bi.update(zip(toks, toks[1:]))
        after_i.update(word_after_I(t))
    return {
        "total_words": total,
        "unigrams": dict(uni.most_common(5000)),
        "bigrams": {" ".join(k): v for k, v in bi.most_common(5000)},
        "word_after_I": dict(after_i),
    }
