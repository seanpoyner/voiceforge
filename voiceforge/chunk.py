"""Clean corpus text and split it into embeddable units at two granularities:
paragraph and sentence. (Word/phrase granularity is served statistically by the
diction model, not by chunks -- single-word embeddings capture meaning, not
register.)

Markdown cleaning adapts DreamForge's graph/chunk.py::clean_body. PDF reference-
stripping and sentence splitting adapt the local scratchpad/corpus.py logic used
to measure the published corpus.
"""
from __future__ import annotations

import re

# --- markdown noise ---------------------------------------------------------
_FRONTMATTER = re.compile(r"^\s*---\n.*?\n---\n", re.DOTALL)
_DATAVIEW = re.compile(r"```dataview.*?```", re.DOTALL | re.IGNORECASE)
_CODEFENCE = re.compile(r"```.*?```", re.DOTALL)
_RELATED_TAIL = re.compile(r"\n#+\s*Related.*?$", re.DOTALL | re.IGNORECASE)
_QUOTE_LINE = re.compile(r"^\s*>.*$", re.MULTILINE)
_HEADING = re.compile(r"^\s*#{1,6}\s*", re.MULTILINE)
_TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$", re.MULTILINE)
_HRULE = re.compile(r"^-{3,}\s*$", re.MULTILINE)
_WIKILINK = re.compile(r"\[\[([^\]|]+\|)?([^\]]+)\]\]")   # [[a|b]] -> b
_MDLINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")            # [t](u) -> t
_URL = re.compile(r"https?://\S+")
_IMG = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_EMPH = re.compile(r"[*_`]{1,3}")
_MULTISPACE = re.compile(r"[ \t]+")
_MULTINL = re.compile(r"\n{3,}")

# control chars except tab/newline/carriage-return (Postgres/embedders choke on NUL)
_CTRL = {c: None for c in range(0x20) if c not in (0x09, 0x0A, 0x0D)}
_CTRL[0x7F] = None

# reference-section markers (strip the tail so a bibliography never gets embedded)
_REF_SPLIT = re.compile(r"\n\s*(References|REFERENCES|Bibliography|Works Cited|Notes)\s*\n")

# back-matter / metadata boilerplate: not the owner's argumentative voice
_BOILERPLATE_PREFIXES = (
    "conflict of interest", "data availability", "funding statement",
    "ethics statement", "ai assistance disclosure", "author's note", "author note",
    "acknowledgment", "acknowledgement", "declarations", "no potential conflict",
    "the author declares", "this research received no", "this work is based entirely on",
    "the ai tool was not used", "source citations", "source urls", "no human subjects",
    "all research design", "this paper was created", "this report was created",
    "this report was", "this study involved", "based entirely on publicly",
    "correspondence", "keywords", "abstract",
)

_SMART = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})


def is_voice_sentence(s: str) -> bool:
    """Quality gate: keep clean argumentative prose, drop title blocks, emails,
    declarations boilerplate, headers, and extraction run-ons."""
    w = s.split()
    if not (3 <= len(w) <= 60):
        return False
    if "@" in s:                                   # author email lines
        return False
    low = s.lower().translate(_SMART)
    if any(low.startswith(p) for p in _BOILERPLATE_PREFIXES):
        return False
    letters = [c for c in s if c.isalpha()]
    if not letters:
        return False
    if not any(c.islower() for c in s):            # pure caps (title/header)
        return False
    if sum(c.isupper() for c in letters) / len(letters) > 0.45:
        return False
    alnum_space = sum(c.isalnum() or c.isspace() for c in s)
    if alnum_space / len(s) < 0.55:                # table/number/symbol junk
        return False
    return True


# sentence-terminal split with light abbreviation guards
_ABBREV = {"no", "vs", "etc", "e.g", "i.e", "u.s", "dr", "mr", "mrs", "ms",
           "st", "cf", "al", "ch", "fig", "pp", "ed", "eds", "vol", "art"}
_SENT_END = re.compile(r"([.!?]['\"”’)]?)\s+(?=[\"'“‘(A-Z0-9])")


# --- email raw notes (Graph-synced "* - Raw.md") -----------------------------
# The owner's prose is the "## Body" section, up to the first quoted-reply
# header. Signatures and the AI-assistance disclaimer are boilerplate, not voice.
_EMAIL_BODY_START = re.compile(r"^##\s*Body\s*$", re.MULTILINE)
_EMAIL_QUOTE_MARKERS = (
    re.compile(r"^\*\*From:\*\*", re.MULTILINE),          # Outlook quoted header
    re.compile(r"^From: .+", re.MULTILINE),
    re.compile(r"^_{10,}\s*$", re.MULTILINE),             # Outlook divider
    re.compile(r"^On .{5,80} wrote:\s*$", re.MULTILINE),
)
_EMAIL_SIGNOFF = re.compile(
    r"^(Cheers|Best|Best regards|Thanks|Thank you|Regards|V/r|Respectfully),?\s*$",
    re.MULTILINE)
_EMAIL_NOISE_LINE = re.compile(r"^\s*(\(image\)| |&nbsp;)\s*$", re.MULTILINE)
_AI_DISCLAIMER = re.compile(r"^\*?This email was composed with the assistance of AI.*$",
                            re.MULTILINE)


def extract_email_body(text: str) -> str:
    """Cut a Graph-synced raw-email note down to the owner's own prose:
    the ## Body section, truncated at the first quoted-reply marker, minus
    sign-off block, signature, and AI-assistance disclaimer."""
    m = _EMAIL_BODY_START.search(text)
    if not m:
        return ""                     # no Body section -> nothing safely attributable
    t = text[m.end():]
    cut = len(t)
    for pat in _EMAIL_QUOTE_MARKERS:
        q = pat.search(t)
        if q:
            cut = min(cut, q.start())
    t = t[:cut]
    t = _AI_DISCLAIMER.sub("", t)
    t = _EMAIL_NOISE_LINE.sub("", t)
    s = _EMAIL_SIGNOFF.search(t)
    if s:                             # drop sign-off and everything after (signature)
        t = t[:s.start()]
    return t.strip()


def clean_md_body(text: str) -> str:
    t = text.translate(_CTRL)
    t = _FRONTMATTER.sub("", t)
    t = _DATAVIEW.sub(" ", t)
    t = _CODEFENCE.sub(" ", t)
    t = _RELATED_TAIL.sub("", t)
    t = _QUOTE_LINE.sub("", t)
    t = _TABLE_ROW.sub("", t)
    t = _HRULE.sub("", t)
    t = _IMG.sub("", t)
    t = _WIKILINK.sub(lambda m: m.group(2), t)
    t = _MDLINK.sub(lambda m: m.group(1), t)
    t = _URL.sub("", t)
    t = _HEADING.sub("", t)
    t = _EMPH.sub("", t)
    t = _MULTISPACE.sub(" ", t)
    t = _MULTINL.sub("\n\n", t)
    return t.strip()


def _strip_repeated_headers(text: str) -> str:
    """Academic PDFs repeat a running header/footer (title, journal, author,
    page number) on most pages; fitz emits them as short lines that recur. Drop
    any short line (<= 8 words) that appears 3+ times, plus pure page-number
    lines. Generic, so no per-paper tuning."""
    lines = text.split("\n")
    from collections import Counter
    norm = [ln.strip() for ln in lines]
    freq = Counter(n for n in norm if n and len(n.split()) <= 8)
    out = []
    for ln in lines:
        s = ln.strip()
        if not s:
            out.append(ln)
            continue
        if re.fullmatch(r"\d{1,4}", s):            # page number
            continue
        if len(s.split()) <= 8 and freq.get(s, 0) >= 3:   # running header/footer
            continue
        out.append(ln)
    return "\n".join(out)


def normalize_pdf_text(text: str) -> str:
    """De-hyphenate line-wrapped words, strip repeated headers and the reference
    tail. Keeps paragraph breaks where the PDF preserved blank lines."""
    t = text.translate(_CTRL)
    t = _strip_repeated_headers(t)
    # strip everything from the first reference-section marker onward
    m = _REF_SPLIT.search(t)
    if m:
        t = t[:m.start()]
    # join hyphenated line-wraps:  "struc-\nture" -> "structure"
    t = re.sub(r"(\w)-\n(\w)", r"\1\2", t)
    # single newlines inside a paragraph -> space; keep double newlines
    t = re.sub(r"(?<!\n)\n(?!\n)", " ", t)
    t = _URL.sub("", t)
    t = _MULTISPACE.sub(" ", t)
    t = _MULTINL.sub("\n\n", t)
    return t.strip()


def split_sentences(text: str) -> list[str]:
    out: list[str] = []
    for para in re.split(r"\n{2,}", text):
        para = para.strip().replace("\n", " ")
        if not para:
            continue
        # protect abbreviations by temporarily masking their trailing dot
        pieces = _SENT_END.split(para)
        # _SENT_END split keeps the delimiter group; re-stitch into sentences
        buf = ""
        rebuilt: list[str] = []
        for i, piece in enumerate(pieces):
            buf += piece
            if i % 2 == 1:  # this piece is the captured terminal punctuation
                last_word = re.findall(r"([A-Za-z.]+)$", buf.rstrip(piece))
                tail = (last_word[-1].rstrip(".").lower() if last_word else "")
                if tail in _ABBREV:
                    buf += " "
                    continue
                rebuilt.append(buf.strip())
                buf = ""
        if buf.strip():
            rebuilt.append(buf.strip())
        for s in rebuilt:
            if is_voice_sentence(s):
                out.append(s)
    return out


def split_paragraphs(text: str) -> list[str]:
    out = []
    for para in re.split(r"\n{2,}", text):
        p = " ".join(para.split())
        if len(p.split()) >= 8:   # a paragraph is a real block, not a stub line
            out.append(p)
    return out


def sentence_windows(sentences: list[str], n: int = 4) -> list[str]:
    """Pseudo-paragraphs for PDFs (which lose reliable blank-line structure):
    group consecutive sentences into windows of n."""
    return [" ".join(sentences[i:i + n]) for i in range(0, len(sentences), n)
            if sentences[i:i + n]]
