"""Tokenization, n-gram, entity/figure, and token-budget helpers for Study 1 retrieval."""

from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache
from typing import Iterable, Sequence

# Reuse exact incumbent stopword list without importing or modifying annual_risk_transition.py
INCUMBENT_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
        "can", "could", "for", "from", "has", "have", "if", "in", "into", "is",
        "it", "its", "may", "might", "not", "of", "on", "or", "our", "such",
        "that", "the", "their", "these", "this", "those", "to", "we", "were",
        "will", "with", "would", "adverse", "adversely", "affect", "business",
        "condition", "financial", "harm", "material", "materially", "operations",
        "results", "risk", "risks",
    }
)

# Standard English function stopwords kept minimal for BM25+ / repaired lexical (B1-B5)
# so domain-specific 2-char acronyms (AI, EU, US, UK, IP, 5G, Q4, FX, OS, IT, EV, VR, AR)
# and 1-2 digit numbers (7, 14, 19, 40) are preserved.
REPAIRED_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
        "for", "from", "in", "into", "is", "it", "its", "of", "on", "or", "our",
        "such", "that", "the", "their", "these", "this", "those", "to", "we",
        "were", "with",
    }
)

# Two-character domain tokens explicitly protected from short-token pruning.
PROTECTED_SHORT_TOKENS = frozenset(
    {
        "ai", "eu", "us", "uk", "ip", "5g", "4g", "3g", "q1", "q2", "q3", "q4",
        "fx", "os", "it", "hr", "ev", "vr", "ar", "tv", "3d", "r&d", "m&a",
        "pc", "id", "io", "ui", "ux", "ml", "dl", "s&p",
    }
)

_ALNUM_TOKEN = re.compile(r"[a-z0-9]+")
_REPAIRED_TOKEN = re.compile(r"\$\d[\d,]*(?:\.\d+)?[bmk]?|\d[\d,]*(?:\.\d+)?%|[a-z0-9]+(?:[&/\-][a-z0-9]+)?")
_WHITESPACE = re.compile(r"\s+")

_CURRENCY_OR_PCT = re.compile(r"\$\d[\d,]*(?:\.\d+)?(?:\s*(?:million|billion|thousand|trillion))?|\b\d[\d,]*(?:\.\d+)?%")
_RAW_NUMBER = re.compile(r"\b\d[\d,]*(?:\.\d+)?\b")
_PROPER_ENTITY = re.compile(r"\b[A-Z][A-Za-z0-9&'’.-]*(?:\s+[A-Z][A-Za-z0-9&'’.-]*){0,2}\b")
_ENTITY_STOP = frozenset(
    {
        "We", "Our", "The", "This", "These", "Those", "Any", "Such", "If", "In", "As",
        "For", "Even", "However", "Additionally", "Further", "Furthermore", "Also",
        "Some", "Many", "Other", "Certain", "Company", "Item", "Risk", "Factors",
        "Form", "Part", "Note", "Notes", "Annual", "Report", "Quarterly", "Although",
        "While", "Because", "Moreover", "Therefore", "Accordingly", "Section",
        "January", "February", "March", "April", "May", "June", "July", "August",
        "September", "October", "November", "December",
    }
)
_REALIZED_FACT_PATTERNS = (
    (re.compile(r"\b(?:have|has|had)\s+(?:been|experienced|suffered|incurred|faced|received|identified|detected|occurred)\b", re.I), "tense:realized"),
    (re.compile(r"\b(?:in\s+the\s+past|historically|previously|recently)\b", re.I), "tense:past"),
    (re.compile(r"\b(?:may|might|could)\s+(?:be|experience|suffer|incur|face|occur|result)\b", re.I), "tense:hypothetical"),
    (re.compile(r"\b(?:will|expect\s+to|continue\s+to)\b", re.I), "tense:certainty"),
    (re.compile(r"\b(?:not|no|never|without|unable|cannot|neither|nor|except|excluding|unless)\b", re.I), "polarity:negation"),
)


@lru_cache(maxsize=65536)
def normalized_text(text: str) -> str:
    """Canonical lowercase alphanumeric whitespace-normalized text for exact comparison."""
    return _WHITESPACE.sub(" ", " ".join(_ALNUM_TOKEN.findall(text.casefold()))).strip()


@lru_cache(maxsize=65536)
def incumbent_tokens(text: str) -> tuple[str, ...]:
    """Reproduce A0's exact token filter (len > 2 and not in INCUMBENT_STOPWORDS)."""
    return tuple(
        tok
        for tok in _ALNUM_TOKEN.findall(text.casefold())
        if len(tok) > 2 and tok not in INCUMBENT_STOPWORDS
    )


@lru_cache(maxsize=65536)
def repaired_tokens(text: str, *, drop_boilerplate: bool = False) -> tuple[str, ...]:
    """Repaired tokenization for B1-B5 preserving 2-char acronyms & 1-2 digit numbers."""
    stops = INCUMBENT_STOPWORDS if drop_boilerplate else REPAIRED_STOPWORDS
    out: list[str] = []
    for raw in _REPAIRED_TOKEN.findall(text.casefold()):
        tok = raw.strip(".,;:")
        if not tok:
            continue
        if tok in PROTECTED_SHORT_TOKENS:
            out.append(tok)
            continue
        if tok[0] == "$" or tok[-1] == "%" or any(ch.isdigit() for ch in tok):
            out.append(tok)
            continue
        if len(tok) >= 2 and tok not in stops:
            out.append(tok)
    return tuple(out)


def word_ngrams(tokens: Sequence[str], *, max_n: int = 2) -> tuple[str, ...]:
    """Produce word unigrams + bigrams (or up to max_n)."""
    out = list(tokens)
    for n in range(2, max_n + 1):
        for i in range(len(tokens) - n + 1):
            out.append(" ".join(tokens[i : i + n]))
    return tuple(out)


def char_ngrams(text: str, *, min_n: int = 3, max_n: int = 5) -> tuple[str, ...]:
    """Character n-grams over whitespace-collapsed lowercase text for B3."""
    clean = _WHITESPACE.sub(" ", text.casefold()).strip()
    if not clean:
        return ()
    padded = f" {clean} "
    grams: list[str] = []
    length = len(padded)
    for n in range(min_n, max_n + 1):
        if length < n:
            continue
        for i in range(length - n + 1):
            gram = padded[i : i + n]
            if gram.strip():
                grams.append(f"c{n}:{gram}")
    return tuple(grams)


def extract_entity_figure_features(text: str) -> Counter[str]:
    """Extract raw figures, currencies, percentages, proper entities, and tense markers (B4).

    Never collapses distinct numeric values ($14 million vs $40 million stay distinct keys).
    """
    feats: Counter[str] = Counter()
    if not text:
        return feats

    # 1. Currency & percentage figures (preserved verbatim, normalized spacing)
    for m in _CURRENCY_OR_PCT.finditer(text):
        val = _WHITESPACE.sub("_", m.group(0).strip().lower())
        feats[f"fig:{val}"] += 1

    # 2. Raw numbers (including 1-2 digit numbers and years/thresholds)
    for m in _RAW_NUMBER.finditer(text):
        raw_num = m.group(0).replace(",", "")
        feats[f"num:{raw_num}"] += 1

    # 3. Capitalized proper nouns / acronyms / jurisdictions (skip sentence-initial single stopwords)
    sentences = re.split(r"(?<=[.!?;:])\s+|\n+", text)
    for sent in sentences:
        sent_stripped = sent.strip()
        if not sent_stripped:
            continue
        for m in _PROPER_ENTITY.finditer(sent_stripped):
            ent = m.group(0).strip(".,;:()\"'’")
            if not ent or ent in _ENTITY_STOP:
                continue
            # Keep acronyms (AI, EU, U.S., SEC, GPU) even at sentence start.
            is_acronym = ent.isupper() and len(ent) >= 2
            if m.start() == 0 and " " not in ent and not is_acronym:
                continue
            feats[f"ent:{ent.lower()}"] += 1

    # 4. Short uppercase acronyms with dots (U.S., U.K., E.U.)
    for m in re.finditer(r"\b(?:U\.S\.|U\.K\.|E\.U\.|AI|IP|5G|GPU|CPU|GDPR|CCPA|SEC|FDA|FTC|DOJ|OECD)\b", text):
        feats[f"acr:{m.group(0).replace('.', '').lower()}"] += 1

    # 5. Tense / realized-fact / negation markers (DR-06, Definition v0 C)
    for pat, label in _REALIZED_FACT_PATTERNS:
        hits = len(pat.findall(text))
        if hits:
            feats[label] += hits

    return feats


@lru_cache(maxsize=65536)
def estimate_tokens(text: str) -> int:
    """Fast deterministic subword token estimate (~1.33 tokens per whitespace word)."""
    words = len(text.split())
    if words == 0:
        return 0
    return max(1, int(math.ceil(words * 1.33)))


def cosine_from_counters(left: Counter[str], right: Counter[str]) -> float:
    if not left or not right:
        return 0.0
    num = sum(v * right.get(k, 0.0) for k, v in left.items())
    if num == 0.0:
        return 0.0
    ln = math.sqrt(sum(v * v for v in left.values()))
    rn = math.sqrt(sum(v * v for v in right.values()))
    if ln == 0.0 or rn == 0.0:
        return 0.0
    return float(num / (ln * rn))


def jaccard_tokens(left: Iterable[str], right: Iterable[str]) -> float:
    a, b = set(left), set(right)
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)
