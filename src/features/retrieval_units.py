"""Offset-preserving sibling retrieval representation over immutable 10-K spans.

Addresses Study 1 issues DR-03, DR-08, DR-09, and DR-11 without mutating
``src/text_analysis/risk_factors.py`` or ``src/features/annual_risk_transition.py``
(preserving ``extraction_version = b80af62d6785``):

- **DR-08 (semicolon-bullet merging):** Splits newline-delimited bullet lists
  (``•``, ``▪``, ``·``, ``-``, ``*``, or semicolon-terminated items after a ``:``
  lead-in) into individual retrieval units while attaching the introductory stem
  as ``context_stem``.
- **DR-09 (running-footer contamination):** Masks validated running page footers
  (e.g., ``Apple Inc. | 2024 Form 10-K | 5``, ``Table of Contents``, standalone
  page numbers or repeated company-name lines) ONLY in ``indexed_text`` while
  preserving exact character offsets into untouched ``raw_text``.
- **DR-11 (scope-safe exact bypass):** Preserves ``factor_heading``, ``context_stem``,
  ``prev_sentence``, and ``next_sentence`` alongside each unit so exact-match
  bypass checks can verify surrounding scope before bypassing neural search.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Literal, Sequence

from src.text_analysis.risk_factors import RiskFactor
from src.text_analysis.sentences import SentenceTokenizer


Granularity = Literal["factor", "paragraph", "sentence", "window"]

_WHITESPACE = re.compile(r"\s+")
_BULLET_START = re.compile(
    r"^\s*(?:[•▪·◦‣–—*-]|\([a-z0-9]{1,3}\)|[a-z0-9]{1,2}\))\s*",
    re.IGNORECASE,
)
_PIPE_FOOTER = re.compile(
    r"^.+\|\s*(?:(?:FY\s*)?20\d{2}\s+)?(?:Form\s+)?10-K\s*\|\s*(?:F-)?\d{1,3}\s*$",
    re.IGNORECASE,
)
_FORM_FOOTER = re.compile(
    r"^(?:Form\s+10-K|Annual\s+Report|10-K)\s*(?:\||-|–|—)?\s*(?:Page\s*)?\d{1,3}\s*$",
    re.IGNORECASE,
)
_PAGE_ONLY = re.compile(r"^(?:page\s+\d{1,3}(?:\s+of\s+\d{1,3})?|\d{1,3}|F-\d{1,3})$", re.IGNORECASE)
_TOC_LINE = re.compile(r"^(?:table\s+of\s+contents|index)$", re.IGNORECASE)
_COMPANY_ONLY = re.compile(
    r"^[A-Z][A-Za-z0-9&.,'’\-\s]{1,60}\b(?:Inc\.|Corp\.|Corporation|Company|Co\.|Ltd\.|LLC|L\.P\.|PLC)\.?$"
)
_ITEM_1C_HEADING = re.compile(r"^item\s+1c\.?\s*cybersecurity\b", re.IGNORECASE)

_SHARED_TOKENIZER = SentenceTokenizer()


@dataclass(frozen=True)
class SpanRef:
    """Immutable pointer back to verbatim source characters."""

    accession_number: str
    item: Literal["1A", "1C"]
    factor_order: int
    char_start: int
    char_end: int

    def key(self) -> str:
        return f"{self.accession_number}:{self.item}:{self.factor_order}:{self.char_start}:{self.char_end}"


@dataclass(frozen=True)
class RetrievalUnit:
    """One retrievable passage/sentence/window with immutable offsets and clean view."""

    unit_id: str
    granularity: Granularity
    accession_number: str
    ticker: str
    report_date: str
    item: Literal["1A", "1C"]
    factor_order: int
    factor_heading: str
    factor_category: str
    unit_index: int
    paragraph_index: int
    char_start: int
    char_end: int
    raw_text: str
    indexed_text: str
    context_stem: str = ""
    prev_sentence: str = ""
    next_sentence: str = ""
    is_bullet: bool = False
    had_footer_masked: bool = False

    @property
    def span(self) -> SpanRef:
        return SpanRef(
            accession_number=self.accession_number,
            item=self.item,
            factor_order=self.factor_order,
            char_start=self.char_start,
            char_end=self.char_end,
        )

    @property
    def word_count(self) -> int:
        return len(self.indexed_text.split())

    def contextualized_text(self, *, include_heading: bool = True, include_neighbors: bool = True) -> str:
        """Render the sentence+context retrieval view without altering raw_text."""
        parts: list[str] = []
        if include_heading and self.factor_heading:
            parts.append(f"[{self.item}: {self.factor_heading}]")
        if self.context_stem:
            parts.append(self.context_stem)
        if include_neighbors and self.prev_sentence:
            parts.append(self.prev_sentence)
        parts.append(self.indexed_text)
        if include_neighbors and self.next_sentence:
            parts.append(self.next_sentence)
        return " ".join(part for part in parts if part).strip()

    def to_dict(self) -> dict[str, object]:
        return {
            "unit_id": self.unit_id,
            "granularity": self.granularity,
            "accession_number": self.accession_number,
            "ticker": self.ticker,
            "report_date": self.report_date,
            "item": self.item,
            "factor_order": self.factor_order,
            "factor_heading": self.factor_heading,
            "factor_category": self.factor_category,
            "unit_index": self.unit_index,
            "paragraph_index": self.paragraph_index,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "raw_text": self.raw_text,
            "indexed_text": self.indexed_text,
            "context_stem": self.context_stem,
            "prev_sentence": self.prev_sentence,
            "next_sentence": self.next_sentence,
            "is_bullet": self.is_bullet,
            "had_footer_masked": self.had_footer_masked,
            "word_count": self.word_count,
        }


@dataclass(frozen=True)
class FilingRetrievalUnits:
    """Multi-granularity retrieval view for a single company-year 10-K (Item 1A + 1C)."""

    accession_number: str
    ticker: str
    report_date: str
    clean_view: bool
    factors: tuple[RetrievalUnit, ...]
    paragraphs: tuple[RetrievalUnit, ...]
    sentences: tuple[RetrievalUnit, ...]
    windows: dict[int, tuple[RetrievalUnit, ...]]
    footers_masked: int
    bullets_split: int

    def by_granularity(self, granularity: str, *, window_size: int = 256) -> tuple[RetrievalUnit, ...]:
        if granularity == "factor":
            return self.factors
        if granularity == "paragraph":
            return self.paragraphs
        if granularity in {"sentence", "sentence_context"}:
            return self.sentences
        if granularity == "window":
            return self.windows[window_size]
        raise ValueError(f"Unsupported granularity: {granularity!r}")


def is_running_footer_line(line: str, *, company_name: str = "") -> bool:
    """Return True only for validated running-footer/header furniture lines (DR-09).

    Deliberately conservative: never masks substantive financial lines containing
    percentages, currencies, or normal prose clauses.
    """
    stripped = line.strip()
    if not stripped:
        return False
    if len(stripped) > 110:
        return False
    if "$" in stripped or "%" in stripped:
        return False
    if _PIPE_FOOTER.match(stripped) or _FORM_FOOTER.match(stripped):
        return True
    if _PAGE_ONLY.match(stripped) or _TOC_LINE.match(stripped):
        return True
    if company_name:
        norm_line = _normalize_company(stripped)
        norm_company = _normalize_company(company_name)
        if norm_line and norm_company and (
            norm_line == norm_company
            or (norm_line.startswith(norm_company) and len(norm_line) <= len(norm_company) + 25 and "10-k" in norm_line)
        ):
            return True
    # Standalone legal entity name line (e.g. "Alphabet Inc.") with no verbs/clauses.
    if _COMPANY_ONLY.match(stripped) and len(stripped.split()) <= 5:
        return True
    return False


def mask_running_footers(text: str, *, company_name: str = "") -> tuple[str, int]:
    """Replace matched running-footer lines with spaces of identical length.

    Keeping string length unchanged preserves an exact 1-to-1 character offset
    mapping between the masked buffer and untouched ``raw_text``.
    """
    if not text:
        return "", 0
    out_chunks: list[str] = []
    masked_count = 0
    for segment in text.splitlines(keepends=True):
        body = segment.rstrip("\r\n")
        eol = segment[len(body):]
        if is_running_footer_line(body, company_name=company_name):
            out_chunks.append((" " * len(body)) + eol)
            masked_count += 1
        else:
            out_chunks.append(segment)
    return "".join(out_chunks), masked_count


def clean_indexed_text(text: str, *, company_name: str = "", mask_footers: bool = True) -> tuple[str, int]:
    """Produce normalized retrieval text while reporting masked footer count."""
    masked, count = mask_running_footers(text, company_name=company_name) if mask_footers else (text, 0)
    return _WHITESPACE.sub(" ", masked).strip(), count


def split_paragraphs_with_offsets(
    raw_text: str,
    *,
    company_name: str = "",
    mask_footers: bool = True,
) -> list[tuple[int, int, str, bool]]:
    """Return ``(char_start, char_end, indexed_text, had_footer_masked)`` per paragraph.

    In edgar-crawler outputs, paragraphs within a factor body are separated by
    single newlines. Pure running-footer lines are skipped when ``mask_footers``
    is True without shifting offsets of real paragraphs.
    """
    if not raw_text:
        return []
    masked, _ = mask_running_footers(raw_text, company_name=company_name) if mask_footers else (raw_text, 0)
    results: list[tuple[int, int, str, bool]] = []
    cursor = 0
    for segment in raw_text.splitlines(keepends=True):
        seg_len = len(segment)
        body = segment.rstrip("\r\n")
        masked_body = masked[cursor : cursor + len(body)]
        stripped_masked = masked_body.strip()
        if stripped_masked:
            lead = len(masked_body) - len(masked_body.lstrip())
            trail = len(masked_body) - len(masked_body.rstrip())
            start = cursor + lead
            end = cursor + len(masked_body) - trail
            indexed = _WHITESPACE.sub(" ", masked[start:end]).strip()
            had_mask = masked[start:end] != raw_text[start:end]
            results.append((start, end, indexed, had_mask))
        cursor += seg_len
    return results


def split_sentences_with_offsets(
    raw_text: str,
    *,
    company_name: str = "",
    mask_footers: bool = True,
    split_bullets: bool = True,
    tokenizer: SentenceTokenizer = _SHARED_TOKENIZER,
) -> tuple[list[dict[str, object]], int]:
    """Split text into offset-exact sentences/bullet clauses (DR-08).

    Returns ``(sentence_records, bullets_split_count)`` where every record satisfies
    ``raw_text[rec["char_start"]:rec["char_end"]] == rec["raw_text"]``.
    """
    if not raw_text or not raw_text.strip():
        return [], 0

    if not split_bullets:
        # Raw Punkt baseline (used for preprocessing ablation against cleaned view).
        masked, _ = mask_running_footers(raw_text, company_name=company_name) if mask_footers else (raw_text, 0)
        sents = tokenizer.split(masked)
        records: list[dict[str, object]] = []
        cursor = 0
        for sent in sents:
            pos = masked.find(sent, cursor)
            if pos == -1:
                pos = _find_normalized_span(masked, sent, cursor)
            if pos == -1:
                continue
            end = min(len(raw_text), pos + len(sent))
            cursor = end
            raw_slice = raw_text[pos:end]
            indexed = _WHITESPACE.sub(" ", masked[pos:end]).strip()
            if not indexed:
                continue
            records.append(
                {
                    "paragraph_index": 0,
                    "char_start": pos,
                    "char_end": end,
                    "raw_text": raw_slice,
                    "indexed_text": indexed,
                    "context_stem": "",
                    "is_bullet": False,
                    "had_footer_masked": masked[pos:end] != raw_slice,
                }
            )
        return records, 0

    paragraphs = split_paragraphs_with_offsets(
        raw_text,
        company_name=company_name,
        mask_footers=mask_footers,
    )
    records = []
    bullets_split = 0
    active_stem = ""

    for p_idx, (p_start, p_end, p_indexed, p_masked) in enumerate(paragraphs):
        raw_para = raw_text[p_start:p_end]
        is_explicit_bullet = bool(_BULLET_START.match(p_indexed))
        is_semicolon_item = bool(active_stem) and (
            p_indexed.endswith(";")
            or p_indexed.endswith("; and")
            or p_indexed.endswith("; or")
            or (p_indexed[:1].islower())
        )
        is_bullet_unit = is_explicit_bullet or is_semicolon_item

        if is_bullet_unit:
            bullets_split += 1
            # Keep bullet concise as its own unit, or split internal sentences if long.
            sub_sents = tokenizer.split(p_indexed) if len(p_indexed.split()) > 60 else [p_indexed]
            local_cursor = p_start
            for s_text in sub_sents:
                span = _locate_subspan(raw_text, s_text, local_cursor, p_end)
                if span is None:
                    continue
                s_start, s_end = span
                local_cursor = s_end
                raw_slice = raw_text[s_start:s_end]
                idx_slice = _WHITESPACE.sub(" ", raw_slice).strip()
                if not idx_slice:
                    continue
                records.append(
                    {
                        "paragraph_index": p_idx,
                        "char_start": s_start,
                        "char_end": s_end,
                        "raw_text": raw_slice,
                        "indexed_text": idx_slice,
                        "context_stem": active_stem,
                        "is_bullet": True,
                        "had_footer_masked": p_masked,
                    }
                )
            # Clear stem if this bullet closes the list with a period (and no trailing semicolon).
            if p_indexed.endswith(".") and not p_indexed.endswith(";"):
                active_stem = ""
            continue

        # Regular paragraph: update active_stem if this paragraph introduces a list with ':'.
        para_sents = tokenizer.split(p_indexed)
        local_cursor = p_start
        last_sent_clean = ""
        for s_text in para_sents:
            span = _locate_subspan(raw_text, s_text, local_cursor, p_end)
            if span is None:
                continue
            s_start, s_end = span
            local_cursor = s_end
            raw_slice = raw_text[s_start:s_end]
            idx_slice = _WHITESPACE.sub(" ", raw_slice).strip()
            if not idx_slice:
                continue
            records.append(
                {
                    "paragraph_index": p_idx,
                    "char_start": s_start,
                    "char_end": s_end,
                    "raw_text": raw_slice,
                    "indexed_text": idx_slice,
                    "context_stem": "",
                    "is_bullet": False,
                    "had_footer_masked": p_masked,
                }
            )
            last_sent_clean = idx_slice

        if p_indexed.rstrip().endswith(":"):
            active_stem = last_sent_clean or p_indexed
        else:
            active_stem = ""

    return records, bullets_split


def build_sliding_windows_with_offsets(
    raw_text: str,
    *,
    window_words: int,
    stride_words: int,
    company_name: str = "",
    mask_footers: bool = True,
) -> list[tuple[int, int, str, bool]]:
    """Build word-bounded sliding windows with exact offsets back to ``raw_text``."""
    masked, _ = mask_running_footers(raw_text, company_name=company_name) if mask_footers else (raw_text, 0)
    token_spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", masked)]
    if not token_spans:
        return []
    windows: list[tuple[int, int, str, bool]] = []
    step = max(1, stride_words)
    n = len(token_spans)
    start_idx = 0
    while start_idx < n:
        end_idx = min(n, start_idx + window_words)
        c_start = token_spans[start_idx][0]
        c_end = token_spans[end_idx - 1][1]
        raw_slice = raw_text[c_start:c_end]
        idx_slice = _WHITESPACE.sub(" ", masked[c_start:c_end]).strip()
        if idx_slice:
            windows.append((c_start, c_end, idx_slice, masked[c_start:c_end] != raw_slice))
        if end_idx >= n:
            break
        start_idx += step
    return windows


def build_filing_retrieval_units(
    *,
    accession_number: str,
    ticker: str,
    report_date: str,
    factors: Sequence[RiskFactor],
    item_1c_text: str = "",
    company_name: str = "",
    clean_view: bool = True,
    window_sizes: Sequence[int] = (128, 256, 512),
) -> FilingRetrievalUnits:
    """Build factor, paragraph, sentence, and sliding-window units for Item 1A + 1C."""
    mask_footers = clean_view
    split_bullets = clean_view
    factor_units: list[RetrievalUnit] = []
    paragraph_units: list[RetrievalUnit] = []
    sentence_units: list[RetrievalUnit] = []
    window_units: dict[int, list[RetrievalUnit]] = {w: [] for w in window_sizes}
    total_footers_masked = 0
    total_bullets_split = 0

    def _add_source(
        *,
        item: Literal["1A", "1C"],
        factor_order: int,
        heading: str,
        category: str,
        raw_text: str,
    ) -> None:
        nonlocal total_footers_masked, total_bullets_split
        if not raw_text.strip():
            return
        indexed_factor, masked_cnt = clean_indexed_text(
            raw_text, company_name=company_name, mask_footers=mask_footers
        )
        total_footers_masked += masked_cnt
        factor_units.append(
            RetrievalUnit(
                unit_id=_unit_id(accession_number, item, factor_order, "factor", 0, 0, len(raw_text)),
                granularity="factor",
                accession_number=accession_number,
                ticker=ticker,
                report_date=report_date,
                item=item,
                factor_order=factor_order,
                factor_heading=heading,
                factor_category=category,
                unit_index=len(factor_units),
                paragraph_index=0,
                char_start=0,
                char_end=len(raw_text),
                raw_text=raw_text,
                indexed_text=indexed_factor,
                had_footer_masked=masked_cnt > 0,
            )
        )

        # Paragraphs
        paras = split_paragraphs_with_offsets(
            raw_text, company_name=company_name, mask_footers=mask_footers
        )
        for p_idx, (p_start, p_end, p_indexed, p_masked) in enumerate(paras):
            paragraph_units.append(
                RetrievalUnit(
                    unit_id=_unit_id(accession_number, item, factor_order, "paragraph", p_idx, p_start, p_end),
                    granularity="paragraph",
                    accession_number=accession_number,
                    ticker=ticker,
                    report_date=report_date,
                    item=item,
                    factor_order=factor_order,
                    factor_heading=heading,
                    factor_category=category,
                    unit_index=len(paragraph_units),
                    paragraph_index=p_idx,
                    char_start=p_start,
                    char_end=p_end,
                    raw_text=raw_text[p_start:p_end],
                    indexed_text=p_indexed,
                    had_footer_masked=p_masked,
                )
            )

        # Sentences (with neighbor context within the same factor)
        sent_recs, b_cnt = split_sentences_with_offsets(
            raw_text,
            company_name=company_name,
            mask_footers=mask_footers,
            split_bullets=split_bullets,
        )
        total_bullets_split += b_cnt
        for idx, rec in enumerate(sent_recs):
            prev_s = str(sent_recs[idx - 1]["indexed_text"]) if idx > 0 else ""
            next_s = str(sent_recs[idx + 1]["indexed_text"]) if idx + 1 < len(sent_recs) else ""
            s_start = int(rec["char_start"])
            s_end = int(rec["char_end"])
            sentence_units.append(
                RetrievalUnit(
                    unit_id=_unit_id(accession_number, item, factor_order, "sentence", idx, s_start, s_end),
                    granularity="sentence",
                    accession_number=accession_number,
                    ticker=ticker,
                    report_date=report_date,
                    item=item,
                    factor_order=factor_order,
                    factor_heading=heading,
                    factor_category=category,
                    unit_index=len(sentence_units),
                    paragraph_index=int(rec["paragraph_index"]),
                    char_start=s_start,
                    char_end=s_end,
                    raw_text=str(rec["raw_text"]),
                    indexed_text=str(rec["indexed_text"]),
                    context_stem=str(rec["context_stem"]),
                    prev_sentence=prev_s,
                    next_sentence=next_s,
                    is_bullet=bool(rec["is_bullet"]),
                    had_footer_masked=bool(rec["had_footer_masked"]),
                )
            )

        # Sliding windows (~1.33 tok/word approximation -> word window = round(B * 0.75))
        for tok_budget in window_sizes:
            win_words = max(32, int(round(tok_budget * 0.75)))
            stride_words = max(16, win_words // 2)
            wins = build_sliding_windows_with_offsets(
                raw_text,
                window_words=win_words,
                stride_words=stride_words,
                company_name=company_name,
                mask_footers=mask_footers,
            )
            for w_idx, (w_start, w_end, w_indexed, w_masked) in enumerate(wins):
                window_units[tok_budget].append(
                    RetrievalUnit(
                        unit_id=_unit_id(
                            accession_number, item, factor_order, f"window_{tok_budget}", w_idx, w_start, w_end
                        ),
                        granularity="window",
                        accession_number=accession_number,
                        ticker=ticker,
                        report_date=report_date,
                        item=item,
                        factor_order=factor_order,
                        factor_heading=heading,
                        factor_category=category,
                        unit_index=len(window_units[tok_budget]),
                        paragraph_index=0,
                        char_start=w_start,
                        char_end=w_end,
                        raw_text=raw_text[w_start:w_end],
                        indexed_text=w_indexed,
                        had_footer_masked=w_masked,
                    )
                )

    for factor in factors:
        _add_source(
            item="1A",
            factor_order=factor.order,
            heading=factor.heading,
            category=factor.category or "",
            raw_text=factor.text,
        )

    if item_1c_text and item_1c_text.strip():
        heading_1c = "Item 1C. Cybersecurity"
        first_line = item_1c_text.strip().splitlines()[0].strip()
        if _ITEM_1C_HEADING.match(first_line) and len(first_line) <= 120:
            heading_1c = first_line
        _add_source(
            item="1C",
            factor_order=0,
            heading=heading_1c,
            category="Cybersecurity (Item 1C)",
            raw_text=item_1c_text,
        )

    return FilingRetrievalUnits(
        accession_number=accession_number,
        ticker=ticker,
        report_date=report_date,
        clean_view=clean_view,
        factors=tuple(factor_units),
        paragraphs=tuple(paragraph_units),
        sentences=tuple(sentence_units),
        windows={k: tuple(v) for k, v in window_units.items()},
        footers_masked=total_footers_masked,
        bullets_split=total_bullets_split,
    )


def _unit_id(
    accession: str,
    item: str,
    factor_order: int,
    granularity: str,
    idx: int,
    start: int,
    end: int,
) -> str:
    raw = f"{accession}|{item}|{factor_order}|{granularity}|{idx}|{start}|{end}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]
    return f"{accession}:{item}:f{factor_order}:{granularity}:{idx}:{digest}"


def _normalize_company(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.casefold()).strip()


def _find_normalized_span(haystack: str, needle: str, start: int) -> int:
    """Locate needle ignoring internal whitespace differences."""
    words = needle.split()
    if not words:
        return -1
    pattern = r"\s+".join(re.escape(w) for w in words[: min(len(words), 12)])
    match = re.search(pattern, haystack[start:])
    return start + match.start() if match else -1


def _locate_subspan(raw_text: str, needle: str, start: int, end: int) -> tuple[int, int] | None:
    """Find exact ``(char_start, char_end)`` of ``needle`` inside ``raw_text[start:end]``."""
    segment = raw_text[start:end]
    direct = segment.find(needle)
    if direct != -1:
        return start + direct, start + direct + len(needle)
    words = needle.split()
    if not words:
        return None
    if len(words) == 1:
        m = re.search(re.escape(words[0]), segment)
        return (start + m.start(), start + m.end()) if m else None
    pattern = r"\s+".join(re.escape(w) for w in words)
    m = re.search(pattern, segment)
    if m:
        return start + m.start(), start + m.end()
    # Fallback using opening + closing anchors if punctuation differed slightly.
    open_pat = r"\s+".join(re.escape(w) for w in words[: min(4, len(words))])
    m_open = re.search(open_pat, segment)
    if not m_open:
        return None
    close_pat = r"\s+".join(re.escape(w) for w in words[-min(4, len(words)) :])
    m_close = re.search(close_pat, segment[m_open.start() :])
    if m_close:
        return start + m_open.start(), start + m_open.start() + m_close.end()
    return start + m_open.start(), end
