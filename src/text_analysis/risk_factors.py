"""Segment a 10-K Item 1A section into its individual risk factors.

Filers structure Item 1A as a two-level hierarchy: bold *category* headers
("Regulatory", "Market", "Credit") that group several bold *risk factor*
headings, each followed by body paragraphs. edgar-crawler flattens the HTML to
plain text and drops the bold styling, so the hierarchy has to be recovered.

Two detectors reconstruct it:

``BoldHeadingDetector``
    Reads the bold runs straight from the filing HTML and matches them against
    the extracted lines. Exact, and the preferred option whenever the raw HTML
    is at hand (``data/edgar_crawler_live/RAW_FILINGS``).

``HeuristicHeadingDetector``
    Fallback for text-only inputs: a short declarative line followed by a long
    paragraph. Cheaper but noisier — it both misses headings and promotes body
    sentences, so prefer the bold detector when the HTML is available.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Protocol

from src.text_analysis.sentences import count_sentences

# Page furniture and section titles that are bold but carry no risk content.
_FURNITURE = re.compile(r"^(part\s+[ivx]+|item\s+\d+[a-z]?(\.|\s|$)|summary$|other$)", re.IGNORECASE)
_BULLET_PREFIXES = ("•", "▪", "·", "-", "*", "•")
_WHITESPACE = re.compile(r"\s+")

# ``font-weight:700`` (JPM, BAC) and ``font-weight:bold`` (older filers) both
# mark headings; anything at 600+ is bold in practice.
_FONT_WEIGHT = re.compile(r"font-weight\s*:\s*([a-z0-9]+)", re.IGNORECASE)
_BOLD_WEIGHTS = frozenset({"bold", "bolder"})
_BOLD_TAGS = frozenset({"b", "strong"})
# A bold run never spans two of these: each renders as its own line of text.
_BLOCK_TAGS = frozenset(
    {
        "address", "article", "blockquote", "body", "center", "dd", "div", "dl",
        "dt", "footer", "h1", "h2", "h3", "h4", "h5", "h6", "header", "html",
        "li", "ol", "p", "pre", "section", "table", "tbody", "td", "tfoot", "th",
        "thead", "tr", "ul",
    }
)
_INVISIBLE_TAGS = frozenset({"head", "script", "style", "title"})
# lxml decodes ``&#146;`` and its neighbours as C1 control characters, while
# edgar-crawler renders them as HTML5 does, through windows-1252 (``’``, ``“``,
# ``—``). Without this, pre-2016 headings with an apostrophe never match.
_WINDOWS_1252_CONTROLS = {
    code: bytes([code]).decode("cp1252")
    for code in range(0x80, 0xA0)
    if code not in (0x81, 0x8D, 0x8F, 0x90, 0x9D)
}

# A bold run this short with no terminal period is a category header, not a
# risk factor (e.g. "Regulatory", "Business Operations").
_CATEGORY_MAX_CHARS = 40
_RELATED_RISKS_CATEGORY = re.compile(r"^risks related to\b", re.IGNORECASE)
_PAGE_NUMBER = re.compile(r"^\d{1,3}\.$")

# A bold run that opens a longer line is its inline heading only if it is long
# enough not to be a stray bold phrase ("as of December 31,", "Mark Zuckerberg"),
# or a complete short sentence ("We face intense competition.", MSFT 2006-2011).
_MIN_INLINE_HEADING_CHARS = 35
_MIN_INLINE_SENTENCE_CHARS = 15

# Some filers (AMZN) write every factor heading in title case and without a
# terminal period, so length and punctuation cannot tell it from a category or
# a subheading. Title case plus body text right below it can.
_WORD = re.compile(r"[^\W\d_][\w'’-]*")
_TITLE_CASE_MINOR_WORDS = frozenset(
    {
        "a", "an", "and", "as", "at", "but", "by", "for", "from", "in", "into",
        "nor", "of", "on", "onto", "or", "per", "than", "the", "to", "upon",
        "via", "with",
    }
)
_TITLE_CASE_MIN_WORDS = 4
_TITLE_CASE_MIN_SHARE = 0.8

# A bold line printed this often in one Item 1A is a running page header.
_RUNNING_HEADER_MIN_REPEATS = 3
_PAGE_BREAK = re.compile(r"page", re.IGNORECASE)


def normalize(text: str) -> str:
    """Collapse whitespace and case-fold, for matching HTML runs to text lines."""
    return _WHITESPACE.sub(" ", text).strip().lower()


@dataclass(frozen=True)
class RiskFactor:
    """One risk factor: its heading, its body, and the category it sits under."""

    order: int
    heading: str
    body: str
    category: str | None = None

    @property
    def text(self) -> str:
        return f"{self.heading}\n{self.body}" if self.body else self.heading

    @property
    def word_count(self) -> int:
        return len(self.text.split())

    @property
    def sentence_count(self) -> int:
        return count_sentences(self.text)


class HeadingDetector(Protocol):
    """Decides, line by line, what role a line plays in the section."""

    def is_heading(self, line: str, next_line: str) -> bool: ...

    def is_category(self, line: str) -> bool: ...

    def split_heading(self, line: str, next_line: str) -> tuple[str, str] | None: ...


class BoldRunExtractor:
    """Collect the text a browser would render bold, one run per contiguous stretch.

    Boldness is decided per text node, as CSS does: the nearest ancestor that
    declares ``font-weight`` wins, and ``<b>``/``<strong>`` count as bold when
    no closer declaration overrides them. That covers ``<font>``, ``<div>`` and
    ``<p>`` styles, styles inherited from a container, and containers whose
    body switches back to ``font-weight:normal`` (MSFT 2017–2019, where only
    the leading sentence of the paragraph is bold).

    Consecutive bold text inside the same block element forms one run; a block
    boundary, a ``<br>`` or any non-blank normal-weight text ends it.
    """

    def extract(self, html: str) -> list[str]:
        from bs4 import BeautifulSoup
        from bs4.element import NavigableString, PreformattedString, Tag

        soup = BeautifulSoup(html, "lxml")
        weights: dict[int, bool] = {}
        runs: list[str] = []
        pieces: list[str] = []
        block: Tag | None = None

        def close() -> None:
            text = _WHITESPACE.sub(" ", "".join(pieces)).strip()
            text = text.translate(_WINDOWS_1252_CONTROLS)
            if text:
                runs.append(text)
            pieces.clear()

        for node in soup.descendants:
            if isinstance(node, Tag):
                if node.name == "br" or node.name in _BLOCK_TAGS:
                    close()
                continue
            # Comments, doctypes and processing instructions are never rendered.
            if not isinstance(node, NavigableString) or isinstance(node, PreformattedString):
                continue
            parent = node.parent
            if parent is None or self._is_invisible(parent):
                continue
            text = str(node)
            node_block = self._block_of(parent)
            if node_block is not block:
                close()
                block = node_block
            if self._is_bold(parent, weights):
                pieces.append(text)
            elif text.strip():
                close()
            elif pieces:
                pieces.append(text)
        close()
        return runs

    @staticmethod
    def _block_of(element: Any) -> Any:
        while element is not None and element.name not in _BLOCK_TAGS:
            element = element.parent
        return element

    @staticmethod
    def _is_invisible(element: Any) -> bool:
        while element is not None:
            if element.name in _INVISIBLE_TAGS:
                return True
            element = element.parent
        return False

    @staticmethod
    def _is_bold(element: Any, weights: dict[int, bool]) -> bool:
        """Effective weight of ``element``, memoised by identity in ``weights``."""
        chain = []
        bold = False
        while element is not None and element.name != "[document]":
            known = weights.get(id(element))
            if known is not None:
                bold = known
                break
            chain.append(element)
            declared = _declared_bold(element)
            if declared is not None:
                bold = declared
                break
            element = element.parent
        # Every element visited before the deciding one inherits its weight.
        for visited in chain:
            weights[id(visited)] = bold
        return bold


def _declared_bold(element: Any) -> bool | None:
    """``True``/``False`` if ``element`` itself sets the weight, else ``None``."""
    declarations = _FONT_WEIGHT.findall(element.get("style") or "")
    if declarations:
        value = declarations[-1].lower()
        return value in _BOLD_WEIGHTS or (value.isdigit() and int(value) >= 600)
    if element.name in _BOLD_TAGS:
        return True
    return None


class BoldHeadingDetector:
    """Headings recovered from the bold runs of the original filing HTML."""

    def __init__(self, bold_runs: Iterable[str]) -> None:
        self._bold = frozenset(normalize(run) for run in bold_runs if run.strip())
        self._prefixes = tuple(sorted(self._bold, key=len, reverse=True))

    @classmethod
    def from_html(cls, html: str) -> BoldHeadingDetector:
        """Collect every bold text run in ``html``.

        Parsing the whole filing is deliberate: the runs are only ever used as a
        lookup set, so there is no need to locate Item 1A here — the caller
        already holds the extracted section text.
        """
        return cls(BoldRunExtractor().extract(html))

    def is_heading(self, line: str, next_line: str) -> bool:
        if not self._is_bold(line) or _is_furniture(line):
            return False
        return not self.is_category(line)

    def is_category(self, line: str) -> bool:
        if not self._is_bold(line) or _is_furniture(line):
            return False
        return not line.endswith(".") and (
            len(line) <= _CATEGORY_MAX_CHARS
            or bool(_RELATED_RISKS_CATEGORY.match(line))
        )

    def _is_bold(self, line: str) -> bool:
        return normalize(line) in self._bold

    def split_heading(self, line: str, next_line: str) -> tuple[str, str] | None:
        if self.is_heading(line, next_line):
            return line, ""
        normalized = normalize(line)
        for prefix in self._prefixes:
            if not _is_heading_prefix(prefix) or not normalized.startswith(prefix):
                continue
            if len(normalized) == len(prefix) or normalized[len(prefix)].isalnum():
                continue
            pattern = r"\s+".join(re.escape(word) for word in prefix.split())
            match = re.match(pattern, line, re.IGNORECASE)
            if match is None:
                continue
            heading = line[: match.end()].strip()
            if self.is_heading(heading, next_line):
                return heading, line[match.end() :].strip()
        return None


class HeuristicHeadingDetector:
    """Length-based fallback: a short declarative line before a long paragraph."""

    def __init__(
        self,
        *,
        min_chars: int = 40,
        max_chars: int = 250,
        min_body_chars: int = 300,
    ) -> None:
        self.min_chars = min_chars
        self.max_chars = max_chars
        self.min_body_chars = min_body_chars

    def is_heading(self, line: str, next_line: str) -> bool:
        if _is_bullet(line) or _is_furniture(line):
            return False
        if not self.min_chars <= len(line) <= self.max_chars:
            return False
        # A trailing colon introduces a bullet list; a lowercase start means the
        # line is a fragment of a paragraph broken by extraction.
        if line.endswith(":") or not line[:1].isupper():
            return False
        return not _is_bullet(next_line) and len(next_line) >= self.min_body_chars

    def is_category(self, line: str) -> bool:
        # Without styling there is no reliable way to tell a category header from
        # a stray short line, so the heuristic detector reports no categories.
        return False

    def split_heading(self, line: str, next_line: str) -> tuple[str, str] | None:
        return (line, "") if self.is_heading(line, next_line) else None


class RiskFactorSegmenter:
    """Split an Item 1A section into :class:`RiskFactor` objects."""

    def __init__(self, detector: HeadingDetector, *, company_name: str | None = None) -> None:
        self.detector = detector
        self.company_name = normalize(company_name) if company_name else None

    def segment(self, text: str) -> list[RiskFactor]:
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        lines = self._remove_page_headers(lines)
        # Some filings put a bulleted risk summary before the full factors.
        # Its bold category labels must not become factors with summary bullets as bodies.
        summary_start = next(
            (i for i, line in enumerate(lines) if normalize(line) == "risk factors summary"),
            None,
        )
        if summary_start is not None:
            detail_start = next(
                (
                    i for i in range(summary_start + 1, len(lines))
                    if normalize(lines[i]) == "risk factors"
                ),
                None,
            )
            if detail_start is not None:
                lines = lines[detail_start + 1 :]
        factors: list[RiskFactor] = []
        category: str | None = None
        heading: str | None = None
        body: list[str] = []

        def flush() -> None:
            if heading is not None:
                factors.append(
                    RiskFactor(
                        order=len(factors) + 1,
                        heading=heading,
                        body="\n".join(body).strip(),
                        category=category,
                    )
                )

        for index, line in enumerate(lines):
            next_line = lines[index + 1] if index + 1 < len(lines) else ""
            following_line = lines[index + 2] if index + 2 < len(lines) else ""
            next_is_heading = self.detector.split_heading(next_line, following_line) is not None
            if self._is_title_case_heading(line, next_line, next_is_heading):
                flush()
                heading, body = line, []
                continue
            if self.detector.is_category(line) and (
                heading is None
                or next_is_heading
                or self._is_explicit_category(line)
            ):
                flush()
                heading, body = None, []
                category = line
                continue
            split = self.detector.split_heading(line, next_line)
            if split is not None:
                if heading is not None and self._stays_in_body(split, heading, body):
                    body.append(line)
                    continue
                flush()
                heading, inline_body = split
                body = [inline_body] if inline_body else []
            elif heading is not None:
                body.append(line)
        flush()
        return factors

    def _is_title_case_heading(self, line: str, next_line: str, next_is_heading: bool) -> bool:
        """A bold title-case line directly above body text opens a factor.

        It takes precedence over the category and subheading rules: a category
        is followed by a heading, not by prose, and real subheadings are written
        in sentence case (MSFT "Competition among platform-based ecosystems").
        """
        if not next_line or next_is_heading or self.detector.is_category(next_line):
            return False
        if not (self.detector.is_category(line) or self.detector.is_heading(line, next_line)):
            return False
        # "Risks Related to ..." is a category by its wording, even when an
        # introduction or a summary list follows it (TSLA 2011, META 2020+).
        if _RELATED_RISKS_CATEGORY.match(line):
            return False
        return _is_title_case(line)

    @staticmethod
    def _stays_in_body(split: tuple[str, str], heading: str, body: list[str]) -> bool:
        """Whether a bold-looking line belongs to the current factor's body."""
        split_heading, inline_body = split
        # A short unpunctuated bold line on its own is a subheading of the body.
        if (
            not inline_body
            and len(split_heading) < 80
            and not split_heading.endswith((".", "!", "?"))
        ):
            return True
        # Some filers repeat the heading as the first sentence of its body
        # (META 2012-2014, TSLA 2021-2025): it is not a new factor.
        return not body and normalize(split_heading) == normalize(heading)

    @staticmethod
    def _is_explicit_category(line: str) -> bool:
        return (
            "risk" in normalize(line).split()
            or "risks" in normalize(line).split()
            or line.isupper()
        )

    def _remove_page_headers(self, lines: list[str]) -> list[str]:
        """Drop running page headers, and the page numbers printed next to them.

        A header is either the company name or a bold line repeated at least
        ``_RUNNING_HEADER_MIN_REPEATS`` times: a factor heading never appears
        more than twice (GOOGL 2015 prints "Alphabet Inc. and Google Inc." at
        every page break, while its SEC name is "Alphabet Inc.").
        """
        repeats = Counter(normalize(line) for line in lines)
        remove: set[int] = set()
        for index, line in enumerate(lines):
            if not self._is_page_header(line, repeats[normalize(line)]):
                continue
            remove.add(index)
            for neighbor in (index - 1, index + 1):
                if 0 <= neighbor < len(lines) and _PAGE_NUMBER.fullmatch(lines[neighbor]):
                    remove.add(neighbor)
        return [line for index, line in enumerate(lines) if index not in remove]

    def _is_page_header(self, line: str, repeats: int) -> bool:
        if self.company_name is not None and normalize(line) == self.company_name:
            return True
        # Older filings keep the SGML page-break marker as a "PAGE" line.
        if _PAGE_BREAK.fullmatch(line):
            return True
        return (
            repeats >= _RUNNING_HEADER_MIN_REPEATS
            and not _is_bullet(line)
            and len(_WORD.findall(line)) >= 2
            and (self.detector.is_heading(line, "") or self.detector.is_category(line))
        )


def _is_heading_prefix(prefix: str) -> bool:
    if len(prefix) >= _MIN_INLINE_HEADING_CHARS:
        return True
    return len(prefix) >= _MIN_INLINE_SENTENCE_CHARS and prefix.endswith(".")


def _is_title_case(line: str) -> bool:
    """Most words capitalised, as in "We Face Intense Competition".

    All-caps lines are excluded: they are category banners, not headings.
    """
    if line.isupper():
        return False
    words = _WORD.findall(line)
    if len(words) < _TITLE_CASE_MIN_WORDS:
        return False
    major = [word for word in words if word.lower() not in _TITLE_CASE_MINOR_WORDS]
    capitalised = sum(1 for word in major if word[0].isupper())
    return bool(major) and capitalised / len(major) >= _TITLE_CASE_MIN_SHARE


def _is_bullet(line: str) -> bool:
    return line.startswith(_BULLET_PREFIXES)


def _is_furniture(line: str) -> bool:
    return bool(_FURNITURE.match(line))
