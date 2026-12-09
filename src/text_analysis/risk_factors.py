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
from dataclasses import dataclass
from typing import Iterable, Protocol

from src.text_analysis.sentences import count_sentences

# Page furniture and section titles that are bold but carry no risk content.
_FURNITURE = re.compile(r"^(part\s+[ivx]+|item\s+\d+[a-z]?\.?\s|summary$|other$)", re.IGNORECASE)
_BULLET_PREFIXES = ("•", "▪", "·", "-", "*", "•")
_WHITESPACE = re.compile(r"\s+")

# ``font-weight:700`` (JPM, BAC) and ``font-weight:bold`` (older filers) both
# mark headings; anything at 600+ is bold in practice.
_BOLD_STYLE = re.compile(r"font-weight\s*:\s*(bold|[6-9]00)", re.IGNORECASE)
_BOLD_TAGS = ("b", "strong")

# A bold run this short with no terminal period is a category header, not a
# risk factor (e.g. "Regulatory", "Business Operations").
_CATEGORY_MAX_CHARS = 40
_RELATED_RISKS_CATEGORY = re.compile(r"^risks related to\b", re.IGNORECASE)
_PAGE_NUMBER = re.compile(r"^\d{1,3}\.$")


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
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "lxml")
        runs = []
        for element in soup.find_all(["span", "b", "strong"]):
            style = element.get("style") or ""
            if element.name in _BOLD_TAGS or _BOLD_STYLE.search(style):
                text = element.get_text(" ", strip=True)
                if text:
                    runs.append(text)
        return cls(runs)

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
            if len(prefix) < 35 or not normalized.startswith(prefix):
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
                if (
                    heading is not None
                    and not split[1]
                    and len(split[0]) < 80
                    and not split[0].endswith((".", "!", "?"))
                ):
                    body.append(line)
                    continue
                flush()
                heading, inline_body = split
                body = [inline_body] if inline_body else []
            elif heading is not None:
                body.append(line)
        flush()
        return factors

    @staticmethod
    def _is_explicit_category(line: str) -> bool:
        return (
            "risk" in normalize(line).split()
            or "risks" in normalize(line).split()
            or line.isupper()
        )

    def _remove_page_headers(self, lines: list[str]) -> list[str]:
        if self.company_name is None:
            return lines
        remove: set[int] = set()
        for index, line in enumerate(lines):
            if normalize(line) != self.company_name:
                continue
            remove.add(index)
            for neighbor in (index - 1, index + 1):
                if 0 <= neighbor < len(lines) and _PAGE_NUMBER.fullmatch(lines[neighbor]):
                    remove.add(neighbor)
        return [line for index, line in enumerate(lines) if index not in remove]


def _is_bullet(line: str) -> bool:
    return line.startswith(_BULLET_PREFIXES)


def _is_furniture(line: str) -> bool:
    return bool(_FURNITURE.match(line))
