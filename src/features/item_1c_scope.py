"""Date-gated Item 1C (Cybersecurity) scope loader preserving pre-2023 cache immutability.

Addresses Study 1 issue DR-05: calling ``edgar_crawler_adapter`` with ``item="1C"``
on pre-2023-12-15 filings triggers a full HTML re-extraction and raises
``SecFilingError``. This sibling module gates strictly on ``report_date >= 2023-12-15``
before touching the adapter or cache on disk, and explicitly separates
``ineligible``, ``extracted``, ``absent``, and ``extraction_failed`` outcomes.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Callable, Literal

from bs4 import XMLParsedAsHTMLWarning

from src.data_extraction.edgar_crawler_adapter import (
    DEFAULT_EDGAR_CACHE_DIR,
    cached_filing_filename,
    edgar_crawler_item_key,
    extract_filing_items_with_edgar_crawler,
    load_cached_extraction,
)
from src.data_extraction.sec_filings import FilingMetadata


# SEC cybersecurity disclosure rule (Item 1C) applies to 10-K fiscal years ending
# on or after December 15, 2023.
ITEM_1C_REQUIRED_FROM = "2023-12-15"

Item1CStatus = Literal["ineligible", "extracted", "absent", "extraction_failed"]


@dataclass(frozen=True)
class Item1CResult:
    """Structured result for a filing's Item 1C scope lookup."""

    status: Item1CStatus
    text: str
    report_date: str
    accession_number: str
    cache_hit: bool = False
    error: str = ""

    @property
    def eligible(self) -> bool:
        return self.status != "ineligible"

    @property
    def word_count(self) -> int:
        return len(self.text.split()) if self.text else 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "eligible": self.eligible,
            "report_date": self.report_date,
            "accession_number": self.accession_number,
            "word_count": self.word_count,
            "cache_hit": self.cache_hit,
            "error": self.error,
        }


def is_item_1c_eligible(report_date: str) -> bool:
    """Return True iff ISO ``report_date`` is on or after ``2023-12-15``."""
    cleaned = (report_date or "").strip()
    if not cleaned:
        return False
    parsed = date.fromisoformat(cleaned)
    cutoff = date.fromisoformat(ITEM_1C_REQUIRED_FROM)
    return parsed >= cutoff


def load_item_1c_safely(
    *,
    metadata: FilingMetadata,
    filing_html: str | None = None,
    html_path: Path | str | None = None,
    cache_dir: Path | str = DEFAULT_EDGAR_CACHE_DIR,
    extractor: Callable[..., dict[str, Any]] = extract_filing_items_with_edgar_crawler,
) -> Item1CResult:
    """Load Item 1C only when ``report_date >= 2023-12-15``, never crashing pre-2023 runs.

    For pre-2023-12-15 filings this returns ``status="ineligible"`` without reading
    HTML, invoking ``edgar-crawler``, or touching any file under ``cache_dir``.
    """
    report_date = metadata.report_date or ""
    try:
        eligible = is_item_1c_eligible(report_date)
    except ValueError as exc:
        return Item1CResult(
            status="extraction_failed",
            text="",
            report_date=report_date,
            accession_number=metadata.accession_number,
            error=f"Invalid report_date {report_date!r}: {exc}",
        )

    if not eligible:
        return Item1CResult(
            status="ineligible",
            text="",
            report_date=report_date,
            accession_number=metadata.accession_number,
        )

    item_key = edgar_crawler_item_key("1C")
    cache_path = Path(cache_dir)
    filename = cached_filing_filename(metadata)
    extracted_path = cache_path / "EXTRACTED_FILINGS" / metadata.form / f"{Path(filename).stem}.json"

    # Fast read-only cache check before loading raw HTML or calling the crawler.
    cached = load_cached_extraction(extracted_path) if extracted_path.exists() else None
    if cached is not None and item_key in cached:
        raw_val = cached.get(item_key)
        if isinstance(raw_val, str) and raw_val.strip():
            return Item1CResult(
                status="extracted",
                text=raw_val.strip(),
                report_date=report_date,
                accession_number=metadata.accession_number,
                cache_hit=True,
            )
        # Cached JSON explicitly contains an empty item_1C alongside valid items.
        if any(isinstance(v, str) and v.strip() for k, v in cached.items() if k.startswith("item_")):
            return Item1CResult(
                status="absent",
                text="",
                report_date=report_date,
                accession_number=metadata.accession_number,
                cache_hit=True,
            )

    html = filing_html
    if html is None:
        if html_path is None:
            return Item1CResult(
                status="extraction_failed",
                text="",
                report_date=report_date,
                accession_number=metadata.accession_number,
                error="Neither cached Item 1C nor filing_html/html_path was provided.",
            )
        path = Path(html_path)
        if not path.is_file():
            return Item1CResult(
                status="extraction_failed",
                text="",
                report_date=report_date,
                accession_number=metadata.accession_number,
                error=f"Filing HTML not found: {path.name}",
            )
        html = path.read_text(encoding="utf-8")

    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
            extracted = extractor(
                metadata=metadata,
                filing_html=html,
                items_to_extract=["1C"],
                cache_dir=cache_dir,
            )
    except Exception as exc:  # noqa: BLE001 - caller must quarantine failed eligible pairs
        return Item1CResult(
            status="extraction_failed",
            text="",
            report_date=report_date,
            accession_number=metadata.accession_number,
            error=f"{type(exc).__name__}: {exc}"[:500],
        )

    if not isinstance(extracted, dict) or not extracted:
        return Item1CResult(
            status="extraction_failed",
            text="",
            report_date=report_date,
            accession_number=metadata.accession_number,
            error="Extractor returned an empty payload.",
        )

    raw_val = extracted.get(item_key)
    if isinstance(raw_val, str) and raw_val.strip():
        return Item1CResult(
            status="extracted",
            text=raw_val.strip(),
            report_date=report_date,
            accession_number=metadata.accession_number,
            cache_hit=False,
        )

    has_other_items = any(
        isinstance(v, str) and v.strip()
        for k, v in extracted.items()
        if k.startswith("item_")
    )
    if has_other_items:
        return Item1CResult(
            status="absent",
            text="",
            report_date=report_date,
            accession_number=metadata.accession_number,
            cache_hit=False,
        )

    return Item1CResult(
        status="extraction_failed",
        text="",
        report_date=report_date,
        accession_number=metadata.accession_number,
        error="Extractor returned no populated 10-K items.",
    )
