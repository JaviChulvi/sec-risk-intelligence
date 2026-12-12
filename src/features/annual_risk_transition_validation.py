"""Local, network-free validation command for annual risk transitions."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import warnings
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

from src.data_extraction.edgar_crawler_adapter import extract_item_with_edgar_crawler
from src.data_extraction.sec_filings import FilingMetadata, SecFilingError
from src.features.annual_risk_transition import (
    DEFAULT_HEADING_WEIGHT,
    DEFAULT_MATCH_THRESHOLD,
    AnnualRiskSnapshot,
    AnnualRiskTransitionBuilder,
)
from src.text_analysis.risk_factors import BoldHeadingDetector, RiskFactorSegmenter


DEFAULT_WORK_DIR = Path("tmp/annual_risk_transition_validation")
_ACCESSION_DIGITS = re.compile(r"(?<!\d)(\d{18})(?!\d)")
_CIK_PREFIX = re.compile(r"^(\d+)_")


@dataclass(frozen=True)
class LocalAnnualFilingInput:
    """A downloaded annual filing and the metadata unavailable from inline XBRL."""

    html_path: Path
    filing_date: str
    accession_number: str | None = None
    report_date: str | None = None
    # Filings before inline XBRL (about 2019) carry no dei tags: pass SEC metadata.
    cik: str | None = None
    company: str | None = None


@dataclass(frozen=True)
class LoadedAnnualRiskSnapshot:
    """Snapshot plus local provenance used by the validation report."""

    snapshot: AnnualRiskSnapshot
    source_path: str
    source_sha256: str
    item_1a_word_count: int

    def summary(self) -> dict[str, Any]:
        return {
            "source_path": self.source_path,
            "source_sha256": self.source_sha256,
            "item_1a_word_count": self.item_1a_word_count,
            "segmented_factor_count": len(self.snapshot.factors),
            "filing": {
                "company": self.snapshot.metadata.company,
                "ticker": self.snapshot.metadata.ticker,
                "cik": self.snapshot.metadata.cik,
                "form": self.snapshot.metadata.form,
                "filing_date": self.snapshot.metadata.filing_date,
                "report_date": self.snapshot.metadata.report_date,
                "accession_number": self.snapshot.metadata.accession_number,
            },
        }


class LocalAnnualRiskSnapshotLoader:
    """Extract and segment Item 1A from an existing local HTML filing."""

    def __init__(self, *, work_dir: Path = DEFAULT_WORK_DIR) -> None:
        self.work_dir = Path(work_dir)

    def load(
        self,
        filing: LocalAnnualFilingInput,
        *,
        company_key: str,
        ticker: str = "",
    ) -> LoadedAnnualRiskSnapshot:
        path = filing.html_path.resolve()
        if not path.is_file():
            raise ValueError(f"Local filing HTML does not exist: {filing.html_path}")
        html = path.read_text(encoding="utf-8")
        metadata = self._metadata(filing, html=html, ticker=ticker)
        item_text = extract_item_with_edgar_crawler(
            metadata=metadata,
            filing_html=html,
            item="1A",
            cache_dir=self.work_dir,
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
            detector = BoldHeadingDetector.from_html(html)
        factors = RiskFactorSegmenter(
            detector, company_name=metadata.company
        ).segment(item_text)
        if not factors:
            raise SecFilingError(
                f"Item 1A was extracted but no risk-factor headings were segmented from {path.name}"
            )
        return LoadedAnnualRiskSnapshot(
            snapshot=AnnualRiskSnapshot.create(
                company_key=company_key,
                metadata=metadata,
                factors=factors,
            ),
            source_path=_portable_path(path),
            source_sha256=_file_sha256(path),
            item_1a_word_count=len(item_text.split()),
        )

    @staticmethod
    def _metadata(
        filing: LocalAnnualFilingInput,
        *,
        html: str,
        ticker: str,
    ) -> FilingMetadata:
        soup = _inline_xbrl_soup(html)
        form = _dei_value(soup, "dei:DocumentType") or "10-K"
        if form.upper() != "10-K":
            raise ValueError(f"Local filing must be a 10-K, got {form!r}")
        company = (
            _dei_value(soup, "dei:EntityRegistrantName")
            or filing.company
            or ticker
            or "Unknown company"
        )
        cik = (
            _dei_value(soup, "dei:EntityCentralIndexKey")
            or filing.cik
            or _cik_from_filename(filing.html_path)
        )
        if not cik:
            raise ValueError(
                f"Could not infer CIK from inline XBRL or filename: {filing.html_path.name}"
            )
        report_date = filing.report_date or _parse_report_date(
            _dei_value(soup, "dei:DocumentPeriodEndDate")
        )
        if not report_date:
            raise ValueError(
                "Could not infer report date; provide --prior-report-date/--current-report-date"
            )
        accession = filing.accession_number or _accession_from_filename(filing.html_path)
        if not accession:
            raise ValueError(
                "Could not infer accession number; provide the corresponding --*-accession-number"
            )
        _validate_iso_date(filing.filing_date, "filing_date")
        _validate_iso_date(report_date, "report_date")
        return FilingMetadata(
            company=company,
            ticker=ticker,
            cik=cik,
            form="10-K",
            filing_date=filing.filing_date,
            report_date=report_date,
            accession_number=accession,
            primary_document=filing.html_path.name,
            document_url=f"local:{_portable_path(filing.html_path.resolve())}",
        )


class LocalAnnualRiskTransitionValidator:
    """Build a transition report from two downloaded filings without network access."""

    def __init__(
        self,
        *,
        loader: LocalAnnualRiskSnapshotLoader | None = None,
        transition_builder: AnnualRiskTransitionBuilder | None = None,
    ) -> None:
        self.loader = loader or LocalAnnualRiskSnapshotLoader()
        self.transition_builder = transition_builder or AnnualRiskTransitionBuilder()

    def validate(
        self,
        *,
        company_key: str,
        prior: LocalAnnualFilingInput,
        current: LocalAnnualFilingInput,
        ticker: str = "",
    ) -> dict[str, Any]:
        if prior.html_path.resolve() == current.html_path.resolve():
            raise ValueError("Prior and current HTML paths must be different")
        prior_loaded = self.loader.load(prior, company_key=company_key, ticker=ticker)
        current_loaded = self.loader.load(current, company_key=company_key, ticker=ticker)
        transition = self.transition_builder.build(
            prior_loaded.snapshot,
            current_loaded.snapshot,
        )
        return {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "purpose": "local_annual_risk_transition_validation",
            "network_access": False,
            "inputs": {
                "prior": prior_loaded.summary(),
                "current": current_loaded.summary(),
            },
            "transition": transition.to_dict(),
            "limitations": [
                "Lexical matching is not semantic equivalence.",
                "Editorial, incremental and substantive labels are heuristic candidates.",
                "One-to-one matching does not represent split or merged risk factors.",
                "Matching and classification thresholds require manually reviewed filing pairs.",
            ],
        }

    def build(
        self,
        *,
        company_key: str,
        prior: LocalAnnualFilingInput,
        current: LocalAnnualFilingInput,
        output_path: Path,
        ticker: str = "",
    ) -> dict[str, Any]:
        result = self.validate(
            company_key=company_key,
            prior=prior,
            current=current,
            ticker=ticker,
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract, segment and compare two downloaded 10-K HTML files without network access"
    )
    parser.add_argument("--company-key", required=True)
    parser.add_argument("--ticker", default="")
    parser.add_argument("--prior-html", type=Path, required=True)
    parser.add_argument("--prior-filing-date", required=True)
    parser.add_argument("--prior-report-date")
    parser.add_argument("--prior-accession-number")
    parser.add_argument("--current-html", type=Path, required=True)
    parser.add_argument("--current-filing-date", required=True)
    parser.add_argument("--current-report-date")
    parser.add_argument("--current-accession-number")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--match-threshold", type=float, default=DEFAULT_MATCH_THRESHOLD)
    parser.add_argument("--heading-weight", type=float, default=DEFAULT_HEADING_WEIGHT)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    validator = LocalAnnualRiskTransitionValidator(
        loader=LocalAnnualRiskSnapshotLoader(work_dir=args.work_dir),
        transition_builder=AnnualRiskTransitionBuilder(
            match_threshold=args.match_threshold,
            heading_weight=args.heading_weight,
        ),
    )
    result = validator.build(
        company_key=args.company_key,
        prior=LocalAnnualFilingInput(
            html_path=args.prior_html,
            filing_date=args.prior_filing_date,
            accession_number=args.prior_accession_number,
            report_date=args.prior_report_date,
        ),
        current=LocalAnnualFilingInput(
            html_path=args.current_html,
            filing_date=args.current_filing_date,
            accession_number=args.current_accession_number,
            report_date=args.current_report_date,
        ),
        output_path=args.output,
        ticker=args.ticker,
    )
    summary = result["transition"]["summary"]
    print(
        json.dumps(
            {
                "output": str(args.output),
                "prior_factor_count": summary["prior_factor_count"],
                "current_factor_count": summary["current_factor_count"],
                "matched_factor_count": summary["matched_factor_count"],
                "unchanged_factor_count": summary["unchanged_factor_count"],
                "editorial_factor_count": summary["editorial_factor_count"],
                "incremental_factor_count": summary["incremental_factor_count"],
                "substantive_factor_count": summary["substantive_factor_count"],
                "unclear_factor_count": summary["unclear_factor_count"],
                "added_factor_count": summary["added_factor_count"],
                "removed_factor_count": summary["removed_factor_count"],
            },
            indent=2,
        )
    )


def _inline_xbrl_soup(html: str) -> BeautifulSoup:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
        return BeautifulSoup(html, "lxml")


def _dei_value(soup: BeautifulSoup, name: str) -> str:
    expected = name.casefold()
    for element in soup.find_all(attrs={"name": True}):
        if str(element.get("name") or "").casefold() == expected:
            return element.get_text(" ", strip=True)
    return ""


def _parse_report_date(value: str) -> str:
    cleaned = re.sub(r"\s+", " ", value).replace(" ,", ",").strip()
    if not cleaned:
        return ""
    for date_format in ("%Y-%m-%d", "%B %d, %Y", "%b %d, %Y"):
        try:
            return datetime.strptime(cleaned, date_format).date().isoformat()
        except ValueError:
            continue
    return ""


def _accession_from_filename(path: Path) -> str:
    matches = _ACCESSION_DIGITS.findall(path.stem)
    if not matches:
        return ""
    digits = matches[-1]
    return f"{digits[:10]}-{digits[10:12]}-{digits[12:]}"


def _cik_from_filename(path: Path) -> str:
    match = _CIK_PREFIX.match(path.name)
    return match.group(1) if match else ""


def _validate_iso_date(value: str, label: str) -> None:
    try:
        date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"{label} must use ISO YYYY-MM-DD format") from exc


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _portable_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return path.name


if __name__ == "__main__":
    main()
