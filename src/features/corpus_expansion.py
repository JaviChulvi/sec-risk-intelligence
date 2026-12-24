"""Dynamic S&P 500 multi-sector ticker resolution and 10-K corpus expansion (DR-16).

Resolves arbitrary S&P 500 tickers via ``SecCompanyClient.company_reference()``
without touching the frozen MAG7 ``COMPANY_CIKS`` table in
``src/features/annual_risk_transition_corpus.py`` (preserving ``b80af62d6785``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from src.data_extraction.filing_cache import SecFilingCache
from src.data_extraction.sec_filings import CompanyReference, FilingMetadata, SecCompanyClient, sec_user_agent
from src.features.annual_risk_transition_validation import (
    LoadedAnnualRiskSnapshot,
    LocalAnnualFilingInput,
    LocalAnnualRiskSnapshotLoader,
)
from src.features.item_1c_scope import Item1CResult, load_item_1c_safely
from src.features.transition_quality_gate import QualityThresholds, TransitionQualityGate


DEFAULT_SP500_RAW_DIR = Path("data/sp500_10k")
DEFAULT_SP500_WORK_DIR = Path("data/edgar_crawler_live")
DEFAULT_SP500_SINCE = "2019-01-01"

# Disjoint from MAG7 validation (AMZN) and test (META, TSLA): multi-sector S&P 500
# stress-testing issuers spanning 8 non-Big-Tech GICS sectors.
SP500_MULTI_SECTOR_BENCHMARK: tuple[tuple[str, str], ...] = (
    ("JNJ", "Health Care"),
    ("UNH", "Health Care"),
    ("JPM", "Financials"),
    ("V", "Financials"),
    ("XOM", "Energy"),
    ("CAT", "Industrials"),
    ("PG", "Consumer Staples"),
    ("HD", "Consumer Discretionary"),
    ("DIS", "Communication Services"),
    ("NEE", "Utilities"),
)

# Guardrail (DR-04): never allow MAG7 quarantined validation/test tickers into expansion tuning.
QUARANTINED_MAG7_TICKERS = frozenset({"AMZN", "META", "TSLA"})


@dataclass(frozen=True)
class ExpandedCompany:
    ticker: str
    sector: str
    cik: str
    name: str
    split: str = "sp500_expansion"


@dataclass(frozen=True)
class ExpandedFiling:
    ticker: str
    sector: str
    metadata: FilingMetadata
    html_path: str
    was_cached: bool
    loaded: LoadedAnnualRiskSnapshot | None
    item_1c: Item1CResult | None
    error: str = ""

    def to_manifest_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ticker": self.ticker,
            "sector": self.sector,
            "cik": self.metadata.cik,
            "company": self.metadata.company,
            "accession_number": self.metadata.accession_number,
            "filing_date": self.metadata.filing_date,
            "report_date": self.metadata.report_date,
            "document": self.html_path,
            "was_cached": self.was_cached,
            "status": "loaded" if self.loaded is not None else "failed",
            "item_1c": self.item_1c.to_dict() if self.item_1c is not None else None,
        }
        if self.loaded is not None:
            factors = self.loaded.snapshot.factors
            word_counts = [f.word_count for f in factors]
            payload |= {
                "item_1a_word_count": self.loaded.item_1a_word_count,
                "segmented_factor_count": len(factors),
                "max_factor_words": max(word_counts) if word_counts else 0,
                "factors_over_384w": sum(1 for w in word_counts if w > 384),
            }
        else:
            payload["error"] = self.error
        return payload


def resolve_sp500_companies(
    client: SecCompanyClient,
    specs: Sequence[tuple[str, str]] = SP500_MULTI_SECTOR_BENCHMARK,
    *,
    allow_quarantined: bool = False,
) -> list[ExpandedCompany]:
    """Resolve arbitrary tickers via ``SecCompanyClient.company_reference()``."""
    resolved: list[ExpandedCompany] = []
    for raw_ticker, sector in specs:
        ticker = raw_ticker.strip().upper()
        if not allow_quarantined and ticker in QUARANTINED_MAG7_TICKERS:
            raise ValueError(
                f"Ticker {ticker!r} is quarantined in MAG7 validation/test (DR-04); refuse expansion."
            )
        ref: CompanyReference = client.company_reference(ticker)
        resolved.append(
            ExpandedCompany(
                ticker=ref.ticker,
                sector=sector,
                cik=ref.cik,
                name=ref.name,
            )
        )
    return resolved


def select_annual_10k_filings(
    client: SecCompanyClient,
    company: ExpandedCompany,
    *,
    since: str = DEFAULT_SP500_SINCE,
) -> list[FilingMetadata]:
    """Return deduplicated original 10-K filings sorted by report_date >= since."""
    start_year = int(since[:4])
    target_years = set(range(start_year, 2028))
    filings = client.filing_metadata(company.cik, form="10-K", report_years=target_years)
    by_report: dict[str, FilingMetadata] = {}
    for filing in filings:
        if filing.form != "10-K" or not filing.report_date or filing.report_date < since:
            continue
        kept = by_report.get(filing.report_date)
        if kept is None or (filing.filing_date, filing.accession_number) < (
            kept.filing_date,
            kept.accession_number,
        ):
            by_report[filing.report_date] = filing
    return [by_report[d] for d in sorted(by_report)]


def download_and_extract_sp500_subset(
    *,
    specs: Sequence[tuple[str, str]] = SP500_MULTI_SECTOR_BENCHMARK,
    since: str = DEFAULT_SP500_SINCE,
    raw_dir: Path = DEFAULT_SP500_RAW_DIR,
    work_dir: Path = DEFAULT_SP500_WORK_DIR,
    env_path: str = ".env",
    client: SecCompanyClient | None = None,
    progress: Callable[[str], None] = lambda msg: None,
) -> tuple[dict[str, Any], dict[str, list[ExpandedFiling]]]:
    """Download, cache, segment Item 1A, and date-gate Item 1C for expanded S&P 500 firms."""
    sec_client = client or SecCompanyClient(user_agent=sec_user_agent(env_path))
    cache = SecFilingCache(client=sec_client, root=raw_dir)
    loader = LocalAnnualRiskSnapshotLoader(work_dir=work_dir)
    gate = TransitionQualityGate(QualityThresholds())

    companies = resolve_sp500_companies(sec_client, specs)
    by_company: dict[str, list[ExpandedFiling]] = {}
    manifest_companies: list[dict[str, Any]] = []
    manifest_pairs: list[dict[str, Any]] = []

    for company in companies:
        filings = select_annual_10k_filings(sec_client, company, since=since)
        extracted_filings: list[ExpandedFiling] = []
        for filing in filings:
            label = f"{company.ticker} ({company.sector}) {filing.report_date} {filing.accession_number}"
            try:
                path, was_cached = cache.ensure(company.ticker, filing)
                portable_doc = _portable_relative(path)
                loaded = loader.load(
                    LocalAnnualFilingInput(
                        html_path=path,
                        filing_date=filing.filing_date,
                        accession_number=filing.accession_number,
                        report_date=filing.report_date,
                        cik=filing.cik,
                        company=filing.company,
                    ),
                    company_key=company.ticker,
                    ticker=company.ticker,
                )
                item_1c = load_item_1c_safely(
                    metadata=loaded.snapshot.metadata,
                    html_path=path,
                    cache_dir=work_dir,
                )
                extracted_filings.append(
                    ExpandedFiling(
                        ticker=company.ticker,
                        sector=company.sector,
                        metadata=loaded.snapshot.metadata,
                        html_path=portable_doc,
                        was_cached=was_cached,
                        loaded=loaded,
                        item_1c=item_1c,
                    )
                )
                progress(
                    f"ok    {label}: {len(loaded.snapshot.factors)} factors, "
                    f"1C={item_1c.status} ({item_1c.word_count}w)"
                )
            except Exception as exc:  # noqa: BLE001
                extracted_filings.append(
                    ExpandedFiling(
                        ticker=company.ticker,
                        sector=company.sector,
                        metadata=filing,
                        html_path="",
                        was_cached=False,
                        loaded=None,
                        item_1c=None,
                        error=f"{type(exc).__name__}: {exc}"[:400],
                    )
                )
                progress(f"fail  {label}: {type(exc).__name__}: {str(exc)[:100]}")

        by_company[company.ticker] = extracted_filings
        manifest_companies.append(
            {
                "ticker": company.ticker,
                "sector": company.sector,
                "cik": company.cik,
                "name": company.name,
                "split": company.split,
                "filings": [f.to_manifest_dict() for f in extracted_filings],
            }
        )
        for prior, current in zip(extracted_filings, extracted_filings[1:]):
            pair_entry: dict[str, Any] = {
                "pair_id": f"{company.ticker}_{prior.metadata.accession_number}_{current.metadata.accession_number}",
                "ticker": company.ticker,
                "sector": company.sector,
                "split": company.split,
                "prior_report_date": prior.metadata.report_date,
                "current_report_date": current.metadata.report_date,
                "prior_accession_number": prior.metadata.accession_number,
                "current_accession_number": current.metadata.accession_number,
                "current_item_1c_status": current.item_1c.status if current.item_1c else "unknown",
            }
            if prior.loaded is None or current.loaded is None:
                pair_entry["status"] = "failed"
                pair_entry["issues"] = [{"check": "load", "detail": "failed to load prior or current"}]
            else:
                issues = gate.check_pair(prior.loaded, current.loaded)
                pair_entry["status"] = "quarantined" if issues else "accepted"
                pair_entry["issues"] = [i.to_dict() for i in issues]
                pair_entry["prior_factor_count"] = len(prior.loaded.snapshot.factors)
                pair_entry["current_factor_count"] = len(current.loaded.snapshot.factors)
            manifest_pairs.append(pair_entry)

    manifest = {
        "purpose": "study1_sp500_multi_sector_expansion",
        "since": since,
        "companies_requested": len(companies),
        "filings_loaded": sum(1 for c in manifest_companies for f in c["filings"] if f["status"] == "loaded"),
        "filings_failed": sum(1 for c in manifest_companies for f in c["filings"] if f["status"] == "failed"),
        "pairs_total": len(manifest_pairs),
        "pairs_accepted": sum(1 for p in manifest_pairs if p["status"] == "accepted"),
        "pairs_quarantined": sum(1 for p in manifest_pairs if p["status"] == "quarantined"),
        "pairs_failed": sum(1 for p in manifest_pairs if p["status"] == "failed"),
        "companies": manifest_companies,
        "pairs": manifest_pairs,
    }
    return manifest, by_company


def _portable_relative(path: Path) -> str:
    resolved = path.resolve()
    cwd = Path.cwd().resolve()
    try:
        return resolved.relative_to(cwd).as_posix()
    except ValueError:
        return path.name


def write_expansion_manifest(manifest: dict[str, Any], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return output_path
