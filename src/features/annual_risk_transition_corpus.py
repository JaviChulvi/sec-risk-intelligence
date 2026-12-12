"""Build every annual risk transition of the seven companies and check its segmentation.

This is step 1 of the cloud annotation design (``cloud/docs``). For now it only
runs as a dry run: it inventories the 10-K filings that must contain Item 1A,
caches them locally, segments them, builds each consecutive-year transition,
applies the quality gate and writes a report. It never touches S3 or AWS.

    uv run python -m src.features.annual_risk_transition_corpus --dry-run
    uv run python -m src.features.annual_risk_transition_corpus --dry-run --companies AAPL
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

from src.data_extraction.filing_cache import SecFilingCache
from src.data_extraction.sec_filings import FilingMetadata, SecCompanyClient, sec_user_agent
from src.features.annual_risk_transition import AnnualRiskTransitionBuilder
from src.features.annual_risk_transition_validation import (
    LoadedAnnualRiskSnapshot,
    LocalAnnualFilingInput,
    LocalAnnualRiskSnapshotLoader,
)
from src.features.transition_quality_gate import (
    QualityThresholds,
    TransitionQualityGate,
    factor_coverage,
    longest_factor,
    longest_heading_chars,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPLIT_CONFIG = Path("config/eodhd_dataset_split.json")
DEFAULT_RAW_DIR = Path("data/mag7_10k")
DEFAULT_OUTPUT_DIR = Path("output/annual_risk_transitions/corpus")
DEFAULT_WORK_DIR = Path("tmp/annual_risk_transition_corpus")
# Item 1A is mandatory in 10-K filings for fiscal years ending on or after this date.
ITEM_1A_REQUIRED_FROM = "2005-12-01"
# Alphabet reorganised in 2015: earlier filings belong to Google Inc.'s CIK.
COMPANY_CIKS: dict[str, tuple[str, ...]] = {
    "AAPL": ("0000320193",),
    "MSFT": ("0000789019",),
    "GOOGL": ("0001652044", "0001288776"),
    "AMZN": ("0001018724",),
    "NVDA": ("0001045810",),
    "META": ("0001326801",),
    "TSLA": ("0001318605",),
}
# Code whose changes alter segmentation, matching or classification.
EXTRACTION_SOURCES = (
    "src/data_extraction/edgar_crawler_adapter.py",
    "src/text_analysis/risk_factors.py",
    "src/features/annual_risk_transition.py",
    "src/features/risk_change_classification.py",
    "src/features/annual_risk_transition_validation.py",
    "src/features/transition_quality_gate.py",
)
ORIGINAL_ANNUAL_FORM = "10-K"


class FilingMetadataClient(Protocol):
    def filing_metadata(self, identifier: str, *, form: str | None = None) -> list[FilingMetadata]: ...

    def get_text(self, url: str) -> str: ...


@dataclass(frozen=True)
class CorpusCompany:
    ticker: str
    split: str
    ciks: tuple[str, ...]


def load_companies(split_config: Path, tickers: Sequence[str] | None = None) -> list[CorpusCompany]:
    payload = json.loads(Path(split_config).read_text(encoding="utf-8"))
    companies = [
        CorpusCompany(ticker=ticker, split=split, ciks=COMPANY_CIKS[ticker])
        for split, members in payload["splits"].items()
        for ticker in members
    ]
    if tickers:
        wanted = {ticker.upper() for ticker in tickers}
        unknown = wanted - {company.ticker for company in companies}
        if unknown:
            raise ValueError(f"Empresas fuera del split: {', '.join(sorted(unknown))}")
        companies = [company for company in companies if company.ticker in wanted]
    return companies


def extraction_version(thresholds: QualityThresholds, root: Path = PROJECT_ROOT) -> str:
    digest = hashlib.sha256()
    for relative in EXTRACTION_SOURCES:
        digest.update(relative.encode())
        digest.update((root / relative).read_bytes())
    digest.update(json.dumps(thresholds.to_dict(), sort_keys=True).encode())
    return digest.hexdigest()[:12]


class AnnualFilingInventory:
    """Original 10-K filings of one company that must contain Item 1A."""

    def __init__(self, client: FilingMetadataClient, *, since: str = ITEM_1A_REQUIRED_FROM) -> None:
        self.client = client
        self.since = since

    def filings(self, company: CorpusCompany) -> tuple[list[FilingMetadata], list[dict[str, str]]]:
        """Return filings sorted by report date, plus the duplicates that were dropped."""
        by_report: dict[str, FilingMetadata] = {}
        dropped: list[dict[str, str]] = []
        for cik in company.ciks:
            for filing in self.client.filing_metadata(cik, form=ORIGINAL_ANNUAL_FORM):
                if filing.form != ORIGINAL_ANNUAL_FORM or not filing.report_date:
                    continue
                if filing.report_date < self.since:
                    continue
                kept = by_report.get(filing.report_date)
                # Keep the first filing for a fiscal year; later ones are re-filings.
                if kept is None or (filing.filing_date, filing.accession_number) < (
                    kept.filing_date, kept.accession_number
                ):
                    if kept is not None:
                        dropped.append(_dropped(kept, filing.accession_number))
                    by_report[filing.report_date] = filing
                else:
                    dropped.append(_dropped(filing, kept.accession_number))
        return [by_report[date] for date in sorted(by_report)], dropped


def _dropped(filing: FilingMetadata, kept_accession: str) -> dict[str, str]:
    return {
        "accession_number": filing.accession_number,
        "report_date": filing.report_date,
        "filing_date": filing.filing_date,
        "kept_accession_number": kept_accession,
    }


@dataclass
class FilingRecord:
    filing: FilingMetadata
    path: str = ""
    was_cached: bool = False
    loaded: LoadedAnnualRiskSnapshot | None = None
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "accession_number": self.filing.accession_number,
            "cik": self.filing.cik,
            "filing_date": self.filing.filing_date,
            "report_date": self.filing.report_date,
            "document": self.path,
            "was_cached": self.was_cached,
            "status": "loaded" if self.loaded else "failed",
        }
        if self.loaded:
            longest = longest_factor(self.loaded)
            record |= {
                "item_1a_word_count": self.loaded.item_1a_word_count,
                "segmented_factor_count": len(self.loaded.snapshot.factors),
                "factor_coverage": round(factor_coverage(self.loaded), 4),
                "max_heading_chars": longest_heading_chars(self.loaded),
                "max_factor_words": longest.word_count if longest else 0,
            }
        else:
            record["error"] = self.error
        return record


@dataclass
class CorpusReport:
    extraction_version: str
    thresholds: QualityThresholds
    since: str
    companies: list[dict[str, Any]] = field(default_factory=list)
    pairs: list[dict[str, Any]] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        filings = [filing for company in self.companies for filing in company["filings"]]
        accepted = [pair for pair in self.pairs if pair["status"] == "accepted"]
        by_category: Counter[str] = Counter()
        for pair in accepted:
            by_category.update(pair["automatic_counts"])

        def group(key: str) -> dict[str, dict[str, int]]:
            result: dict[str, dict[str, int]] = {}
            for pair in self.pairs:
                bucket = result.setdefault(pair[key], {
                    "pairs": 0, "accepted": 0, "quarantined": 0, "failed": 0, "accepted_items": 0,
                })
                bucket["pairs"] += 1
                bucket[pair["status"]] += 1
                if pair["status"] == "accepted":
                    bucket["accepted_items"] += pair["item_count"]
            return result

        return {
            "filings": len(filings),
            "filings_loaded": sum(filing["status"] == "loaded" for filing in filings),
            "filings_failed": sum(filing["status"] == "failed" for filing in filings),
            "pairs": len(self.pairs),
            "pairs_accepted": len(accepted),
            "pairs_quarantined": sum(pair["status"] == "quarantined" for pair in self.pairs),
            "pairs_failed": sum(pair["status"] == "failed" for pair in self.pairs),
            "accepted_items": sum(pair["item_count"] for pair in accepted),
            "accepted_items_by_automatic_category": dict(sorted(by_category.items())),
            "quarantine_checks": dict(Counter(
                issue["check"]
                for pair in self.pairs
                if pair["status"] == "quarantined"
                for issue in pair["issues"]
            ).most_common()),
            "by_split": group("split"),
            "by_company": group("ticker"),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "purpose": "annual_risk_transition_corpus_dry_run",
            "dry_run": True,
            "uploaded_to_storage": False,
            "extraction_version": self.extraction_version,
            "item_1a_required_from": self.since,
            "quality_thresholds": self.thresholds.to_dict(),
            "summary": self.summary(),
            "companies": self.companies,
            "pairs": self.pairs,
        }


class AnnualRiskTransitionCorpusBuilder:
    def __init__(
        self,
        *,
        inventory: AnnualFilingInventory,
        cache: SecFilingCache,
        loader: LocalAnnualRiskSnapshotLoader,
        gate: TransitionQualityGate | None = None,
        transition_builder: AnnualRiskTransitionBuilder | None = None,
        progress: Callable[[str], None] = lambda message: None,
    ) -> None:
        self.inventory = inventory
        self.cache = cache
        self.loader = loader
        self.gate = gate or TransitionQualityGate()
        self.transition_builder = transition_builder or AnnualRiskTransitionBuilder()
        self.progress = progress

    def dry_run(self, companies: Sequence[CorpusCompany], *, version: str) -> CorpusReport:
        report = CorpusReport(
            extraction_version=version,
            thresholds=self.gate.thresholds,
            since=self.inventory.since,
        )
        for company in companies:
            filings, dropped = self.inventory.filings(company)
            records = [self._load(company, filing) for filing in filings]
            report.companies.append({
                "ticker": company.ticker,
                "split": company.split,
                "ciks": list(company.ciks),
                "dropped_duplicates": dropped,
                "filings": [record.to_dict() for record in records],
            })
            report.pairs.extend(
                self._pair(company, prior, current) for prior, current in zip(records, records[1:])
            )
        return report

    def _load(self, company: CorpusCompany, filing: FilingMetadata) -> FilingRecord:
        record = FilingRecord(filing=filing)
        label = f"{company.ticker} {filing.report_date} {filing.accession_number}"
        try:
            path, record.was_cached = self.cache.ensure(company.ticker, filing)
            record.path = _portable(path)
            record.loaded = self.loader.load(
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
            self.progress(f"ok     {label}: {len(record.loaded.snapshot.factors)} factores")
        except Exception as error:  # noqa: BLE001 - every failure belongs in the report
            record.error = f"{type(error).__name__}: {error}"[:500]
            self.progress(f"fallo  {label}: {record.error[:120]}")
        return record

    def _pair(self, company: CorpusCompany, prior: FilingRecord, current: FilingRecord) -> dict[str, Any]:
        pair: dict[str, Any] = {
            "pair_id": f"{company.ticker}_{prior.filing.accession_number}_{current.filing.accession_number}",
            "ticker": company.ticker,
            "split": company.split,
            "prior_report_date": prior.filing.report_date,
            "current_report_date": current.filing.report_date,
            "prior_accession_number": prior.filing.accession_number,
            "current_accession_number": current.filing.accession_number,
        }
        if prior.loaded is None or current.loaded is None:
            failed = [side for side, record in (("prior", prior), ("current", current)) if record.loaded is None]
            return pair | {
                "status": "failed",
                "issues": [{"side": side, "check": "load", "detail": "no se pudo segmentar"} for side in failed],
                "item_count": 0,
                "automatic_counts": {},
            }
        transition = self.transition_builder.build(prior.loaded.snapshot, current.loaded.snapshot)
        features = transition.as_features()
        automatic_counts = {
            name.removesuffix("_factor_count"): int(features[name])
            for name in (
                "unchanged_factor_count", "editorial_factor_count", "incremental_factor_count",
                "substantive_factor_count", "unclear_factor_count", "added_factor_count",
                "removed_factor_count",
            )
        }
        issues = self.gate.check_pair(prior.loaded, current.loaded)
        return pair | {
            "status": "quarantined" if issues else "accepted",
            "issues": [issue.to_dict() for issue in issues],
            "prior_factor_count": transition.prior_factor_count,
            "current_factor_count": transition.current_factor_count,
            "item_count": len(transition.matched) + len(transition.added) + len(transition.removed),
            "automatic_counts": automatic_counts,
            "mean_match_score": round(float(features["mean_match_score"]), 4),
        }


def _portable(path: Path) -> str:
    resolved = Path(path).resolve()
    for base in (Path.cwd().resolve(), PROJECT_ROOT):
        try:
            return resolved.relative_to(base).as_posix()
        except ValueError:
            continue
    return Path(path).name


def add_ingest_arguments(parser: argparse.ArgumentParser) -> None:
    """Options shared by this module's CLI and ``cloud/admin.py ingest``."""
    parser.add_argument("--dry-run", action="store_true", help="Construye y comprueba sin subir nada")
    parser.add_argument("--companies", nargs="+", help="Limita la ingesta a estos tickers")
    parser.add_argument("--since", default=ITEM_1A_REQUIRED_FROM, help="Fecha mínima de cierre del ejercicio")
    parser.add_argument("--split-config", type=Path, default=DEFAULT_SPLIT_CONFIG)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)


def run_dry_run(args: argparse.Namespace) -> Path:
    """Run the dry run described by ``add_ingest_arguments`` and return the report path."""
    thresholds = QualityThresholds()
    version = extraction_version(thresholds)
    client = SecCompanyClient(user_agent=sec_user_agent(".env"))
    builder = AnnualRiskTransitionCorpusBuilder(
        inventory=AnnualFilingInventory(client, since=args.since),
        cache=SecFilingCache(client=client, root=args.raw_dir),
        loader=LocalAnnualRiskSnapshotLoader(work_dir=args.work_dir),
        gate=TransitionQualityGate(thresholds),
        progress=lambda message: print(message, flush=True),
    )
    companies = load_companies(args.split_config, args.companies)
    payload = builder.dry_run(companies, version=version).to_dict()
    suffix = "" if not args.companies else "_" + "_".join(sorted(c.ticker.lower() for c in companies))
    target = Path(args.output_dir) / version / f"dry_run_report{suffix}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"], ensure_ascii=False, indent=2))
    print(f"Informe: {_portable(target)}")
    return target


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_ingest_arguments(parser)
    args = parser.parse_args(argv)
    if not args.dry_run:
        parser.error("La subida al bucket aún no está implementada: usa --dry-run.")
    run_dry_run(args)


if __name__ == "__main__":
    main()
