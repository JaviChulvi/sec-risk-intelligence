"""Acquire a small train-only MAG7 corpus and build a blind annotation pilot."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from src.data_extraction.sec_filings import (
    FilingMetadata,
    SecCompanyClient,
    sec_user_agent,
)
from src.features.annual_risk_transition import AnnualRiskTransitionBuilder
from src.features.annual_risk_transition_calibration import (
    AnnualRiskTransitionCalibrationSampler,
    CalibrationTransitionSource,
)
from src.features.annual_risk_transition_validation import (
    LocalAnnualFilingInput,
    LocalAnnualRiskSnapshotLoader,
)


DEFAULT_SPLIT_CONFIG = Path("config/eodhd_dataset_split.json")
DEFAULT_RAW_DIR = Path("data/mag7_10k_pilot")
DEFAULT_TRANSITION_DIR = Path("output/annual_risk_transitions/mag7_pilot")
DEFAULT_ANNOTATION_DIR = Path("risk-transition-calibration")


class Mag7AnnualRiskTransitionPilotBuilder:
    """Build the pilot from the two latest cached or SEC-hosted train filings."""

    def __init__(
        self,
        *,
        client: SecCompanyClient,
        raw_dir: Path = DEFAULT_RAW_DIR,
        transition_dir: Path = DEFAULT_TRANSITION_DIR,
        work_dir: Path = Path("tmp/annual_risk_transition_validation"),
    ) -> None:
        self.client = client
        self.raw_dir = Path(raw_dir)
        self.transition_dir = Path(transition_dir)
        self.loader = LocalAnnualRiskSnapshotLoader(work_dir=work_dir)
        self.transition_builder = AnnualRiskTransitionBuilder()

    def build(
        self,
        *,
        split_config_path: Path,
        annotation_dir: Path,
        annotators: Sequence[str],
        sample_size: int = 24,
        refresh: bool = False,
    ) -> dict[str, object]:
        train_companies = self._train_companies(split_config_path)
        sources = [
            self._build_company_source(ticker, refresh=refresh)
            for ticker in train_companies
        ]
        sampler = AnnualRiskTransitionCalibrationSampler()
        return sampler.build(
            sources=sources,
            output_dir=annotation_dir,
            annotators=annotators,
            sample_size=sample_size,
        )

    def _build_company_source(
        self, ticker: str, *, refresh: bool
    ) -> CalibrationTransitionSource:
        filings = self._annual_pair(ticker, refresh=refresh)
        prior, current = sorted(
            filings,
            key=lambda filing: (filing.filing_date, filing.accession_number),
        )
        prior_path = self._filing_path(ticker, prior)
        current_path = self._filing_path(ticker, current)
        prior_was_cached = self._cache_document(prior, prior_path, refresh=refresh)
        current_was_cached = self._cache_document(current, current_path, refresh=refresh)

        prior_loaded = self.loader.load(
            LocalAnnualFilingInput(
                html_path=prior_path,
                filing_date=prior.filing_date,
                accession_number=prior.accession_number,
                report_date=prior.report_date,
            ),
            company_key=ticker,
            ticker=ticker,
        )
        current_loaded = self.loader.load(
            LocalAnnualFilingInput(
                html_path=current_path,
                filing_date=current.filing_date,
                accession_number=current.accession_number,
                report_date=current.report_date,
            ),
            company_key=ticker,
            ticker=ticker,
        )
        transition = self.transition_builder.build(
            prior_loaded.snapshot,
            current_loaded.snapshot,
        )
        transition_path = self.transition_dir / (
            f"{ticker.lower()}_{prior.report_date[:4]}_{current.report_date[:4]}.json"
        )
        factor_index_path = self.transition_dir / (
            f"{ticker.lower()}_{prior.report_date[:4]}_{current.report_date[:4]}"
            "_factor_index.json"
        )
        transition_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_json(
            transition_path,
            {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "purpose": "mag7_annual_risk_transition_pilot_source",
                "network_access": not (prior_was_cached and current_was_cached),
                "inputs": {
                    "prior": prior_loaded.summary(),
                    "current": current_loaded.summary(),
                },
                "transition": transition.to_dict(),
                "limitations": [
                    "Lexical matching is not semantic equivalence.",
                    "Automatic change labels are hidden candidates, not ground truth.",
                    "One-to-one matching does not represent split or merged factors.",
                ],
            },
        )
        self._write_json(
            factor_index_path,
            {
                "company": ticker,
                "purpose": "blind_annotation_factor_heading_index",
                "prior": {
                    "report_date": prior.report_date,
                    "factors": [
                        {
                            "order": factor.order,
                            "category": factor.category,
                            "heading": factor.heading,
                        }
                        for factor in prior_loaded.snapshot.factors
                    ],
                },
                "current": {
                    "report_date": current.report_date,
                    "factors": [
                        {
                            "order": factor.order,
                            "category": factor.category,
                            "heading": factor.heading,
                        }
                        for factor in current_loaded.snapshot.factors
                    ],
                },
            },
        )
        return CalibrationTransitionSource(
            transition=transition,
            split_stage="train",
            source_transition_json=self._portable(transition_path),
            factor_index=self._portable(factor_index_path),
            prior_document=self._portable(prior_path),
            current_document=self._portable(current_path),
        )

    def _annual_pair(self, ticker: str, *, refresh: bool) -> list[FilingMetadata]:
        company_dir = self.raw_dir / ticker
        metadata_path = company_dir / "latest_pair_metadata.json"
        if metadata_path.exists() and not refresh:
            payload = json.loads(metadata_path.read_text(encoding="utf-8"))
            filings = [FilingMetadata(**item) for item in payload["filings"]]
        else:
            filings = self.client.filing_metadata(ticker, form="10-K", limit=2)
            if len(filings) != 2:
                raise ValueError(
                    f"Expected two 10-K filings for {ticker}, got {len(filings)}"
                )
            company_dir.mkdir(parents=True, exist_ok=True)
            self._write_json(
                metadata_path,
                {
                    "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                    "selection": "two_latest_original_10-K_filings_by_filing_date",
                    "filings": [asdict(filing) for filing in filings],
                },
            )
        return filings

    def _cache_document(
        self, filing: FilingMetadata, path: Path, *, refresh: bool
    ) -> bool:
        if path.exists() and path.stat().st_size and not refresh:
            return True
        document = self.client.get_text(filing.document_url)
        if not document.strip():
            raise ValueError(f"SEC returned an empty filing: {filing.document_url}")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".part")
        temporary.write_text(document, encoding="utf-8")
        temporary.replace(path)
        return False

    def _filing_path(self, ticker: str, filing: FilingMetadata) -> Path:
        suffix = Path(filing.primary_document).suffix or ".htm"
        return self.raw_dir / ticker / filing.accession_number / f"original{suffix}"

    @staticmethod
    def _train_companies(path: Path) -> list[str]:
        payload = json.loads(path.read_text(encoding="utf-8"))
        companies = payload.get("splits", {}).get("train", [])
        if not companies or not all(isinstance(company, str) for company in companies):
            raise ValueError(f"Invalid train split in {path}")
        return list(companies)

    @staticmethod
    def _write_json(path: Path, payload: dict[str, object]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".part")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)

    @staticmethod
    def _portable(path: Path) -> str:
        resolved = path.resolve()
        try:
            return resolved.relative_to(Path.cwd().resolve()).as_posix()
        except ValueError:
            return path.as_posix()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build a blind 20-30 row annual risk-transition pilot from MAG7 train companies"
        )
    )
    parser.add_argument("--split-config", type=Path, default=DEFAULT_SPLIT_CONFIG)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--transition-dir", type=Path, default=DEFAULT_TRANSITION_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_ANNOTATION_DIR)
    parser.add_argument("--work-dir", type=Path, default=Path("tmp/annual_risk_transition_validation"))
    parser.add_argument("--sample-size", type=int, default=24)
    parser.add_argument(
        "--annotators",
        nargs="+",
        default=["Javi", "Hugo", "Higinio"],
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Refresh SEC metadata and overwrite cached source filings",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    client = SecCompanyClient(user_agent=sec_user_agent(".env"))
    builder = Mag7AnnualRiskTransitionPilotBuilder(
        client=client,
        raw_dir=args.raw_dir,
        transition_dir=args.transition_dir,
        work_dir=args.work_dir,
    )
    manifest = builder.build(
        split_config_path=args.split_config,
        annotation_dir=args.output_dir,
        annotators=args.annotators,
        sample_size=args.sample_size,
        refresh=args.refresh,
    )
    print(json.dumps({
        "sample_size": manifest["sample_size"],
        "counts": manifest["counts"],
        "manifest_path": manifest["manifest_path"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
