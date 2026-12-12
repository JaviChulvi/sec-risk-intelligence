from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.data_extraction.sec_filings import FilingMetadata
from src.features.annual_risk_transition import AnnualRiskSnapshot
from src.features.annual_risk_transition_corpus import (
    AnnualFilingInventory,
    AnnualRiskTransitionCorpusBuilder,
    CorpusCompany,
    extraction_version,
    load_companies,
    main,
)
from src.features.annual_risk_transition_validation import (
    LoadedAnnualRiskSnapshot,
    LocalAnnualFilingInput,
    LocalAnnualRiskSnapshotLoader,
)
from src.features.transition_quality_gate import QualityThresholds, TransitionQualityGate
from src.text_analysis.risk_factors import RiskFactor


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def filing(accession: str, report_date: str, *, form: str = "10-K", filed: str = "", cik: str = "1") -> FilingMetadata:
    return FilingMetadata(
        company="Example Corp",
        ticker="",
        cik=cik,
        form=form,
        filing_date=filed or f"{int(report_date[:4]) + 1}-02-01",
        report_date=report_date,
        accession_number=accession,
        primary_document=f"{accession}.htm",
        document_url=f"https://example.test/{accession}",
    )


def factors(count: int, *, body_words: int = 20, prefix: str = "risk") -> list[RiskFactor]:
    return [
        RiskFactor(
            order=order,
            category="Operational",
            heading=f"Our {prefix} number {order} could harm the business.",
            body=" ".join(f"{prefix}{order}word{index}" for index in range(body_words)),
        )
        for order in range(1, count + 1)
    ]


def loaded(items: list[RiskFactor], *, accession: str = "a", report_date: str = "2024-12-31",
           item_words: int | None = None) -> LoadedAnnualRiskSnapshot:
    metadata = filing(accession, report_date)
    words = sum(factor.word_count for factor in items)
    return LoadedAnnualRiskSnapshot(
        snapshot=AnnualRiskSnapshot.create(company_key="EX", metadata=metadata, factors=items),
        source_path=f"data/{accession}.htm",
        source_sha256="0" * 64,
        item_1a_word_count=words if item_words is None else item_words,
    )


class FakeClient:
    def __init__(self, filings_by_cik: dict[str, list[FilingMetadata]]) -> None:
        self.filings_by_cik = filings_by_cik

    def filing_metadata(self, identifier: str, *, form: str | None = None) -> list[FilingMetadata]:
        return self.filings_by_cik[identifier]

    def get_text(self, url: str) -> str:  # pragma: no cover - the fake cache never downloads
        raise AssertionError("no network in tests")


class FakeCache:
    def __init__(self, root: Path) -> None:
        self.root = root

    def ensure(self, ticker: str, metadata: FilingMetadata, *, refresh: bool = False) -> tuple[Path, bool]:
        return self.root / ticker / metadata.accession_number / "original.htm", True


class FakeLoader:
    def __init__(self, by_accession: dict[str, list[RiskFactor]], failing: set[str]) -> None:
        self.by_accession = by_accession
        self.failing = failing
        self.inputs: list[LocalAnnualFilingInput] = []

    def load(self, filing_input: LocalAnnualFilingInput, *, company_key: str, ticker: str = "") -> LoadedAnnualRiskSnapshot:
        self.inputs.append(filing_input)
        accession = filing_input.accession_number or ""
        if accession in self.failing:
            raise ValueError("Item 1A was extracted but no risk-factor headings were segmented")
        return loaded(self.by_accession[accession], accession=accession, report_date=filing_input.report_date or "")


def test_inventory_keeps_original_10k_with_item_1a_from_every_cik() -> None:
    client = FakeClient({
        "new": [
            filing("n-2025", "2025-12-31", cik="new"),
            filing("n-2025-amend", "2025-12-31", form="10-K/A", cik="new"),
            filing("n-2016", "2016-12-31", cik="new"),
        ],
        "old": [
            filing("o-2014", "2014-12-31", cik="old"),
            filing("o-2004", "2004-12-31", cik="old"),
            filing("o-2014-refiled", "2014-12-31", filed="2015-06-01", cik="old"),
        ],
    })
    company = CorpusCompany(ticker="GOOGL", split="train", ciks=("new", "old"))

    filings, dropped = AnnualFilingInventory(client).filings(company)

    assert [item.accession_number for item in filings] == ["o-2014", "n-2016", "n-2025"]
    assert dropped == [{
        "accession_number": "o-2014-refiled",
        "report_date": "2014-12-31",
        "filing_date": "2015-06-01",
        "kept_accession_number": "o-2014",
    }]


def test_quality_gate_accepts_clean_pair_and_reports_each_failed_check() -> None:
    gate = TransitionQualityGate()
    clean = loaded(factors(12))
    assert gate.check_pair(clean, loaded(factors(13))) == []

    merged = factors(3, body_words=6_100)
    issues = gate.check_pair(loaded(factors(12)), loaded(merged, item_words=40_000))
    checks = {(issue.side, issue.check) for issue in issues}

    assert checks == {
        ("current", "min_factors"),
        ("current", "min_coverage"),
        ("current", "max_factor_words"),
        ("pair", "max_factor_count_change"),
    }


def test_quality_gate_flags_empty_or_overlong_headings() -> None:
    items = factors(12)
    items[2] = RiskFactor(order=3, heading="x" * 1_001, body="body text here")
    issues = TransitionQualityGate().check_snapshot(loaded(items), "prior")
    assert [(issue.check, issue.detail.endswith("3")) for issue in issues] == [("heading_length", True)]


def test_dry_run_builds_pairs_quarantines_and_reports_failed_filings(tmp_path) -> None:
    client = FakeClient({"1": [
        filing("f-2021", "2021-12-31"),
        filing("f-2022", "2022-12-31"),
        filing("f-2023", "2023-12-31"),
        filing("f-2024", "2024-12-31"),
    ]})
    loader = FakeLoader(
        {
            "f-2021": factors(12),
            "f-2022": factors(12),
            "f-2023": factors(30),  # +150 % factors: quarantined against 2022
        },
        failing={"f-2024"},
    )
    builder = AnnualRiskTransitionCorpusBuilder(
        inventory=AnnualFilingInventory(client),
        cache=FakeCache(tmp_path),
        loader=loader,
    )
    company = CorpusCompany(ticker="EX", split="validation", ciks=("1",))

    payload = builder.dry_run([company], version="abc123").to_dict()

    assert payload["dry_run"] is True and payload["uploaded_to_storage"] is False
    assert [pair["status"] for pair in payload["pairs"]] == ["accepted", "quarantined", "failed"]
    assert payload["pairs"][0]["pair_id"] == "EX_f-2021_f-2022"
    assert payload["pairs"][0]["item_count"] == 12
    assert payload["pairs"][1]["issues"][0]["check"] == "max_factor_count_change"
    assert payload["pairs"][2]["issues"] == [{"side": "current", "check": "load", "detail": "no se pudo segmentar"}]
    summary = payload["summary"]
    assert summary["filings"] == 4 and summary["filings_failed"] == 1
    assert summary["accepted_items"] == 12
    assert summary["by_split"]["validation"] == {
        "pairs": 3, "accepted": 1, "quarantined": 1, "failed": 1, "accepted_items": 12,
    }
    assert summary["quarantine_checks"] == {"max_factor_count_change": 1}
    first = payload["companies"][0]["filings"][0]
    # Per-filing metrics allow recalibrating thresholds without re-segmenting.
    assert first["max_heading_chars"] == len("Our risk number 10 could harm the business.")
    assert first["max_factor_words"] == 8 + 20
    failed = payload["companies"][0]["filings"][3]
    assert failed["status"] == "failed" and failed["error"].startswith("ValueError")
    # The SEC metadata reaches the loader for filings without inline XBRL.
    assert {item.cik for item in loader.inputs} == {"1"}
    json.dumps(payload)  # the report must be serialisable


def test_loader_uses_sec_metadata_when_the_filing_has_no_inline_xbrl(tmp_path, monkeypatch) -> None:
    html_path = tmp_path / "original.htm"
    html_path.write_text("<html><body><b>Cyber incidents may disrupt our services.</b></body></html>", encoding="utf-8")
    monkeypatch.setattr(
        "src.features.annual_risk_transition_validation.extract_item_with_edgar_crawler",
        lambda **_: "Item 1A. Risk Factors\nCyber incidents may disrupt our services.\nAttackers target systems.",
    )

    result = LocalAnnualRiskSnapshotLoader(work_dir=tmp_path / "work").load(
        LocalAnnualFilingInput(
            html_path=html_path,
            filing_date="2008-02-01",
            accession_number="0000000001-08-000001",
            report_date="2007-12-31",
            cik="0001288776",
            company="Google Inc.",
        ),
        company_key="GOOGL",
        ticker="GOOGL",
    )

    assert result.snapshot.metadata.cik == "0001288776"
    assert result.snapshot.metadata.company == "Google Inc."


def test_extraction_version_is_stable_and_tracks_thresholds() -> None:
    assert extraction_version(QualityThresholds()) == extraction_version(QualityThresholds())
    assert extraction_version(QualityThresholds()) != extraction_version(QualityThresholds(min_factors=6))


def test_load_companies_follows_split_config_and_rejects_unknown_tickers() -> None:
    config = PROJECT_ROOT / "config/eodhd_dataset_split.json"
    companies = load_companies(config)
    assert {company.ticker: company.split for company in companies} == {
        "AAPL": "train", "MSFT": "train", "GOOGL": "train", "NVDA": "train",
        "AMZN": "validation", "META": "test", "TSLA": "test",
    }
    with pytest.raises(ValueError):
        load_companies(config, ["JPM"])


def test_cli_refuses_to_run_without_dry_run() -> None:
    with pytest.raises(SystemExit):
        main([])


@pytest.mark.parametrize("options", [[], ["--companies", "AAPL"]])
def test_admin_ingest_refuses_upload_without_bucket_or_aws(tmp_path, options) -> None:
    result = subprocess.run(
        [sys.executable, "cloud/admin.py", "ingest", *options],
        cwd=PROJECT_ROOT, capture_output=True, text=True, env={"PATH": "", "HOME": str(tmp_path)},
    )
    assert result.returncode == 2
    assert "usa --dry-run" in result.stderr


def test_admin_rejects_ingest_options_on_other_commands(tmp_path) -> None:
    result = subprocess.run(
        [sys.executable, "cloud/admin.py", "--bucket", "x", "seed", "--dry-run"],
        cwd=PROJECT_ROOT, capture_output=True, text=True, env={"PATH": "", "HOME": str(tmp_path)},
    )
    assert result.returncode == 2 and "no reconocidos" in result.stderr
