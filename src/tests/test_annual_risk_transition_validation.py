from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.features.annual_risk_transition_validation import (
    LocalAnnualFilingInput,
    LocalAnnualRiskSnapshotLoader,
    LocalAnnualRiskTransitionValidator,
    _accession_from_filename,
    _parse_report_date,
    main,
)


def inline_xbrl(*, year: int, company: str, cik: str, marker: str) -> str:
    return f"""
    <html>
      <body>
        <ix:nonNumeric name="dei:DocumentType">10-K</ix:nonNumeric>
        <ix:nonNumeric name="dei:DocumentPeriodEndDate">December 31 , {year}</ix:nonNumeric>
        <ix:nonNumeric name="dei:EntityCentralIndexKey">{cik}</ix:nonNumeric>
        <ix:nonNumeric name="dei:EntityRegistrantName">{company}</ix:nonNumeric>
        <p><strong>Operational</strong></p>
        <p><strong>Cyber incidents may disrupt our services.</strong></p>
        <p>{marker}</p>
      </body>
    </html>
    """


def test_helpers_parse_cache_filename_and_inline_xbrl_date() -> None:
    path = "19617_10K_2024_000001961725000270.htm"

    assert _accession_from_filename(Path(path)) == "0000019617-25-000270"
    assert _parse_report_date("December 31 , 2024") == "2024-12-31"


def test_loader_infers_metadata_and_segments_extracted_item(tmp_path, monkeypatch) -> None:
    html_path = tmp_path / "19617_10K_2024_000001961725000270.htm"
    original_html = inline_xbrl(
        year=2024,
        company="JPMorgan Chase & Co",
        cik="0000019617",
        marker="current",
    )
    html_path.write_text(original_html, encoding="utf-8")
    monkeypatch.setattr(
        "src.features.annual_risk_transition_validation.extract_item_with_edgar_crawler",
        lambda **_: "\n".join(
            [
                "Item 1A. Risk Factors",
                "Operational",
                "Cyber incidents may disrupt our services.",
                "Attackers target systems and customer data.",
            ]
        ),
    )

    loaded = LocalAnnualRiskSnapshotLoader(work_dir=tmp_path / "work").load(
        LocalAnnualFilingInput(html_path=html_path, filing_date="2025-02-14"),
        company_key="JPM",
        ticker="JPM",
    )

    assert loaded.snapshot.metadata.company == "JPMorgan Chase & Co"
    assert loaded.snapshot.metadata.report_date == "2024-12-31"
    assert loaded.snapshot.metadata.accession_number == "0000019617-25-000270"
    assert loaded.snapshot.metadata.filing_date == "2025-02-14"
    assert len(loaded.snapshot.factors) == 1
    assert loaded.summary()["segmented_factor_count"] == 1
    assert len(loaded.source_sha256) == 64
    assert html_path.read_text(encoding="utf-8") == original_html


def test_cli_writes_auditable_local_transition(tmp_path, monkeypatch, capsys) -> None:
    prior_html = tmp_path / "19617_10K_2023_000001961724000225.htm"
    current_html = tmp_path / "19617_10K_2024_000001961725000270.htm"
    prior_html.write_text(
        inline_xbrl(year=2023, company="JPMorgan Chase & Co", cik="0000019617", marker="prior"),
        encoding="utf-8",
    )
    current_html.write_text(
        inline_xbrl(year=2024, company="JPMorgan Chase & Co", cik="0000019617", marker="current"),
        encoding="utf-8",
    )

    def extracted_item(*, filing_html, **_):
        extra = " and ransomware" if "current" in filing_html else ""
        return "\n".join(
            [
                "Item 1A. Risk Factors",
                "Operational",
                "Cyber incidents may disrupt our services.",
                f"Attackers target systems and customer data{extra}.",
            ]
        )

    monkeypatch.setattr(
        "src.features.annual_risk_transition_validation.extract_item_with_edgar_crawler",
        extracted_item,
    )
    output = tmp_path / "output" / "jpm_2023_2024.json"

    main(
        [
            "--company-key",
            "JPM",
            "--ticker",
            "JPM",
            "--prior-html",
            str(prior_html),
            "--prior-filing-date",
            "2024-02-16",
            "--current-html",
            str(current_html),
            "--current-filing-date",
            "2025-02-14",
            "--output",
            str(output),
            "--work-dir",
            str(tmp_path / "work"),
        ]
    )

    stored = json.loads(output.read_text(encoding="utf-8"))
    printed = json.loads(capsys.readouterr().out)
    assert stored["network_access"] is False
    assert stored["inputs"]["prior"]["filing"]["report_date"] == "2023-12-31"
    assert stored["inputs"]["current"]["filing"]["report_date"] == "2024-12-31"
    assert stored["transition"]["summary"]["incremental_factor_count"] == 1
    assert printed["output"] == str(output)
    assert printed["matched_factor_count"] == 1


def test_validator_rejects_using_the_same_html_as_both_years(tmp_path) -> None:
    html_path = tmp_path / "filing.htm"
    html_path.write_text("<html/>", encoding="utf-8")
    filing = LocalAnnualFilingInput(
        html_path=html_path,
        filing_date="2024-01-01",
        report_date="2023-12-31",
        accession_number="0000000000-24-000001",
    )

    with pytest.raises(ValueError, match="must be different"):
        LocalAnnualRiskTransitionValidator().validate(
            company_key="TEST",
            prior=filing,
            current=filing,
        )
