from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from src.data_extraction.sec_filings import FilingMetadata
from src.features.annual_risk_transition import (
    AnnualRiskTransition,
    RiskFactorChange,
)
from src.features.annual_risk_transition_calibration import (
    ANNOTATION_FIELDS,
    AnnualRiskTransitionCalibrationSampler,
    CalibrationTransitionSource,
)
from src.features.risk_change_classification import RiskChangeClassification
from src.text_analysis.risk_factors import RiskFactor


MATCHED_TYPES = ("unchanged", "editorial", "incremental", "substantive", "unclear")


def metadata(company: str, *, current: bool) -> FilingMetadata:
    year = 2025 if current else 2024
    return FilingMetadata(
        company=company,
        ticker=company,
        cik=f"000000{year}",
        form="10-K",
        filing_date=f"{year}-02-01",
        report_date=f"{year - 1}-12-31",
        accession_number=f"{company}-{year}",
        primary_document=f"{company.lower()}-{year}.htm",
        document_url=f"https://example.test/{company}/{year}",
    )


def factor(order: int, company: str, label: str, year: str) -> RiskFactor:
    return RiskFactor(
        order=order,
        category="Operational",
        heading=f"{company} {label} risk heading {year}",
        body=f"Full {company} {label} risk body for {year} with audit evidence.",
    )


def source(company: str, *, split_stage: str = "train") -> CalibrationTransitionSource:
    matched = []
    for order, change_type in enumerate(MATCHED_TYPES, start=1):
        prior = factor(order, company, change_type, "prior")
        current = factor(order, company, change_type, "current")
        matched.append(
            RiskFactorChange(
                prior=prior,
                current=current,
                classification=RiskChangeClassification(
                    change_type=change_type,
                    reasons=(f"machine_{change_type}",),
                    signals=("hidden_signal",),
                    requires_human_review=change_type != "unchanged",
                ),
                heading_similarity=0.9,
                body_similarity=0.8,
                match_score=0.85,
                match_basis="score_threshold",
                heading_changed=True,
                body_changed=True,
                category_changed=False,
            )
        )
    transition = AnnualRiskTransition(
        company_key=company,
        prior_metadata=metadata(company, current=False),
        current_metadata=metadata(company, current=True),
        matched=tuple(matched),
        added=(factor(6, company, "added", "current"),),
        removed=(factor(7, company, "removed", "prior"),),
        match_threshold=0.6,
        heading_weight=0.5,
        classification_method={"name": "test"},
    )
    return CalibrationTransitionSource(
        transition=transition,
        split_stage=split_stage,
        source_transition_json=f"output/{company.lower()}-transition.json",
        factor_index=f"output/{company.lower()}-factor-index.json",
        prior_document=f"data/{company.lower()}-prior.htm",
        current_document=f"data/{company.lower()}-current.htm",
    )


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_builds_blind_identical_annotator_copies_and_manifest(tmp_path) -> None:
    sampler = AnnualRiskTransitionCalibrationSampler()
    sources = [source(company) for company in ("AAPL", "MSFT", "GOOGL", "NVDA")]

    manifest = sampler.build(
        sources=sources,
        output_dir=tmp_path,
        annotators=["Javi", "Hugo", "Higinio"],
        sample_size=24,
    )

    base = read_csv(tmp_path / "annual_risk_transition_pilot_24.csv")
    javi = read_csv(tmp_path / "annual_risk_transition_pilot_24_javi.csv")
    hugo = read_csv(tmp_path / "annual_risk_transition_pilot_24_hugo.csv")
    higinio = read_csv(tmp_path / "annual_risk_transition_pilot_24_higinio.csv")

    assert len(base) == len(javi) == len(hugo) == len(higinio) == 24
    assert tuple(base[0]) == ANNOTATION_FIELDS
    assert [row["transition_id"] for row in base] == [
        row["transition_id"] for row in javi
    ]
    assert {row["reviewer"] for row in javi} == {"Javi"}
    assert {row["reviewer"] for row in hugo} == {"Hugo"}
    assert {row["reviewer"] for row in higinio} == {"Higinio"}
    assert all(row["review_status"] == "pending" for row in base)
    assert all(row["annotated_change_type"] == "" for row in base)
    assert all("machine_" not in json.dumps(row) for row in base)
    assert all("hidden_signal" not in json.dumps(row) for row in base)
    assert all("match_score" not in row for row in base)
    assert all("source_transition_json" not in row for row in base)
    assert any("Full " in row["prior_body"] for row in base)
    assert manifest["split_policy"]["included_splits"] == ["train"]
    assert sum(manifest["counts"]["by_selection_stratum"].values()) == 24
    assert manifest["counts"]["by_company"] == {
        "AAPL": 6,
        "GOOGL": 6,
        "MSFT": 6,
        "NVDA": 6,
    }


def test_refuses_to_overwrite_a_partially_annotated_copy(tmp_path) -> None:
    sampler = AnnualRiskTransitionCalibrationSampler()
    sources = [source(company) for company in ("AAPL", "MSFT", "GOOGL", "NVDA")]
    sampler.build(
        sources=sources,
        output_dir=tmp_path,
        annotators=["Javi"],
        sample_size=20,
    )
    path = tmp_path / "annual_risk_transition_pilot_20_javi.csv"
    rows = read_csv(path)
    rows[0]["match_correct"] = "yes"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=ANNOTATION_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    with pytest.raises(FileExistsError, match="annotated file"):
        sampler.build(
            sources=sources,
            output_dir=tmp_path,
            annotators=["Javi"],
            sample_size=20,
        )


def test_rejects_validation_or_test_sources_in_calibration_pilot(tmp_path) -> None:
    sampler = AnnualRiskTransitionCalibrationSampler()

    with pytest.raises(ValueError, match="only contain train"):
        sampler.build(
            sources=[source("AMZN", split_stage="validation")],
            output_dir=tmp_path,
            annotators=["Javi"],
            sample_size=20,
        )
