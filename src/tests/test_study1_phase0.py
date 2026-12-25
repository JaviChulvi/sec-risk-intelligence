"""Unit tests for Study 1 Phase 0 sibling modules (DR-03, DR-05, DR-08, DR-09, DR-16, DR-17)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.data_extraction.sec_filings import CompanyReference, FilingMetadata
from src.features.annual_risk_transition_corpus import extraction_version
from src.features.corpus_expansion import resolve_sp500_companies
from src.features.item_1c_scope import ITEM_1C_REQUIRED_FROM, is_item_1c_eligible, load_item_1c_safely
from src.features.retrieval_units import (
    build_filing_retrieval_units,
    is_running_footer_line,
    mask_running_footers,
    split_sentences_with_offsets,
)
from src.features.transition_quality_gate import QualityThresholds
from src.text_analysis.risk_factors import RiskFactor


def _meta(report_date: str, accession: str = "0000320193-24-000123") -> FilingMetadata:
    return FilingMetadata(
        company="Apple Inc.",
        ticker="AAPL",
        cik="0000320193",
        form="10-K",
        filing_date="2024-11-01",
        report_date=report_date,
        accession_number=accession,
        primary_document="aapl-20240928.htm",
        document_url="https://www.sec.gov/example.htm",
    )


def test_extraction_version_remains_frozen_b80af62d6785() -> None:
    """DR-03: Study 1 sibling modules MUST NOT alter extraction_version hash."""
    assert extraction_version(QualityThresholds()) == "b80af62d6785"


def test_information_loss_schema_imports_with_stdlib_only() -> None:
    """DR-17: AWS Lambda boundary requires pure stdlib imports via direct file loading."""
    code = (
        "import importlib.util, sys; "
        "spec = importlib.util.spec_from_file_location('information_loss_schema', 'src/features/information_loss_schema.py'); "
        "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); "
        "assert 'pandas' not in sys.modules and 'numpy' not in sys.modules and 'torch' not in sys.modules; "
        "assert len(mod.LOSS_LABELS) == 3"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr


def test_item_1c_boundary_date_pre_gating_and_cache_immutability(tmp_path: Path) -> None:
    """DR-05: 2023-12-14 is ineligible without touching crawler or cache; 2023-12-15 is eligible."""
    assert ITEM_1C_REQUIRED_FROM == "2023-12-15"
    assert not is_item_1c_eligible("2023-12-14")
    assert is_item_1c_eligible("2023-12-15")
    assert is_item_1c_eligible("2024-09-28")

    sentinel_extractor = MagicMock(side_effect=AssertionError("Must never call extractor before 2023-12-15"))
    res = load_item_1c_safely(
        metadata=_meta("2023-12-14", "0000320193-23-000106"),
        filing_html="<html><body>No 1C</body></html>",
        cache_dir=tmp_path,
        extractor=sentinel_extractor,
    )
    assert res.status == "ineligible"
    assert not res.eligible
    assert res.text == ""
    assert list(tmp_path.iterdir()) == []
    sentinel_extractor.assert_not_called()


def test_item_1c_distinguishes_extracted_absent_and_failed(tmp_path: Path) -> None:
    meta = _meta("2024-09-28")

    res_ok = load_item_1c_safely(
        metadata=meta,
        filing_html="<html></html>",
        cache_dir=tmp_path,
        extractor=lambda **_: {"item_1A": "Risks", "item_1C": "Item 1C. Cybersecurity\nWe manage cyber risk."},
    )
    assert res_ok.status == "extracted"
    assert "Cybersecurity" in res_ok.text

    res_abs = load_item_1c_safely(
        metadata=meta,
        filing_html="<html></html>",
        cache_dir=tmp_path,
        extractor=lambda **_: {"item_1A": "Risks", "item_1C": ""},
    )
    assert res_abs.status == "absent"
    assert res_abs.text == ""

    def _boom(**_):
        raise RuntimeError("broken HTML")

    res_fail = load_item_1c_safely(
        metadata=meta,
        filing_html="<html></html>",
        cache_dir=tmp_path,
        extractor=_boom,
    )
    assert res_fail.status == "extraction_failed"
    assert "RuntimeError" in res_fail.error


def test_running_footer_masking_preserves_offsets_and_real_numbers() -> None:
    """DR-09: mask running footers in indexed view only, preserving exact offsets and figures."""
    raw = (
        "Revenue from China was $14 million, or 5% of total sales.\n"
        "Apple Inc. | 2024 Form 10-K | 12\n"
        "Alphabet Inc.\n"
        "14\n"
        "In 2024, we expanded operations across 19 jurisdictions.\n"
    )
    assert is_running_footer_line("Apple Inc. | 2024 Form 10-K | 12", company_name="Apple Inc.")
    assert is_running_footer_line("Alphabet Inc.", company_name="Alphabet Inc.")
    assert is_running_footer_line("14")
    assert not is_running_footer_line("Revenue from China was $14 million, or 5% of total sales.")
    assert not is_running_footer_line("In 2024, we expanded operations across 19 jurisdictions.")

    masked, count = mask_running_footers(raw, company_name="Apple Inc.")
    assert count == 3
    assert len(masked) == len(raw)
    assert "$14 million" in masked
    assert "19 jurisdictions" in masked
    assert "Form 10-K" not in masked


def test_semicolon_bullet_splitting_attaches_context_stem_and_exact_offsets() -> None:
    """DR-08 & DR-11: split merged semicolon-bullet lists and preserve stem + verbatim offsets."""
    raw = (
        "Our international operations expose us to other risks, including the following:\n"
        "•restrictions on capital repatriation and currency controls in emerging markets;\n"
        "•changes in U.S. export controls affecting AI accelerators and 5G components;\n"
        "•geopolitical conflicts disrupting Taiwan manufacturing facilities.\n"
        "These factors could increase our operating costs."
    )
    clean_recs, b_cnt = split_sentences_with_offsets(raw, split_bullets=True)
    raw_recs, raw_b_cnt = split_sentences_with_offsets(raw, split_bullets=False)

    assert b_cnt == 3
    assert raw_b_cnt == 0
    assert len(clean_recs) == 5  # stem + 3 bullets + closing sentence
    assert len(raw_recs) < len(clean_recs)

    for rec in clean_recs:
        assert raw[rec["char_start"] : rec["char_end"]] == rec["raw_text"]

    bullet_recs = [r for r in clean_recs if r["is_bullet"]]
    assert len(bullet_recs) == 3
    for br in bullet_recs:
        assert "international operations expose us" in str(br["context_stem"])


def test_build_filing_retrieval_units_offsets_and_item_1c_inclusion() -> None:
    factor = RiskFactor(
        order=1,
        heading="Cybersecurity threats could harm our business.",
        body=(
            "We face persistent cyber threats.\n"
            "Apple Inc. | 2024 Form 10-K | 7\n"
            "Key risks include:\n"
            "•ransomware attacks on cloud infrastructure;\n"
            "•nation-state intrusion attempts."
        ),
        category="Operational",
    )
    units = build_filing_retrieval_units(
        accession_number="0000320193-24-000123",
        ticker="AAPL",
        report_date="2024-09-28",
        factors=[factor],
        item_1c_text="Item 1C. Cybersecurity\nOur CISO oversees enterprise threat monitoring and incident response.",
        company_name="Apple Inc.",
        clean_view=True,
    )
    assert units.footers_masked == 1
    assert units.bullets_split == 2
    assert any(u.item == "1C" for u in units.sentences)
    assert any(u.item == "1A" for u in units.sentences)
    for u in units.sentences:
        source = factor.text if u.item == "1A" else "Item 1C. Cybersecurity\nOur CISO oversees enterprise threat monitoring and incident response."
        assert source[u.char_start : u.char_end] == u.raw_text


def test_corpus_expansion_resolves_non_mag7_and_blocks_quarantined_splits() -> None:
    """DR-04 & DR-16: resolve arbitrary S&P 500 tickers via SecCompanyClient, block AMZN/META/TSLA."""
    mock_client = MagicMock()
    mock_client.company_reference.side_effect = lambda t: CompanyReference(
        cik="0000019617" if t == "JPM" else "0000200406",
        ticker=t,
        name=f"{t} Corp",
    )
    resolved = resolve_sp500_companies(mock_client, [("JPM", "Financials"), ("JNJ", "Health Care")])
    assert [c.cik for c in resolved] == ["0000019617", "0000200406"]

    with pytest.raises(ValueError, match="quarantined"):
        resolve_sp500_companies(mock_client, [("AMZN", "Consumer Discretionary")])
