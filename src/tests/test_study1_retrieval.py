"""Unit tests for Study 1 retrieval, packing, exact-bypass safety, and evaluator."""

from __future__ import annotations

import numpy as np

from src.evals.retrieval_eval import (
    GoldSpan,
    compute_auroc_auprc,
    evaluate_query_retrieval,
    evaluate_verifier_predictions,
    summarize_retrieval_records,
)
from src.features.retrieval_units import build_filing_retrieval_units
from src.retrieval.classical import BM25Index, run_exact_bypass, score_b1_repaired_incumbent
from src.retrieval.packing import (
    aggregate_unmatched_scores,
    fit_length_calibration_slope,
    pack_evidence,
    rrf_fuse_equal_pool,
)
from src.retrieval.tokenization import (
    extract_entity_figure_features,
    incumbent_tokens,
    repaired_tokens,
)
from src.text_analysis.risk_factors import RiskFactor


def test_repaired_tokens_preserve_domain_acronyms_and_figures() -> None:
    text = "AI rules in the EU and US restrict 5G IP sales from 19% to 14% ($7 billion in Q4)."
    inc = incumbent_tokens(text)
    rep = repaired_tokens(text)

    for dropped in ("ai", "eu", "us", "5g", "ip", "19", "14", "q4"):
        assert dropped not in inc
    for kept in ("ai", "eu", "us", "5g", "ip", "19%", "14%", "$7", "q4"):
        assert kept in rep


def test_entity_figure_extractor_keeps_raw_values_distinct() -> None:
    f1 = extract_entity_figure_features("We paid $14 million in China and have experienced breaches.")
    f2 = extract_entity_figure_features("We paid $40 million in Europe and may experience breaches.")
    assert "fig:$14_million" in f1 and "fig:$14_million" not in f2
    assert "fig:$40_million" in f2 and "fig:$40_million" not in f1
    assert "tense:realized" in f1 and "tense:realized" not in f2
    assert "tense:hypothetical" in f2


def test_bm25_plus_absent_terms_contribute_strictly_zero() -> None:
    """B2 contract: BM25+ delta applies ONLY when tf > 0, never inflating unrelated docs."""
    docs = [
        "semiconductor export controls in china affect gpu shipments",
        "foreign exchange hedging policies for european debt instruments",
    ]
    idx = BM25Index(docs, k1=1.2, b=0.4, delta=1.5)
    scores = idx.score("semiconductor gpu")
    assert scores[0] > 0.0
    assert scores[1] == 0.0


def test_conservative_exact_bypass_blocks_changed_bullet_stem_dr11() -> None:
    """DR-11: identical bullet text with mutated introductory stem MUST NOT bypass."""
    prior_f = RiskFactor(
        order=1,
        heading="Regulatory compliance risks",
        body=(
            "We have experienced enforcement actions under U.S. federal regulations including:\n"
            "•mandatory licensing of digital rights management software to third parties;\n"
            "•restrictions on cross-border data transfers affecting cloud infrastructure."
        ),
    )
    current_f = RiskFactor(
        order=1,
        heading="Regulatory compliance risks",
        body=(
            "We have not experienced enforcement actions under non-U.S. municipal guidelines including:\n"
            "•mandatory licensing of digital rights management software to third parties;\n"
            "•restrictions on cross-border data transfers affecting cloud infrastructure."
        ),
    )
    p_units = build_filing_retrieval_units(
        accession_number="0001-23-0001", ticker="TEST", report_date="2023-12-31", factors=[prior_f]
    )
    c_units = build_filing_retrieval_units(
        accession_number="0001-24-0001", ticker="TEST", report_date="2024-12-31", factors=[current_f]
    )
    safe = run_exact_bypass(p_units.sentences, c_units.sentences, scope_check=True)
    unsafe = run_exact_bypass(p_units.sentences, c_units.sentences, scope_check=False)

    # Naive unsafe bypass wrongly bypasses both verbatim bullets despite negated/changed stem
    unsafe_bullet_hits = sum(1 for u, m in zip(p_units.sentences, unsafe) if u.is_bullet and m.matched)
    safe_bullet_hits = sum(1 for u, m in zip(p_units.sentences, safe) if u.is_bullet and m.matched)
    assert unsafe_bullet_hits == 2
    # Conservative scope-checked bypass catches the stem mutation and refuses bypass
    assert safe_bullet_hits == 0
    assert any("bullet_stem" in m.reason for m in safe)


def test_rrf_equal_pool_enforces_deduplicated_depth_dr12() -> None:
    r1 = [(0, 10.0), (1, 9.0), (2, 8.0), (3, 7.0), (4, 6.0)]
    r2 = [(1, 0.9), (5, 0.8), (6, 0.7), (0, 0.6), (7, 0.5)]
    fused = rrf_fuse_equal_pool([r1, r2], pool_size=4, c=30.0)
    assert len(fused) == 4
    assert len({doc_id for doc_id, _ in fused}) == 4
    # Items 0 and 1 appear high in both lists, so they should lead
    assert {fused[0][0], fused[1][0]} == {0, 1}


def test_coverage_packing_beats_top_k_on_split_factor_dr12() -> None:
    """DR-12: coverage-aware packing preserves both halves of a 1:2 split under tight budget."""
    c_factors = [
        RiskFactor(order=1, heading="Theme A duplicate 1", body="Cloud datacenter power grid capacity limits. " * 20),
        RiskFactor(order=2, heading="Theme A duplicate 2", body="Cloud datacenter power grid capacity limits. " * 20),
        RiskFactor(order=3, heading="Theme B split", body="Taiwan export license controls on AI chips. " * 20),
    ]
    c_units = build_filing_retrieval_units(
        accession_number="0001-24-0001", ticker="TEST", report_date="2024-12-31", factors=c_factors
    )
    cands = c_units.factors
    # Dominant theme A gets higher factor-level score for both duplicates, starving Theme B under top_k
    factor_scores = np.array([0.95, 0.90, 0.70])
    # Prior has 2 units: unit 0 matches Theme A (cands 0,1), unit 1 matches Theme B (cand 2)
    p2c = np.array([
        [0.95, 0.92, 0.05],
        [0.05, 0.05, 0.94],
    ])
    budget = 380  # fits exactly 2 factors (~165-191 tokens each), not all 3

    pkt_topk = pack_evidence(candidates=cands, factor_scores=factor_scores, prior_to_cand_scores=p2c, token_budget=budget, strategy="top_k")
    pkt_cov = pack_evidence(candidates=cands, factor_scores=factor_scores, prior_to_cand_scores=p2c, token_budget=budget, strategy="coverage")

    assert {u.factor_order for u in pkt_topk.units} == {1, 2}
    assert {u.factor_order for u in pkt_cov.units} == {1, 3}


def test_ec_at_budget_and_or_semantics_and_total_loss_false_support() -> None:
    c_factors = [
        RiskFactor(order=2, heading="Cloud investments", body="Our cloud strategy requires massive GPU datacenter investments."),
        RiskFactor(order=3, heading="AI talent", body="Our success depends on attracting specialized AI engineering talent."),
    ]
    c_units = build_filing_retrieval_units(
        accession_number="0001-24-0001", ticker="MSFT", report_date="2024-06-30", factors=c_factors
    )
    pkt_both = pack_evidence(candidates=c_units.factors, factor_scores=np.array([0.9, 0.8]), token_budget=512, strategy="top_k")
    pkt_one = pack_evidence(candidates=c_units.factors[:1], factor_scores=np.array([0.9]), token_budget=512, strategy="top_k")

    gold_split = [
        GoldSpan(item="1A", factor_order=2, text="massive GPU datacenter investments", required_group="part_a"),
        GoldSpan(item="1A", factor_order=3, text="specialized AI engineering talent", required_group="part_b"),
    ]
    rec_full = evaluate_query_retrieval(
        query_id="q1", ticker="MSFT", stratum="split", gold_spans=gold_split, is_total_loss=False,
        candidates=c_units.factors, ranked_indices=[0, 1], ranked_scores=[0.9, 0.8], packet=pkt_both,
    )
    rec_half = evaluate_query_retrieval(
        query_id="q2", ticker="MSFT", stratum="split", gold_spans=gold_split, is_total_loss=False,
        candidates=c_units.factors, ranked_indices=[0], ranked_scores=[0.9], packet=pkt_one,
    )
    rec_total = evaluate_query_retrieval(
        query_id="q3", ticker="NVDA", stratum="total", gold_spans=[], is_total_loss=True,
        candidates=c_units.factors, ranked_indices=[0], ranked_scores=[0.85], packet=pkt_one,
    )

    assert rec_full.ec_at_budget == 1.0 and rec_full.unit_coverage == 1.0
    assert rec_half.ec_at_budget == 0.0 and rec_half.unit_coverage == 0.5
    assert rec_total.ec_at_budget is None and rec_total.false_support is True

    summary = summarize_retrieval_records([rec_full, rec_half, rec_total])
    assert summary["ec_at_budget"] == 0.5
    assert summary["false_support_rate"] == 1.0


def test_auroc_auprc_length_calibration_and_verifier_eval() -> None:
    auroc, auprc = compute_auroc_auprc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1])
    assert auroc == 1.0 and auprc == 1.0

    # Length calibration: longer factors have higher max unmatched under random noise
    slope = fit_length_calibration_slope([[0.1, 0.2], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]])
    assert slope > 0.0
    agg = aggregate_unmatched_scores([0.1, 0.2, 0.7, 0.2, 0.1], tau=0.5, length_slope=slope)
    assert agg["raw_max"] == 0.7 and agg["length_calibrated"] < 0.7

    # B1 repaired incumbent recovers renamed heading when body matches
    c_units = build_filing_retrieval_units(
        accession_number="0001-24-0001", ticker="GOOGL", report_date="2024-12-31",
        factors=[RiskFactor(order=16, heading="Completely Renamed Legal Section", body="We are subject to EU AI and IP laws across 19 countries.")],
    )
    s_low_hw = score_b1_repaired_incumbent("Old Heading", "We are subject to EU AI and IP laws across 19 countries.", c_units.factors, heading_weight=0.0)
    s_high_hw = score_b1_repaired_incumbent("Old Heading", "We are subject to EU AI and IP laws across 19 countries.", c_units.factors, heading_weight=0.5)
    assert s_low_hw[0] > s_high_hw[0] + 0.3

    ev = evaluate_verifier_predictions(
        gold_rows=[
            {"loss_label": "none", "loss_types": "", "not_loss_reason": "relocated"},
            {"loss_label": "partial", "loss_types": "exposure|quantification", "comparison_scope": "prior_only"},
            {"loss_label": "total", "loss_types": "occurred_fact"},
        ],
        pred_rows=[
            {"loss_label": "none", "loss_types": "", "quote_grounded": True, "input_tokens": 1000},
            {"loss_label": "partial", "loss_types": "exposure", "quote_grounded": True, "input_tokens": 1200},
            {"loss_label": "total", "loss_types": "occurred_fact", "quote_grounded": True, "input_tokens": 900},
        ],
        full_context_tokens=[10000, 10000, 10000],
    )
    assert ev["macro_f1"] == 1.0
    assert ev["move_fpr"] == 0.0
    assert ev["token_reduction_vs_a4"] == 0.8967
