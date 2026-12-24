"""Phase 1 Classical Baseline Decomposition Runner (Pure CPU, 0 Colab CCUs).

Executes the pre-registered Study 1 Phase 1 ablation ladder on real train data
(D0 dev-v0, D1 pilot-24, D2 train-705 bypass/length-bias audit, D3 real MAG7 &
multi-sector S&P 500 Item 1C cyber transitions) and keeps D4 (120 controlled
synthetic counterfactuals) strictly separated from real-corpus metrics.
"""

from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.evals.retrieval_eval import (
    QueryEvalRecord,
    compute_auroc_auprc,
    evaluate_query_retrieval,
    paired_bootstrap_diff,
    summarize_retrieval_records,
)
from src.evals.study1_datasets import (
    LoadedFilingPair,
    Study1Query,
    build_d0_dev_v0_queries,
    build_d1_pilot24_queries,
    build_d3_real_cyber_1c_queries,
    build_d4_synthetic_counterfactuals,
    export_study1_benchmark_bundle,
    load_sp500_expansion_pairs,
    load_train_mag7_pairs,
)
from src.features.annual_risk_transition import AnnualRiskSnapshot, AnnualRiskTransitionBuilder
from src.features.retrieval_units import FilingRetrievalUnits, RetrievalUnit, build_filing_retrieval_units
from src.retrieval.classical import ClassicalFilingRetriever, build_train_idf, run_exact_bypass
from src.retrieval.packing import PackingStrategy, aggregate_unmatched_scores, fit_length_calibration_slope
from src.retrieval.tokenization import normalized_text
from src.text_analysis.risk_factors import RiskFactor


def _eval_arm_on_queries(
    *,
    queries: Sequence[Study1Query],
    pairs: dict[str, LoadedFilingPair],
    train_idf: dict[str, float],
    arm_id: str,
    granularity: str = "sentence",
    token_budget: int = 2048,
    packing: PackingStrategy = "coverage",
    include_1c: bool = True,
    clean_view: bool = True,
    heading_weight: float = 0.10,
    bm25_k1: float = 1.2,
    bm25_b: float = 0.4,
    bm25_delta: float = 1.0,
    scope_check_bypass: bool = True,
    retriever_cache: dict[tuple[str, bool], ClassicalFilingRetriever] | None = None,
) -> tuple[dict[str, Any], list[QueryEvalRecord], dict[str, Any]]:
    """Run one classical arm across a list of Study1Query objects."""
    rcache = retriever_cache if retriever_cache is not None else {}
    records: list[QueryEvalRecord] = []
    latencies_ms: list[float] = []
    total_bypassed = 0
    total_prior_units = 0
    per_stratum: dict[str, list[QueryEvalRecord]] = defaultdict(list)

    # For partial-loss unmatched-unit AUROC/AUPRC (sentence-level & factor-level)
    sent_y_true: list[int] = []
    sent_y_score: list[float] = []
    factor_unmatched_by_label: dict[str, list[tuple[int, list[float]]]] = defaultdict(list)

    for q in queries:
        if q.dataset == "D4_synthetic":
            assert q.synthetic_current_factors is not None
            rkey = (q.pair_id, clean_view)
            if rkey not in rcache:
                c_units = build_filing_retrieval_units(
                    accession_number=q.current_accession,
                    ticker=q.ticker,
                    report_date=q.current_report_date,
                    factors=q.synthetic_current_factors,
                    item_1c_text=q.synthetic_current_item_1c,
                    clean_view=clean_view,
                )
                p_factor = q.synthetic_prior_factor or RiskFactor(order=1, heading=q.prior_heading, body=q.prior_body)
                p_units = build_filing_retrieval_units(
                    accession_number=q.prior_accession,
                    ticker=q.ticker,
                    report_date=q.prior_report_date,
                    factors=[p_factor],
                    clean_view=clean_view,
                )
                from src.data_extraction.sec_filings import FilingMetadata
                p_snap = AnnualRiskSnapshot.create(
                    company_key=q.ticker,
                    metadata=FilingMetadata(q.ticker, q.ticker, "0000000001", "10-K", "2023-11-01", "2023-09-30", q.prior_accession, "p.htm", "local:p"),
                    factors=[p_factor],
                )
                c_snap = AnnualRiskSnapshot.create(
                    company_key=q.ticker,
                    metadata=FilingMetadata(q.ticker, q.ticker, "0000000001", "10-K", "2024-11-01", "2024-09-30", q.current_accession, "c.htm", "local:c"),
                    factors=list(q.synthetic_current_factors),
                )
                ret = ClassicalFilingRetriever(
                    current_units=c_units,
                    prior_snapshot=p_snap,
                    current_snapshot=c_snap,
                    train_idf=train_idf,
                )
                rcache[rkey] = (ret, c_units, list(p_units.sentences))  # type: ignore[assignment]
            retriever, c_units, p_sents = rcache[rkey]  # type: ignore[misc]
        else:
            pair = pairs[q.pair_id]
            c_units = pair.current_units_clean if clean_view else pair.current_units_raw
            p_units = pair.prior_units_clean if clean_view else pair.prior_units_raw
            p_sents = [u for u in p_units.sentences if u.item == "1A" and u.factor_order == q.prior_factor_order]
            rkey = (q.pair_id, clean_view)
            if rkey not in rcache:
                rcache[rkey] = ClassicalFilingRetriever(
                    current_units=c_units,
                    prior_snapshot=pair.prior_loaded.snapshot,
                    current_snapshot=pair.current_loaded.snapshot,
                    train_idf=train_idf,
                )
            retriever = rcache[rkey]

        t0 = time.perf_counter()
        res = retriever.retrieve(
            arm_id=arm_id,
            prior_factor_order=q.prior_factor_order,
            prior_heading=q.prior_heading,
            prior_body=q.prior_body,
            prior_sentences=p_sents,
            granularity=granularity,
            token_budget=token_budget,
            packing=packing,
            include_1c=include_1c,
            heading_weight=heading_weight,
            bm25_k1=bm25_k1,
            bm25_b=bm25_b,
            bm25_delta=bm25_delta,
            scope_check_bypass=scope_check_bypass,
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        total_bypassed += res.bypassed_count
        total_prior_units += res.total_prior_units

        cand_list = list(c_units.by_granularity(res.granularity))
        if not include_1c or arm_id == "A0":
            cand_list = [u for u in cand_list if u.item == "1A"]

        rec = evaluate_query_retrieval(
            query_id=q.query_id,
            ticker=q.ticker,
            stratum=q.stratum,
            gold_spans=q.gold_spans,
            is_total_loss=q.is_total_loss,
            candidates=cand_list,
            ranked_indices=res.ranked_indices,
            ranked_scores=res.ranked_scores,
            packet=res.packet,
        )
        records.append(rec)
        per_stratum[q.stratum].append(rec)

        # Unmatched-unit ground truth tracking
        if p_sents and len(res.prior_unit_max_scores) == len(p_sents):
            u_scores = [1.0 - float(s) for s in res.prior_unit_max_scores]
            if q.loss_label in {"none", "partial", "total"}:
                factor_unmatched_by_label[q.loss_label].append((len(p_sents), u_scores))
            if q.lost_prior_sentence_snippets:
                lost_norms = [normalized_text(s) for s in q.lost_prior_sentence_snippets if s.strip()]
                for ps, us in zip(p_sents, u_scores):
                    ps_norm = normalized_text(ps.indexed_text)
                    is_lost = int(
                        any(
                            (len(ps_norm) >= 20 and ps_norm in ln)
                            or (len(ln) >= 20 and ln[:60] in ps_norm)
                            for ln in lost_norms
                        )
                    )
                    sent_y_true.append(is_lost)
                    sent_y_score.append(us)

    summary = summarize_retrieval_records(records)
    summary["p50_ms"] = round(float(np.median(latencies_ms)), 2) if latencies_ms else 0.0
    summary["p95_ms"] = round(float(np.quantile(latencies_ms, 0.95)), 2) if latencies_ms else 0.0
    summary["bypass_rate"] = round(total_bypassed / max(total_prior_units, 1), 4)
    summary["by_stratum"] = {
        st: {
            "n": len(recs),
            "ec_at_budget": summarize_retrieval_records(recs)["ec_at_budget"],
            "mean_unit_coverage": summarize_retrieval_records(recs)["mean_unit_coverage"],
            "recall@10": summarize_retrieval_records(recs).get("recall@10", 0.0),
        }
        for st, recs in sorted(per_stratum.items())
    }

    # Sentence-level & factor-level unmatched diagnostics (DR-13)
    diag: dict[str, Any] = {}
    if sent_y_true and sum(sent_y_true) > 0 and sum(sent_y_true) < len(sent_y_true):
        auroc, auprc = compute_auroc_auprc(sent_y_true, sent_y_score)
        diag["sentence_unmatched_auroc"] = auroc
        diag["sentence_unmatched_auprc"] = auprc
        diag["sentence_unmatched_n"] = len(sent_y_true)
        diag["sentence_unmatched_pos"] = sum(sent_y_true)

    if factor_unmatched_by_label.get("none") and (factor_unmatched_by_label.get("partial") or factor_unmatched_by_label.get("total")):
        slope = fit_length_calibration_slope([scores for _, scores in factor_unmatched_by_label["none"]])
        f_diag = {}
        for agg_key in ("raw_max", "worst_decile_mean", "prop_above_tau", "length_calibrated"):
            yt, ys = [], []
            for lbl, items in factor_unmatched_by_label.items():
                for _, sc in items:
                    yt.append(0 if lbl == "none" else 1)
                    ys.append(aggregate_unmatched_scores(sc, tau=0.45, length_slope=slope)[agg_key])
            ar, ap = compute_auroc_auprc(yt, ys)
            f_diag[agg_key] = {"auroc": ar, "auprc": ap}
        diag["factor_loss_detection"] = f_diag
        diag["length_calibration_slope"] = round(slope, 4)

    summary["unmatched_diagnostics"] = diag
    return summary, records, diag


def run_d2_corpus_bypass_and_length_bias_audit(
    train_pairs: dict[str, LoadedFilingPair],
    train_idf: dict[str, float],
) -> dict[str, Any]:
    """Run corpus-wide DR-11 bypass coverage & DR-13 length-bias audit on all 705 train factors."""
    total_factors = 0
    total_sents = 0
    safe_bypassed = 0
    unsafe_bypassed = 0
    safe_reasons: dict[str, int] = defaultdict(int)

    # Track DR-13 length bias on confirmed unchanged/editorial factors (Incumbent change_type in unchanged/editorial)
    unchanged_lengths: list[int] = []
    unchanged_raw_max: list[float] = []
    unchanged_worst_dec: list[float] = []

    for pair_id, pair in sorted(train_pairs.items()):
        trans = AnnualRiskTransitionBuilder().build(
            pair.prior_loaded.snapshot, pair.current_loaded.snapshot
        )
        change_by_prior = {ch.prior.order: ch.change_type for ch in trans.matched}
        retriever = ClassicalFilingRetriever(
            current_units=pair.current_units_clean,
            prior_snapshot=pair.prior_loaded.snapshot,
            current_snapshot=pair.current_loaded.snapshot,
            train_idf=train_idf,
        )
        c_sents = list(pair.current_units_clean.sentences)

        for pf in pair.prior_loaded.snapshot.factors:
            total_factors += 1
            p_sents = [u for u in pair.prior_units_clean.sentences if u.item == "1A" and u.factor_order == pf.order]
            total_sents += len(p_sents)
            safe = run_exact_bypass(p_sents, c_sents, scope_check=True)
            unsafe = run_exact_bypass(p_sents, c_sents, scope_check=False)
            safe_bypassed += sum(1 for m in safe if m.matched)
            unsafe_bypassed += sum(1 for m in unsafe if m.matched)
            for m in safe:
                safe_reasons[m.reason] += 1

            ctype = change_by_prior.get(pf.order, "removed")
            if ctype in {"unchanged", "editorial"} and p_sents:
                res = retriever.retrieve(
                    arm_id="B5",
                    prior_factor_order=pf.order,
                    prior_heading=pf.heading,
                    prior_body=pf.body,
                    prior_sentences=p_sents,
                    granularity="sentence",
                    token_budget=2048,
                    packing="coverage",
                )
                u_scores = [1.0 - float(s) for s in res.prior_unit_max_scores]
                agg = aggregate_unmatched_scores(u_scores)
                unchanged_lengths.append(len(p_sents))
                unchanged_raw_max.append(agg["raw_max"])
                unchanged_worst_dec.append(agg["worst_decile_mean"])

    # Compute correlation between factor sentence count and raw_max unmatched on intact factors (DR-13)
    corr_raw = float(np.corrcoef(unchanged_lengths, unchanged_raw_max)[0, 1]) if len(unchanged_lengths) > 2 else 0.0
    corr_dec = float(np.corrcoef(unchanged_lengths, unchanged_worst_dec)[0, 1]) if len(unchanged_lengths) > 2 else 0.0
    short_fp = float(np.mean([u >= 0.45 for n, u in zip(unchanged_lengths, unchanged_raw_max) if n <= 10])) if unchanged_lengths else 0.0
    long_fp = float(np.mean([u >= 0.45 for n, u in zip(unchanged_lengths, unchanged_raw_max) if n >= 25])) if unchanged_lengths else 0.0

    return {
        "train_factors_audited": total_factors,
        "train_sentences_audited": total_sents,
        "safe_bypass_count": safe_bypassed,
        "safe_bypass_rate": round(safe_bypassed / max(total_sents, 1), 4),
        "unsafe_bypass_count": unsafe_bypassed,
        "unsafe_bypass_rate": round(unsafe_bypassed / max(total_sents, 1), 4),
        "blocked_by_scope_guardrails": unsafe_bypassed - safe_bypassed,
        "safe_bypass_reason_counts": dict(sorted(safe_reasons.items())),
        "dr13_length_bias_on_unchanged_editorial": {
            "n_intact_factors": len(unchanged_lengths),
            "corr_n_sents_vs_raw_max": round(corr_raw, 4),
            "corr_n_sents_vs_worst_decile": round(corr_dec, 4),
            "raw_max_ge_045_rate_short_le10_sents": round(short_fp, 4),
            "raw_max_ge_045_rate_long_ge25_sents": round(long_fp, 4),
        },
    }


def run_phase1_full(output_dir: Path = Path("outputs/study1")) -> dict[str, Any]:
    """Execute complete Phase 0 bundle export + Phase 1 classical decomposition."""
    output_dir.mkdir(parents=True, exist_ok=True)
    print("[Phase 0/1] Loading 27 MAG7 train >= 2019 pairs...", flush=True)
    train_pairs = load_train_mag7_pairs()
    print(f"[Phase 0/1] Loaded {len(train_pairs)} MAG7 train pairs.", flush=True)

    sp500_pairs = load_sp500_expansion_pairs()
    print(f"[Phase 0/1] Loaded {len(sp500_pairs)} multi-sector S&P 500 expansion pairs.", flush=True)

    # Export portable benchmark bundle for Colab Notebooks 1-3
    manifest = export_study1_benchmark_bundle(
        train_pairs=train_pairs,
        sp500_pairs=sp500_pairs,
        output_dir=output_dir,
    )
    print("[Phase 0] Bundle exported:", json.dumps(manifest["dataset_counts"]), flush=True)

    # Fit IDF strictly on MAG7 train corpus (DR-04: zero AMZN/META/TSLA or S&P 500 leakage)
    train_texts = [
        u.indexed_text
        for p in train_pairs.values()
        for u in p.current_units_clean.sentences
    ]
    train_idf = build_train_idf(train_texts)

    d0 = build_d0_dev_v0_queries(train_pairs)
    d1, _ = build_d1_pilot24_queries(train_pairs)
    d3_mag7 = build_d3_real_cyber_1c_queries(train_pairs, dataset_name="D3_cyber_1c")
    d3_sp500 = build_d3_real_cyber_1c_queries(sp500_pairs, dataset_name="D3_sp500_1c")
    d4 = build_d4_synthetic_counterfactuals(train_pairs, n_sources=10)

    all_pairs = {**train_pairs, **sp500_pairs}
    rcache: dict[tuple[str, bool], ClassicalFilingRetriever] = {}

    results: dict[str, Any] = {
        "corpus_manifest": manifest,
        "step_ladder_D0": {},
        "step_ladder_D1": {},
        "step_ladder_D3_mag7_1c": {},
        "step_ladder_D3_sp500_1c": {},
        "step_ladder_D4_synthetic": {},
        "b1_heading_weight_sweep_D0": {},
        "b2_bm25_hyperparam_sweep_D0": {},
        "preprocessing_ablation_D0_D1": {},
        "token_budget_sweep_D0_D4": {},
        "packing_ablation_D1_D4": {},
        "granularity_ablation_D0_D4": {},
        "scope_1c_ablation": {},
        "dr11_unsafe_vs_safe_bypass_D4_p12": {},
        "d2_train_705_audit": {},
        "paired_bootstrap_vs_A0_D0": {},
    }

    # 1. Step-by-step classical ladder: A0 -> A1 -> A2 -> A5 -> B1 -> B2 -> B3 -> B4 -> B5
    ladder_configs = [
        ("A0_incumbent", dict(arm_id="A0", granularity="factor", packing="top_k", include_1c=False)),
        ("A1_naive_tfidf", dict(arm_id="A1", granularity="factor", packing="top_k", include_1c=True)),
        ("A2_vanilla_bm25", dict(arm_id="A2", granularity="sentence", packing="top_k", include_1c=True)),
        ("A5_exact_only", dict(arm_id="A5", granularity="sentence", packing="top_k", include_1c=True)),
        ("B1_repaired_incumbent_hw010", dict(arm_id="B1", granularity="factor", packing="top_k", heading_weight=0.10, include_1c=True)),
        ("B2_bm25_plus", dict(arm_id="B2", granularity="sentence", packing="coverage", bm25_k1=1.2, bm25_b=0.4, bm25_delta=1.0, include_1c=True)),
        ("B3_word_char_tfidf", dict(arm_id="B3", granularity="sentence", packing="coverage", include_1c=True)),
        ("B4_entity_figure", dict(arm_id="B4", granularity="sentence", packing="coverage", include_1c=True)),
        ("B5_tuned_lexical_exact_cov", dict(arm_id="B5", granularity="sentence", packing="coverage", bm25_k1=1.2, bm25_b=0.4, bm25_delta=1.0, include_1c=True)),
    ]

    d0_records_by_arm: dict[str, list[QueryEvalRecord]] = {}
    for name, cfg in ladder_configs:
        print(f"[Phase 1] Running ladder arm {name}...", flush=True)
        s0, r0, _ = _eval_arm_on_queries(queries=d0, pairs=all_pairs, train_idf=train_idf, retriever_cache=rcache, **cfg)
        s1, _, _ = _eval_arm_on_queries(queries=d1, pairs=all_pairs, train_idf=train_idf, retriever_cache=rcache, **cfg)
        s3m, _, _ = _eval_arm_on_queries(queries=d3_mag7, pairs=all_pairs, train_idf=train_idf, retriever_cache=rcache, **cfg)
        s3s, _, _ = _eval_arm_on_queries(queries=d3_sp500, pairs=all_pairs, train_idf=train_idf, retriever_cache=rcache, **cfg) if d3_sp500 else ({}, [], {})
        s4, _, _ = _eval_arm_on_queries(queries=d4, pairs=all_pairs, train_idf=train_idf, retriever_cache=rcache, **cfg)
        results["step_ladder_D0"][name] = s0
        results["step_ladder_D1"][name] = s1
        results["step_ladder_D3_mag7_1c"][name] = s3m
        results["step_ladder_D3_sp500_1c"][name] = s3s
        results["step_ladder_D4_synthetic"][name] = s4
        d0_records_by_arm[name] = r0

    # Paired bootstrap CIs on D0 EC@2048 vs A0 and vs B5
    a0_ec = [r.ec_at_budget for r in d0_records_by_arm["A0_incumbent"] if not r.is_total_loss and r.oracle_feasible and r.ec_at_budget is not None]
    for name, recs in d0_records_by_arm.items():
        if name == "A0_incumbent":
            continue
        arm_ec = [r.ec_at_budget for r in recs if not r.is_total_loss and r.oracle_feasible and r.ec_at_budget is not None]
        results["paired_bootstrap_vs_A0_D0"][name] = paired_bootstrap_diff(arm_ec, a0_ec)

    # 2. B1 Heading weight sweep {0.0, 0.10, 0.25, 0.50} on D0
    for hw in (0.0, 0.10, 0.25, 0.50):
        s, _, _ = _eval_arm_on_queries(
            queries=d0, pairs=all_pairs, train_idf=train_idf, retriever_cache=rcache,
            arm_id="B1", granularity="factor", packing="top_k", heading_weight=hw,
        )
        results["b1_heading_weight_sweep_D0"][f"hw_{hw:.2f}"] = s

    # 3. B2 BM25/BM25+ hyperparameter sweep on D0
    for k1 in (0.6, 1.2, 1.8):
        for b in (0.0, 0.4, 0.75):
            for delta in (0.0, 0.5, 1.0):
                s, _, _ = _eval_arm_on_queries(
                    queries=d0, pairs=all_pairs, train_idf=train_idf, retriever_cache=rcache,
                    arm_id="B2", granularity="sentence", packing="coverage",
                    bm25_k1=k1, bm25_b=b, bm25_delta=delta,
                )
                results["b2_bm25_hyperparam_sweep_D0"][f"k1={k1}_b={b}_d={delta}"] = {
                    "ec_at_budget": s["ec_at_budget"],
                    "mean_unit_coverage": s["mean_unit_coverage"],
                    "mrr": s["mrr"],
                    "recall@10": s.get("recall@10", 0.0),
                    "sentence_unmatched_auprc": s.get("unmatched_diagnostics", {}).get("sentence_unmatched_auprc"),
                }

    # 4. Preprocessing ablation: raw vs clean view (DR-08 & DR-09)
    for arm in ("A2", "B5"):
        for clean in (False, True):
            s0, _, _ = _eval_arm_on_queries(
                queries=d0, pairs=all_pairs, train_idf=train_idf, retriever_cache=rcache,
                arm_id=arm, granularity="sentence", packing="coverage", clean_view=clean,
            )
            s1, _, _ = _eval_arm_on_queries(
                queries=d1, pairs=all_pairs, train_idf=train_idf, retriever_cache=rcache,
                arm_id=arm, granularity="sentence", packing="coverage", clean_view=clean,
            )
            results["preprocessing_ablation_D0_D1"][f"{arm}_clean={clean}"] = {
                "D0_ec": s0["ec_at_budget"],
                "D0_mrr": s0["mrr"],
                "D0_auprc": s0.get("unmatched_diagnostics", {}).get("sentence_unmatched_auprc"),
                "D1_ec": s1["ec_at_budget"],
                "D1_mrr": s1["mrr"],
            }

    # 5. Token budget sweep (512, 1024, 2048, 4096)
    for budget in (512, 1024, 2048, 4096):
        s0, _, _ = _eval_arm_on_queries(
            queries=d0, pairs=all_pairs, train_idf=train_idf, retriever_cache=rcache,
            arm_id="B5", granularity="sentence", token_budget=budget, packing="coverage",
        )
        s4, _, _ = _eval_arm_on_queries(
            queries=d4, pairs=all_pairs, train_idf=train_idf, retriever_cache=rcache,
            arm_id="B5", granularity="sentence", token_budget=budget, packing="coverage",
        )
        results["token_budget_sweep_D0_D4"][f"B_{budget}"] = {
            "D0_ec": s0["ec_at_budget"],
            "D0_unit_cov": s0["mean_unit_coverage"],
            "D0_oracle_feas": s0["oracle_feasibility"],
            "D4_ec": s4["ec_at_budget"],
            "D4_unit_cov": s4["mean_unit_coverage"],
        }

    # 6. Packing strategy ablation (top_k vs mmr vs round_robin vs coverage) at tight B=512 & B=2048
    for strat in ("top_k", "mmr", "round_robin", "coverage"):
        for budget in (512, 2048):
            s1, _, _ = _eval_arm_on_queries(
                queries=d1, pairs=all_pairs, train_idf=train_idf, retriever_cache=rcache,
                arm_id="B5", granularity="sentence", token_budget=budget, packing=strat,  # type: ignore[arg-type]
            )
            s4, _, _ = _eval_arm_on_queries(
                queries=d4, pairs=all_pairs, train_idf=train_idf, retriever_cache=rcache,
                arm_id="B5", granularity="sentence", token_budget=budget, packing=strat,  # type: ignore[arg-type]
            )
            results["packing_ablation_D1_D4"][f"{strat}_B{budget}"] = {
                "D1_ec": s1["ec_at_budget"],
                "D1_split_ec": s1["by_stratum"].get("pilot_1_to_2_split", {}).get("ec_at_budget"),
                "D4_ec": s4["ec_at_budget"],
                "D4_p02_split_ec": s4["by_stratum"].get("p02_split_1_to_N", {}).get("ec_at_budget"),
                "D4_redundancy": s4["mean_redundancy"],
            }

    # 7. Granularity ablation at equal B=2048 (factor vs paragraph vs sentence vs sentence_context vs window)
    for gran in ("factor", "paragraph", "sentence", "sentence_context", "window"):
        s0, _, _ = _eval_arm_on_queries(
            queries=d0, pairs=all_pairs, train_idf=train_idf, retriever_cache=rcache,
            arm_id="B5", granularity=gran, token_budget=2048, packing="coverage",
        )
        s4, _, _ = _eval_arm_on_queries(
            queries=d4, pairs=all_pairs, train_idf=train_idf, retriever_cache=rcache,
            arm_id="B5", granularity=gran, token_budget=2048, packing="coverage",
        )
        results["granularity_ablation_D0_D4"][gran] = {
            "D0_ec": s0["ec_at_budget"],
            "D0_mrr": s0["mrr"],
            "D0_loc_f1": s0["span_loc_f1"],
            "D4_ec": s4["ec_at_budget"],
            "D4_p02_split": s4["by_stratum"].get("p02_split_1_to_N", {}).get("ec_at_budget"),
            "D4_p11_trunc": s4["by_stratum"].get("p11_truncation_gt512", {}).get("ec_at_budget"),
        }

    # 8. Item 1C scope ablation (Item 1A only vs Item 1A + 1C)
    d4_p04 = [q for q in d4 if q.synthetic_probe_type == "p04_item_1c_move"]
    for inc_1c in (False, True):
        sm, _, _ = _eval_arm_on_queries(
            queries=d3_mag7, pairs=all_pairs, train_idf=train_idf, retriever_cache=rcache,
            arm_id="B5", granularity="sentence", token_budget=2048, packing="coverage", include_1c=inc_1c,
        )
        ss, _, _ = _eval_arm_on_queries(
            queries=d3_sp500, pairs=all_pairs, train_idf=train_idf, retriever_cache=rcache,
            arm_id="B5", granularity="sentence", token_budget=2048, packing="coverage", include_1c=inc_1c,
        ) if d3_sp500 else ({"ec_at_budget": None, "mean_unit_coverage": None}, [], {})
        sp4, _, _ = _eval_arm_on_queries(
            queries=d4_p04, pairs=all_pairs, train_idf=train_idf, retriever_cache=rcache,
            arm_id="B5", granularity="sentence", token_budget=2048, packing="coverage", include_1c=inc_1c,
        )
        results["scope_1c_ablation"][f"include_1c={inc_1c}"] = {
            "D3_mag7_ec": sm["ec_at_budget"],
            "D3_mag7_unit_cov": sm["mean_unit_coverage"],
            "D3_sp500_ec": ss.get("ec_at_budget"),
            "D3_sp500_unit_cov": ss.get("mean_unit_coverage"),
            "D4_p04_1c_move_ec": sp4["ec_at_budget"],
        }

    # 9. DR-11 Unsafe vs Conservative Exact Bypass on D4 Probe #12 (changed bullet stem)
    d4_p12 = [q for q in d4 if q.synthetic_probe_type == "p12_unsafe_bullet_stem_bypass"]
    for safe_flag in (False, True):
        false_bypasses = 0
        total_bullets = 0
        for q in d4_p12:
            assert q.synthetic_current_factors is not None and q.synthetic_prior_factor is not None
            pu = build_filing_retrieval_units(
                accession_number=q.prior_accession, ticker=q.ticker, report_date=q.prior_report_date,
                factors=[q.synthetic_prior_factor], clean_view=True,
            )
            cu = build_filing_retrieval_units(
                accession_number=q.current_accession, ticker=q.ticker, report_date=q.current_report_date,
                factors=q.synthetic_current_factors, clean_view=True,
            )
            matches = run_exact_bypass(pu.sentences, cu.sentences, scope_check=safe_flag)
            for s, m in zip(pu.sentences, matches):
                if s.is_bullet:
                    total_bullets += 1
                    if m.matched:
                        false_bypasses += 1
        results["dr11_unsafe_vs_safe_bypass_D4_p12"][f"scope_check={safe_flag}"] = {
            "total_trapped_bullets": total_bullets,
            "unsafe_bypasses_triggered": false_bypasses,
            "false_bypass_rate": round(false_bypasses / max(total_bullets, 1), 4),
        }

    # 10. Corpus-wide D2 (705 train MAG7 factors) bypass & DR-13 length-bias audit
    print("[Phase 1] Running full D2 (705 train MAG7 factors) bypass & DR-13 length-bias audit...", flush=True)
    results["d2_train_705_audit"] = run_d2_corpus_bypass_and_length_bias_audit(train_pairs, train_idf)

    out_path = output_dir / "phase1_classical_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[Phase 1] Saved complete classical results to {out_path}", flush=True)
    return results


if __name__ == "__main__":
    res = run_phase1_full()
    print("\n=== PHASE 1 HEADLINE SUMMARY (D0 dev-v0, EC@2048) ===")
    for arm, stats in res["step_ladder_D0"].items():
        print(
            f"  {arm:30s} EC@2048={stats['ec_at_budget']:.3f}  Cov={stats['mean_unit_coverage']:.3f}  "
            f"MRR={stats['mrr']:.3f}  R@10={stats.get('recall@10', 0):.3f}  "
            f"p95={stats['p95_ms']:6.1f}ms  bypass={stats['bypass_rate']:.2%}"
        )
    print("\n=== PHASE 1 HEADLINE SUMMARY (D4 synthetic 120 probes, EC@2048) ===")
    for arm, stats in res["step_ladder_D4_synthetic"].items():
        p09 = stats["by_stratum"].get("p09_full_paraphrase", {}).get("ec_at_budget", 0)
        p02 = stats["by_stratum"].get("p02_split_1_to_N", {}).get("ec_at_budget", 0)
        p04 = stats["by_stratum"].get("p04_item_1c_move", {}).get("ec_at_budget", 0)
        print(
            f"  {arm:30s} EC@2048={stats['ec_at_budget']:.3f}  Split={p02:.2f}  1C={p04:.2f}  Paraphrase={p09:.2f}"
        )
