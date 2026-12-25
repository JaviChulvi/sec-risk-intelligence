"""Stage-1 Evidence Containment, Ranking, Unmatched-Unit & Downstream Verifier Evaluator.

Implements the complete dual-level evaluation protocol pre-registered in
``docs/studies/dense-retrieval/02-experimental-design-and-eval-protocol.md``:
- Primary Stage-1 metric: Factor-level ``EC@B`` (512 / 1,024 / 2,048 / 4,096 tokens)
  with AND/OR gold-span group semantics + Mean Unit Coverage + Oracle Feasibility.
- Ranking diagnostics: ``Recall@k``, ``Hit@k``, ``MRR``, ``nDCG@k``.
- Partial-loss diagnostics: Unmatched-Unit AUROC & AUPRC (pure numpy, zero sklearn).
- Absence safety: False-Support Rate on verified ``total`` losses (never granting 1.0!).
- Uncertainty: Paired bootstrap 95% CI + Leave-One-Company-Out (LOCO) stability.
- End-to-end downstream verifier swap: 3-class Macro-F1, Binary Loss F1, partial F1,
  7-type micro/macro-F1, Move FPR, quote grounding %, and actual token reduction vs A4.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from src.features.information_loss_schema import LOSS_TYPES, split_loss_types
from src.features.retrieval_units import RetrievalUnit
from src.retrieval.packing import EvidencePacket
from src.retrieval.tokenization import estimate_tokens, normalized_text, repaired_tokens


@dataclass(frozen=True)
class GoldSpan:
    """One verified gold current-year evidence span inside Item 1A or Item 1C."""

    item: str  # "1A" or "1C"
    factor_order: int
    text: str
    required_group: str = "g0"  # All distinct groups must be covered (AND); within a group any span suffices (OR)
    char_start: int | None = None
    char_end: int | None = None
    relevance: int = 2  # 2 = direct support, 1 = necessary partial / contextual


@dataclass(frozen=True)
class QueryEvalRecord:
    """Single-query evaluation breakdown for one retrieval arm."""

    query_id: str
    ticker: str
    stratum: str
    is_total_loss: bool
    oracle_feasible: bool
    ec_at_budget: float | None  # None for total-loss items (no surviving gold span)
    unit_coverage: float | None
    hit_at_k: dict[int, float]
    recall_at_k: dict[int, float]
    mrr: float | None
    ndcg_at_10: float | None
    false_support: bool | None  # Evaluated ONLY on verified total losses
    packet_tokens: int
    redundancy_ratio: float
    span_loc_f1: float | None
    covered_groups: tuple[str, ...]
    total_groups: int


def span_covered_by_unit(gold: GoldSpan, unit: RetrievalUnit, *, token_overlap_threshold: float = 0.55) -> bool:
    """Determine whether a retrieved unit contains the gold evidence span."""
    if unit.item != gold.item:
        return False
    # If factor_order is specified (>0 for 1A), require same factor (or Item 1C match)
    if gold.item == "1A" and gold.factor_order > 0 and unit.factor_order != gold.factor_order:
        return False

    # 1. Exact character overlap when both spans share offsets in the same factor
    if (
        gold.char_start is not None
        and gold.char_end is not None
        and gold.char_end > gold.char_start
    ):
        overlap = max(0, min(gold.char_end, unit.char_end) - max(gold.char_start, unit.char_start))
        gold_len = gold.char_end - gold.char_start
        if overlap / max(gold_len, 1) >= 0.45:
            return True

    # 2. Normalized substring containment (handles sentence inside paragraph/factor or vice versa)
    g_norm = normalized_text(gold.text)
    u_norm = normalized_text(unit.raw_text)
    if not g_norm or not u_norm:
        return False
    if g_norm in u_norm:
        return True
    # Short snippet anchor match (e.g. gold span is 2 sentences, retrieved unit is 1 key sentence)
    if len(u_norm) >= 40 and u_norm in g_norm:
        return True

    # 3. Token containment fallback (robust to minor punctuation/footer cleanup)
    g_toks = set(repaired_tokens(gold.text))
    u_toks = set(repaired_tokens(unit.raw_text))
    if not g_toks or not u_toks:
        return False
    recall_g = len(g_toks & u_toks) / len(g_toks)
    recall_u = len(g_toks & u_toks) / len(u_toks)
    return recall_g >= token_overlap_threshold or (len(u_toks) >= 12 and recall_u >= 0.75)


def span_covered_by_packet(gold: GoldSpan, packet_units: Sequence[RetrievalUnit]) -> bool:
    """Check whether a gold span is covered by one unit or across contiguous units in the packet."""
    if any(span_covered_by_unit(gold, u) for u in packet_units):
        return True
    # Multi-sentence gold span split across adjacent retrieved sentences in the same factor
    same_factor = [
        u for u in packet_units
        if u.item == gold.item and (gold.item == "1C" or gold.factor_order <= 0 or u.factor_order == gold.factor_order)
    ]
    if not same_factor:
        return False
    g_toks = set(repaired_tokens(gold.text))
    if not g_toks:
        return False
    u_toks: set[str] = set()
    for u in same_factor:
        u_toks.update(repaired_tokens(u.raw_text))
    return (len(g_toks & u_toks) / len(g_toks)) >= 0.65


def evaluate_query_retrieval(
    *,
    query_id: str,
    ticker: str,
    stratum: str,
    gold_spans: Sequence[GoldSpan],
    is_total_loss: bool,
    candidates: Sequence[RetrievalUnit],
    ranked_indices: Sequence[int],
    ranked_scores: Sequence[float],
    packet: EvidencePacket,
    ks: Sequence[int] = (1, 3, 5, 10, 20, 40),
    false_support_score_threshold: float = 0.65,
) -> QueryEvalRecord:
    """Score one query's ranked list and evidence packet against verified gold spans."""
    if is_total_loss or not gold_spans:
        # Never grant fake 1.0 recall to empty-gold total losses!
        top_score = float(ranked_scores[0]) if ranked_scores else 0.0
        false_sup = top_score >= false_support_score_threshold
        return QueryEvalRecord(
            query_id=query_id,
            ticker=ticker,
            stratum=stratum,
            is_total_loss=True,
            oracle_feasible=True,
            ec_at_budget=None,
            unit_coverage=None,
            hit_at_k={},
            recall_at_k={},
            mrr=None,
            ndcg_at_10=None,
            false_support=false_sup,
            packet_tokens=packet.token_count,
            redundancy_ratio=packet.redundancy_ratio,
            span_loc_f1=None,
            covered_groups=(),
            total_groups=0,
        )

    # Group gold spans into AND groups (within each group, OR spans)
    groups: dict[str, list[GoldSpan]] = {}
    for g in gold_spans:
        groups.setdefault(g.required_group, []).append(g)

    # Minimal gold oracle token cost: cheapest OR span per required group
    min_oracle_tokens = sum(
        min(estimate_tokens(g.text) for g in spans) for spans in groups.values()
    )
    oracle_feasible = min_oracle_tokens <= packet.token_budget

    covered_groups = tuple(
        sorted(
            gid
            for gid, spans in groups.items()
            if any(span_covered_by_packet(g, packet.units) for g in spans)
        )
    )
    n_groups = len(groups)
    unit_cov = len(covered_groups) / n_groups
    ec_b = 1.0 if len(covered_groups) == n_groups else 0.0

    # Ranked list diagnostics (Hit@k, Recall@k over AND groups, MRR, nDCG@10)
    ordered_units = [candidates[i] for i in ranked_indices if 0 <= i < len(candidates)]
    hit_at_k: dict[int, float] = {}
    recall_at_k: dict[int, float] = {}
    for k in ks:
        top_units = ordered_units[:k]
        cov_k = sum(
            1 for spans in groups.values() if any(span_covered_by_packet(g, top_units) for g in spans)
        )
        hit_at_k[k] = 1.0 if cov_k > 0 else 0.0
        recall_at_k[k] = cov_k / n_groups

    # MRR: reciprocal rank of first unit matching any gold span
    mrr = 0.0
    rel_gains: list[int] = []
    for rank_idx, unit in enumerate(ordered_units[: max(ks, default=10)], start=1):
        best_rel = 0
        for g in gold_spans:
            if span_covered_by_unit(g, unit):
                best_rel = max(best_rel, g.relevance)
        if rank_idx <= 10:
            rel_gains.append(best_rel)
        if mrr == 0.0 and best_rel > 0:
            mrr = 1.0 / rank_idx

    # nDCG@10
    dcg = sum(((2**rel - 1) / math.log2(i + 2)) for i, rel in enumerate(rel_gains[:10]))
    ideal_rels = sorted([max(g.relevance for g in spans) for spans in groups.values()], reverse=True)[:10]
    idcg = sum(((2**rel - 1) / math.log2(i + 2)) for i, rel in enumerate(ideal_rels))
    ndcg_10 = dcg / idcg if idcg > 0 else 0.0

    # Span Localization F1: token F1 between packet text and concatenated gold spans
    gold_toks: set[str] = set()
    for g in gold_spans:
        gold_toks.update(repaired_tokens(g.text))
    pkt_toks: set[str] = set()
    for u in packet.units:
        pkt_toks.update(repaired_tokens(u.raw_text))
    if gold_toks and pkt_toks:
        inter = len(gold_toks & pkt_toks)
        prec = inter / len(pkt_toks)
        rec = inter / len(gold_toks)
        loc_f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    else:
        loc_f1 = 0.0

    return QueryEvalRecord(
        query_id=query_id,
        ticker=ticker,
        stratum=stratum,
        is_total_loss=False,
        oracle_feasible=oracle_feasible,
        ec_at_budget=ec_b,
        unit_coverage=unit_cov,
        hit_at_k=hit_at_k,
        recall_at_k=recall_at_k,
        mrr=mrr,
        ndcg_at_10=ndcg_10,
        false_support=None,
        packet_tokens=packet.token_count,
        redundancy_ratio=packet.redundancy_ratio,
        span_loc_f1=loc_f1,
        covered_groups=covered_groups,
        total_groups=n_groups,
    )


def summarize_retrieval_records(records: Sequence[QueryEvalRecord]) -> dict[str, Any]:
    """Aggregate Stage-1 metrics across a dataset, separating oracle-feasible & total-loss items."""
    non_total = [r for r in records if not r.is_total_loss and r.ec_at_budget is not None]
    feasible = [r for r in non_total if r.oracle_feasible]
    totals = [r for r in records if r.is_total_loss]

    def _mean(vals: Sequence[float]) -> float:
        return float(np.mean(vals)) if vals else 0.0

    summary: dict[str, Any] = {
        "n_queries": len(records),
        "n_surviving_queries": len(non_total),
        "n_oracle_feasible": len(feasible),
        "oracle_feasibility": round(len(feasible) / len(non_total), 4) if non_total else 0.0,
        "n_total_losses": len(totals),
        "ec_at_budget": round(_mean([r.ec_at_budget for r in feasible if r.ec_at_budget is not None]), 4),
        "ec_all_surviving": round(_mean([r.ec_at_budget for r in non_total if r.ec_at_budget is not None]), 4),
        "mean_unit_coverage": round(_mean([r.unit_coverage for r in non_total if r.unit_coverage is not None]), 4),
        "mrr": round(_mean([r.mrr for r in non_total if r.mrr is not None]), 4),
        "ndcg_at_10": round(_mean([r.ndcg_at_10 for r in non_total if r.ndcg_at_10 is not None]), 4),
        "span_loc_f1": round(_mean([r.span_loc_f1 for r in non_total if r.span_loc_f1 is not None]), 4),
        "mean_packet_tokens": round(_mean([float(r.packet_tokens) for r in records]), 1),
        "mean_redundancy": round(_mean([r.redundancy_ratio for r in records]), 4),
        "false_support_rate": (
            round(_mean([1.0 if r.false_support else 0.0 for r in totals]), 4) if totals else None
        ),
    }
    for k in (1, 3, 5, 10, 20, 40):
        vals_r = [r.recall_at_k[k] for r in non_total if k in r.recall_at_k]
        vals_h = [r.hit_at_k[k] for r in non_total if k in r.hit_at_k]
        if vals_r:
            summary[f"recall@{k}"] = round(_mean(vals_r), 4)
            summary[f"hit@{k}"] = round(_mean(vals_h), 4)

    # Leave-One-Company-Out (LOCO) stability on EC@B
    tickers = sorted({r.ticker for r in feasible})
    if len(tickers) >= 2:
        loco = {}
        for hold in tickers:
            sub = [r.ec_at_budget for r in feasible if r.ticker != hold and r.ec_at_budget is not None]
            loco[f"without_{hold}"] = round(_mean(sub), 4)
        vals = list(loco.values())
        summary["loco_ec"] = loco
        summary["loco_ec_min"] = min(vals)
        summary["loco_ec_max"] = max(vals)

    return summary


def paired_bootstrap_diff(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    n_resamples: int = 2000,
    seed: int = 43337,
) -> dict[str, float]:
    """Paired bootstrap 95% CI for mean(scores_a - scores_b)."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.size != b.size or a.size == 0:
        return {"diff": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    diffs = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, a.size, size=(n_resamples, a.size))
    boot_means = diffs[idx].mean(axis=1)
    return {
        "diff": round(float(diffs.mean()), 4),
        "ci_low": round(float(np.quantile(boot_means, 0.025)), 4),
        "ci_high": round(float(np.quantile(boot_means, 0.975)), 4),
    }


def compute_auroc_auprc(y_true: Sequence[int], y_score: Sequence[float]) -> tuple[float, float]:
    """Exact AUROC and AUPRC in pure numpy (no scikit-learn dependency)."""
    yt = np.asarray(y_true, dtype=np.int32)
    ys = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.0, 0.0

    # Sort descending by score; handle ties conservatively by averaging ranks
    order = np.argsort(-ys, kind="mergesort")
    yt_sorted = yt[order]
    ys_sorted = ys[order]

    # Exact average-precision / AUPRC
    tp_cum = np.cumsum(yt_sorted == 1)
    fp_cum = np.cumsum(yt_sorted == 0)
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1)
    recall = tp_cum / n_pos

    # Only evaluate at score change boundaries for exact tie handling
    distinct = np.r_[np.where(np.diff(ys_sorted) != 0)[0], len(ys_sorted) - 1]
    tp_d = tp_cum[distinct]
    fp_d = fp_cum[distinct]
    tpr = np.r_[0.0, tp_d / n_pos]
    fpr = np.r_[0.0, fp_d / n_neg]
    auroc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))

    # Step-function Average Precision (standard AUPRC)
    prec_d = tp_d / np.maximum(tp_d + fp_d, 1)
    rec_d = tp_d / n_pos
    rec_prev = np.r_[0.0, rec_d[:-1]]
    auprc = float(np.sum((rec_d - rec_prev) * prec_d))
    return round(auroc, 4), round(auprc, 4)


def evaluate_verifier_predictions(
    gold_rows: Sequence[dict[str, Any]],
    pred_rows: Sequence[dict[str, Any]],
    *,
    full_context_tokens: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Compute downstream end-to-end verifier metrics (02-experimental-design §3.2)."""
    if len(gold_rows) != len(pred_rows):
        raise ValueError("gold_rows and pred_rows must have equal length")

    labels = ("none", "partial", "total")
    f1s: dict[str, float] = {}
    for lbl in labels:
        tp = sum(1 for g, p in zip(gold_rows, pred_rows) if g["loss_label"] == lbl and p["loss_label"] == lbl)
        fp = sum(1 for g, p in zip(gold_rows, pred_rows) if g["loss_label"] != lbl and p["loss_label"] == lbl)
        fn = sum(1 for g, p in zip(gold_rows, pred_rows) if g["loss_label"] == lbl and p["loss_label"] != lbl)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1s[lbl] = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0

    macro_f1 = float(np.mean(list(f1s.values())))
    accuracy = float(np.mean([1.0 if g["loss_label"] == p["loss_label"] else 0.0 for g, p in zip(gold_rows, pred_rows)]))

    # Binary loss (partial|total vs none)
    b_tp = sum(1 for g, p in zip(gold_rows, pred_rows) if g["loss_label"] != "none" and p["loss_label"] != "none")
    b_fp = sum(1 for g, p in zip(gold_rows, pred_rows) if g["loss_label"] == "none" and p["loss_label"] != "none")
    b_fn = sum(1 for g, p in zip(gold_rows, pred_rows) if g["loss_label"] != "none" and p["loss_label"] == "none")
    b_prec = b_tp / (b_tp + b_fp) if (b_tp + b_fp) else 0.0
    b_rec = b_tp / (b_tp + b_fn) if (b_tp + b_fn) else 0.0
    b_f1 = (2 * b_prec * b_rec / (b_prec + b_rec)) if (b_prec + b_rec) else 0.0

    # Partial recall & F1
    p_tp = sum(1 for g, p in zip(gold_rows, pred_rows) if g["loss_label"] == "partial" and p["loss_label"] == "partial")
    p_fn = sum(1 for g, p in zip(gold_rows, pred_rows) if g["loss_label"] == "partial" and p["loss_label"] != "partial")
    partial_recall = p_tp / (p_tp + p_fn) if (p_tp + p_fn) else 0.0

    # False-total rate on surviving factors (critical DR-02 symptom!)
    surv_pairs = [(g, p) for g, p in zip(gold_rows, pred_rows) if g["loss_label"] != "total"]
    false_total_rate = (
        sum(1 for _, p in surv_pairs if p["loss_label"] == "total") / len(surv_pairs)
        if surv_pairs
        else 0.0
    )

    # Move FPR on relocated / split / merged_intact / regulatory_restructure / prior_only surviving
    move_reasons = {"relocated", "split", "merged_intact", "regulatory_restructure"}
    move_pairs = [
        (g, p)
        for g, p in zip(gold_rows, pred_rows)
        if g.get("not_loss_reason") in move_reasons
    ]
    move_fpr = (
        sum(1 for _, p in move_pairs if p["loss_label"] != "none") / len(move_pairs)
        if move_pairs
        else None
    )

    # Prior-only surviving false-total rate (the 5/7 dev-v0 failure mode)
    po_surv = [
        (g, p)
        for g, p in zip(gold_rows, pred_rows)
        if g.get("comparison_scope") == "prior_only" and g["loss_label"] != "total"
    ]
    po_surv_false_total = (
        sum(1 for _, p in po_surv if p["loss_label"] == "total") / len(po_surv)
        if po_surv
        else None
    )

    # 7-type micro/macro-F1
    t_tp_sum = t_fp_sum = t_fn_sum = 0
    per_type_f1 = []
    for lt in sorted(LOSS_TYPES):
        tp = fp = fn = 0
        for g, p in zip(gold_rows, pred_rows):
            gt = set(split_loss_types(g.get("loss_types", ""))) if isinstance(g.get("loss_types"), str) else set(g.get("loss_types") or [])
            pt = set(split_loss_types(p.get("loss_types", ""))) if isinstance(p.get("loss_types"), str) else set(p.get("loss_types") or [])
            if lt in gt and lt in pt:
                tp += 1
            elif lt not in gt and lt in pt:
                fp += 1
            elif lt in gt and lt not in pt:
                fn += 1
        t_tp_sum += tp
        t_fp_sum += fp
        t_fn_sum += fn
        if tp + fp + fn > 0:
            pr = tp / (tp + fp) if (tp + fp) else 0.0
            rc = tp / (tp + fn) if (tp + fn) else 0.0
            per_type_f1.append((2 * pr * rc / (pr + rc)) if (pr + rc) else 0.0)
    lt_micro_f1 = (2 * t_tp_sum / (2 * t_tp_sum + t_fp_sum + t_fn_sum)) if (2 * t_tp_sum + t_fp_sum + t_fn_sum) else 0.0
    lt_macro_f1 = float(np.mean(per_type_f1)) if per_type_f1 else 0.0

    # Quote grounding & token reduction
    grounded = [bool(p.get("quote_grounded", False)) for p in pred_rows if "quote_grounded" in p]
    input_toks = [int(p.get("input_tokens", 0)) for p in pred_rows]
    tok_red = None
    if full_context_tokens and sum(full_context_tokens) > 0:
        tok_red = round(1.0 - (sum(input_toks) / sum(full_context_tokens)), 4)

    return {
        "n": len(gold_rows),
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "f1_none": round(f1s["none"], 4),
        "f1_partial": round(f1s["partial"], 4),
        "f1_total": round(f1s["total"], 4),
        "binary_loss_precision": round(b_prec, 4),
        "binary_loss_recall": round(b_rec, 4),
        "binary_loss_f1": round(b_f1, 4),
        "partial_recall": round(partial_recall, 4),
        "false_total_rate": round(false_total_rate, 4),
        "prior_only_surviving_false_total_rate": round(po_surv_false_total, 4) if po_surv_false_total is not None else None,
        "move_fpr": round(move_fpr, 4) if move_fpr is not None else None,
        "loss_types_micro_f1": round(lt_micro_f1, 4),
        "loss_types_macro_f1": round(lt_macro_f1, 4),
        "quote_grounding_rate": round(float(np.mean(grounded)), 4) if grounded else None,
        "mean_input_tokens": round(float(np.mean(input_toks)), 1) if input_toks else 0.0,
        "token_reduction_vs_a4": tok_red,
    }
