"""Deduplicated RRF fusion, coverage-aware evidence packing, and length-bias calibration.

Implements Study 1 controls:
- DR-12: Equal deduplicated candidate pool depth (refill rule) + coverage-aware
  packet optimization vs. top-k, round-robin, and MMR under fixed token budget B.
- DR-13: Directional unmatched-unit aggregation comparing raw max, worst-decile
  mean, proportion above threshold, and length-calibrated scoring.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np

from src.features.retrieval_units import RetrievalUnit
from src.retrieval.tokenization import estimate_tokens, repaired_tokens


PackingStrategy = Literal["top_k", "mmr", "round_robin", "coverage"]


@dataclass(frozen=True)
class EvidencePacket:
    """Budget-constrained current-year evidence packet returned for a prior factor."""

    units: tuple[RetrievalUnit, ...]
    scores: tuple[float, ...]
    token_count: int
    token_budget: int
    strategy: PackingStrategy
    redundancy_ratio: float
    prior_unit_coverage_score: float

    def rendered_text(self) -> str:
        blocks = []
        for u in self.units:
            header = f"[{u.item} | Factor #{u.factor_order} | {u.factor_heading}]"
            blocks.append(f"{header}\n{u.raw_text}")
        return "\n\n".join(blocks)

    @property
    def unit_ids(self) -> tuple[str, ...]:
        return tuple(u.unit_id for u in self.units)


def rrf_fuse_equal_pool(
    rankings: Sequence[Sequence[tuple[int, float]]],
    *,
    pool_size: int = 40,
    c: float = 30.0,
    weights: Sequence[float] | None = None,
) -> list[tuple[int, float]]:
    """Fuse ranked lists with Reciprocal Rank Fusion at exact deduplicated pool depth (DR-12).

    Each input ranking is a list of ``(doc_idx, score)`` ordered best-first.
    For fair matched-budget comparison (e.g., BM25 top-40 vs dense top-40 vs
    hybrid 20+20 refilled to 40 unique passages), this selects per-list quotas
    and refills from remaining ranks until exactly ``pool_size`` unique indices
    are collected (or candidates are exhausted), then ranks by RRF score.
    """
    if not rankings:
        return []
    m = len(rankings)
    w = list(weights) if weights is not None else [1.0] * m
    if len(w) != m:
        raise ValueError("weights length must match rankings length")

    # Balanced round-robin admission up to exact deduplicated `pool_size`
    selected_set: set[int] = set()
    cursors = [0] * m
    while len(selected_set) < pool_size:
        progressed = False
        for r_idx, ranking in enumerate(rankings):
            while cursors[r_idx] < len(ranking) and ranking[cursors[r_idx]][0] in selected_set:
                cursors[r_idx] += 1
            if cursors[r_idx] < len(ranking):
                selected_set.add(ranking[cursors[r_idx]][0])
                cursors[r_idx] += 1
                progressed = True
                if len(selected_set) >= pool_size:
                    break
        if not progressed:
            break

    # Compute exact RRF score over the deduplicated pool
    rank_maps: list[dict[int, int]] = []
    for ranking in rankings:
        rmap: dict[int, int] = {}
        for rank_pos, (doc_idx, _) in enumerate(ranking, start=1):
            if doc_idx not in rmap:
                rmap[doc_idx] = rank_pos
        rank_maps.append(rmap)

    fallback_rank = max((len(r) for r in rankings), default=pool_size) + 50
    fused: list[tuple[int, float]] = []
    for doc_idx in selected_set:
        score = 0.0
        for r_idx in range(m):
            rank_pos = rank_maps[r_idx].get(doc_idx, fallback_rank)
            score += w[r_idx] / (c + rank_pos)
        fused.append((doc_idx, score))

    fused.sort(key=lambda item: (-item[1], item[0]))
    return fused[:pool_size]


def pack_evidence(
    *,
    candidates: Sequence[RetrievalUnit],
    factor_scores: np.ndarray,
    prior_to_cand_scores: np.ndarray | None = None,
    token_budget: int = 2048,
    strategy: PackingStrategy = "coverage",
    mmr_lambda: float = 0.7,
    redundancy_penalty: float = 0.25,
    prior_weights: np.ndarray | None = None,
) -> EvidencePacket:
    """Assemble a current-year evidence packet within exact ``token_budget`` (DR-12).

    Args:
        candidates: Eligible current-year RetrievalUnit pool.
        factor_scores: 1-D array ``(N_cand,)`` of factor-level relevance scores.
        prior_to_cand_scores: Optional 2-D matrix ``(N_prior_units, N_cand)``
            scoring each prior sentence/unit against every candidate unit.
            Required for ``round_robin`` and ``coverage``; if omitted, falls
            back to ``factor_scores[None, :]``.
        token_budget: Hard token limit ``B`` (e.g., 512, 1024, 2048, 4096).
        strategy: One of ``top_k``, ``mmr``, ``round_robin``, ``coverage``.
    """
    n_cand = len(candidates)
    if n_cand == 0 or token_budget <= 0:
        return EvidencePacket((), (), 0, token_budget, strategy, 0.0, 0.0)

    f_scores = np.asarray(factor_scores, dtype=np.float64).reshape(-1)
    if len(f_scores) != n_cand:
        raise ValueError("factor_scores length must equal candidates length")

    mat = (
        np.asarray(prior_to_cand_scores, dtype=np.float64)
        if prior_to_cand_scores is not None and prior_to_cand_scores.size > 0
        else f_scores[None, :]
    )
    # Normalize per-prior-unit row to [0, 1] for stable coverage optimization.
    row_max = np.maximum(mat.max(axis=1, keepdims=True), 1e-9)
    row_min = np.minimum(mat.min(axis=1, keepdims=True), 0.0)
    norm_mat = np.clip((mat - row_min) / np.maximum(row_max - row_min, 1e-9), 0.0, 1.0)
    n_prior = norm_mat.shape[0]
    p_weights = (
        np.asarray(prior_weights, dtype=np.float64)
        if prior_weights is not None
        else np.ones(n_prior, dtype=np.float64)
    )

    cand_tokens = [max(1, estimate_tokens(u.raw_text)) for u in candidates]
    cand_token_sets = [set(repaired_tokens(u.indexed_text)) for u in candidates]

    def _jaccard_idx(i: int, j: int) -> float:
        a, b = cand_token_sets[i], cand_token_sets[j]
        if not a or not b:
            return 0.0
        return len(a & b) / len(a | b)

    selected_indices: list[int] = []
    selected_scores: list[float] = []
    used_tokens = 0
    selected_set: set[int] = set()

    if strategy == "top_k":
        order = np.argsort(-f_scores, kind="mergesort")
        for idx in order:
            i = int(idx)
            cost = cand_tokens[i]
            if used_tokens + cost <= token_budget:
                selected_indices.append(i)
                selected_scores.append(float(f_scores[i]))
                selected_set.add(i)
                used_tokens += cost

    elif strategy == "round_robin":
        # Interleave best candidates per prior unit so no single dominant theme starves splits.
        per_prior_orders = [np.argsort(-mat[p], kind="mergesort") for p in range(n_prior)]
        ptrs = [0] * n_prior
        while True:
            added_any = False
            for p in range(n_prior):
                order = per_prior_orders[p]
                while ptrs[p] < n_cand:
                    i = int(order[ptrs[p]])
                    ptrs[p] += 1
                    if i in selected_set:
                        continue
                    cost = cand_tokens[i]
                    if used_tokens + cost <= token_budget:
                        selected_indices.append(i)
                        selected_scores.append(float(mat[p, i]))
                        selected_set.add(i)
                        used_tokens += cost
                        added_any = True
                        break
            if not added_any:
                break

    elif strategy == "mmr":
        # Normalize factor scores to [0, 1]
        f_min, f_max = float(f_scores.min()), float(f_scores.max())
        f_norm = (f_scores - f_min) / max(f_max - f_min, 1e-9)
        # Restrict inner loop to top-80 candidates for speed on large filings
        shortlist = [int(i) for i in np.argsort(-f_scores, kind="mergesort")[: min(n_cand, 80)]]
        while True:
            best_i = -1
            best_val = -1e18
            for i in shortlist:
                if i in selected_set or used_tokens + cand_tokens[i] > token_budget:
                    continue
                max_sim = max((_jaccard_idx(i, s) for s in selected_indices), default=0.0)
                val = mmr_lambda * float(f_norm[i]) - (1.0 - mmr_lambda) * max_sim
                if val > best_val:
                    best_val = val
                    best_i = i
            if best_i == -1:
                break
            selected_indices.append(best_i)
            selected_scores.append(float(f_scores[best_i]))
            selected_set.add(best_i)
            used_tokens += cand_tokens[best_i]

    elif strategy == "coverage":
        # Submodular greedy optimization of:
        #   sum_i w_i * max_{d in S} r(p_i, d) - lambda * redundancy(S)
        # Scale redundancy penalty relative to per-unit marginal gain (1 / n_prior) so
        # topical overlap never outweighs genuine marginal coverage on multi-sentence factors.
        shortlist_set: set[int] = set(int(i) for i in np.argsort(-f_scores, kind="mergesort")[: min(n_cand, 50)])
        for p in range(n_prior):
            top_p = np.argsort(-norm_mat[p], kind="mergesort")[: min(n_cand, 5)]
            shortlist_set.update(int(i) for i in top_p)
        shortlist = sorted(shortlist_set)

        f_min, f_max = float(f_scores.min()), float(f_scores.max())
        f_norm = (f_scores - f_min) / max(f_max - f_min, 1e-9)
        scaled_red = (redundancy_penalty / max(float(n_prior), 1.0)) * 0.5

        current_cov = np.zeros(n_prior, dtype=np.float64)
        total_weight = float(np.sum(p_weights)) or 1.0
        while True:
            best_i = -1
            best_gain = -1e18
            for i in shortlist:
                if i in selected_set or used_tokens + cand_tokens[i] > token_budget:
                    continue
                new_cov = np.maximum(current_cov, norm_mat[:, i])
                cov_gain = float(np.sum(p_weights * (new_cov - current_cov))) / total_weight
                max_red = max((_jaccard_idx(i, s) for s in selected_indices), default=0.0)
                # Combine coverage gain with factor-level relevance tie-breaker & gentle cost scaling
                size_factor = (max(cand_tokens[i], 24) / 64.0) ** 0.25
                gain = (cov_gain + 0.15 * float(f_norm[i]) - scaled_red * max_red) / size_factor
                if gain > best_gain:
                    best_gain = gain
                    best_i = i
            if best_i == -1:
                break
            current_cov = np.maximum(current_cov, norm_mat[:, best_i])
            selected_indices.append(best_i)
            selected_scores.append(float(f_scores[best_i]))
            selected_set.add(best_i)
            used_tokens += cand_tokens[best_i]
    else:
        raise ValueError(f"Unknown packing strategy: {strategy!r}")

    # Compute packet redundancy % (mean pairwise max Jaccard similarity among selected units)
    if len(selected_indices) <= 1:
        redundancy = 0.0
    else:
        max_overlaps = [
            max(_jaccard_idx(a, b) for j, b in enumerate(selected_indices) if j != idx)
            for idx, a in enumerate(selected_indices)
        ]
        redundancy = float(np.mean(max_overlaps))

    # Compute achieved normalized prior-unit coverage score
    if selected_indices:
        achieved_cov = float(
            np.sum(p_weights * norm_mat[:, selected_indices].max(axis=1)) / max(float(np.sum(p_weights)), 1e-9)
        )
    else:
        achieved_cov = 0.0

    return EvidencePacket(
        units=tuple(candidates[i] for i in selected_indices),
        scores=tuple(selected_scores),
        token_count=used_tokens,
        token_budget=token_budget,
        strategy=strategy,
        redundancy_ratio=round(redundancy, 4),
        prior_unit_coverage_score=round(achieved_cov, 4),
    )


def aggregate_unmatched_scores(
    unit_unmatched: Sequence[float],
    *,
    tau: float = 0.45,
    length_slope: float = 0.0,
) -> dict[str, float]:
    """Compare raw-max vs length-robust factor-level unmatched aggregations (DR-13)."""
    arr = np.asarray(unit_unmatched, dtype=np.float64)
    if arr.size == 0:
        return {
            "raw_max": 0.0,
            "worst_decile_mean": 0.0,
            "prop_above_tau": 0.0,
            "length_calibrated": 0.0,
            "n_units": 0.0,
        }
    n = arr.size
    sorted_desc = np.sort(arr)[::-1]
    k_dec = max(1, int(math.ceil(0.10 * n)))
    raw_max = float(sorted_desc[0])
    worst_dec = float(sorted_desc[:k_dec].mean())
    prop_tau = float(np.mean(arr >= tau))
    length_cal = float(raw_max - length_slope * math.log1p(n))
    return {
        "raw_max": raw_max,
        "worst_decile_mean": worst_dec,
        "prop_above_tau": prop_tau,
        "length_calibrated": length_cal,
        "n_units": float(n),
    }


def fit_length_calibration_slope(
    confirmed_none_factors: Sequence[Sequence[float]],
) -> float:
    """Fit ordinary least squares slope of raw_max against log(1 + n_units) on train-only none factors."""
    xs: list[float] = []
    ys: list[float] = []
    for scores in confirmed_none_factors:
        if not scores:
            continue
        xs.append(math.log1p(len(scores)))
        ys.append(float(max(scores)))
    if len(xs) < 2:
        return 0.0
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    var = float(np.var(x))
    if var < 1e-12:
        return 0.0
    cov = float(np.mean((x - x.mean()) * (y - y.mean())))
    return max(0.0, cov / var)
