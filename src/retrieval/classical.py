"""Phase 1 classical retrieval arms (A0-A5 and B1-B5) on pure CPU + numpy.

All arms operate strictly within a single company's year-t eligible scope
(Item 1A + eligible Item 1C when report_date >= 2023-12-15), preserving
immutability of ``src/features/annual_risk_transition.py`` (DR-03).
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Callable, Sequence

import numpy as np

from src.features.annual_risk_transition import AnnualRiskSnapshot, AnnualRiskTransitionBuilder
from src.features.retrieval_units import FilingRetrievalUnits, RetrievalUnit
from src.retrieval.packing import EvidencePacket, PackingStrategy, pack_evidence, rrf_fuse_equal_pool
from src.retrieval.tokenization import (
    char_ngrams,
    cosine_from_counters,
    extract_entity_figure_features,
    incumbent_tokens,
    normalized_text,
    repaired_tokens,
    word_ngrams,
)


@dataclass(frozen=True)
class ExactBypassMatch:
    """Result of checking whether a prior sentence/unit has a safe verbatim match."""

    prior_index: int
    matched: bool
    current_index: int | None
    reason: str


@dataclass(frozen=True)
class RetrievalResult:
    """Standardized output of any Stage-1 retriever for one prior factor."""

    arm_id: str
    granularity: str
    ranked_indices: tuple[int, ...]
    ranked_scores: tuple[float, ...]
    packet: EvidencePacket
    prior_unit_max_scores: tuple[float, ...]
    bypassed_count: int
    total_prior_units: int
    bypass_matches: tuple[ExactBypassMatch, ...] = ()


# ---------------------------------------------------------------------------
# A5: Conservative scope-aware exact sentence/clause alignment (DR-11)
# ---------------------------------------------------------------------------

def run_exact_bypass(
    prior_units: Sequence[RetrievalUnit],
    current_units: Sequence[RetrievalUnit],
    *,
    scope_check: bool = True,
    max_boilerplate_occurrences: int = 2,
    min_words_for_bypass: int = 6,
) -> list[ExactBypassMatch]:
    """Conservatively align verbatim copied units while enforcing DR-11 scope guardrails.

    When ``scope_check=True``, NEVER auto-bypasses when:
    1. Unit is shorter than ``min_words_for_bypass`` (too generic/boilerplate).
    2. Normalized sentence occurs more than ``max_boilerplate_occurrences`` times
       in the current filing (ambiguous boilerplate).
    3. Unit is a bullet item whose introductory ``context_stem`` changed.
    4. Parent factor heading shifted materially AND neighbor context doesn't confirm.
    5. Adjacent sentence introduces contradictory negation/polarity or realized-tense
       shifted between prior and current context.
    """
    cur_norm_map: dict[str, list[int]] = {}
    for idx, cu in enumerate(current_units):
        key = normalized_text(cu.indexed_text)
        if key:
            cur_norm_map.setdefault(key, []).append(idx)

    results: list[ExactBypassMatch] = []
    for p_idx, pu in enumerate(prior_units):
        p_key = normalized_text(pu.indexed_text)
        cand_idxs = cur_norm_map.get(p_key, [])
        if not cand_idxs:
            results.append(ExactBypassMatch(p_idx, False, None, "no_exact_match"))
            continue

        if not scope_check:
            results.append(ExactBypassMatch(p_idx, True, cand_idxs[0], "unsafe_naive_exact"))
            continue

        # Guardrail 1: too short / boilerplate
        if len(p_key.split()) < min_words_for_bypass:
            results.append(ExactBypassMatch(p_idx, False, None, "too_short_boilerplate"))
            continue

        # Guardrail 2: ambiguous repeated boilerplate across filing
        if len(cand_idxs) > max_boilerplate_occurrences:
            results.append(ExactBypassMatch(p_idx, False, None, "ambiguous_repeated_boilerplate"))
            continue

        # Evaluate each exact match candidate against scope guardrails
        best_match: int | None = None
        fail_reason = "scope_mismatch"
        p_stem_norm = normalized_text(pu.context_stem)
        p_head_norm = normalized_text(pu.factor_heading)
        p_neighbors = normalized_text(f"{pu.prev_sentence} {pu.next_sentence}")
        p_neg = _has_negation_shift_tokens(f"{pu.prev_sentence} {pu.context_stem} {pu.next_sentence}")

        for c_idx in cand_idxs:
            cu = current_units[c_idx]
            # Guardrail 3 (DR-11): bullet introductory stem MUST match cleanly
            if pu.is_bullet or p_stem_norm:
                c_stem_norm = normalized_text(cu.context_stem)
                if not c_stem_norm:
                    fail_reason = "bullet_stem_missing"
                    continue
                stem_sim = SequenceMatcher(None, p_stem_norm, c_stem_norm).ratio()
                if stem_sim < 0.90:
                    fail_reason = "bullet_stem_changed"
                    continue
                if _has_negation_shift_tokens(pu.context_stem) != _has_negation_shift_tokens(cu.context_stem):
                    fail_reason = "bullet_stem_polarity_changed"
                    continue

            # Guardrail 4: heading scope vs neighbor confirmation
            c_head_norm = normalized_text(cu.factor_heading)
            head_sim = SequenceMatcher(None, p_head_norm, c_head_norm).ratio() if (p_head_norm and c_head_norm) else 0.0
            c_neighbors = normalized_text(f"{cu.prev_sentence} {cu.next_sentence}")
            neigh_sim = (
                SequenceMatcher(None, p_neighbors, c_neighbors).ratio()
                if (p_neighbors and c_neighbors)
                else 0.0
            )
            if head_sim < 0.65 and neigh_sim < 0.60:
                fail_reason = "heading_and_neighbor_scope_changed"
                continue

            # Guardrail 5: adjacent polarity/tense check
            c_neg = _has_negation_shift_tokens(f"{cu.prev_sentence} {cu.context_stem} {cu.next_sentence}")
            if p_neg != c_neg and neigh_sim < 0.85:
                fail_reason = "adjacent_polarity_or_tense_changed"
                continue

            best_match = c_idx
            break

        if best_match is not None:
            results.append(ExactBypassMatch(p_idx, True, best_match, "safe_scope_verified_exact"))
        else:
            results.append(ExactBypassMatch(p_idx, False, None, fail_reason))

    return results


def _has_negation_shift_tokens(text: str) -> tuple[bool, bool]:
    low = text.casefold()
    has_neg = any(w in low.split() for w in ("not", "no", "never", "neither", "nor", "excluding", "except", "non-u.s.", "outside"))
    has_realized = ("have experienced" in low) or ("has experienced" in low) or ("have suffered" in low)
    return has_neg, has_realized


# ---------------------------------------------------------------------------
# Vectorized BM25 / BM25+ (B2 / A2) — strictly 0 contribution for absent terms
# ---------------------------------------------------------------------------

class BM25Index:
    """Fast vectorized filing-local BM25 / BM25+ scorer (pure numpy).

    Verified BM25+ semantics: the ``+ delta`` lower-bound term applies ONLY to
    query terms with ``tf > 0`` in document ``d``. Absent query terms strictly
    contribute ``0.0`` (never inflating scores of unrelated documents).
    """

    def __init__(
        self,
        documents: Sequence[str],
        *,
        tokenizer: Callable[[str], Sequence[str]] = repaired_tokens,
        k1: float = 1.2,
        b: float = 0.75,
        delta: float = 0.0,
        external_idf: dict[str, float] | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.k1 = k1
        self.b = b
        self.delta = delta
        self.n_docs = len(documents)

        doc_counters: list[Counter[str]] = []
        lengths = np.zeros(self.n_docs, dtype=np.float64)
        df: Counter[str] = Counter()

        for i, doc in enumerate(documents):
            toks = tokenizer(doc)
            lengths[i] = len(toks)
            counts = Counter(toks)
            doc_counters.append(counts)
            for term in counts:
                df[term] += 1

        self.avgdl = float(lengths.mean()) if self.n_docs > 0 and lengths.sum() > 0 else 1.0
        self.lengths = lengths
        self.vocab: dict[str, int] = {term: idx for idx, term in enumerate(df)}
        self.idf = np.zeros(len(self.vocab), dtype=np.float64)
        for term, idx in self.vocab.items():
            if external_idf is not None and term in external_idf:
                self.idf[idx] = external_idf[term]
            else:
                # Lucene / Robertson-Sparck Jones non-negative IDF
                self.idf[idx] = math.log(1.0 + (self.n_docs - df[term] + 0.5) / (df[term] + 0.5))

        # Precompute weighted TF matrix (n_docs x n_vocab) — tiny at filing-local scale (~400 x 3000)
        self.term_weights = np.zeros((self.n_docs, len(self.vocab)), dtype=np.float32)
        for i, counts in enumerate(doc_counters):
            dl_norm = 1.0 - self.b + self.b * (lengths[i] / self.avgdl)
            for term, tf in counts.items():
                if tf <= 0:
                    continue
                j = self.vocab[term]
                bm25_tf = (tf * (self.k1 + 1.0)) / (tf + self.k1 * dl_norm)
                # BM25+ adds delta ONLY when tf > 0!
                self.term_weights[i, j] = float(self.idf[j] * (bm25_tf + self.delta))

    def score(self, query: str) -> np.ndarray:
        if self.n_docs == 0 or not self.vocab:
            return np.zeros(self.n_docs, dtype=np.float64)
        q_counts = Counter(self.tokenizer(query))
        if not q_counts:
            return np.zeros(self.n_docs, dtype=np.float64)
        q_vec = np.zeros(len(self.vocab), dtype=np.float32)
        for term, qtf in q_counts.items():
            j = self.vocab.get(term)
            if j is not None:
                # Sublinear query term weighting avoids boilerplate dominance
                q_vec[j] = 1.0 + math.log(qtf)
        scores = self.term_weights @ q_vec
        return scores.astype(np.float64)

    def score_batch(self, queries: Sequence[str]) -> np.ndarray:
        if not queries or self.n_docs == 0:
            return np.zeros((len(queries), self.n_docs), dtype=np.float64)
        q_mat = np.zeros((len(queries), len(self.vocab)), dtype=np.float32)
        for r, q in enumerate(queries):
            for term, qtf in Counter(self.tokenizer(q)).items():
                j = self.vocab.get(term)
                if j is not None:
                    q_mat[r, j] = 1.0 + math.log(qtf)
        return (q_mat @ self.term_weights.T).astype(np.float64)


# ---------------------------------------------------------------------------
# Vectorized TF-IDF Index (A1 naive word, B3 word 1-2g + char 3-5g, B4 entity/figure)
# ---------------------------------------------------------------------------

class TfIdfIndex:
    """Fast filing-local L2-normalized TF-IDF cosine matrix in pure numpy."""

    def __init__(
        self,
        documents: Sequence[str],
        *,
        feature_fn: Callable[[str], Counter[str]],
        external_idf: dict[str, float] | None = None,
    ) -> None:
        self.feature_fn = feature_fn
        self.n_docs = len(documents)
        doc_feats = [feature_fn(doc) for doc in documents]
        df: Counter[str] = Counter()
        for feats in doc_feats:
            for k in feats:
                df[k] += 1

        self.vocab: dict[str, int] = {k: i for i, k in enumerate(df)}
        n_vocab = len(self.vocab)
        self.idf = np.zeros(n_vocab, dtype=np.float32)
        for k, idx in self.vocab.items():
            if external_idf is not None and k in external_idf:
                self.idf[idx] = float(external_idf[k])
            else:
                self.idf[idx] = float(math.log((1.0 + self.n_docs) / (1.0 + df[k])) + 1.0)

        mat = np.zeros((self.n_docs, n_vocab), dtype=np.float32)
        for i, feats in enumerate(doc_feats):
            for k, tf in feats.items():
                j = self.vocab[k]
                mat[i, j] = (1.0 + math.log(tf)) * self.idf[j]
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        self.doc_matrix = mat / norms

    def score_batch(self, queries: Sequence[str]) -> np.ndarray:
        if not queries or self.n_docs == 0 or not self.vocab:
            return np.zeros((len(queries), self.n_docs), dtype=np.float64)
        q_mat = np.zeros((len(queries), len(self.vocab)), dtype=np.float32)
        for r, q in enumerate(queries):
            feats = self.feature_fn(q)
            for k, tf in feats.items():
                j = self.vocab.get(k)
                if j is not None:
                    q_mat[r, j] = (1.0 + math.log(tf)) * self.idf[j]
        norms = np.linalg.norm(q_mat, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        q_mat /= norms
        return (q_mat @ self.doc_matrix.T).astype(np.float64)

    def score(self, query: str) -> np.ndarray:
        return self.score_batch([query])[0]


def naive_word_features(text: str) -> Counter[str]:
    return Counter(incumbent_tokens(text))


def word_char_features(text: str) -> Counter[str]:
    toks = repaired_tokens(text)
    feats: Counter[str] = Counter(f"w:{g}" for g in word_ngrams(toks, max_n=2))
    # Cap char n-grams on very long texts to keep memory compact
    trimmed = text[:6000]
    feats.update(char_ngrams(trimmed, min_n=3, max_n=5))
    return feats


def build_train_idf(
    corpus_texts: Sequence[str],
    *,
    tokenizer: Callable[[str], Sequence[str]] = repaired_tokens,
) -> dict[str, float]:
    """Fit smoothed IDF weights strictly on train-only documents (DR-04)."""
    n_docs = len(corpus_texts)
    df: Counter[str] = Counter()
    for text in corpus_texts:
        for tok in set(tokenizer(text)):
            df[tok] += 1
    return {
        tok: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
        for tok, freq in df.items()
    }


# ---------------------------------------------------------------------------
# High-level Classical Arm Runner (A0, A1, A2, A5, B1, B2, B3, B4, B5)
# ---------------------------------------------------------------------------

def score_b1_repaired_incumbent(
    prior_heading: str,
    prior_body: str,
    current_factors: Sequence[RetrievalUnit],
    *,
    heading_weight: float = 0.10,
) -> np.ndarray:
    """B1: Non-exclusive full Item 1A+1C scoring with repaired tokens and tunable heading_weight."""
    p_head_norm = normalized_text(prior_heading)
    p_body_counts = Counter(repaired_tokens(prior_body, drop_boilerplate=True))
    scores = np.zeros(len(current_factors), dtype=np.float64)
    for i, cf in enumerate(current_factors):
        c_head_norm = normalized_text(cf.factor_heading)
        head_sim = (
            1.0
            if (p_head_norm and p_head_norm == c_head_norm)
            else SequenceMatcher(None, p_head_norm, c_head_norm).ratio()
            if (p_head_norm and c_head_norm)
            else 0.0
        )
        # Strip heading prefix from factor indexed_text so body cosine compares body-to-body cleanly
        c_body_text = cf.indexed_text
        if cf.factor_heading and c_body_text.startswith(cf.factor_heading):
            c_body_text = c_body_text[len(cf.factor_heading):].strip()
        c_body_counts = Counter(repaired_tokens(c_body_text or cf.indexed_text, drop_boilerplate=True))
        body_sim = cosine_from_counters(p_body_counts, c_body_counts)
        scores[i] = heading_weight * head_sim + (1.0 - heading_weight) * body_sim
    return scores


class ClassicalFilingRetriever:
    """Runs all Phase 1 arms (A0, A1, A2, A5, B1, B2, B3, B4, B5) on one filing pair."""

    def __init__(
        self,
        *,
        current_units: FilingRetrievalUnits,
        prior_snapshot: AnnualRiskSnapshot | None = None,
        current_snapshot: AnnualRiskSnapshot | None = None,
        train_idf: dict[str, float] | None = None,
    ) -> None:
        self.current_units = current_units
        self.train_idf = train_idf

        # Precompute A0 frozen incumbent mapping (1A only, greedy 1:1) if snapshots provided
        self._a0_match_by_prior_order: dict[int, tuple[int, float]] = {}
        if prior_snapshot is not None and current_snapshot is not None:
            transition = AnnualRiskTransitionBuilder().build(prior_snapshot, current_snapshot)
            for ch in transition.matched:
                self._a0_match_by_prior_order[ch.prior.order] = (ch.current.order, ch.match_score)

        # Lazily cached indices per granularity
        self._index_cache: dict[tuple[str, str], object] = {}

    def _get_units(self, granularity: str, *, include_1c: bool = True) -> list[RetrievalUnit]:
        units = list(self.current_units.by_granularity(granularity))
        if not include_1c:
            units = [u for u in units if u.item == "1A"]
        return units

    def _doc_texts(self, units: Sequence[RetrievalUnit], granularity: str) -> list[str]:
        if granularity == "sentence_context":
            return [u.contextualized_text(include_heading=True, include_neighbors=True) for u in units]
        return [u.indexed_text for u in units]

    def _get_bm25(
        self,
        granularity: str,
        *,
        include_1c: bool,
        k1: float,
        b: float,
        delta: float,
        use_repaired_tok: bool,
        use_train_idf: bool,
    ) -> BM25Index:
        key = (
            "bm25",
            f"{granularity}|{include_1c}|{k1}|{b}|{delta}|{use_repaired_tok}|{use_train_idf}",
        )
        if key not in self._index_cache:
            units = self._get_units(granularity, include_1c=include_1c)
            docs = self._doc_texts(units, granularity)
            tok_fn = repaired_tokens if use_repaired_tok else incumbent_tokens
            ext_idf = self.train_idf if (use_train_idf and use_repaired_tok) else None
            self._index_cache[key] = BM25Index(
                docs, tokenizer=tok_fn, k1=k1, b=b, delta=delta, external_idf=ext_idf
            )
        return self._index_cache[key]  # type: ignore[return-value]

    def _get_tfidf(self, granularity: str, *, include_1c: bool, mode: str) -> TfIdfIndex:
        key = ("tfidf", f"{granularity}|{include_1c}|{mode}")
        if key not in self._index_cache:
            units = self._get_units(granularity, include_1c=include_1c)
            docs = self._doc_texts(units, granularity)
            fn = {
                "naive": naive_word_features,
                "word_char": word_char_features,
                "entity_figure": extract_entity_figure_features,
            }[mode]
            self._index_cache[key] = TfIdfIndex(docs, feature_fn=fn)
        return self._index_cache[key]  # type: ignore[return-value]

    def retrieve(
        self,
        *,
        arm_id: str,
        prior_factor_order: int,
        prior_heading: str,
        prior_body: str,
        prior_sentences: Sequence[RetrievalUnit],
        granularity: str = "sentence",
        token_budget: int = 2048,
        packing: PackingStrategy = "coverage",
        include_1c: bool = True,
        heading_weight: float = 0.10,
        bm25_k1: float = 1.2,
        bm25_b: float = 0.4,
        bm25_delta: float = 1.0,
        scope_check_bypass: bool = True,
    ) -> RetrievalResult:
        """Execute a named Phase 1 arm and return ranked units + packed evidence."""
        prior_full = f"{prior_heading}\n{prior_body}".strip() if prior_body else prior_heading
        prior_sent_texts = [u.indexed_text for u in prior_sentences] or [prior_full]

        if arm_id == "A0":
            cands = self._get_units("factor", include_1c=False)
            match = self._a0_match_by_prior_order.get(prior_factor_order)
            scores = np.zeros(len(cands), dtype=np.float64)
            if match is not None:
                matched_order, m_score = match
                for idx, cu in enumerate(cands):
                    if cu.factor_order == matched_order:
                        scores[idx] = m_score
                        break
            ranked = tuple(i for i in np.argsort(-scores, kind="mergesort") if scores[i] > 0.0)
            # A0 returns ONLY its single 1:1 matched factor (or empty if prior_only!)
            chosen_units = [cands[i] for i in ranked[:1]]
            chosen_scores = np.array([scores[i] for i in ranked[:1]], dtype=np.float64)
            pkt = pack_evidence(
                candidates=chosen_units,
                factor_scores=chosen_scores,
                token_budget=token_budget,
                strategy="top_k",
            )
            return RetrievalResult(
                arm_id="A0",
                granularity="factor",
                ranked_indices=ranked,
                ranked_scores=tuple(float(scores[i]) for i in ranked),
                packet=pkt,
                prior_unit_max_scores=(float(scores.max()) if scores.size else 0.0,),
                bypassed_count=0,
                total_prior_units=len(prior_sentences),
            )

        if arm_id == "A1":
            cands = self._get_units("factor", include_1c=include_1c)
            idx = self._get_tfidf("factor", include_1c=include_1c, mode="naive")
            f_scores = idx.score(prior_full)
            order = tuple(int(i) for i in np.argsort(-f_scores, kind="mergesort"))
            pkt = pack_evidence(
                candidates=cands,
                factor_scores=f_scores,
                token_budget=token_budget,
                strategy="top_k",
            )
            return RetrievalResult(
                arm_id="A1",
                granularity="factor",
                ranked_indices=order,
                ranked_scores=tuple(float(f_scores[i]) for i in order),
                packet=pkt,
                prior_unit_max_scores=(float(f_scores.max()) if f_scores.size else 0.0,),
                bypassed_count=0,
                total_prior_units=len(prior_sentences),
            )

        if arm_id == "B1":
            cands = self._get_units("factor", include_1c=include_1c)
            f_scores = score_b1_repaired_incumbent(
                prior_heading, prior_body, cands, heading_weight=heading_weight
            )
            order = tuple(int(i) for i in np.argsort(-f_scores, kind="mergesort"))
            pkt = pack_evidence(
                candidates=cands,
                factor_scores=f_scores,
                token_budget=token_budget,
                strategy="top_k",
            )
            return RetrievalResult(
                arm_id="B1",
                granularity="factor",
                ranked_indices=order,
                ranked_scores=tuple(float(f_scores[i]) for i in order),
                packet=pkt,
                prior_unit_max_scores=(float(f_scores.max()) if f_scores.size else 0.0,),
                bypassed_count=0,
                total_prior_units=len(prior_sentences),
            )

        cands = self._get_units(granularity, include_1c=include_1c)
        if not cands:
            return RetrievalResult(
                arm_id=arm_id,
                granularity=granularity,
                ranked_indices=(),
                ranked_scores=(),
                packet=EvidencePacket((), (), 0, token_budget, packing, 0.0, 0.0),
                prior_unit_max_scores=tuple(0.0 for _ in prior_sent_texts),
                bypassed_count=0,
                total_prior_units=len(prior_sent_texts),
            )

        if arm_id == "A5":
            # Exact-only alignment with abstention on residuals
            cur_sents = self._get_units("sentence", include_1c=include_1c)
            bypasses = run_exact_bypass(
                prior_sentences, cur_sents, scope_check=scope_check_bypass
            )
            matched_cur = [b.current_index for b in bypasses if b.matched and b.current_index is not None]
            scores = np.zeros(len(cur_sents), dtype=np.float64)
            p2c = np.zeros((max(1, len(prior_sentences)), len(cur_sents)), dtype=np.float64)
            for b in bypasses:
                if b.matched and b.current_index is not None:
                    scores[b.current_index] += 1.0
                    p2c[b.prior_index, b.current_index] = 1.0
            ranked = tuple(i for i in np.argsort(-scores, kind="mergesort") if scores[i] > 0.0)
            chosen_cands = [cur_sents[i] for i in ranked]
            chosen_scores = np.array([scores[i] for i in ranked], dtype=np.float64)
            pkt = pack_evidence(
                candidates=chosen_cands,
                factor_scores=chosen_scores,
                token_budget=token_budget,
                strategy="top_k",
            )
            return RetrievalResult(
                arm_id="A5",
                granularity="sentence",
                ranked_indices=ranked,
                ranked_scores=tuple(float(scores[i]) for i in ranked),
                packet=pkt,
                prior_unit_max_scores=tuple(1.0 if b.matched else 0.0 for b in bypasses),
                bypassed_count=len(matched_cur),
                total_prior_units=len(prior_sentences),
                bypass_matches=tuple(bypasses),
            )

        if arm_id == "A2":
            # Vanilla untuned BM25 (k1=1.5, b=0.75, delta=0, incumbent tokenization)
            bm25 = self._get_bm25(
                granularity, include_1c=include_1c, k1=1.5, b=0.75, delta=0.0,
                use_repaired_tok=False, use_train_idf=False,
            )
            f_scores = bm25.score(prior_full)
            p2c = bm25.score_batch(prior_sent_texts)
            p_max = _row_max_norm(p2c)
            order = tuple(int(i) for i in np.argsort(-f_scores, kind="mergesort"))
            pkt = pack_evidence(
                candidates=cands,
                factor_scores=f_scores,
                prior_to_cand_scores=p2c,
                token_budget=token_budget,
                strategy=packing,
            )
            return RetrievalResult(
                arm_id="A2",
                granularity=granularity,
                ranked_indices=order,
                ranked_scores=tuple(float(f_scores[i]) for i in order),
                packet=pkt,
                prior_unit_max_scores=p_max,
                bypassed_count=0,
                total_prior_units=len(prior_sent_texts),
            )

        if arm_id == "B2":
            bm25p = self._get_bm25(
                granularity, include_1c=include_1c, k1=bm25_k1, b=bm25_b, delta=bm25_delta,
                use_repaired_tok=True, use_train_idf=self.train_idf is not None,
            )
            f_scores = bm25p.score(prior_full)
            p2c = bm25p.score_batch(prior_sent_texts)
            p_max = _row_max_norm(p2c)
            order = tuple(int(i) for i in np.argsort(-f_scores, kind="mergesort"))
            pkt = pack_evidence(
                candidates=cands,
                factor_scores=f_scores,
                prior_to_cand_scores=p2c,
                token_budget=token_budget,
                strategy=packing,
            )
            return RetrievalResult(
                arm_id="B2",
                granularity=granularity,
                ranked_indices=order,
                ranked_scores=tuple(float(f_scores[i]) for i in order),
                packet=pkt,
                prior_unit_max_scores=p_max,
                bypassed_count=0,
                total_prior_units=len(prior_sent_texts),
            )

        if arm_id == "B3":
            wc = self._get_tfidf(granularity, include_1c=include_1c, mode="word_char")
            f_scores = wc.score(prior_full)
            p2c = wc.score_batch(prior_sent_texts)
            p_max = tuple(float(v) for v in p2c.max(axis=1)) if p2c.size else ()
            order = tuple(int(i) for i in np.argsort(-f_scores, kind="mergesort"))
            pkt = pack_evidence(
                candidates=cands,
                factor_scores=f_scores,
                prior_to_cand_scores=p2c,
                token_budget=token_budget,
                strategy=packing,
            )
            return RetrievalResult(
                arm_id="B3",
                granularity=granularity,
                ranked_indices=order,
                ranked_scores=tuple(float(f_scores[i]) for i in order),
                packet=pkt,
                prior_unit_max_scores=p_max,
                bypassed_count=0,
                total_prior_units=len(prior_sent_texts),
            )

        if arm_id == "B4":
            ef = self._get_tfidf(granularity, include_1c=include_1c, mode="entity_figure")
            f_scores = ef.score(prior_full)
            p2c = ef.score_batch(prior_sent_texts)
            p_max = tuple(float(v) for v in p2c.max(axis=1)) if p2c.size else ()
            order = tuple(int(i) for i in np.argsort(-f_scores, kind="mergesort"))
            pkt = pack_evidence(
                candidates=cands,
                factor_scores=f_scores,
                prior_to_cand_scores=p2c,
                token_budget=token_budget,
                strategy=packing,
            )
            return RetrievalResult(
                arm_id="B4",
                granularity=granularity,
                ranked_indices=order,
                ranked_scores=tuple(float(f_scores[i]) for i in order),
                packet=pkt,
                prior_unit_max_scores=p_max,
                bypassed_count=0,
                total_prior_units=len(prior_sent_texts),
            )

        if arm_id == "B5":
            # Conservative Exact Sentence Diff + Tuned Lexical (B2 + B3 + B4) + Coverage Packing
            bm25p = self._get_bm25(
                granularity, include_1c=include_1c, k1=bm25_k1, b=bm25_b, delta=bm25_delta,
                use_repaired_tok=True, use_train_idf=self.train_idf is not None,
            )
            wc = self._get_tfidf(granularity, include_1c=include_1c, mode="word_char")
            ef = self._get_tfidf(granularity, include_1c=include_1c, mode="entity_figure")

            bypasses: list[ExactBypassMatch] = []
            if granularity in {"sentence", "sentence_context"} and prior_sentences:
                bypasses = run_exact_bypass(
                    prior_sentences, cands, scope_check=scope_check_bypass
                )
            bypassed_map = {
                b.prior_index: b.current_index
                for b in bypasses
                if b.matched and b.current_index is not None
            }

            # Compute per-prior-unit blended lexical matrix
            m_b2 = _row_minmax(bm25p.score_batch(prior_sent_texts))
            m_b3 = wc.score_batch(prior_sent_texts)
            m_b4 = ef.score_batch(prior_sent_texts)
            p2c = 0.50 * m_b2 + 0.35 * m_b3 + 0.15 * m_b4

            # Pin verified exact-bypass pairs to 1.0 alignment
            for p_idx, c_idx in bypassed_map.items():
                if p_idx < p2c.shape[0] and c_idx < p2c.shape[1]:
                    p2c[p_idx, c_idx] = 1.0

            # Factor-level ranking via equal-pool RRF across B2, B3, B4 + residual sentence aggregation
            s_b2 = bm25p.score(prior_full)
            s_b3 = wc.score(prior_full)
            s_b4 = ef.score(prior_full)
            r_b2 = [(int(i), float(s_b2[i])) for i in np.argsort(-s_b2, kind="mergesort")]
            r_b3 = [(int(i), float(s_b3[i])) for i in np.argsort(-s_b3, kind="mergesort")]
            r_b4 = [(int(i), float(s_b4[i])) for i in np.argsort(-s_b4, kind="mergesort")]
            fused = rrf_fuse_equal_pool(
                [r_b2, r_b3, r_b4], pool_size=len(cands), c=30.0, weights=[0.50, 0.35, 0.15]
            )
            f_scores = np.zeros(len(cands), dtype=np.float64)
            for doc_idx, sc in fused:
                f_scores[doc_idx] = sc
            # Boost candidates that cover high-scoring unresolved prior sentences
            if p2c.size:
                f_scores = 0.60 * _vec_minmax(f_scores) + 0.40 * p2c.max(axis=0)

            order = tuple(int(i) for i in np.argsort(-f_scores, kind="mergesort"))
            # Down-weight already exact-bypassed sentences slightly in packing so residuals get priority
            p_weights = np.array(
                [0.4 if i in bypassed_map else 1.0 for i in range(p2c.shape[0])],
                dtype=np.float64,
            )
            pkt = pack_evidence(
                candidates=cands,
                factor_scores=f_scores,
                prior_to_cand_scores=p2c,
                token_budget=token_budget,
                strategy=packing,
                prior_weights=p_weights,
            )
            p_max = tuple(float(v) for v in p2c.max(axis=1)) if p2c.size else ()
            return RetrievalResult(
                arm_id="B5",
                granularity=granularity,
                ranked_indices=order,
                ranked_scores=tuple(float(f_scores[i]) for i in order),
                packet=pkt,
                prior_unit_max_scores=p_max,
                bypassed_count=len(bypassed_map),
                total_prior_units=len(prior_sent_texts),
                bypass_matches=tuple(bypasses),
            )

        raise ValueError(f"Unknown Phase 1 arm_id: {arm_id!r}")


def _vec_minmax(v: np.ndarray) -> np.ndarray:
    if v.size == 0:
        return v
    vmax = float(v.max())
    vmin = float(v.min())
    if vmax - vmin < 1e-12:
        return np.zeros_like(v)
    return (v - vmin) / (vmax - vmin)


def _row_minmax(m: np.ndarray) -> np.ndarray:
    if m.size == 0:
        return m
    rmax = m.max(axis=1, keepdims=True)
    rmin = np.minimum(m.min(axis=1, keepdims=True), 0.0)
    denom = np.where(rmax - rmin > 1e-12, rmax - rmin, 1.0)
    return np.clip((m - rmin) / denom, 0.0, 1.0)


def _row_max_norm(m: np.ndarray) -> tuple[float, ...]:
    if m.size == 0:
        return ()
    # Saturating sigmoid-like mapping of BM25 score to [0, 1] for unmatched-unit diagnostics
    raw = m.max(axis=1)
    return tuple(float(x / (x + 8.0)) if x > 0 else 0.0 for x in raw)
