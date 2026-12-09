"""Build auditable year-over-year transitions between segmented Item 1A filings.

The builder deliberately operates on :class:`RiskFactor` objects rather than raw
filing text. Extraction and heading recovery remain separate concerns. This module
finds the best lexical matches and delegates matched-pair classification to the
separate :class:`RiskFactorChangeClassifier`.

The matching score is deterministic and dependency-free. It combines heading
sequence similarity with body token cosine similarity, then performs a global
greedy one-to-one assignment. The result is suitable for feature engineering and
manual validation, but it must not be described as semantic equivalence.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import date
from difflib import SequenceMatcher
from typing import Any, Iterable, Literal, Sequence

from src.data_extraction.sec_filings import FilingMetadata
from src.features.risk_change_classification import (
    MatchedChangeType,
    RiskChangeClassification,
    RiskFactorChangeClassifier,
)
from src.text_analysis.risk_factors import RiskFactor


DEFAULT_MATCH_THRESHOLD = 0.60
DEFAULT_HEADING_WEIGHT = 0.5
SUPPORTED_ANNUAL_FORMS = frozenset({"10-K", "10-K405"})

_TOKEN = re.compile(r"[a-z0-9]+")
_WHITESPACE = re.compile(r"\s+")
_MATCH_BASIS_PRIORITY = {
    "exact_heading": 2,
    "exact_body": 1,
    "score_threshold": 0,
}

# Common prose and risk-factor boilerplate carry little identity. Removing them
# keeps two unrelated factors from matching merely because both say that something
# "could adversely affect our business".
_MATCH_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "but",
        "by",
        "can",
        "could",
        "for",
        "from",
        "has",
        "have",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "might",
        "not",
        "of",
        "on",
        "or",
        "our",
        "such",
        "that",
        "the",
        "their",
        "these",
        "this",
        "those",
        "to",
        "we",
        "were",
        "will",
        "with",
        "would",
        "adverse",
        "adversely",
        "affect",
        "business",
        "condition",
        "financial",
        "harm",
        "material",
        "materially",
        "operations",
        "results",
        "risk",
        "risks",
    }
)


@dataclass(frozen=True)
class AnnualRiskSnapshot:
    """One annual filing plus its already segmented Item 1A risk factors.

    ``company_key`` is a stable study identifier chosen by the caller. It is kept
    separate from ticker and CIK so corporate reorganisations can be represented
    without pretending that the underlying SEC issuer metadata stayed unchanged.
    """

    company_key: str
    metadata: FilingMetadata
    factors: tuple[RiskFactor, ...]

    @classmethod
    def create(
        cls,
        *,
        company_key: str,
        metadata: FilingMetadata,
        factors: Sequence[RiskFactor],
    ) -> AnnualRiskSnapshot:
        return cls(
            company_key=company_key.strip(),
            metadata=metadata,
            factors=tuple(factors),
        )


@dataclass(frozen=True)
class RiskFactorChange:
    """One matched factor and the evidence supporting the match."""

    prior: RiskFactor
    current: RiskFactor
    classification: RiskChangeClassification
    heading_similarity: float
    body_similarity: float
    match_score: float
    match_basis: Literal["exact_heading", "exact_body", "score_threshold"]
    heading_changed: bool
    body_changed: bool
    category_changed: bool

    @property
    def change_type(self) -> MatchedChangeType:
        return self.classification.change_type

    @property
    def word_count_delta(self) -> int:
        return self.current.word_count - self.prior.word_count

    @property
    def relative_word_count_delta(self) -> float | None:
        if not self.prior.word_count:
            return None
        return self.word_count_delta / self.prior.word_count

    def to_dict(self) -> dict[str, Any]:
        return {
            "change_type": self.change_type,
            "classification": self.classification.to_dict(),
            "prior": _factor_evidence(self.prior),
            "current": _factor_evidence(self.current),
            "similarity": {
                "heading": round(self.heading_similarity, 4),
                "body_token_cosine": round(self.body_similarity, 4),
                "match_score": round(self.match_score, 4),
                "match_basis": self.match_basis,
            },
            "changes": {
                "heading_changed": self.heading_changed,
                "body_changed": self.body_changed,
                "category_changed": self.category_changed,
                "word_count_delta": self.word_count_delta,
                "relative_word_count_delta": (
                    None
                    if self.relative_word_count_delta is None
                    else round(self.relative_word_count_delta, 4)
                ),
            },
        }


@dataclass(frozen=True)
class AnnualRiskTransition:
    """Auditable comparison between two chronologically ordered annual filings."""

    company_key: str
    prior_metadata: FilingMetadata
    current_metadata: FilingMetadata
    matched: tuple[RiskFactorChange, ...]
    added: tuple[RiskFactor, ...]
    removed: tuple[RiskFactor, ...]
    match_threshold: float
    heading_weight: float
    classification_method: dict[str, Any]

    @property
    def unchanged(self) -> tuple[RiskFactorChange, ...]:
        return self.changes_of_type("unchanged")

    @property
    def editorial(self) -> tuple[RiskFactorChange, ...]:
        return self.changes_of_type("editorial")

    @property
    def incremental(self) -> tuple[RiskFactorChange, ...]:
        return self.changes_of_type("incremental")

    @property
    def substantive(self) -> tuple[RiskFactorChange, ...]:
        return self.changes_of_type("substantive")

    @property
    def unclear(self) -> tuple[RiskFactorChange, ...]:
        return self.changes_of_type("unclear")

    def changes_of_type(self, change_type: MatchedChangeType) -> tuple[RiskFactorChange, ...]:
        return tuple(change for change in self.matched if change.change_type == change_type)

    @property
    def prior_factor_count(self) -> int:
        return len(self.matched) + len(self.removed)

    @property
    def current_factor_count(self) -> int:
        return len(self.matched) + len(self.added)

    @property
    def prior_word_count(self) -> int:
        return sum(change.prior.word_count for change in self.matched) + sum(
            factor.word_count for factor in self.removed
        )

    @property
    def current_word_count(self) -> int:
        return sum(change.current.word_count for change in self.matched) + sum(
            factor.word_count for factor in self.added
        )

    def as_features(self) -> dict[str, int | float]:
        """Stable numeric summary for a company-period-family feature table."""
        return {
            "prior_factor_count": self.prior_factor_count,
            "current_factor_count": self.current_factor_count,
            "matched_factor_count": len(self.matched),
            "unchanged_factor_count": len(self.unchanged),
            "editorial_factor_count": len(self.editorial),
            "incremental_factor_count": len(self.incremental),
            "substantive_factor_count": len(self.substantive),
            "unclear_factor_count": len(self.unclear),
            "added_factor_count": len(self.added),
            "removed_factor_count": len(self.removed),
            "prior_word_count": self.prior_word_count,
            "current_word_count": self.current_word_count,
            "word_count_delta": self.current_word_count - self.prior_word_count,
            "mean_match_score": (
                sum(change.match_score for change in self.matched) / len(self.matched)
                if self.matched
                else 0.0
            ),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 2,
            "company_key": self.company_key,
            "prior_filing": _filing_identity(self.prior_metadata),
            "current_filing": _filing_identity(self.current_metadata),
            "matching_method": {
                "name": "global_greedy_lexical_one_to_one",
                "match_threshold": self.match_threshold,
                "heading_weight": self.heading_weight,
                "body_weight": 1.0 - self.heading_weight,
                "heading_similarity": "normalized_sequence_matcher",
                "body_similarity": "filtered_token_cosine",
                "exact_match_overrides": ["heading", "non_empty_body"],
            },
            "classification_method": self.classification_method,
            "summary": {
                key: round(value, 4) if isinstance(value, float) else value
                for key, value in self.as_features().items()
            },
            "matched": [change.to_dict() for change in self.matched],
            "added": [
                {
                    "change_type": "added",
                    "classification": _structural_classification("added"),
                    "factor": _factor_evidence(factor),
                }
                for factor in self.added
            ],
            "removed": [
                {
                    "change_type": "removed",
                    "classification": _structural_classification("removed"),
                    "factor": _factor_evidence(factor),
                }
                for factor in self.removed
            ],
        }


@dataclass(frozen=True)
class _MatchCandidate:
    prior_index: int
    current_index: int
    heading_similarity: float
    body_similarity: float
    score: float
    match_basis: Literal["exact_heading", "exact_body", "score_threshold"]
    order_distance: int


class AnnualRiskTransitionBuilder:
    """Match annual factors and assign an auditable seven-category change type."""

    def __init__(
        self,
        *,
        match_threshold: float = DEFAULT_MATCH_THRESHOLD,
        heading_weight: float = DEFAULT_HEADING_WEIGHT,
        change_classifier: RiskFactorChangeClassifier | None = None,
    ) -> None:
        if not 0.0 <= match_threshold <= 1.0:
            raise ValueError("match_threshold must be between 0 and 1")
        if not 0.0 <= heading_weight <= 1.0:
            raise ValueError("heading_weight must be between 0 and 1")
        self.match_threshold = match_threshold
        self.heading_weight = heading_weight
        self.change_classifier = change_classifier or RiskFactorChangeClassifier()

    def build(
        self,
        prior: AnnualRiskSnapshot,
        current: AnnualRiskSnapshot,
    ) -> AnnualRiskTransition:
        self._validate_snapshots(prior, current)
        candidates = self._match_candidates(prior.factors, current.factors)
        selected = self._select_matches(candidates)

        matched_prior = {candidate.prior_index for candidate in selected}
        matched_current = {candidate.current_index for candidate in selected}
        changes = tuple(
            self._build_change(
                prior.factors[candidate.prior_index],
                current.factors[candidate.current_index],
                candidate,
            )
            for candidate in sorted(selected, key=lambda item: item.prior_index)
        )
        removed = tuple(
            factor
            for index, factor in enumerate(prior.factors)
            if index not in matched_prior
        )
        added = tuple(
            factor
            for index, factor in enumerate(current.factors)
            if index not in matched_current
        )
        return AnnualRiskTransition(
            company_key=prior.company_key,
            prior_metadata=prior.metadata,
            current_metadata=current.metadata,
            matched=changes,
            added=added,
            removed=removed,
            match_threshold=self.match_threshold,
            heading_weight=self.heading_weight,
            classification_method=self.change_classifier.method(),
        )

    def _match_candidates(
        self,
        prior_factors: Sequence[RiskFactor],
        current_factors: Sequence[RiskFactor],
    ) -> list[_MatchCandidate]:
        candidates = []
        for prior_index, prior in enumerate(prior_factors):
            for current_index, current in enumerate(current_factors):
                heading_similarity = _sequence_similarity(prior.heading, current.heading)
                body_similarity = _token_cosine_similarity(prior.body, current.body)
                score = (
                    self.heading_weight * heading_similarity
                    + (1.0 - self.heading_weight) * body_similarity
                )
                heading_exact = _normalized_text(prior.heading) == _normalized_text(
                    current.heading
                )
                body_exact = bool(_normalized_text(prior.body)) and _normalized_text(
                    prior.body
                ) == _normalized_text(current.body)
                if heading_exact:
                    match_basis: Literal[
                        "exact_heading", "exact_body", "score_threshold"
                    ] = "exact_heading"
                elif body_exact:
                    match_basis = "exact_body"
                elif score >= self.match_threshold:
                    match_basis = "score_threshold"
                else:
                    continue
                candidates.append(
                    _MatchCandidate(
                        prior_index=prior_index,
                        current_index=current_index,
                        heading_similarity=heading_similarity,
                        body_similarity=body_similarity,
                        score=score,
                        match_basis=match_basis,
                        order_distance=abs(prior.order - current.order),
                    )
                )
        return candidates

    @staticmethod
    def _select_matches(candidates: Iterable[_MatchCandidate]) -> tuple[_MatchCandidate, ...]:
        selected: list[_MatchCandidate] = []
        used_prior: set[int] = set()
        used_current: set[int] = set()
        ordered = sorted(
            candidates,
            key=lambda item: (
                -_MATCH_BASIS_PRIORITY[item.match_basis],
                -item.score,
                -item.heading_similarity,
                -item.body_similarity,
                item.order_distance,
                item.prior_index,
                item.current_index,
            ),
        )
        for candidate in ordered:
            if candidate.prior_index in used_prior or candidate.current_index in used_current:
                continue
            selected.append(candidate)
            used_prior.add(candidate.prior_index)
            used_current.add(candidate.current_index)
        return tuple(selected)

    def _build_change(
        self,
        prior: RiskFactor,
        current: RiskFactor,
        candidate: _MatchCandidate,
    ) -> RiskFactorChange:
        heading_changed = _normalized_text(prior.heading) != _normalized_text(current.heading)
        body_changed = _normalized_text(prior.body) != _normalized_text(current.body)
        category_changed = _normalized_text(prior.category or "") != _normalized_text(
            current.category or ""
        )
        classification = self.change_classifier.classify(
            prior=prior,
            current=current,
            heading_similarity=candidate.heading_similarity,
            body_similarity=candidate.body_similarity,
            match_score=candidate.score,
        )
        return RiskFactorChange(
            prior=prior,
            current=current,
            classification=classification,
            heading_similarity=candidate.heading_similarity,
            body_similarity=candidate.body_similarity,
            match_score=candidate.score,
            match_basis=candidate.match_basis,
            heading_changed=heading_changed,
            body_changed=body_changed,
            category_changed=category_changed,
        )

    @staticmethod
    def _validate_snapshots(
        prior: AnnualRiskSnapshot,
        current: AnnualRiskSnapshot,
    ) -> None:
        if not prior.company_key or not current.company_key:
            raise ValueError("company_key must be non-empty")
        if prior.company_key.casefold() != current.company_key.casefold():
            raise ValueError("Annual snapshots must use the same company_key")
        for label, snapshot in (("prior", prior), ("current", current)):
            if snapshot.metadata.form.upper() not in SUPPORTED_ANNUAL_FORMS:
                raise ValueError(f"{label} filing must be a 10-K or 10-K405")
            if not snapshot.factors:
                raise ValueError(f"{label} snapshot must contain at least one risk factor")
            orders = [factor.order for factor in snapshot.factors]
            if len(set(orders)) != len(orders):
                raise ValueError(f"{label} risk factor orders must be unique")
        try:
            prior_date = date.fromisoformat(prior.metadata.filing_date)
            current_date = date.fromisoformat(current.metadata.filing_date)
        except ValueError as exc:
            raise ValueError("filing_date must use ISO YYYY-MM-DD format") from exc
        if current_date <= prior_date:
            raise ValueError("current filing_date must be later than prior filing_date")


def _sequence_similarity(left: str, right: str) -> float:
    left_normalized = _normalized_text(left)
    right_normalized = _normalized_text(right)
    if not left_normalized or not right_normalized:
        return 0.0
    if left_normalized == right_normalized:
        return 1.0
    return SequenceMatcher(None, left_normalized, right_normalized).ratio()


def _token_cosine_similarity(left: str, right: str) -> float:
    if _normalized_text(left) == _normalized_text(right) and _normalized_text(left):
        return 1.0
    left_counts = Counter(_matching_tokens(left))
    right_counts = Counter(_matching_tokens(right))
    if not left_counts or not right_counts:
        return 0.0
    numerator = sum(
        count * right_counts.get(token, 0)
        for token, count in left_counts.items()
    )
    left_norm = math.sqrt(sum(count * count for count in left_counts.values()))
    right_norm = math.sqrt(sum(count * count for count in right_counts.values()))
    return numerator / (left_norm * right_norm)


def _matching_tokens(value: str) -> tuple[str, ...]:
    return tuple(
        token
        for token in _TOKEN.findall(value.casefold())
        if len(token) > 2 and token not in _MATCH_STOPWORDS
    )


def _normalized_text(value: str) -> str:
    return _WHITESPACE.sub(" ", " ".join(_TOKEN.findall(value.casefold()))).strip()


def _text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _factor_evidence(factor: RiskFactor) -> dict[str, Any]:
    return {
        "order": factor.order,
        "category": factor.category,
        "heading": factor.heading,
        "word_count": factor.word_count,
        "sentence_count": factor.sentence_count,
        "text_sha256": _text_sha256(factor.text),
        "body_excerpt": factor.body[:500],
    }


def _structural_classification(change_type: Literal["added", "removed"]) -> dict[str, Any]:
    reason = (
        "no_prior_year_factor_was_matched"
        if change_type == "added"
        else "no_current_year_factor_was_matched"
    )
    return {
        "change_type": change_type,
        "review_status": "candidate",
        "requires_human_review": True,
        "reasons": [reason],
        "signals": [f"factor_{change_type}"],
    }


def _filing_identity(metadata: FilingMetadata) -> dict[str, Any]:
    fields = asdict(metadata)
    return {
        key: fields[key]
        for key in (
            "company",
            "ticker",
            "cik",
            "form",
            "filing_date",
            "report_date",
            "accession_number",
            "document_url",
        )
    }
