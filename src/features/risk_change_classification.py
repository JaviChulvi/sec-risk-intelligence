"""Heuristic, auditable classification of matched annual risk-factor changes.

The classifier produces review candidates, not ground truth. Its purpose is to
separate obvious formatting edits from potentially meaningful disclosure changes
while retaining the signals and thresholds used for every decision.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

from src.text_analysis.risk_factors import RiskFactor


MatchedChangeType = Literal[
    "unchanged",
    "editorial",
    "incremental",
    "substantive",
    "unclear",
]
RiskChangeType = Literal[
    "unchanged",
    "editorial",
    "incremental",
    "substantive",
    "added",
    "removed",
    "unclear",
]

_TOKEN = re.compile(r"[a-z0-9]+")
_NUMBER = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
_HYPOTHETICAL = re.compile(r"\b(?:may|might|could|potentially|possible)\b", re.IGNORECASE)
_CERTAIN = re.compile(r"\b(?:will|will not|cannot|can no longer)\b", re.IGNORECASE)
_EXPERIENTIAL = re.compile(
    r"\b(?:experienced|has occurred|have occurred|had occurred|resulted in|"
    r"has resulted|have resulted|we identified|we detected|we suffered|"
    r"has been subject to|have been subject to)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RiskChangeClassification:
    """Candidate change type plus machine-readable supporting evidence."""

    change_type: MatchedChangeType
    reasons: tuple[str, ...]
    signals: tuple[str, ...]
    requires_human_review: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "change_type": self.change_type,
            "review_status": "candidate",
            "requires_human_review": self.requires_human_review,
            "reasons": list(self.reasons),
            "signals": list(self.signals),
        }


class RiskFactorChangeClassifier:
    """Classify a matched pair using conservative lexical decision rules.

    ``editorial`` requires near identity and no meaning-sensitive signal.
    ``incremental`` requires a high-confidence match and limited textual growth.
    ``substantive`` requires a strong language signal or a large body expansion or
    contraction. Everything not safely covered by those rules becomes ``unclear``.
    """

    def __init__(
        self,
        *,
        editorial_heading_similarity: float = 0.95,
        editorial_body_similarity: float = 0.97,
        editorial_max_word_delta_ratio: float = 0.05,
        incremental_min_match_score: float = 0.75,
        incremental_min_body_similarity: float = 0.82,
        incremental_max_word_delta_ratio: float = 0.25,
        substantive_word_delta_ratio: float = 0.30,
        substantive_min_word_delta: int = 50,
        substantive_min_body_similarity: float = 0.65,
    ) -> None:
        thresholds = {
            "editorial_heading_similarity": editorial_heading_similarity,
            "editorial_body_similarity": editorial_body_similarity,
            "editorial_max_word_delta_ratio": editorial_max_word_delta_ratio,
            "incremental_min_match_score": incremental_min_match_score,
            "incremental_min_body_similarity": incremental_min_body_similarity,
            "incremental_max_word_delta_ratio": incremental_max_word_delta_ratio,
            "substantive_word_delta_ratio": substantive_word_delta_ratio,
            "substantive_min_body_similarity": substantive_min_body_similarity,
        }
        if any(not 0.0 <= value <= 1.0 for value in thresholds.values()):
            raise ValueError("Risk change classification thresholds must be between 0 and 1")
        if substantive_min_word_delta < 0:
            raise ValueError("substantive_min_word_delta must be non-negative")
        self.editorial_heading_similarity = editorial_heading_similarity
        self.editorial_body_similarity = editorial_body_similarity
        self.editorial_max_word_delta_ratio = editorial_max_word_delta_ratio
        self.incremental_min_match_score = incremental_min_match_score
        self.incremental_min_body_similarity = incremental_min_body_similarity
        self.incremental_max_word_delta_ratio = incremental_max_word_delta_ratio
        self.substantive_word_delta_ratio = substantive_word_delta_ratio
        self.substantive_min_word_delta = substantive_min_word_delta
        self.substantive_min_body_similarity = substantive_min_body_similarity

    def classify(
        self,
        *,
        prior: RiskFactor,
        current: RiskFactor,
        heading_similarity: float,
        body_similarity: float,
        match_score: float,
    ) -> RiskChangeClassification:
        heading_changed = _normalized_text(prior.heading) != _normalized_text(current.heading)
        body_changed = _normalized_text(prior.body) != _normalized_text(current.body)
        category_changed = _normalized_text(prior.category or "") != _normalized_text(
            current.category or ""
        )
        if not heading_changed and not body_changed and not category_changed:
            return RiskChangeClassification(
                change_type="unchanged",
                reasons=("normalized_heading_body_and_category_are_identical",),
                signals=(),
                requires_human_review=False,
            )

        word_delta_ratio = _word_delta_ratio(prior, current)
        signals = self._signals(
            prior,
            current,
            category_changed=category_changed,
            word_delta_ratio=word_delta_ratio,
            word_delta=abs(current.word_count - prior.word_count),
            body_similarity=body_similarity,
        )
        meaning_sensitive = {
            "experiential_language_added",
            "experiential_language_removed",
            "certainty_strengthened",
            "certainty_weakened",
        }
        strong_signals = meaning_sensitive.intersection(signals)

        formatting_only = (
            not category_changed
            and _compact_text(prior.heading) == _compact_text(current.heading)
            and _compact_text(prior.body) == _compact_text(current.body)
        )
        if formatting_only:
            return RiskChangeClassification(
                change_type="editorial",
                reasons=("differences_are_limited_to_spacing_punctuation_or_case",),
                signals=tuple(sorted(signals)),
                requires_human_review=False,
            )

        if strong_signals:
            return RiskChangeClassification(
                change_type="substantive",
                reasons=("meaning_sensitive_language_changed",),
                signals=tuple(sorted(signals)),
                requires_human_review=True,
            )

        if category_changed:
            return RiskChangeClassification(
                change_type="unclear",
                reasons=("risk_category_changed_without_conclusive_content_signal",),
                signals=tuple(sorted(signals)),
                requires_human_review=True,
            )

        editorial_candidate = (
            heading_similarity >= self.editorial_heading_similarity
            and body_similarity >= self.editorial_body_similarity
            and word_delta_ratio <= self.editorial_max_word_delta_ratio
            and "quantitative_detail_changed" not in signals
        )
        if editorial_candidate:
            return RiskChangeClassification(
                change_type="editorial",
                reasons=("very_high_lexical_similarity_and_minimal_length_change",),
                signals=tuple(sorted(signals)),
                requires_human_review=False,
            )

        large_scope_change = (
            word_delta_ratio >= self.substantive_word_delta_ratio
            and abs(current.word_count - prior.word_count) >= self.substantive_min_word_delta
            and body_similarity >= self.substantive_min_body_similarity
        )
        stable_heading_with_rewritten_body = (
            heading_similarity >= 0.90
            and body_similarity < self.substantive_min_body_similarity
        )
        if large_scope_change or stable_heading_with_rewritten_body:
            reason = (
                "large_expansion_or_contraction_of_matched_risk"
                if large_scope_change
                else "stable_risk_heading_but_body_was_substantially_rewritten"
            )
            return RiskChangeClassification(
                change_type="substantive",
                reasons=(reason,),
                signals=tuple(sorted(signals)),
                requires_human_review=True,
            )

        incremental_candidate = (
            match_score >= self.incremental_min_match_score
            and body_similarity >= self.incremental_min_body_similarity
            and word_delta_ratio <= self.incremental_max_word_delta_ratio
        )
        if incremental_candidate:
            return RiskChangeClassification(
                change_type="incremental",
                reasons=("limited_change_with_high_match_confidence",),
                signals=tuple(sorted(signals)),
                requires_human_review=True,
            )

        return RiskChangeClassification(
            change_type="unclear",
            reasons=("lexical_evidence_does_not_support_a_safe_change_class",),
            signals=tuple(sorted(signals)),
            requires_human_review=True,
        )

    def method(self) -> dict[str, Any]:
        return {
            "name": "conservative_lexical_change_classifier",
            "output_status": "candidate",
            "thresholds": {
                "editorial_heading_similarity": self.editorial_heading_similarity,
                "editorial_body_similarity": self.editorial_body_similarity,
                "editorial_max_word_delta_ratio": self.editorial_max_word_delta_ratio,
                "incremental_min_match_score": self.incremental_min_match_score,
                "incremental_min_body_similarity": self.incremental_min_body_similarity,
                "incremental_max_word_delta_ratio": self.incremental_max_word_delta_ratio,
                "substantive_word_delta_ratio": self.substantive_word_delta_ratio,
                "substantive_min_word_delta": self.substantive_min_word_delta,
                "substantive_min_body_similarity": self.substantive_min_body_similarity,
            },
        }

    @staticmethod
    def _signals(
        prior: RiskFactor,
        current: RiskFactor,
        *,
        category_changed: bool,
        word_delta_ratio: float,
        word_delta: int,
        body_similarity: float,
    ) -> set[str]:
        prior_text = prior.text
        current_text = current.text
        signals: set[str] = set()
        prior_experiential = bool(_EXPERIENTIAL.search(prior_text))
        current_experiential = bool(_EXPERIENTIAL.search(current_text))
        if current_experiential and not prior_experiential:
            signals.add("experiential_language_added")
        if prior_experiential and not current_experiential:
            signals.add("experiential_language_removed")

        prior_hypothetical = bool(_HYPOTHETICAL.search(prior_text))
        current_hypothetical = bool(_HYPOTHETICAL.search(current_text))
        prior_certain = bool(_CERTAIN.search(prior_text))
        current_certain = bool(_CERTAIN.search(current_text))
        if prior_hypothetical and current_certain and not prior_certain:
            signals.add("certainty_strengthened")
        if prior_certain and current_hypothetical and not current_certain:
            signals.add("certainty_weakened")

        if set(_NUMBER.findall(prior_text)) != set(_NUMBER.findall(current_text)):
            signals.add("quantitative_detail_changed")
        if category_changed:
            signals.add("risk_category_changed")
        if word_delta_ratio >= 0.30 and word_delta >= 50:
            signals.add("large_word_count_change")
        if body_similarity < 0.65:
            signals.add("low_body_similarity")
        return signals


def _normalized_text(value: str) -> str:
    return " ".join(_TOKEN.findall(value.casefold()))


def _compact_text(value: str) -> str:
    return "".join(_TOKEN.findall(value.casefold()))


def _word_delta_ratio(prior: RiskFactor, current: RiskFactor) -> float:
    denominator = max(prior.word_count, 1)
    return abs(current.word_count - prior.word_count) / denominator
