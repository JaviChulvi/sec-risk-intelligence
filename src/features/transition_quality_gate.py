"""Automatic checks that keep badly segmented 10-K pairs out of the annotation corpus.

A pair that fails any check goes to quarantine: it is reported, never annotated,
until someone reviews it or the segmenter is fixed. Thresholds are deliberately
configurable because they still have to be calibrated against the known errors
of the pilot's v1 and v2 segmentations.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

from src.features.annual_risk_transition_validation import LoadedAnnualRiskSnapshot


Side = Literal["prior", "current", "pair"]


@dataclass(frozen=True)
class QualityThresholds:
    min_factors: int = 5
    min_coverage: float = 0.90
    max_factor_words: int = 3_000
    max_heading_chars: int = 400
    max_factor_count_change: float = 0.50

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class QualityIssue:
    side: Side
    check: str
    detail: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def factor_coverage(loaded: LoadedAnnualRiskSnapshot) -> float:
    """Share of the extracted Item 1A words that ended up inside some factor."""
    if loaded.item_1a_word_count <= 0:
        return 0.0
    words = sum(factor.word_count for factor in loaded.snapshot.factors)
    return words / loaded.item_1a_word_count


class TransitionQualityGate:
    def __init__(self, thresholds: QualityThresholds | None = None) -> None:
        self.thresholds = thresholds or QualityThresholds()

    def check_snapshot(self, loaded: LoadedAnnualRiskSnapshot, side: Side) -> list[QualityIssue]:
        limits = self.thresholds
        factors = loaded.snapshot.factors
        issues: list[QualityIssue] = []
        if len(factors) < limits.min_factors:
            issues.append(QualityIssue(
                side, "min_factors", f"{len(factors)} factores (mínimo {limits.min_factors})"
            ))
        coverage = factor_coverage(loaded)
        if coverage < limits.min_coverage:
            issues.append(QualityIssue(
                side, "min_coverage",
                f"los factores cubren el {coverage:.0%} del Item 1A (mínimo {limits.min_coverage:.0%})",
            ))
        longest = max(factors, key=lambda factor: factor.word_count, default=None)
        if longest is not None and longest.word_count > limits.max_factor_words:
            issues.append(QualityIssue(
                side, "max_factor_words",
                f"el factor {longest.order} tiene {longest.word_count} palabras "
                f"(máximo {limits.max_factor_words})",
            ))
        bad_headings = [
            factor.order
            for factor in factors
            if not factor.heading.strip() or len(factor.heading) > limits.max_heading_chars
        ]
        if bad_headings:
            issues.append(QualityIssue(
                side, "heading_length",
                f"encabezados vacíos o de más de {limits.max_heading_chars} caracteres: "
                + ", ".join(map(str, bad_headings[:10]))
                + (" …" if len(bad_headings) > 10 else ""),
            ))
        return issues

    def check_pair(
        self, prior: LoadedAnnualRiskSnapshot, current: LoadedAnnualRiskSnapshot
    ) -> list[QualityIssue]:
        issues = self.check_snapshot(prior, "prior") + self.check_snapshot(current, "current")
        before, after = len(prior.snapshot.factors), len(current.snapshot.factors)
        change = abs(after - before) / max(before, 1)
        if change > self.thresholds.max_factor_count_change:
            issues.append(QualityIssue(
                "pair", "max_factor_count_change",
                f"pasa de {before} a {after} factores ({change:.0%}; máximo "
                f"{self.thresholds.max_factor_count_change:.0%})",
            ))
        return issues
