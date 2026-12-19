"""Build blind, reproducible annotation samples from annual risk transitions."""

from __future__ import annotations

import csv
import hashlib
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

from src.features.annual_risk_transition import AnnualRiskTransition, RiskFactorChange
from src.news.common import file_sha256, write_csv, write_json
from src.text_analysis.risk_factors import RiskFactor


ANNOTATION_FIELDS = (
    "review_order",
    "transition_id",
    "split_stage",
    "company",
    "ticker",
    "prior_report_date",
    "current_report_date",
    "prior_accession_number",
    "current_accession_number",
    "comparison_scope",
    "prior_factor_order",
    "prior_category",
    "prior_heading",
    "prior_body",
    "current_factor_order",
    "current_category",
    "current_heading",
    "current_body",
    "factor_index",
    "prior_document",
    "current_document",
    "review_status",
    "match_correct",
    "annotated_change_type",
    "confidence",
    "reviewer",
    "notes",
)

ANNOTATION_EDITABLE_FIELDS = (
    "review_status",
    "match_correct",
    "annotated_change_type",
    "confidence",
    "reviewer",
    "notes",
)

DEFAULT_CATEGORY_TARGETS = {
    "unchanged": 3,
    "editorial": 4,
    "incremental": 4,
    "substantive": 4,
    "added": 3,
    "removed": 3,
    "unclear": 3,
}


@dataclass(frozen=True)
class CalibrationTransitionSource:
    """A transition plus portable paths needed to audit its source documents."""

    transition: AnnualRiskTransition
    split_stage: str
    source_transition_json: str
    factor_index: str
    prior_document: str
    current_document: str


@dataclass(frozen=True)
class _Candidate:
    automatic_change_type: str
    row: dict[str, object]


class AnnualRiskTransitionCalibrationSampler:
    """Select a category-diverse sample without exposing machine labels to reviewers."""

    ALGORITHM_VERSION = "category_company_balanced_seeded_v1"
    # Subclasses with another annotation schema override these two attributes.
    annotation_fields: tuple[str, ...] = ANNOTATION_FIELDS
    editable_fields: tuple[str, ...] = ANNOTATION_EDITABLE_FIELDS

    def __init__(
        self,
        *,
        seed: str = "mag7-annual-risk-transition-pilot-v1",
        category_targets: dict[str, int] | None = None,
    ) -> None:
        if not seed.strip():
            raise ValueError("Calibration seed must not be empty")
        self.seed = seed
        self.category_targets = dict(category_targets or DEFAULT_CATEGORY_TARGETS)
        if any(value < 0 for value in self.category_targets.values()):
            raise ValueError("Category targets must be non-negative")

    def build(
        self,
        *,
        sources: Sequence[CalibrationTransitionSource],
        output_dir: Path,
        annotators: Sequence[str],
        sample_size: int = 24,
    ) -> dict[str, object]:
        if not 20 <= sample_size <= 30:
            raise ValueError("Pilot sample_size must be between 20 and 30")
        annotator_names = self._validate_annotators(annotators)
        candidates = self._candidates(sources)
        if len(candidates) < sample_size:
            raise ValueError(
                f"Only {len(candidates)} transition candidates are available for "
                f"a pilot of {sample_size}"
            )
        selected = self._select(candidates, sample_size=sample_size)
        selected = self._rebalance_companies(selected, candidates)
        ordered = sorted(
            selected,
            key=lambda candidate: self._digest(
                f"{self.seed}|final-order|{candidate.row['transition_id']}"
            ),
        )
        base_rows = []
        for review_order, candidate in enumerate(ordered, start=1):
            base_rows.append(
                {
                    **candidate.row,
                    "review_order": review_order,
                    "review_status": "pending",
                    "match_correct": "",
                    "annotated_change_type": "",
                    "confidence": "",
                    "reviewer": "",
                    "notes": "",
                }
            )

        output_dir.mkdir(parents=True, exist_ok=True)
        stem = f"annual_risk_transition_pilot_{sample_size}"
        base_path = output_dir / f"{stem}.csv"
        self._protect_output(base_path, expected_reviewer="")
        self._write_csv(base_path, base_rows)

        annotator_artifacts: dict[str, dict[str, str]] = {}
        for annotator in annotator_names:
            slug = self._slug(annotator)
            path = output_dir / f"{stem}_{slug}.csv"
            self._protect_output(path, expected_reviewer=annotator)
            rows = [{**row, "reviewer": annotator} for row in base_rows]
            self._write_csv(path, rows)
            annotator_artifacts[slug] = {
                "reviewer": annotator,
                "path": self._portable(path),
                "sha256": self._file_sha256(path),
            }

        selected_counts = Counter(item.automatic_change_type for item in ordered)
        manifest = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "purpose": "independent_human_annotation_calibration",
            "algorithm": self.ALGORITHM_VERSION,
            "seed": self.seed,
            "sample_size": sample_size,
            "blind_annotation": {
                "automatic_change_type_in_annotation_csv": False,
                "automatic_reasons_and_signals_in_annotation_csv": False,
                "automatic_similarity_scores_in_annotation_csv": False,
                "news_evidence_allowed": False,
            },
            "split_policy": {
                "included_splits": sorted({source.split_stage for source in sources}),
                "pilot_must_only_use_train": True,
            },
            "selection_design": {
                "target_by_automatic_category": self.category_targets,
                "fallback": (
                    "If a category has insufficient candidates, fill deterministically "
                    "from remaining categories while favouring underrepresented companies."
                ),
                "final_order": "seeded SHA-256 rank independent of source order",
            },
            "counts": {
                "by_company": dict(
                    sorted(Counter(str(row["company"]) for row in base_rows).items())
                ),
                "by_comparison_scope": dict(
                    sorted(
                        Counter(str(row["comparison_scope"]) for row in base_rows).items()
                    )
                ),
                # Aggregate strata are recorded for reproducibility. Per-row machine
                # labels remain absent so annotators are not anchored by the model.
                "by_selection_stratum": dict(sorted(selected_counts.items())),
            },
            "sources": [
                {
                    "company": source.transition.company_key,
                    "split_stage": source.split_stage,
                    "prior_accession_number": source.transition.prior_metadata.accession_number,
                    "current_accession_number": source.transition.current_metadata.accession_number,
                    "source_transition_json": source.source_transition_json,
                    "factor_index": source.factor_index,
                    "prior_document": source.prior_document,
                    "current_document": source.current_document,
                }
                for source in sources
            ],
            "artifacts": {
                "base": {
                    "path": self._portable(base_path),
                    "sha256": self._file_sha256(base_path),
                },
                "annotators": annotator_artifacts,
            },
            "rows": [
                {
                    "review_order": row["review_order"],
                    "transition_id": row["transition_id"],
                    "company": row["company"],
                    "comparison_scope": row["comparison_scope"],
                }
                for row in base_rows
            ],
        }
        manifest_path = output_dir / f"{stem}_manifest.json"
        self._write_json(manifest_path, manifest)
        manifest["manifest_path"] = self._portable(manifest_path)
        manifest["manifest_sha256"] = self._file_sha256(manifest_path)
        return manifest

    def _candidates(
        self, sources: Sequence[CalibrationTransitionSource]
    ) -> list[_Candidate]:
        candidates: list[_Candidate] = []
        seen_ids: set[str] = set()
        for source in sources:
            if source.split_stage != "train":
                raise ValueError(
                    "The calibration pilot must only contain train transitions; "
                    f"got {source.split_stage!r} for {source.transition.company_key}"
                )
            transition = source.transition
            common = self._common_row(source)
            for change in transition.matched:
                row = self._matched_row(common, change)
                self._append_candidate(
                    candidates,
                    seen_ids,
                    automatic_change_type=change.change_type,
                    row=row,
                )
            for factor in transition.added:
                row = self._unmatched_row(common, factor, change_type="added")
                self._append_candidate(
                    candidates,
                    seen_ids,
                    automatic_change_type="added",
                    row=row,
                )
            for factor in transition.removed:
                row = self._unmatched_row(common, factor, change_type="removed")
                self._append_candidate(
                    candidates,
                    seen_ids,
                    automatic_change_type="removed",
                    row=row,
                )
        return candidates

    def _select(self, candidates: Sequence[_Candidate], *, sample_size: int) -> list[_Candidate]:
        remaining = list(candidates)
        selected: list[_Candidate] = []
        company_counts: Counter[str] = Counter()

        def take(candidate: _Candidate) -> None:
            selected.append(candidate)
            remaining.remove(candidate)
            company_counts[str(candidate.row["company"])] += 1

        for category, target in self.category_targets.items():
            for _ in range(target):
                pool = [
                    candidate
                    for candidate in remaining
                    if candidate.automatic_change_type == category
                ]
                if not pool or len(selected) >= sample_size:
                    break
                pool.sort(key=lambda candidate: self._selection_key(candidate, company_counts))
                take(pool[0])

        while len(selected) < sample_size:
            if not remaining:
                raise AssertionError("Candidate availability changed during selection")
            category_counts = Counter(item.automatic_change_type for item in selected)
            remaining.sort(
                key=lambda candidate: (
                    company_counts[str(candidate.row["company"])],
                    category_counts[candidate.automatic_change_type],
                    self._digest(
                        f"{self.seed}|fallback|{candidate.row['transition_id']}"
                    ),
                )
            )
            take(remaining[0])
        return selected

    def _rebalance_companies(
        self,
        selected: Sequence[_Candidate],
        candidates: Sequence[_Candidate],
    ) -> list[_Candidate]:
        """Swap same-category rows to reduce company imbalance without changing strata."""
        balanced = list(selected)
        selected_ids = {str(item.row["transition_id"]) for item in balanced}
        while True:
            counts = Counter(str(item.row["company"]) for item in balanced)
            possible_swaps: list[tuple[int, str, _Candidate, _Candidate]] = []
            for outgoing in balanced:
                outgoing_company = str(outgoing.row["company"])
                for incoming in candidates:
                    incoming_id = str(incoming.row["transition_id"])
                    if incoming_id in selected_ids:
                        continue
                    incoming_company = str(incoming.row["company"])
                    gap = counts[outgoing_company] - counts[incoming_company]
                    if (
                        gap <= 1
                        or incoming_company == outgoing_company
                        or incoming.automatic_change_type
                        != outgoing.automatic_change_type
                    ):
                        continue
                    rank = self._digest(
                        f"{self.seed}|rebalance|{outgoing.row['transition_id']}|"
                        f"{incoming.row['transition_id']}"
                    )
                    possible_swaps.append((-gap, rank, outgoing, incoming))
            if not possible_swaps:
                return balanced
            _, _, outgoing, incoming = min(possible_swaps)
            index = balanced.index(outgoing)
            balanced[index] = incoming
            selected_ids.remove(str(outgoing.row["transition_id"]))
            selected_ids.add(str(incoming.row["transition_id"]))

    def _selection_key(
        self, candidate: _Candidate, company_counts: Counter[str]
    ) -> tuple[int, str]:
        company = str(candidate.row["company"])
        return (
            company_counts[company],
            self._digest(
                f"{self.seed}|{candidate.automatic_change_type}|"
                f"{candidate.row['transition_id']}"
            ),
        )

    @staticmethod
    def _append_candidate(
        candidates: list[_Candidate],
        seen_ids: set[str],
        *,
        automatic_change_type: str,
        row: dict[str, object],
    ) -> None:
        transition_id = str(row["transition_id"])
        if transition_id in seen_ids:
            raise ValueError(f"Duplicate transition_id: {transition_id}")
        seen_ids.add(transition_id)
        candidates.append(
            _Candidate(automatic_change_type=automatic_change_type, row=row)
        )

    @staticmethod
    def _common_row(source: CalibrationTransitionSource) -> dict[str, object]:
        transition = source.transition
        prior = transition.prior_metadata
        current = transition.current_metadata
        return {
            "split_stage": source.split_stage,
            "company": transition.company_key,
            "ticker": current.ticker or prior.ticker,
            "prior_report_date": prior.report_date,
            "current_report_date": current.report_date,
            "prior_accession_number": prior.accession_number,
            "current_accession_number": current.accession_number,
            "factor_index": source.factor_index,
            "prior_document": source.prior_document,
            "current_document": source.current_document,
        }

    def _matched_row(
        self, common: dict[str, object], change: RiskFactorChange
    ) -> dict[str, object]:
        return {
            **common,
            "transition_id": self._transition_id(
                common,
                "matched",
                change.prior,
                change.current,
            ),
            "comparison_scope": "both_years",
            **self._factor_columns(change.prior, prefix="prior"),
            **self._factor_columns(change.current, prefix="current"),
        }

    def _unmatched_row(
        self,
        common: dict[str, object],
        factor: RiskFactor,
        *,
        change_type: str,
    ) -> dict[str, object]:
        if change_type == "added":
            prior = None
            current = factor
            comparison_scope = "current_only"
        elif change_type == "removed":
            prior = factor
            current = None
            comparison_scope = "prior_only"
        else:
            raise ValueError(f"Unsupported unmatched change type: {change_type}")
        return {
            **common,
            "transition_id": self._transition_id(
                common,
                change_type,
                prior,
                current,
            ),
            "comparison_scope": comparison_scope,
            **self._factor_columns(prior, prefix="prior"),
            **self._factor_columns(current, prefix="current"),
        }

    def _transition_id(
        self,
        common: dict[str, object],
        scope: str,
        prior: RiskFactor | None,
        current: RiskFactor | None,
    ) -> str:
        identity = "|".join(
            [
                str(common["company"]),
                str(common["prior_accession_number"]),
                str(common["current_accession_number"]),
                scope,
                self._factor_digest(prior),
                self._factor_digest(current),
            ]
        )
        return f"art-{self._digest(identity)[:20]}"

    @classmethod
    def _factor_digest(cls, factor: RiskFactor | None) -> str:
        return "" if factor is None else cls._digest(factor.text)

    @staticmethod
    def _factor_columns(
        factor: RiskFactor | None, *, prefix: str
    ) -> dict[str, object]:
        if factor is None:
            return {
                f"{prefix}_factor_order": "",
                f"{prefix}_category": "",
                f"{prefix}_heading": "",
                f"{prefix}_body": "",
            }
        return {
            f"{prefix}_factor_order": factor.order,
            f"{prefix}_category": factor.category or "",
            f"{prefix}_heading": factor.heading,
            f"{prefix}_body": factor.body,
        }

    @staticmethod
    def _validate_annotators(annotators: Sequence[str]) -> list[str]:
        cleaned = [annotator.strip() for annotator in annotators]
        if not cleaned or any(not annotator for annotator in cleaned):
            raise ValueError("Annotator names must not be empty")
        slugs = [AnnualRiskTransitionCalibrationSampler._slug(name) for name in cleaned]
        if len(set(slugs)) != len(slugs):
            raise ValueError("Annotator names must have unique slugs")
        return cleaned

    @staticmethod
    def _slug(value: str) -> str:
        return "_".join(value.casefold().split())

    @staticmethod
    def _digest(value: str) -> str:
        return hashlib.sha256(value.encode("utf-8")).hexdigest()

    @staticmethod
    def _portable(path: Path) -> str:
        resolved = path.resolve()
        project_root = Path.cwd().resolve()
        try:
            return resolved.relative_to(project_root).as_posix()
        except ValueError:
            return path.as_posix()

    @staticmethod
    def _file_sha256(path: Path) -> str:
        return file_sha256(path)

    @classmethod
    def _write_csv(cls, path: Path, rows: Iterable[dict[str, object]]) -> None:
        write_csv(path, list(cls.annotation_fields), rows)

    @staticmethod
    def _write_json(path: Path, payload: dict[str, object]) -> None:
        write_json(path, payload)

    @classmethod
    def _protect_output(cls, path: Path, *, expected_reviewer: str) -> None:
        if not path.exists():
            return
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            review_status = str(row.get("review_status", "")).strip()
            if review_status not in {"", "pending"}:
                raise FileExistsError(f"Refusing to overwrite annotated file: {path}")
            if any(
                str(row.get(field, "")).strip()
                for field in cls.editable_fields
                if field not in {"review_status", "reviewer"}
            ):
                raise FileExistsError(f"Refusing to overwrite annotated file: {path}")
            reviewer = str(row.get("reviewer", "")).strip()
            if reviewer != expected_reviewer:
                raise FileExistsError(
                    f"Refusing to overwrite {path}: unexpected reviewer {reviewer!r}"
                )
