"""Build the train-only development set used to close the information-loss definition.

The set enriches the factors most likely to lose information between consecutive
10-K filings (removed factors, removed experienced-event language, large body
contractions, dropped figures or proper nouns) and adds unchanged controls. It
reuses the corpus dry-run report, the cached filings and the calibration sampler,
so transition ids match the rest of the annotation pipeline.

Strata are written only as aggregate counts: per-row machine signals stay out of
the annotation CSVs so annotators are not anchored. Rerunning the script with the
same seed and extraction version reproduces the selection.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import warnings
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from bs4 import XMLParsedAsHTMLWarning

from src.data_extraction.edgar_crawler_adapter import extract_item_with_edgar_crawler
from src.features.annual_risk_transition import (
    AnnualRiskTransitionBuilder,
    RiskFactorChange,
)
from src.features.annual_risk_transition_calibration import (
    AnnualRiskTransitionCalibrationSampler,
    CalibrationTransitionSource,
)
from src.features.annual_risk_transition_validation import (
    LoadedAnnualRiskSnapshot,
    LocalAnnualFilingInput,
    LocalAnnualRiskSnapshotLoader,
)
from src.text_analysis.risk_factors import RiskFactor


DEFAULT_REPORT = Path("output/annual_risk_transitions/corpus/b80af62d6785/dry_run_report.json")
DEFAULT_PILOT = Path("risk-transition-calibration/v2/annual_risk_transition_pilot_24.csv")
DEFAULT_OUTPUT_DIR = Path("risk-transition-calibration/information-loss-dev-v0")
DEFAULT_WORK_DIR = Path("tmp/annual_risk_transition_corpus")
DEFAULT_SINCE = "2019-01-01"
ITEM_1C_REQUIRED_FROM = "2023-12-15"

# Processed in this order; a factor is selected for the first stratum it fills.
DEFAULT_STRATUM_TARGETS = {
    "removed_factor": 7,
    "occurred_fact_dropped": 4,
    "body_contraction": 6,
    "specifics_dropped": 5,
    "control_unchanged": 8,
}
CONTRACTION_THRESHOLD = -0.20
MIN_DROPPED_SPECIFICS = 3

LOSS_ANNOTATION_FIELDS = (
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
    "current_item_1a_file",
    "prior_document",
    "current_document",
    "review_status",
    "loss_label",
    "loss_types",
    "not_loss_reason",
    "evidence_prior",
    "evidence_current",
    "confidence",
    "reviewer",
    "notes",
)
LOSS_EDITABLE_FIELDS = (
    "review_status",
    "loss_label",
    "loss_types",
    "not_loss_reason",
    "evidence_prior",
    "evidence_current",
    "confidence",
    "reviewer",
    "notes",
)


class SpecificTokenExtractor:
    """Figures and capitalised words a reader could use to locate a risk exposure."""

    _SENTENCE = re.compile(r"(?<=[.!?;:])\s+|\n+")
    _NUMBER = re.compile(r"\$?\d[\d,]*(?:\.\d+)?%?")
    _PROPER = re.compile(r"^[A-Z][A-Za-z&'’.-]*[A-Za-z]$")
    _STOPWORDS = frozenset(
        "We Our The This These Those Any Such If In As For Even However Additionally "
        "Further Furthermore Also Some Many Other Certain Company Item Risk Factors "
        # Cross-references ("Part II, Item 1A of Form 10-Q", "Note 8") and dates.
        "Form Part Note Notes Annual Report Quarterly January February March April May June "
        "July August September October November December".split()
    )

    def extract(self, text: str) -> set[str]:
        tokens: set[str] = set()
        for sentence in self._SENTENCE.split(text):
            words = [word.strip("()[],;:\"“”•") for word in sentence.split()]
            for position, word in enumerate(words):
                if self._is_figure(word):
                    tokens.add(word.rstrip(".,"))
                elif position > 0 and self._PROPER.match(word) and word not in self._STOPWORDS:
                    tokens.add(word)
        return tokens

    def _is_figure(self, word: str) -> bool:
        cleaned = word.rstrip(".,")
        if not self._NUMBER.fullmatch(cleaned):
            return False
        # Bare years change every filing, and small bare integers are mostly
        # cross-references ("Note 8", "Part II"); both would flood the stratum.
        return not (cleaned.isdigit() and (int(cleaned) < 100 or 1990 <= int(cleaned) <= 2039))


@dataclass
class _LossCandidate:
    transition_id: str
    ticker: str
    pair_key: str
    strata: tuple[str, ...]
    row: dict[str, object]


@dataclass
class CorpusTrainSources:
    """Rebuild accepted train transitions of the corpus dry run from cached filings."""

    report_path: Path = DEFAULT_REPORT
    work_dir: Path = DEFAULT_WORK_DIR
    since: str = DEFAULT_SINCE
    item_1a_dir: Path = DEFAULT_OUTPUT_DIR / "current_item_1a"
    loader: LocalAnnualRiskSnapshotLoader = field(init=False)
    builder: AnnualRiskTransitionBuilder = field(default_factory=AnnualRiskTransitionBuilder)

    def __post_init__(self) -> None:
        self.loader = LocalAnnualRiskSnapshotLoader(work_dir=self.work_dir)

    def load(self) -> tuple[str, list[CalibrationTransitionSource]]:
        report = json.loads(Path(self.report_path).read_text(encoding="utf-8"))
        filings = {
            (company["ticker"], filing["accession_number"]): filing
            for company in report["companies"]
            for filing in company["filings"]
        }
        sources = []
        for pair in report["pairs"]:
            if pair["split"] != "train" or pair["status"] != "accepted":
                continue
            if pair["prior_report_date"] < self.since:
                continue
            prior = self._snapshot(pair["ticker"], filings[(pair["ticker"], pair["prior_accession_number"])])
            current = self._snapshot(pair["ticker"], filings[(pair["ticker"], pair["current_accession_number"])])
            transition = self.builder.build(prior.snapshot, current.snapshot)
            sources.append(
                CalibrationTransitionSource(
                    transition=transition,
                    split_stage="train",
                    source_transition_json=Path(self.report_path).as_posix(),
                    factor_index=self._item_1a_path(pair).as_posix(),
                    prior_document=filings[(pair["ticker"], pair["prior_accession_number"])]["document"],
                    current_document=filings[(pair["ticker"], pair["current_accession_number"])]["document"],
                )
            )
        return report["extraction_version"], sources

    def write_current_item_1a(self, source: CalibrationTransitionSource) -> Path:
        """Write every current-year factor (plus Item 1C when required) for full-section search."""
        transition = source.transition
        current = transition.current_metadata
        path = Path(source.factor_index)
        lines = [
            f"# {current.ticker} · 10-K del ejercicio cerrado el {current.report_date}",
            "",
            "Item 1A completo del año *t* (segmentado). Úsalo para buscar el contenido del "
            "factor de *t-1* fuera del factor emparejado.",
            "",
        ]
        snapshot = self._snapshot_for(source)
        for factor in snapshot.snapshot.factors:
            lines += [f"## [{factor.order}] {factor.heading}", ""]
            if factor.category:
                lines += [f"*Categoría: {factor.category}*", ""]
            lines += [factor.body, ""]
        if current.report_date >= ITEM_1C_REQUIRED_FROM:
            lines += ["# Item 1C. Cybersecurity", "", self._item_1c(source), ""]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines), encoding="utf-8")
        return path

    def _snapshot(self, ticker: str, filing: dict) -> LoadedAnnualRiskSnapshot:
        return self.loader.load(
            LocalAnnualFilingInput(
                html_path=Path(filing["document"]),
                filing_date=filing["filing_date"],
                accession_number=filing["accession_number"],
                report_date=filing["report_date"],
                cik=filing["cik"],
            ),
            company_key=ticker,
            ticker=ticker,
        )

    def _snapshot_for(self, source: CalibrationTransitionSource) -> LoadedAnnualRiskSnapshot:
        current = source.transition.current_metadata
        return self._snapshot(
            source.transition.company_key,
            {
                "document": source.current_document,
                "filing_date": current.filing_date,
                "accession_number": current.accession_number,
                "report_date": current.report_date,
                "cik": current.cik,
            },
        )

    def _item_1c(self, source: CalibrationTransitionSource) -> str:
        html = Path(source.current_document).read_text(encoding="utf-8")
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
                return extract_item_with_edgar_crawler(
                    metadata=source.transition.current_metadata,
                    filing_html=html,
                    item="1C",
                    cache_dir=self.work_dir,
                ).strip()
        except Exception as error:  # noqa: BLE001 - annotators must see the gap
            return f"(No se pudo extraer el Item 1C automáticamente: {type(error).__name__}. Consultar current_document.)"

    def _item_1a_path(self, pair: dict) -> Path:
        return self.item_1a_dir / (
            f"{pair['ticker']}_{pair['prior_report_date'][:4]}_{pair['current_report_date'][:4]}.md"
        )


class InformationLossDevSetSampler(AnnualRiskTransitionCalibrationSampler):
    """Stratified, seeded and blind sample of prior-year factors for the loss definition."""

    ALGORITHM_VERSION = "information_loss_enriched_seeded_v0"
    annotation_fields = LOSS_ANNOTATION_FIELDS
    editable_fields = LOSS_EDITABLE_FIELDS

    def __init__(
        self,
        *,
        seed: str = "information-loss-definition-dev-v0",
        stratum_targets: dict[str, int] | None = None,
        excluded_prior_factors: set[tuple[str, str, str]] | None = None,
        specifics: SpecificTokenExtractor | None = None,
    ) -> None:
        super().__init__(seed=seed, category_targets={})
        self.stratum_targets = dict(stratum_targets or DEFAULT_STRATUM_TARGETS)
        self.excluded = excluded_prior_factors or set()
        self.specifics = specifics or SpecificTokenExtractor()

    @staticmethod
    def pilot_exclusions(path: Path) -> set[tuple[str, str, str]]:
        """Prior-year factors the team already read in the pilot."""
        with Path(path).open(newline="", encoding="utf-8") as stream:
            return {
                (row["ticker"], row["prior_accession_number"], _normal(row["prior_heading"]))
                for row in csv.DictReader(stream)
                if row["prior_heading"].strip()
            }

    def build_dev_set(
        self,
        *,
        sources: Sequence[CalibrationTransitionSource],
        output_dir: Path,
        annotators: Sequence[str],
        extraction_version: str,
        write_item_1a,
    ) -> dict[str, object]:
        annotator_names = self._validate_annotators(annotators)
        candidates, excluded = self._loss_candidates(sources)
        selected = self._select_strata(candidates)
        ordered = sorted(
            selected,
            key=lambda item: self._digest(f"{self.seed}|final-order|{item[0].transition_id}"),
        )
        used_sources = {str(item[0].row["current_item_1a_file"]): None for item in ordered}
        for source in sources:
            if source.factor_index in used_sources:
                write_item_1a(source)

        base_rows = [
            {**candidate.row, "review_order": order, "review_status": "pending"}
            for order, (candidate, _) in enumerate(ordered, start=1)
        ]
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = "information_loss_dev_set"
        base_path = output_dir / f"{stem}.csv"
        self._protect_output(base_path, expected_reviewer="")
        self._write_csv(base_path, base_rows)
        annotator_artifacts = {}
        for annotator in annotator_names:
            slug = self._slug(annotator)
            path = output_dir / f"{stem}_{slug}.csv"
            self._protect_output(path, expected_reviewer=annotator)
            self._write_csv(path, [{**row, "reviewer": annotator} for row in base_rows])
            annotator_artifacts[slug] = {
                "reviewer": annotator,
                "path": self._portable(path),
                "sha256": self._file_sha256(path),
            }

        manifest = {
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "purpose": "information_loss_definition_development",
            "definition_draft": "reports/definicion_perdida_informacion_borrador_2026-12-18.md",
            "algorithm": self.ALGORITHM_VERSION,
            "seed": self.seed,
            "extraction_version": extraction_version,
            "sample_size": len(base_rows),
            "blind_annotation": {
                "automatic_change_type_in_annotation_csv": False,
                "selection_stratum_in_annotation_csv": False,
                "automatic_similarity_scores_in_annotation_csv": False,
                "news_evidence_allowed": False,
            },
            "split_policy": {"included_splits": ["train"], "excluded_from_final_evaluation": True},
            "selection_design": {
                "unit": "prior-year (t-1) risk factor",
                "pairs": f"accepted train pairs with prior fiscal year ending on or after {DEFAULT_SINCE}",
                "pilot_24_prior_factors_excluded": excluded,
                "target_by_stratum": self.stratum_targets,
                "stratum_rules": {
                    "removed_factor": "prior factor without lexical counterpart",
                    "occurred_fact_dropped": "classifier signal experiential_language_removed",
                    "body_contraction": f"relative word-count delta <= {CONTRACTION_THRESHOLD}",
                    "specifics_dropped": f">= {MIN_DROPPED_SPECIFICS} figures or capitalised words of t-1 absent from the matched t factor",
                    "control_unchanged": "automatic change type unchanged or editorial",
                },
                "balancing": "within each stratum, prefer the least represented company and pair, then a seeded SHA-256 rank",
                "final_order": "seeded SHA-256 rank independent of stratum",
            },
            "counts": {
                "candidates_by_stratum": dict(sorted(Counter(s for c in candidates for s in c.strata).items())),
                "by_selection_stratum": dict(sorted(Counter(s for _, s in ordered).items())),
                "by_company": dict(sorted(Counter(c.ticker for c, _ in ordered).items())),
                "by_comparison_scope": dict(sorted(Counter(str(c.row["comparison_scope"]) for c, _ in ordered).items())),
                "distinct_pairs": len({c.pair_key for c, _ in ordered}),
            },
            "artifacts": {
                "base": {"path": self._portable(base_path), "sha256": self._file_sha256(base_path)},
                "annotators": annotator_artifacts,
                "current_item_1a_files": sorted(used_sources),
            },
            "rows": [
                {"review_order": row["review_order"], "transition_id": row["transition_id"], "company": row["company"]}
                for row in base_rows
            ],
        }
        manifest_path = output_dir / f"{stem}_manifest.json"
        self._write_json(manifest_path, manifest)
        return manifest

    # --- candidates ------------------------------------------------------------

    def _loss_candidates(
        self, sources: Sequence[CalibrationTransitionSource]
    ) -> tuple[list[_LossCandidate], int]:
        candidates: list[_LossCandidate] = []
        excluded = 0
        for source in sources:
            common = self._common_row(source)
            common["current_item_1a_file"] = common.pop("factor_index")
            pair_key = f"{common['ticker']}|{common['prior_accession_number']}"
            transition = source.transition
            entries: list[tuple[RiskFactor, dict[str, object], tuple[str, ...]]] = []
            for factor in transition.removed:
                row = self._unmatched_row(common, factor, change_type="removed")
                entries.append((factor, row, ("removed_factor",)))
            for change in transition.matched:
                entries.append((change.prior, self._matched_row(common, change), self._strata(change)))
            for prior, row, strata in entries:
                key = (str(common["ticker"]), str(common["prior_accession_number"]), _normal(prior.heading))
                if key in self.excluded:
                    excluded += 1
                    continue
                if strata:
                    candidates.append(
                        _LossCandidate(str(row["transition_id"]), str(common["ticker"]), pair_key, strata, row)
                    )
        return candidates, excluded

    def _strata(self, change: RiskFactorChange) -> tuple[str, ...]:
        strata = []
        if "experiential_language_removed" in change.classification.signals:
            strata.append("occurred_fact_dropped")
        delta = change.relative_word_count_delta
        if delta is not None and delta <= CONTRACTION_THRESHOLD:
            strata.append("body_contraction")
        dropped = self.specifics.extract(change.prior.text) - self.specifics.extract(change.current.text)
        if len(dropped) >= MIN_DROPPED_SPECIFICS:
            strata.append("specifics_dropped")
        if not strata and change.change_type in {"unchanged", "editorial"}:
            strata.append("control_unchanged")
        return tuple(strata)

    def _select_strata(
        self, candidates: Sequence[_LossCandidate]
    ) -> list[tuple[_LossCandidate, str]]:
        selected: list[tuple[_LossCandidate, str]] = []
        taken: set[str] = set()
        companies: Counter[str] = Counter()
        pairs: Counter[str] = Counter()
        for stratum, target in self.stratum_targets.items():
            pool = [c for c in candidates if stratum in c.strata]
            for _ in range(target):
                available = [c for c in pool if c.transition_id not in taken]
                if not available:
                    break
                best = min(
                    available,
                    key=lambda c: (
                        companies[c.ticker],
                        pairs[c.pair_key],
                        self._digest(f"{self.seed}|{stratum}|{c.transition_id}"),
                    ),
                )
                taken.add(best.transition_id)
                companies[best.ticker] += 1
                pairs[best.pair_key] += 1
                selected.append((best, stratum))
        return selected


def _normal(value: str) -> str:
    return " ".join(value.casefold().split())


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--pilot", type=Path, default=DEFAULT_PILOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--since", default=DEFAULT_SINCE)
    parser.add_argument("--annotators", nargs="+", default=["Higinio", "Hugo", "Javi"])
    args = parser.parse_args(argv)

    loader = CorpusTrainSources(
        report_path=args.report,
        work_dir=args.work_dir,
        since=args.since,
        item_1a_dir=args.output_dir / "current_item_1a",
    )
    version, sources = loader.load()
    sampler = InformationLossDevSetSampler(
        excluded_prior_factors=InformationLossDevSetSampler.pilot_exclusions(args.pilot),
    )
    manifest = sampler.build_dev_set(
        sources=sources,
        output_dir=args.output_dir,
        annotators=args.annotators,
        extraction_version=version,
        write_item_1a=loader.write_current_item_1a,
    )
    print(json.dumps(manifest["counts"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
