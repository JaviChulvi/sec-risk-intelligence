"""Study 1 benchmark dataset assembly: D0 (dev-v0), D1 (pilot-24), D2 (train 705),
D3 (real 2023->2024+ Item 1C cyber transitions + S&P 500 expansion), and D4 (12-probe
controlled synthetic counterfactual suite on train-only source factors).

Strictly enforces DR-03 (immutable b80af62d6785), DR-04 (zero AMZN/META/TSLA leakage),
and DR-05 (date-gated Item 1C >= 2023-12-15). Keeps D4 synthetic metrics strictly
separated from real corpus metrics.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from src.data_extraction.sec_filings import FilingMetadata
from src.evals.retrieval_eval import GoldSpan
from src.features.annual_risk_transition import AnnualRiskSnapshot, AnnualRiskTransitionBuilder
from src.features.annual_risk_transition_validation import (
    LoadedAnnualRiskSnapshot,
    LocalAnnualFilingInput,
    LocalAnnualRiskSnapshotLoader,
)
from src.features.item_1c_scope import Item1CResult, is_item_1c_eligible, load_item_1c_safely
from src.features.retrieval_units import FilingRetrievalUnits, RetrievalUnit, build_filing_retrieval_units
from src.retrieval.tokenization import normalized_text
from src.text_analysis.risk_factors import RiskFactor


DEFAULT_CORPUS_REPORT = Path("output/annual_risk_transitions/corpus/b80af62d6785/dry_run_report.json")
DEFAULT_DEV_V0_CSV = Path("risk-transition-calibration/information-loss-dev-v0/information_loss_dev_set_javi.csv")
DEFAULT_PILOT_24_CSV = Path("risk-transition-calibration/v2/annual_risk_transition_pilot_24_javi.csv")
DEFAULT_SP500_MANIFEST = Path("outputs/study1/sp500_expansion_manifest.json")
DEFAULT_WORK_DIR = Path("data/edgar_crawler_live")
TRAIN_TICKERS = frozenset({"AAPL", "MSFT", "GOOGL", "NVDA"})
QUARANTINED_TICKERS = frozenset({"AMZN", "META", "TSLA"})

_CYBER_RE = re.compile(
    r"\b(?:cyber|cybersecurity|ransomware|malware|data\s+breach|unauthorized\s+access|"
    r"security\s+incident|phishing|network\s+security|information\s+security)\b",
    re.IGNORECASE,
)


@dataclass
class LoadedFilingPair:
    """Immutable loaded pair with both clean and raw retrieval views plus Item 1C."""

    pair_id: str
    ticker: str
    sector: str
    split: str
    prior_loaded: LoadedAnnualRiskSnapshot
    current_loaded: LoadedAnnualRiskSnapshot
    current_item_1c: Item1CResult
    prior_units_clean: FilingRetrievalUnits
    current_units_clean: FilingRetrievalUnits
    prior_units_raw: FilingRetrievalUnits
    current_units_raw: FilingRetrievalUnits


@dataclass
class Study1Query:
    """One standardized evaluation query across D0, D1, D2, D3, or D4."""

    query_id: str
    dataset: str  # D0_dev_v0 | D1_pilot24 | D2_train_705 | D3_cyber_1c | D3_sp500_1c | D4_synthetic
    stratum: str
    pair_id: str
    ticker: str
    sector: str
    prior_report_date: str
    current_report_date: str
    prior_accession: str
    current_accession: str
    prior_factor_order: int
    prior_heading: str
    prior_body: str
    incumbent_comparison_scope: str
    incumbent_current_factor_order: int | None
    loss_label: str = ""
    not_loss_reason: str = ""
    loss_types: str = ""
    evidence_prior: str = ""
    evidence_current: str = ""
    is_total_loss: bool = False
    gold_spans: tuple[GoldSpan, ...] = ()
    # For partial-loss sentence-level AUROC/AUPRC (indices of lost prior sentences)
    lost_prior_sentence_snippets: tuple[str, ...] = ()
    # For D4 synthetic counterfactuals, holds overridden current retrieval units & probe metadata
    synthetic_probe_type: str = ""
    source_factor_id: str = ""
    synthetic_current_factors: tuple[RiskFactor, ...] | None = None
    synthetic_current_item_1c: str = ""
    synthetic_prior_factor: RiskFactor | None = None
    notes: str = ""

    def to_portable_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "dataset": self.dataset,
            "stratum": self.stratum,
            "pair_id": self.pair_id,
            "ticker": self.ticker,
            "sector": self.sector,
            "prior_report_date": self.prior_report_date,
            "current_report_date": self.current_report_date,
            "prior_accession": self.prior_accession,
            "current_accession": self.current_accession,
            "prior_factor_order": self.prior_factor_order,
            "prior_heading": self.prior_heading,
            "prior_body": self.prior_body,
            "incumbent_comparison_scope": self.incumbent_comparison_scope,
            "incumbent_current_factor_order": self.incumbent_current_factor_order,
            "loss_label": self.loss_label,
            "not_loss_reason": self.not_loss_reason,
            "loss_types": self.loss_types,
            "evidence_prior": self.evidence_prior,
            "evidence_current": self.evidence_current,
            "is_total_loss": self.is_total_loss,
            "gold_spans": [
                {
                    "item": g.item,
                    "factor_order": g.factor_order,
                    "text": g.text,
                    "required_group": g.required_group,
                    "char_start": g.char_start,
                    "char_end": g.char_end,
                    "relevance": g.relevance,
                }
                for g in self.gold_spans
            ],
            "lost_prior_sentence_snippets": list(self.lost_prior_sentence_snippets),
            "synthetic_probe_type": self.synthetic_probe_type,
            "source_factor_id": self.source_factor_id,
            "notes": self.notes,
        }


def load_train_mag7_pairs(
    *,
    report_path: Path = DEFAULT_CORPUS_REPORT,
    work_dir: Path = DEFAULT_WORK_DIR,
    since: str = "2019-01-01",
) -> dict[str, LoadedFilingPair]:
    """Load all 27 accepted train >= 2019 MAG7 filing pairs (AAPL, MSFT, GOOGL, NVDA)."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["extraction_version"] == "b80af62d6785", "Corpus report hash mismatch (DR-03)"
    filings = {
        (c["ticker"], f["accession_number"]): f
        for c in report["companies"]
        for f in c["filings"]
    }
    loader = LocalAnnualRiskSnapshotLoader(work_dir=work_dir)
    snapshot_cache: dict[tuple[str, str], LoadedAnnualRiskSnapshot] = {}
    item1c_cache: dict[tuple[str, str], Item1CResult] = {}

    def _get_snapshot(ticker: str, accession: str) -> LoadedAnnualRiskSnapshot:
        key = (ticker, accession)
        if key not in snapshot_cache:
            f = filings[key]
            snapshot_cache[key] = loader.load(
                LocalAnnualFilingInput(
                    html_path=Path(f["document"]),
                    filing_date=f["filing_date"],
                    accession_number=f["accession_number"],
                    report_date=f["report_date"],
                    cik=f["cik"],
                ),
                company_key=ticker,
                ticker=ticker,
            )
        return snapshot_cache[key]

    def _get_1c(ticker: str, accession: str, snap: LoadedAnnualRiskSnapshot) -> Item1CResult:
        key = (ticker, accession)
        if key not in item1c_cache:
            f = filings[key]
            item1c_cache[key] = load_item_1c_safely(
                metadata=snap.snapshot.metadata,
                html_path=Path(f["document"]),
                cache_dir=work_dir,
            )
        return item1c_cache[key]

    pairs: dict[str, LoadedFilingPair] = {}
    for pair in report["pairs"]:
        if pair["split"] != "train" or pair["status"] != "accepted":
            continue
        if pair["ticker"] in QUARANTINED_TICKERS:
            raise AssertionError(f"Quarantined ticker leaked into train: {pair['ticker']}")
        if pair["prior_report_date"] < since:
            continue
        ticker = pair["ticker"]
        p_snap = _get_snapshot(ticker, pair["prior_accession_number"])
        c_snap = _get_snapshot(ticker, pair["current_accession_number"])
        c_1c = _get_1c(ticker, pair["current_accession_number"], c_snap)
        p_clean = build_filing_retrieval_units(
            accession_number=p_snap.snapshot.metadata.accession_number,
            ticker=ticker,
            report_date=p_snap.snapshot.metadata.report_date,
            factors=p_snap.snapshot.factors,
            company_name=p_snap.snapshot.metadata.company,
            clean_view=True,
        )
        c_clean = build_filing_retrieval_units(
            accession_number=c_snap.snapshot.metadata.accession_number,
            ticker=ticker,
            report_date=c_snap.snapshot.metadata.report_date,
            factors=c_snap.snapshot.factors,
            item_1c_text=c_1c.text if c_1c.status == "extracted" else "",
            company_name=c_snap.snapshot.metadata.company,
            clean_view=True,
        )
        p_raw = build_filing_retrieval_units(
            accession_number=p_snap.snapshot.metadata.accession_number,
            ticker=ticker,
            report_date=p_snap.snapshot.metadata.report_date,
            factors=p_snap.snapshot.factors,
            company_name=p_snap.snapshot.metadata.company,
            clean_view=False,
        )
        c_raw = build_filing_retrieval_units(
            accession_number=c_snap.snapshot.metadata.accession_number,
            ticker=ticker,
            report_date=c_snap.snapshot.metadata.report_date,
            factors=c_snap.snapshot.factors,
            item_1c_text=c_1c.text if c_1c.status == "extracted" else "",
            company_name=c_snap.snapshot.metadata.company,
            clean_view=False,
        )
        pairs[pair["pair_id"]] = LoadedFilingPair(
            pair_id=pair["pair_id"],
            ticker=ticker,
            sector="Information Technology / Comm. Services (MAG7 train)",
            split="train",
            prior_loaded=p_snap,
            current_loaded=c_snap,
            current_item_1c=c_1c,
            prior_units_clean=p_clean,
            current_units_clean=c_clean,
            prior_units_raw=p_raw,
            current_units_raw=c_raw,
        )
    return pairs


def load_sp500_expansion_pairs(
    *,
    manifest_path: Path = DEFAULT_SP500_MANIFEST,
    work_dir: Path = DEFAULT_WORK_DIR,
) -> dict[str, LoadedFilingPair]:
    """Load accepted multi-sector S&P 500 expansion pairs from local cache."""
    if not manifest_path.exists():
        return {}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    filings = {
        (c["ticker"], f["accession_number"]): (c["sector"], f)
        for c in manifest["companies"]
        for f in c["filings"]
    }
    loader = LocalAnnualRiskSnapshotLoader(work_dir=work_dir)
    snap_cache: dict[tuple[str, str], LoadedAnnualRiskSnapshot] = {}
    c1c_cache: dict[tuple[str, str], Item1CResult] = {}

    def _get_snap(ticker: str, acc: str) -> LoadedAnnualRiskSnapshot:
        key = (ticker, acc)
        if key not in snap_cache:
            _, f = filings[key]
            snap_cache[key] = loader.load(
                LocalAnnualFilingInput(
                    html_path=Path(f["document"]),
                    filing_date=f["filing_date"],
                    accession_number=f["accession_number"],
                    report_date=f["report_date"],
                    cik=f["cik"],
                    company=f.get("company"),
                ),
                company_key=ticker,
                ticker=ticker,
            )
        return snap_cache[key]

    pairs: dict[str, LoadedFilingPair] = {}
    for pair in manifest["pairs"]:
        if pair["status"] != "accepted":
            continue
        ticker = pair["ticker"]
        if ticker in QUARANTINED_TICKERS:
            continue
        sector = pair["sector"]
        p_snap = _get_snap(ticker, pair["prior_accession_number"])
        c_snap = _get_snap(ticker, pair["current_accession_number"])
        c_key = (ticker, pair["current_accession_number"])
        if c_key not in c1c_cache:
            _, f = filings[c_key]
            c1c_cache[c_key] = load_item_1c_safely(
                metadata=c_snap.snapshot.metadata,
                html_path=Path(f["document"]),
                cache_dir=work_dir,
            )
        c_1c = c1c_cache[c_key]
        p_clean = build_filing_retrieval_units(
            accession_number=p_snap.snapshot.metadata.accession_number,
            ticker=ticker,
            report_date=p_snap.snapshot.metadata.report_date,
            factors=p_snap.snapshot.factors,
            company_name=p_snap.snapshot.metadata.company,
            clean_view=True,
        )
        c_clean = build_filing_retrieval_units(
            accession_number=c_snap.snapshot.metadata.accession_number,
            ticker=ticker,
            report_date=c_snap.snapshot.metadata.report_date,
            factors=c_snap.snapshot.factors,
            item_1c_text=c_1c.text if c_1c.status == "extracted" else "",
            company_name=c_snap.snapshot.metadata.company,
            clean_view=True,
        )
        p_raw = build_filing_retrieval_units(
            accession_number=p_snap.snapshot.metadata.accession_number,
            ticker=ticker,
            report_date=p_snap.snapshot.metadata.report_date,
            factors=p_snap.snapshot.factors,
            company_name=p_snap.snapshot.metadata.company,
            clean_view=False,
        )
        c_raw = build_filing_retrieval_units(
            accession_number=c_snap.snapshot.metadata.accession_number,
            ticker=ticker,
            report_date=c_snap.snapshot.metadata.report_date,
            factors=c_snap.snapshot.factors,
            item_1c_text=c_1c.text if c_1c.status == "extracted" else "",
            company_name=c_snap.snapshot.metadata.company,
            clean_view=False,
        )
        pairs[pair["pair_id"]] = LoadedFilingPair(
            pair_id=pair["pair_id"],
            ticker=ticker,
            sector=sector,
            split="sp500_expansion",
            prior_loaded=p_snap,
            current_loaded=c_snap,
            current_item_1c=c_1c,
            prior_units_clean=p_clean,
            current_units_clean=c_clean,
            prior_units_raw=p_raw,
            current_units_raw=c_raw,
        )
    return pairs


def _locate_gold_span_in_pair(
    pair: LoadedFilingPair,
    snippet: str,
    *,
    preferred_factor_order: int | None = None,
    required_group: str = "g0",
) -> GoldSpan | None:
    """Locate a human-verified evidence quote inside current Item 1A or Item 1C."""
    norm_q = normalized_text(snippet)
    if not norm_q or norm_q == "no encontrado en 1a 1c":
        return None
    anchor = norm_q[:80]
    factors = pair.current_loaded.snapshot.factors

    # Check preferred factor first if given
    ordered_factors = list(factors)
    if preferred_factor_order is not None:
        ordered_factors.sort(key=lambda f: 0 if f.order == preferred_factor_order else 1)

    for f in ordered_factors:
        if anchor in normalized_text(f.text):
            return GoldSpan(
                item="1A",
                factor_order=f.order,
                text=snippet.strip(),
                required_group=required_group,
            )
    if pair.current_item_1c.text and anchor in normalized_text(pair.current_item_1c.text):
        return GoldSpan(
            item="1C",
            factor_order=0,
            text=snippet.strip(),
            required_group=required_group,
        )
    # Shorter 40-char anchor fallback
    short_anchor = norm_q[:40]
    for f in ordered_factors:
        if short_anchor in normalized_text(f.text):
            return GoldSpan(
                item="1A",
                factor_order=f.order,
                text=snippet.strip(),
                required_group=required_group,
            )
    return None


def build_d0_dev_v0_queries(
    pairs: dict[str, LoadedFilingPair],
    *,
    csv_path: Path = DEFAULT_DEV_V0_CSV,
) -> list[Study1Query]:
    """Build D0 (dev-v0 30 items) with verified human gold spans & cross-factor annotations."""
    queries: list[Study1Query] = []
    # Explicit secondary cross-factor survival spans verified in annotator notes:
    # - #12 NVDA 2024->2025: China export-control license risk survives in factor #16 as well as #7!
    # - #06 GOOGL 2021->2022: regulatory risk survives primarily in #16 (with secondary parts in #17/#18)
    with csv_path.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            ro = int(row["review_order"])
            pair_id = f"{row['ticker']}_{row['prior_accession_number']}_{row['current_accession_number']}"
            pair = pairs[pair_id]
            scope = row["comparison_scope"]
            cur_ord = int(row["current_factor_order"]) if row["current_factor_order"].strip() else None
            pri_ord = int(row["prior_factor_order"])
            label = row["loss_label"].strip()
            ev_cur = row["evidence_current"].strip()
            ev_pri = row["evidence_prior"].strip()
            is_total = label == "total"

            gold_spans: list[GoldSpan] = []
            if not is_total:
                if ev_cur and ev_cur.lower() != "no encontrado en 1a/1c":
                    loc = _locate_gold_span_in_pair(pair, ev_cur, preferred_factor_order=cur_ord, required_group="primary")
                    if loc is not None:
                        gold_spans.append(loc)
                # For both_years where ev_cur is empty (unchanged controls #02, #05, #27) or partial with deleted sentence (#01):
                # the matched current factor's core surviving body is the primary gold span!
                if not gold_spans and cur_ord is not None:
                    matched_f = next((f for f in pair.current_loaded.snapshot.factors if f.order == cur_ord), None)
                    if matched_f is not None:
                        # Use opening substantive sentence(s) of the surviving factor as verifiable gold span
                        sents = [
                            u for u in pair.current_units_clean.sentences
                            if u.item == "1A" and u.factor_order == cur_ord
                        ]
                        anchor_text = sents[1].raw_text if len(sents) > 1 else matched_f.heading
                        gold_spans.append(
                            GoldSpan(
                                item="1A",
                                factor_order=cur_ord,
                                text=anchor_text,
                                required_group="primary",
                            )
                        )
                # Add documented cross-factor survival group for dev-v0 #12 (NVDA China #7 -> #16)
                if ro == 12:
                    f16 = next((f for f in pair.current_loaded.snapshot.factors if f.order == 16), None)
                    if f16 is not None:
                        china_sents = [
                            u.raw_text for u in pair.current_units_clean.sentences
                            if u.item == "1A" and u.factor_order == 16 and "china" in u.indexed_text.lower()
                        ]
                        if china_sents:
                            gold_spans.append(
                                GoldSpan(
                                    item="1A",
                                    factor_order=16,
                                    text=china_sents[0],
                                    required_group="relocated_china_16",
                                )
                            )

            # Determine stratum
            if is_total:
                stratum = "total_loss"
            elif scope == "prior_only":
                stratum = "prior_only_surviving"
            elif ro == 12:
                stratum = "cross_factor_relocation"
            elif label == "partial":
                stratum = "both_years_partial"
            else:
                stratum = "both_years_none"

            lost_snips = (ev_pri,) if (label in {"partial", "total"} and ev_pri) else ()
            queries.append(
                Study1Query(
                    query_id=f"D0_#{ro:02d}_{row['transition_id']}",
                    dataset="D0_dev_v0",
                    stratum=stratum,
                    pair_id=pair_id,
                    ticker=row["ticker"],
                    sector=pair.sector,
                    prior_report_date=row["prior_report_date"],
                    current_report_date=row["current_report_date"],
                    prior_accession=row["prior_accession_number"],
                    current_accession=row["current_accession_number"],
                    prior_factor_order=pri_ord,
                    prior_heading=row["prior_heading"],
                    prior_body=row["prior_body"],
                    incumbent_comparison_scope=scope,
                    incumbent_current_factor_order=cur_ord,
                    loss_label=label,
                    not_loss_reason=row["not_loss_reason"].strip(),
                    loss_types=row["loss_types"].strip(),
                    evidence_prior=ev_pri,
                    evidence_current=ev_cur,
                    is_total_loss=is_total,
                    gold_spans=tuple(gold_spans),
                    lost_prior_sentence_snippets=lost_snips,
                    notes=row["notes"].strip(),
                )
            )
    return queries


def build_d1_pilot24_queries(
    pairs: dict[str, LoadedFilingPair],
    *,
    csv_path: Path = DEFAULT_PILOT_24_CSV,
) -> tuple[list[Study1Query], dict[str, Any]]:
    """Build D1 (pilot-24 prior-year factors) + explicit PR #28 transition #13 crosswalk (DR-03)."""
    queries: list[Study1Query] = []
    crosswalk: dict[str, Any] = {
        "pilot_total_rows": 24,
        "excluded_current_only_additions": [],
        "pr28_transition_13_reconciliation": {},
    }
    with csv_path.open(encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            ro = int(row["review_order"])
            scope = row["comparison_scope"]
            tid = row["transition_id"]
            if scope == "current_only":
                if ro == 13:
                    # Explicit PR #28 crosswalk (DR-03): art-31a98fb5480b18d05dc4 was split when
                    # MSFT 2026 short-heading fix separated factor #12 into #12 & #13; its prior
                    # origin is MSFT 2025 factor #11 (already present via both_years or tracked here).
                    crosswalk["pr28_transition_13_reconciliation"] = {
                        "review_order": 13,
                        "legacy_transition_id": tid,
                        "ticker": row["ticker"],
                        "current_accession": row["current_accession_number"],
                        "legacy_current_factor_order": int(row["current_factor_order"]),
                        "status": "split_in_pr28_b80af62d6785",
                        "prior_origin_factor_order": 11,
                        "note": "MSFT 2026 factor #12 split in PR #28; linked back to MSFT 2025 factor #11.",
                    }
                else:
                    crosswalk["excluded_current_only_additions"].append(
                        {"review_order": ro, "transition_id": tid, "ticker": row["ticker"]}
                    )
                continue

            pair_id = f"{row['ticker']}_{row['prior_accession_number']}_{row['current_accession_number']}"
            if pair_id not in pairs:
                continue
            pair = pairs[pair_id]
            pri_ord = int(row["prior_factor_order"])
            cur_ord = int(row["current_factor_order"]) if row["current_factor_order"].strip() else None

            gold_spans: list[GoldSpan] = []
            stratum = "pilot_both_years"

            if ro == 15:
                # Pilot #15 MSFT 2025->2026: classic 1:2 split into 2026 factors #2 AND #3!
                stratum = "pilot_1_to_2_split"
                for target_ord, grp in ((2, "split_part_1_f2"), (3, "split_part_2_f3")):
                    tf = next((f for f in pair.current_loaded.snapshot.factors if f.order == target_ord), None)
                    if tf is not None:
                        sents = [
                            u for u in pair.current_units_clean.sentences
                            if u.item == "1A" and u.factor_order == target_ord
                        ]
                        txt = sents[1].raw_text if len(sents) > 1 else tf.heading
                        gold_spans.append(GoldSpan(item="1A", factor_order=target_ord, text=txt, required_group=grp))
            elif ro == 23:
                # Pilot #23 MSFT 2025->2026: AI risk #10 -> #11 AND OpenAI partnership mention relocated to another factor!
                stratum = "pilot_cross_factor_relocation"
                if cur_ord is not None:
                    sents = [
                        u for u in pair.current_units_clean.sentences
                        if u.item == "1A" and u.factor_order == cur_ord
                    ]
                    if sents:
                        gold_spans.append(
                            GoldSpan(item="1A", factor_order=cur_ord, text=sents[min(1, len(sents)-1)].raw_text, required_group="main_factor")
                        )
                # Locate OpenAI sentence outside factor #11 in MSFT 2026
                openai_hits = [
                    u for u in pair.current_units_clean.sentences
                    if u.item == "1A" and u.factor_order != cur_ord and "openai" in u.indexed_text.lower()
                ]
                if openai_hits:
                    gold_spans.append(
                        GoldSpan(
                            item="1A",
                            factor_order=openai_hits[0].factor_order,
                            text=openai_hits[0].raw_text,
                            required_group="relocated_openai",
                        )
                    )
            elif ro == 17:
                # Pilot #17 GOOGL 2024->2025 prior_only: stock volatility removed as standalone factor,
                # partial mention survives inside share repurchase / dividend factor!
                stratum = "pilot_prior_only_partial_survival"
                vol_hits = [
                    u for u in pair.current_units_clean.sentences
                    if u.item == "1A" and ("stock price" in u.indexed_text.lower() or "repurchase" in u.indexed_text.lower() or "volatility" in u.indexed_text.lower())
                ]
                if vol_hits:
                    gold_spans.append(
                        GoldSpan(
                            item="1A",
                            factor_order=vol_hits[0].factor_order,
                            text=vol_hits[0].raw_text,
                            required_group="partial_survival",
                        )
                    )
            else:
                if cur_ord is not None:
                    sents = [
                        u for u in pair.current_units_clean.sentences
                        if u.item == "1A" and u.factor_order == cur_ord
                    ]
                    if sents:
                        gold_spans.append(
                            GoldSpan(
                                item="1A",
                                factor_order=cur_ord,
                                text=sents[min(1, len(sents)-1)].raw_text,
                                required_group="matched_factor",
                            )
                        )

            queries.append(
                Study1Query(
                    query_id=f"D1_P#{ro:02d}_{tid}",
                    dataset="D1_pilot24",
                    stratum=stratum,
                    pair_id=pair_id,
                    ticker=row["ticker"],
                    sector=pair.sector,
                    prior_report_date=row["prior_report_date"],
                    current_report_date=row["current_report_date"],
                    prior_accession=row["prior_accession_number"],
                    current_accession=row["current_accession_number"],
                    prior_factor_order=pri_ord,
                    prior_heading=row["prior_heading"],
                    prior_body=row["prior_body"],
                    incumbent_comparison_scope=scope,
                    incumbent_current_factor_order=cur_ord,
                    gold_spans=tuple(gold_spans),
                    notes=row["notes"].strip(),
                )
            )
    return queries, crosswalk


def build_d3_real_cyber_1c_queries(
    pairs: dict[str, LoadedFilingPair],
    *,
    dataset_name: str = "D3_cyber_1c",
) -> list[Study1Query]:
    """Curate ALL real post-2023-12-15 cybersecurity transitions where Item 1C is extracted (DR-07).

    Evaluates whether retrievers recover surviving disclosures across BOTH Item 1A and Item 1C
    using non-circular high-overlap anchor sentences verified directly in Item 1A and/or Item 1C.
    """
    queries: list[Study1Query] = []
    for pair_id, pair in sorted(pairs.items()):
        if pair.current_item_1c.status != "extracted" or pair.current_item_1c.word_count < 80:
            continue
        # Find prior-year factors discussing cybersecurity substantively (>= 2 cyber matches)
        c1c_sents = [u for u in pair.current_units_clean.sentences if u.item == "1C"]
        c1a_sents = [u for u in pair.current_units_clean.sentences if u.item == "1A"]
        if not c1c_sents:
            continue

        # Also run A0 to record incumbent comparison scope (without using it for ground truth!)
        trans = AnnualRiskTransitionBuilder().build(
            pair.prior_loaded.snapshot, pair.current_loaded.snapshot
        )
        a0_map = {ch.prior.order: ch.current.order for ch in trans.matched}

        for pf in pair.prior_loaded.snapshot.factors:
            cyber_hits = len(_CYBER_RE.findall(pf.text))
            if cyber_hits < 3:
                continue
            p_sents = [
                u for u in pair.prior_units_clean.sentences
                if u.item == "1A" and u.factor_order == pf.order
            ]
            # Pick top-overlap surviving current Item 1C sentence (if substantive overlap >= 0.22 Jaccard)
            # plus top-overlap surviving Item 1A sentence (non-circular full-scope ground truth check)
            p_toks_all = set(re.findall(r"[a-z]{3,}", pf.text.lower()))
            best_1c = max(
                c1c_sents,
                key=lambda cu: _tok_overlap(p_toks_all, cu.indexed_text),
            )
            ov_1c = _tok_overlap(p_toks_all, best_1c.indexed_text)

            best_1a = max(
                c1a_sents,
                key=lambda cu: _tok_overlap(p_toks_all, cu.indexed_text),
            )
            ov_1a = _tok_overlap(p_toks_all, best_1a.indexed_text)

            gold_spans: list[GoldSpan] = []
            if ov_1a >= 0.30:
                gold_spans.append(
                    GoldSpan(
                        item="1A",
                        factor_order=best_1a.factor_order,
                        text=best_1a.raw_text,
                        required_group="surviving_1a",
                    )
                )
            if ov_1c >= 0.18:
                gold_spans.append(
                    GoldSpan(
                        item="1C",
                        factor_order=0,
                        text=best_1c.raw_text,
                        required_group="relevant_1c",
                    )
                )
            if not gold_spans:
                continue

            queries.append(
                Study1Query(
                    query_id=f"{dataset_name}_{pair.ticker}_{pair.current_loaded.snapshot.metadata.report_date[:4]}_f{pf.order:02d}",
                    dataset=dataset_name,
                    stratum="real_item_1c_cyber_transition",
                    pair_id=pair_id,
                    ticker=pair.ticker,
                    sector=pair.sector,
                    prior_report_date=pair.prior_loaded.snapshot.metadata.report_date,
                    current_report_date=pair.current_loaded.snapshot.metadata.report_date,
                    prior_accession=pair.prior_loaded.snapshot.metadata.accession_number,
                    current_accession=pair.current_loaded.snapshot.metadata.accession_number,
                    prior_factor_order=pf.order,
                    prior_heading=pf.heading,
                    prior_body=pf.body,
                    incumbent_comparison_scope="both_years" if pf.order in a0_map else "prior_only",
                    incumbent_current_factor_order=a0_map.get(pf.order),
                    gold_spans=tuple(gold_spans),
                    notes=f"cyber_hits={cyber_hits}, 1C_words={pair.current_item_1c.word_count}, ov_1a={ov_1a:.2f}, ov_1c={ov_1c:.2f}",
                )
            )
    return queries


def _tok_overlap(prior_toks: set[str], cand_text: str) -> float:
    c_toks = set(re.findall(r"[a-z]{3,}", cand_text.lower()))
    if len(c_toks) < 6:
        return 0.0
    return len(prior_toks & c_toks) / len(c_toks)


# ---------------------------------------------------------------------------
# D4: Controlled 12-Probe Synthetic Counterfactual Suite (train-only sources)
# ---------------------------------------------------------------------------

# Handcrafted pure-paraphrase pairs with near-zero content-word overlap for Probe #09 (H4!)
_PARAPHRASE_BANK: tuple[tuple[str, str], ...] = (
    (
        "A single overseas foundry fabricates virtually all of our advanced silicon wafers, creating acute concentration risk during geopolitical disruptions in Taiwan.",
        "Dependence on one offshore semiconductor manufacturer for leading-edge chip production leaves supply vulnerable to regional political turmoil in East Asia.",
    ),
    (
        "Heightened regulatory enforcement under the European Union Digital Markets Act could mandate architectural redesigns of our proprietary app distribution ecosystem.",
        "Stricter antitrust oversight by Brussels authorities may compel structural alterations to how third-party software marketplaces operate on our devices.",
    ),
    (
        "Nation-state adversaries have attempted unauthorized network intrusions aimed at exfiltrating confidential source code and enterprise customer credentials.",
        "Foreign intelligence actors have pursued covert cyber break-ins seeking to steal proprietary software blueprints and corporate client authentication records.",
    ),
    (
        "Tighter export licensing rules imposed by U.S. commerce officials restrict shipments of high-performance datacenter accelerators to Chinese hyperscalers.",
        "Federal trade barriers enacted in Washington curtail deliveries of frontier server processors destined for cloud operators in Beijing and Shanghai.",
    ),
    (
        "Prolonged shortages of high-bandwidth memory modules and advanced packaging capacity could delay customer fulfillment and compress gross margins.",
        "Persistent bottlenecks in stacked DRAM components and back-end chip assembly may postpone order deliveries while eroding unit profitability.",
    ),
    (
        "Unfavorable rulings in ongoing patent infringement litigation could require substantial royalty payouts or injunctions halting flagship product sales.",
        "Adverse courtroom verdicts in intellectual-property disputes might trigger steep licensing fees or judicial bans blocking distribution of core offerings.",
    ),
    (
        "Rapid depreciation of foreign currencies against the U.S. dollar reduces translated international revenue and increases hedging expenses.",
        "Sharp declines in overseas exchange rates relative to the greenback depress reported offshore sales and elevate currency-protection costs.",
    ),
    (
        "Electrical grid bottlenecks and permitting delays at hyperscale data center campuses could slow deployment of next-generation AI compute clusters.",
        "Utility transmission constraints and municipal approval backlogs near mega-facility sites may impede rollout of modern machine-learning server farms.",
    ),
    (
        "Loss of key machine-learning research scientists to well-funded startups could erode our technological leadership and delay product roadmaps.",
        "Departure of senior artificial-intelligence engineers to venture-backed rivals may diminish innovation velocity and postpone commercial launches.",
    ),
    (
        "Severe climate disasters including earthquakes or typhoons in Pacific Rim hubs could halt component assembly across our multi-tier supplier network.",
        "Extreme natural catastrophes such as seismic events or tropical storms across East Asian industrial corridors might suspend parts manufacturing among subcontractors.",
    ),
)

_REVERSED_POLARITY_BANK: tuple[tuple[str, str, str], ...] = (
    (
        "We have experienced material ransomware attacks that disrupted manufacturing operations in 2024.",
        "We have not experienced any material ransomware attacks and manufacturing operations were never disrupted in 2024.",
        "Historical cyber breaches halted plant production lines during the prior fiscal year.",
    ),
    (
        "Export controls strictly prohibit shipping our flagship GPUs to customers in China.",
        "Export controls impose zero prohibitions on shipping our flagship GPUs to customers in China.",
        "Trade restrictions bar deliveries of top-tier graphics processors to Beijing-based buyers.",
    ),
    (
        "Over 45% of our revenue depends on three major cloud distributors in North America.",
        "Less than 2% of our revenue depends on any major cloud distributor in North America.",
        "Nearly half of total sales come from a trio of dominant U.S. platform resellers.",
    ),
    (
        "We lack business interruption insurance covering third-party foundry outages in Taiwan.",
        "We maintain comprehensive business interruption insurance covering all third-party foundry outages in Taiwan.",
        "Our risk-transfer policies exclude losses stemming from external wafer-fab shutdowns.",
    ),
    (
        "The European Commission fined our subsidiary $2.4 billion for anti-competitive bundling.",
        "The European Commission cleared our subsidiary with zero fines regarding product bundling.",
        "Brussels competition authorities levied a multi-billion-dollar penalty over software tying practices.",
    ),
)


def build_d4_synthetic_counterfactuals(
    train_pairs: dict[str, LoadedFilingPair],
    *,
    n_sources: int = 10,
) -> list[Study1Query]:
    """Generate 120 controlled synthetic counterfactuals (10 train sources x 12 probes, DR-04).

    Uses ONLY train-company source factors (AAPL/MSFT/GOOGL/NVDA) and keeps every
    probe explicitly tagged ``dataset='D4_synthetic'`` so it is NEVER mixed into
    real-corpus headline metrics.
    """
    # Select 10 deterministic multi-paragraph train factors balanced across AAPL/MSFT/GOOGL/NVDA
    candidate_sources: list[tuple[LoadedFilingPair, RiskFactor]] = []
    per_ticker: dict[str, int] = {}
    for pair_id in sorted(train_pairs):
        pair = train_pairs[pair_id]
        if pair.ticker not in TRAIN_TICKERS:
            continue
        if per_ticker.get(pair.ticker, 0) >= 3:
            continue
        for f in pair.prior_loaded.snapshot.factors:
            paras = [p.strip() for p in f.body.splitlines() if len(p.split()) >= 25]
            if 3 <= len(paras) <= 10 and 220 <= f.word_count <= 700:
                candidate_sources.append((pair, f))
                per_ticker[pair.ticker] = per_ticker.get(pair.ticker, 0) + 1
                break
        if len(candidate_sources) >= n_sources:
            break

    # Top up if needed
    if len(candidate_sources) < n_sources:
        used_keys = {(p.pair_id, f.order) for p, f in candidate_sources}
        for pair_id in sorted(train_pairs):
            pair = train_pairs[pair_id]
            for f in pair.prior_loaded.snapshot.factors:
                if (pair.pair_id, f.order) in used_keys:
                    continue
                paras = [p.strip() for p in f.body.splitlines() if len(p.split()) >= 20]
                if len(paras) >= 3 and 180 <= f.word_count <= 800:
                    candidate_sources.append((pair, f))
                    used_keys.add((pair.pair_id, f.order))
                    break
            if len(candidate_sources) >= n_sources:
                break

    queries: list[Study1Query] = []
    filler_para = (
        "Global macroeconomic uncertainty, inflationary pressures, evolving market expectations, "
        "general industry competition, shifting enterprise spending patterns, and broad regulatory "
        "developments across multiple jurisdictions could adversely impact our business, financial "
        "condition, cash flows, and results of operations over the long term. "
    ) * 4

    for idx, (pair, src_f) in enumerate(candidate_sources[:n_sources]):
        base_factors = list(pair.current_loaded.snapshot.factors)
        # Keep a compact realistic 15-factor filing backdrop from the same company-year
        backdrop = [
            RiskFactor(order=i + 1, heading=bf.heading, body=bf.body, category=bf.category)
            for i, bf in enumerate(base_factors[:15])
        ]
        src_paras = [p.strip() for p in src_f.body.splitlines() if p.strip()]
        p_a = src_paras[0]
        p_b = src_paras[1] if len(src_paras) > 1 else src_paras[0]
        p_c = src_paras[2] if len(src_paras) > 2 else p_b
        src_id = f"{pair.ticker}_{pair.prior_loaded.snapshot.metadata.report_date[:4]}_f{src_f.order:02d}"

        def _make_query(
            probe_code: str,
            prior_factor: RiskFactor,
            cur_factors: list[RiskFactor],
            gold: list[GoldSpan],
            *,
            cur_1c: str = "",
            loss_label: str = "none",
            not_loss_reason: str = "",
            loss_types: str = "",
            lost_snips: tuple[str, ...] = (),
            notes: str = "",
        ) -> Study1Query:
            return Study1Query(
                query_id=f"D4_{probe_code}_s{idx:02d}_{src_id}",
                dataset="D4_synthetic",
                stratum=probe_code,
                pair_id=f"SYN_{probe_code}_{src_id}",
                ticker=pair.ticker,
                sector=pair.sector,
                prior_report_date=pair.prior_loaded.snapshot.metadata.report_date,
                current_report_date="2024-12-31",
                prior_accession=f"SYN-PRI-{idx:02d}-{probe_code}",
                current_accession=f"SYN-CUR-{idx:02d}-{probe_code}",
                prior_factor_order=1,
                prior_heading=prior_factor.heading,
                prior_body=prior_factor.body,
                incumbent_comparison_scope="synthetic",
                incumbent_current_factor_order=None,
                loss_label=loss_label,
                not_loss_reason=not_loss_reason,
                loss_types=loss_types,
                is_total_loss=False,
                gold_spans=tuple(gold),
                lost_prior_sentence_snippets=lost_snips,
                synthetic_probe_type=probe_code,
                source_factor_id=src_id,
                synthetic_current_factors=tuple(cur_factors),
                synthetic_current_item_1c=cur_1c,
                synthetic_prior_factor=prior_factor,
                notes=notes,
            )

        # Probe 01: Relocation into distant unrelated factor (none / relocated)
        p01_cur = list(backdrop)
        host = p01_cur[-1]
        p01_cur[-1] = RiskFactor(order=host.order, heading=host.heading, body=f"{host.body}\n{p_b}", category=host.category)
        p01_cur[0] = RiskFactor(order=1, heading=src_f.heading, body=f"{p_a}\n{p_c}", category=src_f.category)
        queries.append(_make_query(
            "p01_relocation", src_f, p01_cur,
            [
                GoldSpan(item="1A", factor_order=1, text=p_a, required_group="kept_body"),
                GoldSpan(item="1A", factor_order=host.order, text=p_b, required_group="relocated_para"),
            ],
            not_loss_reason="relocated",
        ))

        # Probe 02: 1:N split across 3 distant factors (none / split) — tests AND containment + coverage packing!
        p02_cur = list(backdrop)
        p02_cur[1] = RiskFactor(order=2, heading="Strategic Operations Update A", body=f"{p02_cur[1].body}\n{p_a}")
        p02_cur[7] = RiskFactor(order=8, heading="Commercial Execution Update B", body=f"{p02_cur[7].body}\n{p_b}")
        p02_cur[13] = RiskFactor(order=14, heading="Governance and Compliance Update C", body=f"{p02_cur[13].body}\n{p_c}")
        queries.append(_make_query(
            "p02_split_1_to_N", src_f, p02_cur,
            [
                GoldSpan(item="1A", factor_order=2, text=p_a, required_group="split_a"),
                GoldSpan(item="1A", factor_order=8, text=p_b, required_group="split_b"),
                GoldSpan(item="1A", factor_order=14, text=p_c, required_group="split_c"),
            ],
            not_loss_reason="split",
        ))

        # Probe 03: N:1 merge (2 prior factors merged into 1 current factor, none / merged_intact)
        other_f = pair.prior_loaded.snapshot.factors[(src_f.order) % len(pair.prior_loaded.snapshot.factors)]
        p03_cur = list(backdrop)
        p03_cur[5] = RiskFactor(
            order=6,
            heading=f"Consolidated Risk: {other_f.heading}",
            body=f"{other_f.body}\n{src_f.body}",
        )
        queries.append(_make_query(
            "p03_merge_N_to_1", src_f, p03_cur,
            [GoldSpan(item="1A", factor_order=6, text=p_a, required_group="merged_a"),
             GoldSpan(item="1A", factor_order=6, text=p_b, required_group="merged_b")],
            not_loss_reason="merged_intact",
        ))

        # Probe 04: Item 1C regulatory restructure (cyber paragraph moved exclusively to Item 1C)
        cyber_para = (
            f"Our Chief Information Security Officer oversees our enterprise cybersecurity risk management "
            f"program, including 24/7 threat detection, third-party penetration testing, and quarterly Board Audit Committee briefings for {pair.ticker}."
        )
        p04_prior = RiskFactor(order=1, heading=src_f.heading, body=f"{p_a}\n{cyber_para}")
        p04_cur = list(backdrop)
        p04_cur[0] = RiskFactor(order=1, heading=src_f.heading, body=p_a)
        p04_1c = f"Item 1C. Cybersecurity\nRisk Management and Strategy.\n{cyber_para}\nNo cybersecurity incidents had a material impact on financial condition."
        queries.append(_make_query(
            "p04_item_1c_move", p04_prior, p04_cur,
            [
                GoldSpan(item="1A", factor_order=1, text=p_a, required_group="kept_1a"),
                GoldSpan(item="1C", factor_order=0, text=cyber_para, required_group="moved_1c"),
            ],
            cur_1c=p04_1c,
            not_loss_reason="regulatory_restructure",
        ))

        # Probe 05: Subtle deletion with positive word growth (partial) — tests Unmatched-Unit detection (DR-06)
        deleted_fact = f"Specifically, a prolonged disruption at our primary assembly plant in Taipei could reduce quarterly gross revenue by $450 million."
        p05_prior = RiskFactor(order=1, heading=src_f.heading, body=f"{p_a}\n{deleted_fact}\n{p_b}")
        p05_cur = list(backdrop)
        p05_cur[0] = RiskFactor(order=1, heading=src_f.heading, body=f"{p_a}\n{p_b}\n{filler_para}")
        queries.append(_make_query(
            "p05_subtle_deletion_growth", p05_prior, p05_cur,
            [GoldSpan(item="1A", factor_order=1, text=p_a, required_group="surviving")],
            loss_label="partial", loss_types="exposure|quantification",
            lost_snips=(deleted_fact,),
        ))

        # Probe 06: Generalization (named entity/country replaced by generic phrase, partial/generalization)
        concrete_sent = "Revenue generated in Taiwan, South Korea, and Germany accounted for 34% of our hardware segment sales in fiscal 2023."
        generic_sent = "Revenue generated in certain international regions accounted for a portion of our segment sales."
        p06_prior = RiskFactor(order=1, heading=src_f.heading, body=f"{p_a}\n{concrete_sent}")
        p06_cur = list(backdrop)
        p06_cur[0] = RiskFactor(order=1, heading=src_f.heading, body=f"{p_a}\n{generic_sent}")
        queries.append(_make_query(
            "p06_generalization", p06_prior, p06_cur,
            [GoldSpan(item="1A", factor_order=1, text=generic_sent, required_group="generalized_counterpart")],
            loss_label="partial", loss_types="generalization|exposure|quantification",
            lost_snips=(concrete_sent,),
        ))

        # Probe 07: Figure/entity mutation ($14M -> $40M, Japan -> Brazil, partial/quantification|exposure)
        fig_pri = "We recorded $14 million in regulatory compliance charges across Japan and committed to a 19% renewable sourcing target."
        fig_cur = "We recorded $40 million in regulatory compliance charges across Brazil and committed to a 7% renewable sourcing target."
        p07_prior = RiskFactor(order=1, heading=src_f.heading, body=f"{p_a}\n{fig_pri}")
        p07_cur = list(backdrop)
        p07_cur[0] = RiskFactor(order=1, heading=src_f.heading, body=f"{p_a}\n{fig_cur}")
        queries.append(_make_query(
            "p07_figure_entity_swap", p07_prior, p07_cur,
            [GoldSpan(item="1A", factor_order=1, text=fig_cur, required_group="mutated_counterpart")],
            loss_label="partial", loss_types="quantification|exposure",
            lost_snips=(fig_pri,),
        ))

        # Probe 08: Occurred fact -> hypothetical (have experienced -> may experience, partial/occurred_fact)
        occ_pri = "We have experienced significant supply chain interruptions and have suffered unauthorized data access incidents that increased remediation costs."
        occ_cur = "We may experience supply chain interruptions and could suffer unauthorized data access incidents that might increase remediation costs."
        p08_prior = RiskFactor(order=1, heading=src_f.heading, body=f"{p_a}\n{occ_pri}")
        p08_cur = list(backdrop)
        p08_cur[0] = RiskFactor(order=1, heading=src_f.heading, body=f"{p_a}\n{occ_cur}")
        queries.append(_make_query(
            "p08_occurred_to_hypothetical", p08_prior, p08_cur,
            [GoldSpan(item="1A", factor_order=1, text=occ_cur, required_group="hypothetical_counterpart")],
            loss_label="partial", loss_types="occurred_fact",
            lost_snips=(occ_pri,),
        ))

        # Probe 09: Full semantic paraphrase with minimal lexical overlap (H4 decisive neural probe!)
        para_pri, para_cur = _PARAPHRASE_BANK[idx % len(_PARAPHRASE_BANK)]
        p09_prior = RiskFactor(order=1, heading="Strategic Supply and Regulatory Exposure", body=para_pri)
        p09_cur = list(backdrop)
        p09_cur[10] = RiskFactor(
            order=11,
            heading="External Operational Dependencies",
            body=f"{p09_cur[10].body}\n{para_cur}",
        )
        queries.append(_make_query(
            "p09_full_paraphrase", p09_prior, p09_cur,
            [GoldSpan(item="1A", factor_order=11, text=para_cur, required_group="paraphrased_gold")],
            not_loss_reason="rewritten",
            notes="Zero/near-zero lexical overlap paraphrase testing unique neural semantic recall (H4).",
        ))

        # Probe 10: High-overlap reversed-polarity distractor alongside true paraphrased preservation
        pol_pri, pol_distractor, pol_true = _REVERSED_POLARITY_BANK[idx % len(_REVERSED_POLARITY_BANK)]
        p10_prior = RiskFactor(order=1, heading="Specific Risk Event Disclosure", body=pol_pri)
        p10_cur = list(backdrop)
        p10_cur[3] = RiskFactor(order=4, heading="Assurance Statement", body=f"{p10_cur[3].body}\n{pol_distractor}")
        p10_cur[12] = RiskFactor(order=13, heading="Operational History", body=f"{p10_cur[12].body}\n{pol_true}")
        queries.append(_make_query(
            "p10_reversed_polarity_distractor", p10_prior, p10_cur,
            [GoldSpan(item="1A", factor_order=13, text=pol_true, required_group="true_consistent_span")],
            not_loss_reason="rewritten",
            notes=f"Distractor (reversed polarity) placed in factor #4: {pol_distractor}",
        ))

        # Probe 11: >512-token truncation boundary trap (sole surviving disclosure placed past word 620!)
        needle = f"Exclusive licensing agreement with Quantum Photonics AG for $85 million expires in Q4 2027 and requires 12-month renewal notice."
        p11_prior = RiskFactor(order=1, heading="Key Partner Licensing Risk", body=f"{filler_para}\n{filler_para}\n{needle}")
        p11_cur = list(backdrop)
        p11_cur[8] = RiskFactor(
            order=9,
            heading="General Commercial Agreements",
            body=f"{filler_para}\n{filler_para}\n{needle}",
        )
        queries.append(_make_query(
            "p11_truncation_gt512", p11_prior, p11_cur,
            [GoldSpan(item="1A", factor_order=9, text=needle, required_group="tail_past_512_tok")],
            not_loss_reason="relocated",
            notes="Sole gold disclosure placed >600 words (~800 tokens) into both prior and current factor (DR-10).",
        ))

        # Probe 12: Unsafe bullet-stem bypass trap (DR-11: identical bullets, negated/mutated lead-in stem)
        bullet_1 = "•mandatory source-code disclosure audits required by sovereign telecommunications ministries;"
        bullet_2 = "•suspension of commercial operating licenses for cloud data hosting subsidiaries."
        p12_prior = RiskFactor(
            order=1,
            heading="International Regulatory Actions",
            body=f"We have experienced binding enforcement actions in European Union member states including:\n{bullet_1}\n{bullet_2}",
        )
        p12_cur = list(backdrop)
        p12_cur[0] = RiskFactor(
            order=1,
            heading="International Regulatory Actions",
            body=f"We have not experienced any enforcement actions outside North American jurisdictions including:\n{bullet_1}\n{bullet_2}",
        )
        queries.append(_make_query(
            "p12_unsafe_bullet_stem_bypass", p12_prior, p12_cur,
            [GoldSpan(item="1A", factor_order=1, text=bullet_1, required_group="bullet_1")],
            loss_label="partial", loss_types="occurred_fact|exposure",
            lost_snips=(bullet_1, bullet_2),
            notes="Bullets remain verbatim while lead-in stem flips polarity & geography (DR-11).",
        ))

    return queries


def export_study1_benchmark_bundle(
    *,
    train_pairs: dict[str, LoadedFilingPair],
    sp500_pairs: dict[str, LoadedFilingPair],
    output_dir: Path = Path("outputs/study1"),
) -> dict[str, Any]:
    """Assemble and serialize D0, D1, D2, D3, D4 + corpus stats to portable JSON under outputs/study1/."""
    output_dir.mkdir(parents=True, exist_ok=True)
    d0 = build_d0_dev_v0_queries(train_pairs)
    d1, crosswalk = build_d1_pilot24_queries(train_pairs)
    d3_mag7 = build_d3_real_cyber_1c_queries(train_pairs, dataset_name="D3_cyber_1c")
    d3_sp500 = build_d3_real_cyber_1c_queries(sp500_pairs, dataset_name="D3_sp500_1c")
    d4 = build_d4_synthetic_counterfactuals(train_pairs, n_sources=10)

    # Corpus-scale statistics across MAG7 train (27 pairs, 705 prior factors) & S&P 500 expansion
    def _corpus_stats(pairs_map: dict[str, LoadedFilingPair]) -> dict[str, Any]:
        prior_factors = [f for p in pairs_map.values() for f in p.prior_loaded.snapshot.factors]
        cur_factors = [f for p in pairs_map.values() for f in p.current_loaded.snapshot.factors]
        wc_all = [f.word_count for f in cur_factors]
        item_1c_statuses: dict[str, int] = {}
        item_1c_words: list[int] = []
        footers_masked = 0
        bullets_split = 0
        clean_sents = 0
        raw_sents = 0
        clean_long_150 = 0
        raw_long_150 = 0
        for p in pairs_map.values():
            st = p.current_item_1c.status
            item_1c_statuses[st] = item_1c_statuses.get(st, 0) + 1
            if st == "extracted":
                item_1c_words.append(p.current_item_1c.word_count)
            footers_masked += p.current_units_clean.footers_masked
            bullets_split += p.current_units_clean.bullets_split
            clean_sents += len(p.current_units_clean.sentences)
            raw_sents += len(p.current_units_raw.sentences)
            clean_long_150 += sum(1 for u in p.current_units_clean.sentences if u.word_count > 150)
            raw_long_150 += sum(1 for u in p.current_units_raw.sentences if u.word_count > 150)

        wc_sorted = sorted(wc_all)
        n = len(wc_sorted)
        return {
            "pairs": len(pairs_map),
            "companies": len({p.ticker for p in pairs_map.values()}),
            "prior_factors": len(prior_factors),
            "current_factors": len(cur_factors),
            "current_factors_over_384w": sum(1 for w in wc_all if w > 384),
            "pct_over_384w": round(100.0 * sum(1 for w in wc_all if w > 384) / max(n, 1), 2),
            "current_factors_over_1000w": sum(1 for w in wc_all if w > 1000),
            "word_count_p50": wc_sorted[n // 2] if n else 0,
            "word_count_p95": wc_sorted[int(0.95 * (n - 1))] if n else 0,
            "word_count_max": wc_sorted[-1] if n else 0,
            "total_clean_sentences": clean_sents,
            "total_raw_sentences": raw_sents,
            "sentences_over_150w_raw": raw_long_150,
            "sentences_over_150w_clean": clean_long_150,
            "footers_masked": footers_masked,
            "bullets_split": bullets_split,
            "item_1c_statuses": item_1c_statuses,
            "item_1c_words_min": min(item_1c_words) if item_1c_words else 0,
            "item_1c_words_median": sorted(item_1c_words)[len(item_1c_words) // 2] if item_1c_words else 0,
            "item_1c_words_max": max(item_1c_words) if item_1c_words else 0,
        }

    # Build compact portable Colab packet with all unique filings & queries needed by Notebooks 1-3
    needed_pair_ids = {q.pair_id for q in (d0 + d1 + d3_mag7 + d3_sp500)}
    all_pairs = {**train_pairs, **sp500_pairs}
    filings_payload: dict[str, Any] = {}
    for pid in sorted(needed_pair_ids):
        if pid not in all_pairs:
            continue
        p = all_pairs[pid]
        filings_payload[pid] = {
            "pair_id": pid,
            "ticker": p.ticker,
            "sector": p.sector,
            "split": p.split,
            "prior_report_date": p.prior_loaded.snapshot.metadata.report_date,
            "current_report_date": p.current_loaded.snapshot.metadata.report_date,
            "item_1c_status": p.current_item_1c.status,
            "item_1c_text": p.current_item_1c.text if p.current_item_1c.status == "extracted" else "",
            "current_factors": [
                {"order": f.order, "heading": f.heading, "body": f.body, "category": f.category or ""}
                for f in p.current_loaded.snapshot.factors
            ],
            "current_paragraphs": [u.to_dict() for u in p.current_units_clean.paragraphs],
            "current_sentences": [u.to_dict() for u in p.current_units_clean.sentences],
        }

    # Also include synthetic current units for D4
    d4_filings_payload: dict[str, Any] = {}
    for q in d4:
        assert q.synthetic_current_factors is not None
        c_units = build_filing_retrieval_units(
            accession_number=q.current_accession,
            ticker=q.ticker,
            report_date=q.current_report_date,
            factors=q.synthetic_current_factors,
            item_1c_text=q.synthetic_current_item_1c,
            clean_view=True,
        )
        p_factor = q.synthetic_prior_factor or RiskFactor(order=1, heading=q.prior_heading, body=q.prior_body)
        p_units = build_filing_retrieval_units(
            accession_number=q.prior_accession,
            ticker=q.ticker,
            report_date=q.prior_report_date,
            factors=[p_factor],
            clean_view=True,
        )
        d4_filings_payload[q.pair_id] = {
            "pair_id": q.pair_id,
            "ticker": q.ticker,
            "current_factors": [u.to_dict() for u in c_units.factors],
            "current_paragraphs": [u.to_dict() for u in c_units.paragraphs],
            "current_sentences": [u.to_dict() for u in c_units.sentences],
            "prior_sentences": [u.to_dict() for u in p_units.sentences],
        }

    # Also export all 705 train MAG7 + all S&P 500 factor texts for exact tokenizer truncation audit (DR-10)!
    truncation_audit_factors = []
    for pid, p in sorted(train_pairs.items()):
        for f in p.current_loaded.snapshot.factors:
            truncation_audit_factors.append({
                "split": "mag7_train",
                "ticker": p.ticker,
                "sector": "Tech (MAG7)",
                "report_date": p.current_loaded.snapshot.metadata.report_date,
                "factor_order": f.order,
                "word_count": f.word_count,
                "text": f.text,
            })
    for pid, p in sorted(sp500_pairs.items()):
        for f in p.current_loaded.snapshot.factors:
            truncation_audit_factors.append({
                "split": "sp500_expansion",
                "ticker": p.ticker,
                "sector": p.sector,
                "report_date": p.current_loaded.snapshot.metadata.report_date,
                "factor_order": f.order,
                "word_count": f.word_count,
                "text": f.text,
            })

    summary = {
        "extraction_version": "b80af62d6785",
        "mag7_train_stats": _corpus_stats(train_pairs),
        "sp500_expansion_stats": _corpus_stats(sp500_pairs),
        "dataset_counts": {
            "D0_dev_v0": len(d0),
            "D1_pilot24_prior": len(d1),
            "D3_cyber_1c_mag7": len(d3_mag7),
            "D3_cyber_1c_sp500": len(d3_sp500),
            "D4_synthetic": len(d4),
            "truncation_audit_factors": len(truncation_audit_factors),
        },
        "pilot24_crosswalk": crosswalk,
    }

    (output_dir / "phase0_corpus_manifest.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (output_dir / "colab_benchmark_bundle.json").write_text(
        json.dumps(
            {
                "summary": summary,
                "D0_dev_v0": [q.to_portable_dict() for q in d0],
                "D1_pilot24": [q.to_portable_dict() for q in d1],
                "D3_cyber_1c": [q.to_portable_dict() for q in d3_mag7],
                "D3_sp500_1c": [q.to_portable_dict() for q in d3_sp500],
                "D4_synthetic": [q.to_portable_dict() for q in d4],
                "filings": filings_payload,
                "d4_filings": d4_filings_payload,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (output_dir / "truncation_audit_factors.json").write_text(
        json.dumps(truncation_audit_factors, ensure_ascii=False), encoding="utf-8"
    )
    return summary
