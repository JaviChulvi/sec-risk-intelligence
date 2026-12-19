from src.features.annual_risk_transition_calibration import (
    ANNOTATION_FIELDS,
    AnnualRiskTransitionCalibrationSampler,
)
from src.features.information_loss_dev_set import (
    LOSS_ANNOTATION_FIELDS,
    InformationLossDevSetSampler,
    SpecificTokenExtractor,
    _LossCandidate,
)


def test_specifics_keep_exposure_and_drop_cross_references() -> None:
    text = (
        "We sell in Taiwan and China, which were 19% of revenue in 2024. "
        "See Note 8 and Part II, Item 1A of Form 10-Q filed in March."
    )
    tokens = SpecificTokenExtractor().extract(text)
    assert {"Taiwan", "China", "19%"} <= tokens
    assert tokens.isdisjoint({"2024", "8", "Note", "Part", "Form", "March", "We"})


def test_loss_sampler_uses_its_own_annotation_schema() -> None:
    assert AnnualRiskTransitionCalibrationSampler.annotation_fields == ANNOTATION_FIELDS
    assert InformationLossDevSetSampler.annotation_fields == LOSS_ANNOTATION_FIELDS
    assert "annotated_change_type" not in LOSS_ANNOTATION_FIELDS


def test_strata_are_filled_without_reusing_a_factor_and_balance_companies() -> None:
    def candidate(tid: str, ticker: str, *strata: str) -> _LossCandidate:
        return _LossCandidate(tid, ticker, f"{ticker}|pair", strata, {})

    candidates = [
        candidate("a", "AAPL", "removed_factor", "body_contraction"),
        candidate("b", "AAPL", "removed_factor"),
        candidate("c", "MSFT", "removed_factor"),
        candidate("d", "MSFT", "body_contraction"),
    ]
    sampler = InformationLossDevSetSampler(
        stratum_targets={"removed_factor": 2, "body_contraction": 2}
    )
    selected = sampler._select_strata(candidates)
    ids = [item.transition_id for item, _ in selected]
    assert len(ids) == len(set(ids))
    assert {item.ticker for item, stratum in selected if stratum == "removed_factor"} == {"AAPL", "MSFT"}
