from __future__ import annotations

import pytest

from src.data_extraction.sec_filings import FilingMetadata
from src.features.annual_risk_transition import (
    AnnualRiskSnapshot,
    AnnualRiskTransitionBuilder,
)
from src.text_analysis.risk_factors import RiskFactor


def metadata(
    *,
    filing_date: str,
    accession: str,
    form: str = "10-K",
    ticker: str = "ACME",
    cik: str = "0000000001",
) -> FilingMetadata:
    return FilingMetadata(
        company="Acme Corporation",
        ticker=ticker,
        cik=cik,
        form=form,
        filing_date=filing_date,
        report_date=f"{int(filing_date[:4]) - 1}-12-31",
        accession_number=accession,
        primary_document="acme-10k.htm",
        document_url=f"https://example.test/{accession}",
    )


def factor(
    order: int,
    heading: str,
    body: str,
    category: str = "Operational",
) -> RiskFactor:
    return RiskFactor(order=order, heading=heading, body=body, category=category)


def snapshot(
    *,
    filing_date: str,
    accession: str,
    factors: list[RiskFactor],
    company_key: str = "MAG7:ACME",
    **metadata_overrides,
) -> AnnualRiskSnapshot:
    return AnnualRiskSnapshot.create(
        company_key=company_key,
        metadata=metadata(
            filing_date=filing_date,
            accession=accession,
            **metadata_overrides,
        ),
        factors=factors,
    )


def test_build_classifies_unchanged_incremental_added_and_removed_factors() -> None:
    prior = snapshot(
        filing_date="2024-02-01",
        accession="prior",
        factors=[
            factor(1, "Cyberattacks may disrupt our services.", "Networks face malware attacks."),
            factor(
                2,
                "We depend on a limited number of suppliers.",
                "Chip shortages and foundry capacity constraints may delay product manufacturing and distribution.",
            ),
            factor(3, "A legacy product may fail.", "The discontinued device has warranty exposure."),
        ],
    )
    current = snapshot(
        filing_date="2025-02-01",
        accession="current",
        factors=[
            factor(1, "Cyberattacks may disrupt our services.", "Networks face malware attacks."),
            factor(
                2,
                "We depend on a limited number of critical suppliers.",
                "Chip shortages and foundry capacity constraints may delay product manufacturing and distribution and increase component costs.",
            ),
            factor(3, "Artificial intelligence regulation may increase costs.", "New AI rules require compliance."),
        ],
    )

    transition = AnnualRiskTransitionBuilder().build(prior, current)

    assert [(change.prior.order, change.current.order) for change in transition.matched] == [
        (1, 1),
        (2, 2),
    ]
    assert [change.change_type for change in transition.matched] == [
        "unchanged",
        "incremental",
    ]
    assert [item.heading for item in transition.removed] == ["A legacy product may fail."]
    assert [item.heading for item in transition.added] == [
        "Artificial intelligence regulation may increase costs."
    ]
    payload = transition.to_dict()
    assert payload["added"][0]["change_type"] == "added"
    assert payload["removed"][0]["change_type"] == "removed"
    features = transition.as_features()
    assert sum(
        features[f"{change_type}_factor_count"]
        for change_type in ("unchanged", "editorial", "incremental", "substantive", "unclear")
    ) == features["matched_factor_count"]


def test_matching_is_independent_of_factor_order() -> None:
    cyber = factor(1, "Cybersecurity incidents could interrupt products.", "Attackers target systems and data.")
    supplier = factor(2, "Supplier failures could delay production.", "Components depend on foundry capacity.")
    prior = snapshot(filing_date="2024-02-01", accession="prior", factors=[cyber, supplier])
    current = snapshot(
        filing_date="2025-02-01",
        accession="current",
        factors=[
            factor(1, supplier.heading, supplier.body),
            factor(2, cyber.heading, cyber.body),
        ],
    )

    transition = AnnualRiskTransitionBuilder().build(prior, current)

    assert [(change.prior.order, change.current.order) for change in transition.matched] == [
        (1, 2),
        (2, 1),
    ]
    assert all(change.change_type == "unchanged" for change in transition.matched)


def test_identical_body_can_preserve_match_after_substantial_heading_rename() -> None:
    body = "Specialized chips are sourced from a single foundry and alternative capacity is limited."
    prior = snapshot(
        filing_date="2024-02-01",
        accession="prior",
        factors=[factor(1, "Our manufacturing partners may not meet demand.", body)],
    )
    current = snapshot(
        filing_date="2025-02-01",
        accession="current",
        factors=[factor(1, "Concentration in semiconductor fabrication creates exposure.", body)],
    )

    transition = AnnualRiskTransitionBuilder().build(prior, current)

    assert len(transition.matched) == 1
    assert transition.matched[0].change_type == "unclear"
    assert transition.matched[0].body_similarity == 1.0
    assert transition.matched[0].match_basis == "exact_body"


def test_exact_heading_matches_even_when_bodies_have_no_lexical_overlap() -> None:
    heading = "Dependence on third-party infrastructure may disrupt our services."
    prior = snapshot(
        filing_date="2024-02-01",
        accession="prior",
        factors=[factor(1, heading, "Datacenter outages interrupt hosted applications.")],
    )
    current = snapshot(
        filing_date="2025-02-01",
        accession="current",
        factors=[factor(1, heading, "Cloud vendors experience capacity constraints.")],
    )

    change = AnnualRiskTransitionBuilder().build(prior, current).matched[0]

    assert change.change_type == "substantive"
    assert change.match_basis == "exact_heading"


def test_exact_heading_takes_precedence_over_an_exact_body_candidate() -> None:
    heading = "Supplier failures could interrupt production."
    prior = snapshot(
        filing_date="2024-02-01",
        accession="prior",
        factors=[
            factor(1, heading, "Original supplier evidence."),
            factor(2, "Manufacturing capacity may be constrained.", "Replacement evidence."),
        ],
    )
    current = snapshot(
        filing_date="2025-02-01",
        accession="current",
        factors=[factor(1, heading, "Replacement evidence.")],
    )

    transition = AnnualRiskTransitionBuilder().build(prior, current)

    assert len(transition.matched) == 1
    assert transition.matched[0].prior.order == 1
    assert transition.matched[0].match_basis == "exact_heading"
    assert [item.order for item in transition.removed] == [2]


def test_category_change_is_reported_as_modification() -> None:
    prior = snapshot(
        filing_date="2024-02-01",
        accession="prior",
        factors=[factor(1, "Data incidents may cause losses.", "Attackers target customer data.", "Technology")],
    )
    current = snapshot(
        filing_date="2025-02-01",
        accession="current",
        factors=[factor(1, "Data incidents may cause losses.", "Attackers target customer data.", "Cybersecurity")],
    )

    change = AnnualRiskTransitionBuilder().build(prior, current).matched[0]

    assert change.change_type == "unclear"
    assert change.category_changed is True
    assert change.heading_changed is False
    assert change.body_changed is False


def test_transition_serialization_is_auditable_without_repeating_full_bodies() -> None:
    prior = snapshot(
        filing_date="2024-02-01",
        accession="prior",
        factors=[factor(1, "Cyber incidents may occur.", "malware intrusion credential theft")],
    )
    current = snapshot(
        filing_date="2025-02-01",
        accession="current",
        factors=[factor(1, "Cyber incidents may occur.", "malware intrusion credential theft and ransomware")],
    )

    payload = AnnualRiskTransitionBuilder().build(prior, current).to_dict()

    assert payload["schema_version"] == 2
    assert payload["prior_filing"]["accession_number"] == "prior"
    assert payload["current_filing"]["accession_number"] == "current"
    assert payload["summary"]["incremental_factor_count"] == 1
    assert payload["matching_method"]["name"] == "global_greedy_lexical_one_to_one"
    assert payload["classification_method"]["name"] == "conservative_lexical_change_classifier"
    evidence = payload["matched"][0]["prior"]
    assert len(evidence["text_sha256"]) == 64
    assert evidence["body_excerpt"] == "malware intrusion credential theft"
    assert "body" not in evidence


def test_spacing_only_issuer_name_change_is_editorial() -> None:
    prior = snapshot(
        filing_date="2024-02-01",
        accession="prior",
        factors=[factor(
            1,
            "JPMorgan Chase may experience operational failures.",
            "JPMorgan Chase relies on complex systems and controls.",
        )],
    )
    current = snapshot(
        filing_date="2025-02-01",
        accession="current",
        factors=[factor(
            1,
            "JPMorganChase may experience operational failures.",
            "JPMorganChase relies on complex systems and controls.",
        )],
    )

    change = AnnualRiskTransitionBuilder().build(prior, current).matched[0]

    assert change.change_type == "editorial"
    assert change.classification.requires_human_review is False
    assert change.classification.reasons == (
        "differences_are_limited_to_spacing_punctuation_or_case",
    )


def test_experiential_language_shift_is_substantive() -> None:
    prior = snapshot(
        filing_date="2024-02-01",
        accession="prior",
        factors=[factor(
            1,
            "Cyberattacks could disrupt our operations.",
            "Cyberattacks could interrupt services and expose customer information.",
        )],
    )
    current = snapshot(
        filing_date="2025-02-01",
        accession="current",
        factors=[factor(
            1,
            "Cyberattacks have disrupted our operations.",
            "We have experienced cyberattacks that interrupted services and exposed customer information.",
        )],
    )

    change = AnnualRiskTransitionBuilder().build(prior, current).matched[0]

    assert change.change_type == "substantive"
    assert "experiential_language_added" in change.classification.signals
    assert change.classification.requires_human_review is True


def test_as_features_counts_factors_and_words_without_double_counting() -> None:
    prior = snapshot(
        filing_date="2024-02-01",
        accession="prior",
        factors=[
            factor(1, "Cyber incidents may occur.", "malware intrusion credential theft"),
            factor(2, "Old risk is removed.", "legacy exposure"),
        ],
    )
    current = snapshot(
        filing_date="2025-02-01",
        accession="current",
        factors=[
            factor(1, "Cyber incidents may occur.", "malware intrusion credential theft ransomware"),
            factor(2, "New risk is added.", "quantum exposure"),
        ],
    )

    features = AnnualRiskTransitionBuilder().build(prior, current).as_features()

    assert features["prior_factor_count"] == 2
    assert features["current_factor_count"] == 2
    assert features["matched_factor_count"] == 1
    assert features["incremental_factor_count"] == 1
    assert features["added_factor_count"] == 1
    assert features["removed_factor_count"] == 1
    assert features["word_count_delta"] == 1


@pytest.mark.parametrize(
    ("prior_overrides", "current_overrides", "message"),
    [
        ({"company_key": "A"}, {"company_key": "B"}, "same company_key"),
        ({"filing_date": "2025-02-01"}, {"filing_date": "2024-02-01"}, "later than prior"),
        ({"form": "10-Q"}, {}, "must be a 10-K"),
    ],
)
def test_rejects_incompatible_snapshots(prior_overrides, current_overrides, message) -> None:
    common_factor = [factor(1, "A risk heading is disclosed.", "risk-specific evidence")]
    prior_args = {"filing_date": "2024-02-01", "accession": "prior", "factors": common_factor}
    current_args = {"filing_date": "2025-02-01", "accession": "current", "factors": common_factor}
    prior_args.update(prior_overrides)
    current_args.update(current_overrides)

    with pytest.raises(ValueError, match=message):
        AnnualRiskTransitionBuilder().build(snapshot(**prior_args), snapshot(**current_args))


def test_rejects_invalid_configuration() -> None:
    with pytest.raises(ValueError, match="match_threshold"):
        AnnualRiskTransitionBuilder(match_threshold=1.1)
    with pytest.raises(ValueError, match="heading_weight"):
        AnnualRiskTransitionBuilder(heading_weight=-0.1)
