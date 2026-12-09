from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


def transition_schema():
    path = Path(__file__).resolve().parents[2] / "news-calibration" / "server.py"
    spec = importlib.util.spec_from_file_location("news_calibration_server", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TransitionAnnotationSchema()


def reviewed_row(*, scope: str, match: str, change_type: str) -> dict[str, str]:
    return {
        "comparison_scope": scope,
        "match_correct": match,
        "annotated_change_type": change_type,
        "confidence": "high",
        "notes": "Evidence checked.",
    }


@pytest.mark.parametrize(
    ("scope", "change_type"),
    [
        ("both_years", "unchanged"),
        ("both_years", "editorial"),
        ("both_years", "incremental"),
        ("both_years", "substantive"),
        ("both_years", "unclear"),
        ("current_only", "added"),
        ("prior_only", "removed"),
    ],
)
def test_accepts_categories_compatible_with_scope(scope, change_type) -> None:
    transition_schema().validate_reviewed_row(
        reviewed_row(scope=scope, match="yes", change_type=change_type)
    )


def test_accepts_rejected_or_unclear_match_only_without_category() -> None:
    schema = transition_schema()
    schema.validate_reviewed_row(
        reviewed_row(scope="both_years", match="no", change_type="")
    )
    schema.validate_reviewed_row(
        reviewed_row(scope="both_years", match="unclear", change_type="")
    )

    with pytest.raises(ValueError, match="categoría vacía"):
        schema.validate_reviewed_row(
            reviewed_row(scope="both_years", match="no", change_type="substantive")
        )


@pytest.mark.parametrize(
    ("scope", "change_type"),
    [
        ("both_years", "added"),
        ("current_only", "incremental"),
        ("prior_only", "added"),
    ],
)
def test_rejects_categories_incompatible_with_scope(scope, change_type) -> None:
    with pytest.raises(ValueError, match="no es compatible"):
        transition_schema().validate_reviewed_row(
            reviewed_row(scope=scope, match="yes", change_type=change_type)
        )
