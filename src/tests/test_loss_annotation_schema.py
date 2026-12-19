from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from src.features.information_loss_schema import LOSS_EDITABLE_FIELDS

SERVER = Path(__file__).resolve().parents[2] / "news-calibration" / "server.py"


def server_module():
    spec = importlib.util.spec_from_file_location("news_calibration_server_losses", SERVER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reviewed(**overrides: str) -> dict[str, str]:
    row = {
        "loss_label": "partial",
        "loss_types": "exposure|quantification",
        "not_loss_reason": "",
        "evidence_prior": "Taiwan and China, which comprise a significant portion of our revenue",
        "evidence_current": "no encontrado en 1A/1C",
        "confidence": "medium",
        "notes": "",
    }
    return row | overrides


def base_row(**overrides: str) -> dict[str, str]:
    row = {field: "" for field in LOSS_EDITABLE_FIELDS}
    row |= {"review_status": "pending", "comparison_scope": "both_years", "transition_id": "art-1"}
    return row | overrides


@pytest.fixture(scope="module")
def schema():
    return server_module().LossAnnotationSchema()


def test_accepts_rows_that_follow_the_definition(schema) -> None:
    schema.validate_reviewed_row(reviewed())
    schema.validate_reviewed_row(reviewed(loss_label="total", loss_types="occurred_fact"))
    schema.validate_reviewed_row(
        reviewed(loss_label="none", loss_types="", evidence_prior="", evidence_current="")
    )
    schema.validate_reviewed_row(
        reviewed(
            loss_label="none",
            loss_types="",
            not_loss_reason="relocated",
            evidence_current="We have a long-term strategic partnership with OpenAI.",
        )
    )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"loss_label": ""}, "none, partial o total"),
        ({"confidence": ""}, "confianza"),
        ({"loss_types": ""}, "tipo de pérdida"),
        ({"loss_types": "exposure|risk"}, "tipo de pérdida"),
        ({"loss_types": "exposure|exposure"}, "sin repetir"),
        ({"not_loss_reason": "relocated"}, "solo se usa con none"),
        ({"evidence_prior": " "}, "elemento perdido"),
        ({"evidence_current": ""}, "no encontrado en 1A/1C"),
        ({"loss_label": "none", "not_loss_reason": ""}, "no lleva tipos"),
        (
            {"loss_label": "none", "loss_types": "", "not_loss_reason": "moved"},
            "motivo de no pérdida",
        ),
        (
            {"loss_label": "none", "loss_types": "", "not_loss_reason": "split", "evidence_current": ""},
            "dónde se conserva",
        ),
    ],
)
def test_rejects_rows_that_break_the_definition(schema, overrides, message) -> None:
    with pytest.raises(ValueError, match=message):
        schema.validate_reviewed_row(reviewed(**overrides))


def test_base_rows_must_be_pending_prior_year_factors(schema) -> None:
    schema.validate_base_row(base_row())
    schema.validate_base_row(base_row(comparison_scope="prior_only"))
    with pytest.raises(ValueError, match="factor del 10-K anterior"):
        schema.validate_base_row(base_row(comparison_scope="current_only"))
    with pytest.raises(ValueError, match="pendiente y sin respuestas"):
        schema.validate_base_row(base_row(loss_label="none"))


def test_current_item_1a_is_read_from_the_sample_folder_only(tmp_path) -> None:
    module = server_module()
    root = tmp_path / "loss-sample"
    (root / "current_item_1a").mkdir(parents=True)
    (root / "current_item_1a" / "AAPL_2024_2025.md").write_text("# AAPL\n\nBody", encoding="utf-8")
    (tmp_path / "secret.md").write_text("secret", encoding="utf-8")
    reference = "risk-transition-calibration/information-loss-dev-v0/current_item_1a/AAPL_2024_2025.md"
    payload = module.loss_current_item_1a({"current_item_1a_file": reference}, root)
    assert payload["markdown"].startswith("# AAPL")
    for bad in (
        "news-calibration/README.md",
        "current_item_1a/../secret.md",
        "current_item_1a/missing.md",
        "current_item_1a/notes.txt",
    ):
        with pytest.raises(ValueError, match="no pertenece"):
            module.loss_current_item_1a({"current_item_1a_file": bad}, root)


def test_dev_sample_loads_with_the_loss_schema() -> None:
    module = server_module()
    repository = module.CsvAnnotationRepository(
        root=module.LOSS_DATA,
        schema=module.LossAnnotationSchema(),
        reviewers=module.REVIEWERS,
        flat_layout=True,
    )
    assert repository.list_samples() == ["information_loss_dev_set.csv"]
    _, _, rows = repository.read_sample("information_loss_dev_set.csv")
    assert len(rows) == 30
    for row in rows:
        assert module.loss_current_item_1a(row, repository.root)["markdown"]
