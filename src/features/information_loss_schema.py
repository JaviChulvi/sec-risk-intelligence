"""Annotation schema of the information-loss label (definition v0, points A-D closed).

Standard library only: the hosted calibration app imports this module without
loading ``src.features`` (and its pandas or SEC-crawler dependencies).
See ``reports/definicion_perdida_informacion_borrador_2026-12-18.md`` (section 4).
"""

from __future__ import annotations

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

LOSS_LABELS = frozenset({"none", "partial", "total"})
LOSS_TYPES = frozenset({
    "exposure",
    "quantification",
    "occurred_fact",
    "causal_channel",
    "consequence",
    "mitigation",
    "generalization",
})
NOT_LOSS_REASONS = frozenset({
    "relocated",
    "split",
    "merged_intact",
    "rewritten",
    "more_specific",
    "temporal_update",
    "regulatory_restructure",
})
CONFIDENCE_LEVELS = frozenset({"high", "medium", "low"})
# The unit is a prior-year factor: rows that only exist in year t are out of scope.
LOSS_COMPARISON_SCOPES = frozenset({"both_years", "prior_only"})
# Several loss types are stored in one CSV cell, as the news families are.
LOSS_TYPE_SEPARATOR = "|"


def split_loss_types(value: str) -> list[str]:
    return [item for item in value.split(LOSS_TYPE_SEPARATOR) if item]


def loss_annotation_error(row: dict[str, str]) -> str:
    """Return why a reviewed row breaks the definition, or an empty string."""
    label = row["loss_label"]
    if label not in LOSS_LABELS:
        return "Indica si se conserva la información: none, partial o total."
    if row["confidence"] not in CONFIDENCE_LEVELS:
        return "Indica la confianza de la anotación."
    types = split_loss_types(row["loss_types"])
    reason = row["not_loss_reason"]
    if label == "none":
        if types:
            return "Una fila sin pérdida no lleva tipos de pérdida."
        if reason and reason not in NOT_LOSS_REASONS:
            return "El motivo de no pérdida no es válido."
        if reason and not row["evidence_current"].strip():
            return "Cita dónde se conserva la información en el 10-K del año t."
        return ""
    if not types or len(set(types)) != len(types) or not set(types) <= LOSS_TYPES:
        return "Elige al menos un tipo de pérdida válido, sin repetir."
    if reason:
        return "El motivo de no pérdida solo se usa con none."
    if not row["evidence_prior"].strip():
        return "Cita el elemento perdido del 10-K del año t-1."
    if not row["evidence_current"].strip():
        return "Indica la evidencia del año t o escribe «no encontrado en 1A/1C»."
    return ""
