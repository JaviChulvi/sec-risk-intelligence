from __future__ import annotations

import csv
import io
from pathlib import Path

import pytest

from src.calibration import (
    CalibrationConflictError,
    CsvAnnotationRepository,
    CsvAnnotationSchema,
)


class ExampleSchema(CsvAnnotationSchema):
    editable_fields = ("review_status", "decision", "reviewer", "notes")
    required_fields = frozenset({"row_id", "text", *editable_fields})

    def identity(self, row: dict[str, str]) -> tuple[str, ...]:
        return (row["row_id"],)

    def validate_base_row(self, row: dict[str, str]) -> None:
        if row["review_status"] != "pending" or row["decision"] or row["notes"]:
            raise ValueError("Base rows must be pending and unanswered")

    def validate_reviewed_row(self, row: dict[str, str]) -> None:
        if row["decision"] not in {"yes", "no"} or not row["notes"].strip():
            raise ValueError("Reviewed rows require a decision and notes")


FIELDS = ("row_id", "text", "review_status", "decision", "reviewer", "notes")


def csv_text(*, text: str = "Source text") -> str:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerow(
        {
            "row_id": "row-1",
            "text": text,
            "review_status": "pending",
            "decision": "",
            "reviewer": "",
            "notes": "",
        }
    )
    return stream.getvalue()


def repository(tmp_path: Path) -> CsvAnnotationRepository:
    result = CsvAnnotationRepository(
        root=tmp_path,
        schema=ExampleSchema(),
        reviewers=("Javi", "Hugo", "Higinio"),
    )
    result.ensure_directories()
    return result


def test_loads_shared_sample_and_saves_independent_reviewer_copy(tmp_path) -> None:
    repo = repository(tmp_path)
    repo.import_sample("pilot.csv", csv_text())

    loaded = repo.load_for_reviewer("pilot.csv", "Javi")
    row = loaded["rows"][0]
    assert row["reviewer"] == "Javi"
    assert row["review_status"] == "pending"
    assert loaded["revision"] == ""

    row.update(review_status="reviewed", decision="yes", notes="Evidence checked")
    new_revision = repo.save_annotations(
        sample_id=loaded["id"],
        filename="pilot.csv",
        reviewer="Javi",
        rows=loaded["rows"],
        expected_revision="",
    )

    assert len(new_revision) == 64
    reloaded = repo.load_for_reviewer("pilot.csv", "Javi")
    assert reloaded["revision"] == new_revision
    assert reloaded["rows"][0]["decision"] == "yes"
    assert not (tmp_path / "annotations" / "pilot_hugo.csv").exists()


def test_rejects_immutable_source_changes_and_stale_revisions(tmp_path) -> None:
    repo = repository(tmp_path)
    repo.import_sample("pilot.csv", csv_text())
    loaded = repo.load_for_reviewer("pilot.csv", "Javi")
    rows = loaded["rows"]
    rows[0]["text"] = "Changed source"

    with pytest.raises(ValueError, match="datos originales"):
        repo.save_annotations(
            sample_id=loaded["id"],
            filename="pilot.csv",
            reviewer="Javi",
            rows=rows,
            expected_revision="",
        )

    rows[0]["text"] = "Source text"
    rows[0].update(review_status="reviewed", decision="yes", notes="Checked")
    revision = repo.save_annotations(
        sample_id=loaded["id"],
        filename="pilot.csv",
        reviewer="Javi",
        rows=rows,
        expected_revision="",
    )
    assert revision
    with pytest.raises(CalibrationConflictError, match="Otra pestaña"):
        repo.save_annotations(
            sample_id=loaded["id"],
            filename="pilot.csv",
            reviewer="Javi",
            rows=rows,
            expected_revision="",
        )


def test_rejects_duplicate_identity_and_conflicting_sample_upload(tmp_path) -> None:
    repo = repository(tmp_path)
    original = csv_text()
    repo.import_sample("pilot.csv", original)
    assert repo.import_sample("pilot.csv", original) == "pilot.csv"

    with pytest.raises(FileExistsError, match="Ya existe otra muestra"):
        repo.import_sample("pilot.csv", csv_text(text="Different text"))

    duplicate = original + original.splitlines(keepends=True)[1]
    with pytest.raises(ValueError, match="duplicadas"):
        repo.import_sample("duplicate.csv", duplicate)


def test_flat_layout_lists_only_shared_samples(tmp_path) -> None:
    repo = CsvAnnotationRepository(
        root=tmp_path,
        schema=ExampleSchema(),
        reviewers=("Javi", "Hugo", "Higinio"),
        flat_layout=True,
    )
    repo.ensure_directories()
    repo.import_sample("pilot.csv", csv_text())
    (tmp_path / "pilot_javi.csv").write_text(csv_text(), encoding="utf-8")
    (tmp_path / "pilot_hugo.csv").write_text(csv_text(), encoding="utf-8")

    assert repo.list_samples() == ["pilot.csv"]
    assert repo.annotation_path("pilot.csv", "Higinio") == tmp_path / "pilot_higinio.csv"
