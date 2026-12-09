"""Schema-driven CSV storage shared by local calibration interfaces."""

from __future__ import annotations

import csv
import hashlib
import io
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Sequence


class CalibrationConflictError(RuntimeError):
    """Raised when a sample or reviewer revision changed before a save."""


class CsvAnnotationSchema(ABC):
    """Dataset-specific identity and validation rules for a shared CSV workflow."""

    editable_fields: tuple[str, ...]
    required_fields: frozenset[str]
    empty_sample_error = "El CSV no contiene filas."
    duplicate_identity_error = "Hay filas duplicadas o sin identificador."
    row_count_error = "La anotación debe conservar todas las filas de la muestra."
    immutable_error = "No se pueden cambiar los datos originales."

    @abstractmethod
    def identity(self, row: dict[str, str]) -> tuple[str, ...]:
        """Return the stable identity that must be unique within one sample."""

    @abstractmethod
    def validate_base_row(self, row: dict[str, str]) -> None:
        """Validate a pristine shared-sample row."""

    @abstractmethod
    def validate_reviewed_row(self, row: dict[str, str]) -> None:
        """Validate a row whose review_status is reviewed."""


class CsvAnnotationRepository:
    """Load, validate and atomically persist per-reviewer CSV annotations."""

    def __init__(
        self,
        *,
        root: Path,
        schema: CsvAnnotationSchema,
        reviewers: Sequence[str],
        flat_layout: bool = False,
    ) -> None:
        self.root = Path(root)
        self.schema = schema
        self.reviewers = tuple(reviewers)
        self.flat_layout = flat_layout
        self.samples_dir = self.root if flat_layout else self.root / "samples"
        self.annotations_dir = self.root if flat_layout else self.root / "annotations"
        if not self.reviewers or len(set(self.reviewers)) != len(self.reviewers):
            raise ValueError("Reviewers must be non-empty and unique")

    @staticmethod
    def digest(raw: bytes) -> str:
        return hashlib.sha256(raw).hexdigest()

    @staticmethod
    def revision(path: Path) -> str:
        return CsvAnnotationRepository.digest(path.read_bytes()) if path.exists() else ""

    def ensure_directories(self) -> None:
        self.samples_dir.mkdir(parents=True, exist_ok=True)
        self.annotations_dir.mkdir(parents=True, exist_ok=True)

    def list_samples(self) -> list[str]:
        reviewer_suffixes = tuple(
            f"_{reviewer.casefold()}.csv" for reviewer in self.reviewers
        )
        return sorted(
            path.name
            for path in self.samples_dir.iterdir()
            if path.suffix.lower() == ".csv"
            and path.is_file()
            and not path.is_symlink()
            and not (
                self.flat_layout
                and path.name.casefold().endswith(reviewer_suffixes)
            )
        )

    def sample_path(self, name: str) -> Path:
        if (
            not name
            or Path(name).name != name
            or "\\" in name
            or not name.lower().endswith(".csv")
        ):
            raise ValueError("El nombre debe ser un archivo CSV, sin directorios.")
        path = self.samples_dir / name
        if path.is_symlink():
            raise ValueError("La muestra debe ser un archivo dentro de la carpeta samples.")
        return path

    def annotation_path(self, filename: str, reviewer: str) -> Path:
        if reviewer not in self.reviewers:
            allowed = ", ".join(self.reviewers[:-1]) + (
                f" o {self.reviewers[-1]}" if len(self.reviewers) > 1 else self.reviewers[0]
            )
            raise ValueError(f"Selecciona {allowed}.")
        return self.annotations_dir / f"{Path(filename).stem}_{reviewer.lower()}.csv"

    def parse_sample(self, raw: bytes) -> tuple[list[str], list[dict[str, str]]]:
        table = list(
            csv.reader(
                io.StringIO(raw.decode("utf-8-sig"), newline=""),
                strict=True,
            )
        )
        if len(table) < 2:
            raise ValueError(self.schema.empty_sample_error)
        headers = table[0]
        if len(set(headers)) != len(headers) or not self.schema.required_fields.issubset(
            headers
        ):
            raise ValueError("Faltan columnas de revisión o hay columnas repetidas.")
        rows: list[dict[str, str]] = []
        identities: set[tuple[str, ...]] = set()
        for values in table[1:]:
            if not values:
                continue
            if len(values) != len(headers):
                raise ValueError("Todas las filas deben tener el mismo número de columnas.")
            row = dict(zip(headers, values))
            identity = self.schema.identity(row)
            if not all(identity) or identity in identities:
                raise ValueError(self.schema.duplicate_identity_error)
            self.schema.validate_base_row(row)
            identities.add(identity)
            rows.append(row)
        if not rows:
            raise ValueError(self.schema.empty_sample_error)
        return headers, rows

    def read_sample(self, name: str) -> tuple[str, list[str], list[dict[str, str]]]:
        raw = self.sample_path(name).read_bytes()
        headers, rows = self.parse_sample(raw)
        return self.digest(raw), headers, rows

    def load_for_reviewer(self, name: str, reviewer: str) -> dict[str, object]:
        sample_id, headers, base = self.read_sample(name)
        path = self.annotation_path(name, reviewer)
        rows = [{**row, "reviewer": reviewer} for row in base]
        if path.exists():
            with path.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.validate_annotations(headers, base, rows, reviewer)
        return {
            "id": sample_id,
            "filename": name,
            "headers": headers,
            "rows": rows,
            "reviewer": reviewer,
            "revision": self.revision(path),
        }

    def import_sample(self, name: str, text: str) -> str:
        raw = text.encode("utf-8")
        self.parse_sample(raw)
        path = self.sample_path(name)
        if path.exists():
            if path.read_bytes().decode("utf-8-sig") != text.removeprefix("\ufeff"):
                raise FileExistsError(
                    "Ya existe otra muestra con ese nombre. Renombra el CSV antes de cargarlo."
                )
        else:
            path.write_bytes(raw)
        return name

    def validate_annotations(
        self,
        headers: list[str],
        base: list[dict[str, str]],
        rows: list[dict[str, str]],
        reviewer: str,
    ) -> None:
        if not isinstance(rows, list) or len(rows) != len(base):
            raise ValueError(self.schema.row_count_error)
        editable = set(self.schema.editable_fields)
        for original, row in zip(base, rows):
            if (
                not isinstance(row, dict)
                or set(row) != set(headers)
                or not all(isinstance(value, str) for value in row.values())
            ):
                raise ValueError("El formato de las filas no coincide con la muestra.")
            if any(row[field] != original[field] for field in headers if field not in editable):
                raise ValueError(self.schema.immutable_error)
            if row["reviewer"] != reviewer or row["review_status"] not in {
                "pending",
                "reviewed",
            }:
                raise ValueError("El revisor o el estado de la fila no son válidos.")
            if row["review_status"] == "reviewed":
                self.schema.validate_reviewed_row(row)

    def save_annotations(
        self,
        *,
        sample_id: str,
        filename: str,
        reviewer: str,
        rows: list[dict[str, str]],
        expected_revision: str,
    ) -> str:
        current_id, headers, base = self.read_sample(filename)
        if current_id != sample_id:
            raise CalibrationConflictError(
                "La muestra ha cambiado. Descarga tu borrador y recarga el archivo."
            )
        path = self.annotation_path(filename, reviewer)
        if expected_revision != self.revision(path):
            raise CalibrationConflictError(
                "Otra pestaña ha guardado cambios. Descarga tu borrador antes de recargar lo guardado."
            )
        self.validate_annotations(headers, base, rows, reviewer)
        self._write_annotations(path, headers, rows)
        return self.revision(path)

    @staticmethod
    def _write_annotations(
        path: Path,
        headers: list[str],
        rows: list[dict[str, str]],
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8-sig",
            newline="",
            dir=path.parent,
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=headers)
            writer.writeheader()
            writer.writerows(rows)
        try:
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
