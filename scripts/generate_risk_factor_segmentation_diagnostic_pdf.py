"""Document the pilot's Item 1A segmentation defect on one page."""

import csv
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Spacer

from generate_risk_news_annotation_guide_pdf import (
    GRID,
    MUTED,
    NAVY,
    RiskNewsAnnotationGuidePdf,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output/pdf/diagnostico_segmentacion_factores_riesgo_10k.pdf"


class RiskFactorSegmentationDiagnosticPdf(RiskNewsAnnotationGuidePdf):
    """A concise, evidence-based record for the thesis methodology section."""

    def __init__(self, output_path: Path = OUTPUT) -> None:
        super().__init__(output_path)
        self.styles["body"].fontSize = 9.3
        self.styles["body"].leading = 12.8
        self.styles["body"].spaceAfter = 7
        self.styles["table_cell"].fontSize = 8.3
        self.styles["table_cell"].leading = 10.5
        self.styles["small"].fontSize = 8
        self.styles["small"].leading = 10.3
        self.styles["section"].fontSize = 12.2
        self.styles["section"].leading = 15
        self.styles["section"].spaceBefore = 5
        self.styles["section"].spaceAfter = 7

    def _draw_header_footer(self, canvas, document) -> None:
        canvas.saveState()
        width, height = A4
        canvas.setFillColor(NAVY)
        canvas.rect(0, height - 20 * mm, width, 20 * mm, fill=1, stroke=0)
        canvas.setFillColor(colors.white)
        canvas.setFont("Helvetica-Bold", 8)
        canvas.drawString(20 * mm, height - 12.5 * mm, "SEC RISK INTELLIGENCE")
        canvas.setStrokeColor(GRID)
        canvas.setLineWidth(0.6)
        canvas.line(20 * mm, 14 * mm, width - 20 * mm, 14 * mm)
        canvas.setFillColor(MUTED)
        canvas.setFont("Helvetica", 6.8)
        canvas.drawString(20 * mm, 9 * mm, "Registro metodológico - piloto de transiciones anuales")
        canvas.drawRightString(width - 20 * mm, 9 * mm, "1 / 1")
        canvas.restoreState()

    @staticmethod
    def _factor_counts(version: str) -> dict[str, tuple[int, int]]:
        directory = ROOT / "output/annual_risk_transitions/mag7_pilot"
        if version == "v2":
            directory /= "v2"
        result = {}
        for path in directory.glob("*_factor_index.json"):
            data = json.loads(path.read_text(encoding="utf-8"))
            result[data["company"]] = (
                len(data["prior"]["factors"]),
                len(data["current"]["factors"]),
            )
        return result

    @staticmethod
    def _annotation_counts() -> tuple[int, int]:
        path = ROOT / "risk-transition-calibration/v2/annual_risk_transition_pilot_24_higinio.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        return (
            sum(row["review_status"] == "reviewed" for row in rows),
            sum(row["review_status"] == "pending" for row in rows),
        )

    def build(self) -> None:
        v1 = self._factor_counts("v1")
        v2 = self._factor_counts("v2")
        carried, pending = self._annotation_counts()
        if set(v1) != {"AAPL", "GOOGL", "MSFT", "NVDA"} or set(v2) != set(v1):
            raise ValueError("Missing pilot factor indices")
        rows = [["Empresa", "Piloto v1", "Piloto v2", "Patrón observado"]]
        descriptions = {
            "AAPL": "Sin alteración en el recuento.",
            "GOOGL": "Cabecera de página «Alphabet Inc.» promovida a factor.",
            "MSFT": "Títulos en negrita unidos al cuerpo en una misma línea.",
            "NVDA": "Resumen inicial y títulos de categoría promovidos a factores.",
        }
        for company in ("AAPL", "GOOGL", "MSFT", "NVDA"):
            prior_old, current_old = v1[company]
            prior_new, current_new = v2[company]
            rows.append(
                [
                    company,
                    f"{prior_old} / {current_old}",
                    f"{prior_new} / {current_new}",
                    descriptions[company],
                ]
            )

        story = [
            self._p("INCIDENCIA DETECTADA EN EL PILOTO", "kicker"),
            self._p("Segmentación de factores de riesgo en 10-K", "title"),
            self._p(
                "El análisis manual de 24 transiciones de <font name='Courier'>Item 1A</font> "
                "detectó <b>tres filas afectadas directamente por una segmentación incorrecta</b> "
                "(GOOGL, órdenes 14, 22 y 24 de la muestra v1). El error se produce antes del "
                "emparejamiento entre años y altera la unidad de análisis.",
                "body",
            ),
            Spacer(1, 5),
            self._section("Evidencia observada"),
            self._p(
                "En GOOGL, el texto extraído intercalaba número de página y cabecera entre "
                "dos partes de una frase: «more effective / 10. / Alphabet Inc. / monetization)». "
                "La cabecera aparecía como supuesto factor 15 veces en el año anterior y "
                "14 en el actual. En NVDA, el resumen de viñetas precedía al desarrollo de "
                "los riesgos; en MSFT, varios títulos en negrita compartían línea con su cuerpo.",
                "body",
            ),
            self._table(rows, [21 * mm, 24 * mm, 24 * mm, 97 * mm], compact=True),
            self._p(
                "Recuento por documento anterior / actual. Es una comprobación estructural, "
                "no un gold standard de factores correctos.",
                "small",
            ),
            Spacer(1, 5),
            self._section("Causa técnica y corrección"),
            self._p(
                "El detector buscaba líneas completas coincidentes con texto en negrita. "
                "Esto aceptaba cabeceras y categorías como factores, y perdía títulos "
                "cuando el extractor unía título y párrafo. La revisión elimina cabeceras "
                "de página asociadas al nombre del emisor y sus números adyacentes, omite "
                "el resumen cuando existe la sección detallada, reconoce categorías "
                "«Risks Related to...» y separa títulos en negrita al inicio de una línea. "
                "Los subtítulos breves permanecen dentro del cuerpo del factor.",
                "body",
            ),
            Spacer(1, 5),
            self._section("Tratamiento metodológico"),
            self._p(
                f"La muestra v1 y sus anotaciones se conservan como registro del hallazgo. "
                f"La v2 se generó por separado: <b>{carried} anotaciones</b> se trasladaron "
                f"solo tras verificar identidad exacta de ambos textos y <b>{pending} filas</b> "
                "quedan pendientes para Higinio. Las copias locales v2 de Hugo y Javi siguen sin anotar. "
                "La v2 requiere revisión humana antes de usarse como referencia final.",
                "body",
            ),
            Spacer(1, 5),
            self._p(
                "Trazabilidad: risk-transition-calibration/annual_risk_transition_pilot_24_higinio.csv; "
                "risk-transition-calibration/v2/annual_risk_transition_pilot_24_manifest.json; "
                "output/annual_risk_transitions/mag7_pilot/{v1,v2}/*_factor_index.json; "
                "src/text_analysis/risk_factors.py.",
                "small",
            ),
        ]
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        doc = SimpleDocTemplate(
            str(self.output_path),
            pagesize=A4,
            leftMargin=20 * mm,
            rightMargin=20 * mm,
            topMargin=27 * mm,
            bottomMargin=20 * mm,
            title="Diagnóstico de segmentación de factores de riesgo 10-K",
            author="SEC Risk Intelligence",
        )
        doc.build(story, onFirstPage=self._draw_header_footer)


if __name__ == "__main__":
    RiskFactorSegmentationDiagnosticPdf().build()
