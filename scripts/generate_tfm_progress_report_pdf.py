"""Render the executive progress report and append its two existing guides."""

from __future__ import annotations

from pathlib import Path

from pypdf import PdfWriter

from markdown_report_pdf import MarkdownReportPdf


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports/informe_ejecutivo_avances_tfm_2026-12-10.md"
OUTPUT = ROOT / "output/pdf/informe_ejecutivo_avances_tfm_2026-12-10.pdf"
PACKET = ROOT / "output/pdf/informe_avances_tfm_con_anexos_2026-12-10.pdf"
ANNEXES = (
    ROOT / "output/pdf/risk_news_annotation_guide.pdf",
    ROOT / "output/pdf/annual_risk_transition_annotation_guide.pdf",
)


class TfmProgressReportPdf(MarkdownReportPdf):
    """One-page tutor update followed by the annotation guides."""

    def __init__(self) -> None:
        super().__init__(
            SOURCE,
            OUTPUT,
            title="Informe ejecutivo de avances del TFM",
            footer_left="TFM · Riesgos en las siete magníficas",
            footer_right="10 de diciembre de 2026",
            max_pages=1,
        )

    def line_style(self, line: str, *, previous_was_title: bool) -> str | None:
        if line.startswith("**Anexos:"):
            return "report_annex"
        return super().line_style(line, previous_was_title=previous_was_title)

    def build(self) -> Path:
        super().build()
        writer = PdfWriter()
        for path in (OUTPUT, *ANNEXES):
            writer.append(str(path))
        writer.add_metadata({"/Title": "Informe ejecutivo de avances del TFM con anexos"})
        with PACKET.open("wb") as stream:
            writer.write(stream)
        return PACKET


if __name__ == "__main__":
    TfmProgressReportPdf().build()
