"""Render the executive progress report and append its two existing guides."""

from __future__ import annotations

import html
import re
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Spacer

from generate_risk_news_annotation_guide_pdf import (
    GRID,
    MUTED,
    NAVY,
    TEAL,
    RiskNewsAnnotationGuidePdf,
)


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports/informe_ejecutivo_avances_tfm_2026-12-10.md"
OUTPUT = ROOT / "output/pdf/informe_ejecutivo_avances_tfm_2026-12-10.pdf"
PACKET = ROOT / "output/pdf/informe_avances_tfm_con_anexos_2026-12-10.pdf"
ANNEXES = (
    ROOT / "output/pdf/risk_news_annotation_guide.pdf",
    ROOT / "output/pdf/annual_risk_transition_annotation_guide.pdf",
)


def inline_markup(value: str) -> str:
    """Convert the report's small Markdown subset to ReportLab paragraph markup."""
    escaped = html.escape(value)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)
    escaped = re.sub(r"\*(.+?)\*", r"<i>\1</i>", escaped)
    return re.sub(r"`(.+?)`", r"<font name='Courier'>\1</font>", escaped)


class TfmProgressReportPdf(RiskNewsAnnotationGuidePdf):
    """Reuse the guides' visual system for the one-page tutor update."""

    def __init__(self) -> None:
        super().__init__(OUTPUT)
        self.styles["report_body"] = ParagraphStyle(
            "ReportBody", parent=self.styles["body"], fontSize=9.1,
            leading=12.8, spaceAfter=7,
        )
        self.styles["report_title"] = ParagraphStyle(
            "ReportTitle", parent=self.styles["title"], fontSize=22,
            leading=25, spaceAfter=4,
        )
        self.styles["report_subtitle"] = ParagraphStyle(
            "ReportSubtitle", parent=self.styles["small"], fontSize=9,
            leading=12, textColor=MUTED, spaceAfter=13,
        )
        self.styles["report_section"] = ParagraphStyle(
            "ReportSection", parent=self.styles["section"], fontSize=11.4,
            leading=13, spaceBefore=5, spaceAfter=5,
        )
        self.styles["report_step"] = ParagraphStyle(
            "ReportStep", parent=self.styles["report_body"], leftIndent=13,
            firstLineIndent=-13, spaceAfter=4,
        )
        self.styles["report_annex"] = ParagraphStyle(
            "ReportAnnex", parent=self.styles["small"], fontSize=8,
            leading=10.5, spaceBefore=6,
        )

    def _draw_header_footer(self, canvas, document) -> None:
        canvas.saveState()
        width, height = A4
        canvas.setFillColor(TEAL)
        canvas.rect(20 * mm, height - 19 * mm, 10 * mm, 1.6 * mm, fill=1, stroke=0)
        canvas.setStrokeColor(GRID)
        canvas.line(20 * mm, 14 * mm, width - 20 * mm, 14 * mm)
        canvas.setFillColor(MUTED)
        canvas.setFont("Helvetica", 7)
        canvas.drawString(20 * mm, 9.5 * mm, "TFM · Riesgos en las siete magníficas")
        canvas.drawRightString(width - 20 * mm, 9.5 * mm, "10 de diciembre de 2026")
        canvas.restoreState()

    def build(self) -> None:
        lines = SOURCE.read_text(encoding="utf-8").splitlines()
        story = []
        for line in lines:
            if not line.strip():
                continue
            if line.startswith("# "):
                story.append(self._p(inline_markup(line[2:]), "report_title"))
            elif line.startswith("## "):
                story.append(self._p(inline_markup(line[3:]), "report_section"))
            elif line.startswith("**TFM ·"):
                story.append(self._p(inline_markup(line.strip("*")), "report_subtitle"))
            elif line.startswith("**Anexos:"):
                story.append(Spacer(1, 3))
                story.append(self._p(inline_markup(line), "report_annex"))
            elif re.match(r"^\d+\. ", line):
                story.append(self._p(inline_markup(line), "report_step"))
            else:
                story.append(self._p(inline_markup(line), "report_body"))

        doc = SimpleDocTemplate(
            str(OUTPUT), pagesize=A4,
            leftMargin=20 * mm, rightMargin=20 * mm,
            topMargin=27 * mm, bottomMargin=20 * mm,
            title="Informe ejecutivo de avances del TFM",
            author="Equipo TFM - SEC Risk Intelligence",
        )
        doc.build(story, onFirstPage=self._draw_header_footer)
        if len(PdfReader(OUTPUT).pages) != 1:
            raise RuntimeError("The executive report must fit on one page")

        writer = PdfWriter()
        for path in (OUTPUT, *ANNEXES):
            writer.append(str(path))
        writer.add_metadata({"/Title": "Informe ejecutivo de avances del TFM con anexos"})
        with PACKET.open("wb") as stream:
            writer.write(stream)


if __name__ == "__main__":
    TfmProgressReportPdf().build()
