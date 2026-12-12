"""Render a small Markdown subset as a PDF with the annotation guides' visual system.

Supported syntax, one block per group of lines:

* ``# Título`` and a following ``**subtítulo**`` line;
* ``## Sección`` and ``### Subsección``;
* paragraphs (consecutive lines are joined), ``1. `` steps and ``- `` bullets;
* pipe tables (``| a | b |`` with a ``|---|`` separator row);
* fenced code blocks (three backticks);
* callouts: ``> **Etiqueta** texto`` (teal) and ``>! **Etiqueta** texto`` (amber);
* inline ``**bold**``, ``*italic*`` and ``code``.

Usage::

    uv run python scripts/markdown_report_pdf.py SOURCE.md OUTPUT.pdf --footer "Texto del pie"
"""

from __future__ import annotations

import argparse
import html
import re
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table, TableStyle

from generate_risk_news_annotation_guide_pdf import (
    GRID,
    MUTED,
    TEAL,
    TEAL_LIGHT,
    RiskNewsAnnotationGuidePdf,
)


CONTENT_WIDTH = A4[0] - 40 * mm
_NUMBERED = re.compile(r"^\d+\. ")
_CALLOUT = re.compile(r"^>(!?)\s*\*\*(.+?)\*\*\s*(.*)$")
_TABLE_SEPARATOR = re.compile(r"^\|?\s*:?-{3,}")


def inline_markup(value: str) -> str:
    """Convert inline Markdown to ReportLab paragraph markup."""
    escaped = html.escape(value)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)
    escaped = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", escaped)
    return re.sub(r"`(.+?)`", r"<font name='Courier'>\1</font>", escaped)


class MarkdownReportPdf(RiskNewsAnnotationGuidePdf):
    """Build a report or design document from a Markdown file."""

    def __init__(
        self,
        source: Path,
        output: Path,
        *,
        title: str,
        footer_left: str,
        footer_right: str = "",
        max_pages: int | None = None,
    ) -> None:
        super().__init__(output)
        self.source = Path(source)
        self.title = title
        self.footer_left = footer_left
        self.footer_right = footer_right
        self.max_pages = max_pages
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
        self.styles["report_subsection"] = ParagraphStyle(
            "ReportSubsection", parent=self.styles["report_body"],
            fontName="Helvetica-Bold", textColor=TEAL, spaceBefore=3, spaceAfter=4,
        )
        self.styles["report_step"] = ParagraphStyle(
            "ReportStep", parent=self.styles["report_body"], leftIndent=13,
            firstLineIndent=-13, spaceAfter=4,
        )
        self.styles["report_bullet"] = ParagraphStyle(
            "ReportBullet", parent=self.styles["report_step"], bulletIndent=2,
        )
        self.styles["report_table_cell"] = ParagraphStyle(
            "ReportTableCell", parent=self.styles["table_cell"], fontSize=7.9, leading=10.2,
        )
        self.styles["report_table_header"] = ParagraphStyle(
            "ReportTableHeader", parent=self.styles["table_header"], fontSize=7.9, leading=10.2,
        )
        self.styles["report_code"] = ParagraphStyle(
            "ReportCode", parent=self.styles["code"], fontSize=7.4, leading=9.4,
        )
        self.styles["report_callout_body"] = ParagraphStyle(
            "ReportCalloutBody", parent=self.styles["callout_body"], fontSize=8.4, leading=11.2,
        )
        self.styles["report_annex"] = ParagraphStyle(
            "ReportAnnex", parent=self.styles["small"], fontSize=8,
            leading=10.5, spaceBefore=6,
        )

    # --- Markdown blocks ---------------------------------------------------

    def line_style(self, line: str, *, previous_was_title: bool) -> str | None:
        """Return the style of a single-line block, or None for a paragraph line.

        Subclasses override it to give special lines their own style.
        """
        if line.startswith("# "):
            return "report_title"
        if line.startswith("## "):
            return "report_section"
        if line.startswith("### "):
            return "report_subsection"
        if previous_was_title and line.startswith("**") and line.endswith("**"):
            return "report_subtitle"
        if _NUMBERED.match(line):
            return "report_step"
        if line.startswith("- "):
            return "report_bullet"
        return None

    def story(self) -> list:
        lines = self.source.read_text(encoding="utf-8").splitlines()
        story: list = []
        paragraph: list[str] = []
        previous_was_title = False

        def flush() -> None:
            if paragraph:
                story.append(self._p(inline_markup(" ".join(paragraph)), "report_body"))
                paragraph.clear()

        index = 0
        while index < len(lines):
            line = lines[index].rstrip()
            stripped = line.strip()
            if not stripped:
                flush()
                index += 1
                continue
            if stripped.startswith("```"):
                flush()
                end = next(
                    (i for i in range(index + 1, len(lines)) if lines[i].strip().startswith("```")),
                    len(lines),
                )
                story.append(self._code(lines[index + 1:end]))
                index = end + 1
                previous_was_title = False
                continue
            if stripped.startswith("|"):
                flush()
                end = index
                while end < len(lines) and lines[end].strip().startswith("|"):
                    end += 1
                story.append(self._markdown_table(lines[index:end]))
                story.append(Spacer(1, 7))
                index = end
                previous_was_title = False
                continue
            callout = _CALLOUT.match(stripped)
            if callout:
                flush()
                story.append(self._callout(
                    inline_markup(callout.group(2)),
                    inline_markup(callout.group(3)),
                    amber=bool(callout.group(1)),
                    widths=(34 * mm, CONTENT_WIDTH - 34 * mm),
                ))
                story.append(Spacer(1, 7))
                index += 1
                previous_was_title = False
                continue
            style = self.line_style(stripped, previous_was_title=previous_was_title)
            if style is None:
                paragraph.append(stripped)
            else:
                flush()
                story.append(self._block(stripped, style))
            previous_was_title = style == "report_title"
            index += 1
        flush()
        return story

    def _block(self, line: str, style: str) -> object:
        text = line
        if style in {"report_title", "report_section", "report_subsection"}:
            text = line.lstrip("#").strip()
        elif style == "report_subtitle":
            text = line.strip("*")
        elif style == "report_bullet":
            return Paragraph(inline_markup(line[2:]), self.styles[style], bulletText="\u2022")
        return self._p(inline_markup(text), style)

    def _code(self, lines: list[str]) -> Table:
        block = Preformatted("\n".join(lines), self.styles["report_code"])
        table = Table([[block]], colWidths=[CONTENT_WIDTH])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), TEAL_LIGHT),
            ("BOX", (0, 0), (-1, -1), 0.45, GRID),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        table.spaceAfter = 7
        return table

    def _markdown_table(self, lines: list[str]) -> Table:
        rows = [
            [cell.strip() for cell in line.strip().strip("|").split("|")]
            for line in lines
            if not _TABLE_SEPARATOR.match(line.strip())
        ]
        columns = max(len(row) for row in rows)
        rows = [row + [""] * (columns - len(row)) for row in rows]
        widths = self._column_widths(rows, columns)
        cells = [
            [
                self._p(
                    inline_markup(cell),
                    "report_table_header" if number == 0 else "report_table_cell",
                )
                for cell in row
            ]
            for number, row in enumerate(rows)
        ]
        return self._table(cells, widths)

    def _column_widths(self, rows: list[list[str]], columns: int) -> list[float]:
        """Give every column room for its longest unbreakable word, then share the rest."""
        size = self.styles["report_table_cell"].fontSize
        padding = 12

        def word_width(word: str) -> float:
            font = "Courier" if word.startswith("`") or word.endswith("`") else "Helvetica-Bold"
            return stringWidth(word.strip("`*(),;:."), font, size)

        minimum = [
            max((word_width(word) for row in rows for word in row[column].split()), default=0) + padding
            for column in range(columns)
        ]
        # Very long identifiers may still wrap: no column claims more than 40 %, and
        # the minimums shrink together if they would not fit on the page.
        minimum = [min(low, CONTENT_WIDTH * 0.4) for low in minimum]
        if sum(minimum) > CONTENT_WIDTH * 0.85:
            minimum = [low * CONTENT_WIDTH * 0.85 / sum(minimum) for low in minimum]
        weights = [min(max(len(row[column]) for row in rows), 60) + 6 for column in range(columns)]
        spare = CONTENT_WIDTH - sum(minimum)
        return [low + spare * weight / sum(weights) for low, weight in zip(minimum, weights)]

    # --- Page and build ----------------------------------------------------

    def _draw_header_footer(self, canvas, document) -> None:
        canvas.saveState()
        width, height = A4
        canvas.setFillColor(TEAL)
        canvas.rect(20 * mm, height - 19 * mm, 10 * mm, 1.6 * mm, fill=1, stroke=0)
        canvas.setStrokeColor(GRID)
        canvas.line(20 * mm, 14 * mm, width - 20 * mm, 14 * mm)
        canvas.setFillColor(MUTED)
        canvas.setFont("Helvetica", 7)
        canvas.drawString(20 * mm, 9.5 * mm, self.footer_left)
        right = self.footer_right or f"Página {document.page}"
        canvas.drawRightString(width - 20 * mm, 9.5 * mm, right)
        canvas.restoreState()

    def build(self) -> Path:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        doc = SimpleDocTemplate(
            str(self.output_path), pagesize=A4,
            leftMargin=20 * mm, rightMargin=20 * mm,
            topMargin=27 * mm, bottomMargin=20 * mm,
            title=self.title,
            author="Equipo TFM - SEC Risk Intelligence",
        )
        doc.build(
            self.story(),
            onFirstPage=self._draw_header_footer,
            onLaterPages=self._draw_header_footer,
        )
        if self.max_pages is not None:
            from pypdf import PdfReader

            pages = len(PdfReader(self.output_path).pages)
            if pages > self.max_pages:
                raise RuntimeError(f"{self.output_path.name} has {pages} pages; limit is {self.max_pages}")
        return self.output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--title", help="PDF metadata title (default: the first heading)")
    parser.add_argument("--footer", default="TFM · SEC Risk Intelligence")
    args = parser.parse_args()
    title = args.title or next(
        (line[2:].strip() for line in args.source.read_text(encoding="utf-8").splitlines() if line.startswith("# ")),
        args.source.stem,
    )
    path = MarkdownReportPdf(args.source, args.output, title=title, footer_left=args.footer).build()
    print(path)


if __name__ == "__main__":
    main()
