"""Generate the annual risk-transition annotation guide PDF."""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.platypus import PageBreak, SimpleDocTemplate, Spacer, Table, TableStyle

from generate_risk_news_annotation_guide_pdf import (
    GRID,
    MUTED,
    NAVY,
    RiskNewsAnnotationGuidePdf,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "output/pdf/annual_risk_transition_annotation_guide.pdf"


class AnnualRiskTransitionAnnotationGuidePdf(RiskNewsAnnotationGuidePdf):
    """Build a compact guide while reusing the news-guide visual system."""

    def __init__(self, output_path: Path = OUTPUT_PATH) -> None:
        super().__init__(output_path=output_path)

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
        canvas.drawString(
            20 * mm,
            9 * mm,
            "Guía de anotación de cambios entre factores de riesgo 10-K - versión 1.0",
        )
        canvas.drawRightString(width - 20 * mm, 9 * mm, f"Página {document.page}")
        canvas.restoreState()

    def _decision_steps(self) -> Table:
        steps = [
            ("1", "<b>Leer ambos textos completos.</b> Comparar encabezado, cuerpo, categoría y contexto anual."),
            ("2", "<b>Validar el emparejamiento.</b> Usar <font name='Courier'>yes</font> si representan el mismo riesgo; <font name='Courier'>no</font> si son riesgos distintos; <font name='Courier'>unclear</font> si no puede decidirse."),
            ("3", "<b>Clasificar solo emparejamientos válidos.</b> Si <font name='Courier'>match_correct=yes</font>, elegir exactamente una de las siete categorías."),
            ("4", "<b>No inventar una categoría.</b> Si el emparejamiento es incorrecto o dudoso, dejar <font name='Courier'>annotated_change_type</font> vacío y explicar la alternativa en <font name='Courier'>notes</font>."),
            ("5", "<b>Cerrar la fila.</b> Añadir confianza y justificación; después cambiar <font name='Courier'>review_status</font> de <font name='Courier'>pending</font> a <font name='Courier'>reviewed</font>."),
        ]
        rows = [
            [self._p(number, "number"), self._p(text, "body_tight")]
            for number, text in steps
        ]
        table = Table(rows, colWidths=[5 * mm, 161 * mm])
        table.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 0),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                    ("TOPPADDING", (0, 0), (-1, -1), 1),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 1),
                ]
            )
        )
        return table

    def _page_one(self) -> list:
        match_rows = [
            ["VALOR", "CUÁNDO USARLO", "CATEGORÍA HUMANA"],
            ["<font name='Courier'><b>yes</b></font>", "Los dos factores representan el mismo riesgo. En filas de un solo año, se verificó que no hay correspondencia razonable.", "Obligatoria: una de las siete categorías."],
            ["<font name='Courier'><b>no</b></font>", "Son riesgos diferentes o el supuesto añadido/eliminado tiene una correspondencia omitida.", "Dejar vacía y explicar la alternativa."],
            ["<font name='Courier'><b>unclear</b></font>", "La evidencia disponible no permite decidir el emparejamiento.", "Dejar vacía y justificar la duda."],
        ]
        scope_rows = [
            ["BOTH_YEARS", "CURRENT_ONLY", "PRIOR_ONLY"],
            ["Comparar factor anterior y actual.", "Candidato a <font name='Courier'>added</font>; revisar el año anterior.", "Candidato a <font name='Courier'>removed</font>; revisar el año actual."],
        ]
        return [
            self._p("GUÍA OPERATIVA - PILOTO DE CALIBRACIÓN", "kicker"),
            self._p("Cambios entre factores de riesgo 10-K", "title"),
            self._table(
                [["<b>Unidad:</b> transición anual de un factor", "<b>Piloto:</b> 24 filas", "<b>Split:</b> solo train"]],
                [70 * mm, 45 * mm, 51 * mm],
                header=False,
                compact=True,
            ),
            Spacer(1, 5),
            self._section("Objetivo"),
            self._p(
                "Decidir si el emparejamiento propuesto es correcto y, cuando lo sea, clasificar el cambio de la <b>divulgación documental</b>. No se evalúa todavía si la exposición económica real cambió ni si el texto anticipa noticias futuras."
            ),
            self._callout(
                "REGLA DE<br/>INDEPENDENCIA",
                "No consultar noticias, la categoría automática ni las respuestas de otros miembros. Cada persona trabaja únicamente sobre su copia hasta completar las 24 filas.",
                amber=True,
            ),
            Spacer(1, 5),
            self._section("Decisión por fila"),
            self._decision_steps(),
            Spacer(1, 5),
            self._section("Primero: validar el emparejamiento"),
            self._table(match_rows, [20 * mm, 91 * mm, 55 * mm], teal_grid=True, compact=True),
            Spacer(1, 5),
            self._section("Qué significa comparison_scope"),
            self._table(scope_rows, [55.3 * mm] * 3, teal_grid=True, compact=True),
            Spacer(1, 5),
            self._callout(
                "IMPORTANTE",
                "<font name='Courier'>unclear</font> puede describir la categoría o el emparejamiento, pero no ambos a la vez: si el matching es dudoso, usar <font name='Courier'>match_correct=unclear</font> y dejar la categoría vacía.",
                widths=(28 * mm, 138 * mm),
            ),
        ]

    def _page_two(self) -> list:
        category_rows = [
            ["CATEGORÍA", "DEFINICIÓN OPERATIVA", "COMPROBACIÓN CLAVE"],
            ["<font name='Courier'><b>unchanged</b></font>", "Contenido equivalente después de normalizar espacios, mayúsculas, puntuación o codificación.", "No existe ninguna afirmación informativa nueva o eliminada."],
            ["<font name='Courier'><b>editorial</b></font>", "Reformulación estilística sin cambio de significado económico o causal.", "No cambia causa, consecuencia, alcance, cifra, modalidad ni experiencia."],
            ["<font name='Courier'><b>incremental</b></font>", "Añade, elimina o actualiza un detalle limitado; el riesgo central permanece.", "Aporta información nueva, pero secundaria."],
            ["<font name='Courier'><b>substantive</b></font>", "Cambia materialmente naturaleza, causas, consecuencias, estado, alcance, certeza o mitigación.", "Podría alterar razonablemente la interpretación del riesgo."],
            ["<font name='Courier'><b>added</b></font>", "Factor actual sin correspondencia razonable en el 10-K anterior.", "Descartar renombrado, división y error de matching."],
            ["<font name='Courier'><b>removed</b></font>", "Factor anterior sin correspondencia razonable en el 10-K actual.", "Descartar renombrado, fusión y traslado."],
            ["<font name='Courier'><b>unclear</b></font>", "Matching correcto, pero evidencia insuficiente o contradictoria para una clase segura.", "Se revisó el texto completo y la frontera sigue siendo ambigua."],
        ]
        signals = [
            "Aparición o desaparición de causas, consecuencias, geografías, dependencias o concentraciones.",
            "Cambio de modalidad o certeza: por ejemplo, de <font name='Courier'>may</font> a <font name='Courier'>will</font>.",
            "Nueva cifra, umbral, plazo, mitigación o impacto operativo concreto.",
            "Lenguaje que indica que el incidente ya ocurrió o que la empresa ya lo experimentó.",
            "Cambios pequeños pueden ser materiales; una reescritura extensa puede conservar significado.",
        ]
        return [
            self._p("TAXONOMÍA DE CAMBIOS", "kicker"),
            self._p("Las siete categorías", "title"),
            self._table(category_rows, [30 * mm, 82 * mm, 54 * mm], teal_grid=True, compact=True),
            Spacer(1, 7),
            self._section("Señales que exigen atención"),
            self._bullet_list(signals),
            Spacer(1, 6),
            self._callout(
                "NO DECIDIR<br/>POR LONGITUD",
                "El número de palabras es solo una pista. Una frase breve puede ser sustantiva y una edición extensa puede ser puramente editorial.",
                amber=True,
            ),
            Spacer(1, 7),
            self._section("Añadidos y eliminados"),
            self._p(
                "En filas <font name='Courier'>current_only</font> o <font name='Courier'>prior_only</font>, consultar los encabezados del otro año mediante <font name='Courier'>factor_index</font> o los documentos fuente. Si existe una correspondencia razonable, usar <font name='Courier'>match_correct=no</font>, dejar la categoría vacía e indicar el encabezado alternativo.",
                "body_tight",
            ),
        ]

    def _page_three(self) -> list:
        boundary_rows = [
            ["FRONTERA", "PREGUNTA DE DECISIÓN", "RESULTADO"],
            ["Editorial / incremental", "¿El texto nuevo aporta una afirmación que no podía extraerse razonablemente del anterior?", "No: editorial. Sí, pero secundaria: incremental."],
            ["Incremental / substantive", "¿El cambio altera razonablemente naturaleza, causas, consecuencias, alcance o estado del riesgo?", "Sí: substantive. No, solo precisa: incremental."],
            ["Substantive / added-removed", "¿Existe una correspondencia conceptual entre ambos años, aunque el nombre cambie mucho?", "Sí: substantive. No: added o removed."],
        ]
        fields = [
            ["CAMPO", "VALORES", "REGLA"],
            ["review_status", "pending | reviewed", "Reviewed solo al completar todos los campos aplicables."],
            ["match_correct", "yes | no | unclear", "Siempre se decide antes que la categoría."],
            ["annotated_change_type", "Siete categorías", "Solo cuando match_correct=yes."],
            ["confidence", "high | medium | low", "Confianza en la decisión completa."],
            ["reviewer", "Nombre", "Ya aparece rellenado en cada copia."],
            ["notes", "Texto breve", "Citar la diferencia decisiva o el matching alternativo."],
        ]
        protocol = [
            "Las 24 filas proceden solo de AAPL, MSFT, GOOGL y NVDA, empresas del split <font name='Courier'>train</font>.",
            "AMZN (<font name='Courier'>validation</font>) y META/TSLA (<font name='Courier'>test</font>) permanecen cerrados mientras se ajustan instrucciones y umbrales.",
            "Los tres anotadores reciben las mismas filas y orden; la categoría automática no aparece en el CSV.",
            "El acuerdo se mide por separado para <font name='Courier'>match_correct</font> y para la categoría entre emparejamientos aceptados.",
            "Los desacuerdos se adjudican por consenso; después se congela la guía antes de abrir validación.",
        ]
        special = [
            "<b>División:</b> un factor anterior pasa a varios actuales. El matching uno a uno puede ser insuficiente; documentar todos los encabezados implicados.",
            "<b>Fusión:</b> varios factores anteriores pasan a uno actual. Aplicar el mismo criterio.",
            "<b>Cambio de categoría:</b> no demuestra por sí solo un cambio sustantivo; manda el contenido.",
        ]
        return [
            self._p("FRONTERAS, CAMPOS Y CONTROL DE CALIDAD", "kicker"),
            self._p("Cómo cerrar la anotación", "title"),
            self._section("Tres fronteras decisivas"),
            self._table(boundary_rows, [36 * mm, 82 * mm, 48 * mm], teal_grid=True, compact=True),
            Spacer(1, 6),
            self._section("Campos editables"),
            self._table(fields, [35 * mm, 43 * mm, 88 * mm], compact=True),
            self._p(
                "No editar las columnas comprendidas entre <font name='Courier'>review_order</font> y <font name='Courier'>current_document</font>.",
                "small",
            ),
            Spacer(1, 5),
            self._section("Protocolo del piloto"),
            self._bullet_list(protocol),
            Spacer(1, 5),
            self._section("Casos estructurales especiales"),
            self._bullet_list(special),
            Spacer(1, 5),
            self._callout(
                "NOTA BREVE",
                "Ejemplo: «El texto actual indica que el incidente ya ocurrió y añade un impacto operativo concreto; cambio sustantivo». No resumir el 10-K completo.",
            ),
        ]

    def build(self) -> Path:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        document = SimpleDocTemplate(
            str(self.output_path),
            pagesize=A4,
            leftMargin=22 * mm,
            rightMargin=22 * mm,
            topMargin=27 * mm,
            bottomMargin=19 * mm,
            title="Guía de anotación de cambios entre factores de riesgo 10-K",
            author="Proyecto sec-risk-intelligence",
            subject="Criterios operativos para el piloto de transiciones anuales",
        )
        story = [
            *self._page_one(),
            PageBreak(),
            *self._page_two(),
            PageBreak(),
            *self._page_three(),
        ]
        document.build(
            story,
            onFirstPage=self._draw_header_footer,
            onLaterPages=self._draw_header_footer,
        )
        return self.output_path


if __name__ == "__main__":
    print(AnnualRiskTransitionAnnotationGuidePdf().build())
