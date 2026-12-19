"use strict";

import {CalibrationSession} from "./calibration-core.js";
import {renderFactorComparison} from "./factor-cards.js";
import {$, COMPANY_NAMES, ReviewPage} from "./review-page.js";

const session = new CalibrationSession({
  storagePrefix: "sec-transition-review-v2:",
  apiPrefix: "/api/transitions",
});

const CATEGORY_OPTIONS = {
  both_years: [
    ["", "Selecciona una categoría"],
    ["unchanged", "Sin cambios (unchanged)"],
    ["editorial", "Cambio editorial (editorial)"],
    ["incremental", "Cambio incremental (incremental)"],
    ["substantive", "Cambio sustantivo (substantive)"],
    ["unclear", "Categoría no clara (unclear)"],
  ],
  current_only: [["added", "Factor añadido (added)"]],
  prior_only: [["removed", "Factor eliminado (removed)"]],
};

const SCOPE_HELP = {
  both_years: "Compara ambos factores. Si el matching es correcto, clasifica el cambio entre los cinco tipos aplicables.",
  current_only: "El factor solo aparece en el 10-K actual. Confirma added únicamente si no existe correspondencia razonable en el año anterior.",
  prior_only: "El factor solo aparece en el 10-K anterior. Confirma removed únicamente si no existe correspondencia razonable en el año actual.",
};

function factorTitle(row) {
  return row.current_heading || row.prior_heading || row.transition_id;
}

function setCategoryOptions(scope, selected) {
  const options = CATEGORY_OPTIONS[scope] || CATEGORY_OPTIONS.both_years;
  $("annotated_change_type").replaceChildren(
    ...options.map(([value, label]) => new Option(label, value)),
  );
  $("annotated_change_type").value = options.some(([value]) => value === selected)
    ? selected
    : "";
}

function updateDecisionVisibility() {
  const state = session.state;
  const row = state.rows[state.index];
  const decision = document.querySelector('[name="match_correct"]:checked')?.value || "";
  $("category-section").hidden = decision !== "yes";
  if (decision === "yes" && row.comparison_scope !== "both_years") {
    $("annotated_change_type").value = row.comparison_scope === "current_only"
      ? "added"
      : "removed";
  }
}

function renderFactorList(title, block) {
  const section = document.createElement("section");
  const heading = document.createElement("h3");
  heading.textContent = title + " · " + block.report_date;
  const list = document.createElement("ol");
  for (const factor of block.factors) {
    const item = document.createElement("li");
    const category = factor.category ? factor.category + " · " : "";
    item.textContent = category + factor.heading;
    list.append(item);
  }
  section.append(heading, list);
  return section;
}

async function loadFactorIndex() {
  const state = session.state;
  const row = state.rows[state.index];
  const requestedId = row.transition_id;
  $("factor-index-status").textContent = "Cargando índice…";
  $("factor-index-content").replaceChildren();
  try {
    const payload = await session.request(
      session.apiPrefix + "/factor-index?" + new URLSearchParams({
        name: state.filename,
        index: state.index,
      }),
    );
    if (session.state.rows[session.state.index].transition_id !== requestedId) return;
    $("factor-index-content").append(
      renderFactorList("10-K anterior", payload.prior),
      renderFactorList("10-K actual", payload.current),
    );
    $("factor-index-status").textContent = "Índice sin etiquetas automáticas.";
  } catch (error) {
    $("factor-index-status").textContent = "No se pudo cargar el índice: " + error.message;
  }
}

function renderRow(row) {
  $("company").textContent = (COMPANY_NAMES[row.company] || row.company) + " · " + row.company;
  $("period").textContent = row.prior_report_date + " → " + row.current_report_date;
  $("scope").textContent = row.comparison_scope;
  $("transition-title").textContent = factorTitle(row);
  $("scope-help").textContent = SCOPE_HELP[row.comparison_scope] || "";
  renderFactorComparison(row);
  document.querySelectorAll('[name="match_correct"]').forEach(input => {
    input.checked = input.value === row.match_correct;
  });
  setCategoryOptions(row.comparison_scope, row.annotated_change_type);
  $("confidence").value = row.confidence;
  $("notes").value = row.notes;
  $("factor-index-details").open = false;
  $("factor-index-status").textContent = "Abre este panel para cargar los encabezados.";
  $("factor-index-content").replaceChildren();
  updateDecisionVisibility();
}

function readForm(row) {
  row.match_correct = document.querySelector('[name="match_correct"]:checked')?.value || "";
  if (row.match_correct !== "yes") row.annotated_change_type = "";
  else if (row.comparison_scope === "current_only") row.annotated_change_type = "added";
  else if (row.comparison_scope === "prior_only") row.annotated_change_type = "removed";
  else row.annotated_change_type = $("annotated_change_type").value;
  row.confidence = $("confidence").value;
  row.notes = $("notes").value;
  updateDecisionVisibility();
}

function validationError(row) {
  if (!["yes", "no", "unclear"].includes(row.match_correct)) {
    return "Indica si el emparejamiento es correcto.";
  }
  if (!["high", "medium", "low"].includes(row.confidence)) {
    return "Selecciona el nivel de confianza.";
  }
  if (!row.notes.trim()) return "Escribe una nota con la evidencia de tu decisión.";
  if (row.match_correct !== "yes") {
    return row.annotated_change_type
      ? "Deja la categoría vacía cuando el emparejamiento sea incorrecto o dudoso."
      : "";
  }
  const allowed = new Set((CATEGORY_OPTIONS[row.comparison_scope] || []).map(([value]) => value));
  if (!row.annotated_change_type || !allowed.has(row.annotated_change_type)) {
    return "Selecciona una categoría compatible con la transición.";
  }
  return "";
}

const page = new ReviewPage({
  session,
  renderRow,
  readForm,
  validationError,
  rowLabel: factorTitle,
  titleId: "transition-title",
  evidenceSelector: ".transition-evidence",
  emptyMessage: "No hay muestras de transiciones en risk-transition-calibration/v2/.",
});

$("factor-index-details").addEventListener("toggle", event => {
  if (event.target.open && !$("factor-index-content").children.length) loadFactorIndex();
});
$("diff-toggle").addEventListener("change", () => {
  if (session.state) renderFactorComparison(session.state.rows[session.state.index]);
});
page.start();
