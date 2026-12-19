"use strict";

// Information-loss view (definition v0, points A-D closed). The vocabularies and
// rules mirror src/features/information_loss_schema.py, which validates on save.

import {CalibrationSession} from "./calibration-core.js";
import {renderFactorComparison} from "./factor-cards.js";
import {$, COMPANY_NAMES, ReviewPage} from "./review-page.js";

const session = new CalibrationSession({
  storagePrefix: "sec-information-loss-review-v0:",
  apiPrefix: "/api/losses",
});

const LOSS_TYPES = [
  ["exposure", "Exposición: entidades, regiones, productos, clientes o proveedores (exposure)"],
  ["quantification", "Cuantificación: cifras, porcentajes, importes o plazos (quantification)"],
  ["occurred_fact", "Hecho ocurrido: algo que ya sucedió (occurred_fact)"],
  ["causal_channel", "Canal causal: por qué o cómo se produciría el daño (causal_channel)"],
  ["consequence", "Consecuencia concreta (consequence)"],
  ["mitigation", "Mitigación: medidas que se tienen o no (mitigation)"],
  ["generalization", "Generalización: lo concreto pasa a genérico (generalization)"],
];
const NOT_LOSS_REASONS = [
  ["", "Sin cambios en el texto"],
  ["relocated", "Reubicado en otro factor (relocated)"],
  ["split", "Dividido en varios factores (split)"],
  ["merged_intact", "Fusionado sin pérdida (merged_intact)"],
  ["rewritten", "Reescrito con la misma información (rewritten)"],
  ["more_specific", "Más específico en t (more_specific)"],
  ["temporal_update", "Actualización temporal (temporal_update)"],
  ["regulatory_restructure", "Reestructuración por la SEC 2020 o el Item 1C (regulatory_restructure)"],
];
const LOSS_LABELS = new Set(["none", "partial", "total"]);
const CONFIDENCE = new Set(["high", "medium", "low"]);
const SEPARATOR = "|";
const SCOPE_TEXT = {
  both_years: "con factor emparejado",
  prior_only: "sin contraparte en t",
};
const SCOPE_HELP = {
  both_years: "El emparejador léxico propone el factor de la derecha. Si falta algo, búscalo también en el resto del Item 1A.",
  prior_only: "El emparejador no encontró contraparte en el año t. Busca el contenido en el Item 1A completo antes de decidir.",
};

const lossTypes = value => value.split(SEPARATOR).filter(Boolean);

function selectedLabel() {
  return document.querySelector('[name="loss_label"]:checked')?.value || "";
}

function updateDecisionVisibility() {
  const label = selectedLabel();
  $("loss-types-section").hidden = !(label === "partial" || label === "total");
  $("not-loss-section").hidden = label !== "none";
}

// --- full Item 1A of year t, with search -----------------------------------

const itemView = {blocks: [], matches: [], current: -1, rowId: ""};

function parseItemMarkdown(markdown) {
  const blocks = [];
  for (const raw of markdown.split("\n")) {
    const line = raw.trimEnd();
    if (!line) continue;
    if (line.startsWith("## ")) blocks.push({tag: "h4", text: line.slice(3)});
    else if (line.startsWith("# ")) blocks.push({tag: "h3", text: line.slice(2)});
    else if (/^\*[^*].*\*$/.test(line)) blocks.push({tag: "p", text: line.slice(1, -1), className: "factor-category"});
    else blocks.push({tag: "p", text: line});
  }
  return blocks;
}

function escapeRegExp(text) {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function renderItem() {
  const query = $("item-search").value.trim();
  const pattern = query ? new RegExp(escapeRegExp(query), "gi") : null;
  const fragment = document.createDocumentFragment();
  for (const block of itemView.blocks) {
    const node = document.createElement(block.tag);
    if (block.className) node.className = block.className;
    if (!pattern) {
      node.textContent = block.text;
    } else {
      let last = 0;
      for (const match of block.text.matchAll(pattern)) {
        node.append(block.text.slice(last, match.index));
        const mark = document.createElement("mark");
        mark.textContent = match[0];
        node.append(mark);
        last = match.index + match[0].length;
      }
      node.append(block.text.slice(last));
    }
    fragment.append(node);
  }
  $("item-1a-content").replaceChildren(fragment);
  itemView.matches = [...$("item-1a-content").querySelectorAll("mark")];
  itemView.current = -1;
  const total = itemView.matches.length;
  $("search-count").textContent = query ? (total ? total + " coincidencias" : "Sin coincidencias") : "";
  $("search-previous").disabled = !total;
  $("search-next").disabled = !total;
  if (total) showMatch(0);
}

function showMatch(index) {
  const total = itemView.matches.length;
  if (!total) return;
  itemView.matches[itemView.current]?.classList.remove("current-match");
  itemView.current = (index + total) % total;
  const mark = itemView.matches[itemView.current];
  mark.classList.add("current-match");
  mark.scrollIntoView({block: "center"});
  $("search-count").textContent = (itemView.current + 1) + " de " + total + " coincidencias";
}

function resetItem() {
  itemView.blocks = [];
  itemView.rowId = "";
  $("item-1a-details").open = false;
  $("item-search").value = "";
  $("item-search").disabled = true;
  $("search-count").textContent = "";
  $("search-previous").disabled = true;
  $("search-next").disabled = true;
  $("item-1a-status").textContent = "Abre este panel para cargar el Item 1A del año t.";
  $("item-1a-content").replaceChildren();
}

async function loadItem() {
  const state = session.state;
  const requestedId = state.rows[state.index].transition_id;
  $("item-1a-status").textContent = "Cargando Item 1A…";
  try {
    const payload = await session.request(
      session.apiPrefix + "/current-item-1a?" + new URLSearchParams({
        name: state.filename,
        index: state.index,
      }),
    );
    if (session.state.rows[session.state.index].transition_id !== requestedId) return;
    itemView.blocks = parseItemMarkdown(payload.markdown);
    itemView.rowId = requestedId;
    $("item-search").disabled = false;
    $("item-1a-status").textContent = "Fuente: " + payload.path;
    renderItem();
    $("item-search").focus();
  } catch (error) {
    $("item-1a-status").textContent = "No se pudo cargar el Item 1A: " + error.message;
  }
}

// --- ReviewPage hooks ------------------------------------------------------

function renderRow(row) {
  $("company").textContent = (COMPANY_NAMES[row.company] || row.company) + " · " + row.company;
  $("period").textContent = row.prior_report_date + " → " + row.current_report_date;
  $("scope").textContent = SCOPE_TEXT[row.comparison_scope] || row.comparison_scope;
  $("loss-title").textContent = row.prior_heading || row.transition_id;
  $("scope-help").textContent = SCOPE_HELP[row.comparison_scope] || "";
  renderFactorComparison(row, {missingText: "Sin contraparte propuesta en el año t"});
  document.querySelectorAll('[name="loss_label"]').forEach(input => {
    input.checked = input.value === row.loss_label;
  });
  const types = new Set(lossTypes(row.loss_types));
  document.querySelectorAll('[name="loss_types"]').forEach(input => {
    input.checked = types.has(input.value);
  });
  $("not_loss_reason").value = row.not_loss_reason;
  $("evidence_prior").value = row.evidence_prior;
  $("evidence_current").value = row.evidence_current;
  $("confidence").value = row.confidence;
  $("notes").value = row.notes;
  resetItem();
  updateDecisionVisibility();
}

function readForm(row) {
  row.loss_label = selectedLabel();
  const isLoss = row.loss_label === "partial" || row.loss_label === "total";
  row.loss_types = isLoss
    ? [...document.querySelectorAll('[name="loss_types"]:checked')].map(input => input.value).join(SEPARATOR)
    : "";
  row.not_loss_reason = row.loss_label === "none" ? $("not_loss_reason").value : "";
  row.evidence_prior = $("evidence_prior").value;
  row.evidence_current = $("evidence_current").value;
  row.confidence = $("confidence").value;
  row.notes = $("notes").value;
  updateDecisionVisibility();
}

function validationError(row) {
  if (!LOSS_LABELS.has(row.loss_label)) return "Indica si se conserva la información.";
  if (!CONFIDENCE.has(row.confidence)) return "Selecciona el nivel de confianza.";
  if (row.loss_label === "none") {
    if (row.not_loss_reason && !row.evidence_current.trim()) {
      return "Cita dónde se conserva la información en el 10-K del año t.";
    }
    return "";
  }
  if (!lossTypes(row.loss_types).length) return "Elige al menos un tipo de pérdida.";
  if (!row.evidence_prior.trim()) return "Cita el elemento perdido del 10-K del año t-1.";
  if (!row.evidence_current.trim()) return "Indica la evidencia del año t o escribe «no encontrado en 1A/1C».";
  return "";
}

$("loss-types").replaceChildren(...LOSS_TYPES.map(([value, label]) => {
  const wrapper = document.createElement("label");
  const input = document.createElement("input");
  input.type = "checkbox";
  input.name = "loss_types";
  input.value = value;
  wrapper.append(input, label);
  return wrapper;
}));
$("not_loss_reason").replaceChildren(...NOT_LOSS_REASONS.map(([value, label]) => new Option(label, value)));

const page = new ReviewPage({
  session,
  renderRow,
  readForm,
  validationError,
  rowLabel: row => row.prior_heading || row.transition_id,
  titleId: "loss-title",
  evidenceSelector: ".transition-evidence",
  emptyMessage: "No hay muestras en risk-transition-calibration/information-loss-dev-v0/.",
});

$("item-1a-details").addEventListener("toggle", event => {
  const row = session.state?.rows[session.state.index];
  if (event.target.open && row && itemView.rowId !== row.transition_id) loadItem();
});
$("item-search").addEventListener("input", renderItem);
$("item-search").addEventListener("keydown", event => {
  if (event.key === "Enter") {
    event.preventDefault();
    showMatch(itemView.current + (event.shiftKey ? -1 : 1));
  }
});
$("search-previous").addEventListener("click", () => showMatch(itemView.current - 1));
$("search-next").addEventListener("click", () => showMatch(itemView.current + 1));
$("diff-toggle").addEventListener("change", () => {
  if (session.state) {
    renderFactorComparison(session.state.rows[session.state.index], {
      missingText: "Sin contraparte propuesta en el año t",
    });
  }
});
page.start();
