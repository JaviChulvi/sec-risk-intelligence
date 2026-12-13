"use strict";

import {
  CalibrationHttpError,
  CalibrationSession,
  downloadCSV,
  nextPendingIndex,
  reviewedCount,
} from "./calibration-core.js";

const $ = id => document.getElementById(id);
const session = new CalibrationSession({
  storagePrefix: "sec-transition-review-v2:",
  apiPrefix: "/api/transitions",
});

const COMPANY_NAMES = {
  AAPL: "Apple",
  MSFT: "Microsoft",
  GOOGL: "Alphabet / Google",
  NVDA: "NVIDIA",
};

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

function notify(message, error = false) {
  $("notice").textContent = message;
  $("notice").className = error ? "" : "success";
  $("notice").hidden = false;
}

function remember() {
  if (!session.remember()) {
    $("saved").textContent = "Sin copia en el navegador. Pulsa Guardar para escribir en disco.";
  }
}

function setBusy(value) {
  session.setBusy(value);
  const state = session.state;
  $("reviewer").disabled = session.busy;
  $("samples").disabled = session.busy || !$("samples").options.length;
  $("csv").disabled = session.busy;
  $("annotation-fields").disabled = session.busy || !state;
  $("export").disabled = session.busy || !state;
  $("jump").disabled = session.busy || !state;
  $("previous").disabled = session.busy || !state || state.index === 0;
  $("next").disabled = session.busy || !state || state.index === state.rows.length - 1;
  $("pending").disabled = session.busy || !state || state.rows.every(row => row.review_status === "reviewed");
  $("reload").disabled = session.busy;
}

async function save() {
  const state = session.state;
  if (!state?.dirty) return;
  setBusy(true);
  $("saved").textContent = "Guardando…";
  try {
    await session.save();
    $("saved").textContent = "Guardado en disco · " + state.reviewer;
    $("notice").hidden = true;
    $("reload").hidden = true;
  } catch (error) {
    $("saved").textContent = "Cambios sin guardar en disco";
    if (error instanceof CalibrationHttpError && error.status === 409) {
      $("reload").hidden = false;
    }
    notify(error.message, true);
    throw error;
  } finally {
    setBusy(false);
  }
}

function factorTitle(row) {
  return row.current_heading || row.prior_heading || row.transition_id;
}

const MAX_MYERS_D = 500;

function myersOps(a, b, maxD = MAX_MYERS_D) {
  const n = a.length;
  const m = b.length;
  const max = Math.min(n + m, maxD);
  const offset = max;
  let v = new Int32Array(2 * max + 1);
  const trace = [];
  for (let d = 0; d <= max; d += 1) {
    trace.push(v.slice());
    for (let k = -d; k <= d; k += 2) {
      let x = k === -d || (k !== d && v[offset + k - 1] < v[offset + k + 1])
        ? v[offset + k + 1]
        : v[offset + k - 1] + 1;
      let y = x - k;
      while (x < n && y < m && a[x] === b[y]) {
        x += 1;
        y += 1;
      }
      v[offset + k] = x;
      if (x >= n && y >= m) {
        const ops = [];
        let cx = n;
        let cy = m;
        for (let step = d; step > 0; step -= 1) {
          const prev = trace[step];
          const ck = cx - cy;
          const prevK = ck === -step || (ck !== step && prev[offset + ck - 1] < prev[offset + ck + 1])
            ? ck + 1
            : ck - 1;
          const prevX = prev[offset + prevK];
          const prevY = prevX - prevK;
          while (cx > prevX && cy > prevY) {
            ops.push(["eq", a[cx - 1]]);
            cx -= 1;
            cy -= 1;
          }
          if (cx === prevX) ops.push(["ins", b[cy - 1]]);
          else ops.push(["del", a[cx - 1]]);
          cx = prevX;
          cy = prevY;
        }
        while (cx > 0 && cy > 0) {
          ops.push(["eq", a[cx - 1]]);
          cx -= 1;
          cy -= 1;
        }
        return ops.reverse();
      }
    }
  }
  return null;
}

function coalesce(segments) {
  const out = [];
  for (const [type, text] of segments) {
    if (!text) continue;
    if (out.length && out[out.length - 1][0] === type) out[out.length - 1][1] += text;
    else out.push([type, text]);
  }
  return out;
}

function diffText(priorText, currentText) {
  if (priorText === currentText) {
    return {
      prior: priorText ? [["eq", priorText]] : [],
      current: currentText ? [["eq", currentText]] : [],
    };
  }
  const tokenize = text => text.match(/\S+|\s+/g) || [];
  const a = tokenize(priorText);
  const b = tokenize(currentText);
  let prefix = 0;
  while (prefix < a.length && prefix < b.length && a[prefix] === b[prefix]) prefix += 1;
  let suffix = 0;
  while (
    suffix < a.length - prefix &&
    suffix < b.length - prefix &&
    a[a.length - 1 - suffix] === b[b.length - 1 - suffix]
  ) suffix += 1;

  const midA = a.slice(prefix, a.length - suffix);
  const midB = b.slice(prefix, b.length - suffix);
  let midOps = myersOps(midA, midB);
  if (!midOps) {
    const sentSplit = text => text.match(/[^.!?\n]+[.!?\n]*|\s+/g) || [];
    midOps = myersOps(sentSplit(midA.join("")), sentSplit(midB.join("")));
  }
  const priorSegs = [];
  const currentSegs = [];
  if (prefix) {
    const head = a.slice(0, prefix).join("");
    priorSegs.push(["eq", head]);
    currentSegs.push(["eq", head]);
  }
  if (midOps) {
    for (const [op, token] of midOps) {
      if (op !== "ins") priorSegs.push([op, token]);
      if (op !== "del") currentSegs.push([op, token]);
    }
  } else {
    if (midA.length) priorSegs.push(["del", midA.join("")]);
    if (midB.length) currentSegs.push(["ins", midB.join("")]);
  }
  if (suffix) {
    const tail = a.slice(a.length - suffix).join("");
    priorSegs.push(["eq", tail]);
    currentSegs.push(["eq", tail]);
  }
  return {prior: coalesce(priorSegs), current: coalesce(currentSegs)};
}

function renderSegments(element, segments, tagName, className) {
  const frag = document.createDocumentFragment();
  for (const [op, text] of segments) {
    if (op === "eq") {
      frag.append(document.createTextNode(text));
    } else {
      const node = document.createElement(tagName);
      node.className = className;
      node.textContent = text;
      frag.append(node);
    }
  }
  element.replaceChildren(frag);
}

function setFactor(prefix, row, diff = null) {
  const heading = row[prefix + "_heading"];
  const body = row[prefix + "_body"];
  const category = row[prefix + "_category"];
  const order = row[prefix + "_factor_order"];
  $(prefix + "-order").textContent = order ? "Factor " + order : "Sin factor";
  $(prefix + "-category").textContent = category || "Sin categoría";
  if (diff && heading) {
    renderSegments($(prefix + "-heading"), diff.heading, prefix === "prior" ? "del" : "ins", prefix === "prior" ? "diff-del" : "diff-ins");
  } else {
    $(prefix + "-heading").textContent = heading || "No existe factor en este año";
  }
  if (diff && body) {
    renderSegments($(prefix + "-body"), diff.body, prefix === "prior" ? "del" : "ins", prefix === "prior" ? "diff-del" : "diff-ins");
  } else {
    $(prefix + "-body").textContent = body || (
      heading ? "El factor no tiene un cuerpo separado del encabezado." : ""
    );
  }
  $(prefix + "-document").textContent = row[prefix + "_document"]
    ? "Documento local: " + row[prefix + "_document"]
    : "";
  $(prefix + "-heading").classList.toggle("missing-factor", !heading);
}

function renderFactorComparison(row) {
  const canDiff = row.comparison_scope === "both_years" && Boolean(row.prior_heading || row.prior_body) && Boolean(row.current_heading || row.current_body);
  $("diff-toggle-wrap").hidden = !canDiff;
  if (canDiff && $("diff-toggle").checked) {
    const headingDiff = diffText(row.prior_heading || "", row.current_heading || "");
    const bodyDiff = diffText(row.prior_body || "", row.current_body || "");
    setFactor("prior", row, {heading: headingDiff.prior, body: bodyDiff.prior});
    setFactor("current", row, {heading: headingDiff.current, body: bodyDiff.current});
  } else {
    setFactor("prior", row);
    setFactor("current", row);
  }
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

function updateProgress() {
  const state = session.state;
  $("progress-label").textContent = reviewedCount(state.rows) + " de " + state.rows.length + " revisadas";
  $("jump").replaceChildren(...state.rows.map((row, index) =>
    new Option(
      (index + 1) + "/" + state.rows.length + " · " + row.company + " · " +
      (row.review_status === "reviewed" ? "Revisada" : "Pendiente") + " · " + factorTitle(row),
      index,
    )));
  $("jump").value = state.index;
  setBusy(session.busy);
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

function render() {
  const state = session.state;
  const row = state.rows[state.index];
  $("reviewer").value = state.reviewer;
  $("samples").value = state.filename;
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
  $("form-error").hidden = true;
  $("saved").textContent = state.dirty
    ? "Borrador pendiente de guardar · " + state.reviewer
    : (state.revision ? "Guardado en disco · " : "Sin anotaciones · ") + state.reviewer;
  $("factor-index-details").open = false;
  $("factor-index-status").textContent = "Abre este panel para cargar los encabezados.";
  $("factor-index-content").replaceChildren();
  updateDecisionVisibility();
  updateProgress();
}

function draft() {
  const state = session.state;
  const row = state.rows[state.index];
  row.match_correct = document.querySelector('[name="match_correct"]:checked')?.value || "";
  if (row.match_correct !== "yes") row.annotated_change_type = "";
  else if (row.comparison_scope === "current_only") row.annotated_change_type = "added";
  else if (row.comparison_scope === "prior_only") row.annotated_change_type = "removed";
  else row.annotated_change_type = $("annotated_change_type").value;
  row.confidence = $("confidence").value;
  row.reviewer = state.reviewer;
  row.notes = $("notes").value;
  row.review_status = "pending";
  session.markDirty();
  $("form-error").hidden = true;
  $("saved").textContent = "Borrador pendiente de guardar · " + state.reviewer;
  updateDecisionVisibility();
  updateProgress();
  remember();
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

async function loadSample(filename, reviewer, discard = false) {
  const {revisionConflict} = await session.loadSample(filename, reviewer, {discard});
  $("notice").hidden = true;
  $("reload").hidden = true;
  if (revisionConflict) {
    notify("Hay cambios más recientes en disco. Descarga tu borrador antes de recargar lo guardado.", true);
    $("reload").hidden = false;
  }
  render();
  remember();
}

async function changeSelection() {
  if (session.busy) return;
  const filename = $("samples").value;
  const reviewer = $("reviewer").value;
  try {
    await save();
    setBusy(true);
    await loadSample(filename, reviewer);
  } catch (error) {
    const state = session.state;
    if (state) {
      $("samples").value = state.filename;
      $("reviewer").value = state.reviewer;
    }
    notify(error.message, true);
  } finally {
    setBusy(false);
  }
}

async function move(index) {
  try {
    await save();
    session.state.index = index;
    render();
    remember();
    $("transition-title").focus({preventScroll: true});
    if (matchMedia("(max-width: 760px)").matches) {
      document.querySelector(".transition-evidence").scrollIntoView({block: "start"});
    }
  } catch {
    $("jump").value = session.state.index;
  }
}

$("factor-index-details").addEventListener("toggle", event => {
  if (event.target.open && !$("factor-index-content").children.length) loadFactorIndex();
});
$("export").addEventListener("click", () => {
  const state = session.state;
  downloadCSV(state.filename, state.reviewer, state.headers, state.rows);
});
$("annotation-fields").addEventListener("input", draft);
$("review").addEventListener("submit", async event => {
  event.preventDefault();
  if (session.busy) return;
  const state = session.state;
  const row = state.rows[state.index];
  const error = validationError(row);
  if (error) {
    $("form-error").textContent = error;
    $("form-error").hidden = false;
    return;
  }
  row.review_status = "reviewed";
  session.markDirty();
  remember();
  try {
    await save();
    const next = nextPendingIndex(state.rows, state.index);
    if (next === -1) {
      updateProgress();
      notify("Muestra terminada y guardada. Puedes descargar tu CSV.");
    } else {
      await move(next);
    }
  } catch {
    // The row and browser draft remain available to retry or download.
  }
});
$("defer").addEventListener("click", () => {
  draft();
  move(Math.min(session.state.index + 1, session.state.rows.length - 1));
});
$("save-draft").addEventListener("click", () => {
  draft();
  save().catch(() => {});
});
$("previous").addEventListener("click", () => move(session.state.index - 1));
$("next").addEventListener("click", () => move(session.state.index + 1));
$("jump").addEventListener("change", event => move(Number(event.target.value)));
$("pending").addEventListener("click", () => {
  const state = session.state;
  const next = state.rows.findIndex(
    (row, index) => index > state.index && row.review_status === "pending",
  );
  move(next === -1
    ? state.rows.findIndex(row => row.review_status === "pending")
    : next);
});
$("reviewer").addEventListener("change", changeSelection);
$("samples").addEventListener("change", changeSelection);
$("diff-toggle").addEventListener("change", () => {
  if (session.state) renderFactorComparison(session.state.rows[session.state.index]);
});
$("reload").addEventListener("click", async () => {
  setBusy(true);
  try {
    await loadSample(session.state.filename, session.state.reviewer, true);
  } catch (error) {
    notify(error.message, true);
  } finally {
    setBusy(false);
  }
});
$("csv").addEventListener("change", async event => {
  const file = event.target.files[0];
  if (!file) return;
  try {
    await save();
    setBusy(true);
    const result = await session.importSample(file.name, await file.text());
    await refreshSamples(result.filename);
  } catch (error) {
    notify(error.message, true);
  } finally {
    setBusy(false);
    event.target.value = "";
  }
});
window.addEventListener("beforeunload", event => {
  if (session.state?.dirty) {
    event.preventDefault();
    event.returnValue = "";
  }
});

async function refreshSamples(selected) {
  const result = await session.listSamples();
  const last = session.lastSelection();
  const reviewer = result.reviewers.includes($("reviewer").value)
    ? $("reviewer").value
    : result.reviewers.includes(last.reviewer)
      ? last.reviewer
      : result.reviewers[0];
  $("reviewer").replaceChildren(...result.reviewers.map(name => new Option(name, name)));
  $("reviewer").value = reviewer;
  $("samples").replaceChildren(...result.samples.map(name => new Option(name, name)));
  const filename = result.samples.includes(selected)
    ? selected
    : result.samples.includes(last.filename)
      ? last.filename
      : result.samples[0];
  if (filename) await loadSample(filename, reviewer);
  else notify("No hay muestras de transiciones en risk-transition-calibration/v2/.");
}

setBusy(true);
refreshSamples()
  .catch(error => notify(error.message, true))
  .finally(() => setBusy(false));
