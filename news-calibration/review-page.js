"use strict";

// Session, navigation and persistence shared by the 10-K review views.
// Each view supplies how a row is rendered, read from the form and validated;
// the page provides the common header, form actions and navigation elements.

import {
  CalibrationHttpError,
  downloadCSV,
  nextPendingIndex,
  reviewedCount,
} from "./calibration-core.js";

export const $ = id => document.getElementById(id);

export const COMPANY_NAMES = {
  AAPL: "Apple",
  MSFT: "Microsoft",
  GOOGL: "Alphabet / Google",
  NVDA: "NVIDIA",
  AMZN: "Amazon",
  META: "Meta",
  TSLA: "Tesla",
};

export class ReviewPage {
  constructor({
    session,
    renderRow,
    readForm,
    validationError,
    rowLabel,
    titleId,
    evidenceSelector,
    emptyMessage,
  }) {
    this.session = session;
    this.renderRow = renderRow;
    this.readForm = readForm;
    this.validationError = validationError;
    this.rowLabel = rowLabel;
    this.titleId = titleId;
    this.evidenceSelector = evidenceSelector;
    this.emptyMessage = emptyMessage;
  }

  get state() {
    return this.session.state;
  }

  get row() {
    return this.state.rows[this.state.index];
  }

  notify(message, error = false) {
    $("notice").textContent = message;
    $("notice").className = error ? "" : "success";
    $("notice").hidden = false;
  }

  remember() {
    if (!this.session.remember()) {
      $("saved").textContent = "Sin copia en el navegador. Pulsa Guardar para escribir en disco.";
    }
  }

  setBusy(value) {
    this.session.setBusy(value);
    const busy = this.session.busy;
    const state = this.state;
    $("reviewer").disabled = busy;
    $("samples").disabled = busy || !$("samples").options.length;
    $("csv").disabled = busy;
    $("annotation-fields").disabled = busy || !state;
    $("export").disabled = busy || !state;
    $("jump").disabled = busy || !state;
    $("previous").disabled = busy || !state || state.index === 0;
    $("next").disabled = busy || !state || state.index === state.rows.length - 1;
    $("pending").disabled = busy || !state || state.rows.every(row => row.review_status === "reviewed");
    $("reload").disabled = busy;
  }

  async save() {
    const state = this.state;
    if (!state?.dirty) return;
    this.setBusy(true);
    $("saved").textContent = "Guardando…";
    try {
      await this.session.save();
      $("saved").textContent = "Guardado en disco · " + state.reviewer;
      $("notice").hidden = true;
      $("reload").hidden = true;
    } catch (error) {
      $("saved").textContent = "Cambios sin guardar en disco";
      if (error instanceof CalibrationHttpError && error.status === 409) {
        $("reload").hidden = false;
      }
      this.notify(error.message, true);
      throw error;
    } finally {
      this.setBusy(false);
    }
  }

  updateProgress() {
    const state = this.state;
    $("progress-label").textContent = reviewedCount(state.rows) + " de " + state.rows.length + " revisadas";
    $("jump").replaceChildren(...state.rows.map((row, index) =>
      new Option(
        (index + 1) + "/" + state.rows.length + " · " + row.company + " · " +
        (row.review_status === "reviewed" ? "Revisada" : "Pendiente") + " · " + this.rowLabel(row),
        index,
      )));
    $("jump").value = state.index;
    this.setBusy(this.session.busy);
  }

  render() {
    const state = this.state;
    $("reviewer").value = state.reviewer;
    $("samples").value = state.filename;
    $("form-error").hidden = true;
    $("saved").textContent = state.dirty
      ? "Borrador pendiente de guardar · " + state.reviewer
      : (state.revision ? "Guardado en disco · " : "Sin anotaciones · ") + state.reviewer;
    this.renderRow(this.row, state);
    this.updateProgress();
  }

  draft() {
    const state = this.state;
    const row = this.row;
    this.readForm(row);
    row.reviewer = state.reviewer;
    row.review_status = "pending";
    this.session.markDirty();
    $("form-error").hidden = true;
    $("saved").textContent = "Borrador pendiente de guardar · " + state.reviewer;
    this.updateProgress();
    this.remember();
  }

  async loadSample(filename, reviewer, discard = false) {
    const {revisionConflict} = await this.session.loadSample(filename, reviewer, {discard});
    $("notice").hidden = true;
    $("reload").hidden = true;
    if (revisionConflict) {
      this.notify("Hay cambios más recientes en disco. Descarga tu borrador antes de recargar lo guardado.", true);
      $("reload").hidden = false;
    }
    this.render();
    this.remember();
  }

  async changeSelection() {
    if (this.session.busy) return;
    const filename = $("samples").value;
    const reviewer = $("reviewer").value;
    try {
      await this.save();
      this.setBusy(true);
      await this.loadSample(filename, reviewer);
    } catch (error) {
      if (this.state) {
        $("samples").value = this.state.filename;
        $("reviewer").value = this.state.reviewer;
      }
      this.notify(error.message, true);
    } finally {
      this.setBusy(false);
    }
  }

  async move(index) {
    try {
      await this.save();
      this.state.index = index;
      this.render();
      this.remember();
      $(this.titleId).focus({preventScroll: true});
      if (matchMedia("(max-width: 760px)").matches) {
        document.querySelector(this.evidenceSelector).scrollIntoView({block: "start"});
      }
    } catch {
      $("jump").value = this.state.index;
    }
  }

  async submit(event) {
    event.preventDefault();
    if (this.session.busy) return;
    const state = this.state;
    const row = this.row;
    const error = this.validationError(row);
    if (error) {
      $("form-error").textContent = error;
      $("form-error").hidden = false;
      return;
    }
    row.review_status = "reviewed";
    this.session.markDirty();
    this.remember();
    try {
      await this.save();
      const next = nextPendingIndex(state.rows, state.index);
      if (next === -1) {
        this.updateProgress();
        this.notify("Muestra terminada y guardada. Puedes descargar tu CSV.");
      } else {
        await this.move(next);
      }
    } catch {
      // The row and browser draft remain available to retry or download.
    }
  }

  async refreshSamples(selected) {
    const result = await this.session.listSamples();
    const last = this.session.lastSelection();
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
    if (filename) await this.loadSample(filename, reviewer);
    else this.notify(this.emptyMessage);
  }

  start() {
    $("export").addEventListener("click", () => {
      const state = this.state;
      downloadCSV(state.filename, state.reviewer, state.headers, state.rows);
    });
    $("annotation-fields").addEventListener("input", () => this.draft());
    $("review").addEventListener("submit", event => this.submit(event));
    $("defer").addEventListener("click", () => {
      this.draft();
      this.move(Math.min(this.state.index + 1, this.state.rows.length - 1));
    });
    $("save-draft").addEventListener("click", () => {
      this.draft();
      this.save().catch(() => {});
    });
    $("previous").addEventListener("click", () => this.move(this.state.index - 1));
    $("next").addEventListener("click", () => this.move(this.state.index + 1));
    $("jump").addEventListener("change", event => this.move(Number(event.target.value)));
    $("pending").addEventListener("click", () => {
      const state = this.state;
      const next = state.rows.findIndex(
        (row, index) => index > state.index && row.review_status === "pending",
      );
      this.move(next === -1
        ? state.rows.findIndex(row => row.review_status === "pending")
        : next);
    });
    $("reviewer").addEventListener("change", () => this.changeSelection());
    $("samples").addEventListener("change", () => this.changeSelection());
    $("reload").addEventListener("click", async () => {
      this.setBusy(true);
      try {
        await this.loadSample(this.state.filename, this.state.reviewer, true);
      } catch (error) {
        this.notify(error.message, true);
      } finally {
        this.setBusy(false);
      }
    });
    $("csv").addEventListener("change", async event => {
      const file = event.target.files[0];
      if (!file) return;
      try {
        await this.save();
        this.setBusy(true);
        const result = await this.session.importSample(file.name, await file.text());
        await this.refreshSamples(result.filename);
      } catch (error) {
        this.notify(error.message, true);
      } finally {
        this.setBusy(false);
        event.target.value = "";
      }
    });
    window.addEventListener("beforeunload", event => {
      if (this.state?.dirty) {
        event.preventDefault();
        event.returnValue = "";
      }
    });
    this.setBusy(true);
    this.refreshSamples()
      .catch(error => this.notify(error.message, true))
      .finally(() => this.setBusy(false));
  }
}
