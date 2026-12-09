"use strict";

export class CalibrationHttpError extends Error {
  constructor(message, status) {
    super(message);
    this.name = "CalibrationHttpError";
    this.status = status;
  }
}

export class CalibrationSession {
  constructor({storagePrefix, apiPrefix = "/api"}) {
    if (!storagePrefix) throw new Error("storagePrefix es obligatorio.");
    this.storagePrefix = storagePrefix;
    this.apiPrefix = apiPrefix.replace(/\/$/, "");
    this.state = null;
    this.busy = false;
  }

  setBusy(value) {
    this.busy = Boolean(value);
  }

  draftKey(value = this.state) {
    return this.storagePrefix + value.id + ":" + value.reviewer;
  }

  remember() {
    if (!this.state) return true;
    try {
      localStorage.setItem(this.draftKey(), JSON.stringify(this.state));
      localStorage.setItem(
        this.storagePrefix + "selection",
        JSON.stringify({filename: this.state.filename, reviewer: this.state.reviewer}),
      );
      return true;
    } catch {
      return false;
    }
  }

  lastSelection() {
    try {
      return JSON.parse(localStorage.getItem(this.storagePrefix + "selection")) || {};
    } catch {
      return {};
    }
  }

  markDirty() {
    if (this.state) this.state.dirty = true;
  }

  async request(path, data) {
    const response = await fetch(path, data === undefined ? undefined : {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(data),
    });
    if (!(response.headers.get("content-type") || "").includes("application/json")) {
      throw new CalibrationHttpError(
        "El servidor no responde. Inicia server.py y vuelve a cargar la página.",
        response.status,
      );
    }
    const result = await response.json();
    if (!response.ok) {
      throw new CalibrationHttpError(
        result.error || "No se pudo completar la operación.",
        response.status,
      );
    }
    return result;
  }

  async listSamples() {
    return this.request(this.apiPrefix + "/samples");
  }

  async importSample(filename, csv) {
    return this.request(this.apiPrefix + "/samples", {filename, csv});
  }

  async loadSample(filename, reviewer, {discard = false} = {}) {
    const result = await this.request(
      this.apiPrefix + "/sample?" + new URLSearchParams({name: filename, reviewer}),
    );
    let cached = null;
    try {
      if (discard) localStorage.removeItem(this.draftKey(result));
      else cached = JSON.parse(localStorage.getItem(this.draftKey(result)));
    } catch {
      cached = null;
    }
    this.state = {...result, index: 0, dirty: false};
    let revisionConflict = false;
    if (cached?.id === result.id && cached.reviewer === reviewer) {
      this.state.index = Math.min(
        Math.max(cached.index || 0, 0),
        result.rows.length - 1,
      );
      if (cached.dirty) {
        this.state = cached;
        revisionConflict = cached.revision !== result.revision;
      }
    }
    this.remember();
    return {revisionConflict};
  }

  async save() {
    if (!this.state?.dirty) return false;
    const result = await this.request(this.apiPrefix + "/annotations", this.state);
    this.state.revision = result.revision;
    this.state.dirty = false;
    this.remember();
    return true;
  }
}

export function reviewedCount(rows) {
  return rows.filter(row => row.review_status === "reviewed").length;
}

export function nextPendingIndex(rows, currentIndex) {
  const next = rows.findIndex(
    (row, index) => index > currentIndex && row.review_status !== "reviewed",
  );
  return next === -1
    ? rows.findIndex(row => row.review_status !== "reviewed")
    : next;
}

export function serializeCSV(headers, rows) {
  const quote = value => '"' + String(value ?? "").replaceAll('"', '""') + '"';
  return "\uFEFF" + [headers, ...rows.map(row => headers.map(field => row[field]))]
    .map(row => row.map(quote).join(","))
    .join("\r\n") + "\r\n";
}

export function downloadCSV(filename, reviewer, headers, rows) {
  const content = serializeCSV(headers, rows);
  const url = URL.createObjectURL(new Blob([content], {type: "text/csv;charset=utf-8"}));
  const link = document.createElement("a");
  link.href = url;
  link.download = filename.replace(/\.csv$/i, "") + "_" + reviewer.toLowerCase() + ".csv";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
