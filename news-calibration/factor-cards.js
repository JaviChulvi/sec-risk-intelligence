"use strict";

// Prior/current factor cards with a neutral word-level diff, shared by the
// transition and information-loss views.

const $ = id => document.getElementById(id);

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

export function diffText(priorText, currentText) {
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

export function renderSegments(element, segments, tagName, className) {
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

function setFactor(prefix, row, diff, missingText) {
  const heading = row[prefix + "_heading"];
  const body = row[prefix + "_body"];
  const category = row[prefix + "_category"];
  const order = row[prefix + "_factor_order"];
  $(prefix + "-order").textContent = order ? "Factor " + order : "Sin factor";
  $(prefix + "-category").textContent = category || "Sin categoría";
  if (diff && heading) {
    renderSegments($(prefix + "-heading"), diff.heading, prefix === "prior" ? "del" : "ins", prefix === "prior" ? "diff-del" : "diff-ins");
  } else {
    $(prefix + "-heading").textContent = heading || missingText;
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

// Renders the prior-* and current-* factor cards and the diff-toggle of a page.
export function renderFactorComparison(row, {missingText = "No existe factor en este año"} = {}) {
  const canDiff = row.comparison_scope === "both_years" && Boolean(row.prior_heading || row.prior_body) && Boolean(row.current_heading || row.current_body);
  $("diff-toggle-wrap").hidden = !canDiff;
  if (canDiff && $("diff-toggle").checked) {
    const headingDiff = diffText(row.prior_heading || "", row.current_heading || "");
    const bodyDiff = diffText(row.prior_body || "", row.current_body || "");
    setFactor("prior", row, {heading: headingDiff.prior, body: bodyDiff.prior}, missingText);
    setFactor("current", row, {heading: headingDiff.current, body: bodyDiff.current}, missingText);
  } else {
    setFactor("prior", row, null, missingText);
    setFactor("current", row, null, missingText);
  }
}
