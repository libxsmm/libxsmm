"use strict";
// LIBXSMM performance dashboard: static; data/index.json, data/runs/*/*.json.gz, data/suites/*.json.gz
// (scripts/perf/aggregate.py).

const COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#e377c2", "#17becf"];
const SVGNS = "http://www.w3.org/2000/svg";
const MAX_ROWS = 2000;
const TREND_RUNS = 60;
const state = { index: null, files: new Map() };

function h(tag, attrs, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if ("style" === k) Object.assign(el.style, v);
    else if (k in el && "list" !== k) el[k] = v;
    else el.setAttribute(k, v);
  }
  for (const c of children.flat()) {
    if (c !== undefined && c !== null && c !== false) el.append(c instanceof Node ? c : String(c));
  }
  return el;
}

function s(tag, attrs, ...children) {
  const el = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (v !== undefined && v !== null) el.setAttribute(k, v);
  }
  for (const c of children.flat()) {
    if (c !== undefined && c !== null) el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

async function loadJSON(path) {
  if (!state.files.has(path)) {
    state.files.set(path, (async () => {
      const response = await fetch(path, { cache: path.endsWith(".gz") ? "default" : "no-cache" });
      if (!response.ok) throw new Error(path + ": " + response.status);
      const bytes = new Uint8Array(await response.arrayBuffer());
      // served as application/gzip (GitHub Pages), or already decoded by the server
      if (0x1f === bytes[0] && 0x8b === bytes[1]) {
        const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"));
        return JSON.parse(await new Response(stream).text());
      }
      return JSON.parse(new TextDecoder().decode(bytes));
    })());
  }
  try {
    return await state.files.get(path);
  } catch (err) {
    state.files.delete(path);
    throw err;
  }
}

const loadRun = (file) => loadJSON("data/" + file);
const loadSuite = (key) => loadJSON("data/suites/" + key + ".json.gz");
const short = (sha) => (sha || "").slice(0, 10);
const day = (time) => (time || "").slice(0, 10);
const pct = (x) => (x === null || x === undefined) ? "" : (x >= 0 ? "+" : "") + (100 * x).toFixed(1) + "%";
const combo = (group) => group.split("/")[0];

function fmt(v) {
  if (v === null || v === undefined) return "";
  const a = Math.abs(v);
  return a >= 100 ? v.toFixed(1) : a >= 10 ? v.toFixed(2) : v.toFixed(3);
}

function commitUrl(sha) {
  return state.index.repo_url ? state.index.repo_url + "/commit/" + encodeURIComponent(sha) : null;
}

function shaLink(sha) {
  const url = commitUrl(sha);
  return url ? h("a", { href: url, target: "_blank", rel: "noopener" }, short(sha)) : short(sha);
}

function geomean(xs) {
  const ys = xs.filter((x) => x !== null && x !== undefined && x > 0);
  return ys.length ? Math.exp(ys.reduce((a, x) => a + Math.log(x), 0) / ys.length) : null;
}

function median(xs) {
  const ys = xs.slice().sort((a, b) => a - b);
  const n = ys.length;
  return n ? (n % 2 ? ys[(n - 1) / 2] : 0.5 * (ys[n / 2 - 1] + ys[n / 2])) : null;
}

// Background for a relative change (positive is better), neutral within the threshold.
function shade(delta, thr) {
  if (delta === null || delta === undefined) return "";
  if (Math.abs(delta) <= thr) return "#f4f4f4";
  const k = Math.min(1, (Math.abs(delta) - thr) / 0.2);
  const light = Math.round(90 - 40 * k);
  return delta < 0 ? "hsl(0,75%," + light + "%)" : "hsl(120,55%," + light + "%)";
}

// Commit of a ref: main, branch or label, or SHA prefix.
function resolve(ref) {
  const idx = state.index;
  ref = (ref || "main").trim();
  let sha = (idx.branches[ref] || {}).sha;
  if (!sha && /^[0-9a-f]{6,40}$/i.test(ref)) {
    const c = idx.commits.find((x) => x.sha.startsWith(ref.toLowerCase()));
    sha = c && c.sha;
  }
  return sha ? idx.commits.find((c) => c.sha === sha) || null : null;
}

// Latest run of a commit on a partition.
function runOf(part, sha) {
  let best = null;
  for (const r of state.index.runs[part] || []) {
    if (r.sha === sha && (!best || r.run_time > best.run_time)) best = r;
  }
  return best;
}

function params() {
  let hash = location.hash.replace(/^#/, "");
  if (/^%2F/i.test(hash)) hash = decodeURIComponent(hash);
  const q = hash.indexOf("?");
  return { view: (q < 0 ? hash : hash.slice(0, q)).replace(/^\//, "") || "overview",
           p: new URLSearchParams(q < 0 ? "" : hash.slice(q + 1)) };
}

function link(view, values) {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(values)) if (v) p.set(k, v);
  return "#/" + view + (p.toString() ? "?" + p.toString() : "");
}

const go = (view, values) => { location.hash = link(view, values); };

function refInput(id, value, placeholder) {
  const names = Object.keys(state.index.branches).sort();
  const list = h("datalist", { id: id + "-list" }, names.map((b) => h("option", { value: b })));
  return [h("input", { type: "text", id, value: value || "", placeholder, list: id + "-list" }), list];
}

function commitInfo(c) {
  return h("p", { className: "small" }, shaLink(c.sha), " ", day(c.time), " ", c.author || "", ": ", c.subject || "",
    c.branches.length ? " [" + c.branches.join(", ") + "]" : "");
}

// Rows: combos (geomean of their groups) followed by their groups.
function groupRows(render) {
  const rows = [];
  let last = null;
  for (const g of state.index.groups) {
    if (combo(g) !== last) {
      last = combo(g);
      rows.push(render(null, last));
    }
    rows.push(render(g, last));
  }
  return rows;
}

async function overview(p) {
  const idx = state.index;
  const ref = p.get("ref") || p.get("sha") || "main";
  const vsRelease = "release" === p.get("vs");
  const c = resolve(ref);
  const [input, list] = refInput("ref", ref, "main, branch, label or SHA");
  const controls = h("div", { className: "controls" },
    h("label", {}, "Commit ", input, list),
    h("label", {}, "vs. ", h("select", { onchange: (e) => go("overview", { ref, vs: e.target.value }) },
      h("option", { value: "", selected: !vsRelease }, "baseline (main)"),
      h("option", { value: "release", selected: vsRelease }, "latest release"))),
    h("button", { onclick: () => go("overview", { ref: input.value, vs: vsRelease ? "release" : "" }) }, "Show"),
    h("span", { className: "small" }, "Median change of the cases per group (all cases: geomean) vs. " + (vsRelease
      ? "the latest release measured on the same node" : "the baseline (median of the last " + idx.threshold.window +
      " main runs before the commit or its merge base)") + "; positive is better. Click a cell for the cases."));
  if (!c) return [controls, h("p", {}, "No results for " + ref + ".")];
  const runs = idx.partitions.map((part) => {
    const run = runOf(part, c.sha);
    if (!vsRelease || !run) return { part, run };
    if (!run.rel) return { part, run: null };
    const g = {};
    for (const [k, v] of Object.entries(run.rel.g)) g[k] = [v[0], (run.g[k] || [])[1], v[1], v[2], (run.g[k] || [])[4] || 0, null, v[3]];
    return { part, run: Object.assign({}, run, { gm: run.rel.gm, reg: run.rel.reg, imp: run.rel.imp, lost: run.rel.lost,
      cmp: run.rel.cmp, base: [run.rel.file], g }) };
  });
  const baseRef = vsRelease ? ((runs.find((x) => x.run) || {}).run || { rel: {} }).rel.label : "";
  const thr = idx.threshold.group;
  const head = h("tr", {}, h("th", {}, "group"), runs.map(({ part, run }) => h("th", { title: run ? "node " + run.node + ", " +
      run.base.length + " baseline run(s), " + run.elapsed + " s" : "not measured" },
    part, h("br"), h("span", { className: "small" }, run ? run.target + " " + day(run.run_time) : "n/a"))));
  const total = h("tr", { className: "summary" }, h("td", { className: "id" }, "all cases"), runs.map(({ part, run }) => {
    if (!run) return h("td", { className: "na" });
    const title = run.n[0] + " ok, " + run.n[1] + " n/a, " + run.n[2] + " FAIL; " + run.cmp + " compared: " +
      run.reg + " slower, " + run.imp + " faster" + (run.lost ? ", " + run.lost + " lost JIT path(s)" : "") +
      (run.url ? "\nCI: " + run.url : "");
    return h("td", { className: run.n[2] || run.lost ? "fail" : "cell", title, style: run.n[2] || run.lost ? {} : { background: shade(run.gm, thr) },
      onclick: () => go("cases", { part, sha: c.sha, base: baseRef }) },
    run.base.length ? pct(run.gm) : "no baseline", " ", h("span", { className: "small" }, counts(run.reg + run.lost, run.imp, run.n[2])));
  }));
  const rows = groupRows((g, name) => {
    if (!g) {
      return h("tr", { className: "group" }, h("td", {}, name), runs.map(({ run }) => {
        if (!run) return h("td");
        const gm = geomean(Object.entries(run.g).filter(([k, v]) => combo(k) === name && v[0] !== null).map(([, v]) => 1 + v[0]));
        return h("td", {}, gm === null ? "" : pct(gm - 1));
      }));
    }
    return h("tr", {}, h("td", { className: "id" }, g), runs.map(({ part, run }) => {
      const v = run && run.g[g];
      if (!v) return h("td", { className: "na" });
      const [delta, abs, reg, imp, fail, jit, n] = v;
      const [few, share] = idx.threshold.group_cases;
      const subset = (n || 0) < few ? reg > 0 : reg >= Math.max(few, share * n);
      const title = g + " on " + part + "\ngeomean " + fmt(abs) + (delta === null ? "\nno baseline" : "\nmedian change " + pct(delta)) +
        "\n" + reg + " slower, " + imp + " faster of " + (n || 0) + " compared case(s)" + (fail ? ", " + fail + " FAIL" : "") +
        (jit === null ? "" : "\nJIT time " + pct(-jit)) + (subset ? "\nmany slower cases" : "");
      return h("td", { className: fail ? "fail" : subset ? "cell warn" : "cell", style: fail ? {} : { background: shade(delta, thr) }, title,
        onclick: () => go("cases", { part, sha: c.sha, base: baseRef, group: "^" + g + (g.includes("/") ? "/\\d" : "-") }) },
      delta === null ? (abs === null ? "n/a" : fmt(abs)) : pct(delta), " ", h("span", { className: "small" }, counts(reg, imp, fail)));
    }));
  });
  return [controls, commitInfo(c), h("table", { className: "grid" }, h("thead", {}, head), h("tbody", {}, total, rows))];
}

function counts(reg, imp, fail) {
  return [reg ? reg + "\u2193" : "", imp ? imp + "\u2191" : "", fail ? fail + "F" : ""].filter((x) => x).join(" ");
}

async function commits(p) {
  const idx = state.index;
  const filter = p.get("branch") || "";
  const [input, list] = refInput("branch", filter, "branch or label (default: all)");
  const controls = h("div", { className: "controls" }, h("label", {}, "Branch ", input, list),
    h("button", { onclick: () => go("commits", { branch: input.value }) }, "Filter"),
    h("span", { className: "small" }, "Newest first. Cells: change of all cases vs. baseline, cases slower\u2193/faster\u2191, FAIL."));
  const head = h("tr", {}, h("th", {}, "commit"), h("th", {}, "date"), h("th", {}, "branches"), h("th", {}, "subject"),
    idx.partitions.map((part) => h("th", {}, part)));
  const list2 = idx.commits.slice().reverse().filter((c) => !filter || c.branches.includes(filter));
  const rows = list2.map((c) => h("tr", {},
    h("td", { className: "id" }, h("a", { href: link("overview", { ref: c.sha.slice(0, 12) }) }, short(c.sha))),
    h("td", {}, day(c.time)),
    h("td", { className: "small" }, c.labels.map((l) => h("span", { className: "label" }, l)), c.branches.filter((b) => !c.labels.includes(b)).join(", ")),
    h("td", { className: "subject", title: c.subject || "" }, c.subject || ""),
    idx.partitions.map((part) => {
      const run = runOf(part, c.sha);
      if (!run) return h("td", { className: "na" });
      const bad = run.n[2] || run.lost;
      return h("td", { className: bad ? "fail" : "cell", style: bad ? {} : { background: shade(run.gm, idx.threshold.group) },
        onclick: () => go("overview", { ref: c.sha.slice(0, 12) }) },
      run.base.length ? pct(run.gm) : "-", " ", h("span", { className: "small" }, counts(run.reg + run.lost, run.imp, run.n[2])));
    })));
  return [controls, h("table", { className: "grid" }, h("thead", {}, head), h("tbody", {}, rows))];
}

// Values of a run by case ID.
async function valuesOf(run) {
  const [data, suite] = await Promise.all([loadRun(run.file), loadSuite(run.suite)]);
  const map = new Map();
  suite.id.forEach((id, i) => map.set(id, { v: data.v[i], jit: data.jit[i], st: data.st[i], unit: suite.units[suite.unit[i]] }));
  return map;
}

async function cases(p) {
  const idx = state.index;
  const part = p.get("part") || idx.partitions[0];
  const sha = p.get("sha") || (idx.branches.main || {}).sha;
  const baseRef = p.get("base") || "";
  const filter = p.get("group") || "";
  const sort = p.get("sort") || "delta";
  const c = resolve(sha);
  const run = c && runOf(part, c.sha);
  const partSel = h("select", { onchange: (e) => go("cases", { part: e.target.value, sha, base: baseRef, group: filter, sort }) },
    idx.partitions.map((x) => h("option", { value: x, selected: x === part }, x)));
  const [binput, blist] = refInput("base", baseRef, "default: baseline");
  const finput = h("input", { type: "text", value: filter, placeholder: "regex, e.g. ^F32/nn" });
  const controls = h("div", { className: "controls" }, h("label", {}, "Partition ", partSel),
    h("label", {}, "Base ", binput, blist), h("label", {}, "Cases ", finput),
    h("label", {}, "Sort ", h("select", { onchange: (e) => go("cases", { part, sha, base: baseRef, group: filter, sort: e.target.value }) },
      ["delta", "id", "value"].map((x) => h("option", { value: x, selected: x === sort }, x)))),
    h("button", { onclick: () => go("cases", { part, sha, base: binput.value, group: finput.value, sort }) }, "Show"));
  if (!run) return [controls, h("p", {}, "No run of " + (sha || "main") + " on " + part + ".")];
  let baseRuns = run.base.map((file) => ({ file, suite: (idx.runs[part].find((r) => r.file === file) || {}).suite }));
  let baseText = "baseline: median of " + baseRuns.length + " main run(s)";
  if (baseRef) {
    const bc = resolve(baseRef);
    const br = bc && runOf(part, bc.sha);
    if (!br) return [controls, h("p", {}, "No run of " + baseRef + " on " + part + ".")];
    baseRuns = [br];
    baseText = "base: " + short(bc.sha) + " " + (bc.subject || "");
  }
  const head = await valuesOf(run);
  const bases = await Promise.all(baseRuns.filter((b) => b.suite).map(valuesOf));
  let regex = null;
  try { regex = filter ? new RegExp(filter) : null; } catch (err) { regex = null; }
  const rows = [];
  for (const [id, x] of head) {
    if (regex && !regex.test(id)) continue;
    const vals = bases.map((b) => b.get(id)).filter((b) => b && "o" === b.st && b.v).map((b) => b.v);
    const base = vals.length ? median(vals) : null;
    const higher = "higher" === x.unit[1];
    const delta = "o" === x.st && x.v && base ? (higher ? x.v / base : base / x.v) - 1 : null;
    rows.push({ id, x, base, delta, n: vals.length });
  }
  const key = { delta: (r) => (r.delta === null ? ("F" === r.x.st ? -Infinity : Infinity) : r.delta), value: (r) => -(r.x.v || 0) }[sort];
  rows.sort(key ? (a, b) => key(a) - key(b) || a.id.localeCompare(b.id) : (a, b) => a.id.localeCompare(b.id));
  const thr = idx.threshold.case;
  const gm = geomean(rows.map((r) => r.delta === null ? null : 1 + r.delta));
  const summary = h("p", {}, rows.length + " case(s), " + baseText + "; geomean " + pct(gm === null ? null : gm - 1) + ", " +
    rows.filter((r) => r.delta !== null && r.delta < -thr).length + " slower and " + rows.filter((r) => r.delta !== null && r.delta > thr).length +
    " faster than " + pct(thr).slice(1) + ", " + rows.filter((r) => "F" === r.x.st).length + " FAIL" +
    (rows.length > MAX_ROWS ? " (first " + MAX_ROWS + " shown)" : "") + ".");
  const table = h("table", { className: "grid" },
    h("thead", {}, h("tr", {}, ["case", "status", "value", "base", "change", "unit", "JIT us"].map((t) => h("th", {}, t)))),
    h("tbody", {}, rows.slice(0, MAX_ROWS).map((r) => h("tr", {},
      h("td", { className: "id" }, h("a", { href: link("trend", { case: r.id, parts: part }) }, r.id)),
      h("td", { className: "F" === r.x.st ? "fail" : "n" === r.x.st ? "na" : "" }, { o: "ok", n: "n/a", F: "FAIL" }[r.x.st] || r.x.st),
      h("td", {}, fmt(r.x.v)), h("td", { title: r.n + " base run(s)" }, fmt(r.base)),
      h("td", { style: { background: shade(r.delta, thr) } }, pct(r.delta)),
      h("td", { className: "small" }, r.x.unit[0]), h("td", {}, fmt(r.x.jit))))));
  return [controls, commitInfo(c), summary, table];
}

async function branches() {
  const idx = state.index;
  const names = Object.keys(idx.branches).sort((a, b) => ("main" === a ? -1 : "main" === b ? 1 :
    (idx.branches[b].last_run || "").localeCompare(idx.branches[a].last_run || "")));
  const head = h("tr", {}, h("th", {}, "branch"), h("th", {}, "latest"), h("th", {}, "last run"), h("th", {}, "commits"),
    idx.partitions.map((part) => h("th", {}, part)));
  const rows = names.map((name) => {
    const b = idx.branches[name];
    return h("tr", {},
      h("td", { className: "id" }, h("a", { href: link("overview", { ref: name }) }, name)),
      h("td", { className: "id" }, shaLink(b.sha)), h("td", {}, day(b.last_run)),
      h("td", {}, h("a", { href: link("commits", { branch: name }) }, b.commits)),
      idx.partitions.map((part) => {
        const run = runOf(part, b.sha);
        if (!run) return h("td", { className: "na" });
        const bad = run.n[2] || run.lost;
        return h("td", { className: bad ? "fail" : "cell", style: bad ? {} : { background: shade(run.gm, idx.threshold.group) },
          onclick: () => go("overview", { ref: name }) },
        run.base.length ? pct(run.gm) : "-", " ", h("span", { className: "small" }, counts(run.reg + run.lost, run.imp, run.n[2])));
      }));
  });
  return [h("p", { className: "small" }, "Latest run of each branch vs. its baseline (main runs up to its merge base)." +
    (idx.branch_days ? " Branches without a run in the last " + idx.branch_days + " days are dropped." : "")),
  h("table", { className: "grid" }, h("thead", {}, head), h("tbody", {}, rows))];
}

async function trend(p) {
  const idx = state.index;
  const caseId = p.get("case") || "";
  const group = p.get("group") || (caseId ? "" : idx.groups[0]);
  const chosen = (p.get("parts") || idx.partitions.join(",")).split(",").filter((x) => idx.partitions.includes(x));
  const norm = p.has("norm") ? "1" === p.get("norm") : 1 < chosen.length;
  // main commits and labeled commits in first-parent order
  const xs = idx.commits.filter((c) => c.main || c.labels.length);
  const xOf = new Map(xs.map((c, k) => [c.sha, k]));
  const lines = [];
  for (const [n, part] of chosen.entries()) {
    const pts = [];
    const runs = xs.map((c) => runOf(part, c.sha)).filter((r) => r);
    if (caseId) {
      const recent = runs.slice(-TREND_RUNS);
      const maps = await Promise.all(recent.map(valuesOf));
      recent.forEach((r, k) => {
        const x = maps[k].get(caseId);
        if (x && "o" === x.st && x.v) pts.push({ x: xOf.get(r.sha), y: x.v, raw: x.v, r });
      });
    } else {
      for (const r of runs) {
        const v = r.g[group];
        if (v && v[1]) pts.push({ x: xOf.get(r.sha), y: v[1], raw: v[1], r, f: v[0] !== null && Math.abs(v[0]) > idx.threshold.group ? Math.sign(v[0]) : 0 });
      }
    }
    const mid = median(pts.map((q) => q.raw));
    if (norm && mid) pts.forEach((q) => { q.y = q.raw / mid; });
    if (pts.length) lines.push({ label: part, color: COLORS[n % COLORS.length], pts });
  }
  const groupSel = h("select", { onchange: (e) => go("trend", { group: e.target.value, parts: chosen.join(",") }) },
    h("option", { value: "", selected: !!caseId }, caseId ? "case " + caseId : "-- group --"),
    idx.groups.map((g) => h("option", { value: g, selected: !caseId && g === group }, g)));
  const boxes = idx.partitions.map((name) => h("label", {}, h("input", {
    type: "checkbox", checked: chosen.includes(name),
    onchange: (e) => go("trend", { group: caseId ? "" : group, case: caseId, parts: idx.partitions.filter((x) => x === name ? e.target.checked : chosen.includes(x)).join(",") }),
  }), name));
  const cinput = h("input", { type: "text", value: caseId, placeholder: "case ID, e.g. F32/nn/b1/64x6x64" });
  const controls = h("div", { className: "controls" }, h("label", {}, "Group ", groupSel),
    h("label", {}, "Case ", cinput), h("button", { onclick: () => go("trend", { case: cinput.value, parts: chosen.join(",") }) }, "Show"),
    boxes,
    h("label", {}, h("input", { type: "checkbox", checked: norm, onchange: (e) => go("trend", { group: caseId ? "" : group, case: caseId, parts: chosen.join(","), norm: e.target.checked ? "1" : "0" }) }), "normalize to median"));
  const unit = caseId ? "value" : "geomean of the group";
  return [controls, chart(lines, xs, norm ? "relative to median" : unit),
    h("div", { className: "legend" }, lines.map((l) => h("span", {}, h("i", { style: { background: l.color } }), l.label))),
    h("p", { className: "small" }, "Main commits and labeled commits (releases) in first-parent order" +
      (caseId ? ", last " + TREND_RUNS + " runs per partition." : "; red/green markers: group change beyond " + pct(idx.threshold.group).slice(1) + " vs. baseline.") +
      " Click a marker for the commit.")];
}

function chart(lines, xs, ylabel) {
  const W = 1100, H = 420, L = 110, R = 20, T = 20, B = 70;
  const all = lines.flatMap((l) => l.pts.map((q) => q.y));
  const svg = s("svg", { class: "chart", width: W, height: H, viewBox: "0 0 " + W + " " + H });
  if (!all.length) {
    svg.append(s("text", { x: W / 2, y: H / 2, "text-anchor": "middle" }, "no data"));
    return svg;
  }
  let lo = Math.min(...all), hi = Math.max(...all);
  const pad = (hi - lo) * 0.1 || Math.abs(hi) * 0.05 || 1;
  lo -= pad; hi += pad;
  const n = Math.max(1, xs.length);
  const X = (x) => L + (W - L - R) * (n > 1 ? x / (n - 1) : 0.5);
  const Y = (y) => T + (H - T - B) * (1 - (y - lo) / (hi - lo));
  // narrow ranges (normalized values) need more digits
  const label = (y) => (hi - lo < 0.05 * Math.abs(hi)) ? y.toPrecision(4) : fmt(y);
  for (let k = 0; k <= 5; ++k) {
    const y = lo + (hi - lo) * k / 5;
    svg.append(s("line", { class: "grid", x1: L, x2: W - R, y1: Y(y), y2: Y(y) }),
      s("text", { x: L - 6, y: Y(y) + 4, "text-anchor": "end" }, label(y)));
  }
  const step = Math.max(1, Math.ceil(xs.length / 12));
  xs.forEach((c, k) => {
    if (k % step && !c.labels.length) return;
    svg.append(s("text", { x: X(k), y: H - B + 14, "text-anchor": "end", transform: "rotate(-35 " + X(k) + " " + (H - B + 14) + ")" },
      c.labels.length ? c.labels.join(",") : day(c.time) + " " + c.sha.slice(0, 7)));
  });
  svg.append(s("line", { class: "axis", x1: L, x2: L, y1: T, y2: H - B }), s("line", { class: "axis", x1: L, x2: W - R, y1: H - B, y2: H - B }),
    s("text", { x: 14, y: T + (H - T - B) / 2, transform: "rotate(-90 14 " + (T + (H - T - B) / 2) + ")", "text-anchor": "middle" }, ylabel || ""));
  for (const l of lines) {
    const pts = l.pts.slice().sort((a, b) => a.x - b.x);
    if (pts.length > 1) {
      svg.append(s("polyline", { fill: "none", stroke: l.color, "stroke-width": 1.5, points: pts.map((q) => X(q.x) + "," + Y(q.y)).join(" ") }));
    }
    for (const q of pts) {
      const fill = q.f < 0 ? "#d00" : q.f > 0 ? "#0a0" : l.color;
      const marker = s("circle", { cx: X(q.x), cy: Y(q.y), r: q.f ? 4.5 : 3, fill, stroke: l.color, "stroke-width": 1.5 },
        s("title", {}, l.label + "  " + q.r.sha.slice(0, 12) + "  " + day(q.r.commit_time) + "\n" + (q.r.subject || "") + "\nvalue " + fmt(q.raw)));
      svg.append(s("a", { href: link("overview", { ref: q.r.sha.slice(0, 12) }), "aria-label": l.label + " " + q.r.sha.slice(0, 12) + ", value " + fmt(q.raw) }, marker));
    }
  }
  return svg;
}

let routeSeq = 0;

async function route() {
  // a newer hash change supersedes this one
  const seq = ++routeSeq;
  const { view, p } = params();
  const main = document.getElementById("main");
  document.querySelectorAll("header nav a").forEach((a) => a.classList.toggle("active", a.getAttribute("href") === "#/" + view));
  try {
    if (!state.index) {
      state.index = await loadJSON("data/index.json");
      document.getElementById("generated").textContent = "updated " + state.index.generated;
    }
    if (seq !== routeSeq) return;
    if (!state.index.partitions.length) {
      main.replaceChildren(h("p", {}, "No results published yet."));
      return;
    }
    const views = { overview, commit: overview, commits, branches, cases, trend };
    const content = await (views[view] || overview)(p);
    if (seq === routeSeq) main.replaceChildren(...content);
  } catch (err) {
    if (seq === routeSeq) main.replaceChildren(h("p", { className: "error" }, "Error: " + err.message));
  }
}

window.addEventListener("hashchange", route);
route();
