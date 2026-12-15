"use strict";
// LIBXSMM performance dashboard: static, data from data/agg/*.json (scripts/perf/aggregate.py).

const GROUPS = { F32: "FP32", F64: "FP64", B16: "BF16 / BF32", F16: "FP16", I8: "INT8",
  LP: "Low-bit / LLM quantization", SP: "Sparse", T: "TPP", X: "Infrastructure" };
const COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#e377c2", "#17becf"];
const DASHES = ["6 4", "2 3", "8 3 2 3", "12 4"];
const DASH_GLYPHS = ["\u2013 \u2013 \u2013", "\u00b7 \u00b7 \u00b7", "\u2013 \u00b7 \u2013", "\u2014 \u2014"];
const SVGNS = "http://www.w3.org/2000/svg";
const GROUP_REF = "group:";   // trend of a whole group, e.g. test=group:F32
const state = { index: null, parts: {} };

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
  const response = await fetch(path, { cache: "no-cache" });
  if (!response.ok) throw new Error(path + ": " + response.status);
  return response.json();
}

async function partition(name) {
  if (!state.parts[name]) state.parts[name] = await loadJSON("data/agg/" + encodeURIComponent(name) + ".json");
  return state.parts[name];
}

const group = (id) => id.split("-")[0];
const statusOf = (series, i) => state.index.status_codes[series.st[i]] || "FAIL";
const short = (sha) => (sha || "").slice(0, 10);
const day = (time) => (time || "").slice(0, 10);
const pct = (x) => (x === null || x === undefined) ? "" : (x >= 0 ? "+" : "") + (100 * x).toFixed(1) + "%";

function fmt(v) {
  if (v === null || v === undefined) return "";
  const a = Math.abs(v);
  return a >= 100 ? v.toFixed(1) : a >= 10 ? v.toFixed(2) : v.toFixed(3);
}

function commitUrl(sha) {
  return state.index.repo_url ? state.index.repo_url + "/commit/" + encodeURIComponent(sha) : null;
}

function geomean(xs) {
  const ys = xs.filter((x) => x !== null && x !== undefined && x > 0);
  return ys.length ? Math.exp(ys.reduce((a, x) => a + Math.log(x), 0) / ys.length) : null;
}

// Background for a relative change (positive is better), neutral within threshold.
function shade(delta, thr) {
  if (delta === null || delta === undefined) return "";
  const t = thr || 0.03;
  if (Math.abs(delta) <= t) return "#f4f4f4";
  const k = Math.min(1, (Math.abs(delta) - t) / 0.2);
  const light = Math.round(90 - 40 * k);
  return delta < 0 ? "hsl(0,75%," + light + "%)" : "hsl(120,55%," + light + "%)";
}

// Commit index of ref (main | branch | SHA prefix) in a partition, or -1.
function resolve(part, ref) {
  const commits = part.commits;
  ref = (ref || "main").trim();
  const head = (part.heads || {})[ref];
  if (head) return commits.findIndex((c) => c.sha === head);
  if (/^[0-9a-f]{6,40}$/i.test(ref)) {
    for (let i = commits.length - 1; i >= 0; --i) {
      if (commits[i].sha.startsWith(ref.toLowerCase())) return i;
    }
  }
  return -1;
}

// Default base of a commit: previous main commit, or the latest measured main ancestor of the merge base.
function defaultBase(part, i) {
  const c = part.commits[i];
  if (!c.main && (c.base_depth === null || c.base_depth === undefined)) return -1;
  for (let j = c.main ? i - 1 : part.commits.length - 1; j >= 0; --j) {
    const x = part.commits[j];
    if (x.main && (c.main || x.depth <= c.base_depth)) return j;
  }
  return -1;
}

// First-parent order: main by depth, branch commits right after their merge base.
function ancestryOrder(a, b) {
  const base = (c) => (c.base_depth === null || c.base_depth === undefined) ? Infinity : c.base_depth;
  return (base(a) - base(b)) || ((a.main ? 0 : 1) - (b.main ? 0 : 1)) || (a.depth - b.depth) ||
    (a.run_time || "").localeCompare(b.run_time || "");
}

// Head vs. base of a test as speedup (above 1 is better).
function ratio(part, t, i, j) {
  const sr = part.series[t];
  if (!sr || i < 0 || j < 0) return null;
  const a = sr.v[j], b = sr.v[i];
  if (!a || !b) return null;
  const meta = state.index.tests.find((x) => x.id === t) || {};
  return "lower" === meta.better ? a / b : b / a;
}

function params() {
  let hash = location.hash.replace(/^#/, "");
  if (/^%2F/i.test(hash)) hash = decodeURIComponent(hash);
  const q = hash.indexOf("?");
  return { view: (q < 0 ? hash : hash.slice(0, q)).replace(/^\//, "") || "overview",
           p: new URLSearchParams(q < 0 ? "" : hash.slice(q + 1)) };
}

function go(view, values) {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(values)) if (v) p.set(k, v);
  location.hash = "#/" + view + (p.toString() ? "?" + p.toString() : "");
}

function testRows(tests, render) {
  const rows = [];
  let last = null;
  for (const t of tests) {
    if (group(t.id) !== last) {
      last = group(t.id);
      rows.push(render(null, GROUPS[last] || last, last));
    }
    rows.push(render(t));
  }
  return rows;
}

function refInput(id, value, placeholder) {
  const list = h("datalist", { id: id + "-list" }, Object.keys(state.index.branches).sort().map((b) => h("option", { value: b })));
  return [h("input", { type: "text", id, value: value || "", placeholder, list: id + "-list" }), list];
}

async function overview(p) {
  const ref = p.get("ref") || "main";
  const parts = await Promise.all(state.index.partitions.map(partition));
  // without an explicit ref, partitions not yet measured on main show their latest run
  const cols = parts.map((part) => {
    const i = resolve(part, ref);
    return { part, i: i < 0 && !p.has("ref") ? part.commits.length - 1 : i };
  });
  const [input, list] = refInput("ref", ref, "main, branch or SHA");
  const controls = h("div", { className: "controls" },
    h("label", {}, "Ref ", input, list),
    h("button", { onclick: () => go("overview", { ref: input.value }) }, "Show"),
    h("span", { className: "small" }, "Cells: median value and change vs. baseline (median of last runs on main); click for the trend."));

  const head = h("tr", {}, h("th", {}, "test"), h("th", {}, "unit"), cols.map(({ part, i }) =>
    h("th", { title: i >= 0 ? part.commits[i].sha + "\n" + part.commits[i].branches.join(", ") + "\n" + (part.commits[i].subject || "") : "not measured" },
      part.partition, h("br"), h("span", { className: "small" }, i >= 0 ? short(part.commits[i].sha) + " " + day(part.commits[i].time) : "n/a"))));
  const index = h("tr", { className: "summary" }, h("td", { className: "id" }, "geomean vs. baseline"), h("td"),
    cols.map(({ part, i }) => {
      const g = i < 0 ? null : geomean(part.tests.map((t) => part.series[t].d[i] === null ? null : 1 + part.series[t].d[i]));
      return h("td", { style: { background: shade(g === null ? null : g - 1, 0.01) } }, g === null ? "" : pct(g - 1));
    }));
  const rows = testRows(state.index.tests, (t, title) => {
    if (!t) return h("tr", { className: "group" }, h("td", { colSpan: 2 + cols.length }, title));
    return h("tr", {}, h("td", { className: "id" }, t.id), h("td", { className: "small" }, t.unit || ""),
      cols.map(({ part, i }) => {
        const series = part.series[t.id];
        if (i < 0 || !series) return h("td", { className: "na" }, "");
        const st = statusOf(series, i);
        if ("ok" !== st) {
          const lost = series.f[i] < 0;
          return h("td", { className: "FAIL" === st || lost ? "fail" : "na", title: lost ? "no JIT path anymore (baseline was measured)" : undefined }, st);
        }
        const d = series.d[i];
        return h("td", {
          className: "cell", style: { background: shade(d, series.thr[i]) },
          title: t.id + " on " + part.partition + "\nvalue " + fmt(series.v[i]) + " " + t.unit +
            (d === null ? "\nno baseline yet" : "\nchange " + pct(d) + " (threshold " + pct(series.thr[i]) + ")") +
            (series.jit[i] ? "\nJIT " + fmt(series.jit[i]) + " ms" : ""),
          onclick: () => go("trend", { test: t.id, parts: part.partition, branch: "main" !== ref ? ref : "" }),
        }, fmt(series.v[i]), " ", h("span", { className: "small" }, pct(d)));
      }));
  });
  return [controls, h("table", { className: "grid" }, h("thead", {}, head), h("tbody", {}, index, rows))];
}

async function trend(p) {
  const test = p.get("test") || state.index.tests[0].id;
  const metric = p.get("metric") || "v";
  const chosen = (p.get("parts") || state.index.partitions.join(",")).split(",").filter((x) => state.index.partitions.includes(x));
  const branch = p.get("branch") || "";
  const norm = p.has("norm") ? "1" === p.get("norm") : chosen.length > 1;
  const parts = await Promise.all(chosen.map(partition));
  const gkey = test.startsWith(GROUP_REF) ? test.slice(GROUP_REF.length) : null;
  const members = gkey === null ? [] : state.index.tests.filter((t) => group(t.id) === gkey);
  const meta = (gkey === null ? state.index.tests.find((t) => t.id === test) : members[0]) || {};

  // refs are branch names or SHAs (compare/overview links); a SHA selects the branches of its commit
  const branchList = [...new Set(branch.split(",").flatMap((ref) => {
    ref = ref.trim();
    if (!ref || "main" === ref) return [];
    if (parts.some((part) => (part.heads || {})[ref])) return [ref];
    return parts.flatMap((part) => {
      const i = resolve(part, ref);
      return i < 0 ? [] : part.commits[i].branches.filter((b) => b && "main" !== b);
    });
  }))];

  // shared x axis: measured main and selected branch commits in first-parent order
  const picked = new Map();
  for (const part of parts) {
    for (const c of part.commits) {
      if ((c.main || branchList.some((b) => c.branches.includes(b))) && !picked.has(c.sha)) picked.set(c.sha, c);
    }
  }
  const xs = [...picked.values()].sort(ancestryOrder);
  const xOf = new Map(xs.map((c, k) => [c.sha, k]));

  const lines = [];
  parts.forEach((part, n) => {
    const series = trendSeries(part, test, metric);
    if (!series) return;
    const vals = series.v;
    const point = (c, i) => ({ x: xOf.get(c.sha), y: vals[i], raw: vals[i], c, f: series.f[i] });
    const mainPts = [];
    part.commits.forEach((c, i) => { if (c.main && vals[i] !== null) mainPts.push(point(c, i)); });
    const color = COLORS[n % COLORS.length];
    const own = [{ label: part.partition, color, dash: null, hollow: false, pts: mainPts }];
    branchList.forEach((b, k) => {
      const pts = [];
      part.commits.forEach((c, i) => { if (!c.main && c.branches.includes(b) && vals[i] !== null) pts.push(point(c, i)); });
      if (!pts.length) return;
      // start the branch line at its measured base on main
      const first = part.commits.findIndex((c) => c.sha === pts[0].c.sha);
      const base = defaultBase(part, first);
      if (base >= 0 && vals[base] !== null && xOf.has(part.commits[base].sha)) pts.unshift(point(part.commits[base], base));
      own.push({ label: part.partition + " " + b, color, dash: DASHES[k % DASHES.length], hollow: true, pts });
    });
    // normalize per partition (main median, else all points)
    const ref = (mainPts.length ? mainPts : own.flatMap((l) => l.pts)).map((q) => q.raw).sort((a, b) => a - b);
    const scale = norm && ref.length ? ref[Math.floor(ref.length / 2)] : 1;
    own.forEach((l) => l.pts.forEach((q) => { q.y = q.raw / scale; }));
    lines.push(...own.filter((l) => l.pts.length));
  });

  const testSel = h("select", { onchange: (e) => go("trend", { test: e.target.value, parts: chosen.join(","), metric, branch }) },
    testRows(state.index.tests, (t, title, key) => t ? h("option", { value: t.id, selected: t.id === test }, t.id)
      : h("option", { value: GROUP_REF + key, selected: key === gkey }, "-- " + title + " (geomean)")));
  const boxes = state.index.partitions.map((name) => h("label", {}, h("input", {
    type: "checkbox", checked: chosen.includes(name),
    onchange: (e) => go("trend", { test, metric, branch, parts: state.index.partitions.filter((x) => x === name ? e.target.checked : chosen.includes(x)).join(",") }),
  }), name));
  const [binput, blist] = refInput("branch", branch, "branches, comma-separated");
  const controls = h("div", { className: "controls" },
    h("label", {}, "Test ", testSel), boxes,
    h("label", {}, "Metric ", h("select", { onchange: (e) => go("trend", { test, parts: chosen.join(","), branch, metric: e.target.value }) },
      h("option", { value: "v", selected: "v" === metric }, meta.unit || "value"),
      h("option", { value: "jit", selected: "jit" === metric }, "JIT ms"))),
    h("label", {}, h("input", { type: "checkbox", checked: norm, onchange: (e) => go("trend", { test, parts: chosen.join(","), branch, metric, norm: e.target.checked ? "1" : "0" }) }), "normalize to median"),
    h("label", {}, "Branches ", binput, blist),
    h("button", { onclick: () => go("trend", { test, parts: chosen.join(","), metric, branch: binput.value }) }, "Show"));
  const unit = "v" === metric ? meta.unit : "JIT ms";
  return [controls, chart(lines, xs, norm ? "relative to median" : (gkey === null ? unit : "geomean " + unit)),
    h("div", { className: "legend" }, parts.map((part, n) => h("span", {}, h("i", { style: { background: COLORS[n % COLORS.length] } }), part.partition)),
      branchList.map((b, k) => h("span", {}, DASH_GLYPHS[k % DASH_GLYPHS.length], " ", b))),
    h("p", { className: "small" }, (gkey === null ? "" : "Geomean over the " + members.length + " tests of " + (GROUPS[gkey] || gkey) +
      " (each scaled by its median, so a missing value does not shift the line); a marker is red/green if any of its tests is flagged. ") +
      "Better is " + (meta.better || "higher") + ". Solid lines: main; dashed lines with hollow markers: branches (starting at their merge base). Red/green markers are flagged regressions/improvements vs. main. Click a marker to open the commit.")];
}

// Values and flags of a test, or of a group (GROUP_REF + key): geomean over its tests, each scaled by its median.
function trendSeries(part, test, metric) {
  if (!test.startsWith(GROUP_REF)) {
    const sr = part.series[test];
    return sr ? { v: sr[metric], f: sr.f } : null;
  }
  const key = test.slice(GROUP_REF.length);
  const cols = part.tests.filter((t) => group(t) === key).map((t) => {
    const sr = part.series[t];
    const vals = sr[metric];
    const pos = vals.filter((x) => x > 0).sort((a, b) => a - b);
    return pos.length ? { vals, f: sr.f, med: pos[Math.floor(pos.length / 2)] } : null;
  }).filter((c) => c);
  if (!cols.length) return null;
  const scale = geomean(cols.map((c) => c.med));
  const v = [], f = [];
  part.commits.forEach((c, i) => {
    const g = geomean(cols.map((col) => col.vals[i] > 0 ? col.vals[i] / col.med : null));
    v.push(g === null ? null : g * scale);
    f.push(cols.some((col) => col.f[i] < 0) ? -1 : (cols.some((col) => col.f[i] > 0) ? 1 : 0));
  });
  return { v, f };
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
  for (let k = 0; k <= 5; ++k) {
    const y = lo + (hi - lo) * k / 5;
    svg.append(s("line", { class: "grid", x1: L, x2: W - R, y1: Y(y), y2: Y(y) }),
      s("text", { x: L - 6, y: Y(y) + 4, "text-anchor": "end" }, fmt(y)));
  }
  const step = Math.max(1, Math.ceil(xs.length / 12));
  xs.forEach((c, k) => {
    if (k % step) return;
    svg.append(s("text", { x: X(k), y: H - B + 14, "text-anchor": "end", transform: "rotate(-35 " + X(k) + " " + (H - B + 14) + ")" }, day(c.time) + " " + c.sha.slice(0, 7)));
  });
  svg.append(s("line", { class: "axis", x1: L, x2: L, y1: T, y2: H - B }), s("line", { class: "axis", x1: L, x2: W - R, y1: H - B, y2: H - B }),
    s("text", { x: 14, y: T + (H - T - B) / 2, transform: "rotate(-90 14 " + (T + (H - T - B) / 2) + ")", "text-anchor": "middle" }, ylabel || ""));
  for (const l of lines) {
    const pts = l.pts.slice().sort((a, b) => a.x - b.x);
    if (pts.length > 1) {
      svg.append(s("polyline", { fill: "none", stroke: l.color, "stroke-width": 1.5, "stroke-dasharray": l.dash || undefined,
        points: pts.map((q) => X(q.x) + "," + Y(q.y)).join(" ") }));
    }
    for (const q of pts) {
      const fill = q.f < 0 ? "#d00" : q.f > 0 ? "#0a0" : (l.hollow && !q.c.main) ? "#fff" : l.color;
      const url = commitUrl(q.c.sha);
      const marker = s("circle", { cx: X(q.x), cy: Y(q.y), r: q.f || l.hollow ? 4.5 : 3, fill, stroke: l.color, "stroke-width": 1.5 },
        s("title", {}, l.label + "  " + q.c.sha.slice(0, 12) + "  " + day(q.c.time) + "\n" + (q.c.subject || "") +
          "\n" + (q.c.branches || []).join(", ") + "\nvalue " + fmt(q.raw)));
      // native links: focusable and keyboard-activatable
      svg.append(url ? s("a", { href: url, target: "_blank", rel: "noopener",
        "aria-label": l.label + " " + q.c.sha.slice(0, 12) + " " + (q.c.subject || "") + ", value " + fmt(q.raw) }, marker) : marker);
    }
  }
  return svg;
}

async function branches() {
  const parts = await Promise.all(state.index.partitions.map(partition));
  const info = state.index.branch_info || {};
  const names = Object.keys(info).sort((a, b) => ("main" === a ? -1 : "main" === b ? 1 : (info[b].last_run || "").localeCompare(info[a].last_run || "")));
  const head = h("tr", {}, h("th", {}, "branch"), h("th", {}, "latest"), h("th", {}, "last run"), h("th", {}, "commits"),
    parts.map((part) => h("th", {}, part.partition)));
  const rows = names.map((name) => {
    const b = info[name];
    const url = commitUrl(b.sha);
    return h("tr", {},
      h("td", { className: "id" }, h("a", { href: "#/overview?ref=" + encodeURIComponent(name) }, name)),
      h("td", { className: "id", title: b.subject || "" }, url ? h("a", { href: url, target: "_blank", rel: "noopener" }, short(b.sha)) : short(b.sha)),
      h("td", {}, day(b.last_run)), h("td", {}, b.commits),
      parts.map((part) => {
        const i = resolve(part, name);
        if (i < 0) return h("td", { className: "na" }, "");
        const j = defaultBase(part, i);
        const rs = part.tests.map((t) => [ratio(part, t, i, j), part.series[t].thr[i] || 0.03]);
        const g = geomean(rs.map(([r]) => r));
        const worse = rs.filter(([r, thr]) => r !== null && r - 1 < -thr).length;
        const better = rs.filter(([r, thr]) => r !== null && r - 1 > thr).length;
        return h("td", {
          className: "cell", style: { background: worse ? shade(-0.1, 0.03) : better ? shade(0.1, 0.03) : "" },
          title: part.partition + ": " + short(part.commits[i].sha) + (j >= 0 ? " vs. " + short(part.commits[j].sha) : " (no base on main yet)") +
            "\n" + worse + " test(s) slower, " + better + " faster beyond threshold",
          onclick: () => go("compare", { head: name }),
        }, g === null ? "measured" : pct(g - 1), worse || better ? h("span", { className: "small" }, " " + worse + "\u2193 " + better + "\u2191") : "");
      }));
  });
  return [h("p", { className: "small" }, "Latest run of each branch vs. its merge base on main, or the nearest measured main ancestor of it (main: vs. the previous main commit): geomean over all tests, and the number of tests slower\u2193/faster\u2191 than the noise threshold. Click a cell for the per-test comparison." +
      (state.index.branch_days ? " Branches without a run in the last " + state.index.branch_days + " days are hidden." : "")),
    h("table", { className: "grid" }, h("thead", {}, head), h("tbody", {}, rows))];
}

async function compare(p) {
  const head = p.get("head") || "main";
  const base = p.get("base") || "";
  const parts = await Promise.all(state.index.partitions.map(partition));
  const cols = parts.map((part) => {
    const i = resolve(part, head);
    const j = i < 0 ? -1 : (base ? resolve(part, base) : defaultBase(part, i));
    return { part, i, j };
  });
  const [hin, hlist] = refInput("head", head, "head: branch or SHA");
  const [bin, blist] = refInput("base", base, "base: default merge base");
  const controls = h("div", { className: "controls" },
    h("label", {}, "Base ", bin, blist), h("label", {}, "Head ", hin, hlist),
    h("button", { onclick: () => go("compare", { base: bin.value, head: hin.value }) }, "Compare"),
    h("span", { className: "small" }, "Change of head vs. base, positive is better. Default base: merge base with main (or the previous main commit)."));
  const headRow = h("tr", {}, h("th", {}, "test"), cols.map(({ part, i, j }) => h("th", {}, part.partition, h("br"),
    h("span", { className: "small" }, j >= 0 ? short(part.commits[j].sha) : "-", " \u2192 ", i >= 0 ? short(part.commits[i].sha) : "-"))));
  const summary = h("tr", { className: "summary" }, h("td", { className: "id" }, "geomean"), cols.map(({ part, i, j }) => {
    const g = geomean(part.tests.map((t) => ratio(part, t, i, j)));
    return h("td", { style: { background: shade(g === null ? null : g - 1, 0.01) } }, g === null ? "" : pct(g - 1));
  }));
  const rows = testRows(state.index.tests, (t, title, key) => {
    if (!t) {
      return h("tr", { className: "group" }, h("td", {}, title), cols.map(({ part, i, j }) => {
        const g = geomean(part.tests.filter((x) => group(x) === key).map((x) => ratio(part, x, i, j)));
        return h("td", {}, g === null ? "" : pct(g - 1));
      }));
    }
    return h("tr", {}, h("td", { className: "id" }, t.id), cols.map(({ part, i, j }) => {
      const r = ratio(part, t.id, i, j);
      const sr = part.series[t.id];
      if (r === null) return h("td", { className: "na" }, sr && i >= 0 && "ok" !== statusOf(sr, i) ? statusOf(sr, i) : "");
      const thr = sr.thr[i] || 0.03;
      return h("td", { className: "cell", style: { background: shade(r - 1, thr) },
        title: t.id + " on " + part.partition + "\nbase " + fmt(sr.v[j]) + "\nhead " + fmt(sr.v[i]) + " " + (t.unit || ""),
        onclick: () => go("trend", { test: t.id, parts: part.partition, branch: head }) }, pct(r - 1));
    }));
  });
  return [controls, h("table", { className: "grid" }, h("thead", {}, headRow), h("tbody", {}, summary, rows))];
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
      state.index = await loadJSON("data/agg/index.json");
      document.getElementById("generated").textContent = "updated " + state.index.generated;
    }
    if (seq !== routeSeq) return;
    if (!state.index.partitions.length) {
      main.replaceChildren(h("p", {}, "No results published yet."));
      return;
    }
    const views = { overview, branches, trend, compare };
    const content = await (views[view] || overview)(p);
    if (seq === routeSeq) main.replaceChildren(...content);
  } catch (err) {
    if (seq === routeSeq) main.replaceChildren(h("p", { className: "error" }, "Error: " + err.message));
  }
}

window.addEventListener("hashchange", route);
route();
