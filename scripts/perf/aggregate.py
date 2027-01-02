#!/usr/bin/env python3
###############################################################################
# Copyright (c) Intel Corporation - All rights reserved.                      #
# This file is part of the LIBXSMM library.                                   #
#                                                                             #
# For information on the license, see the LICENSE file.                       #
# Further information: https://github.com/libxsmm/libxsmm/                    #
# SPDX-License-Identifier: BSD-3-Clause                                       #
###############################################################################
"""Ingest perf records (scripts/tool_perf.py) into a results tree, summarize every run against
its baseline (main runs), prune old runs, and report a commit (markdown).

Tree: suites/<hash>.json.gz (case IDs and units), runs/<partition>/<sha12>-<stamp>.json.gz
(metadata and values of one run), index.json (commits, branches, per-run summaries)."""
import argparse
import datetime
import gzip
import hashlib
import json
import math
import os
import re
import statistics
import sys

SCHEMA = 3           # record schema written by tool_perf.py
WINDOW = 5           # main runs forming the baseline
CASE_THRESHOLD = 0.05
GROUP_THRESHOLD = 0.02
# a group also regressed if this many of its compared cases are slower (subset, median unchanged)
GROUP_CASES = (5, 0.1)
MAD_FACTOR = 4.0
TOP = 10
# hardware/toolchain; the detected target is not part of it (detection changes are regressions)
ENV_KEYS = ("node", "cpu", "microcode", "kernel", "compiler")
MAIN = "main"


def sig(value, digits=4):
    return None if value is None else float("%.*g" % (digits, value))


def read_gz(path):
    with gzip.open(path, "rt") as handle:
        return json.load(handle)


def write_gz(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # mtime=0: identical content gives identical files
    with gzip.GzipFile(path, "wb", mtime=0) as handle:
        handle.write(json.dumps(obj, separators=(",", ":")).encode())


def group_of(ident):
    return ident.rsplit("/", 1)[0] if "/" in ident else ident.split("-")[0]


def parse_time(text):
    try:
        return datetime.datetime.fromisoformat(text).timestamp()
    except (TypeError, ValueError):
        return 0.0


def ingest(records, data):
    """Split records into suites/ and runs/; returns the number of ingested records."""
    count = 0
    for path in records:
        with open(path) as handle:
            record = json.load(handle)
        if SCHEMA != record.get("schema") or "cases" not in record:
            print("aggregate: %s has schema %s (need %d), skipped" % (path, record.get("schema"), SCHEMA),
                  file=sys.stderr)
            continue
        cases = record.pop("cases")
        suite = {"id": cases["id"], "unit": cases["unit"], "units": record.pop("units")}
        key = hashlib.sha1(json.dumps(suite, sort_keys=True).encode()).hexdigest()[:12]
        target = os.path.join(data, "suites", key + ".json.gz")
        if not os.path.exists(target):
            write_gz(target, suite)
        record.update(suite=key, v=cases["v"], jit=cases["jit"], st=cases["st"])
        partition = re.sub(r"[^A-Za-z0-9._-]", "_", record.get("partition") or "unknown")
        sha = re.sub(r"[^0-9a-f]", "", (record.get("sha") or "unknown").lower())[:12] or "unknown"
        stamp = re.sub(r"[^0-9]", "", record.get("run_time") or "")[:14] or "0"
        write_gz(os.path.join(data, "runs", partition, "%s-%s.json.gz" % (sha, stamp)), record)
        count += 1
    return count


class Store:
    """Run records and suites, loaded on demand."""

    def __init__(self, data):
        self.data, self.runs, self.suites, self.pos = data, {}, {}, {}

    def run(self, rel):
        if rel not in self.runs:
            self.runs[rel] = read_gz(os.path.join(self.data, rel))
        return self.runs[rel]

    def suite(self, key):
        if key not in self.suites:
            suite = read_gz(os.path.join(self.data, "suites", key + ".json.gz"))
            suite["index"] = {ident: i for i, ident in enumerate(suite["id"])}
            self.suites[key] = suite
        return self.suites[key]

    def positions(self, have, other):
        """Index in suite other of every case of suite have (None if missing)."""
        if (have, other) not in self.pos:
            index = self.suite(other)["index"]
            self.pos[(have, other)] = [index.get(i) for i in self.suite(have)["id"]]
        return self.pos[(have, other)]

    def drop(self):
        self.runs = {}


def meta_of(rel, record):
    return {
        "file": rel, "sha": record.get("sha"), "branch": record.get("branch") or "",
        "label": record.get("label"), "depth": record.get("depth"),
        "merge_base_depth": record.get("merge_base_depth"), "merge_base_main": record.get("merge_base_main"),
        "env": "|".join(str(record.get(k)) for k in ENV_KEYS), "run_time": record.get("run_time") or "",
        "commit_time": record.get("commit_time"), "subject": record.get("subject"), "author": record.get("author"),
        "node": record.get("node"), "target": record.get("libxsmm_target"), "elapsed": record.get("elapsed"),
        "url": record.get("ci_url"), "suite": record.get("suite"),
    }


def summarize(store, meta, window):
    """Per-case comparison of a run with the median of its window (main runs); aggregated per group
    (median of the case ratios: robust against single outliers in small groups)."""
    record = store.run(meta["file"])
    suite = store.suite(meta["suite"])
    bases = [(store.run(w["file"]), store.positions(meta["suite"], w["suite"])) for w in window]
    groups, top = {}, []
    total = {"log": 0.0, "n": 0, "reg": 0, "imp": 0, "lost": 0, "new": 0, "fail": 0, "ok": 0, "na": 0}
    for i, ident in enumerate(suite["id"]):
        group = groups.setdefault(group_of(ident), {"ratios": [], "reg": 0, "imp": 0, "fail": 0,
                                                     "abs": 0.0, "ok": 0, "jits": []})
        st, value = record["st"][i], record["v"][i]
        higher = "higher" == suite["units"][suite["unit"][i]][1]
        base, jits, last_ok, last_na = [], [], False, False
        for k, (run, pos) in enumerate(bases):
            j = pos[i]
            ok = j is not None and "o" == run["st"][j] and run["v"][j]
            if ok:
                base.append(run["v"][j])
                if run["jit"][j]:
                    jits.append(run["jit"][j])
            if k == len(bases) - 1:
                last_ok = bool(ok)
                last_na = j is not None and "n" == run["st"][j]
        if "F" == st:
            group["fail"] += 1
            total["fail"] += 1
            continue
        if "o" != st or not value:
            total["na"] += 1
            # JIT path lost: the latest baseline run was measured
            if "n" == st and last_ok:
                group["reg"] += 1
                total["lost"] += 1
                top.append((-1.0, ident))
            continue
        total["ok"] += 1
        group["ok"] += 1
        group["abs"] += math.log(value)
        if last_na:
            total["new"] += 1
        if not base:
            continue
        median = statistics.median(base)
        noise = statistics.median(abs(x - median) for x in base) / median if 3 <= len(base) else 0.0
        threshold = max(CASE_THRESHOLD, MAD_FACTOR * noise)
        ratio = value / median if higher else median / value
        delta = ratio - 1.0
        group["ratios"].append(ratio)
        total["log"] += math.log(ratio)
        total["n"] += 1
        for acc in (group, total):
            if delta < -threshold:
                acc["reg"] += 1
            elif delta > threshold:
                acc["imp"] += 1
        if delta < -threshold:
            top.append((delta, ident))
        if jits and record["jit"][i]:
            group["jits"].append(statistics.median(jits) / record["jit"][i])
    out = {}
    for name, g in groups.items():
        out[name] = [round(statistics.median(g["ratios"]) - 1.0, 4) if g["ratios"] else None,
                     sig(math.exp(g["abs"] / g["ok"])) if g["ok"] else None,
                     g["reg"], g["imp"], g["fail"],
                     round(statistics.median(g["jits"]) - 1.0, 3) if g["jits"] else None, len(g["ratios"])]
    top.sort()
    return {
        "gm": round(math.exp(total["log"] / total["n"]) - 1.0, 4) if total["n"] else None,
        "n": [total["ok"], total["na"], total["fail"]], "cmp": total["n"],
        "reg": total["reg"], "imp": total["imp"], "lost": total["lost"], "new": total["new"],
        "g": out, "top": [[ident, round(delta, 4)] for delta, ident in top[:TOP]],
    }


def order_key(entry):
    base = entry["base_depth"]
    return (base if base is not None else float("inf"), 0 if entry["main"] else 1,
            entry["depth"] if entry["depth"] is not None else 0, entry["run_time"])


def aggregate(data, repo_url, order, branch_days, keep_main, hidden, reset_cache=False):
    index_path = os.path.join(data, "index.json")
    cache = {}
    if os.path.exists(index_path) and not reset_cache:
        try:
            with open(index_path) as handle:
                old = json.load(handle)
            if SCHEMA == old.get("schema"):
                for runs in old.get("runs", {}).values():
                    for run in runs:
                        cache[run["file"]] = run
        except (OSError, ValueError):
            cache = {}
    store = Store(data)
    now = datetime.datetime.now(datetime.timezone.utc)
    cutoff = (now - datetime.timedelta(days=branch_days)).timestamp() if 0 < branch_days else 0.0

    # metadata of all runs (cached, else from the run file)
    parts = {}
    for partition in sorted(os.listdir(os.path.join(data, "runs")) if os.path.isdir(os.path.join(data, "runs")) else []):
        for root, _, files in os.walk(os.path.join(data, "runs", partition)):
            for name in files:
                if not name.endswith(".json.gz"):
                    continue
                rel = os.path.relpath(os.path.join(root, name), data).replace(os.sep, "/")
                meta = {k: v for k, v in cache[rel].items() if k in META_KEYS} if rel in cache else meta_of(rel, store.run(rel))
                parts.setdefault(partition, []).append(meta)
        store.drop()

    # main commits and branch activity over all partitions
    main_shas = {m["sha"] for metas in parts.values() for m in metas if MAIN == m["branch"]}
    last_run = {}
    for metas in parts.values():
        for m in metas:
            if m["run_time"] > last_run.get(m["branch"], ""):
                last_run[m["branch"]] = m["run_time"]
    active = {b for b, t in last_run.items() if MAIN == b or parse_time(t) >= cutoff}

    # retention: newest keep_main main commits, labeled runs, runs of active branches
    main_depths = sorted({m["depth"] for metas in parts.values() for m in metas
                          if m["sha"] in main_shas and m["depth"] is not None}, reverse=True)
    min_depth = main_depths[keep_main - 1] if 0 < keep_main < len(main_depths) else -1
    removed = 0
    for partition, metas in parts.items():
        kept = []
        for m in metas:
            is_main = m["sha"] in main_shas
            if m["label"] or (is_main and (m["depth"] or 0) >= min_depth) or (not is_main and m["branch"] in active):
                kept.append(m)
            else:
                os.remove(os.path.join(data, m["file"]))
                removed += 1
        parts[partition] = kept
    used = {m["suite"] for metas in parts.values() for m in metas}
    for name in os.listdir(os.path.join(data, "suites")) if os.path.isdir(os.path.join(data, "suites")) else []:
        if name.endswith(".json.gz") and name[:-len(".json.gz")] not in used:
            os.remove(os.path.join(data, "suites", name))

    runs_out, commits, groups = {}, {}, {}
    computed = 0
    for partition, metas in parts.items():
        if partition in hidden:
            continue
        for m in metas:
            m["main"] = m["sha"] in main_shas
            # main commits are their own merge base; branch runs without one get no baseline
            m["base_depth"] = m["depth"] if m["main"] else m["merge_base_depth"]
        history = sorted((m for m in metas if m["main"] and m["depth"] is not None),
                         key=lambda m: (m["depth"], m["run_time"]))
        releases = sorted((m for m in metas if m["label"]), key=lambda m: (m["depth"] or 0, m["run_time"]))
        out = []
        for m in sorted(metas, key=lambda m: m["run_time"]):
            window = []
            if m["base_depth"] is not None:
                # main: strictly older main commits; branch: measured ancestors of its merge base
                window = [h for h in history if h["env"] == m["env"] and h["file"] != m["file"] and (
                    h["depth"] < m["base_depth"] if m["main"] else h["depth"] <= m["base_depth"])][-WINDOW:]
            base = [w["file"] for w in window]
            old = cache.get(m["file"])
            if old and old.get("base") == base and old.get("main") == m["main"] and all(k in old for k in SUMMARY_KEYS):
                summary = {k: old[k] for k in SUMMARY_KEYS}
            else:
                summary = summarize(store, m, window)
                computed += 1
            entry = dict(m, base=base, **summary)
            # latest release on the same machine (node and CPU): progress since the release
            same = [r for r in releases if r["env"].split("|")[:2] == m["env"].split("|")[:2] and not m["label"]]
            if same:
                ref = same[-1]
                if old and (old.get("rel") or {}).get("file") == ref["file"]:
                    entry["rel"] = old["rel"]
                else:
                    vs = summarize(store, m, [ref])
                    entry["rel"] = {"label": ref["label"], "file": ref["file"], "sha": ref["sha"], "gm": vs["gm"],
                                    "reg": vs["reg"], "imp": vs["imp"], "lost": vs["lost"], "new": vs["new"], "cmp": vs["cmp"],
                                    "g": {k: [v[0], v[2], v[3], v[6]] for k, v in vs["g"].items()}}
                    computed += 1
            out.append(entry)
            for name in summary["g"]:
                groups.setdefault(name, len(groups))
            commit = commits.setdefault(m["sha"], {
                "sha": m["sha"], "main": m["main"], "branches": set(), "labels": set(), "depth": m["depth"],
                "base_depth": m["base_depth"], "merge_base_main": m["merge_base_main"], "time": m["commit_time"],
                "subject": m["subject"], "author": m["author"], "run_time": ""})
            if m["main"]:
                commit["branches"].add(MAIN)
            if m["branch"] in active or m["label"]:
                commit["branches"].add(m["label"] or m["branch"])
            if m["label"]:
                commit["labels"].add(m["label"])
            commit["run_time"] = max(commit["run_time"], m["run_time"])
        store.drop()
        runs_out[partition] = out

    ordered = sorted(commits.values(), key=order_key)
    for c in ordered:
        c["branches"], c["labels"] = sorted(c["branches"]), sorted(c["labels"])
    branches = {}
    for c in ordered:
        for b in c["branches"]:
            info = branches.setdefault(b, {"sha": c["sha"], "last_run": "", "commits": 0})
            info["commits"] += 1
            if c["run_time"] >= info["last_run"]:
                info.update(sha=c["sha"], last_run=c["run_time"])
    known = [p for p in order if p in runs_out] + sorted(p for p in runs_out if p not in order)
    combos = {}
    for name in groups:
        combos.setdefault(name.split("/")[0], len(combos))
    index = {
        "schema": SCHEMA,
        "generated": now.isoformat(timespec="seconds"),
        "repo_url": repo_url,
        "partitions": known,
        # suite order, groups of a combo together
        "groups": sorted(groups, key=lambda g: (combos[g.split("/")[0]], groups[g])),
        "threshold": {"case": CASE_THRESHOLD, "group": GROUP_THRESHOLD, "group_cases": GROUP_CASES,
                      "mad_factor": MAD_FACTOR, "window": WINDOW},
        "branch_days": branch_days,
        "commits": ordered,
        "branches": branches,
        "runs": {p: runs_out[p] for p in known},
    }
    with open(index_path, "w") as handle:
        json.dump(index, handle, separators=(",", ":"))
    print("aggregate: %d partitions, %d runs (%d summarized, %d pruned), %d commits, %d groups" % (
        len(known), sum(len(r) for r in runs_out.values()), computed, removed, len(ordered), len(groups)))
    return index


META_KEYS = ("file", "sha", "branch", "label", "depth", "merge_base_depth", "merge_base_main", "env", "run_time",
             "commit_time", "subject", "author", "node", "target", "elapsed", "url", "suite")
SUMMARY_KEYS = ("gm", "n", "cmp", "reg", "imp", "lost", "new", "g", "top")


def pct(x):
    return "" if x is None else "%+.1f%%" % (100.0 * x)


def slower(entry):
    """Group entry [delta, abs, slower, faster, fail, jit, compared] regressed (small groups: by their cases)."""
    if entry[6] < GROUP_CASES[0]:
        return 0 < entry[2]
    return (entry[0] is not None and entry[0] < -GROUP_THRESHOLD) or \
        entry[2] >= max(GROUP_CASES[0], GROUP_CASES[1] * entry[6])


def release_report(index, sha):
    """Markdown lines: change of a commit since the latest release (labeled run on the same machine)."""
    rows, label = [], None
    for partition in index["partitions"]:
        runs = [r for r in index["runs"][partition] if (r["sha"] or "").startswith(sha) and r.get("rel")]
        if not runs:
            continue
        rel = max(runs, key=lambda r: r["run_time"])["rel"]
        label = label or rel["label"]
        moved = sorted((v[0], g) for g, v in rel["g"].items() if v[0] is not None and v[3] >= GROUP_CASES[0])
        rows.append("| %s | %s | %s | %d | %d | %d | %d | %s | %s |" % (
            partition, rel["label"], pct(rel["gm"]), rel["cmp"], rel["imp"], rel["reg"] + rel["lost"], rel.get("new", 0),
            ", ".join("%s %s" % (g, pct(d)) for d, g in reversed(moved[-5:]) if d > GROUP_THRESHOLD),
            ", ".join("%s %s" % (g, pct(d)) for d, g in moved[:5] if d < -GROUP_THRESHOLD)))
    if not rows:
        return []
    return ["", "Since release %s (same node; groups: median of the case ratios; new JIT: n/a in the release):" % label, "",
            "| partition | release | geomean | compared | faster | slower | new JIT | fastest groups | slowest groups |",
            "|---|---|---|---|---|---|---|---|---|"] + rows


def report(index, sha, dashboard):
    """Markdown summary of a commit (CI job summary); returns (text, number of regressions/failures)."""
    rows, details, problems = [], [], 0
    for partition in index["partitions"]:
        runs = [r for r in index["runs"][partition] if (r["sha"] or "").startswith(sha)]
        if not runs:
            continue
        run = max(runs, key=lambda r: r["run_time"])
        slow = sorted(((g, v[0], v[2], v[6]) for g, v in run["g"].items() if slower(v)),
                      key=lambda x: (x[1] if x[1] is not None else 0.0, -x[2]))
        fast = [g for g, v in run["g"].items() if v[0] is not None and v[0] > GROUP_THRESHOLD]
        fails = [g for g, v in run["g"].items() if v[4]]
        problems += len(slow) + run["n"][2] + run["lost"]
        rows.append("| %s | %s | %s | %s | %d | %d | %d | %d | %d | %s |" % (
            partition, run["target"], pct(run["gm"]) if run["base"] else "no baseline",
            "%d" % len(run["base"]), run["reg"], run["imp"], run["lost"], run["n"][2], len(fast),
            ", ".join("%s %s (%d/%d slower)" % (g, pct(d), r, n) for g, d, r, n in slow[:6])
            + (" ..." if 6 < len(slow) else "")))
        if run["top"] or fails:
            details.append("**%s**: slowest cases %s%s" % (partition, ", ".join(
                "`%s` %s" % (ident, "lost JIT" if -1.0 == delta else pct(delta)) for ident, delta in run["top"]),
                ("; FAIL in " + ", ".join(fails)) if fails else ""))
    if not rows:
        return "Performance: no results for `%s`" % sha[:12], 0
    head = "Performance: %s for `%s` (slower groups, FAIL, lost JIT paths)" % (
        "%d regression(s)/failure(s)" % problems if problems else "no regressions", sha[:12])
    if dashboard:
        head += " - [dashboard](%s#/commit?sha=%s)" % (dashboard, sha[:12])
    lines = [head, "", "| partition | target | geomean | base runs | slower | faster | lost | FAIL | faster groups | slower groups |",
             "|---|---|---|---|---|---|---|---|---|---|"] + rows
    if details:
        lines += [""] + details
    lines += release_report(index, sha)
    lines += ["", "Cases are compared with the median of the last %d main runs (same node); a case is slower/faster "
              "beyond max(%s, %g x noise). A group is slower if the median of its cases is below -%s or if at least "
              "max(%d, %d%%) of its cases are slower (groups of fewer cases: any slower case)." % (WINDOW, pct(CASE_THRESHOLD)[1:], MAD_FACTOR,
                                                          pct(GROUP_THRESHOLD)[1:], GROUP_CASES[0], 100 * GROUP_CASES[1])]
    return "\n".join(lines), problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-d", "--data", required=True, help="results tree")
    parser.add_argument("-i", "--ingest", nargs="*", default=[], help="perf-*.json records to add")
    parser.add_argument("--repo-url", default="https://github.com/libxsmm/libxsmm")
    parser.add_argument("--order", default="arl rpl cwf emr gnrap zen5 gb300", help="preferred partition order")
    parser.add_argument("--report", metavar="SHA", help="print a markdown report for SHA (after aggregating)")
    parser.add_argument("--dashboard", default="", help="dashboard URL for the report")
    parser.add_argument("--branch-days", type=int, default=int(os.environ.get("PERF_BRANCH_DAYS", "60")),
                        help="keep branches with a run in the last N days (0: all)")
    parser.add_argument("--keep-main", type=int, default=int(os.environ.get("PERF_KEEP_MAIN", "150")),
                        help="keep the runs of the newest N main commits (0: all); labeled runs are kept")
    parser.add_argument("--hide", default=os.environ.get("PERF_HIDE", ""), help="partitions not shown")
    parser.add_argument("--rebuild", action="store_true", help="summarize every run again (ignore the cache)")
    args = parser.parse_args()

    if args.ingest:
        ingest(args.ingest, args.data)
    index = aggregate(args.data, args.repo_url, args.order.split(), args.branch_days, args.keep_main,
                      args.hide.split(), args.rebuild)
    if args.report:
        text, _ = report(index, args.report, args.dashboard)
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
