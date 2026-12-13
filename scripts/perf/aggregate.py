#!/usr/bin/env python3
###############################################################################
# Copyright (c) Intel Corporation - All rights reserved.                      #
# This file is part of the LIBXSMM library.                                   #
#                                                                             #
# For information on the license, see the LICENSE file.                       #
# Further information: https://github.com/libxsmm/libxsmm/                    #
# SPDX-License-Identifier: BSD-3-Clause                                       #
###############################################################################
"""Ingest perf records (scripts/tool_perf.py) into a results tree, aggregate
data/raw into data/agg for the dashboard, and report regressions of a commit."""
import argparse
import datetime
import glob
import json
import os
import re
import shutil
import statistics
import sys

WINDOW = 10          # main-branch runs forming the baseline
MIN_RUNS = 3         # baseline needs at least this many runs
MIN_THRESHOLD = 0.03
MAD_FACTOR = 4.0
ENV_KEYS = ("node", "cpu", "microcode", "kernel", "compiler", "libxsmm_target")
MAIN = "main"
# one character per commit in the aggregated status strings
STATUS_CODE = {"ok": "o", "n/a": "n", "FAIL": "F", "pending": "p", "missing": "-"}


def sig(value, digits=4):
    return None if value is None else float("%.*g" % (digits, value))


def rnd(value):
    return None if value is None else round(value, 4)


def parse_time(text):
    try:
        return datetime.datetime.fromisoformat(text).timestamp()
    except (TypeError, ValueError):
        return 0.0


def ingest(records, data):
    """Copy records into data/raw/<partition>/<yyyy>/<sha12>-<runtime>.json."""
    for path in records:
        with open(path) as handle:
            record = json.load(handle)
        partition = re.sub(r"[^A-Za-z0-9._-]", "_", record.get("partition") or "unknown")
        sha = re.sub(r"[^0-9a-f]", "", (record.get("sha") or "unknown").lower())[:12] or "unknown"
        stamp = re.sub(r"[^0-9]", "", record.get("run_time") or "")[:14] or "0"
        folder = os.path.join(data, "raw", partition, stamp[:4])
        os.makedirs(folder, exist_ok=True)
        shutil.copyfile(path, os.path.join(folder, "%s-%s.json" % (sha, stamp)))


def load_runs(data):
    runs = {}
    for path in sorted(glob.glob(os.path.join(data, "raw", "*", "*", "*.json"))):
        with open(path) as handle:
            record = json.load(handle)
        partition = os.path.basename(os.path.dirname(os.path.dirname(path)))
        runs.setdefault(partition, []).append(record)
    return runs


def merge_commits(records):
    """One entry per SHA (latest run wins), ordered by commit time."""
    commits = {}
    for record in sorted(records, key=lambda r: r.get("run_time") or ""):
        sha = record.get("sha")
        if not sha:
            continue
        entry = commits.setdefault(sha, {"branches": set(), "runs": 0})
        entry["branches"].add(record.get("branch") or "")
        entry["runs"] += 1
        entry["record"] = record
    ordered = sorted(commits.items(), key=lambda kv: (parse_time(kv[1]["record"].get("commit_time")),
                                                      kv[1]["record"].get("run_time") or ""))
    return [(sha, entry) for sha, entry in ordered]


def oriented(value, baseline, better):
    """Relative change, positive means better."""
    if not value or not baseline:
        return None
    return value / baseline - 1.0 if "higher" == better else baseline / value - 1.0


def aggregate_partition(partition, records, cutoff):
    commits = [(sha, entry) for sha, entry in merge_commits(records)
               if MAIN in entry["branches"] or parse_time(entry["record"].get("run_time")) >= cutoff]
    tests, meta = [], {}
    for _, entry in commits:
        for result in entry["record"].get("results", []):
            if result["id"] not in meta:
                tests.append(result["id"])
            meta[result["id"]] = {k: result.get(k) for k in ("tool", "unit", "better")}

    out_commits = []
    series = {t: {"v": [], "mad": [], "jit": [], "st": [], "d": [], "thr": [], "f": []} for t in tests}
    index_of = {}
    for i, (sha, entry) in enumerate(commits):
        record = entry["record"]
        index_of[sha] = i
        out_commits.append({
            "sha": sha,
            "branches": sorted(entry["branches"]),
            "main": MAIN in entry["branches"],
            "time": record.get("commit_time"),
            "run_time": record.get("run_time"),
            "subject": record.get("subject"),
            "author": record.get("author"),
            "merge_base_main": record.get("merge_base_main"),
            "url": record.get("ci_url"),
            "node": record.get("node"),
            "target": record.get("libxsmm_target"),
            "env": "|".join(str(record.get(k)) for k in ENV_KEYS),
            "runs": entry["runs"],
        })
        results = {r["id"]: r for r in record.get("results", [])}
        for test in tests:
            result = results.get(test, {})
            ok = "ok" == result.get("status") and result.get("value") is not None
            series[test]["v"].append(sig(result.get("value")) if ok else None)
            series[test]["mad"].append(sig(result.get("mad"), 3) if ok else None)
            series[test]["jit"].append(sig(result.get("jit_ms"), 3) if ok else None)
            series[test]["st"].append(STATUS_CODE.get(result.get("status", "missing"), "F"))

    main_idx = [i for i, c in enumerate(out_commits) if c["main"]]
    for i, commit in enumerate(out_commits):
        if commit["main"]:
            pool = [j for j in main_idx if j < i]
        else:
            anchor = index_of.get(commit["merge_base_main"])
            limit = anchor + 1 if anchor is not None and out_commits[anchor]["main"] else i
            pool = [j for j in main_idx if j < limit]
        pool = [j for j in pool if out_commits[j]["env"] == commit["env"]]
        for test in tests:
            data = series[test]
            value = data["v"][i]
            window = [j for j in pool if data["v"][j] is not None][-WINDOW:]
            delta = thr = None
            flag = 0
            if value is not None and len(window) >= MIN_RUNS:
                baseline = statistics.median(data["v"][j] for j in window)
                noise = statistics.median((data["mad"][j] or 0.0) / data["v"][j] for j in window)
                thr = max(MIN_THRESHOLD, MAD_FACTOR * noise)
                delta = oriented(value, baseline, meta[test]["better"])
                if delta is not None:
                    flag = -1 if delta < -thr else (1 if delta > thr else 0)
            data["d"].append(rnd(delta))
            data["thr"].append(rnd(thr))
            data["f"].append(flag)

    for data in series.values():
        data["st"] = "".join(data["st"])
    return {"partition": partition, "tests": tests, "meta": meta,
            "commits": out_commits, "series": series}


def aggregate(data, repo_url, order, branch_days):
    runs = load_runs(data)
    agg_dir = os.path.join(data, "agg")
    os.makedirs(agg_dir, exist_ok=True)
    now = datetime.datetime.now(datetime.timezone.utc)
    # branches without a run for branch_days drop out of the dashboard (data/raw keeps them)
    cutoff = (now - datetime.timedelta(days=branch_days)).timestamp() if 0 < branch_days else 0.0
    known = [p for p in order if p in runs] + sorted(p for p in runs if p not in order)
    tests, meta, branches, info = [], {}, {}, {}
    for partition in known:
        result = aggregate_partition(partition, runs[partition], cutoff)
        with open(os.path.join(agg_dir, partition + ".json"), "w") as handle:
            json.dump(result, handle, separators=(",", ":"))
        for test in result["tests"]:
            if test not in meta:
                tests.append(test)
            meta[test] = result["meta"][test]
        for commit in result["commits"]:
            for branch in commit["branches"]:
                branches.setdefault(branch, {})[partition] = commit["sha"]
                entry = info.setdefault(branch, {"commits": set(), "partitions": set(), "last_run": ""})
                entry["commits"].add(commit["sha"])
                entry["partitions"].add(partition)
                if (commit["run_time"] or "") >= entry["last_run"]:
                    entry.update(last_run=commit["run_time"] or "", sha=commit["sha"], subject=commit["subject"],
                                 author=commit["author"], merge_base_main=commit["merge_base_main"])
    for entry in info.values():
        entry["commits"] = len(entry["commits"])
        entry["partitions"] = sorted(entry["partitions"], key=known.index)
    index = {
        "generated": now.isoformat(timespec="seconds"),
        "repo_url": repo_url,
        "partitions": known,
        "tests": [dict(id=t, **meta[t]) for t in tests],
        "branches": branches,
        "branch_info": info,
        "branch_days": branch_days,
        "threshold": {"min": MIN_THRESHOLD, "mad_factor": MAD_FACTOR, "window": WINDOW},
        "status_codes": {code: name for name, code in STATUS_CODE.items()},
    }
    with open(os.path.join(agg_dir, "index.json"), "w") as handle:
        json.dump(index, handle, indent=1)
    return index


def report(data, sha, dashboard):
    """Markdown summary of flagged tests for one commit (CI job summary)."""
    lines, regressions = [], 0
    for path in sorted(glob.glob(os.path.join(data, "agg", "*.json"))):
        if "index.json" == os.path.basename(path):
            continue
        with open(path) as handle:
            part = json.load(handle)
        idx = next((i for i, c in enumerate(part["commits"]) if c["sha"].startswith(sha)), None)
        if idx is None:
            continue
        flagged = []
        names = {code: name for name, code in STATUS_CODE.items()}
        for test in part["tests"]:
            series = part["series"][test]
            status = names.get(series["st"][idx], "FAIL")
            if status not in ("ok", "n/a", "pending", "missing"):
                flagged.append((test, status, None, None))
            elif series["f"][idx]:
                flagged.append((test, "regression" if series["f"][idx] < 0 else "improvement",
                                series["d"][idx], series["thr"][idx]))
        regressions += sum(1 for f in flagged if f[1] not in ("improvement",))
        if flagged:
            lines.append("**%s**" % part["partition"])
            lines.append("")
            lines.append("| test | status | change | threshold |")
            lines.append("|---|---|---|---|")
            for test, status, delta, thr in flagged:
                lines.append("| %s | %s | %s | %s |" % (
                    test, status, "" if delta is None else "%+.1f %%" % (100 * delta),
                    "" if thr is None else "%.1f %%" % (100 * thr)))
            lines.append("")
    head = "Performance: %s for `%s`" % (
        "%d regression(s)/failure(s)" % regressions if regressions else "no regressions", sha[:12])
    if dashboard:
        head += " ([compare](%s#/compare?head=%s))" % (dashboard, sha[:12])
    return "\n".join([head, ""] + lines), regressions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-d", "--data", required=True, help="results tree (contains raw/ and agg/)")
    parser.add_argument("-i", "--ingest", nargs="*", default=[], help="perf-*.json records to add")
    parser.add_argument("--repo-url", default="https://github.com/libxsmm/libxsmm")
    parser.add_argument("--order", default="arl arlh adl rpl cwf emr gnrap zen5 gb300",
                        help="preferred partition order")
    parser.add_argument("--report", metavar="SHA", help="print a markdown report for SHA")
    parser.add_argument("--dashboard", default="", help="dashboard URL for the report")
    parser.add_argument("--branch-days", type=int, default=int(os.environ.get("PERF_BRANCH_DAYS", "90")),
                        help="show branches with a run in the last N days (0: all)")
    args = parser.parse_args()

    if args.ingest:
        ingest(args.ingest, args.data)
    if args.report:
        text, _ = report(args.data, args.report, args.dashboard)
        print(text)
        return 0
    index = aggregate(args.data, args.repo_url, args.order.split(), args.branch_days)
    print("aggregate: %d partitions, %d tests, %d branches" % (
        len(index["partitions"]), len(index["tests"]), len(index["branches"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
