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
import bisect
import datetime
import glob
import json
import os
import re
import shutil
import statistics
import subprocess
import sys

WINDOW = 10          # main-branch runs forming the baseline
MIN_RUNS = 3         # baseline needs at least this many runs
MIN_THRESHOLD = 0.03
MAD_FACTOR = 4.0
# hardware/toolchain; the detected target is not part of it (detection changes are regressions)
ENV_KEYS = ("node", "cpu", "microcode", "kernel", "compiler")
MAIN = "main"
# one character per commit in the aggregated status strings
STATUS_CODE = {"ok": "o", "n/a": "n", "FAIL": "F", "pending": "p", "missing": "-"}


def sig(value, digits=4):
    return None if value is None else float("%.*g" % (digits, value))


def rnd(value):
    return None if value is None else round(value, 4)


def order_tests(tests):
    """Groups (ID prefix) in first-seen order; tests added later to a group join it."""
    groups = {}
    for test in tests:
        groups.setdefault(test.split("-")[0], len(groups))

    def key(test):
        prefix, _, num = test.partition("-")
        return (groups[prefix], int(num) if num.isdigit() else float("inf"), test)
    return sorted(tests, key=key)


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


def first_parent_depth(git_dir, rev):
    if not git_dir or not re.match(r"^[0-9a-f]{7,40}$", rev or ""):
        return None
    try:
        out = subprocess.run(["git", "-C", git_dir, "rev-list", "--count", "--first-parent", rev, "--"],
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, universal_newlines=True, check=True)
        return int(out.stdout)
    except (OSError, subprocess.CalledProcessError, ValueError):
        return None


def backfill(record, git_dir):
    """Add depth and merge_base_depth to a record without them (schema 1); True if done."""
    depth = first_parent_depth(git_dir, record.get("sha"))
    if depth is None:
        return False
    record["depth"] = depth
    if record.get("merge_base_depth") is None:
        record["merge_base_depth"] = first_parent_depth(git_dir, record.get("merge_base_main"))
    return True


def load_runs(data, git_dir=None):
    runs, skipped = {}, 0
    for path in sorted(glob.glob(os.path.join(data, "raw", "*", "*", "*.json"))):
        with open(path) as handle:
            record = json.load(handle)
        if record.get("sha") and record.get("depth") is None and backfill(record, git_dir):
            # once: the backfilled record is published with data/raw
            with open(path, "w") as handle:
                json.dump(record, handle, indent=1)
        # records without first-parent ancestry cannot be ordered
        if not record.get("sha") or record.get("depth") is None:
            skipped += 1
            continue
        partition = os.path.basename(os.path.dirname(os.path.dirname(path)))
        runs.setdefault(partition, []).append(record)
    if skipped:
        print("aggregate: skipped %d record(s) without ancestry (see --git)" % skipped, file=sys.stderr)
    return runs


def oriented(value, baseline, better):
    """Relative change, positive means better."""
    if not value or not baseline:
        return None
    return value / baseline - 1.0 if "higher" == better else baseline / value - 1.0


def env_of(record):
    return "|".join(str(record.get(k)) for k in ENV_KEYS)


def ok_result(record, test):
    result = record["_results"].get(test, {})
    return result if "ok" == result.get("status") and result.get("value") else None


def aggregate_partition(partition, records, cutoff):
    records = sorted(records, key=lambda r: r.get("run_time") or "")
    main_shas = {r["sha"] for r in records if MAIN == r.get("branch")}
    for record in records:
        record["_main"] = record["sha"] in main_shas
        # main commits are their own merge base; branch runs without one get no baseline
        record["_base"] = record["depth"] if record["_main"] else record.get("merge_base_depth")
        record["_results"] = {r["id"]: r for r in record.get("results", [])}

    # activity, head (latest run), and history of a branch come from its own runs only
    last_run, heads = {}, {}
    for record in records:
        branch = record.get("branch") or ""
        last_run[branch] = record.get("run_time") or ""
        heads[branch] = record
    active = {b for b, t in last_run.items() if MAIN == b or parse_time(t) >= cutoff}
    tip = max((r for r in records if r["_main"]), key=lambda r: r["depth"], default=None)
    if tip:
        heads[MAIN] = tip

    commits = {}
    for record in records:
        branch = record.get("branch") or ""
        if branch not in active and not record["_main"]:
            continue
        entry = commits.setdefault(record["sha"], {"branches": set(), "runs": 0})
        if branch in active:
            entry["branches"].add(branch)
        if record["_main"]:
            entry["branches"].add(MAIN)
        entry["runs"] += 1
        entry["record"] = record
    # git-graph order: main by first-parent depth, branch commits right after their merge base
    ordered = sorted(commits.values(), key=lambda e: (
        e["record"]["_base"] if e["record"]["_base"] is not None else float("inf"),
        0 if e["record"]["_main"] else 1, e["record"]["depth"], e["record"].get("run_time") or ""))

    tests, meta = [], {}
    for entry in ordered:
        for result in entry["record"].get("results", []):
            if result["id"] not in meta:
                tests.append(result["id"])
            meta[result["id"]] = {k: result.get(k) for k in ("tool", "unit", "better")}
    tests = order_tests(tests)

    # baseline: every run of a main commit (reruns count), by first-parent depth; n/a runs are None
    history = {}
    for record in sorted((r for r in records if r["_main"]), key=lambda r: (r["depth"], r.get("run_time") or "")):
        per_env = history.setdefault(env_of(record), {})
        for test in tests:
            result = ok_result(record, test)
            if result or "n/a" == record["_results"].get(test, {}).get("status"):
                depths, samples = per_env.setdefault(test, ([], []))
                depths.append(record["depth"])
                samples.append((result["value"], result.get("mad") or 0.0) if result else None)

    out_commits = []
    series = {t: {"v": [], "mad": [], "jit": [], "st": [], "d": [], "thr": [], "f": []} for t in tests}
    for entry in ordered:
        record = entry["record"]
        out_commits.append({
            "sha": record["sha"],
            "branches": sorted(entry["branches"]),
            "main": record["_main"],
            "depth": record["depth"],
            "base_depth": record["_base"],
            "time": record.get("commit_time"),
            "run_time": record.get("run_time"),
            "subject": record.get("subject"),
            "author": record.get("author"),
            "merge_base_main": record.get("merge_base_main"),
            "url": record.get("ci_url"),
            "node": record.get("node"),
            "target": record.get("libxsmm_target"),
            "runs": entry["runs"],
        })
        pool = history.get(env_of(record), {})
        for test in tests:
            data = series[test]
            result = ok_result(record, test)
            value = result["value"] if result else None
            data["v"].append(sig(value))
            data["mad"].append(sig(result.get("mad"), 3) if result else None)
            data["jit"].append(sig(result.get("jit_ms"), 3) if result else None)
            status = record["_results"].get(test, {}).get("status", "missing")
            data["st"].append(STATUS_CODE.get(status, "F"))
            delta = thr = None
            flag = 0
            depths, samples = pool.get(test, ([], []))
            if record["_base"] is not None and (value is not None or "n/a" == status):
                # main: strictly older main commits; branch: measured ancestors of its merge base
                end = (bisect.bisect_left if record["_main"] else bisect.bisect_right)(depths, record["_base"])
                window = samples[max(0, end - WINDOW):end]
                healthy = [x for x in window if x]
                if value is None:
                    # JIT path lost: the latest baseline run was measured
                    flag = -1 if window and window[-1] else 0
                elif len(healthy) >= MIN_RUNS:
                    baseline = statistics.median(v for v, _ in healthy)
                    noise = statistics.median(m / v for v, m in healthy)
                    thr = max(MIN_THRESHOLD, MAD_FACTOR * noise)
                    delta = oriented(value, baseline, meta[test]["better"])
                    if delta is not None:
                        flag = -1 if delta < -thr else (1 if delta > thr else 0)
            data["d"].append(rnd(delta))
            data["thr"].append(rnd(thr))
            data["f"].append(flag)

    for data in series.values():
        data["st"] = "".join(data["st"])
    branches = {}
    for branch in sorted(active):
        if branch in heads:
            head = heads[branch]
            branches[branch] = {
                "sha": head["sha"], "last_run": last_run.get(branch, ""), "subject": head.get("subject"),
                "author": head.get("author"), "merge_base_main": head.get("merge_base_main"),
                "commits": sum(1 for e in ordered if branch in e["branches"])}
    return {"partition": partition, "tests": tests, "meta": meta,
            "heads": {b: v["sha"] for b, v in branches.items()},
            "commits": out_commits, "series": series}, branches


def aggregate(data, repo_url, order, branch_days, hidden, git_dir=None):
    runs = load_runs(data, git_dir)
    agg_dir = os.path.join(data, "agg")
    os.makedirs(agg_dir, exist_ok=True)
    now = datetime.datetime.now(datetime.timezone.utc)
    # branches without a run for branch_days drop out of the dashboard (data/raw keeps them)
    cutoff = (now - datetime.timedelta(days=branch_days)).timestamp() if 0 < branch_days else 0.0
    known = [p for p in order if p in runs] + sorted(p for p in runs if p not in order)
    known = [p for p in known if p not in hidden]
    for path in glob.glob(os.path.join(agg_dir, "*.json")):
        name = os.path.splitext(os.path.basename(path))[0]
        if "index" != name and name not in known:
            os.remove(path)
    tests, meta, branches, info = [], {}, {}, {}
    for partition in known:
        result, heads = aggregate_partition(partition, runs[partition], cutoff)
        with open(os.path.join(agg_dir, partition + ".json"), "w") as handle:
            json.dump(result, handle, separators=(",", ":"))
        for test in result["tests"]:
            if test not in meta:
                tests.append(test)
            meta[test] = result["meta"][test]
        for branch, head in heads.items():
            branches.setdefault(branch, {})[partition] = head["sha"]
            entry = info.setdefault(branch, {"commits": 0, "partitions": [], "last_run": ""})
            entry["commits"] = max(entry["commits"], head["commits"])
            entry["partitions"].append(partition)
            if head["last_run"] >= entry["last_run"]:
                entry.update(last_run=head["last_run"], sha=head["sha"], subject=head["subject"],
                             author=head["author"], merge_base_main=head["merge_base_main"])
    index = {
        "generated": now.isoformat(timespec="seconds"),
        "repo_url": repo_url,
        "partitions": known,
        "tests": [dict(id=t, **meta[t]) for t in order_tests(tests)],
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
                kind = "regression" if series["f"][idx] < 0 else "improvement"
                flagged.append((test, "n/a (baseline ok)" if "n/a" == status else kind,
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
    parser.add_argument("--order", default="arl adl rpl cwf emr gnrap zen5 gb300",
                        help="preferred partition order")
    parser.add_argument("--report", metavar="SHA", help="print a markdown report for SHA")
    parser.add_argument("--dashboard", default="", help="dashboard URL for the report")
    parser.add_argument("--branch-days", type=int, default=int(os.environ.get("PERF_BRANCH_DAYS", "90")),
                        help="show branches with a run in the last N days (0: all)")
    parser.add_argument("--hide", default=os.environ.get("PERF_HIDE", "arlh"),
                        help="partitions not shown (data/raw keeps them)")
    parser.add_argument("--git", default=os.environ.get("PERF_GIT_DIR"),
                        help="clone of the measured repository (all branches) to add the ancestry of older records")
    args = parser.parse_args()

    if args.ingest:
        ingest(args.ingest, args.data)
    if args.report:
        text, _ = report(args.data, args.report, args.dashboard)
        print(text)
        return 0
    index = aggregate(args.data, args.repo_url, args.order.split(), args.branch_days, args.hide.split(), args.git)
    print("aggregate: %d partitions, %d tests, %d branches" % (
        len(index["partitions"]), len(index["tests"]), len(index["branches"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
