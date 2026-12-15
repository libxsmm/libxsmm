#!/usr/bin/env python3
###############################################################################
# Copyright (c) Intel Corporation - All rights reserved.                      #
# This file is part of the LIBXSMM library.                                   #
#                                                                             #
# For information on the license, see the LICENSE file.                       #
# Further information: https://github.com/libxsmm/libxsmm/                    #
# SPDX-License-Identifier: BSD-3-Clause                                       #
###############################################################################
"""Run the single-core performance-regression suite and write a JSON record."""
import argparse
import datetime
import json
import math
import os
import platform
import random
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NUM = r"([0-9]+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?)"
# a successful reference fallback exits with 254 (failed validation stays FAIL)
NA_PATTERNS = ("JIT failed", "could not create a kernel")

# tool: (binary, metric regex, unit, better, metric is total time over REPS)
TOOLS = {
    "gemm": ("samples/xgemm/gemm_kernel", NUM + r" GFLOPS for libxsmm",
             "GFLOP/s", "higher", False),
    "gemm_fused": ("samples/xgemm/gemm_kernel_fused", NUM + r" GFLOPS for libxsmm",
                   "GFLOP/s", "higher", False),
    "spmm": ("samples/xgemm_sparse/spmm_kernel", NUM + r" GFLOPS for libxsmm",
             "GFLOP/s", "higher", False),
    "reduce": ("samples/eltwise/eltwise_unary_reduce", r"Optimized time = " + NUM,
               "us/call", "lower", True),
    "gather": ("samples/eltwise/eltwise_unary_gather_scatter", r"Optimized time = " + NUM,
               "us/call", "lower", True),
    "layernorm": ("samples/equation/equation_layernorm", r"TPP layernorm time FWD = " + NUM,
                  "us/call", "lower", True),
    "softmax": ("samples/equation/equation_softmax", r"TPP softmax time FWD = " + NUM,
                "us/call", "lower", True),
    "dispatch": ("samples/utilities/dispatch/dispatch",
                 r"dispatch \(ro/cached\):.*?([0-9]+) cycles\)", "cycles", "lower", False),
}


def run_cmd(cmd, env=None, timeout=None):
    try:
        # own process group: a timeout must also stop the benchmark below "perf stat"
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
                                universal_newlines=True, start_new_session=True)
    except OSError as err:
        return -1, "", str(err)
    try:
        out, err = proc.communicate(timeout=timeout)
        return proc.returncode, out, err
    except BaseException as exc:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.communicate()
        if isinstance(exc, subprocess.TimeoutExpired):
            return -1, "", str(exc)
        raise


def git(*args):
    code, out, _ = run_cmd(["git", "-C", ROOT] + list(args))
    return out.strip() if 0 == code else None


def parse_cpulist(text):
    cpus = set()
    for item in text.strip().split(","):
        if "-" in item:
            lo, hi = item.split("-")
            cpus.update(range(int(lo), int(hi) + 1))
        elif item:
            cpus.add(int(item))
    return cpus


def select_cpu():
    """Pin to one core: PERF_CPU, else the 2nd P-core (hybrid) or 2nd allowed CPU."""
    allowed = sorted(os.sched_getaffinity(0))
    if os.environ.get("PERF_CPU"):
        return int(os.environ["PERF_CPU"])
    candidates = allowed
    try:
        with open("/sys/devices/cpu_core/cpus") as pcores:
            hybrid = sorted(parse_cpulist(pcores.read()) & set(allowed))
            if hybrid:
                candidates = hybrid
    except OSError:
        pass
    return candidates[1] if 1 < len(candidates) else candidates[0]


def perf_stat_available():
    if not shutil.which("perf") or "0" == os.environ.get("PERF_STAT", "1"):
        return False
    with tempfile.NamedTemporaryFile(mode="r", suffix=".csv") as tmp:
        code, _, _ = run_cmd(["perf", "stat", "-x,", "-e", "cycles:u,task-clock",
                              "-o", tmp.name, "--", "true"])
        return 0 == code and read_ghz(tmp.name) is not None


def read_ghz(path):
    cycles = seconds = None
    with open(path) as csv:
        for line in csv:
            fields = line.split(",")
            if 3 > len(fields):
                continue
            try:
                value = float(fields[0])
            except ValueError:
                continue
            if fields[2].startswith("cycles"):
                cycles = value
            elif fields[2].startswith("task-clock"):
                # perf versions report msec or (unit-less) nsec
                seconds = value * (1e-3 if "msec" == fields[1] else 1e-9)
    return cycles / (seconds * 1e9) if cycles and seconds else None


class Case:
    def __init__(self, line):
        tokens = line.split()
        self.id, self.tool, self.args = tokens[0], tokens[1], tokens[2:]
        self.reps = None
        self.status = "pending" if "pending" == self.tool else None
        self.samples, self.jit, self.ghz = [], [], []
        if self.tool not in TOOLS and "pending" != self.tool:
            raise ValueError("unknown tool '%s' in case %s" % (self.tool, self.id))

    def initial_reps(self, flop_budget):
        if self.tool in ("gemm", "gemm_fused", "spmm"):
            m, n, k = (int(x) for x in self.args[4:7])
            br = int(self.args[21]) if "spmm" != self.tool and self.args[20] in (
                "addrbr", "offsbr", "strdbr") else 1
            return max(1, int(flop_budget / (2.0 * m * n * k * br)))
        return 100

    def command(self, reps):
        binary = os.path.join(ROOT, TOOLS[self.tool][0])
        return [binary] + [str(reps) if "REPS" == a else a for a in self.args]


def run_case(case, reps, env, perf, timeout):
    """Return (status, metric, runtime_s, jit_ms, ghz)."""
    cmd = case.command(reps)
    csv = None
    if perf:
        handle, csv = tempfile.mkstemp(suffix=".csv")
        os.close(handle)
        cmd = ["perf", "stat", "-x,", "-e", "cycles:u,task-clock", "-o", csv, "--"] + cmd
    code, out, err = run_cmd(cmd, env, timeout)
    ghz = None
    if csv:
        if 0 == code:
            ghz = read_ghz(csv)
        os.remove(csv)
    text = out + err
    # 254: the sample fell back to a reference kernel and passed validation
    if 254 == code or any(p in text for p in NA_PATTERNS):
        return "n/a", None, None, None, None
    match = re.search(TOOLS[case.tool][1], text)
    if 0 != code or not match:
        return "FAIL", None, None, None, None
    value = float(match.group(1))
    runtime = None
    if TOOLS[case.tool][4]:
        runtime = value
        value = 1e6 * value / reps
    else:
        found = re.search(NUM + r"s for libxsmm", text)
        runtime = float(found.group(1)) if found else None
    found = re.search(NUM + r"s for creating jit", text)
    jit = 1e3 * float(found.group(1)) if found else None
    return "ok", value, runtime, jit, ghz


def calibrate(case, env, perf, args):
    if "dispatch" == case.tool:
        case.reps = 0
        return run_case(case, 0, env, perf, args.timeout)[0]
    reps = case.initial_reps(args.flop_budget)
    for attempt in range(4):
        start = time.monotonic()
        status, _, runtime, _, _ = run_case(case, reps, env, perf, args.timeout)
        wall = time.monotonic() - start
        if "ok" != status:
            return status
        if not runtime or runtime >= 0.1 * args.target or wall >= 0.1 * args.max_wall or 3 == attempt:
            break
        reps *= 10
    scale = args.target / runtime if runtime else 1.0
    # some samples also run their reference code REPS times: bound the process time
    if wall > 0:
        scale = min(scale, args.max_wall / wall)
    case.reps = max(1, int(math.ceil(reps * scale)))
    return "ok"


def count(*args):
    value = git("rev-list", "--count", "--first-parent", *args)
    return int(value) if value else None


def metadata(partition, env):
    meta = {"schema": 2, "suite": 1}
    sha = git("rev-parse", "HEAD")
    log = git("log", "-1", "--format=%P%n%cI%n%an%n%s")
    lines = log.split("\n", 3) if log else ["", "", "", ""]
    upstream = os.environ.get("PERF_MAIN_REF", "origin/main")
    merge_base = git("merge-base", "HEAD", upstream)
    # position of the merge base in main's first-parent history (orders runs by ancestry)
    main_depth = count(upstream)
    after = count(upstream, "^" + merge_base) if merge_base else None
    ci_url = None
    if os.environ.get("GITHUB_RUN_ID"):
        ci_url = "%s/%s/actions/runs/%s" % (os.environ.get("GITHUB_SERVER_URL", "https://github.com"),
                                         os.environ.get("GITHUB_REPOSITORY", "libxsmm/libxsmm"),
                                         os.environ["GITHUB_RUN_ID"])
    meta.update({
        "sha": sha,
        "branch": os.environ.get("PERF_BRANCH") or os.environ.get("GITHUB_REF_NAME")
        or git("rev-parse", "--abbrev-ref", "HEAD"),
        "parents": lines[0].split(),
        "merge_base_main": merge_base,
        "depth": count("HEAD"),
        "merge_base_depth": main_depth - after if main_depth is not None and after is not None else None,
        "commit_time": lines[1],
        "author": lines[2],
        "subject": lines[3] if 3 < len(lines) else "",
        "run_time": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "ci_url": ci_url,
        "partition": partition,
        "node": socket.gethostname().split(".")[0],
        "kernel": platform.release(),
        "machine": platform.machine(),
    })
    code, out, _ = run_cmd(["lscpu"])
    found = re.search(r"Model name:\s*(.+)", out) if 0 == code else None
    meta["cpu"] = found.group(1).strip() if found else None
    try:
        with open("/proc/cpuinfo") as cpuinfo:
            found = re.search(r"microcode\s*:\s*(\S+)", cpuinfo.read())
            meta["microcode"] = found.group(1) if found else None
    except OSError:
        meta["microcode"] = None
    code, out, _ = run_cmd([os.environ.get("CC", "cc"), "--version"])
    meta["compiler"] = out.split("\n")[0].strip() if 0 == code else None
    # LIBXSMM reports the detected target and version on exit (verbose mode)
    probe = Case("probe gemm F32 F32 F32 F32 8 8 8 8 8 8 1 1 0 0 0 0 0 0 0 nopf nobr 1 0 1 0")
    venv = dict(env, LIBXSMM_VERBOSE="1")
    _, out, err = run_cmd(probe.command(1), venv, 60)
    for key in ("TARGET", "VERSION"):
        found = re.search(r"LIBXSMM_%s:\s*(\S+)" % key, out + err)
        meta["libxsmm_" + key.lower()] = found.group(1) if found else None
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--cases", default=os.path.join(ROOT, "scripts", "tool_perf.txt"))
    parser.add_argument("-f", "--filter", default=os.environ.get("PERF_FILTER", ""),
                        help="regex to select case IDs")
    parser.add_argument("-r", "--rounds", type=int, default=int(os.environ.get("PERF_ROUNDS", "5")))
    parser.add_argument("-t", "--target", type=float, default=float(os.environ.get("PERF_TARGET", "0.2")),
                        help="seconds per timed sample")
    parser.add_argument("--flop-budget", type=float, default=2e8, help="FLOPs of the first calibration run")
    parser.add_argument("--timeout", type=float, default=float(os.environ.get("PERF_TIMEOUT", "300")))
    parser.add_argument("--max-wall", type=float, default=float(os.environ.get("PERF_MAX_WALL", "10")),
                        help="seconds per invocation (bounds REPS of samples with slow reference code)")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("-p", "--partition", default=os.environ.get("PERF_PARTITION")
                        or os.environ.get("SLURM_JOB_PARTITION"))
    parser.add_argument("-o", "--output", default=os.environ.get("PERF_OUTPUT"))
    args = parser.parse_args()

    cases = []
    with open(args.cases) as manifest:
        for line in manifest:
            line = line.split("#", 1)[0].strip()
            if line:
                case = Case(line)
                if not args.filter or re.search(args.filter, case.id):
                    cases.append(case)
    if len(set(c.id for c in cases)) != len(cases):
        sys.exit("ERROR: duplicate case IDs in %s" % args.cases)

    cpu = select_cpu()
    os.sched_setaffinity(0, {cpu})
    env = dict(os.environ, LIBXSMM_VERBOSE="0", OMP_NUM_THREADS="1")
    perf = perf_stat_available()
    partition = args.partition or socket.gethostname().split(".")[0]
    meta = metadata(partition, env)
    meta["cpu_id"] = cpu
    print("perf: %d cases, %d rounds, CPU %d, partition %s, target %s, perf-stat %s"
          % (len(cases), args.rounds, cpu, partition, meta["libxsmm_target"], "on" if perf else "off"))
    sys.stdout.flush()

    active = []
    for case in cases:
        if "pending" != case.tool:
            case.status = calibrate(case, env, perf, args)
            if "ok" == case.status:
                active.append(case)
    rng = random.Random(args.seed)
    for _ in range(args.rounds):
        rng.shuffle(active)
        for case in active:
            if "ok" != case.status:
                continue
            status, value, _, jit, ghz = run_case(case, case.reps, env, perf, args.timeout)
            if "ok" != status:
                case.status = status
                continue
            case.samples.append(value)
            if jit is not None:
                case.jit.append(jit)
            if ghz is not None:
                case.ghz.append(ghz)

    results = []
    for case in cases:
        unit, better = (TOOLS[case.tool][2], TOOLS[case.tool][3]) if case.tool in TOOLS else (None, None)
        entry = {"id": case.id, "tool": case.tool, "status": case.status, "unit": unit, "better": better}
        if "ok" == case.status and case.samples:
            median = statistics.median(case.samples)
            entry.update({
                "value": median,
                "min": min(case.samples),
                "max": max(case.samples),
                "mad": statistics.median(abs(x - median) for x in case.samples),
                "samples": case.samples,
                "reps": case.reps,
                "jit_ms": statistics.median(case.jit) if case.jit else None,
                "ghz": statistics.median(case.ghz) if case.ghz else None,
            })
        results.append(entry)
        if "value" in entry:
            spread = 100.0 * entry["mad"] / entry["value"] if entry["value"] else 0.0
            print("%-8s %-8s %12.3f %-8s +-%5.2f%%%s" % (
                case.id, case.status, entry["value"], unit, spread,
                "  %.2f GHz" % entry["ghz"] if entry["ghz"] else ""))
        else:
            print("%-8s %-8s" % (case.id, case.status))
    meta["results"] = results

    output = args.output or "perf-%s-%s.json" % (partition, (meta["sha"] or "unknown")[:12])
    with open(output, "w") as record:
        json.dump(meta, record, indent=1)
    counts = {}
    for entry in results:
        counts[entry["status"]] = counts.get(entry["status"], 0) + 1
    print("perf: wrote %s (%s)" % (output, ", ".join("%s=%d" % kv for kv in sorted(counts.items()))))
    if "0" != os.environ.get("PERF_STRICT", "0") and counts.get("FAIL"):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
