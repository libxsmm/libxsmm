#!/usr/bin/env python3
###############################################################################
# Copyright (c) Intel Corporation - All rights reserved.                      #
# This file is part of the LIBXSMM library.                                   #
#                                                                             #
# For information on the license, see the LICENSE file.                       #
# Further information: https://github.com/libxsmm/libxsmm/                    #
# SPDX-License-Identifier: BSD-3-Clause                                       #
###############################################################################
"""Run the performance-regression suite (scripts/tool_perf.txt) and write a JSON record.

GEMM cases run in-process (samples/xgemm/gemm_kernel perf, one process per worker core, each core with an L2 cache of its own);
process-based cases (sample binaries) run on one more core at the same time."""
import argparse
import datetime
import json
import math
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
# tree to measure (PERF_ROOT), e.g., a release tag measured with the tools of a newer checkout
ROOT = os.path.abspath(os.environ.get("PERF_ROOT") or os.path.dirname(HERE))
NUM = r"([0-9]+(?:\.[0-9]*)?(?:[eE][+-]?[0-9]+)?)"
# a successful reference fallback exits with 254 (failed validation stays FAIL)
NA_PATTERNS = ("JIT failed", "could not create a kernel")
UNITS = [["GFLOP/s", "higher"], ["us/call", "lower"], ["cycles", "lower"]]
STATUS_CODE = {"ok": "o", "n/a": "n", "FAIL": "F"}
BR_NAMES = {"s": "strd", "a": "addr", "o": "offs"}

# tool: (binary, metric regex, unit index, metric is total time over REPS)
TOOLS = {
    "gemm": ("samples/xgemm/gemm_kernel", NUM + r" GFLOPS for libxsmm", 0, False),
    "gemm_fused": ("samples/xgemm/gemm_kernel_fused", NUM + r" GFLOPS for libxsmm", 0, False),
    "spmm": ("samples/xgemm_sparse/spmm_kernel", NUM + r" GFLOPS for libxsmm", 0, False),
    "reduce": ("samples/eltwise/eltwise_unary_reduce", r"Optimized time = " + NUM, 1, True),
    "gather": ("samples/eltwise/eltwise_unary_gather_scatter", r"Optimized time = " + NUM, 1, True),
    "layernorm": ("samples/equation/equation_layernorm", r"TPP layernorm time FWD = " + NUM, 1, True),
    "softmax": ("samples/equation/equation_softmax", r"TPP softmax time FWD = " + NUM, 1, True),
    "dispatch": ("samples/utilities/dispatch/dispatch", r"dispatch \(ro/cached\):.*?([0-9]+) cycles\)", 2, False),
}


def run_cmd(cmd, env=None, timeout=None):
    try:
        # own process group: a timeout also stops children
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                env=env, universal_newlines=True, start_new_session=True)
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


def parse_list(text):
    cpus = set()
    for item in text.strip().split(","):
        if "-" in item:
            lo, hi = item.split("-")
            cpus.update(range(int(lo), int(hi) + 1))
        elif item:
            cpus.add(int(item))
    return cpus


def read(path):
    try:
        with open(path) as handle:
            return handle.read().strip()
    except OSError:
        return None


def l2_key(cpu):
    """CPUs sharing an L2 cache (SMT siblings, E-core modules) have the same key."""
    base = "/sys/devices/system/cpu/cpu%d/cache" % cpu
    for index in range(8):
        if "2" == read("%s/index%d/level" % (base, index)):
            shared = read("%s/index%d/shared_cpu_list" % (base, index))
            if shared:
                return min(parse_list(shared))
    return cpu


def select_cpus(count):
    """Up to count CPUs, each with an L2 cache of its own, not sharing it with CPU 0; P-cores on hybrid parts."""
    if os.environ.get("PERF_CPUS"):
        return [int(x) for x in re.split(r"[ ,]+", os.environ["PERF_CPUS"].strip())][:count]
    allowed = sorted(os.sched_getaffinity(0))
    pcores = parse_list(read("/sys/devices/cpu_core/cpus") or "") & set(allowed)
    candidates = sorted(pcores) if pcores else allowed
    groups = {}
    for cpu in candidates:
        groups.setdefault(l2_key(cpu), []).append(cpu)
    firsts = [cpus[0] for _, cpus in sorted(groups.items(), key=lambda kv: kv[1][0])]
    zero = l2_key(0)
    usable = [c for c in firsts if l2_key(c) != zero] or firsts
    return usable[:count]


def parse_manifest(path, id_filter):
    """Returns (gemm cases as (id, line of gemm_kernel perf), process-based cases)."""
    combos, shapes, gemm, cases, seen = {}, {}, [], [], set()
    with open(path) as manifest:
        for number, line in enumerate(manifest, 1):
            tokens = line.split("#", 1)[0].split()
            if not tokens:
                continue
            kind, args = tokens[0], tokens[1:]
            where = "%s:%d" % (path, number)
            if "combo" == kind and 6 == len(args):
                combos[args[0]] = args[1:]
            elif "shapes" == kind and 2 <= len(args):
                # repeated names extend the set
                shapes.setdefault(args[0], []).extend(expand_shapes(args[1:], where))
            elif "gemm" == kind and 3 == len(args):
                for combo in args[0].split(","):
                    if combo not in combos:
                        raise ValueError("%s: unknown combo %s" % (where, combo))
                    for variant in args[1].split(","):
                        for name in args[2].split(","):
                            if name not in shapes:
                                raise ValueError("%s: unknown shapes %s" % (where, name))
                            for shape in shapes[name]:
                                case = gemm_case(combo, combos[combo], variant, shape, where)
                                if case and case[0] not in seen:
                                    seen.add(case[0])
                                    gemm.append(case)
            elif "case" == kind and 2 <= len(args):
                if args[1] not in TOOLS:
                    raise ValueError("%s: unknown tool %s" % (where, args[1]))
                if args[0] in seen:
                    raise ValueError("%s: duplicate case %s" % (where, args[0]))
                seen.add(args[0])
                cases.append(Case(args[0], args[1], args[2:]))
            else:
                raise ValueError("%s: cannot parse '%s'" % (where, line.strip()))
    if id_filter:
        regex = re.compile(id_filter)
        gemm = [c for c in gemm if regex.search(c[0])]
        cases = [c for c in cases if regex.search(c.id)]
    return gemm, cases


def expand_shapes(specs, where):
    if all("=" in s for s in specs):
        dims = dict(s.split("=", 1) for s in specs)
        if sorted(dims) != ["K", "M", "N"]:
            raise ValueError("%s: grid needs M=, N=, and K=" % where)
        lists = [[int(x) for x in dims[d].split(",")] for d in "MNK"]
        return [(m, n, k, None) for m in lists[0] for n in lists[1] for k in lists[2]]
    shapes = []
    for spec in specs:
        found = re.match(r"^([0-9]+)x([0-9]+)x([0-9]+)(?:@([0-9]+),([0-9]+),([0-9]+))?$", spec)
        if not found:
            raise ValueError("%s: invalid shape %s" % (where, spec))
        values = [int(x) if x else None for x in found.groups()]
        shapes.append(tuple(values[:3]) + ((tuple(values[3:]) if values[3] else None),))
    return shapes


def gemm_case(name, combo, variant, shape, where):
    found = re.match(r"^([nt])([nt])/b([01])(?:/([sao])([0-9]+))?$", variant)
    if not found:
        raise ValueError("%s: invalid variant %s" % (where, variant))
    ta, tb, beta, br, count = found.groups()
    count = int(count) if br else 1
    m, n, k, lds = shape
    # F16 compute: partial sums must stay exact (integers up to 2048)
    if "F16" == combo[2] and k * count >= 2048:
        return None
    ident = "%s/%s/%dx%dx%d" % (name, variant, m, n, k) + ("@%d,%d,%d" % lds if lds else "")
    line = "%s %s %d %d %d %d %d %s %s %s %d" % (ident, " ".join(combo[:4]), m, n, k, "t" == ta, "t" == tb,
                                                combo[4], beta, BR_NAMES.get(br, "none"), count)
    return ident, line + (" %d %d %d" % lds if lds else "")


class Case:
    def __init__(self, ident, tool, args):
        self.id, self.tool, self.args = ident, tool, args
        self.reps = None

    def initial_reps(self, flop_budget):
        if self.tool in ("gemm", "gemm_fused", "spmm"):
            m, n, k = (int(x) for x in self.args[4:7])
            br = int(self.args[21]) if "spmm" != self.tool and self.args[20] in (
                "addrbr", "offsbr", "strdbr") else 1
            return max(1, int(flop_budget / (2.0 * m * n * k * br)))
        return 100

    def command(self, reps, cpu=None):
        binary = os.path.join(ROOT, TOOLS[self.tool][0])
        pin = ["taskset", "-c", str(cpu)] if cpu is not None and shutil.which("taskset") else []
        return pin + [binary] + [str(reps) if "REPS" == a else a for a in self.args]


def run_case(case, reps, env, cpu, timeout):
    """Returns (status, metric, runtime_s, jit_us)."""
    code, out, err = run_cmd(case.command(reps, cpu), env, timeout)
    text = out + err
    # 254: the sample fell back to a reference kernel and passed validation
    if 254 == code or any(p in text for p in NA_PATTERNS):
        return "n/a", None, None, None
    match = re.search(TOOLS[case.tool][1], text)
    if 0 != code or not match:
        return "FAIL", None, None, None
    value = float(match.group(1))
    if TOOLS[case.tool][3]:
        runtime, value = value, 1e6 * value / reps
    else:
        found = re.search(NUM + r"s for libxsmm", text)
        runtime = float(found.group(1)) if found else None
    found = re.search(NUM + r"s for creating jit", text)
    return "ok", value, runtime, 1e6 * float(found.group(1)) if found else None


def run_processes(cases, env, cpu, args, results):
    """Process-based cases: calibrate REPS to args.target seconds, best of args.rounds runs."""
    better = {}
    for case in cases:
        status, reps = "ok", 0
        if "dispatch" != case.tool:
            reps = case.initial_reps(args.flop_budget)
            for attempt in range(4):
                start = time.monotonic()
                status, _, runtime, _ = run_case(case, reps, env, cpu, args.timeout)
                wall = time.monotonic() - start
                if "ok" != status or not runtime or runtime >= 0.1 * args.target or 3 == attempt:
                    break
                reps *= 10
            if "ok" == status:
                scale = min(args.target / runtime if runtime else 1.0, args.max_wall / wall if wall > 0 else 1.0)
                reps = max(1, int(math.ceil(reps * scale)))
        best = jit = None
        for _ in range(args.rounds if "ok" == status else 0):
            status, value, _, jit_us = run_case(case, reps, env, cpu, args.timeout)
            if "ok" != status:
                break
            higher = "higher" == UNITS[TOOLS[case.tool][2]][1]
            if best is None or (value > best if higher else value < best):
                best = value
            jit = jit_us if jit_us is not None else jit
        results[case.id] = (status if "ok" != status or best is not None else "FAIL", best, jit)
        better[case.id] = TOOLS[case.tool][2]
    return better


def run_worker(binary, cpu, lines, env, timeout, results, log):
    """gemm_kernel perf on one core; a crash or hang fails the current case and restarts with the next one."""
    pending = list(lines)
    while pending:
        cmd = ([] if not shutil.which("taskset") else ["taskset", "-c", str(cpu)]) + [binary, "perf"]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, env=env,
                                universal_newlines=True, start_new_session=True)

        def feed(proc=proc, pending=pending):
            try:
                proc.stdin.write("".join(line + "\n" for _, line in pending))
                proc.stdin.close()
            except (BrokenPipeError, OSError):
                pass

        def kill(proc=proc):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

        writer = threading.Thread(target=feed, daemon=True)
        writer.start()
        done = 0
        watchdog = threading.Timer(timeout, kill)
        watchdog.start()
        for text in proc.stdout:
            watchdog.cancel()
            fields = text.split()
            if 4 == len(fields) and done < len(pending) and fields[0] == pending[done][0]:
                status = fields[1] if fields[1] in STATUS_CODE else "FAIL"
                results[fields[0]] = (status, float(fields[2]) if "ok" == status else None,
                                      float(fields[3]) if "ok" == status else None)
                done += 1
            watchdog = threading.Timer(timeout, kill)
            watchdog.start()
        watchdog.cancel()
        proc.wait()
        writer.join()
        if done < len(pending):
            ident = pending[done][0]
            results[ident] = ("FAIL", None, None)
            print("perf: %s crashed or timed out (exit %s) on CPU %d" % (ident, proc.returncode, cpu), file=log)
            log.flush()
            done += 1
        pending = pending[done:]


def count(*args):
    value = git("rev-list", "--count", "--first-parent", *args)
    return int(value) if value else None


def metadata(partition):
    meta = {"schema": 3}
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
        "label": os.environ.get("PERF_LABEL") or None,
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
    found = re.search(r"microcode\s*:\s*(\S+)", read("/proc/cpuinfo") or "")
    meta["microcode"] = found.group(1) if found else None
    code, out, _ = run_cmd([os.environ.get("CC", "cc"), "--version"])
    meta["compiler"] = out.split("\n")[0].strip() if 0 == code else None
    return meta


def probe(binary, env):
    """LIBXSMM reports the detected target and version on exit (verbose mode)."""
    info = {}
    code, out, err = run_cmd([binary, "perf"], dict(env, LIBXSMM_VERBOSE="1"), 60)
    for key in ("TARGET", "VERSION"):
        found = re.search(r"LIBXSMM_%s:\s*(\S+)" % key, out + err)
        info["libxsmm_" + key.lower()] = found.group(1) if found else None
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--cases", default=os.path.join(HERE, "tool_perf.txt"))
    parser.add_argument("-f", "--filter", default=os.environ.get("PERF_FILTER", ""),
                        help="regex to select case IDs")
    parser.add_argument("-w", "--workers", type=int, default=int(os.environ.get("PERF_WORKERS", "8")),
                        help="cores running GEMM cases (one more runs the process-based cases)")
    parser.add_argument("-r", "--rounds", type=int, default=int(os.environ.get("PERF_ROUNDS", "3")))
    parser.add_argument("--passes", type=int, default=int(os.environ.get("PERF_PASSES", "2")),
                        help="passes over the GEMM cases (fresh processes, alternating order); best value counts")
    parser.add_argument("--target-us", type=float, default=float(os.environ.get("PERF_TARGET_US", "1000")),
                        help="microseconds per timed sample of a GEMM case")
    parser.add_argument("-t", "--target", type=float, default=float(os.environ.get("PERF_TARGET", "0.05")),
                        help="seconds per timed sample of a process-based case")
    parser.add_argument("--flop-budget", type=float, default=2e8, help="FLOPs of the first calibration run")
    parser.add_argument("--timeout", type=float, default=float(os.environ.get("PERF_TIMEOUT", "120")),
                        help="seconds per case")
    parser.add_argument("--max-wall", type=float, default=float(os.environ.get("PERF_MAX_WALL", "5")),
                        help="seconds per invocation (bounds REPS of samples with slow reference code)")
    parser.add_argument("-b", "--binary", default=os.environ.get("PERF_GEMM")
                        or os.path.join(ROOT, "samples", "xgemm", "gemm_kernel"), help="gemm_kernel with perf mode")
    parser.add_argument("-p", "--partition", default=os.environ.get("PERF_PARTITION")
                        or os.environ.get("SLURM_JOB_PARTITION"))
    parser.add_argument("-o", "--output", default=os.environ.get("PERF_OUTPUT"))
    args = parser.parse_args()

    gemm, cases = parse_manifest(args.cases, args.filter)
    env = dict(os.environ, LIBXSMM_VERBOSE="0", OMP_NUM_THREADS="1",
               PERF_TARGET_US=str(args.target_us), PERF_ROUNDS=str(args.rounds))
    # an empty LIBXSMM_TARGET is not the same as an unset one
    if not env.get("LIBXSMM_TARGET"):
        env.pop("LIBXSMM_TARGET", None)
    # no reference fallback in perf mode: a case without JIT kernel is n/a right away
    gemm_env = dict(env, LIBXSMM_DISABLE_GEMM_REFERENCE_FALLBACK="1")
    cpus = select_cpus(max(1, args.workers) + (1 if cases else 0))
    # fewer cores than requested: the process-based cases share the last one
    proc_cpu = cpus[-1] if cases else None
    gemm_cpus = cpus[:-1] if cases and 1 < len(cpus) else cpus
    partition = args.partition or socket.gethostname().split(".")[0]
    meta = metadata(partition)
    meta.update(probe(args.binary, env))
    meta.update({"workers": gemm_cpus, "process_cpu": proc_cpu,
                 "settings": {"rounds": args.rounds, "passes": args.passes, "target_us": args.target_us,
                              "target_s": args.target}})
    print("perf: %d GEMM cases on CPUs %s, %d process-based cases on CPU %s, partition %s, target %s"
          % (len(gemm), ",".join(map(str, gemm_cpus)), len(cases), proc_cpu, partition, meta["libxsmm_target"]))
    sys.stdout.flush()
    # this process (reading results) stays off the measuring cores: on the core of CPU 0
    zero = [c for c in os.sched_getaffinity(0) if l2_key(c) == l2_key(0)]
    if zero and shutil.which("taskset") and not set(zero) & set(cpus):
        os.sched_setaffinity(0, zero)

    start = time.monotonic()
    results, units = {}, {}
    buckets = [[] for _ in gemm_cpus]
    for case in gemm:
        # stable assignment: a case keeps its core when the suite changes
        buckets[zlib.crc32(case[0].encode()) % len(gemm_cpus)].append(case)
    log = tempfile.TemporaryFile(mode="w+")
    procs = threading.Thread(target=lambda: units.update(run_processes(cases, env, proc_cpu, args, results)))
    if cases:
        procs.start()
    passes = [{} for _ in range(max(1, args.passes))]
    for number, found in enumerate(passes):
        threads = [threading.Thread(target=run_worker, args=(args.binary, cpu, bucket[::-1] if number % 2 else bucket,
                                                              gemm_env, args.timeout, found, log))
                   for cpu, bucket in zip(gemm_cpus, buckets)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    if cases:
        procs.join()
    for ident, _ in gemm:
        runs = [found[ident] for found in passes if ident in found]
        status = [r[0] for r in runs]
        # a wrong result in any pass fails the case
        st = "FAIL" if not runs or "FAIL" in status else ("ok" if "ok" in status else "n/a")
        oks = [r for r in runs if "ok" == r[0]]
        results[ident] = (st, max(r[1] for r in oks) if "ok" == st else None,
                          min(r[2] for r in oks) if "ok" == st else None)
    meta["elapsed"] = round(time.monotonic() - start, 1)

    ids = [c[0] for c in gemm] + [c.id for c in cases]
    values, jits, status = [], [], []
    for ident in ids:
        st, value, jit = results.get(ident, ("FAIL", None, None))
        status.append(STATUS_CODE.get(st, "F"))
        values.append(float("%.4g" % value) if value else None)
        # JIT time is noisy: two digits keep the published records small
        jits.append(float("%.2g" % jit) if jit else None)
    meta["units"] = UNITS
    meta["cases"] = {"id": ids, "unit": [0] * len(gemm) + [units.get(c.id, 0) for c in cases],
                     "v": values, "jit": jits, "st": "".join(status)}

    # per-group summary (group: case ID without its last component, or prefix before "-")
    groups = {}
    for ident, st, value in zip(ids, status, values):
        key = ident.rsplit("/", 1)[0] if "/" in ident else ident.split("-")[0]
        entry = groups.setdefault(key, {"o": 0, "n": 0, "F": 0, "log": 0.0})
        entry[st] += 1
        entry["log"] += math.log(value) if "o" == st and value else 0.0
    for key, entry in groups.items():
        mean = math.exp(entry["log"] / entry["o"]) if entry["o"] else 0
        print("%-24s ok %5d  n/a %5d  FAIL %3d  geomean %10.3f" % (key, entry["o"], entry["n"], entry["F"], mean))
    log.seek(0)
    messages = log.read().strip()
    if messages:
        print("perf: messages\n" + "\n".join(messages.split("\n")[:200]))
    for ident, st in zip(ids, status):
        if "F" == st:
            print("FAIL %s" % ident)

    output = args.output or "perf-%s-%s.json" % (partition, (meta["sha"] or "unknown")[:12])
    with open(output, "w") as record:
        json.dump(meta, record, separators=(",", ":"))
    counts = {s: status.count(c) for s, c in STATUS_CODE.items()}
    print("perf: wrote %s in %.0f s (%s)" % (output, meta["elapsed"], ", ".join("%s=%d" % kv for kv in sorted(counts.items()))))
    if "0" != os.environ.get("PERF_STRICT", "0") and counts.get("FAIL"):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
