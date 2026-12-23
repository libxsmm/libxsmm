#!/usr/bin/env python3
###############################################################################
# Copyright (c) Intel Corporation - All rights reserved.                      #
# This file is part of the LIBXSMM library.                                   #
#                                                                             #
# For information on the license, see the LICENSE file.                       #
# Further information: https://github.com/libxsmm/libxsmm/                    #
# SPDX-License-Identifier: BSD-3-Clause                                       #
###############################################################################
"""Reports of br_sweep.sh results (<dir>/<prec>/*.txt, lines "M N K count gf_base gf_new new/base jit_base
jit_new ok_base ok_new"; new/base > 1: new faster).

  report.py summary <dir>               geomean, error and threshold counts, where the slow shapes cluster, worst 30
  report.py compare <dir A> <dir B>     same shapes of two sweeps against the same base (e.g., before/after a fix)
  report.py h2h <dir> <reference dir>   <dir> measured build X (base) against build Y (new) on a list of shapes;
                                        split by the reference sweep's verdict (base vs X) on these shapes
"""
import glob
import math
import os
import sys

PRECS = ("F32", "F64", "BF16", "U8I8", "F16", "F16V")


def load(path, prec):
    """{(m, n, k): (ratio, ok)} of one precision."""
    res = {}
    for name in glob.glob(os.path.join(path, prec, "*.txt")):
        for line in open(name):
            x = line.split()
            if len(x) == 11:
                res[(int(x[0]), int(x[1]), int(x[2]))] = (float(x[6]), "1" == x[9] and "1" == x[10])
    return res


def geomean(values):
    values = list(values)
    return math.exp(sum(math.log(v) for v in values) / len(values)) if values else float("nan")


def counts(values):
    values = list(values)
    return "<0.95: %d, <0.90: %d, <0.80: %d, >1.05: %d" % (
        sum(v < 0.95 for v in values), sum(v < 0.9 for v in values), sum(v < 0.8 for v in values),
        sum(v > 1.05 for v in values))


def bucket_k(k):
    return "K=1" if 1 == k else ("K<=23" if k <= 23 else "K>23")


PRECS = ("F32", "F64", "BF16", "I8")


def summary(path):
    for prec in PRECS:
        res = load(path, prec)
        if not res:
            continue
        bad = sorted(s for s, (r, ok) in res.items() if not ok)
        good = {s: r for s, (r, ok) in res.items() if ok and r > 0}
        print("== %s (new/base > 1: new faster)" % prec)
        print("shapes %d, errors %d, geomean %.4f, %s" % (len(res), len(bad), geomean(good.values()),
                                                        counts(good.values())))
        for s in bad[:10]:
            print("  ERROR %d %d %d" % s)
        slow = [s for s, r in good.items() if r < 0.9]
        if slow:
            for title, key in (("K", lambda s: bucket_k(s[2])), ("N", lambda s: "N<=2" if s[1] <= 2 else "N>2"),
                               ("M", lambda s: s[0])):
                hist = {}
                for s in slow:
                    hist[key(s)] = hist.get(key(s), 0) + 1
                top = sorted(hist.items(), key=lambda kv: -kv[1])[:8]
                print("  <0.9 by %s: %s" % (title, " ".join("%s:%d" % kv for kv in top)))
        print("worst 30 (M N K new/base):")
        for s in sorted(good, key=good.get)[:30]:
            print("  %3d %3d %3d %.4f" % (s + (good[s],)))


def compare(path_a, path_b):
    for prec in PRECS:
        a, b = load(path_a, prec), load(path_b, prec)
        keys = [s for s in a if s in b and a[s][1] and b[s][1]]
        if not keys:
            continue
        ra, rb = [a[s][0] for s in keys], [b[s][0] for s in keys]
        print("== %s: %d common shapes" % (prec, len(keys)))
        print("  A: geomean %.4f, %s" % (geomean(ra), counts(ra)))
        print("  B: geomean %.4f, %s" % (geomean(rb), counts(rb)))
        fast = [s for s in keys if a[s][0] > 1.05]
        if fast:
            print("  faster in A (>1.05): %d, geomean A %.4f B %.4f, in B < 1.0: %d, < 0.95: %d" % (
                len(fast), geomean(a[s][0] for s in fast), geomean(b[s][0] for s in fast),
                sum(b[s][0] < 1.0 for s in fast), sum(b[s][0] < 0.95 for s in fast)))


def h2h(path, ref_path):
    for prec in PRECS:
        h, ref = load(path, prec), load(ref_path, prec)
        if not h:
            continue
        errors = sum(1 for r, ok in h.values() if not ok)
        keys = [s for s in h if h[s][1] and s in ref and ref[s][1]]
        print("== %s: %d shapes measured, %d errors, %d in the reference" % (prec, len(h), errors, len(keys)))
        for title, sel in (("all", lambda r: True), ("reference faster (>1.05)", lambda r: r > 1.05),
                           ("reference slower (<0.95)", lambda r: r < 0.95)):
            v = [h[s][0] for s in keys if sel(ref[s][0])]
            if v:
                print("  %-26s n=%6d new/old geomean %.4f, %s" % (title, len(v), geomean(v), counts(v)))
        if keys:
            before = [ref[s][0] for s in keys]
            after = [ref[s][0] * h[s][0] for s in keys]
            print("  vs reference base: before geomean %.4f (<0.9: %d), after %.4f (<0.9: %d)" % (
                geomean(before), sum(r < 0.9 for r in before), geomean(after), sum(r < 0.9 for r in after)))


def main():
    if len(sys.argv) == 3 and "summary" == sys.argv[1]:
        summary(sys.argv[2])
    elif len(sys.argv) == 4 and "compare" == sys.argv[1]:
        compare(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 4 and "h2h" == sys.argv[1]:
        h2h(sys.argv[2], sys.argv[3])
    else:
        sys.stderr.write(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
