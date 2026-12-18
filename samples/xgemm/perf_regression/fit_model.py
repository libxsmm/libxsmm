#!/usr/bin/env python3
###############################################################################
# Copyright (c) Intel Corporation - All rights reserved.                      #
# This file is part of the LIBXSMM library.                                   #
#                                                                             #
# For information on the license, see the LICENSE file.                       #
# Further information: https://github.com/libxsmm/libxsmm/                    #
# SPDX-License-Identifier: BSD-3-Clause                                       #
###############################################################################
"""Fit the AVX2 tile cost model (libxsmm_generator_gemm_x86_rb_tile_cost) to a tile sweep.
Usage: fit_model.py <tiles_SP.txt> [VL=8]
Input lines: "layout m_vecs n K gflops" (tile_sweep.sh, 4 tiles of n columns per kernel).
Minimizes the squared log error of cost vs. measured time up to a common scale (clock).
Pure python (random-restart coordinate descent); prints fitted parameters and the worst tiles."""
import math
import random
import sys

NAMES = ["fma_ipc", "fma_lat", "ld_ipc", "width", "c_per_acc", "tile_const", "areg_k", "strm_k", "areg_f"]
START = [2.0, 4.0, 2.0, 6.0, 1.5, 12.0, 0.0, 0.0, 1.0]
LO = [0.5, 3.0, 0.5, 2.0, 0.0, 0.0, -2.0, -2.0, 0.8]
HI = [2.0, 6.0, 3.0, 8.0, 8.0, 60.0, 4.0, 4.0, 1.5]
MIN_ACC = int(__import__("os").environ.get("FIT_MIN_ACC", "6"))  # skip latency-bound tiles


def cost(p, layout, mv, n, k):
    fma_ipc, fma_lat, ld_ipc, width, c_per_acc, tile_const, areg_k, strm_k, areg_f = p
    fma = mv * n
    ld = mv + n
    uops = fma + ld + 2.0
    t = max(fma / fma_ipc, ld / ld_ipc, fma_lat, uops / width)
    if layout == 1:
        t += areg_k
        if mv >= 2:
            t *= areg_f
    elif mv == 4:
        t += strm_k
    return k * t + c_per_acc * fma + tile_const


def load(path, vl):
    data = []
    for line in open(path):
        f = line.split()
        if len(f) != 5 or float(f[4]) <= 0:
            continue
        layout, mv, n, k = (int(x) for x in f[:4])
        if mv * n < MIN_ACC:
            continue
        flops = 2.0 * mv * vl * n * k
        data.append((layout, mv, n, k, flops / float(f[4])))
    return data


def err(p, data):
    r = [math.log(cost(p, l, mv, n, k)) - math.log(t) for (l, mv, n, k, t) in data]
    mean = sum(r) / len(r)
    return sum((x - mean) ** 2 for x in r) / len(r), mean


def fit(data):
    best, best_e = list(START), err(START, data)[0]
    rnd = random.Random(1)
    for restart in range(12):
        p = list(best) if restart == 0 else [lo + rnd.random() * (hi - lo) for lo, hi in zip(LO, HI)]
        e = err(p, data)[0]
        step = [(hi - lo) / 4 for lo, hi in zip(LO, HI)]
        while max(s / (hi - lo) for s, lo, hi in zip(step, LO, HI)) > 1e-4:
            improved = False
            for i in range(len(p)):
                for d in (step[i], -step[i]):
                    q = list(p)
                    q[i] = min(HI[i], max(LO[i], q[i] + d))
                    eq = err(q, data)[0]
                    if eq < e:
                        p, e, improved = q, eq, True
            if not improved:
                step = [s / 2 for s in step]
        if e < best_e:
            best, best_e = p, e
    return best, best_e


def main():
    vl = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    data = load(sys.argv[1], vl)
    e0, _ = err(START, data)
    p, e = fit(data)
    _, scale = err(p, data)
    print("rms log error: current %.3f fitted %.3f (%d tiles)" % (math.sqrt(e0), math.sqrt(e), len(data)))
    print("  ".join("%s=%.2f" % (nm, v) for nm, v in zip(NAMES, p)))
    res = sorted(((math.log(cost(p, l, mv, n, k)) - scale - math.log(t), l, mv, n, k) for (l, mv, n, k, t) in data))
    print("worst under/over-estimated (layout mv n K: log ratio):")
    for r in res[:4] + res[-4:]:
        print("  %d %d %2d %3d: %+.2f" % (r[1], r[2], r[3], r[4], r[0]))


if __name__ == "__main__":
    main()
