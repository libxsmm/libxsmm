#!/usr/bin/env python3
###############################################################################
# Copyright (c) Intel Corporation - All rights reserved.                      #
# This file is part of the LIBXSMM library.                                   #
#                                                                             #
# For information on the license, see the LICENSE file.                       #
# Further information: https://github.com/libxsmm/libxsmm/                    #
# SPDX-License-Identifier: BSD-3-Clause                                       #
###############################################################################
"""Per-tile cost of AArch64 register tiles from tile_sweep_a64.sh output (lines "units n M N K gflops ok").

  fit_a64.py <tiles.txt> <GHz> [count]

Every shape is M x (NB * n) x K with a single M block and NB N blocks, strided batch-reduce of <count> (default 16)
batches. Per tile and batch the time is fitted as cycles(K) = a + b * K over the measured K: b is the cost of a K step
(compare with the planner's t_k), a the per-tile/per-batch overhead (C load/store, loop, pointer setup).
"""
import sys


def main():
    if len(sys.argv) < 3:
        sys.stderr.write(__doc__)
        sys.exit(1)
    ghz = float(sys.argv[2])
    count = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    data = {}
    for line in open(sys.argv[1]):
        x = line.split()
        if len(x) != 7 or "1" != x[6]:
            continue
        mu, n, m, nn, k, gf = int(x[0]), int(x[1]), int(x[2]), int(x[3]), int(x[4]), float(x[5])
        if gf <= 0:
            continue
        tiles = nn // n
        cyc = 2.0 * m * nn * k * count / gf * ghz / (tiles * count)  # cycles per tile and batch
        data.setdefault((mu, n), []).append((k, cyc, gf))
    print("units  n  accs   a(cyc)  b(cyc/k)  acc/cyc   GF@K...")
    for (mu, n) in sorted(data):
        pts = sorted(data[(mu, n)])
        if len(pts) < 2:
            continue
        ks = [p[0] for p in pts]
        cs = [p[1] for p in pts]
        mk = sum(ks) / len(ks)
        mc = sum(cs) / len(cs)
        sxx = sum((k - mk) ** 2 for k in ks)
        b = sum((k - mk) * (c - mc) for k, c in zip(ks, cs)) / sxx if sxx > 0 else 0.0
        a = mc - b * mk
        print("%5d %2d %5d %8.1f %9.2f %8.2f   %s" % (mu, n, mu * n, a, b, (mu * n / b) if b > 0 else 0.0,
                                                   " ".join("%d:%.1f" % (p[0], p[2]) for p in pts)))


if __name__ == "__main__":
    main()
