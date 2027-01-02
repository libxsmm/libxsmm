# Performance CI (libxsmm-perf)

Every push on every branch is measured on a fixed node of each Slurm partition
(`.github/workflows/libxsmm-perf.yml`); the results are published to
[libxsmm/libxsmm-perf](https://github.com/libxsmm/libxsmm-perf) and shown at
<https://libxsmm.github.io/libxsmm-perf/>. The job summary of a run lists the
regressions of the measured commit.

## Suite

[scripts/tool_perf.txt](../tool_perf.txt) defines the cases:

* GEMM families (`combo`: datatypes of A, B, compute, C, and whether A is in
  VNNI layout) crossed with variants (transposes, beta, batch-reduce kind and
  count) and shape sets (`shapes`: grids of M, N, K or explicit shapes), e.g.,
  `F32/nn/b1/64x6x64` or `BF16v_BF16/nn/b1/s16/64x64x64` (`@LDA,LDB,LDC` for
  non-minimal leading dimensions). About 12,750 cases: F32/F64 register-blocking
  grid (M, N remainders, K 4..64), squares, large K, transposes, beta=0,
  strided/address/offset batch-reduce; BF16, F16, I8, U8, I16, BF8, and HF8
  families including flat/transposed A and AMX-sized tiles with batch-reduce
  counts 1..64; and every GEMM case of the previous hand-written suite (e.g., the
  register-blocking picks of PR #1139/#1142).
* Process-based cases (`case`): fused epilogues, quantized and MX formats,
  sparse kernels, eltwise/equation TPPs, and dispatch (sample binaries).

GEMM cases run in-process in the perf mode of
[samples/xgemm/gemm_kernel.c](../../samples/xgemm/gemm_kernel.c) (`gemm_kernel perf`,
cases on stdin): JIT (time recorded), a check against the sample's reference
(`ref_matmul`) with small-integer inputs, i.e., exact, then the best of
`PERF_ROUNDS` (3) samples of `PERF_TARGET_US` (1000) microseconds. The
operands live in a page-aligned arena at fixed offsets, and the stack starts at
a fixed offset within its page, so alignment and 4K aliasing do not change from
run to run (ASLR). A case without JIT kernel (the reference fallback is
disabled) is `n/a`, a wrong result is `FAIL`.
[scripts/tool_perf.py](../tool_perf.py) distributes the cases over up to
`PERF_WORKERS` (8) cores, each with an L2 cache of its own (P-cores on hybrid
parts, not the L2 of CPU 0); a case keeps its core (hash of its ID). All cases
run in `PERF_PASSES` (2) passes (fresh processes, the second in reverse order),
and the best value counts. A crash or hang fails the current case, and the
worker continues with the next one. The process-based cases run on one more
core at the same time. A run takes about two minutes after building the library.

Local run: `scripts/tool_perf.sh [-f REGEX] [-w WORKERS]` writes
`perf-<host>-<sha>.json`; `PERF_ROOT=<tree>` measures another tree with the
suite of this one (its `gemm_kernel` needs the perf mode).

## Results database

`scripts/perf/publish.sh` (CI job "Publish") adds the records to the results
repository and pushes a single commit (the history is replaced; the repository
size is the size of the data):

* `data/suites/<hash>.json.gz`: case IDs and units of a suite version.
* `data/runs/<partition>/<sha12>-<time>.json.gz`: metadata (commit, branch,
  label, node, CPU, compiler, target) and per-case value, JIT time, and status.
* `data/index.json`: commits in first-parent order, branches, and a summary per
  run: change vs. baseline per group (`COMBO/VARIANT`, median of the case
  ratios) and overall (geomean), counts of
  slower/faster/failed cases, lost JIT paths, and the slowest cases.

Baseline of a run: the median of the last 5 main runs (same node, CPU,
microcode, kernel, and compiler) before the commit (main) or up to its merge
base (branches). A case is slower/faster beyond max(5%, 4x its noise); a group
counts as a regression in the report if the median of its cases is below -2% or
at least max(5, 10%) of its cases are slower (groups of fewer than 5 cases: any
slower case), as do FAIL cases and lost JIT
paths. Retention: the newest 150 main commits, runs of branches active within
60 days, and labeled runs (releases) forever (`aggregate.py --keep-main`,
`--branch-days`). Every run is also compared with the latest labeled run
(release) on the same node; the job summary shows it as "Since release ...".

## Dashboard

Static pages (`scripts/perf/site`, copied into the results repository):
overview of a commit (groups x partitions, vs. the baseline or vs. the latest
release), commit list, branches, per-case
table against the baseline or any other commit/label (e.g., base `2.1.0`), and
trends of a group or a case over main and labeled commits.

## Manual runs

"Run workflow" (GitHub Actions, libxsmm-perf) with:

* `ref`: commit, tag, or branch to measure with the current suite; its
  `gemm_kernel` needs the perf mode.
* `label`: label of the measured commit, e.g., `2.1.0`; labeled runs are kept.
* `partitions`: subset, e.g., `emr:pcl-sprh16 gnrap:pcl-gnrap01`.
* `reset`: drop all published results first (new database).

Releases before the perf mode (e.g., 2.1.0): a branch from the release tag with
the perf mode added to `samples/xgemm/gemm_kernel.c` (the library is
unchanged). To start a new database with a release as reference: run once with
`ref=<that branch> label=2.1.0 reset=true`; then every push adds runs, and main
runs form the baselines.
