# GEMM Performance Regression and Kernel Tuning

Tools to measure JIT GEMM kernels of this tree against a baseline tree (e.g., `main`), to check their correctness and code generation, and to calibrate cost models of the code generator. They were written for the x86 register blocking planner (`src/generator_gemm_x86_regblock.c`, see [NOTES.md](NOTES.md)) and work for other kernel changes as well: every tool compares two builds, and the shape sets and the strided batch-reduce sweep are independent of the planner.

[NOTES.md](NOTES.md) is the engineering log of the planner (design, cost model, parameters, measured results, what failed, open issues). Read it before changing the planner or repeating a tuning round.

## Layout

| File | Purpose |
|---|---|
| `common.sh` | Sourced helpers: repository root, `PRF_BASE`, P/E core selection (CPUID leaf 0x1A), one CPU per L2, link flags |
| `bench.sh` | Shape set (`shapes/*.txt`), baseline vs. this tree via `gemm_kernel` (hot caches), validated, geomean; any type tuple `A,B,COMP,C[,VNNI_A]`, batch-reduce via `PRF_BR`/`PRF_BRCOUNT` |
| `br_sweep.c` | Driver: loads two `libxsmm.so` into one process (`dlopen`), strided BRGEMM per shape, interleaved best-of timing, bit-exact validation; list mode and code generation only mode |
| `br_sweep.sh` | Full cube M, N, K = 1..100 (F32, F64; `BRS_PRECS` adds BF16, U8I8, I8, F16, F16V) or listed shapes, 8 workers (one per L2), resumable, Slurm or local |
| `plan_diff.sh` | Planner decisions of all cube shapes for any `LIBXSMM_TARGET` (no execution), lists shapes whose plan differs between two builds |
| `report.py` | `summary` (one sweep), `compare` (two sweeps, same base), `h2h` (two builds on a list, split by a reference sweep) |
| `tile_sweep.sh`, `fit_model.py` | Per-tile GFLOPS via forced plans; least-squares fit of the AVX2 tile cost model |
| `cold_c.c` | C from L3/memory (C prefetch tuning) |
| `job.sh` | Slurm/local wrapper per machine and core type: `bench`, `tiles`, `coldc` |
| `check_sde.sh` | Correctness under Intel SDE for many targets (or natively): precisions/type tuples (`PRF_PRECS`, e.g. `BF16:BF16:F32:F32:1`), batch-reduce types (`PRF_BRS`), NN/NT, beta 0/1; `PRF_VSREF=1` compares against the greedy blocking's error (emulated low precision) |
| `codegen_check.sh`, `codegen_dump.c` | Hash of ~700k generated kernels, baseline vs. this tree (refactorings must be IDENTICAL); `codegen_dump <archs> allprec` dumps all type tuples (low precision, quantized, MX; traps are reported as `crash` lines) |
| `shapes/` | Shape sets, lines `m n k lda ldb ldc` |

Shape sets: `small_mnk` (768: M, N 1-64, K 4/16/64; main win/loss set), `mrem` (M 1-80, N 24, K 32; M remainders), `square` (n x n x n), `largek` (M 16-80, N 4-32, K 256-2048, ldc M or 1000), `coldc` (cold-C benchmark), `sde` (324 shapes for emulation), `lp` (132: M 4-64, N 1-32, K 16/64 plus four larger; low precision, K a multiple of the VNNI pack).

## Setup

Both trees are built with the static library (`gemm_kernel`, `codegen_check.sh`) and the shared one (`br_sweep.sh`, `plan_diff.sh`):

```bash
git worktree add --detach /tmp/prf_base origin/main   # or: git archive origin/main | tar -x -C /tmp/prf_base
for T in /tmp/prf_base .; do make -C $T -j STATIC=1 && make -C $T -j STATIC=0 && make -C $T/samples/xgemm gemm_kernel; done
export PRF_BASE=/tmp/prf_base
```

Trees copied with `git archive` (e.g., frozen variants on a cluster) get a `COMMIT` file (`git rev-parse <rev> > <tree>/COMMIT`), which `br_sweep.sh` records like the commit of a git tree.

After rebuilding the library, also rebuild `samples/xgemm/gemm_kernel`, otherwise the tools run the old code. Unset all `LIBXSMM_*` variables of the shell unless a run asks for them (`br_sweep.sh` and `plan_diff.sh` clear them).

## Workflows

**1. Correctness** (every change): `PRF_SDE=native ./check_sde.sh small_mnk "hsw adl srf"` on the host; `./check_sde.sh sde` for all AVX-512 targets under SDE; `cd .. && ./kernel_test.sh` (includes `kernel_test/regblock_splitm_nt.sh`). The sweeps below also validate every kernel bit-exactly.

**2. Code identity** (refactorings, planner off): `./codegen_check.sh` must print `IDENTICAL`; `PRF_REGBLOCK=default ./codegen_check.sh` shows how many kernels a planner change touches.

**3. Shape sets**: `PRF_CPU=2 ./bench.sh small_mnk SP` (also `DP`, `mrem`, `square`, `largek`; any `A,B,COMP,C[,VNNI_A]` type tuple of `gemm_kernel`, e.g. `./bench.sh lp BF16,BF16,F32,F32,1`; `PRF_BR=addrbr|offsbr|strdbr` for batch-reduce kernels). On hybrid parts measure a P core and an E core (`job.sh bench` does it). Planner vs. greedy blocking of the same tree: `PRF_BASE=$PWD/../../.. PRF_ENV_BASE=LIBXSMM_X86_GEMM_REGBLOCK=0`.

**4. Full cube** (strided batch-reduce, count 16 if M\*N\*K <= 1e5 else 8, beta=1, minimal LDs; 2 x 1M kernels, ~22 minutes with 8 cores): `sbatch -p <partition> br_sweep.sh $PRF_BASE . <results>`; with `BRS_LIBXSMM_TARGET=avx512_vl256` (etc.) for other code paths of the same machine, `BRS_PRECS="BF16 U8I8"` (etc.) for low precision (VNNI A, K in steps of the pack factor). Then `report.py summary <results>/<partition>`.

**5. Iterating on the cost model**: change the model, build into a new tree (keep the previous one), then:
1. `./plan_diff.sh <prev> <new> <target> F32 /tmp/f32.lst` (and F64; targets: `spr` = SPR/EMR, `gnr`, `cpx` = also Zen4/5 AVX-512, `srf` = CWF/LNL, `adl`, `hsw`, `avx512_vl256`, `snb`, `wsm`). Only these shapes can change.
2. `BRS_SHAPES_F32=/tmp/f32.lst BRS_SHAPES_F64=/tmp/f64.lst sbatch -p <part> br_sweep.sh <prev> <new> <h2h>`: both builds head to head on exactly those shapes (minutes instead of a full sweep).
3. `report.py h2h <h2h>/<part> <cube of prev vs base>/<part>`: geomean of the change, split into shapes that were faster/slower than the base, and the projected count of shapes below 0.9 vs. the base.
4. Accept a change only if the shapes that were faster do not lose and the slow ones improve; then run workflow 4 with the final build.

**6. Calibrating the AVX2 tile model**: `job.sh tiles` per partition (P and E core), then `./fit_model.py tiles_SP_P.txt 8` (VL 8 for F32 AVX2) and transfer the parameters into `libxsmm_generator_gemm_x86_rb_get_uarch`. Only ratios are meaningful (the scale is absorbed by the clock); tiles with fewer than 6 accumulators are latency-bound and excluded.

**7. Cold C** (C prefetch): `job.sh coldc` with `PRF_COLDC_VARIANTS` (one `VAR=value` per variant).

## Cluster (Slurm)

The jobs pin themselves to cores and write `<results>/<partition>/`; nodes must be allocated exclusively. Example (pcl-tiergarten, partitions with one representative node each: `arl lnl rpl twl cwf emr gnrap zen5`):

```bash
for P in cwf emr zen5; do sbatch -p $P -o brsweep_$P.out samples/xgemm/perf_regression/br_sweep.sh $PRF_BASE $PWD ../perf_results/brsweep; done
for P in arl lnl rpl twl cwf emr gnrap zen5; do PRF_BASE=$PRF_BASE sbatch -p $P samples/xgemm/perf_regression/job.sh bench; done
```

Notes: Slurm runs a copy of the script; the scripts locate their folder via `scontrol` (submit the in-tree script, not a copy). Trees on a shared file system must not be rebuilt while jobs run (`PRF_NOMAKE=1` is set by `job.sh`). Copy trees with `git archive` to freeze them during long campaigns. SDE: `/swtools/sde/sde-*/sde64` (`PRF_SDE`).

## AArch64

The AArch64 planner (`src/generator_gemm_aarch64_regblock.c`, [NOTES.md](NOTES.md#aarch64-register-blocking-planner)) uses the same tools with `LIBXSMM_AARCH64_GEMM_{REGBLOCK,RB_PLAN,RB_VERBOSE}`:

* `br_sweep.sh` measures F32/F64 by default; `BRS_PRECS="BF16 I8"` adds low precision (A in VNNI format, K a multiple of the pack; MMLA kernels by default, `BRS_ENV="LIBXSMM_AARCH64_USE_BFDOT=1 LIBXSMM_AARCH64_USE_I8DOT=1"` for the dot-product kernels), `BRS_WORKERS` sets the number of worker processes (Grace: 64, Graviton3: 48).
* macOS (Apple M1/M4): no pinning, workers default to the P cores; the libraries are copied with a fresh install name so both can be loaded into one process. Apple M4 runs SME kernels by default, `BRS_LIBXSMM_TARGET=appl_m1` measures the ASIMD kernels. Apple timing noise is high: rerun suspects in list mode.
* `codegen_check.sh "" a64` (code generation for all AArch64 targets): must be IDENTICAL with the planner off.
* `plan_diff.sh <A> <B> <target> <prec> <list>` with targets `neov1` (SVE256), `neov2` (SVE128/ASIMD), `a64fx` (SVE512), `appl_m1`; `PRF_ENV` for the dot-product kernels.
* `tile_sweep_a64.sh` (forced plans per kind `asimd|sve|adot|mmla`) and `fit_a64.py` calibrate the per-core parameters of `libxsmm_generator_gemm_aarch64_rb_get_uarch`.
* Grace (Slurm, partition `gb300`): `sbatch -p gb300 -N1 --exclusive --wrap "BRS_WORKERS=64 br_sweep.sh <base> <new> <results>"`.
* Orion O6 (partition `orion`, Cortex-A720/A520): lscpu has no cache IDs, so pass the A720 cores with `BRS_CPUS="0 1 6 7 8 9 10 11"`; `--exclusive` and jobs longer than 3 hours fail in the prolog (the cube resumes per M).

## Interpreting results

* `new/base > 1` means this tree is faster. Report geomean, counts below 0.95/0.9/0.8, and look at clusters (`report.py summary` prints them by K, N, M): isolated shapes are usually noise, groups of neighboring M/N/K are real.
* Noise: interleaving and best-of reduce it, but some sources remain. Desktop/laptop parts (Zen5 desktop, LNL, TWL) show occasional bursts that hit consecutive shapes of several workers; EMR K=1 tiny kernels run at two speeds depending on code placement (identical code differs up to 1.5x). Re-measure suspects in list mode (`BRS_SHAPES_*`) with two processes before acting; check that the plan actually changed (`LIBXSMM_X86_GEMM_RB_VERBOSE=1`, or `LIBXSMM_X86_GEMM_REGBLOCK=0` for the old plan).
* WSL2 hides CPUID leaf 0x1A and migrates threads between P and E cores: use native machines for decisions.
* A regression of a single shape family is easier to understand with `BRS_COUNT=1..16` (L1 vs. L2 resident A), `LIBXSMM_X86_GEMM_RB_PLAN=<rows>x<n>[,<n2>]` (forced plans), and the `LIBXSMM_X86_GEMM_RB_{ACCK,CPF}=0` switches.

## Checklist for an agent session

1. Read [NOTES.md](NOTES.md) (model, parameters, history, open issues) and `git log` of `src/generator_gemm_x86_regblock.c`.
2. Set up both trees (above); run workflow 1 to see that everything passes before changing anything.
3. Reproduce the starting point: full cube (workflow 4) on the target machines, keep the results directory as reference.
4. For each change: workflow 1, then workflow 5 against the previous build; keep a numbered tree per variant (`new2`, `new3`, ...) so earlier variants can be measured again.
5. Finish with workflow 4 (and 3 on hybrid parts), update NOTES.md (results table, findings, open issues), and keep `codegen_check.sh` (planner off) IDENTICAL.
