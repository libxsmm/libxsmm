# feature_rb_x86: generalized register blocking for x86 SIMD outer-product GEMM

Branch state, findings and tooling for this work. Scope: SSE/AVX/AVX2/AVX-512 outer-product
kernels (src/generator_gemm_sse_avx_avx2_avx512.c + microkernels). AMX/ACE are out of scope.
This folder is to be removed (or moved) before merging.

## Worktree setup
- Worktree: `~/Projects/LIBXSMM_workspace/libxsmm_rb_x86` (branch `feature_rb_x86`).
- Fork point / codegen baseline: `e8e5655ae` (main), built in `/tmp/rb_x86_base`
  (`git worktree add --detach /tmp/rb_x86_base e8e5655ae && make -j8 STATIC=1`).
- Build here: `make -j8 STATIC=1`.

## Tools
- `rb_x86/codegen_dump.c`: generates ~700k kernels (16 x86 archs x f32/f64/bf16/i8 x NN/TN/NT/beta0/BR x
  22 M x 11 N x 7 K) and prints size+hash of the JIT code.
- `rb_x86/codegen_check.sh [arch-filter]`: builds the dump tool against baseline and this tree and diffs.
  Must report `IDENTICAL` for every refactoring step and for the legacy plan.
- `LIBXSMM_X86_GEMM_RB_VERBOSE=1`: prints the register blocking plan of each generated kernel.

## Plan (phases)
0. Harness, baseline numbers. [harness done]
1. Plan-driven N/M loop emitter; legacy plan reproduces main byte-identically. [done, IDENTICAL]
2. Microkernel layouts (AVX2 A-in-regs/B-streamed, accumulator sets), lift AVX2 N<=3 cap, M strips
   with own N blocking (pointer bookkeeping for partial-M passes).
3. Per-uarch parameter table + analytic tile cost model + planner (env `LIBXSMM_X86_GEMM_REGBLOCK`,
   plan forcing for oracle search).
4. K loop: displacement addressing, unroll/threshold per uarch, remainder, beta=0 first step.
5. VNNI dot-product types, VL256 vs zmm choice, hybrid P/E handling, perf CI.

## Findings (current main)
- get_m_blocking: greedy max M (AVX2 F32 32, AVX-512 F32 64), one remainder block; N blocking derived from the
  first M block only and shared by the remainder; equalized via libxsmm_compute_equalized_blocking.
- SSE/AVX/AVX2 max N block = 3 (register fit loop skipped when max_n <= 3) -> M<=VL gives 3 FMA chains.
- Historic M-blocking sequence always ends in the unmasked state (terminal get_m_blocking call).
- Pointer bookkeeping: footer_mloop advances C/A by the M block; footer_nloop resets A/C by the full M ->
  passes over partial M need extra pre/post pointer adjustment.
- Codegen dump: SIGFPE for bf16 VNNI NT on spr (AMX path, out of scope; excluded from dump).

## Log
- Phase 1: generator_gemm_x86_regblock.{c,h} (plan types, legacy planner, set_masking), kernel loops
  driven by the plan. codegen_check: 708092 kernels IDENTICAL.
- Phase 2a: partial-M passes (rb_move_ptrs between passes, footer_nloop rewinds by the pass's M range).
  Planner (LIBXSMM_X86_GEMM_REGBLOCK=1) for AVX2 family F32/F64, NN/NT, no fusion/VNNI/BR-addr/offs/runtime-ld:
  up to 2 M strips (main block of mv vectors + one leftover block), per strip layout + N cap by tile cost model,
  N equalized per strip. Keeps the legacy plan unless modeled cost < 0.95 x legacy.
- Phase 2b: AVX2 AREG layout (micro_kernel_config.rb_layout): A vectors in regs 0..m-1, single B broadcast
  reg m, acc 16-n*m.. -> n_max 14/6/4/2 for m=1/2/3/4 (legacy B-in-regs: 7/4/3/3).
- Env: LIBXSMM_X86_GEMM_REGBLOCK=1 planner, LIBXSMM_X86_GEMM_RB_PLAN="<rows>x<n>[,<n2>]" force (layout AREG if
  n > legacy limit), LIBXSMM_X86_GEMM_RB_VERBOSE=1 print plans ("m" masked, "a" AREG).
- Tools: bench.sh (interleaved base/new best-of-RB_ROUNDS, gemm_kernel file mode with error check),
  tile_sweep.sh (forced single-tile plans per layout/m/n/K -> calibration data), shapes/{square,mrem,small_mnk}.txt.

## Results (local LNL laptop, WSL2, AVX2_SRF code path; NOISY, see below)
- small_mnk SP 1.42x geomean, DP 1.24x, mrem SP 1.18x, square SP 1.11x, 0 errors (RB_ROUNDS=3).
  Up to 4x for M<VL (3 -> 12-14 FMA chains). ~70/768 shapes < 0.9 in one run, most are noise (re-measure with
  8 rounds: worst real ~0.91 for mv1 n12 AREG vs legacy 32x3 / 48x3 cases).
- Correctness: hsw/adl/srf targets, NN/NT, beta 0/1, SP/DP: 0 errors.

## Measurement caveats
- WSL2 hides CPUID leaf 0x1A and migrates vCPUs across P/E cores: A/A runs of identical code vary +-6% per shape
  even with interleaving; tile_sweep shows inconsistent K=16 vs K=256 behaviour. Calibrate on native machines
  (cluster partitions: hsw, adl/arl P and E pinned, srf/cwf, spr/emr/gnr, zen4/5).
- SDE for AVX-512 correctness: /swtools/sde/sde-internal-conf-10.17.0-2026-12-02-lin/sde64.

## Next
- Phase 2c done: AVX-512 VL512/VL256 F32/F64 in the planner (no new microkernel code: VL512 nofsdbcst = A in regs,
  n_max (31-m)/m; VL256 m8 kernel = B in regs, n_max 31/(m+1); m=1 -> fsdbcst n<=28 with 1/2/4 acc sets),
  M blocks up to 8 vectors (e.g. skx 80x30x16 -> single 80x5 strip). SDE correctness: rb_x86/check_sde.sh.
- Calibrate tile model natively (tile_sweep.sh per uarch), then hybrid P/E handling.
- K loop (Phase 4).

## Running on native machines (cluster)
- Build baseline + branch on the node (`/tmp/rb_x86_base` via git worktree at e8e5655ae, `make -j STATIC=1` in both).
- `RB_CPU=<core> RB_ROUNDS=3 RB_ENV_NEW=LIBXSMM_X86_GEMM_REGBLOCK=1 rb_x86/bench.sh small_mnk SP` (and DP, mrem, square);
  on hybrid parts run once pinned to a P core and once to an E core.
- `RB_CPU=<core> rb_x86/tile_sweep.sh SP` -> per-tile GFLOPS for fitting libxsmm_x86_rb_uarch parameters.
