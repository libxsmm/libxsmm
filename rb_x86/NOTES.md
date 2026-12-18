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
- Env: LIBXSMM_X86_GEMM_REGBLOCK planner (default on, =0 legacy plans; codegen_check vs baseline needs =0),
  LIBXSMM_X86_GEMM_RB_PLAN="<rows>x<n>[,<n2>]" force (layout AREG if
  n > legacy limit), LIBXSMM_X86_GEMM_RB_VERBOSE=1 print plans ("m" masked, "a" AREG).
- SSE3/SSE42/AVX (default on since 2026-12-18, was opt-in with LIBXSMM_X86_GEMM_REGBLOCK=1): microkernel N limits from registers
  (SSE n_max 7 / 15/(m+1); AVX 7 / 4 / 14/(m+1), AVX >= 3 vectors stream A, product temps rotate), up to 7 vectors.
  Model unfitted (mul+add: fp_uops 2, SSE A reloads, SSE F32 B shuffle 1/cycle), no CLATE on SSE (add_C is VEX).
  Default/=0 codegen IDENTICAL; native forced-plan sweep (105 plans x sse3/wsm/snb x F32/F64 x NN/NT x beta) 0 errors.
  LNL-P (core 2, noisy laptop), =1 vs =0 geomean: wsm small_mnk SP 1.041 / DP 1.023, mrem SP 1.011, square SP 1.018;
  snb small_mnk SP 1.148 / DP 1.059, mrem SP 1.004, square SP 1.074. Still ~4-15% of shapes < 0.9 (partly noise).
  Next: tile_sweep fit on cluster with LIBXSMM_TARGET=wsm/snb, then decide default.
- Tools: bench.sh (interleaved base/new best-of-RB_ROUNDS, gemm_kernel file mode with error check),
  tile_sweep.sh (forced single-tile plans per layout/m/n/K -> calibration data), shapes/{square,mrem,small_mnk}.txt.

- Calibration (cluster tile sweeps, rb_x86_results/<part>/tiles_*): rb_x86/fit_model.py fits the AVX2 tile
  model per core type (tiles with >= 6 accumulators; rms log error 0.29-0.33 -> 0.06-0.09). Findings:
  - Gracemont (RPL-E, TWL): ~1 ymm FMA + ~1.4 loads per cycle; AREG with m >= 2 vectors ~15% slower than legacy
    (2x5a 58 vs 2x3 68 GF) -> ADL restricts AREG to m = 1. Legacy 4x3 (streamed A) 62-65 vs 3x3 68.
  - P-cores (RPL-P, LNL-P): K=4 tiles almost as efficient as K=256 (c_per_acc ~0, tile_const ~0); AREG slightly
    cheaper per K step. Skymont/Darkmont (LNL-E, CWF) behave like small P-cores (AREG fine).
  - AVX-512 (EMR/GNR): mv1 fsdbcst needs n >= 12 for peak when K > 23 (n 6-11 ~0.8 peak, n < 6 latency bound);
    with K <= 23 the extra accumulator sets work (K=16 n=1: 114 vs K=64: 59 GF).
  - Planner: ADL/SRF have two core models (P + E); candidates are built per model, score = max over models of
    cost/legacy cost, accepted if < 0.95 (min-max regret; code runs on either core type).
  - AVX-512 fsdbcst accumulator sets only modeled for K <= 23 (fixed EMR/GNR 0.55-0.7 regressions).
- Noise floors (shapes with identical plans): TWL ~26/300 shapes < 0.85 (!), LNL-P ~42/297 < 0.95. Always split
  results into changed/unchanged plans (LIBXSMM_X86_GEMM_RB_VERBOSE=1 with planner off prints the legacy plan).
- ADL trade-off: hard "AREG only m=1" on ADL fixed RPL-E (SP <0.95: 67 -> 8) but cost RPL-P (small_mnk SP
  1.42 -> 1.37, DP 1.26 -> 1.18, square 1.18 -> 1.09). Replaced by a fitted Gracemont factor areg_f=1.13 on
  AREG tiles with m >= 2 (min-max keeps AREG where E does not lose): TWL equal/better (SP 1.159, DP 1.101,
  changed plans 1.29). RPL P/E rerun (job 427985) pending: rpl node busy.

## Native results (geomean new/base, planner on; run3 = fitted model)
| part / core | small_mnk SP | small_mnk DP | mrem SP | square SP |
|---|---|---|---|---|
| lnl P | 1.42 | 1.22 | 1.16 | 1.11 |
| lnl E | 1.20 | 1.12 | 1.05 | 1.07 |
| cwf E | 1.23 | 1.14 | 1.06 | 1.09 |
| twl E | 1.15 (changed plans 1.31) | 1.09 | 1.06 | 1.05 |
| emr (run2) | 1.01 | 1.01 | 1.01 | 1.01 |
| gnrap (run2) | 1.01 | 1.01 | 1.02 | 1.01 |

## Strided batch-reduce sweep (M, N, K 1..100, NN, beta=1, count 16 if M*N*K <= 1e5 else 8)
- Tools: br_sweep.c (main and branch libxsmm.so in one process, interleaved best-of-5, exact integer validation;
  list mode "-" and BRS_JIT_ONLY=1 for plan dumps), br_sweep.sh (Slurm, 8 cores one per L2, resumable).
  Cluster: rb_brs/{main,newN} trees, plandump.sh/plancmp.sh (plans of all 1M shapes per LIBXSMM_TARGET, diff lists),
  h2h.sh (old vs new build on changed shapes only), results rb_x86_results/brsweep{,2,3}/<part>.
- Run 1: CWF F32 <0.9 46k, F64 70k; EMR/Zen5 ~1-4k (N <= 2). Cause: A of all batches exceeds L1 and is re-streamed
  per M tile and N block (M splits, smaller N blocks). Model: A lines from L2 per K step (a_l2 2.5 cycles).
- Run 2 (A streaming): <0.9 CWF 320/245, EMR 166/268, Zen5 212/260 (F32/F64); geomean 1.03-1.06.
  Reproducible: CWF K=1 large M (n 2 vs 3 tie), EMR F64 8x2xK (sub-line A tiles), Zen5 K=1 single-vector M splits.
- Round 3: batch scaling (x16, 3 cycles per batch and tile) helps AVX2 (CWF changed shapes +5.5%) but hurts AVX-512
  (EMR -9% on improved shapes): AVX-512 stays per batch. A floor of one line per column only for tiles of several
  columns; AVX-512 L1 for A 40 KB (a 32-48 KB ramp lost more); K=1 AVX-512: no single-vector M splits.
  EMR K=1 tiny kernels are bimodal (code placement), not plan related.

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
- Calibrate tile model natively: done for AVX2 (see Log); AVX-512 model still hand-set (planner ~neutral there).
- AVX-512: few plans change (legacy already uses up to 8 vectors x n); gains need K-loop work.
- K loop (Phase 4). RESUME HERE. Steps (commit after each, keep codegen_check IDENTICAL with planner off):
  4a. [IMPLEMENTED, env LIBXSMM_X86_GEMM_RB_ACCK=1 (only K > 23), SDE spr F32/F64 OK. Bench (rb_x86_results/acck,
      ACCK for all K): small_mnk SP EMR 1.011 -> 1.052, GNR 1.011 -> 1.044; DP +2.5%; up to 3.0x (16x2x64);
      square: K=1..3 regressed (0.77x) -> gated K > 23 (acck2): square EMR 1.005, GNR 1.015 (no shape < 0.95),
      small_mnk unchanged (SP 1.051/1.042, DP 1.040/1.033).
      TODO: codegen_check, tile_cost acc sets for all K, then default on]
      AVX-512 mv==1 fsdbcst: keep the 1/2/4 accumulator sets live across the whole K loop (zero before the loop,
      reduce once after it) instead of per unrolled body -> latency hiding for K > 23 (sweep: n 6-11 at ~0.8 peak).
      Code: generator_gemm_avx512_microkernel.c (fsdbcst) + _kloop in generator_gemm_sse_avx_avx2_avx512.c.
      Gate behind LIBXSMM_X86_GEMM_REGBLOCK, then update tile_cost (acc sets for all K) and re-sweep EMR/GNR.
  4b. CLATE (replaces "beta=0 first K step"; vxor is a zero idiom, nothing to gain): always zero accumulators,
      at the end acc += C from memory (beta=1), store; prefetcht0 C at tile start. One code path for beta 0/1,
      C touched once (load/add/store back-to-back) -> fewer C misses for large K. Env LIBXSMM_X86_GEMM_RB_CLATE=1,
      F32/F64 C, no fusion first. Bench: small_mnk, square + large-K set (K 256-2048, big ldc) + perf L1 misses.
      [IMPLEMENTED: plan.clate (env, beta=1, no colbias), driver loads C with a BETA_0 desc copy and calls
      libxsmm_generator_gemm_x86_rb_add_C before store_C (vreg 0 temp, AVX2 mask reloaded into ymm1 from the stack
      like load_C; accumulators never use vregs 0/1). No C prefetch yet. Verbose plan shows " clate".
      Correct: native hsw/adl/srf small_mnk F32/F64 beta 0/1; SDE skx/spr/cpx (+ACCK). Bench jobs 428010-13
      (emr gnrap rpl lnl) base = same tree planner+ACCK, new = +CLATE, sets largek/small_mnk/square ->
      rb_x86_results/clate. shapes/largek.txt: M 16-80, N 4-32, K 256-2048, ldc M or 1000.]
      Validation: full check_sde (8 targets, NN/NT, beta 0/1, F32/F64, +ACCK) 0 errors; codegen_check with planner
      off IDENTICAL (708092 kernels).
      Results (CLATE vs planner+ACCK, same tree; beta=1, hot L1):
        small_mnk SP: EMR 1.104, GNR 1.070, LNL-P 1.143 (up to 1.8x / 3.5x on LNL 8x1x16)
        square SP:    EMR 1.090, GNR 1.059, LNL-P 1.086 (5x5x5 1.44-1.54)
        largek SP/DP: ~1.00-1.015 (GNR DP 80x32x2048 ldc1000 1.38, 80x16x2048 0.88)
      -> win comes from taking the C load off the FMA dependency chains (small K), not from cache traffic:
      gemm_kernel re-runs the same matrices (C stays in L1/L2). To show the cache effect use a streaming/cold-C
      benchmark (many C matrices or big ldc with M-loop) + perf L1D/L2 misses. Worst: 24x24x4 0.90, LNL 40x6x4 0.83.
      Next: C prefetch at tile start for large K; cold-C bench; check small-K regressions; then default on.
      DONE (aeb146154): ACCK and CLATE default-on when the planner is on (LIBXSMM_X86_GEMM_RB_ACCK=0 / _CLATE=0
      disable). CLATE per M segment: only if accs < 8 or K >= 16 (LNL-P K=4 throughput-bound tiles lost up to 17%
      from the extra add per accumulator; latency-bound tiles gain 1.3-2.2x). C prefetch (LIBXSMM_X86_GEMM_RB_CPF=1,
      K > 23 only): neutral/slightly negative hot (EMR/GNR largek 0.998), stays off until a cold-C bench exists.
      Verbose plan flags per segment: m masked, a AREG, k ACCK, c CLATE, p C prefetch.
      Validation: native hsw/adl/srf small_mnk+largek F32/F64 beta 0/1 (+CPF) 0 errors; check_sde 8 targets 0 errors;
      codegen_check planner off IDENTICAL.
      def1 = defaults (planner+ACCK+CLATE) vs main, geomean:
        part/core  small_mnk SP / DP   mrem SP  square SP  largek SP
        arl P      1.603 / 1.328       1.180    1.183      1.099
        arl E      1.260 / 1.143       1.044    1.107      1.043
        lnl P      1.593 / 1.327       1.176    1.183      1.098
        lnl E      1.259 / 1.143       1.045    1.107      1.043
        rpl P      1.550 / 1.303       1.158    1.219      1.099
        rpl E      1.151 / 1.084       1.031    1.042      1.056
        cwf        1.289 / 1.164       1.046    1.113      1.049
        twl        1.165 / 1.091       1.035    1.060      1.056
        emr        1.132 / 1.104       1.051    1.066      1.063
        gnrap      1.112 / 1.089       1.053    1.052      1.068
        zen5       1.094 / 1.074       1.076    1.058      1.023
      Gracemont (rpl E): CLATE ~neutral (def1 vs planner-only: K=4 1.024, K=16 0.994, ~35 shapes 8% worse per K);
      kept on since ADL P-cores gain 1.09-1.20 from it. Remaining worst cases are K=4 narrow-N (e.g. 24x2x4 0.83).
  4c. KDISP (22a79a73b, env LIBXSMM_X86_GEMM_RB_KDISP=1, AVX2 F32/F64 legacy + AREG microkernels): A/B addressed with
      k*lda / k*ldb displacements, one pointer add per K block instead of 2 per K step. Correct (native, NN/NT, beta 0/1).
      Neutral (kdisp/: ARL P/E 0.99-1.00, CWF 1.00, TWL 0.99-1.01 noise) -> the 2 adds per K step do not limit
      modern front ends. Removed again (code and env).
  C prefetch, cold-C benchmark (rb_x86/cold_c.c + cluster_coldc.sh, shapes/coldc.txt: M 16-128, N 4-32, K 4-256,
      one kernel, hot A/B, C cycled in random order through 16 MB (L3) or 512 MB (memory)):
      - main vs branch without prefetch (cold): ~1.00-1.10 (gains of CLATE/planner carry over).
      - CPF=1 (this tile at its start, K > 23): memory K=64 +17..52% (EMR 1.35, GNR 1.36, Zen5 1.52, CWF 1.26,
        RPL-P 1.17, LNL-P 1.14, E-cores 1.20), K=256 +5..18%; L3 smaller. Hot cost <= 1%.
      - CPF=2 (next M tile): K=16 +10..36% (memory), K=4 -3..-11% on P-cores (prefetch too late / extra uops).
      -> default (env unset, "3"): K > 23 this tile, 16 <= K <= 23 next M tile, K < 16 none. LIBXSMM_X86_GEMM_RB_CPF=0 off.
      Validation of these defaults: check_sde 64 runs / 10464 cases 0 errors; native hsw/adl/srf 0 errors;
      codegen_check planner off IDENTICAL.
      Note: LIBXSMM_X86_INSTR_PREFETCHW exists (could prefetch for ownership when beta=0); not tried yet.
  PR #1139 review fixes (c12847ac3):
      - forced plans: strips wider than max_vecs rejected; segments without any feasible layout -> planner decides.
      - strip_best_n costed candidates with the previous winner's layout (AREG penalties/bonus not applied). Fixed;
        AREG additionally only when the equalized N block exceeds the legacy limit (sweeps measured AREG only there).
        Plan changes vs before: adl 34/768 small_mnk, srf 18/768, hsw 108/768 (hsw not measurable on the cluster).
      - check_sde.sh: pipefail + one result per shape required; NT runs use ldb >= n (before: 3/324 NT cases ran).
        Result: 64/64 runs complete, 324/324 cases each, 0 errors.
      - cold_c.c: C slots rounded to 64 B (page rounding made the touched footprint much smaller than requested).
      - tile_sweep.sh: LIBXSMM_TARGET default matching RB_ISA (hsw on AVX-512 hosts for avx2, avx512_vl256 for vl256).
      Re-runs: def2 (hot, vs main) within noise of def1 on all 8 partitions (AVX-512 ~0.5% lower = C-prefetch hot
      cost), 0 errors. coldc2 (512 MB, vs no prefetch): K=16 next tile / K=64 this tile / K=256 this tile:
        EMR 1.12/1.34/1.13, GNR 1.07/1.30/1.11, Zen5 1.19/1.51/1.17, CWF 1.39/1.27/1.09,
        RPL-P 1.13/1.16/1.07, RPL-E 1.24/1.19/1.05, LNL-P 1.00/1.09/1.08, LNL-E 1.12/1.17/1.06.
  PR #1139 review fixes, round 2:
      - VL512 tiles with 5-8 M vectors (e.g. skx 80x30x16 -> 80x5) failed the debug-only (!NDEBUG) M-block check of
        avx512_microkernel_nofsdbcst (max 4). The kernel itself handles them (SDE-validated in release builds), so the
        check now allows up to 8 vectors for plain F32/F64 (no extra A/B vregs) when m*n + m + 1 <= 32.
      - forced plans: row blocks with rows % vlen != 0 (and rows < M) rejected if ALIGN_A/ALIGN_C is set (following
        tiles would be misaligned for VMOVAPS); N clamped to the chosen layout's limit, AREG only if it allows more
        columns than legacy (before: 32x4 on AVX2 picked AREG with the legacy N limit -> REG_BLOCK error).
      - check_sde.sh: exit code of SDE/gemm_kernel propagated (not only incomplete output).
  PR #1139 review fixes, round 3 (review on 7987ae314):
      - kept by decision: planner default-on (#3) and DMR/ACE1/ACE2 (#11, SDE-validated, now in check_sde defaults);
        CLATE default-on (#1) with the numerics (rounding, A*B overflow before C) documented in libxsmm_mm.md.
      - M=0/N=0: empty plan (legacy emitter read mseg[-1] for M=0, planner divided by n_cap=0 for N=0).
      - C prefetch mode 2: cmp gp_reg_mloop/jge skips the same-height hint on a segment's last tile; then the next
        segment's first tile (its height) or nothing after the last segment.
      - cost model: single-vector AVX-512 candidates scored with the ACCK acc sets for K > 23 (uarch.acck), legacy
        estimate without. Default codegen changes vs 7987ae314: K=23 (prefetch guard) and narrow-N K>23 AVX-512 plans.
      - libxsmm_compute_equalized_blocking: ranges in O(1) (same values); forced plans get the K-loop options,
        tile_sweep.sh disables them (calibration of the plain schedule) and fails on missing/invalid results.
      - bench.sh: every run validated (exit status, one finite result, error <= 1e-3), nonzero exit on any failure.
      - codegen_check.sh: ignores the caller's LIBXSMM_X86_GEMM_REGBLOCK, RB_REGBLOCK=0 (default) | default | 1.
      - samples/xgemm/kernel_test/regblock_splitm_nt.sh (run by kernel_test.sh): forced two-strip plans, strided BR NT, padded ldc.
      Original plan notes:
      Wiring: plan field `clate` (header generator_gemm_x86_regblock.h, set in plan_create
      when env set; plan_legacy memsets). Kernel driver generator_gemm_sse_avx_avx2_avx512.c: load_C call (~1444)
      -> pass a desc copy with LIBXSMM_GEMM_FLAG_BETA_0 (zero acc) + prefetcht0 C lines; before store_C (~1804,
      after ACCK reduce) emit acc += C: copy the load loop of load_C (generator_gemm_common.c ~5168-5196: SIB
      displacement (l_n*ldc + l_m*VL)*size_out, last m masked) into tmp vreg 0 (free after K loop), then vadd.
      Caveat: AVX2 masking passes l_mask_reg_or_val=1 (check which vreg holds the mask before using vreg 0/1);
      first version: CLATE only for AVX-512 or unmasked AVX2 segments, beta=1 only (beta=0 path unchanged).
  4c. Displacement addressing of A/B within the unrolled body (fewer pointer adds).
- rpl with Gracemont areg_f model (vs hard ADL AREG restriction): P small_mnk SP 1.373 -> 1.384, DP 1.179 -> 1.199,
  square 1.086 -> 1.099; E unchanged (SP 1.144, no shape < 0.85). Keep areg_f.

## Running on native machines (cluster)
- Build baseline + branch on the node (`/tmp/rb_x86_base` via git worktree at e8e5655ae, `make -j STATIC=1` in both).
- `RB_CPU=<core> RB_ROUNDS=3 RB_ENV_NEW=LIBXSMM_X86_GEMM_REGBLOCK=1 rb_x86/bench.sh small_mnk SP` (and DP, mrem, square);
  on hybrid parts run once pinned to a P core and once to an E core.
- `RB_CPU=<core> rb_x86/tile_sweep.sh SP` -> per-tile GFLOPS for fitting libxsmm_x86_rb_uarch parameters.
