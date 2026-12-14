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
