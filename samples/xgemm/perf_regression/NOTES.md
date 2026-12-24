# x86 Register Blocking Planner: Engineering Notes

Design, parameters, measurements, and lessons of the register blocking planner for the x86 SSE/AVX/AVX2/AVX-512 outer-product GEMM kernels (PR #1139: F32/F64; later all SIMD precisions and address/offset batch-reduce). The tools are described in [README.md](README.md). Update this file at the end of every tuning round (results tables, findings, open issues).

## Code map

* `src/generator_gemm_x86_regblock.{c,h}`: kernel capabilities (`_get_kcaps`: greedy M/N blocking of the historic driver plus the register formula and cost parameters of the microkernel, `_lp_caps` for non-F32/F64 kernels), plan types, legacy plan (`_plan_legacy`: the historic greedy blocking, byte-identical), cost model, planner (`libxsmm_generator_gemm_x86_rb_plan_create`), K-loop options (`_plan_kopts`), helpers (`_move_ptrs`, `_prefetch_C`), plan printing.
* `src/generator_gemm_sse_avx_avx2_avx512.c`: kernel driver; N passes and M segments come from the plan (`l_rb_plan`), per segment masking/layout/C prefetch; ACCK accumulator sets around the K loop. The historic `get_m_blocking`/`get_max_n_blocking` are gone (their rules live in `_rb_greedy_m`, `_rb_greedy_n_cap`, `_rb_greedy_n`).
* `src/generator_gemm_common.c`: `libxsmm_generator_gemm_load_C` zeroes the accumulators, `libxsmm_generator_gemm_store_C` adds C (beta=1, `_add_C_late`) and the column bias (C late, all x86 kernels). `libxsmm_generator_gemm_x86_advance_m`/`_advance_n` move A/B/C (and the pointer arrays of an address batch-reduce) by any number of rows/columns; the M/N loop footers and `_move_ptrs` use them.
* AMX (`src/generator_gemm_amx*.c`): C is either loaded into the tiles (`libxsmm_generator_gemm_load_C_amx_early`) or added by the tile stores (`_tile_add_C_late`, on DMR per extracted row). `libxsmm_generator_gemm_amx_setup_late_C` picks C late if M*N >= 4096 and K-steps (K/32 for BF16/F16 and FP8 without AMX-FP8, K/64 for 8-bit) times BR count >= 8 on SPR/DMR (not for 16/8-bit C with A/B conversion pipelines) or >= 24 on GNR (32-bit C, native layouts only). For batch-reduce kernels below that K, the choice is made at runtime by the BR count (both variants are generated). Measured with the AMX cases of `scripts/tool_perf.txt`: C late loses 15-27% at BR 1-4 and gains up to 5-17% (FP8 on SPR) at BR >= 8. Per kernel, `LIBXSMM_GEMM_FLAG_UPFRONTLOAD_C_HINT_BETANONZERO` forces C into the tiles and `LIBXSMM_GEMM_FLAG_LATELOAD_C_HINT_BETANONZERO` forces C at the store (UPFRONTLOAD wins if both are set; I8 -> F32 always loads upfront); non-AMX kernels ignore both (`gemm_kernel`: `GEMM_KERNEL_C_LOAD_HINT=1|2`).
* Microkernels: `generator_gemm_avx2_microkernel.c` (legacy layout: B broadcasts in registers; AREG layout: A vectors in registers, one B broadcast), `generator_gemm_sse_microkernel.c`, `generator_gemm_avx_microkernel.c` (register-based N limits), `generator_gemm_avx512_microkernel.c` (fsdbcst = single vector with B as broadcast memory operand and 1/2/4 accumulator sets; nofsdbcst = A in registers).
* Test: `samples/xgemm/kernel_test/regblock_splitm_nt.sh` (forced two-strip plans, strided BR NT, padded ldc; run by `kernel_test.sh`).

## Plans

A plan is up to `LIBXSMM_X86_RB_MAX_PASSES` N passes (column range, N block); each pass has M segments (row range, M block, mask, layout, C prefetch). The planner builds at most two M strips: main blocks of `mv` vectors plus one leftover block, each strip with its own N block (equalized by `libxsmm_compute_equalized_blocking`). Pointer bookkeeping between passes: `_move_ptrs`; the N-loop footer rewinds by the pass's M range.

Verbose (`LIBXSMM_X86_GEMM_RB_VERBOSE=1`): `LIBXSMM_X86_GEMM_RB: arch=1105 M=99 N=27 K=54: [n 0+14/14: m 0+96/32p] ...`, i.e., `[n <off>+<range>/<block>: m <off>+<range>/<block><flags>]` with flags `m` masked, `a` AREG, `k` ACCK, `p` prefetch C (this tile), `q` prefetch C (next M tile).

Environment: `LIBXSMM_X86_GEMM_REGBLOCK=0` (historic greedy blocking, all ISAs and precisions; planner on by default for SSE3..AVX2_SRF and AVX-512 VL256/VL512 up to ACE2, NVL included), `LIBXSMM_X86_GEMM_RB_PLAN=<rows>x<n>[,<n2>]` (forced plan, AREG if n exceeds the legacy limit), `LIBXSMM_X86_GEMM_RB_ACCK=0`, `_CPF=0|1|2` (default 3 = by K), `_VERBOSE=1`. Not planned (greedy blocking): fusion (except the column bias), transposed A, VNNI B, decompression, runtime LDs, ACE2_HPC (TOP1PS/PD kernels), AMX/ACE tile kernels (TDP*, TOP*), AVX (non-F32/F64), flat VNNI kernels (BF16 CPX, I16, I8: masks hoisted for the whole M), MXFP4, INT2/INT1 on AVX2.

## Kernel kinds

`_get_kcaps` classifies the microkernel the driver will call: GREEDY (historic blocking only), FP (F32/F64; fitted model below, AREG/ACCK layouts), LP (all other SIMD kernels: native low precision and emulation on SSE/AVX2/AVX-512). LP plans use the legacy layout only, N up to the microkernel's register formula `r_mn*m*n + r_m*m + r_n*n + r_c <= r_total` (`reg_plan`; the AVX2 emulation kernels check the same formula instead of the former N <= 3), M up to the greedy M block or 8 vectors for kernels without extra vector registers (`l_m8`: AVX-512 VL512 nofsdbcst BF16/U8xI8 VNNI and F16 compute on SPR+, AVX2 FMA/dot and NE-CONVERT BF16; not: emulation (incl. SKX U8xI8/I16: one-vector fsdbcst, nofsdbcst emits VNNI), quantized, F16C, AVX2 F16 VNNI), and a cost per microkernel step (one VNNI pack of K):

`t = max(ops/fma_ipc, loads/ld_ipc, p_m*m + p_n*n, passes*fma_lat/acc_sets, (ops+loads+2)/width, a_lines*a_l2)` with `ops = u_mn*m*n + u_m*m + u_n*n` and `loads = l_mn*m*n + l_m*m + l_n*n`; masked AVX2 kernels that reload/convert the last vector per column (`mask_col`) pay `u_m`, `l_m` and a mask load per extra column. The uarch parameters are the FP ones; A streaming (`_rb_a_lines`) counts the bytes of one VNNI pack of K per step. Per kernel (from the generated code, then fitted to tile sweeps):

| kernel | u_mn | u_m | u_n | l_mn | l_m | l_n | p_m, p_n | passes | notes |
|---|---|---|---|---|---|---|---|---|---|
| default (FMA/dot: AVX-VNNI, VPDPB*, VDPBF16PS, ...) | 1 | 0 | 0 | 0 | 1 | 1 | | 1 | AVX2: N limit as F32 legacy |
| AVX2 I8 uu/ss emu HSW / ADL | 4 / 2 | 11 | 2 | 2 / 0 | 4 / 2 | 2 | | 0.5 / 2 | HSW N <= 3 (stack copy of A reloaded per column; 6 vs 3 columns 0.75-0.9x) |
| AVX2 I8/I16 emu (< ADL) | 3 / 2 | 0 | 0 | 2 / 1 | 0 | 1 | | 0.25 | VPADDD chain |
| AVX2 BF16 flat | 1 | 2 | 0.3 | 0 | 1 | 1 | | 1 | |
| AVX2 BF16 VNNI emu (< SRF) | 2 | 2 | 1 | 0 | 2 | 2 | | 2 | |
| AVX2 F16 VNNI F16C | 2 | 0 | 0 | 0 | 1 | 1 | 1.3, 1.3 | 2 | conversions/shuffles on one port |
| AVX2 NE-CONVERT BF16 / F16 (SRF) | 2 | 0 | 0.5 / 2 | 0 | 2 | 2 | | 2 | F16 broadcast conversions cost an FMA slot |
| AVX-512 quant (I8xBF16, I4, ...) | 1 | 4 | 0 | 0 | 1 | 1 | | 1 | |
| AVX-512 F16 VNNI F16C | 2 | 4 | 2 | 0 | 2 | 1 | | 1 | 2x6 beats 1x8 1.2x (EMR, Zen5, GNR) |
| AVX-512 BF16 emu | 2 | 2 | 2 | 0 | 2 | 2 | | 2 | |
| AVX-512 I8 uu/ss emu SKX / CLX+ | 4 / 2 | 6 | 2 | 0 | 2 | 2 | | 0.5 / 2 | |

`fsdbcst` (AVX-512 single vector, N up to 28) mirrors the kloop kernel's condition exactly (BF16 VNNI: VL512 CPX/NVL only; a mismatch let VL256 CPX BF16 M=4 N=16 plan 16 columns for the 15-column kernel: wrong results). Tile sweeps of LP kernels: `LIBXSMM_X86_GEMM_RB_PLAN=<rows>x<n>` on shapes `rows x 8n x 64`.

Batch-reduce: address and offset batch-reduce are planned like the strided one (16 batches assumed). Address batch-reduce rewrites the pointer arrays at every M/N step (`advance_m/n` loop over the batch count), modeled as `br_ptr_cost` = 2 cycles per batch and tile.

## Cost model (`libxsmm_generator_gemm_x86_rb_tile_cost`)

Per K step of a tile with `m` vectors and `n` columns: `t_k = max(m*n/fma_ipc, loads/ld_ipc, n*b_shuf, fma_lat/acc_sets, uops/width, a_lines*a_l2)`, plus AREG (`areg_k`, `*areg_f` if m >= 2) or streamed-A (`strm_k`, AVX2 m=4) adjustments. Tile cost `= batches*(K*t_k + br_const) + c_per_acc*m*n + tile_const`.

* `acc_sets` (AVX-512 single vector): 4/2/1 for n < 6 / < 12 / >= 12 if K <= 23 (unrolled) or ACCK, else 1.
* A streaming (`_rb_a_lines`): when A (all batches) exceeds L1 (AVX2 32 KB; AVX-512 40 KB of the 48 KB L1), each tile streams its rows of A per K step from L2: lines = (bytes + 64 - column alignment)/64, at least one line per column for tiles of several columns, at most lda*size/64 (contiguous columns).
* Batch-reduce (strided): count is a runtime value, assumed 16. AVX2/SSE/AVX models scale the K loop by 16 and add `br_const` per batch and tile; the AVX-512 model ranks plans per batch (scaling it lost 9% on EMR).
* Candidates: per core model and `mv` = 1..max_vecs, strips via `_make_strips`, per strip the cheapest layout and N cap (`_strip_best_n`; AREG only if the N block exceeds the legacy limit). Score = max over core models of cost/legacy cost (hybrid ADL/SRF code runs on P and E cores); accepted if < 0.95, else the legacy plan.
* Rules: K=1 on AVX-512 never splits M > VL into single-vector strips (B loaded per FMA; Zen5 0.74x). AVX2 AREG tiles of more than 4 vectors (at most 2 columns) only if one N block covers N.
* K-loop options (`_plan_kopts`): ACCK for single-vector AVX-512 segments if K > 23; C prefetch: K > 23 this tile, 16 <= K <= 23 next M tile, else none. C is always added after the K loop (C late, not a planner option anymore).

Parameters (`_get_uarch`; AVX2 values fitted with `fit_model.py`, others hand-set):

| model | fma_ipc | fma_lat | ld_ipc | width | c_per_acc | areg_k | strm_k | other |
|---|---|---|---|---|---|---|---|---|
| AVX2 P (Raptor Cove; HSW..SKL client) | 1.5 | 4.6 | 2.5 | 3.1 | 0.05 | -0.44 | -0.1 | |
| ADL E (Gracemont) | 1.43 | 4.3 | 1.38 | 6.0 | 0.55 | -0.29 | 0.16 | areg_f 1.13 |
| SRF P (Lion Cove) | 1.36 | 4.9 | 1.38 | 6.0 | 0.0 | -0.29 | -0.06 | |
| SRF E (Skymont/Darkmont) | 1.55 | 4.3 | 1.38 | 6.0 | 0.2 | 0.15 | -0.2 | |
| SSE/AVX (unfitted) | 1.0 | 4.0 | 2.0 | 4.0 | 1.0 | 0 | 0 | fp_uops 2, mask_uops 4 (SSE)/1, SSE F32 b_shuf 1 |
| AVX-512 | 2.0 | 4.0 | 2.0 | 4 (6 SPR+) | 1.5 | 0 | 0 | tile_const 12, max 8 vectors |

All models: `a_l2` 2.5 cycles per line, `br_const` 3 cycles. N limits (`_n_max`): AVX2 legacy 7 / (16-m)/(m+1) / 3 for m=4; AREG (15-m)/m; SSE 7 / 15/(m+1); AVX 7 / 4 / 14/(m+1); AVX-512 single vector 28, VL256 31/(m+1), VL512 (31-m)/m.

## Results (geomean new/main, 0 errors everywhere)

Shape sets (`job.sh bench`, planner + ACCK + CLATE + C prefetch, hot caches):

| part / core | small_mnk SP / DP | mrem SP | square SP | largek SP |
|---|---|---|---|---|
| arl P / E | 1.603 / 1.328, 1.260 / 1.143 | 1.180, 1.044 | 1.183, 1.107 | 1.099, 1.043 |
| lnl P / E | 1.593 / 1.327, 1.259 / 1.143 | 1.176, 1.045 | 1.183, 1.107 | 1.098, 1.043 |
| rpl P / E | 1.550 / 1.303, 1.151 / 1.084 | 1.158, 1.031 | 1.219, 1.042 | 1.099, 1.056 |
| cwf | 1.289 / 1.164 | 1.046 | 1.113 | 1.049 |
| twl | 1.165 / 1.091 | 1.035 | 1.060 | 1.056 |
| emr | 1.132 / 1.104 | 1.051 | 1.066 | 1.063 |
| gnrap | 1.112 / 1.089 | 1.053 | 1.052 | 1.068 |
| zen5 | 1.094 / 1.074 | 1.076 | 1.058 | 1.023 |

Strided batch-reduce cube (`br_sweep.sh`, 1M shapes per precision, final model):

| node | F32 geomean, <0.9, <0.8 | F64 geomean, <0.9, <0.8 |
|---|---|---|
| cwf (Xeon 6990E+) | 1.057, 73, 0 | 1.032, 28, 1 |
| emr (Platinum 8592+) | 1.053, 172, 30 | 1.060, 184, 50 |
| zen5 (Ryzen 9 9950X) | 1.033, 47, 11 | 1.044, 161, 44 |
| emr, `avx512_vl256` | 1.037, 230, 81 | 1.034, 138, 53 |

Cold C (`job.sh coldc`, 512 MB, C prefetch vs none; K=16 next tile / K=64 / K=256 this tile): EMR 1.12/1.34/1.13, GNR 1.07/1.30/1.11, Zen5 1.19/1.51/1.17, CWF 1.39/1.27/1.09, RPL-P 1.13/1.16/1.07, RPL-E 1.24/1.19/1.05; hot cost <= 1%.

Low precision (`bench.sh lp <A,B,COMP,C[,VNNI_A]>`, 132 shapes, base = main with the historic blocking; `LIBXSMM_TARGET` selects the code path; VNNI types are `,1`):

| node, target | BF16 VNNI (C F32 / BF16) | BF16 flat | F16 VNNI | U8xI8 | I8xI8 | U8xU8 | other |
|---|---|---|---|---|---|---|---|
| arl P / E, hsw | 1.053 / 1.050, 1.006 / 1.009 | 1.035, 1.005 | 1.033, 1.023 | 1.014, 1.001 | 1.002, 0.999 | 1.007, 0.999 | |
| rpl P / E, adl | 1.065 / 1.055, 0.990 / 0.997 | 1.033, 0.994 | 1.037, 1.023 | 1.117, 1.026 | 1.026, 1.039 | 1.025, 1.040 | |
| cwf, srf | 1.027 / 1.030 | 1.017 | 1.048 | 1.031 | 1.028 | 1.036 | |
| emr, cpx | 1.030 / 1.028 | 0.999 | 1.001 | 0.999 | 1.000 | 1.000 | I16 1.050, I8xBF16 1.036, BF8 1.009 |
| emr, skx | 0.999 / 1.000 | 1.000 | 1.000 | 0.998 | 1.000 | 0.999 | I16 1.073, I8xBF16 1.018, BF8 1.035 |
| emr, avx512_vl256_cpx | 1.000 / 1.000 | 0.999 | 1.000 | 1.001 | 1.008 | 1.008 | I16 1.015, I8xBF16 1.225 |
| zen5, cpx | 1.017 / 1.026 | 1.002 | 0.996 | 0.993 | 0.999 | 0.999 | I16 1.009, I8xBF16 1.039, BF8 1.006 |
| gnrap, spr | | | 1.000 | | | | F16 C/compute 0.997, I8xF16 (F32 / F16) 1.000 / 0.999 |

AVX-512 kernels change little: the greedy blocking already fills the register file (fsdbcst N up to 28, VL512 (31-m)/m), and most gains come from ACCK (single-vector tiles, K > 23) and emulation kernels with per-vector conversions (I8xBF16 dequantization: M splits). AVX2 gains come from N > 3 (formerly hard-coded) for the emulation kernels: HSW BF16 VNNI 8xN 1.3-1.5x on changed shapes, ADL U8xI8 1.17x.

Address/offset batch-reduce (F32/F64 `lp` set, 16 batches, `PRF_BR`): EMR addrbr SP/DP 1.053/1.017, offsbr 1.060/1.020; Zen5 addrbr 1.037/1.022, offsbr 1.040/1.023; CWF addrbr 1.104/1.062, offsbr 1.103/1.062; RPL P/E addrbr SP 1.161/1.089, DP 1.085/1.065, offsbr SP 1.172/1.093, DP P 1.092.

LP M blocks of up to 8 vectors and the AVX2 wide-AREG rule (strided batch-reduce, `plan_diff.sh` main vs. new over M 1-128 (F16 compute 1-256) x N, K 1-100, then `br_sweep.sh` on the changed shapes only; geomean new/main over the changed shapes, number of changed shapes; 0 errors):

| node, target | F32 | F64 | BF16 VNNI | U8xI8 VNNI | F16 compute (M 129-256) |
|---|---|---|---|---|---|
| zen5, cpx | unchanged | unchanged | 1.210 (16k) | 1.133 (8.4k) | |
| emr, spr | unchanged | unchanged | AMX | AMX | 1.272 (60k) |
| emr, cpx | | | 1.047 (16k) | 1.125 (8.4k) | |
| gnrap, gnr | unchanged | unchanged | AMX | AMX | 1.245 (60k) |
| arl P, srf | 1.159 (2.3k) | 1.106 (0.9k) | 1.080 (211k) | 1.217 (2.2k) | |
| cwf, srf | 1.071 (2.3k) | 1.028 (0.9k) | 1.003 (211k) | 1.047 (2.2k) | |
| rpl P, adl | 0.977 (78) | 0.982 (43) | unchanged | 1.258 (2.2k) | |

N <= 2 gains most (1.2-1.4x, single shapes ~2x); the cube geomean (M <= 100) moves +0.03-0.4%, ARL BF16 +3.1% (35% of its cube changes).

Correctness: `check_sde.sh` with `PRF_VSREF=1` (100 shapes, beta 0/1) natively for hsw/adl/srf (all LP types and F32/F64, nobr/addrbr/offsbr/strdbr) and under SDE for skx/clx/cpx/spr/avx512_vl256(_clx/_cpx)/nvl/avx512_vl256_nvl (16 type tuples) plus addr/offs BR on skx/cpx/avx512_vl256_cpx/nvl: 0 errors; `kernel_test.sh -n 10` (490 tasks) passes; `codegen_check.sh` with the planner off is IDENTICAL to main.

SSE/AVX (planner vs historic, before they became default): SSE +1-4% on P cores and servers, F64 small_mnk ~0.99 with ~55 shapes < 0.9 on E cores; AVX +3-14% on P cores/servers (ARL-P small_mnk SP 1.14, EMR 1.13), E cores 0.98-1.03 with 50-67 shapes < 0.9.

## Findings and lessons (chronological)

* Historic blocking: greedy max M block (AVX2 F32 32, AVX-512 F32 64) plus one remainder; N blocking from the first M block only; SSE/AVX/AVX2 N <= 3, so M <= VL had only 3 FMA chains. Main wins come from more independent accumulators for small M (up to 4x for M < VL) and from per-strip N blocks for M remainders.
* Calibrate on native machines: WSL2 noise is +-6% per shape. Tile model fits: rms log error 0.29-0.33 -> 0.06-0.09. Gracemont: ~1 ymm FMA + 1.4 loads per cycle, AREG with m >= 2 ~13% slower (areg_f instead of forbidding AREG on ADL, which had cost RPL-P 4-8%). Skymont/Darkmont behave like small P cores.
* AVX-512: single-vector tiles need n >= 12 for peak when K > 23; ACCK (sets live across the K loop) gained EMR small_mnk SP 1.011 -> 1.052 (up to 3x), but K = 1..3 lost (0.77x) -> K > 23 only.
* CLATE wins by taking the C load off the FMA chains (small K: 1.3-2.2x), costs throughput-bound tiles at K = 4 (LNL-P up to 0.83x) -> accs < 8 or K >= 16. Numerics documented in `documentation/libxsmm_mm.md`. Later made unconditional for all x86 kernels (all precisions, AMX): `load_C` only zeroes, `store_C` adds C and the column bias; the K = 4 cost and SSE are not re-measured.
* KDISP (displacement addressing of A/B in the K loop): neutral on all parts, removed.
* Batch-reduce cube, round 1: CWF F32 46k / F64 70k shapes < 0.9, EMR/Zen5 1-4k (N <= 2). Cause: A of all batches exceeds L1 and is re-streamed per M tile and N block; M splits and smaller N blocks multiply that traffic (EMR 33x1x61: 0.53x, CWF 99x60x50: N block 2 vs 3, 0.75x). Fix: A streaming term.
* Round 2 leftovers: CWF K=1 large M (N block 2 vs 3 tie: compute model cannot break it), EMR F64 8x2xK (two 4-row tiles each read whole lines), Zen5 K=1 single-vector splits.
* Round 3 (method: plan_diff + head to head on changed shapes only; accept only if faster shapes keep their gains):
  * batch scaling: CWF changed shapes +5.5% (faster ones +4.5%), EMR -9% -> AVX2/SSE/AVX only.
  * one-line floor only for tiles of several columns: single-column ACCK splits win 1.3-1.5x even with A from L2.
  * AVX-512 L1 for A 40 KB (16x1x41 F32 at 42 KB keeps the split; F64 16x2x23 at 47 KB loses it 0.53x); a 32-48 KB ramp lost more on EMR.
  * K=1 single-vector splits: Zen5 0.74x, EMR 0.94x (a 1.6/cycle broadcast load model changed 15-40k plans and lost on EMR).
* All precisions and address/offset batch-reduce (method: `codegen_dump allprec` identity with the planner off, then the LP planner; `bench.sh lp` on the cluster per target; forced-plan tile sweeps on LNL-P for the AVX2 kernels):
  * The first LP model (op counts guessed per kind) lost on AVX-512 F16 VNNI (F16C emulation: 1x8 instead of 2x6, 0.80-0.85x on EMR/Zen5/GNR) and HSW I8 uu/ss (more columns, 0.75-0.9x); counting the generated instructions per kernel fixed both.
  * Latency matters for the emulation kernels: HSW BF16 VNNI emulation chains two FMAs per accumulator per step; N > 3 gives 1.3-1.5x for one-vector tiles (formerly capped at N = 3).
  * Single-port conversions (F16C, NE-CONVERT F16 broadcasts) cap one-vector tiles: modeled as `p_m*m + p_n*n` resp. as FMA-port slots per column.
  * A plan flag that differs from the kernel's own selection is a correctness bug, not a cost problem (VL256 CPX BF16 VNNI is not fsdbcst).
  * ACCK for LP fsdbcst kernels (typed add of the sets): EMR CPX BF16 VNNI +3%, I16 +5-7%, Zen5 BF16 +2%.
  * LNL-P single-shape timings vary by ~10% (code placement); re-measure with forced plans before acting.
* LP M blocks beyond 4 vectors (method: build-time cap of 4 vs. 8 vectors for all kinds, plan_diff + head to head on all partitions, `tiles.py`-style grouping of the ratios by the tile of the new vs. the old plan):
  * FP already used up to 8 (AVX-512) / 7 (AVX2) vectors; versus a 4-vector cap that is worth 1.10-1.21x on the changed F32/F64 shapes.
  * LP 4 -> 8 vectors: AVX-512 BF16/U8xI8 VNNI 1.05-1.21x, F16 compute (M > 128) 1.24-1.27x, AVX2 U8xI8 1.04-1.26x, SRF BF16 ARL 1.08x / CWF 1.00x. SRF F16 VNNI lost (CWF 0.955x, 97x3x26 0.48x: single-port broadcast conversions) and stays at 4.
  * AVX2 FP 5x2 AREG tiles lost against 3x4/3x3 AREG on N > 2 (ARL-P 0.66-0.85x, CWF 0.8x at K <= 23), but won 1.2-1.5x against 4x2/3x2 on N <= 2. Tile sweeps (A in L1) run 5x2, 3x4 and 4x3 at the same speed on ARL-P and CWF: the loss is A re-read from L2 per N block (BR16, A > L1).
  * Failed model fixes: a factor on AREG tiles > 4 vectors (also flips the N <= 2 wins: ARL 0.83-0.86x), a longer Lion Cove FMA latency 8.8 (4x3 legacy over 2x5 AREG, 0.83x), Lion Cove a_l2 5.0 (changes 100k+ plans, CWF F64 0.98x). Kept: wide AREG only with a single N block.

## Open issues

* EMR/VL256 N = 2, K > 23: ACCK M splits into a 4-row tile plus remainder (F64 M=5, VL256 F32 M = 9-11) run at ~0.70x; `LIBXSMM_X86_GEMM_RB_ACCK=0` restores 1.0. Single-column splits win, two-column ones lose; not captured by the model (candidate: no single-vector ACCK M splits for N >= 2 in batch-reduce kernels).
* Zen5 F64 M = 5-8, N = 21-27, K = 2: single-vector splits 0.77x (EMR mixed, 5x22x2 1.21x); the K=1 rule could extend to K=2 at EMR's expense.
* EMR M = 92-98, N = 2, K = 9: ~0.87x (6-vector strip vs 64 + remainder), cause unknown.
* SSE and AVX models are unfitted (E-core losses above): run `job.sh tiles` with `PRF_ISA=sse|avx` and fit; `fit_model.py` models AVX2 tiles (extend `cost()` with fp_uops/b_shuf/mask_uops for SSE/AVX).
* AVX-512 parameters are hand-set; a VL512/VL256 tile sweep fit (n >= 12 behaviour, acc sets) would replace them.
* Batch count assumption (16): batch counts known at dispatch could be passed in the descriptor.
* Zen5 vs. Intel AVX-512 differ (broadcast memory operands); the arch ID does not tell them apart (Zen5 detects as CPX). Also LP: Zen5 U8xI8 VNNI 32x1x64 single-vector split 0.86x (EMR 1.13x).
* LP parameters are fitted on LNL-P (AVX2) and checked on the cluster; AVX-512 tile sweeps of the LP kernels are missing. Mixed-strip plans of large emulation kernels (ADL I8 uu/ss, K=64) vary 0.8-1.0x with code placement.
* ADL BF16 emulation on Gracemont (RPL-E): one-vector tiles peak at 3 columns and slow down beyond (sweep 1x3 33.4, 1x7 26.9 GFLOPS; P-core 59.5 vs 100), M=32/64 with N=4 prefers 4x2 over 2x4 (0.88x). The E model (F32 fit, fma_ipc 1.43) does not see it, so the BF16 rows lose ~1% on RPL-E while RPL-P gains 3-6.5%. A Gracemont LP model (ymm FMA 1/cycle, superlinear per-column cost ~0.1 n^2 cycles, no per-vector cost) would follow the worst-core policy of the FP planner but gives up the P-core gains of 1xN tiles (1.4-1.7x); decide the hybrid policy (worst core vs. geomean) before changing it. Sweeps: `rb_lp/sweeps/rpl_adl`, `cwf_srf` on the cluster (forced plans `rows x 8n x 64`).
* AVX2 I8xF16/I8xBF16 have no JIT kernel (reference fallback, exit 254), so they are not covered.
* LP 8-vector blocks: CWF BF16 VNNI M 97-128 0.96x (ARL 1.04x on the same srf code; 5x2 vs 4x3 legacy tiles); AVX-512 LP N = 1, M ~ 120, K = 14-28 0.72-0.8x on Zen5/EMR (a few hundred shapes); RPL F32/F64 121 shapes ~0.98x from the wide-AREG rule (adl target); validated with strided batch-reduce only (plain GEMM, beta = 0, address/offset batch-reduce not separately exercised).

# AArch64 Register Blocking Planner

Port of the planner to the AArch64 GEMM kernels: ASIMD (Apple M1/M4 target `appl_m1`, generic Armv8, and F32/F64 on Neoverse V2, which runs the ASIMD kernel), SVE128 (Neoverse V2/Grace), SVE256 (Neoverse V1/Graviton3), SVE512 (A64FX target; uses the V1 model, B stays a broadcast from memory). Precisions: F32, F64, BF16 (BFMMLA default, BFDOT with `LIBXSMM_AARCH64_USE_BFDOT=1`), I8 (SMMLA default on SVE, SDOT/USDOT with `LIBXSMM_AARCH64_USE_I8DOT=1`; ASIMD SDOT kernel on Apple). Apple M4 runs SME by default; its ASIMD path is measured with `LIBXSMM_TARGET=appl_m1`.

## Code map (AArch64)

* `src/generator_gemm_aarch64_regblock.{c,h}`: plan types (passes x M segments as on x86), legacy plan (`_plan_legacy`: the historic greedy M blocking incl. the MMLA 16/32-row rules and the N blocking, byte-identical code), kernel capabilities (`_get_kcaps`: kinds ASIMD, SVE, ADOT, MMLA; register formula, ops/loads/chains per A unit and B column), core models (`_get_uarch`), cost (`_tile_cost`, `_plan_cost`), planner (`_plan_create`), `_move_ptrs`, `_plan_print`.
* `src/generator_gemm_aarch64.c`: driver iterates the plan (passes, segments), configuration re-initialized per segment (masks for the segment's M); layout per segment. IADDR layout (`rb_layout` 1): SVE kernel loads A with immediate `MUL VL` offsets and B with `LD1RW/LD1RD` immediate offsets (or one `ADD` from the base per column) instead of the historic pointer-increment chains; ASIMD dot kernel addresses B from the base. MMLA_PACK layout (2): register map of the BFMMLA/SMMLA kernel packed by `libxsmm_generator_mmla_c_regs_aarch64_sve` (B 0..2p-1, A pair below C, C from the top), up to 14 columns; A and B without increment chains (A: `LD1D` with `MUL VL` offsets, the second K block from x14 = A + lda*8; B: per column from the B pointer by immediate or one `ADD` into x12/x15; two K blocks per column from one `LD1RQD` split by `TRN1/TRN2` instead of two `LD1RD` and `ZIP1`; BF16 on Neoverse V2 keeps the historic increments, see Findings).
* Environment: `LIBXSMM_AARCH64_GEMM_REGBLOCK=0` (historic blocking and code), `LIBXSMM_AARCH64_GEMM_RB_PLAN=<rows>x<n>[,<n2>]`, `LIBXSMM_AARCH64_GEMM_RB_VERBOSE=1` (plan per kernel, flags `i` IADDR, `p` MMLA_PACK), `=2` also prints the candidates (cost relative to the legacy plan).
* Not planned: transposed A/B, VNNI B/C, address batch-reduce, runtime LDs, fusion, stack transforms, SME.

## Cost model (AArch64)

Per microkernel step (one K pack) of a tile with m units (vectors; MMLA: 4 rows SVE128, 8 rows SVE256) and n columns:
`t = max(fma/fma_ipc, A loads/ld_ipc + B loads/ld_b, fma_lat, chain*add_lat, ops/width, a_lines*a_l2)`; MMLA replaces the first term by `mmla_acc*accs + mmla_m*m + mmla_n*n` (MMLAs, zips and A loads do not overlap; fitted to tile sweeps of the MMLA_PACK code) and `fma_lat` by `mmla_lat`; no one-line floor for the A lines of MMLA tiles. Tile cost `= batches*(steps*t + br_const) + c_per_acc*accs + tile_const`, batches = 16 for batch-reduce.

* B re-read: if the plan has more than one M tile and A+B of all batches exceed L1, the B loads of every tile come from L2 (`ld_b = ld_l2`; V1 F32 32x15x96 BR16: 16-row tiles 0.68x, 8-row 0.44x of one 32-row tile).
* A streaming: as on x86 (`_rb_a_lines`, A of all batches above `l1_bytes`), lines per step times `a_l2`.
* MMLA N blocking: blocks of the cap and the remainder (column pairs; odd blocks only as remainder), not equalized (V1 BF16 2x7 tiles take longer than 2x8).
* Candidates mv = 1..max_vecs (ASIMD/ADOT/MMLA 4, SVE 8); accepted if cost < 0.95 of the legacy plan, else the legacy plan with the planner's layout.

| model | fma_ipc | fma_lat | ld_ipc | ld_l2 | width | mmla acc/m/n, lat | l1_bytes (A) | a_l2 | line |
|---|---|---|---|---|---|---|---|---|---|
| Neoverse V2 (Grace; SVE128, ASIMD F32/F64) | 4 | 2.25 | 2 | 1.0 | 5 | 0.25/1.05/0.385, 5 | 48 KB | 4 | 64 |
| Neoverse V1 (SVE256, SVE512) | 2 | 2.5 | 1.5 | 0.7 | 5 | 0.39/0.85/0.33, 3 | 48 KB | 5 | 64 |
| Apple M1/M4 (ASIMD) | 4 | 4 | 1.5 | 1.0 | 5 | | 96 KB | 3 | 128 |

All: `c_per_acc` 1.5, `tile_const` 15, `br_const` 3, `mask_ops` 2, `l1_total` 64 KB (Apple 128 KB). ASIMD: B offsets of more than 6 columns cost 0.25 ops per column for F32 and nothing for F64 (Grace F64 2x18x98: 9 columns 1.2x faster than 6; F32 without the cost lost 3% on the changed half of the cube). SVE128 BFMMLA on Neoverse V2 r0p0 or an unknown host (historic increments): `u_m` 1, one chain step per A unit and B column.

## Results (AArch64)

Strided batch-reduce cube (`br_sweep.sh`, M, N, K 1..100, final model; BF16/I8: K a multiple of the pack, A in VNNI format), geomean new/main, shapes < 0.9, < 0.8, 0 errors everywhere:

| machine | F32 | F64 | BF16 MMLA | I8 MMLA | BF16 DOT | I8 DOT |
|---|---|---|---|---|---|---|
| Graviton3 (Neoverse V1, SVE256) | 1.073, 22, 0 | 1.038, 15, 0 | 1.049, 173, 0 | 1.053, 12, 0 | 1.087, 1, 0 | 1.092, 7, 0 |
| Grace (Neoverse V2, ASIMD/SVE128) | 1.024, 491, 9 | 1.010, 815, 5 | 1.014, 1, 0 | 1.127, 11, 0 | 1.179, 209, 0 | 1.198, 8, 0 |
| Apple M1 (ASIMD, 3 rounds) | 1.056, 569, 75 | 1.037, 2003, 259 | | | | 1.023, 88, 0 |
| Apple M4 (`appl_m1` target, 3 rounds) | 1.053, 102, 1 | 1.034, 745, 2 | | | | 1.068, 6, 0 |

Apple: unpinned and noisy (identical plans vary 51-78 GFLOPS).

Kernel tests (`kernel_test.sh`): Graviton3 4901 tasks (771 validated, others reference-only), Grace 4901 (683 validated); 0 errors. `codegen_check.sh "" a64` with the planner off: IDENTICAL to main (1.53M kernels); with the planner on, no new generation errors on any AArch64 target (incl. A64FX/SVE512, not executed).

## Findings (AArch64)

* Historic SVE kernel: B pointer increment chain per column; K=1 one-vector tiles at 0.52x with more columns (v1) -> IADDR layout.
* A of all batches from L2 is re-streamed per N block: V1 F64 84x5x15 with 7-vector strips 0.6x -> a_l2 5 on V1.
* A B-lines-from-L2 term (v3) penalized the legacy plans wrongly (gvt3 F64 M=88 0.65x, Grace F64 37k shapes < 0.9); replaced by the B re-read rule (v6): V1 tails 1592/7624 -> 22/15 shapes < 0.9 for -0.3% geomean.
* Grace a_l2 2 (fits 18x1x44: 16+2 rows at 4.5 cycles per step) lost 3% on half of the F32 cube (h2h) -> kept 4; a sequential-A discount (whole-column tiles 2 cycles per line) lost 4% on V1 F32 -> dropped.
* BFMMLA/SMMLA: wide packed tiles gain little (V1 BF16 1x12 200 vs 1x6 191 GFLOPS); 4x6 is the best tile (273 BF16, 563 I8); odd n costs (2x7 204 vs 2x8 244). Pair-wise N blocks plus the additive MMLA cost: changed shapes +2.6% (BF16) / +2.4% (I8) on V1 (shapes < 0.9 703 -> 81, 460 -> 26), +1.1% / +1.5% on Grace.
* MMLA direct addressing (A/B pointer chains removed, `LD1RQD`+`TRN` for two K blocks): V1 tiles up to 1.3x (one or two columns, one unit per K step), peak tiles unchanged (4x6 BF16 273, I8 569 GFLOPS); cube vs. the chained code: V1 BF16 1.031, I8 1.039, Grace I8 1.117 (BF16 1.072, not on Neoverse V2 r0p0, see below). Refit per core (V1 per A unit 1.25 -> 0.85 cycles); A lines of MMLA tiles without the one-line floor (V1 BF16 37x2x92: 32+5 rows 1.2x faster than 24+13). An MMLA A-stream discount (a_l2 x0.6) lost 2.4% (h2h) -> dropped. Grace tile fits of the MMLA code (BFMMLA throughput-bound, 0.37 cycles per accumulator) chose 12+6 instead of 16+2 rows and lost 4.5% on the changed BF16 shapes -> Grace keeps the earlier set.
* Grace BFMMLA with B loads that do not wait for pointer increments (offset batch-reduce only): rare wrong results (max. error ~0.005, about 1 in 70 runs of BF16 96x90x56 with 64 concurrent processes on either node; non-deterministic, the generated code differs from the historic one only in the B addresses). Not seen with SMMLA, BFDOT, strided/address batch-reduce, on Neoverse V1 (0/256000 kernel-test runs under the same load), or on Cortex-A720/A520 (Orion O6, detected as Neoverse V2, same SVE128 code: 0/192000 kernel-test runs with 24 concurrent copies on 12 cores, 0/4800 runs of 96x90x56); A offsets alone were clean (0/3840) but their plan-model change lost 11% on 5.9k BF16 shapes. BF16 on SVE128 therefore keeps the historic MMLA code (chained A/B, cost with chains) if the host is Neoverse V2 r0p0 (MIDR_EL1 0x410fd4f0, Grace) or its MIDR is unknown (no HWCAP_CPUID, cross-generation); other hosts (Graviton4 r0p1, Cortex-A720) use direct addressing (BF16 cube vs. the historic code: Graviton4 1.070, none < 0.95, vs. main 1.080; Orion O6 on the A720 cores 1.024, 2 < 0.9; 0 wrong results in 15.8G repro calls, kernel tests max. error 0); stress test: 32 concurrent copies of `kernel_test/mmla_bf16f32gemm_nn_*.slurm` (Grace with A offsets: 0/256000). Repeating one kernel in a loop (offset BR, 5 batches, bitwise vs. the first result) shows the historic code of main fails as well, only less often: BF16 96x90x56 on Grace about 1 in 20k-200k calls (direct B addresses: 1 in 50, plus A offsets: 1 in 8). Wrong results cover a few BFMMLA 2x2 outputs of one tile (one or two column pairs, several A units), also with small-integer inputs (exact arithmetic), so some BFMMLAs consume a wrong B operand. Only if B columns are not cache-line aligned (ldb*2 = 80, 96, 112, 144, 240 bytes fail; 64, 128 do not); SMMLA with the same layout, BFDOT, Neoverse V1 and Cortex-A720 are clean; independent of signals and system load. Likely a Neoverse V2 BFMMLA erratum (open). Grace nodes: MIDR 0x410fd4f0 (r0p0), REVIDR 0x1 (no other revision available; IMP_CPUACTLR*_EL1 not readable without root). Isolation (64 processes x 8-30 s per variant): swapping Zn/Zm and the ASIMD encoding of BFMMLA still fail; NOPs barely help, a B prefetch 3x; independent vector instructions per K step (8 EOR on a dead register, before or after the B loads) gave 0 wrong results in ~480M calls over 7 shapes, while the same code without them failed at 1e-8 to 2e-1. Aligned B columns reduce but do not remove it (2 in 61M). Graviton4 (c8gn.metal, Neoverse V2 r0p1, MIDR 0x410fd4f1, REVIDR 0x17): 0 wrong results in 1.4G calls over 5 shapes, for main's code and for direct A+B addressing (which fails in 1 of 8 calls on Grace r0p0), so the hazard is specific to the r0p0 parts (or fixed by a REVIDR-listed erratum fix). This matches Arm erratum 4442141 (Neoverse V2 SDEN-2332927 issue 13, 2026-06-25: "Vector Register File contents might be corrupted", 4x128 vector unit configurations, r0p0-r0p2 open, workaround CPUACTLR3_EL1[23]=1 set by firmware): Graviton4 firmware presumably sets the bit, the Grace BIOS (ES429NMS.103, 2026-05-22) predates the notice. Read as root on Grace: CPUACTLR3_EL1 = 0x0400800000000000 on all 72 cores (bit 23 clear); writing it from the kernel (EL2) hangs the node, so only a firmware update helps. A Grace-only filler (8 EORs on the dead B register per K step, chosen by MIDR) gave 0 wrong results in 535M + 22.4G calls (without: 216 in 7.2M, 4 in 33.4G) but cost the BF16 cube 0.558x vs. main (the EORs form a loop-carried chain), 0.76x of BFDOT (VNNI2 layout); unfixed MMLA is 1.36x BFDOT. Not adopted: Grace keeps BFMMLA (VNNI4) until the firmware sets the bit.
* Same plan, different speed: code placement changes single shapes by up to 13% (V1 F32 25x7x32 55 vs 63 GFLOPS); Apple timings vary more (identical plans 51-78 GFLOPS): rerun suspects.

## Open issues (AArch64)

* V1 F32 M=66/67, N <= 2, K 24-34 (~0.88x, 20 shapes): two-pass N=1 plans (40+27 rows) slower than either strip alone.
* Grace F32 M=17/18/82 with small N (12-row main blocks instead of 16 + remainder, ~0.8x): the A-line term over-weights 16-row tiles; a_l2 2 fixes them but loses elsewhere.
* V1 BF16 M=33-37, N <= 3, K > 80 (~0.85x): 24-row main blocks instead of 32 + remainder (A from L2; the A-line term prefers smaller tiles).
* Grace BFMMLA: wrong results also with main's code (Findings) until the firmware sets CPUACTLR3_EL1[23]; afterwards Grace could use the direct-address code (7% faster, cube).
* ASIMD BF16 GEMM does not exist (BF16 on Apple not covered); SME kernels (M4) are not planned.
