# Proposal: LIBXSMM performance-regression CI (single core, 1054 cases, 7 partitions)

Status: **reviewed** (decisions in section 9). Phase 0 is implemented: [scripts/tool_perf.txt](../tool_perf.txt) (cases), [scripts/tool_perf.sh](../tool_perf.sh) / [scripts/tool_perf.py](../tool_perf.py) (runner), [.github/workflows/libxsmm-perf.yml](../../.github/workflows/libxsmm-perf.yml) with [.github/scripts/perf.sh](../../.github/scripts/perf.sh) (GitHub Actions on the self-hosted `pcl-tiergarten` runner, Slurm). Phase 1 is implemented in [scripts/perf](.) (aggregation, publishing, dashboard).

## 1. Goals

* Detect performance regressions on every commit (main and branches) before they reach a release.
* Run the same 1054 test IDs on `arl adl cwf emr gnrap zen5 gb300` (single core, exclusive node), so that a test ID can be followed over time, across branches, and across hardware.
* Publish every result keyed by git SHA and show it on a static GitHub Pages dashboard (trend, heat map, branch-vs-branch comparison).

`cwf` is Clearwater Forest (as in the existing pipelines, `LIBXSMM_TARGET=srf`). Partition names and node features were not verified from this workstation because it has no Slurm client.

## 2. What the JIT does per partition (basis for case selection)

Derived from `libxsmm_generator_gemm_sse_avx_avx2_avx512_get_m_blocking()` / `..._get_max_n_blocking()` in [src/generator_gemm_sse_avx_avx2_avx512.c](../../src/generator_gemm_sse_avx_avx2_avx512.c), `libxsmm_generator_gemm_aarch64_get_initial_m_blocking()` / `..._setup_n_blocking()` in [src/generator_gemm_common_aarch64.c](../../src/generator_gemm_common_aarch64.c), the AMX tile blocking in [src/generator_gemm_amx.c](../../src/generator_gemm_amx.c), and CPUID detection in [src/libxsmm_cpuid_x86.c](../../src/libxsmm_cpuid_x86.c).

| Partition | Core | LIBXSMM arch (CPUID) | Relevant ISA path |
|---|---|---|---|
| adl | Golden Cove P-core | `adl` (AVX2_ADL) | AVX2 + AVX-VNNI (u8·s8); BF16/FP16/s8·s8 are emulated |
| arl | Lion Cove P-core | `srf` (AVX2_SRF) | AVX2 + AVX-VNNI-INT8 + AVX-NE-CONVERT |
| cwf | Darkmont E-core | `srf` (AVX2_SRF) | same as arl |
| emr | Raptor Cove | `spr` | AVX-512, AVX512-FP16, AMX-BF16/INT8 |
| gnrap | Redwood Cove | `gnr` | as emr + AMX-FP16 |
| zen5 | Zen 5 | `cpx` | AVX-512 + BF16 + VNNI, no AMX, no AVX512-FP16 |
| gb300 | Grace / Neoverse V2 | `neov2` | SVE2-128 / ASIMD, BFMMLA, I8MM (SMMLA/USMMLA) |

Maximum register block (M×N of C held in registers):

| ISA | FP32 | FP64 | 16-bit/8-bit → F32/I32 | Rule in code |
|---|---|---|---|---|
| AVX2 (16 ymm) | **32×3** | **16×3** | 32×3 | max_n = 3; `4·3 acc + 3 B-bcst + 1 A ≤ 16` |
| AVX-512 (32 zmm) | **64×6**, or **16×28** | **32×6**, or **8×28** | 64×6 (C=F32), 128×6 (FP16 comp.) | max_n = 28, reduced while `m_vecs·n + m_vecs + 1 > 32` |
| SVE128 / NEON (32 v) | **16×6** | **8×6** | 16×6 (MMLA m=16) | `m_vecs·n + m_vecs + 1 ≤ 32` |
| AMX | 2×2 tiles → **32×32** | – | K%32 (BF16/FP16), K%64 (I8) | m,n = largest divisor ≤ 32 |

Key observation: **M=64, N=6 (FP32) and M=32, N=6 (FP64) are full-block shapes on all three vector ISAs** (64 = 2·32 = 4·16 and 6 = 2·3). These are the "peak probe" cases. Each ISA also gets its exact native block, so that the dashboard can show register-blocking efficiency per partition.

## 3. Test cases (100 + 400 register-blocking cases)

Common settings: `alpha=1`; tight leading dimensions (lda=M, ldb=K, ldc=M) unless noted; NN layout unless noted; 16-bit and 8-bit A use VNNI format (`vnni_a=1`) unless the case is marked *flat*; β=1 unless noted; `nopf`. "strd/addr/offs n" means the stride, address, or offset batch-reduce type with a BR count of n.

Most GEMM cases use the existing single-size CLI of `samples/xgemm/gemm_kernel`, so phase 0 needs no new benchmark code:
`gemm_kernel A B COMP C M N K lda ldb ldc alpha beta 0 0 tA tB vA vB vC nopf {nobr|strdbr|addrbr|offsbr|spmm} {br|spfrac} 1 REPS 0 [binop unop]`

### 3.1 FP32 — `F32_F32_F32_F32` (28, plus 315 register-blocking cases, see 3.9)

| ID | M×N×K | Variant | Why |
|---|---|---|---|
| F32-01 | 64×6×64 | – | **Peak probe:** 4×6 zmm (AVX-512), 2×(32×3) AVX2, 4×(16×6) SVE128; L1-resident |
| F32-02 | 64×6×256 | – | same block, A = 64 KiB > L1 → A streams from L2 |
| F32-03 | 32×3×64 | – | exact AVX2 block |
| F32-04 | 16×6×64 | – | exact SVE128/NEON block |
| F32-05 | 16×28×64 | – | largest N block on AVX-512 (1 zmm × 28 acc) |
| F32-06 | 64×24×64 | – | N loop over 4 full blocks |
| F32-07 | 16×16×16 | – | square, 1 zmm/2 ymm/4 v |
| F32-08 | 32×32×32 | – | square, multiple of all SIMD widths |
| F32-09 | 48×48×48 | – | 3-zmm M block, equalized N blocking |
| F32-10 | 64×64×64 | – | square |
| F32-11 | 96×96×96 | – | M loop (64+32) |
| F32-12 | 128×128×128 | – | A/B 64 KiB each |
| F32-13 | 256×256×256 | – | large; L2; M/N loops; stack scratch |
| F32-14 | 23×23×23 | – | CP2K classic; masking on all ISAs |
| F32-15 | 13×13×13 | – | small odd |
| F32-16 | 63×63×63 | – | largest remainders (15/7/3 lanes masked) |
| F32-17 | 4×4×4 | – | call/prologue overhead |
| F32-18 | 8×8×8 | – | call overhead, 1 ymm |
| F32-19 | 56×9×56 | – | EDGE/SeisSol shape |
| F32-20 | 64×64×64 | TN | inner-product path (trans A) |
| F32-21 | 64×64×64 | NT | trans B |
| F32-22 | 64×64×64 | TT | both |
| F32-23 | 64×64×64 | β=0 | C store-only path |
| F32-24 | 64×6×64 | strd 16 | peak block + BR loop |
| F32-25 | 32×32×32 | strd 32 | DL-style BR |
| F32-26 | 32×32×32 | addr 32 | pointer-array BR |
| F32-27 | 32×32×32 | offs 32 | offset BR |
| F32-28 | 64×64×64 | colbias + ReLU (binop 1, unop 1) | fused epilogue |

### 3.2 FP64 — `F64_F64_F64_F64` (14, plus 85 register-blocking cases, see 3.9)

| ID | M×N×K | Variant | Why |
|---|---|---|---|
| F64-01 | 32×6×64 | – | **Peak probe:** 4×6 zmm, 2×(16×3) AVX2, 4×(8×6) SVE128 |
| F64-02 | 16×3×64 | – | exact AVX2 block |
| F64-03 | 8×6×64 | – | exact SVE128 block |
| F64-04 | 8×28×64 | – | largest N block on AVX-512 |
| F64-05 | 32×32×32 | – | square |
| F64-06 | 64×64×64 | – | square |
| F64-07 | 128×128×128 | – | A = 128 KiB, L2 |
| F64-08 | 23×23×23 | – | CP2K |
| F64-09 | 9×9×9 | – | spectral elements (p=8) |
| F64-10 | 56×9×56 | – | EDGE (from `kernel_appsizes.sh`) |
| F64-11 | 35×9×35 | – | EDGE, remainder |
| F64-12 | 75×5×147 | – | SU2, skinny N |
| F64-13 | 64×64×64 | TN | trans A |
| F64-14 | 32×32×32 | strd 16 | BR |

### 3.3 BF16 / BF32 (19)

| ID | Prec | M×N×K | Variant | Why |
|---|---|---|---|---|
| B16-01 | BF16_BF16_F32_F32 | 32×32×32 | – | one AMX 2×2 tile block (emr/gnrap) |
| B16-02 | BF16_BF16_F32_F32 | 32×32×64 | – | 2 TDPBF16PS per tile |
| B16-03 | BF16_BF16_F32_F32 | 64×6×64 | – | AVX512-BF16 block (zen5) |
| B16-04 | BF16_BF16_F32_F32 | 32×3×64 | – | AVX2 block (arl/cwf NE-CONVERT, adl emulated) |
| B16-05 | BF16_BF16_F32_F32 | 16×6×64 | – | BFMMLA m=16 (gb300) |
| B16-06 | BF16_BF16_F32_F32 | 64×64×64 | – | square |
| B16-07 | BF16_BF16_F32_BF16 | 64×64×64 | – | BF16 output conversion |
| B16-08 | BF16_BF16_F32_BF16 | 128×128×128 | – | square |
| B16-09 | BF16_BF16_F32_BF16 | 256×256×256 | – | large |
| B16-10 | BF16_BF16_F32_BF16 | 32×32×32 | strd 32, β=0 | **canonical DL (MLP/conv) block** |
| B16-11 | BF16_BF16_F32_BF16 | 32×32×32 | strd 64, β=0 | long BR, A = 128 KiB |
| B16-12 | BF16_BF16_F32_BF16 | 64×64×64 | strd 8, β=0 | larger blocks |
| B16-13 | BF16_BF16_F32_BF16 | 32×32×32 | addr 32, β=0 | pointer BR |
| B16-14 | BF16_BF16_F32_BF16 | 32×32×32 | offs 32, β=0 | offset BR |
| B16-15 | BF16_BF16_F32_BF16 | 64×32×64 | strd 16, β=0, colbias + ReLU-bitmask (1/2) | fused forward pass |
| B16-16 | BF16_BF16_F32_F32 | 64×64×64 | *flat* (vnni_a=0) | flat path / inline VNNI transform |
| B16-17 | BF16_BF16_F32_F32 | 31×31×32 | – | tile and lane remainders |
| B16-18 | BF16_BF16_F32_F32 | 512×1×512 | – | GEMV / LLM decode, A = 512 KiB |
| B16-19 | BF32_BF32_F32_F32 | 64×64×64 | – | FP32 via BF16 (AMX) |

### 3.4 FP16 (6)

| ID | Prec | M×N×K | Variant | Why |
|---|---|---|---|---|
| F16-01 | F16_F16_F32_F32 | 32×32×32 | – | AMX-FP16 (gnrap) |
| F16-02 | F16_F16_F32_F32 | 64×6×64 | – | convert+FMA block (AVX-512/NE-CONVERT) |
| F16-03 | F16_F16_F32_F16 | 32×32×32 | strd 32, β=0 | DL block |
| F16-04 | F16_F16_F16_F16 | 128×6×64 | – | AVX512-FP16 compute block (4 zmm × 32 lanes); FP16 FMLA on gb300 |
| F16-05 | F16_F16_F32_F32 | 64×64×64 | *flat* | flat path |
| F16-06 | F16_F16_F32_F32 | 31×31×32 | – | remainders |

### 3.5 INT8 (10)

| ID | Prec | M×N×K | Variant | Why |
|---|---|---|---|---|
| I8-01 | U8_I8_I32_I32 | 32×32×64 | – | AMX 2×2 tiles, K = 64 |
| I8-02 | U8_I8_I32_I32 | 64×6×64 | – | AVX512-VNNI block (zen5) |
| I8-03 | U8_I8_I32_I32 | 32×3×64 | – | AVX-VNNI block (adl/arl/cwf) |
| I8-04 | U8_I8_I32_I32 | 16×6×64 | – | USMMLA m=16 (gb300) |
| I8-05 | U8_I8_I32_I32 | 64×64×64 | – | square |
| I8-06 | U8_I8_I32_I32 | 256×256×256 | – | large |
| I8-07 | U8_I8_I32_I32 | 32×32×64 | strd 32, β=0 | quantized DL block |
| I8-08 | U8_I8_I32_F32 | 64×64×128 | – | dequantizing epilogue |
| I8-09 | I8_I8_I32_I32 | 64×64×64 | – | s8·s8 (VNNI-INT8, AMX, SMMLA; emulated on adl/zen5) |
| I8-10 | U8_U8_I32_I32 | 64×64×64 | – | u8·u8 |

### 3.6 Low-bit / LLM quantization (8)

No partition has native FP8, so these cases mainly track the conversion paths.

| ID | Prec | M×N×K | Why |
|---|---|---|---|
| LP-01 | BF8_BF8_F32_F32 | 64×64×64 | FP8 E5M2 |
| LP-02 | HF8_HF8_F32_F32 | 64×64×64 | FP8 E4M3 |
| LP-03 | HF8_BF16_F32_BF16 | 64×32×64 | FP8 weights × BF16 activations |
| LP-04 | I8_F16_F32_F16 | 64×16×256 | W8A16 |
| LP-05 | I4_F16_F32_F16 | 64×16×256 | W4A16 with zero point |
| LP-06 | U4_U8_I32_I32 | 64×16×256 | W4A8 integer |
| LP-07 | MXFP4_BF16_F32_F32 | 64×4×512 | MXFP4 decode (N block 4) |
| LP-08 | MXFP4_I8_I32_F32 | 64×4×512 | MXFP4 W4A8 |

### 3.7 Sparse (4)

| ID | Tool | Prec | Shape | Variant |
|---|---|---|---|---|
| SP-01 | gemm_kernel `spmm` | F32 | 64×16×256 | 50 % sparse A (bitmask) |
| SP-02 | gemm_kernel `spmm` | BF16_BF16_F32_BF16 | 64×16×256 | 80 % sparse A |
| SP-03 | xgemm_sparse `spmm_kernel` | BF16 | 64×512×512 | BCSC bk=bn=16, 90 %, VNNI A/B, trB |
| SP-04 | xgemm_sparse `spmm_kernel` | U8_I8_I32 | 64×512×512 | BCSC bk=bn=16, 90 % |

### 3.8 Non-GEMM TPPs and infrastructure (11)

| ID | Sample | Case | Note |
|---|---|---|---|
| T-01 | eltwise_unary_reduce | row reduce (sum) F32, 64×1024 | already timed |
| T-02 | eltwise_unary_reduce | column reduce BF16, 64×1024 | already timed |
| T-03 | eltwise_unary_gather_scatter | row gather F32 (embedding) | already timed |
| T-04 | equation_layernorm | F32 | already timed |
| T-05 | equation_layernorm | BF16 | already timed |
| T-06 | equation_softmax | F32 | already timed |
| T-07 | equation_softmax | BF16 | already timed |
| T-08 | eltwise_unary_transform | VNNI2 pack BF16, 64×64 | **needs a timing loop** |
| T-09 | eltwise_unary_transform | transpose F32, 64×64 | **needs a timing loop** |
| T-10 | eltwise_unary_simple | GELU fwd BF16, 64×1024 | **needs a timing loop** |
| X-01 | utilities/dispatch | cached kernel lookup latency | code registry |

### 3.9 Register blocking, FP32/FP64 (400)

The 100 cases above probe a few register blocks per ISA. The register blocking of the outer-product F32/F64 kernels (PR #1139: blocking planner, C added after the K loop, C prefetch) changes the code of many more shapes, mostly small or with M/N remainders. These 400 cases cover them. They come from the sweeps of that PR: the small_mnk (768 shapes), mrem, square, and largek sets, run on `arl lnl rpl cwf twl emr gnrap zen5` (P and E core on hybrid parts), new code vs main.

* **Selection:** per set and precision, half of the cases are the shapes with the lowest minimum speedup over all partitions and cores (regression watch), the other half the shapes with the largest geomean speedup. Shapes already in sections 3.1/3.2 are skipped.
* **Variants:** transposed B (NT), beta=0, and strided batch-reduce (8) of a subset, and K around the unrolling threshold of the K loop (16, 23, 24, 64).
* **IDs:** `F32-29`..`F32-343` and `F64-15`..`F64-99`, i.e., they belong to the FP32 and FP64 groups; the manifest lists them after the cases of 3.1 and 3.2, with a comment line per kind of shape.

| Kind | Cases | Shapes |
|---|---|---|
| FP32 small M/N/K, NN, beta=1 | 120 | M, N 1–64, K 4/16/64 |
| FP32 M remainders, NN, beta=1 | 40 | M 1–80, N 24, K 32 |
| FP32 square, NN, beta=1 | 30 | n×n×n |
| FP32 large K, NN, beta=1 | 30 | M 16–80, N 4–32, K 256–2048 |
| FP32 transposed B | 30 | from the small/remainder groups |
| FP32 beta=0 | 30 | from the small/remainder groups |
| FP32 strided batch-reduce (8) | 20 | from the remainder group |
| FP32 K threshold | 15 | M 17–72, N 4–13, K 16/23/24/64 |
| FP64 small M/N/K, NN, beta=1 | 60 | M, N 1–64, K 4/16/64 |
| FP64 large K, transposed B, beta=0 | 25 | from the FP32 large-K and FP64 small groups |

### 3.10 Full register blocks and coverage, FP32/FP64 (320)

The selection of 3.9 favors extreme shapes (38 % of the FP64 and 25 % of the FP32 cases have K=4). These cases add the full register blocks (4 vector registers in M times 6 columns in N on AVX-512, 4 times 3 on AVX2) and their multiples, the K values between and beyond the small cases, and the FP64 counterparts of the FP32 sections of 3.9. IDs: `F32-344`..`F32-468` and `F64-100`..`F64-294`; shapes already listed are skipped.

| Kind | Cases | Shapes |
|---|---|---|
| FP32 full register blocks, NN, beta=1 | 54 | 64×6, 128×6, 64×12, 128×12, 64×24 (AVX-512); 32×3, 64×3, 32×6, 32×12, 96×9 (AVX2); K 4–256 |
| FP32 full register blocks, NT, beta=0, strided BR (8) | 24 | 64×6, 128×12, 32×3, 32×12; K 4/64 |
| FP32 K=8/12 | 23 | small shapes of 3.9 |
| FP32 medium K | 24 | M 13–80, N 6–24, K 48/96/128 |
| FP64 full register blocks, NN, beta=1 | 57 | 32×6, 64×6, 32×12, 64×12, 32×24 (AVX-512); 16×3, 32×3, 16×6, 16×12, 48×9 (AVX2); K 4–256 |
| FP64 full register blocks, NT, beta=0, strided BR (8) | 24 | 32×6, 64×12, 16×3, 16×12; K 4/64 |
| FP64 K=8/12 | 24 | small shapes of 3.9 |
| FP64 M remainders, NN, beta=1 | 24 | M 1–45, N 24, K 32 |
| FP64 square, NN, beta=1 | 20 | n×n×n, n 2–30 |
| FP64 transposed B, beta=0, strided BR (8) | 30 | from the remainder group |
| FP64 K threshold | 16 | M 12–40, N 4–13, K 16/23/24/64 |

### 3.11 AMX layouts and batch-reduce counts (234)

AMX kernels of BF16 (F32 and BF16 C), U8·I8→I32, I8·I8→F32 (dequantizing), BF8 and HF8 (F32 C), M=N 32 and 64, K=32 (BF16) and K=64 (8-bit). Whether C is loaded into the tiles or added by the tile stores depends on the BR count (see the AMX entry in `samples/xgemm/perf_regression/NOTES.md`), hence the BR sweep. IDs: `B16-20`..`B16-110`, `I8-11`..`I8-61`, `LP-09`..`LP-100`.

| Kind | BR counts | Note |
|---|---|---|
| A VNNI, B normal, beta=1 | 1, 2, 4, 8, 16, 24, 32, 64 | native AMX layout |
| A VNNI, B normal, beta=0 | 1, 4, 32 | reference without C |
| A flat; A transposed; A flat, B transposed (beta=1) | 1, 4, 16, 64 | A/B conversion pipelines; INT8 only A flat (other INT8 layouts have no JIT path) |

Total: 28 + 14 + 19 + 6 + 10 + 8 + 4 + 11 + 400 + 320 + 234 = **1054**.

The JIT time of every GEMM case is recorded as a secondary metric at no extra cost, because `gemm_kernel` already prints "…s for creating jit".

All partitions, including gb300, run the identical case list. On some partitions a case may have no JIT path (for example MXFP4 or FP8 on gb300). The case keeps its ID and is reported as `n/a`, not as a failure. A case that turns `n/a` while the latest baseline run on main measured it is flagged as a regression (lost JIT path).

## 4. Measurement protocol

* **Build:** use one fixed toolchain per partition and pin `CONFIG` (the existing pipelines use `CONFIG: random`, which perf runs must not do). Record the compiler and `git describe`.
* **Placement:** `.github/scripts/perf.sh` submits one `srun --partition=<p> --exclusive --cpu-bind=none` per partition, in parallel, each from its own worktree under `PERF_WORKDIR` (shared file system). `tool_perf.py` pins itself to one core.
  * Avoid core 0.
  * On adl and arl, pin to a P-core from `/sys/devices/cpu_core/cpus`.
* **Environment:** leave `LIBXSMM_TARGET` unset so that native CPUID decides, because detection changes are real performance changes. Record the detected arch. Set `LIBXSMM_VERBOSE=0`.
* **Repetitions:** each case keeps a fixed `REPS`, calibrated once per partition so the timed loop takes ≥ 0.2 s, then frozen in the manifest. Run 5 rounds over all cases, with a shuffled order per round and a fixed seed. Store the median, min, max, and MAD.
* **Correctness:** keep the built-in validation of `gemm_kernel` on. A failed check gives status `FAIL` and the value is not plotted.
* **Frequency:** turbo stays on (realistic clocks). Capture `perf stat -e cycles,task-clock` and store the effective GHz per case; GHz outliers are marked on the dashboard and excluded from the baseline.
* **Tuning:** library defaults only; no tuning-variant environment variables.
* **Metric:** GFLOP/s as the primary metric. Also store % of nominal peak per partition, so partitions can be compared on one chart. The nominal FP32 FLOP/cycle values are listed below. **Please verify them, especially cwf and gb300.**
  * 32: adl, arl, cwf, gb300
  * 64: emr, gnrap, zen5
  * AMX BF16: 1024
  * AMX INT8: 2048 ops/cycle
* **Runtime:** about 1054 cases × 5 rounds × (0.2 s + JIT and validation), on the order of 40–60 minutes per partition (one round of the 400 RB cases including calibration: about 2 minutes on LNL).

## 5. Regression detection

* **Baseline:** per (test, partition, environment), the median of the last 10 runs (reruns count) of main commits that precede the commit in main's first-parent history. For a branch commit, only main commits up to its merge base count; if none were measured, there is no baseline. The environment is node, CPU, microcode, kernel, and compiler; the detected LIBXSMM target is not part of it, so detection changes show up as regressions.
* **Flag:** Δ < −max(3 %, 4·MAD_rel). A flagged case is automatically re-run 5 times, and only a confirmed drop is reported. Improvements are flagged too.
* **Events:** changes to node, microcode, kernel, BIOS, or compiler are recorded as "environment events". A baseline restarts at an event.
* **Rollout:** report-only first. Collect about two weeks of runs to characterize noise. Then publish a GitHub commit status (`perf/gnrap: -7.2 % F32-01`) and a warning in the GitHub Actions job summary. Make it blocking only after that, if desired.

## 6. Data storage

Use a separate repository, e.g. `libxsmm/libxsmm-perf`, so the history of the main repository stays clean:

```
data/raw/<partition>/<yyyy>/<sha>-<time>.json       # one file per run
data/agg/<partition>.json                           # columnar, rebuilt by CI
data/agg/index.json                                 # tests, partitions, refs
site/                                               # static dashboard (GitHub Pages)
```

Raw run record:

```json
{
  "schema": 2, "suite": 1,
  "sha": "…", "branch": "main", "parents": ["…"], "merge_base_main": "…",
  "depth": 0, "merge_base_depth": 0,
  "commit_time": "…", "subject": "…", "author": "…",
  "run_time": "…", "ci_url": "…",
  "partition": "gnrap", "node": "…", "cpu": "…", "microcode": "…", "kernel": "…",
  "compiler": "gcc-13.2", "libxsmm_arch": "gnr",
  "results": [
    {"id": "F32-01", "tool": "gemm", "status": "ok", "unit": "GFLOP/s", "better": "higher",
     "value": 0.0, "min": 0.0, "max": 0.0, "mad": 0.0, "samples": [], "reps": 0,
     "jit_ms": 0.0, "ghz": null}
  ]
}
```

`depth` is the first-parent commit count of the measured commit, and `merge_base_depth` is the position of its merge base in main's first-parent history. Runs are ordered by these values, not by timestamps; records without them (schema 1) are not aggregated.

The aggregate files hold `tests[]`, `heads{branch: sha}` (latest run per branch), `commits[] {sha, branches, depth, base_depth, time}`, and per-test series. That is about 1 KB per commit per partition, so years of data load instantly. Raw files stay small as well: about 12 KB per run.

**Write path:** the "Publish" job (GitHub-hosted runner) downloads the results artifact and pushes to the results repository with a deploy key stored as the Actions secret `PERF_DEPLOY_KEY`. The aggregator and the dashboard are taken from the default branch, so a run of an older branch cannot roll back the shared site. Pages redeploys automatically.

## 7. Dashboard on GitHub Pages

The dashboard is a static single page with no backend: HTML plus Apache ECharts (vendored), with data fetched from `data/agg`. All views are shareable through URL parameters.

1. **Overview (landing page)**
   * Heat map: 1054 test rows (grouped by category, collapsible) × 7 partition columns, for one ref (default: latest main).
   * Cell color = Δ % vs. baseline; `n/a` and `FAIL` are shown distinctly.
   * Header: perf index per partition, i.e. the geomean of normalized performance.
   * List of the latest confirmed regressions.
2. **Trend**
   * x-axis: commits of main in first-parent order, evenly spaced, with date, subject, and a GitHub link in the tooltip.
   * y-axis: GFLOP/s or % of peak, with a noise band (baseline ± MAD) and regression markers.
   * Multi-select test, category, and partition.
   * Branch overlay: a branch's commits are drawn as a side series that starts at its merge-base point, like a git graph.
3. **Compare** (`?base=<ref|sha>&head=<ref|sha>`)
   * A 1054 × 7 ratio table, sortable, with a geomean per partition and per category, plus a histogram of the ratios.
   * If the base SHA was not measured on a partition, the nearest measured first-parent ancestor is used and shown.
   * This is the link the job summary of every run points to.
4. **Branches** (implemented): every branch with a run in the last `PERF_BRANCH_DAYS` (default 90) days, judged by the branch's own runs. Its latest run (the branch head, even after a force-push to an older SHA) is compared with the nearest measured main ancestor of its merge base per partition (geomean and number of tests slower/faster than the noise threshold); the trend view overlays any number of branches as dashed lines starting at that base. Inactive branches only drop out of the dashboard; `data/raw` keeps them. Partitions listed in `PERF_HIDE` (`aggregate.py --hide`, default `arlh`) are not shown; their records stay in `data/raw`.
5. **Architecture:** % of peak per test for one commit across partitions. This shows register-blocking efficiency per ISA, for example the 64×6 vs 63×63×63 FP32 cases, or emulated BF16 on adl.
5. **JIT:** code-generation time trends.

```mermaid
flowchart LR
  A[git push] --> B[GitHub Actions libxsmm-perf.yml on pcl-tiergarten]
  B --> C1[arl] & C2[adl] & C3[cwf] & C4[emr] & C5[gnrap] & C6[zen5] & C7[gb300]
  C1 & C2 & C3 & C4 & C5 & C6 & C7 --> D[results JSON artifacts]
  D --> E[regression check + commit status]
  D --> F[push to libxsmm-perf data/raw, rebuild data/agg]
  F --> G[GitHub Pages dashboard]
```

Off-the-shelf alternatives I considered:

* **`benchmark-action/github-action-benchmark`:** quick to set up, but it gives one chart per benchmark (700 charts), one data file per branch, and no heat map or compare view.
* **Bencher.dev:** good branch compare and thresholds, but it is SaaS or must be self-hosted.
* **Conbench:** needs a server.

Recommendation: the custom static site, because the 1054 × 7 heat map and the SHA compare view are the main use cases.

## 8. Implementation phases

0. **Done.** Manifest `scripts/tool_perf.txt`; runner `scripts/tool_perf.sh` (builds) + `scripts/tool_perf.py` (pins one core, calibrates REPS per case so a sample takes `PERF_TARGET` s, runs `PERF_ROUNDS` shuffled rounds, writes `perf-<partition>-<sha>.json`); workflow `.github/workflows/libxsmm-perf.yml` (Slurm driver `.github/scripts/perf.sh`). `gemm_kernel` prints `kernel: jit|reference`; reference fallbacks that pass validation exit with 254 and report `n/a`, failed validation reports `FAIL`. Fused post-op cases use `gemm_kernel_fused`.
1. **Done.** `scripts/perf/aggregate.py` ingests records into `data/raw`, builds `data/agg` (baseline = median of the last 10 runs of preceding main commits on the same environment, threshold = max(3 %, 4·MAD)), and prints the regression report used as job summary. `scripts/perf/publish.sh` (workflow job "Publish") pushes records, aggregates, and the dashboard (`scripts/perf/site`: overview, trend, compare; no external dependencies) to `PERF_REPO`.
2. Add timing loops for T-08 to T-10, characterize noise, then set thresholds and the commit status.
3. Add PR integration (compare link as a comment) and, optionally, change-point detection (e.g. E-divisive) for slow drifts.

## 9. Review decisions

1. Partition is `cwf` (Clearwater Forest). On pcl-tiergarten, the suite runs on fixed nodes (`PERF_PARTITIONS` in `.github/scripts/perf.sh`): `arl` (any node of the partition), `rpl:pcl-adl01` (i9-13900K, there is no adl partition), `cwf:pcl-srfap01`, `emr:pcl-sprh16`, `gnrap:pcl-gnrap01`, `zen5:pcl-zen4` (Ryzen 9 9950X), `gb300:pcl-gb300a`.
2. Trigger: **every push to every branch**. Consequences:
   * Workflow concurrency: a newer push cancels the running/pending measurement of the same branch; main runs are never cancelled.
   * Partitions run in parallel with `srun --exclusive`, so runs never share a node and queue in Slurm instead.
   * The compare view defaults to base = merge-base with main, head = branch tip.
3. Results for all seven partitions are published on public GitHub Pages.
4. gb300 runs the same case list as x86; unsupported cases report `n/a`.
5. Turbo on; effective GHz recorded per case (section 4).
6. No tuning variants for now; library defaults only.
