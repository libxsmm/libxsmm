/******************************************************************************
* Copyright (c) Friedrich Schiller University Jena - All rights reserved.     *
*               Intel Corporation - All rights reserved                       *
* This file is part of the LIBXSMM library.                                   *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/libxsmm/libxsmm/                    *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
/* Stefan Remke (Univ. Jena)
******************************************************************************/
/*
 * GEMM on SME (Apple M4): fp32, fp64 and int8 -> int32, op(A) and op(B), beta = 0/1, stride batch-reduce.
 * The C traffic and the transposition of op(B) are hidden in the MOPA stream where possible.
 * C is computed in blocks of up to 4 ZA tiles, ZA_t[j][i] += op(B)[k,j] * op(A)[i,k]; operands are
 * loaded two k-steps ahead. The sizes below are given in vector lengths, VL = 16 (.s) or 8 (.d) elements.
 *  - dump mode (larger k): a 2VL x 2VL block accumulates A*B, ZA is read out into a dump buffer and zeroed;
 *    C of the block (C = dump + beta*C) is updated in the background of the next block's k-loop
 *  - background transposition (dump mode, op(B) = B): the next 2VL-column panel of op(B) is transposed
 *    (ZIPs) in the background, placed by a list scheduler; TT is computed as C^T = B A
 *  - ZA mode (smaller k): VL x 4VL .. 4VL x VL blocks in row strips, C added into ZA inside the k-loop
 *  - a transposed op(A) is packed once up front through ZA (in row groups if needed)
 *  - chunks: if the workspace (LIBXSMM_SME_MAX_WS on the stack) or the code does not fit, the problem is
 *    computed in k-, n- (and m-) chunks, each planned as a problem of its own
 *  - stride batch-reduce: in ZA mode, every block loops over the batches with C in ZA (what has to be packed,
 *    for groups of batches); otherwise a loop over the batches around the chunks
 *
 * Element types (libxsmm_sme_type):
 *  - fp32: FMOPA into ZA.S, VL = 16
 *  - fp64: FMOPA into ZA.D, VL = 8; only 4 of the 8 ZA.D tiles are used, i.e., the same patterns as for fp32
 *  - int8 -> int32: SMOPA/UMOPA/SUMOPA/USMOPA into ZA.S, VL = 16. A k-step consumes a 32-bit element with
 *    4 consecutive k of a row of A (VNNI4-packed A) and of a column of B (plain B, 4 k are contiguous in
 *    a column; or the VNNI4-packed B^T), i.e., the kernel sees k/4 k-steps of 32-bit elements. A plain
 *    (column-major) A is packed into the VNNI4 format up front: a byte zip of 4 columns gives the elements
 *    of a k-step (in row groups if needed)
 */
#include "generator_aarch64_instructions.h"
#include "generator_common_aarch64.h"
#include "generator_gemm_sme.h"
#include "generator_common.h"

/* ------------------------------------------------------------------------------------ machine */
/* Counts fixed by the instruction forms are written as literals: the multi-vector ld1/st1, mova, zip and the
 * vgx4 ZA operand take 4 (or 2) vectors, the slice index registers are w12-w15, the vector group offset of a
 * ZA array operand is 0..7, the immediate of add/sub has 12 bits (optionally shifted by 12 bits). */
#define LIBXSMM_SME_VBYTES      64   /* bytes per vector (streaming vector length of the M4: 512 bit) */
#define LIBXSMM_SME_EB_S         4   /* bytes per element of ZA.S: fp32, int32 */
#define LIBXSMM_SME_EB_D         8   /* bytes per element of ZA.D: fp64 */
#define LIBXSMM_SME_VLMAX       (LIBXSMM_SME_VBYTES / LIBXSMM_SME_EB_S)   /* elements per vector at most */
#define LIBXSMM_SME_VLMIN       (LIBXSMM_SME_VBYTES / LIBXSMM_SME_EB_D)   /* elements per vector at least */
#define LIBXSMM_SME_RMAX        (LIBXSMM_SME_VLMAX / 4)      /* 4-slice groups per tile at most */
#define LIBXSMM_SME_ZSTRIDE2     8   /* register distance of a strided 2-vector group: z, z+8 */
#define LIBXSMM_SME_ZSTRIDE4     4   /* register distance of a strided 4-vector group: z, z+4, z+8, z+12 */
#define LIBXSMM_SME_OFFW         8   /* immediate vector offsets of ld1/st1: 0..7 (x number of vectors) */
#define LIBXSMM_SME_ZA_ALL    0xff   /* zero mask of the entire ZA array */
#define LIBXSMM_SME_TMAX         4   /* tiles per block at most */
#define LIBXSMM_SME_TDUMP        2   /* tiles per dimension of a dump-mode block */
#define LIBXSMM_SME_BLKB        (LIBXSMM_SME_TDUMP * LIBXSMM_SME_VBYTES)  /* bytes of a column of a dump-mode block
                                         * = of a row of a panel of op(B) = of a column of the dump buffer */
#define LIBXSMM_SME_IW           4   /* bytes per instruction word */
#define LIBXSMM_SME_NPART        2   /* parts of a dimension: the full blocks (looped), the edge block */
#define LIBXSMM_SME_NONE  0xffffffffU   /* no index / no cost yet */

/* ------------------------------------------------------------------------------------ tuning */
#define LIBXSMM_SME_DIST         2   /* operand load-to-use distance in k-steps */
#define LIBXSMM_SME_NSETS        3   /* operand register sets (> LIBXSMM_SME_DIST) */
#define LIBXSMM_SME_KUNROLL     12   /* k-steps per iteration of the rolled k-loop */
#define LIBXSMM_SME_MINK       128   /* dump mode from this k on */
#define LIBXSMM_SME_START        1   /* k-loop iterations before the background C update starts */
#define LIBXSMM_SME_SDIST        1   /* k-steps from the last add of a column to its store */
#define LIBXSMM_SME_SYNC_LAG     2   /* columns from the loads of a column to its store (C update of the last block) */
#define LIBXSMM_SME_TR_START     8   /* first k-step of the background transposition in a block */
#define LIBXSMM_SME_CU_START    16   /* first k-step of the scheduled background C update */
#define LIBXSMM_SME_D_ZIP        2   /* scheduler distances in k-steps */
#define LIBXSMM_SME_D_ADD        2
#define LIBXSMM_SME_MAX_G        8   /* k-groups (VL k) transposed per block at most */
#define LIBXSMM_SME_MAX_WS  393216   /* stack workspace limit in bytes */
#define LIBXSMM_SME_WS_GAP    4096   /* distance of the workspace from the register save area: SME loads of lines near the ones the core writes every call (register saves) are slow */
#define LIBXSMM_SME_WS_ALIGN   128   /* alignment of the workspace in bytes (power of two) */
#define LIBXSMM_SME_MAX_CODE 122880  /* estimated code size limit in bytes (JIT buffer: 128 KB) */
#define LIBXSMM_SME_CODE_MARGIN 32768 /* code besides the blocks of the row groups (packing, ...) in bytes */
#define LIBXSMM_SME_SAVE    0xfef    /* callee-saved registers: d8-d15, x19-x30 */
#define LIBXSMM_SME_MIN_RBLK     2   /* row blocks of a row group at least (packing of a transposed A in row groups) */

/* background C update in the rolled k-loop of dump mode: what an iteration does */
#define LIBXSMM_SME_IT_NONE      0   /* nothing */
#define LIBXSMM_SME_IT_LOAD      1   /* loads the first chunk of columns */
#define LIBXSMM_SME_IT_BOTH      2   /* adds and stores the loaded chunk, loads the next one */
#define LIBXSMM_SME_IT_STORE     3   /* adds and stores the last chunk */

/* choice of the mode: estimated cycles (dump mode against ZA mode) */
#define LIBXSMM_SME_CYC_KSTEP    4   /* per k-step of a block */
#define LIBXSMM_SME_CYC_DUMP_BLK 20  /* per block of dump mode */
#define LIBXSMM_SME_CYC_DUMP   400   /* per call of dump mode */
#define LIBXSMM_SME_CYC_ZA_BLK  60   /* per block of ZA mode */

/* estimated code size of a row group in instruction words */
#define LIBXSMM_SME_KSTEP_WORDS  8   /* per k-step of a block variant */
#define LIBXSMM_SME_BLOCK_WORDS 256  /* per block variant besides its k-steps and scheduled ops */
#define LIBXSMM_SME_NFULLVAR     2   /* block variants of the full row blocks (the edge row block adds one) */

/* ZA mode */
#define LIBXSMM_SME_ZA_MAX_M  1024   /* rows at most */
#define LIBXSMM_SME_MAX_STRIPS  (LIBXSMM_SME_ZA_MAX_M / LIBXSMM_SME_VLMIN)  /* row strips at most */
#define LIBXSMM_SME_BLOCK_COST 100   /* cost of a block in the choice of the row strips */
#define LIBXSMM_SME_SPARE_COST   1   /* penalty of a strip whose blocks leave a tile unused */
#define LIBXSMM_SME_CROUND      12   /* k-steps per round of the C initialization inside the k-loop */
#define LIBXSMM_SME_CLPK         2   /* C loads per k-step of a round */
#define LIBXSMM_SME_CADD         8   /* k-step of the adds of a round (relative to its first k-step) */
#define LIBXSMM_SME_ZA_UNROLL   64   /* k-loop fully unrolled up to this k */

/* capacities of the op pool of the list scheduler */
#define LIBXSMM_SME_OPS_CAP    2048  /* ops */
#define LIBXSMM_SME_WORDS_CAP 16384  /* instruction words */
#define LIBXSMM_SME_DEPW          2   /* entries of a dependency: op, minimum distance in k-steps */
#define LIBXSMM_SME_DEPS_CAP  32768  /* entries of the dependency lists */
#define LIBXSMM_SME_OP_WORDS     16  /* instruction words per op at most */
#define LIBXSMM_SME_MAX_EXTRA    16  /* background ops per k-step at most */
#define LIBXSMM_SME_MAX_VEC      1   /* background ops on the vector (shuffle/FP) pipe per k-step at most */

/* ------------------------------------------------------------------------------------ registers */
#define LIBXSMM_SME_X(N)    (LIBXSMM_AARCH64_GP_REG_X0 + (N))
#define LIBXSMM_SME_XZR     LIBXSMM_AARCH64_GP_REG_XZR

#define LIBXSMM_SME_X_A      LIBXSMM_SME_X(0)    /* A (TT: B) of the row group */
#define LIBXSMM_SME_X_B      LIBXSMM_SME_X(1)    /* B (TT: A) */
#define LIBXSMM_SME_X_C      LIBXSMM_SME_X(2)    /* C of the row group */
#define LIBXSMM_SME_X_LGRP   LIBXSMM_SME_X(3)    /* loop counter: row groups */
#define LIBXSMM_SME_X_LDB    LIBXSMM_SME_X(4)    /* ldb in bytes: k-stride of a transposed B */
#define LIBXSMM_SME_X_LDC    LIBXSMM_SME_X(5)    /* ldc in bytes */
#define LIBXSMM_SME_X_KA     LIBXSMM_SME_X(6)    /* k-stride of op(A) in bytes */
#define LIBXSMM_SME_X_PREV   LIBXSMM_SME_X(7)    /* dump mode: C block (or dummy area) updated after a panel change */
#define LIBXSMM_SME_X_BSTR_ZA LIBXSMM_SME_X(7)   /* ZA mode: k-stride of the packed op(B) in bytes, if not an immediate
                                                        * (x9 is the vector group select w9 there) */
#define LIBXSMM_SME_X_TSRC   LIBXSMM_SME_X(8)    /* background transposition: source columns of B */
#define LIBXSMM_SME_X_TDST   LIBXSMM_SME_X(9)    /* background transposition: rows of the panel buffer */
#define LIBXSMM_SME_X_BSTR   LIBXSMM_SME_X(9)    /* dump mode without background transposition: k-stride of the
                                                        * packed op(B) in bytes, if not an immediate */
#define LIBXSMM_SME_X_PA     LIBXSMM_SME_X(10)   /* k-loop: op(A) */
#define LIBXSMM_SME_X_PB     LIBXSMM_SME_X(11)   /* k-loop: op(B) */
#define LIBXSMM_SME_X_CLD    LIBXSMM_SME_X(12)   /* background C update: C load pointer */
#define LIBXSMM_SME_X_DUMP   LIBXSMM_SME_X(13)   /* background C update: dump pointer */
#define LIBXSMM_SME_X_CST    LIBXSMM_SME_X(14)   /* background C update: C store pointer */
#define LIBXSMM_SME_X_CCOL   LIBXSMM_SME_X(15)   /* background C update: column stride of C in bytes */
#define LIBXSMM_SME_X_T0     LIBXSMM_SME_X(16)   /* temporaries */
#define LIBXSMM_SME_X_T1     LIBXSMM_SME_X(17)
#define LIBXSMM_SME_X_NEXT   LIBXSMM_SME_X(19)   /* background transposition: B of the next panel */
#define LIBXSMM_SME_X_ASTRIP LIBXSMM_SME_X(19)   /* ZA mode: op(A) of the row strip */
#define LIBXSMM_SME_X_CPNL   LIBXSMM_SME_X(20)   /* C of the panel (dump mode) or of the row strip (ZA mode) */
#define LIBXSMM_SME_X_ABLK   LIBXSMM_SME_X(21)   /* op(A) of the block */
#define LIBXSMM_SME_X_BBLK   LIBXSMM_SME_X(22)   /* op(B) of the block */
#define LIBXSMM_SME_X_CBLK   LIBXSMM_SME_X(23)   /* C of the block */
#define LIBXSMM_SME_X_LPNL   LIBXSMM_SME_X(24)   /* loop counter: panels (dump mode) or row strips (ZA mode) */
#define LIBXSMM_SME_X_LBLK   LIBXSMM_SME_X(25)   /* loop counter: blocks */
#define LIBXSMM_SME_X_LK     LIBXSMM_SME_X(26)   /* loop counter: rolled k-loop */
#define LIBXSMM_SME_X_TK     LIBXSMM_SME_X(26)   /* background transposition (k-loop unrolled): first k of the
                                                        * k-groups of the block */
#define LIBXSMM_SME_X_WS     LIBXSMM_SME_X(27)   /* workspace */
#define LIBXSMM_SME_X_PBUF   LIBXSMM_SME_X(28)   /* packed op(B): panel buffer in use (background transposition)
                                                        * or the entire op(B) (ZA mode) */
#define LIBXSMM_SME_X_SP     LIBXSMM_SME_X(29)   /* stack pointer of the caller */
#define LIBXSMM_SME_X_PREVLD LIBXSMM_SME_X(30)   /* dump mode: column stride of LIBXSMM_SME_X_PREV in bytes */
/* packing through ZA (before the computation) */
#define LIBXSMM_SME_X_PK_DST  LIBXSMM_SME_X(10)  /* destination of the round */
#define LIBXSMM_SME_X_PK_SRCK LIBXSMM_SME_X(21)  /* source of the k-round */
#define LIBXSMM_SME_X_PK_DSTK LIBXSMM_SME_X(22)  /* destination of the k-round */
#define LIBXSMM_SME_X_PK_SRC  LIBXSMM_SME_X(23)  /* source of the round */
#define LIBXSMM_SME_X_PK_LK   LIBXSMM_SME_X(24)  /* loop counter: k-rounds */
#define LIBXSMM_SME_X_PK_LJ   LIBXSMM_SME_X(25)  /* loop counter: column rounds */
/* packing of a plain int8 A into the VNNI4 format (before the computation) */
#define LIBXSMM_SME_X_PV_DST  LIBXSMM_SME_X(10)  /* destination of the k-step */
#define LIBXSMM_SME_X_PV_COL0 LIBXSMM_SME_X(21)  /* x21-x23, x26: the 4 columns of A of the k-step */
#define LIBXSMM_SME_X_PV_COL1 LIBXSMM_SME_X(22)
#define LIBXSMM_SME_X_PV_COL2 LIBXSMM_SME_X(23)
#define LIBXSMM_SME_X_PV_COL3 LIBXSMM_SME_X(26)
#define LIBXSMM_SME_X_PV_LK   LIBXSMM_SME_X(25)  /* loop counter: k-steps */
/* chunks (between the bodies) */
#define LIBXSMM_SME_X_ST      LIBXSMM_SME_X(10)  /* chunk state */
/* ZA mode with batch-reduce */
#define LIBXSMM_SME_X_LBR     LIBXSMM_SME_X(30)  /* loop counter: batches of the group (block), batches to pack */

#define LIBXSMM_SME_W_VG0    LIBXSMM_AARCH64_GP_REG_W8   /* ZA mode: vector groups 0-7 of the ZA array (w8 = 0) */
#define LIBXSMM_SME_W_VG1    LIBXSMM_AARCH64_GP_REG_W9   /* ZA mode: vector groups 8-15 of the ZA array (w9 = 8) */
#define LIBXSMM_SME_W_SLICE  LIBXSMM_AARCH64_GP_REG_W12  /* w12-w15: slice indices 0, R, 2R, 3R (shared with the
                                                             * pointers of the background C update) */

#define LIBXSMM_SME_P_ALL    LIBXSMM_AARCH64_SVE_REG_P0  /* all lanes */
#define LIBXSMM_SME_P_A      LIBXSMM_AARCH64_SVE_REG_P1  /* rows of the block: op(A), 1 vector */
#define LIBXSMM_SME_P_B      LIBXSMM_AARCH64_SVE_REG_P2  /* columns of the block: op(B), 1 vector */
#define LIBXSMM_SME_P_C      LIBXSMM_AARCH64_SVE_REG_P3  /* ZA mode: rows of the block, 1 vector */
#define LIBXSMM_SME_P_TMP    LIBXSMM_AARCH64_SVE_REG_P5  /* temporary */
#define LIBXSMM_SME_P_TR     LIBXSMM_AARCH64_SVE_REG_P6  /* p6, p7: k-groups of the background transposition */
#define LIBXSMM_SME_P_TMP2   LIBXSMM_AARCH64_SVE_REG_P6  /* temporary of the flat C store (ZA mode) */
#define LIBXSMM_SME_PN_ALL   LIBXSMM_AARCH64_SVE_REG_P8  /* all lanes, counter */
#define LIBXSMM_SME_PN_A     LIBXSMM_AARCH64_SVE_REG_P9  /* counters of p1-p3 for multi-vector accesses */
#define LIBXSMM_SME_PN_B     LIBXSMM_AARCH64_SVE_REG_P10
#define LIBXSMM_SME_PN_C     LIBXSMM_AARCH64_SVE_REG_P11
#define LIBXSMM_SME_PN_PK    LIBXSMM_AARCH64_SVE_REG_P12 /* packing: k of the round, 2 vectors */
#define LIBXSMM_SME_PN_CU    LIBXSMM_AARCH64_SVE_REG_P14 /* background C update: rows of the block, 2 vectors */
#define LIBXSMM_SME_NP_TR        2   /* predicates of the background transposition */

#define LIBXSMM_SME_Z_OP         0   /* z0-z14: operands of the k-steps, LIBXSMM_SME_NSETS sets */
#define LIBXSMM_SME_Z_OP1       12   /* z12-z14: operand with a single vector of blocks with 3 or 4 tiles */
#define LIBXSMM_SME_Z_C         16   /* z16-z31: columns of C / of the dump buffer */
#define LIBXSMM_SME_NZ_C        16
#define LIBXSMM_SME_NCU          2   /* 4-register sets of the background C update: z16-z19, z20-z23 */
#define LIBXSMM_SME_Z_TR        24   /* z24-z31: 4-register banks of the background transposition */
#define LIBXSMM_SME_NTRB         2
#define LIBXSMM_SME_Z_DUMMY     31   /* target of the dummy load */
/* ZA mode after the k-loop (the operand registers are free) */
#define LIBXSMM_SME_Z_CUT   LIBXSMM_SME_Z_OP   /* z0-z15: C columns cut out of the flat image (1x1-tile block) */
#define LIBXSMM_SME_Z_GRAN  LIBXSMM_SME_Z_OP   /* z0-z7: granules of the flat C store (two banks of 4 registers) */
#define LIBXSMM_SME_Z_FNEXT      8   /* flat C store: first rows of the column of the next mova group */
#define LIBXSMM_SME_Z_FOUT      11   /* flat C store of a single tile row: output granule */
#define LIBXSMM_SME_Z_FPEND     12   /* flat C store of a single tile row: pending lanes */
/* packing of a plain int8 A before the computation (the operand registers are free) */
#define LIBXSMM_SME_Z_PV_COL  LIBXSMM_SME_Z_OP                         /* z0-z3: rows of the 4 columns of A of a k-step */
#define LIBXSMM_SME_Z_PV_OUT (LIBXSMM_SME_Z_OP + 4)   /* z4-z7: their zip, 32-bit elements */

/* background transposition: scratch pieces (stage 1 -> stage 2) and bookkeeping of the scheduler */
#define LIBXSMM_SME_NSCR         2   /* scratch pieces in use alternately */
#define LIBXSMM_SME_SCR_VEC     (4 * LIBXSMM_SME_RMAX)                         /* vectors of a piece at most */
#define LIBXSMM_SME_NPLAST      (LIBXSMM_SME_TDUMP * 4 * LIBXSMM_SME_RMAX)  /* loads of a k-group at most */

/* kinds of predecessor pointers for the background C update */
#define LIBXSMM_SME_PREV_WITHIN 0   /* previous block of the same panel: x23 - one block, column stride ldc */
#define LIBXSMM_SME_PREV_PANEL  1   /* last block of the previous panel (or the dummy area): x7, x30 */

/* element types */
#define LIBXSMM_SME_KIND_F32 0
#define LIBXSMM_SME_KIND_F64 1
#define LIBXSMM_SME_KIND_I8  2      /* int8 x int8 -> int32 */
#define LIBXSMM_SME_I8_PACK  4      /* k per 32-bit element of the int8 operands (VNNI4) */

/* plan of a problem or chunk */
#define LIBXSMM_SME_MODE_NONE 0     /* does not fit */
#define LIBXSMM_SME_MODE_DUMP 1
#define LIBXSMM_SME_MODE_ZA   2
#define LIBXSMM_SME_ST_BYTES 64     /* chunk state in the workspace: A, B, C of the chunk, loop counters of k, m, n,
                                        * batch-reduce: number of batches, loop counter */

typedef struct libxsmm_sme_type {  /* element type of the kernel: C and the elements of a k-step */
  unsigned int kind;
  unsigned int vl;                    /* elements per vector = rows/columns of a tile */
  unsigned int eb;                    /* bytes per element */
  unsigned int blk, blk_log2;         /* rows/columns of a dump-mode block (LIBXSMM_SME_TDUMP tiles) */
  unsigned int r;                     /* vl / 4: 4-slice groups per tile = slice distance of the vectors of a
                                       * vgx4 group = slices per slice index register */
  unsigned int ntiles;                /* ZA tiles of the element size (ZA array vector = ntiles * slice + tile) */
  unsigned int b_ld;                  /* bytes per unit of ldb of a non-transposed B */
  unsigned int sve_type;              /* lanes: LIBXSMM_AARCH64_SVE_TYPE_S/D */
  unsigned int ptrue_type;            /* elements of the all-true predicate p0 = elements of the MOPA sources */
  unsigned int mopa, add, add_za;     /* outer product, vector add, add of 4 vectors to ZA (vgx4) */
  unsigned int ld1, st1;              /* 1 vector */
  unsigned int ld2, st2, ld4, st4;    /* 2 / 4 consecutive registers */
  unsigned int lds2, sts2, lds4, sts4;  /* 2 / 4 strided registers */
  unsigned int mova_h2z, mova_v2z, mova_z2h;  /* 4 horizontal / vertical slices -> vectors, vectors -> slices */
  unsigned int mova_slice;            /* horizontal slice -> vector (merging) */
  unsigned int zip4, zipr;            /* zips of the transposition: 4 vectors, r vectors */
  unsigned int splice;
} libxsmm_sme_type;

typedef struct libxsmm_sme_block {
  unsigned int mb, nb, tm, tn;        /* valid rows/columns, tiles in m/n */
} libxsmm_sme_block;

typedef struct libxsmm_sme_prev {
  unsigned int mb, nb, kind;          /* rows/columns of the predecessor C block (C layout) */
} libxsmm_sme_prev;

typedef struct libxsmm_sme_op {    /* background instruction(s) for the list scheduler */
  unsigned int w_off, w_cnt;          /* instruction words */
  unsigned int d_off, d_cnt;          /* dependencies: pairs (op, minimum distance in k-steps) */
  int vec;                            /* uses the vector (shuffle/FP) pipe */
  int k;                              /* scheduled k-step, -1: not placed */
} libxsmm_sme_op;

typedef struct libxsmm_sme_ctx {
  libxsmm_generated_code* code;
  libxsmm_loop_label_tracker lt;
  libxsmm_sme_type t;
  /* the computed problem (TT: C^T = B A; m: rows of the current row group; int8: k in 32-bit elements) */
  unsigned int m, n, k, lda, ldb, ldc, ta, tb, beta0, swap;
  unsigned int a_plain;               /* int8: A is a plain (column-major) matrix, lda in bytes; packed into VNNI4 here */
  unsigned int mpad, npad, kpad, pa_bytes, pb_bytes, a_packed, b_packed;
  /* blocking: full row blocks + edge row block, full column panels + edge panel (2VL rows/columns) */
  unsigned int fcnt, medge, nfull, nedge, last_i0, last_mb;
  /* background transposition: k-groups per block, predicated k-groups */
  unsigned int bgt, G, pred;
  /* workspace offsets (x27) */
  unsigned int pb0, pb1, pbe, dump_off, dummy_off, scr_off, ws_bytes;
  /* operand strides per k-step: register, or immediate if the register is UNDEF */
  unsigned int a_stride_reg, b_stride_reg, a_stride_imm, b_stride_imm;
  /* scheduler */
  unsigned int d_load, d_mem, max_extra, op_words;
  libxsmm_sme_op* ops;
  unsigned int nops, ops_cap;
  unsigned int* words;
  unsigned int nwords, words_cap;
  unsigned int* deps;
  unsigned int ndeps, deps_cap;
  unsigned char* used_n;
  unsigned char* used_v;
  libxsmm_generated_code opcode;
  /* ZA mode with batch-reduce: blocks loop over the batches of the group, op(A) / op(B) jump to the next batch
   * by br_ja / br_jb bytes after its k-loop */
  unsigned int br;
  long long br_ja, br_jb;
  /* last ops per scratch piece (its reloads) and per k-group predicate (its users) */
  unsigned int scr_last[LIBXSMM_SME_NSCR][LIBXSMM_SME_SCR_VEC], scr_last_n[LIBXSMM_SME_NSCR];
  unsigned int plast[LIBXSMM_SME_NP_TR][LIBXSMM_SME_NPLAST], plast_n[LIBXSMM_SME_NP_TR];
} libxsmm_sme_ctx;

LIBXSMM_API_INLINE unsigned int libxsmm_sme_cdiv( unsigned int a, unsigned int b ) { return (a + b - 1) / b; }
LIBXSMM_API_INLINE unsigned int libxsmm_sme_rup( unsigned int a, unsigned int b ) { return libxsmm_sme_cdiv(a, b) * b; }

/* bytes between two columns of the non-transposed B */
LIBXSMM_API_INLINE long long libxsmm_sme_bcol( const libxsmm_sme_ctx* x ) { return (long long)x->t.b_ld * x->ldb; }

/* ------------------------------------------------------------------------------------ element types */
LIBXSMM_API_INLINE void libxsmm_sme_type_init( libxsmm_sme_type* t, unsigned int kind, unsigned int a_unsigned, unsigned int b_unsigned ) {
  const unsigned int l_dp = (LIBXSMM_SME_KIND_F64 == kind) ? 1 : 0;
  t->kind = kind;
  t->eb = (0 != l_dp) ? LIBXSMM_SME_EB_D : LIBXSMM_SME_EB_S;
  t->vl = LIBXSMM_SME_VBYTES / t->eb;
  t->blk = LIBXSMM_SME_TDUMP * t->vl;
  for ( t->blk_log2 = 0; (1U << t->blk_log2) < t->blk; ++t->blk_log2 ) {}
  t->r = t->vl / 4;
  t->ntiles = LIBXSMM_SME_VBYTES / t->vl;
  t->b_ld = (LIBXSMM_SME_KIND_I8 == kind) ? 1 : t->eb;
  t->sve_type = (0 != l_dp) ? LIBXSMM_AARCH64_SVE_TYPE_D : LIBXSMM_AARCH64_SVE_TYPE_S;
  if ( LIBXSMM_SME_KIND_I8 == kind ) {
    /* first source of the MOPA: op(B), second source: op(A); the predicate covers the int8 elements */
    t->mopa = (0 != a_unsigned) ? ((0 != b_unsigned) ? LIBXSMM_AARCH64_INSTR_SME_UMOPA_S : LIBXSMM_AARCH64_INSTR_SME_SUMOPA_S)
                                : ((0 != b_unsigned) ? LIBXSMM_AARCH64_INSTR_SME_USMOPA_S : LIBXSMM_AARCH64_INSTR_SME_SMOPA_S);
    t->ptrue_type = LIBXSMM_AARCH64_SVE_TYPE_B;
    t->add = LIBXSMM_AARCH64_INSTR_SVE_ADD_V;
    t->add_za = LIBXSMM_AARCH64_INSTR_SME2_ADD_ZA_VGX4_S;
  } else {
    t->mopa = (0 != l_dp) ? LIBXSMM_AARCH64_INSTR_SME_FMOPA_DP : LIBXSMM_AARCH64_INSTR_SME_FMOPA_SP;
    t->ptrue_type = t->sve_type;
    t->add = LIBXSMM_AARCH64_INSTR_SVE_FADD_V;
    t->add_za = (0 != l_dp) ? LIBXSMM_AARCH64_INSTR_SME2_FADD_ZA_VGX4_D : LIBXSMM_AARCH64_INSTR_SME2_FADD_ZA_VGX4_S;
  }
  if ( 0 != l_dp ) {
    t->ld1 = LIBXSMM_AARCH64_INSTR_SVE_LD1D_I_OFF;   t->st1 = LIBXSMM_AARCH64_INSTR_SVE_ST1D_I_OFF;
    t->ld2 = LIBXSMM_AARCH64_INSTR_SVE2_LD1D_2;      t->st2 = LIBXSMM_AARCH64_INSTR_SVE2_ST1D_2;
    t->ld4 = LIBXSMM_AARCH64_INSTR_SVE2_LD1D_4;      t->st4 = LIBXSMM_AARCH64_INSTR_SVE2_ST1D_4;
    t->lds2 = LIBXSMM_AARCH64_INSTR_SME_LD1D_2;      t->sts2 = LIBXSMM_AARCH64_INSTR_SME_ST1D_2;
    t->lds4 = LIBXSMM_AARCH64_INSTR_SME_LD1D_4;      t->sts4 = LIBXSMM_AARCH64_INSTR_SME_ST1D_4;
    t->mova_h2z = LIBXSMM_AARCH64_INSTR_SME_MOVA_H_TILE_TO_VECTOR_D;
    t->mova_v2z = LIBXSMM_AARCH64_INSTR_SME_MOVA_V_TILE_TO_VECTOR_D;
    t->mova_z2h = LIBXSMM_AARCH64_INSTR_SME_MOVA_H_VECTOR_TO_TILE_D;
    t->mova_slice = LIBXSMM_AARCH64_INSTR_SME_MOVA_H_SLICE_TO_VECTOR_D;
    t->zip4 = LIBXSMM_AARCH64_INSTR_SME2_ZIP_4_D;
    t->zipr = LIBXSMM_AARCH64_INSTR_SME2_ZIP_2_D;
    t->splice = LIBXSMM_AARCH64_INSTR_SVE_SPLICE_D;
  } else {
    t->ld1 = LIBXSMM_AARCH64_INSTR_SVE_LD1W_I_OFF;   t->st1 = LIBXSMM_AARCH64_INSTR_SVE_ST1W_I_OFF;
    t->ld2 = LIBXSMM_AARCH64_INSTR_SVE2_LD1W_2;      t->st2 = LIBXSMM_AARCH64_INSTR_SVE2_ST1W_2;
    t->ld4 = LIBXSMM_AARCH64_INSTR_SVE2_LD1W_4;      t->st4 = LIBXSMM_AARCH64_INSTR_SVE2_ST1W_4;
    t->lds2 = LIBXSMM_AARCH64_INSTR_SME_LD1W_2;      t->sts2 = LIBXSMM_AARCH64_INSTR_SME_ST1W_2;
    t->lds4 = LIBXSMM_AARCH64_INSTR_SME_LD1W_4;      t->sts4 = LIBXSMM_AARCH64_INSTR_SME_ST1W_4;
    t->mova_h2z = LIBXSMM_AARCH64_INSTR_SME_MOVA_H_TILE_TO_VECTOR;
    t->mova_v2z = LIBXSMM_AARCH64_INSTR_SME_MOVA_V_TILE_TO_VECTOR;
    t->mova_z2h = LIBXSMM_AARCH64_INSTR_SME_MOVA_H_VECTOR_TO_TILE;
    t->mova_slice = LIBXSMM_AARCH64_INSTR_SME_MOVA_H_SLICE_TO_VECTOR;
    t->zip4 = LIBXSMM_AARCH64_INSTR_SME2_ZIP_4_S;
    t->zipr = LIBXSMM_AARCH64_INSTR_SME2_ZIP_4_S;
    t->splice = LIBXSMM_AARCH64_INSTR_SVE_SPLICE_S;
  }
}

/* ------------------------------------------------------------------------------------ emitters */
LIBXSMM_API_INLINE void libxsmm_sme_mov( libxsmm_generated_code* c, unsigned int dst, unsigned int src ) {
  if ( dst != src ) {
    libxsmm_aarch64_instruction_alu_compute_shifted_reg( c, LIBXSMM_AARCH64_INSTR_GP_ORR_SR, LIBXSMM_SME_XZR, src, dst,
                                                         0, LIBXSMM_AARCH64_SHIFTMODE_LSL );
  }
}

/* dst = src + imm; src/dst may be SP if |imm| < 2^24 */
LIBXSMM_API_INLINE void libxsmm_sme_add_imm( libxsmm_generated_code* c, unsigned int dst, unsigned int src, long long imm ) {
  const unsigned long long l_v = (unsigned long long)(imm < 0 ? -imm : imm);
  if ( 0 == imm ) {
    libxsmm_sme_mov( c, dst, src );
  } else if ( l_v < (1ULL << 24) ) {   /* imm12 shifted by 12, then imm12 */
    const unsigned int l_instr = (imm < 0) ? LIBXSMM_AARCH64_INSTR_GP_SUB_I : LIBXSMM_AARCH64_INSTR_GP_ADD_I;
    const unsigned int l_lo = (unsigned int)(l_v & 0xfff);
    const unsigned int l_hi = (unsigned int)(l_v >> 12);
    unsigned int l_src = src;
    if ( 0 != l_hi ) {
      libxsmm_aarch64_instruction_alu_compute_imm12( c, l_instr, l_src, dst, l_hi, 1 );
      l_src = dst;
    }
    if ( 0 != l_lo ) {
      libxsmm_aarch64_instruction_alu_compute_imm12( c, l_instr, l_src, dst, l_lo, 0 );
    }
  } else {
    const unsigned int l_tmp = (dst != LIBXSMM_SME_X_T1 && src != LIBXSMM_SME_X_T1) ? LIBXSMM_SME_X_T1 : LIBXSMM_SME_X_T0;
    if ( l_tmp == src ) {
      LIBXSMM_HANDLE_ERROR( c, LIBXSMM_ERR_ILLEGAL_REGNUM );
      return;
    }
    libxsmm_aarch64_instruction_alu_set_imm64( c, l_tmp, l_v );
    libxsmm_aarch64_instruction_alu_compute_shifted_reg( c, (imm < 0) ? LIBXSMM_AARCH64_INSTR_GP_SUB_SR : LIBXSMM_AARCH64_INSTR_GP_ADD_SR,
                                                         src, l_tmp, dst, 0, LIBXSMM_AARCH64_SHIFTMODE_LSL );
  }
}

LIBXSMM_API_INLINE void libxsmm_sme_alu_reg( libxsmm_generated_code* c, unsigned int instr, unsigned int dst, unsigned int src0,
                                                unsigned int src1, unsigned int lsl ) {
  libxsmm_aarch64_instruction_alu_compute_shifted_reg( c, instr, src0, src1, dst, lsl, LIBXSMM_AARCH64_SHIFTMODE_LSL );
}

/* slice index registers: w12..w15 = 0, R, 2R, 3R, i.e., 0, 4, 8, 12 (.s) or 0, 2, 4, 6 (.d). The 4-vector mova
 * addresses the slices [w, w+3], a vgx4 group the slices w, w+R, w+2R, w+3R of a tile */
LIBXSMM_API_INLINE void libxsmm_sme_wset( const libxsmm_sme_type* t, libxsmm_generated_code* c ) {
  unsigned int l_i;
  for ( l_i = 0; l_i < 4; ++l_i ) {
    libxsmm_aarch64_instruction_alu_move_imm16( c, LIBXSMM_AARCH64_INSTR_GP_MOVZ, LIBXSMM_SME_W_SLICE + l_i, 0, t->r * l_i );
  }
}

/* ld1/st1 of 1, 2 or 4 vectors (consecutive or strided registers), offset in vectors */
LIBXSMM_API_INLINE void libxsmm_sme_ldst( const libxsmm_sme_type* t, libxsmm_generated_code* c, unsigned int store, unsigned int z,
                                             unsigned int nregs, unsigned int strided, unsigned int xn, int imm_vl, unsigned int pred ) {
  if ( 1 == nregs ) {
    libxsmm_aarch64_instruction_sve_move( c, store ? t->st1 : t->ld1, xn, LIBXSMM_AARCH64_GP_REG_UNDEF, imm_vl, z, pred );
  } else {
    unsigned int l_instr;
    if ( 0 != strided ) {
      l_instr = (2 == nregs) ? (store ? t->sts2 : t->lds2) : (store ? t->sts4 : t->lds4);
    } else {
      l_instr = (2 == nregs) ? (store ? t->st2 : t->ld2) : (store ? t->st4 : t->ld4);
    }
    libxsmm_aarch64_instruction_sme_mov( c, l_instr, z, xn, (unsigned int)(imm_vl / (int)nregs), pred );
  }
}

/* mova of 4 vectors: tile slices -> z..z+3 (horizontal or vertical) or z..z+3 -> horizontal slices;
 * grp: 4-slice group of the tile, i.e., slices 4 grp .. 4 grp + 3 */
LIBXSMM_API_INLINE void libxsmm_sme_mova( const libxsmm_sme_type* t, libxsmm_generated_code* c, unsigned int to_tile, unsigned int vertical,
                                             unsigned int tile, unsigned int grp, unsigned int z ) {
  const unsigned int l_instr = (0 != to_tile) ? t->mova_z2h : ((0 != vertical) ? t->mova_v2z : t->mova_h2z);
  libxsmm_aarch64_instruction_sme_mova( c, l_instr, tile, LIBXSMM_SME_W_SLICE + (4 * grp) / t->r, z / 4 );
}

/* mova of the horizontal slice of a tile -> lanes of z selected by pred */
LIBXSMM_API_INLINE void libxsmm_sme_mova_slice( const libxsmm_sme_type* t, libxsmm_generated_code* c, unsigned int tile, unsigned int slice,
                                                   unsigned int pred, unsigned int z ) {
  libxsmm_aarch64_instruction_sme_mova_slice( c, t->mova_slice, tile, LIBXSMM_SME_W_SLICE + slice / t->r, slice % t->r, pred, z );
}

/* ZA_tile[j][i] += zb[j] * za[i] */
LIBXSMM_API_INLINE void libxsmm_sme_mopa( const libxsmm_sme_type* t, libxsmm_generated_code* c, unsigned int tile, unsigned int zb, unsigned int za ) {
  libxsmm_aarch64_instruction_sme_compute( c, t->mopa, tile, zb, za, LIBXSMM_SME_P_ALL, LIBXSMM_SME_P_ALL );
}

LIBXSMM_API_INLINE void libxsmm_sme_add( const libxsmm_sme_type* t, libxsmm_generated_code* c, unsigned int zd, unsigned int zn, unsigned int zm ) {
  libxsmm_aarch64_instruction_sve_compute( c, t->add, zn, zm, 0, zd, LIBXSMM_SME_P_ALL, (libxsmm_aarch64_sve_type)t->sve_type );
}

LIBXSMM_API_INLINE void libxsmm_sme_zeroz( libxsmm_generated_code* c, unsigned int z ) {
  libxsmm_aarch64_instruction_sve_compute( c, LIBXSMM_AARCH64_INSTR_SVE_EOR_V, z, z, 0, z, LIBXSMM_SME_P_ALL, LIBXSMM_AARCH64_SVE_TYPE_D );
}

LIBXSMM_API_INLINE void libxsmm_sme_movz( libxsmm_generated_code* c, unsigned int zd, unsigned int zn ) {
  libxsmm_aarch64_instruction_sve_compute( c, LIBXSMM_AARCH64_INSTR_SVE_ORR_V, zn, zn, 0, zd, LIBXSMM_SME_P_ALL, LIBXSMM_AARCH64_SVE_TYPE_D );
}

/* whilelt pn, xn, xm, vlx2/vlx4 (counter) or whilelt p, xn, xm for the lanes of the element type */
LIBXSMM_API_INLINE void libxsmm_sme_whilelt( const libxsmm_sme_type* t, libxsmm_generated_code* c, unsigned int pred, unsigned int nvec,
                                                unsigned int xn, unsigned int xm ) {
  if ( 1 == nvec ) {
    libxsmm_aarch64_instruction_sve_pcompute( c, LIBXSMM_AARCH64_INSTR_SVE_WHILELT, pred, xn, LIBXSMM_AARCH64_GP_WIDTH_X, xm,
                                              LIBXSMM_AARCH64_SVE_PATTERN_ALL, (libxsmm_aarch64_sve_type)t->sve_type );
  } else {
    libxsmm_aarch64_instruction_set_predication_as_counter( c, LIBXSMM_AARCH64_INSTR_SVE2_WHILELT, pred, xn, (4 == nvec) ? 1 : 0,
                                                            xm, t->sve_type );
  }
}

/* predicate for nlanes active lanes of an nvec-vector access; all lanes: p0 / pn8 */
LIBXSMM_API_INLINE unsigned int libxsmm_sme_pred( const libxsmm_sme_type* t, libxsmm_generated_code* c, unsigned int nlanes, unsigned int nvec,
                                                     unsigned int pred ) {
  if ( nlanes >= t->vl * nvec ) {
    return (1 == nvec) ? LIBXSMM_SME_P_ALL : LIBXSMM_SME_PN_ALL;
  }
  libxsmm_aarch64_instruction_alu_set_imm64( c, LIBXSMM_SME_X_T0, nlanes );
  libxsmm_sme_whilelt( t, c, pred, nvec, LIBXSMM_SME_XZR, LIBXSMM_SME_X_T0 );
  return pred;
}

/* ------------------------------------------------------------------------------------ op pool */
LIBXSMM_API_INLINE unsigned int libxsmm_sme_op_begin( libxsmm_sme_ctx* x ) {
  libxsmm_sme_op* l_op;
  if ( x->nops >= x->ops_cap || x->words_cap - x->nwords < LIBXSMM_SME_OP_WORDS ) {
    LIBXSMM_HANDLE_ERROR( x->code, LIBXSMM_ERR_BUFFER_TOO_SMALL );
    return 0;
  }
  l_op = &x->ops[x->nops];
  l_op->w_off = x->nwords;
  l_op->w_cnt = 0;
  l_op->d_off = x->ndeps;
  l_op->d_cnt = 0;
  l_op->vec = 0;
  l_op->k = -1;
  x->opcode.generated_code = x->words + x->nwords;
  x->opcode.buffer_size = LIBXSMM_SME_IW * (x->words_cap - x->nwords);
  x->opcode.code_size = 0;
  return x->nops++;
}

LIBXSMM_API_INLINE void libxsmm_sme_op_dep( libxsmm_sme_ctx* x, unsigned int op, unsigned int dep, unsigned int dist ) {
  if ( x->ndeps + LIBXSMM_SME_DEPW > x->deps_cap ) {
    LIBXSMM_HANDLE_ERROR( x->code, LIBXSMM_ERR_BUFFER_TOO_SMALL );
    return;
  }
  x->deps[x->ndeps++] = dep;
  x->deps[x->ndeps++] = dist;
  x->ops[op].d_cnt++;
}

LIBXSMM_API_INLINE void libxsmm_sme_op_end( libxsmm_sme_ctx* x, unsigned int op, int vec ) {
  if ( 0 != x->opcode.last_error ) {
    LIBXSMM_HANDLE_ERROR( x->code, x->opcode.last_error );
    return;
  }
  x->ops[op].w_cnt = x->opcode.code_size / LIBXSMM_SME_IW;
  x->ops[op].vec = vec;
  x->nwords += x->ops[op].w_cnt;
}

LIBXSMM_API_INLINE void libxsmm_sme_op_emit( libxsmm_sme_ctx* x, unsigned int op ) {
  libxsmm_generated_code* c = x->code;
  const libxsmm_sme_op* l_op = &x->ops[op];
  unsigned int l_i;
  if ( c->buffer_size - c->code_size < LIBXSMM_SME_IW * l_op->w_cnt ) {
    LIBXSMM_HANDLE_ERROR( c, LIBXSMM_ERR_BUFFER_TOO_SMALL );
    return;
  }
  for ( l_i = 0; l_i < l_op->w_cnt; ++l_i ) {
    ((unsigned int*)c->generated_code)[c->code_size / LIBXSMM_SME_IW] = x->words[l_op->w_off + l_i];
    c->code_size += LIBXSMM_SME_IW;
  }
}

/* ------------------------------------------------------------------------------------ prologue / epilogue */
LIBXSMM_API_INLINE void libxsmm_sme_prologue( libxsmm_sme_ctx* x ) {
  libxsmm_generated_code* c = x->code;
  const libxsmm_sme_type* t = &x->t;
  const int l_off_a = (int)offsetof( libxsmm_gemm_param, a );   /* a.primary etc.: the first member */
  const int l_off_b = (int)offsetof( libxsmm_gemm_param, b );
  const int l_off_c = (int)offsetof( libxsmm_gemm_param, c );

  libxsmm_aarch64_instruction_open_stream( c, LIBXSMM_SME_SAVE );
  /* x0 = param struct; TT: A' = B, B' = A */
  libxsmm_aarch64_instruction_alu_move( c, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF, LIBXSMM_SME_X(0), LIBXSMM_AARCH64_GP_REG_UNDEF,
                                        (0 != x->swap) ? l_off_a : l_off_b, LIBXSMM_SME_X_B );
  libxsmm_aarch64_instruction_alu_move( c, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF, LIBXSMM_SME_X(0), LIBXSMM_AARCH64_GP_REG_UNDEF,
                                        l_off_c, LIBXSMM_SME_X_C );
  libxsmm_aarch64_instruction_alu_move( c, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF, LIBXSMM_SME_X(0), LIBXSMM_AARCH64_GP_REG_UNDEF,
                                        (0 != x->swap) ? l_off_b : l_off_a, LIBXSMM_SME_X_A );
  /* workspace on the stack, aligned, LIBXSMM_SME_WS_GAP below the register save area */
  libxsmm_aarch64_instruction_alu_compute_imm12( c, LIBXSMM_AARCH64_INSTR_GP_ADD_I, LIBXSMM_AARCH64_GP_REG_XSP, LIBXSMM_SME_X_SP, 0, 0 );
  if ( 0 != x->ws_bytes ) {
    libxsmm_sme_add_imm( c, LIBXSMM_SME_X_T0, LIBXSMM_AARCH64_GP_REG_XSP,
                            -(long long)(x->ws_bytes + LIBXSMM_SME_WS_ALIGN + LIBXSMM_SME_WS_GAP) );
    libxsmm_aarch64_instruction_alu_set_imm64( c, LIBXSMM_SME_X_T1, ~(unsigned long long)(LIBXSMM_SME_WS_ALIGN - 1) );
    libxsmm_sme_alu_reg( c, LIBXSMM_AARCH64_INSTR_GP_AND_SR, LIBXSMM_SME_X_WS, LIBXSMM_SME_X_T0, LIBXSMM_SME_X_T1, 0 );
    libxsmm_aarch64_instruction_alu_compute_imm12( c, LIBXSMM_AARCH64_INSTR_GP_ADD_I, LIBXSMM_SME_X_WS, LIBXSMM_AARCH64_GP_REG_XSP, 0, 0 );
  }
  /* leading dimensions in bytes (other strides are immediates), k-stride of op(A) */
  libxsmm_aarch64_instruction_alu_set_imm64( c, LIBXSMM_SME_X_LDB, (unsigned long long)t->eb * x->ldb );
  libxsmm_aarch64_instruction_alu_set_imm64( c, LIBXSMM_SME_X_LDC, (unsigned long long)t->eb * x->ldc );
  libxsmm_aarch64_instruction_alu_set_imm64( c, LIBXSMM_SME_X_KA, (unsigned long long)t->eb * ((0 != x->a_packed) ? x->mpad : x->lda) );

  libxsmm_aarch64_instruction_sm( c, LIBXSMM_AARCH64_INSTR_SME_SMSTART );
  libxsmm_aarch64_instruction_sve_pcompute( c, LIBXSMM_AARCH64_INSTR_SVE_PTRUE, LIBXSMM_SME_P_ALL, LIBXSMM_AARCH64_GP_REG_UNDEF,
                                            LIBXSMM_AARCH64_GP_WIDTH_W, LIBXSMM_AARCH64_GP_REG_UNDEF, LIBXSMM_AARCH64_SVE_PATTERN_ALL,
                                            (libxsmm_aarch64_sve_type)t->ptrue_type );
  libxsmm_aarch64_instruction_set_ptrue_as_counter_sve2( c, LIBXSMM_AARCH64_INSTR_SVE2_PTRUE_AS_COUNTER, LIBXSMM_SME_PN_ALL );
  libxsmm_sme_wset( t, c );
  if ( 0 != x->beta0 ) {
    /* C is only stored: one dummy load of C keeps the store stream to the same lines (call after
     * call) out of a slow state of the SME unit; its value is never used */
    const unsigned int l_p = libxsmm_sme_pred( t, c, LIBXSMM_MIN(t->vl, (0 != x->swap) ? x->n : x->m), 1, LIBXSMM_SME_P_TMP );
    libxsmm_sme_ldst( t, c, 0, LIBXSMM_SME_Z_DUMMY, 1, 0, LIBXSMM_SME_X_C, 0, l_p );
  }
}

LIBXSMM_API_INLINE void libxsmm_sme_epilogue( libxsmm_sme_ctx* x ) {
  libxsmm_aarch64_instruction_sm( x->code, LIBXSMM_AARCH64_INSTR_SME_SMSTOP );
  libxsmm_aarch64_instruction_alu_compute_imm12( x->code, LIBXSMM_AARCH64_INSTR_GP_ADD_I, LIBXSMM_SME_X_SP, LIBXSMM_AARCH64_GP_REG_XSP, 0, 0 );
  libxsmm_aarch64_instruction_close_stream( x->code, LIBXSMM_SME_SAVE );
}

/* ------------------------------------------------------------------------------------ packing through ZA */
/* one round: kr <= 2VL k x jr <= 2VL columns at src (columns contiguous over k, col_bytes apart)
 * -> rows dst[k][0..2VL) (row stride row_bytes). Columns go into horizontal slices of the 4 tiles
 * (tile jh: k 0..VL-1, tile 2+jh: k VL..2VL-1 of columns VL jh..), rows come out of vertical slices. */
LIBXSMM_API_INLINE void libxsmm_sme_pack_round( libxsmm_sme_ctx* x, unsigned int src, long long col_bytes, unsigned int kr, unsigned int jr,
                                                   unsigned int dst, unsigned int row_bytes ) {
  libxsmm_generated_code* c = x->code;
  const libxsmm_sme_type* t = &x->t;
  const unsigned int l_pk = libxsmm_sme_pred( t, c, kr, 2, LIBXSMM_SME_PN_PK );
  const unsigned int l_halves = libxsmm_sme_cdiv( jr, t->vl );
  unsigned int l_c, l_q, l_i, l_cc, l_nn;
  for ( l_c = 0; l_c < libxsmm_sme_cdiv( jr, 4 ); ++l_c ) {   /* groups of 4 columns */
    const unsigned int l_r = LIBXSMM_SME_Z_OP + 4 * (l_c % 2);
    const unsigned int l_jh = l_c / t->r;
    for ( l_q = 0; l_q < 4; ++l_q ) {
      const unsigned int l_j = 4 * l_c + l_q;
      if ( l_j >= jr ) {
        libxsmm_sme_zeroz( c, l_r + l_q );
        libxsmm_sme_zeroz( c, l_r + LIBXSMM_SME_ZSTRIDE2 + l_q );
        continue;
      }
      libxsmm_sme_add_imm( c, LIBXSMM_SME_X_T0, src, col_bytes * l_j );
      libxsmm_sme_ldst( t, c, 0, l_r + l_q, 2, 1, LIBXSMM_SME_X_T0, 0, l_pk );
    }
    libxsmm_sme_mova( t, c, 1, 0, l_jh, l_c % t->r, l_r );
    if ( kr > t->vl ) {
      libxsmm_sme_mova( t, c, 1, 0, LIBXSMM_SME_TDUMP + l_jh, l_c % t->r, l_r + LIBXSMM_SME_ZSTRIDE2 );
    }
  }
  for ( l_i = 0; l_i < libxsmm_sme_cdiv( kr, t->vl ); ++l_i ) {
    for ( l_cc = 0; l_cc < t->r; ++l_cc ) {   /* groups of 4 k */
      const unsigned int l_rr = LIBXSMM_SME_Z_C + 4 * (l_cc % 2);
      const unsigned int l_k0 = t->vl * l_i + 4 * l_cc;
      if ( l_k0 >= kr ) break;
      libxsmm_sme_mova( t, c, 0, 1, LIBXSMM_SME_TDUMP * l_i, l_cc, l_rr );
      if ( l_halves > 1 ) {
        libxsmm_sme_mova( t, c, 0, 1, LIBXSMM_SME_TDUMP * l_i + 1, l_cc, l_rr + LIBXSMM_SME_ZSTRIDE2 );
      }
      for ( l_nn = 0; l_nn < 4; ++l_nn ) {
        libxsmm_sme_add_imm( c, LIBXSMM_SME_X_T0, dst, (long long)(l_k0 + l_nn) * row_bytes );
        if ( l_halves > 1 ) {
          libxsmm_sme_ldst( t, c, 1, l_rr + l_nn, 2, 1, LIBXSMM_SME_X_T0, 0, LIBXSMM_SME_PN_ALL );
        } else {
          libxsmm_sme_ldst( t, c, 1, l_rr + l_nn, 1, 0, LIBXSMM_SME_X_T0, 0, LIBXSMM_SME_P_ALL );
        }
      }
    }
  }
  libxsmm_aarch64_instruction_sme_zero( c, LIBXSMM_SME_ZA_ALL );
}

/* transpose a K x ncols column-major piece (columns contiguous over k, col_bytes apart, at src)
 * into rows dst[k][0 .. ncols) (row stride row_bytes, at dst), loops over identical rounds.
 * Rows up to the next multiple of 2VL and lanes up to the next multiple of 2VL are written too.
 * Uses x10, x21-x25. */
LIBXSMM_API_INLINE void libxsmm_sme_pack( libxsmm_sme_ctx* x, unsigned int src, long long col_bytes, unsigned int K, unsigned int ncols,
                                             unsigned int dst, unsigned int row_bytes ) {
  libxsmm_generated_code* c = x->code;
  const libxsmm_sme_type* t = &x->t;
  const long long l_blk_bytes = (long long)t->blk * t->eb;   /* a full round: k of a column, elements of a row */
  unsigned int l_kr[LIBXSMM_SME_NPART], l_kc[LIBXSMM_SME_NPART];   /* k of a round and number of rounds: full rounds, edge round */
  unsigned int l_jr[LIBXSMM_SME_NPART], l_jc[LIBXSMM_SME_NPART];   /* columns of a round and number of rounds */
  unsigned int l_nk = 0, l_nj = 0, l_a, l_b;
  if ( K >= t->blk ) { l_kr[l_nk] = t->blk; l_kc[l_nk++] = K / t->blk; }
  if ( 0 != K % t->blk ) { l_kr[l_nk] = K % t->blk; l_kc[l_nk++] = 1; }
  if ( ncols >= t->blk ) { l_jr[l_nj] = t->blk; l_jc[l_nj++] = ncols / t->blk; }
  if ( 0 != ncols % t->blk ) { l_jr[l_nj] = ncols % t->blk; l_jc[l_nj++] = 1; }
  libxsmm_sme_wset( t, c );   /* the background C update uses x12-x15 as pointers */
  libxsmm_sme_mov( c, LIBXSMM_SME_X_PK_SRCK, src );
  libxsmm_sme_mov( c, LIBXSMM_SME_X_PK_DSTK, dst );
  for ( l_a = 0; l_a < l_nk; ++l_a ) {
    if ( l_kc[l_a] > 1 ) {
      libxsmm_generator_loop_header_aarch64( c, &x->lt, LIBXSMM_SME_X_PK_LK, l_kc[l_a] );
    }
    libxsmm_sme_mov( c, LIBXSMM_SME_X_PK_SRC, LIBXSMM_SME_X_PK_SRCK );
    libxsmm_sme_mov( c, LIBXSMM_SME_X_PK_DST, LIBXSMM_SME_X_PK_DSTK );
    for ( l_b = 0; l_b < l_nj; ++l_b ) {
      if ( l_jc[l_b] > 1 ) {
        libxsmm_generator_loop_header_aarch64( c, &x->lt, LIBXSMM_SME_X_PK_LJ, l_jc[l_b] );
      }
      libxsmm_sme_pack_round( x, LIBXSMM_SME_X_PK_SRC, col_bytes, l_kr[l_a], l_jr[l_b], LIBXSMM_SME_X_PK_DST, row_bytes );
      libxsmm_sme_add_imm( c, LIBXSMM_SME_X_PK_SRC, LIBXSMM_SME_X_PK_SRC, t->blk * col_bytes );
      libxsmm_sme_add_imm( c, LIBXSMM_SME_X_PK_DST, LIBXSMM_SME_X_PK_DST, l_blk_bytes );
      if ( l_jc[l_b] > 1 ) {
        libxsmm_generator_loop_footer_aarch64( c, &x->lt, LIBXSMM_SME_X_PK_LJ, 1 );
      }
    }
    libxsmm_sme_add_imm( c, LIBXSMM_SME_X_PK_SRCK, LIBXSMM_SME_X_PK_SRCK, l_blk_bytes );
    libxsmm_sme_add_imm( c, LIBXSMM_SME_X_PK_DSTK, LIBXSMM_SME_X_PK_DSTK, (long long)t->blk * row_bytes );
    if ( l_kc[l_a] > 1 ) {
      libxsmm_generator_loop_footer_aarch64( c, &x->lt, LIBXSMM_SME_X_PK_LK, 1 );
    }
  }
}

/* ------------------------------------------------------------------------------------ packing of a plain int8 A */
/* int8: rows x 4K piece of a plain column-major A (columns lda bytes apart, at src) -> K k-steps of 32-bit
 * elements at dst (kstep_bytes apart): element i of k-step kk = A[i, 4kk .. 4kk+3], i.e., the VNNI4 format.
 * Per k-step and chunk of rows (a vector of int8 of each of the 4 columns), one byte zip of 4 vectors gives 4
 * vectors of elements. Elements up to the next multiple of VL are written too (zeros), A is not read beyond
 * its rows. Uses x10, x21-x23, x25, x26, p5, z0-z7; ZA and the slice index registers are not touched. */
LIBXSMM_API_INLINE void libxsmm_sme_pack_vnni( libxsmm_sme_ctx* x, unsigned int src, unsigned int rows, unsigned int dst,
                                                  unsigned int kstep_bytes ) {
  libxsmm_generated_code* c = x->code;
  const libxsmm_sme_type* t = &x->t;
  const unsigned int l_col[LIBXSMM_SME_I8_PACK] = { LIBXSMM_SME_X_PV_COL0, LIBXSMM_SME_X_PV_COL1,
                                                       LIBXSMM_SME_X_PV_COL2, LIBXSMM_SME_X_PV_COL3 };
  const unsigned int l_crows = LIBXSMM_SME_VBYTES;                            /* rows of a chunk: a vector of int8 */
  const unsigned int l_cbytes = LIBXSMM_SME_I8_PACK * LIBXSMM_SME_VBYTES;  /* bytes of a packed chunk */
  const unsigned int l_nch = libxsmm_sme_cdiv( rows, l_crows );
  unsigned int l_pe = LIBXSMM_SME_P_ALL, l_base = 0, l_ch, l_q, l_v, l_n;
  for ( l_q = 0; l_q < LIBXSMM_SME_I8_PACK; ++l_q ) {
    libxsmm_sme_add_imm( c, l_col[l_q], src, (long long)l_q * x->lda );
  }
  libxsmm_sme_mov( c, LIBXSMM_SME_X_PV_DST, dst );
  if ( 0 != rows % l_crows ) {   /* rows of the last chunk */
    libxsmm_aarch64_instruction_alu_set_imm64( c, LIBXSMM_SME_X_T0, rows % l_crows );
    libxsmm_aarch64_instruction_sve_pcompute( c, LIBXSMM_AARCH64_INSTR_SVE_WHILELT, LIBXSMM_SME_P_TMP, LIBXSMM_SME_XZR,
                                              LIBXSMM_AARCH64_GP_WIDTH_X, LIBXSMM_SME_X_T0, LIBXSMM_AARCH64_SVE_PATTERN_ALL,
                                              LIBXSMM_AARCH64_SVE_TYPE_B );
    l_pe = LIBXSMM_SME_P_TMP;
  }
  if ( x->k > 1 ) {
    libxsmm_generator_loop_header_aarch64( c, &x->lt, LIBXSMM_SME_X_PV_LK, x->k );
  }
  for ( l_ch = 0; l_ch < l_nch; ++l_ch ) {
    const unsigned int l_r = LIBXSMM_MIN( l_crows, rows - l_crows * l_ch );
    const unsigned int l_nv = libxsmm_sme_cdiv( l_r, t->vl );   /* vectors of elements of the chunk */
    unsigned int l_o = l_ch - l_base;                              /* chunk relative to the pointers */
    if ( l_o >= LIBXSMM_SME_OFFW || (0 != l_o && l_nv < 4) ) {   /* out of reach of the vector offsets */
      for ( l_q = 0; l_q < LIBXSMM_SME_I8_PACK; ++l_q ) {
        libxsmm_sme_add_imm( c, l_col[l_q], l_col[l_q], (long long)l_o * l_crows );
      }
      libxsmm_sme_add_imm( c, LIBXSMM_SME_X_PV_DST, LIBXSMM_SME_X_PV_DST, (long long)l_o * l_cbytes );
      l_base = l_ch;
      l_o = 0;
    }
    for ( l_q = 0; l_q < LIBXSMM_SME_I8_PACK; ++l_q ) {
      libxsmm_aarch64_instruction_sve_move( c, LIBXSMM_AARCH64_INSTR_SVE_LD1B_I_OFF, l_col[l_q], LIBXSMM_AARCH64_GP_REG_UNDEF, (int)l_o,
                                            LIBXSMM_SME_Z_PV_COL + l_q, (l_r < l_crows) ? l_pe : LIBXSMM_SME_P_ALL );
    }
    libxsmm_aarch64_instruction_sme2_zip( c, LIBXSMM_AARCH64_INSTR_SME2_ZIP_4_B, LIBXSMM_SME_Z_PV_COL, LIBXSMM_SME_Z_PV_OUT );
    for ( l_v = 0; l_v < l_nv; l_v += l_n ) {   /* 4, 2 + 1, 2 or 1 vectors */
      l_n = (l_nv - l_v >= 4) ? 4 : ((l_nv - l_v >= 2) ? 2 : 1);
      libxsmm_sme_ldst( t, c, 1, LIBXSMM_SME_Z_PV_OUT + l_v, l_n, 0, LIBXSMM_SME_X_PV_DST, (int)(4 * l_o + l_v),
                           (1 == l_n) ? LIBXSMM_SME_P_ALL : LIBXSMM_SME_PN_ALL );
    }
  }
  if ( x->k > 1 ) {
    for ( l_q = 0; l_q < LIBXSMM_SME_I8_PACK; ++l_q ) {
      libxsmm_sme_add_imm( c, l_col[l_q], l_col[l_q], (long long)LIBXSMM_SME_I8_PACK * x->lda - (long long)l_base * l_crows );
    }
    libxsmm_sme_add_imm( c, LIBXSMM_SME_X_PV_DST, LIBXSMM_SME_X_PV_DST, (long long)kstep_bytes - (long long)l_base * l_cbytes );
    libxsmm_generator_loop_footer_aarch64( c, &x->lt, LIBXSMM_SME_X_PV_LK, 1 );
  }
}

/* ------------------------------------------------------------------------------------ blocks: tiles, operands */
LIBXSMM_API_INLINE unsigned int libxsmm_sme_tile( const libxsmm_sme_block* b, unsigned int ib, unsigned int jb ) {
  return b->tm * jb + ib;
}

/* operand registers of k-step kk (3 sets): blocks of <= 2x2 tiles: A in z4s, z4s+1, B in z4s+2, z4s+3;
 * 1 x 3..4 tiles: A in z12+s, B in z4s..z4s+3; 3..4 x 1 tiles: A in z4s..z4s+3, B in z12+s */
LIBXSMM_API_INLINE void libxsmm_sme_opregs( const libxsmm_sme_block* b, unsigned int kk, unsigned int* za, unsigned int* nza,
                                               unsigned int* zb, unsigned int* nzb ) {
  const unsigned int l_s = kk % LIBXSMM_SME_NSETS;
  const unsigned int l_z = LIBXSMM_SME_Z_OP + 4 * l_s;
  if ( b->tm <= LIBXSMM_SME_TDUMP && b->tn <= LIBXSMM_SME_TDUMP ) {
    *za = l_z; *nza = b->tm; *zb = l_z + LIBXSMM_SME_TDUMP; *nzb = b->tn;
  } else if ( 1 == b->tm ) {
    *za = LIBXSMM_SME_Z_OP1 + l_s; *nza = 1; *zb = l_z; *nzb = 4;
  } else {
    *za = l_z; *nza = 4; *zb = LIBXSMM_SME_Z_OP1 + l_s; *nzb = 1;
  }
}

LIBXSMM_API_INLINE void libxsmm_sme_load( libxsmm_sme_ctx* x, const libxsmm_sme_block* b, unsigned int kk, unsigned int pa, unsigned int pb ) {
  libxsmm_generated_code* c = x->code;
  unsigned int l_za, l_nza, l_zb, l_nzb;
  libxsmm_sme_opregs( b, kk, &l_za, &l_nza, &l_zb, &l_nzb );
  libxsmm_sme_ldst( &x->t, c, 0, l_za, l_nza, 0, LIBXSMM_SME_X_PA, 0, pa );
  if ( LIBXSMM_AARCH64_GP_REG_UNDEF != x->a_stride_reg ) {
    libxsmm_sme_alu_reg( c, LIBXSMM_AARCH64_INSTR_GP_ADD_SR, LIBXSMM_SME_X_PA, LIBXSMM_SME_X_PA, x->a_stride_reg, 0 );
  } else {
    libxsmm_sme_add_imm( c, LIBXSMM_SME_X_PA, LIBXSMM_SME_X_PA, x->a_stride_imm );
  }
  libxsmm_sme_ldst( &x->t, c, 0, l_zb, l_nzb, 0, LIBXSMM_SME_X_PB, 0, pb );
  if ( LIBXSMM_AARCH64_GP_REG_UNDEF != x->b_stride_reg ) {
    libxsmm_sme_alu_reg( c, LIBXSMM_AARCH64_INSTR_GP_ADD_SR, LIBXSMM_SME_X_PB, LIBXSMM_SME_X_PB, x->b_stride_reg, 0 );
  } else {
    libxsmm_sme_add_imm( c, LIBXSMM_SME_X_PB, LIBXSMM_SME_X_PB, x->b_stride_imm );
  }
}

/* MOPA i (tile rows fastest) of k-step kk */
LIBXSMM_API_INLINE void libxsmm_sme_mopa_one( libxsmm_sme_ctx* x, const libxsmm_sme_block* b, unsigned int kk, unsigned int i ) {
  const unsigned int l_ib = i % b->tm, l_jb = i / b->tm;
  unsigned int l_za, l_nza, l_zb, l_nzb;
  libxsmm_sme_opregs( b, kk, &l_za, &l_nza, &l_zb, &l_nzb );
  libxsmm_sme_mopa( &x->t, x->code, libxsmm_sme_tile( b, l_ib, l_jb ), l_zb + l_jb, l_za + l_ib );
}

/* predicates of the operand loads of a block */
LIBXSMM_API_INLINE void libxsmm_sme_oppreds( libxsmm_sme_ctx* x, const libxsmm_sme_block* b, unsigned int* pa, unsigned int* pb ) {
  unsigned int l_za, l_nza, l_zb, l_nzb;
  libxsmm_sme_opregs( b, 0, &l_za, &l_nza, &l_zb, &l_nzb );
  *pa = libxsmm_sme_pred( &x->t, x->code, b->mb, l_nza, (1 == l_nza) ? LIBXSMM_SME_P_A : LIBXSMM_SME_PN_A );
  *pb = libxsmm_sme_pred( &x->t, x->code, b->nb, l_nzb, (1 == l_nzb) ? LIBXSMM_SME_P_B : LIBXSMM_SME_PN_B );
}

/* ------------------------------------------------------------------------------------ dump mode */
LIBXSMM_API_INLINE void libxsmm_sme_prev_ptr( libxsmm_sme_ctx* x, unsigned int kind ) {
  libxsmm_generated_code* c = x->code;
  if ( LIBXSMM_SME_PREV_WITHIN == kind ) {
    if ( 0 != x->swap ) {   /* blocks step along C columns */
      libxsmm_sme_alu_reg( c, LIBXSMM_AARCH64_INSTR_GP_SUB_SR, LIBXSMM_SME_X_CST, LIBXSMM_SME_X_CBLK, LIBXSMM_SME_X_LDC, x->t.blk_log2 );
    } else {
      libxsmm_sme_add_imm( c, LIBXSMM_SME_X_CST, LIBXSMM_SME_X_CBLK, -LIBXSMM_SME_BLKB );
    }
    libxsmm_sme_mov( c, LIBXSMM_SME_X_CCOL, LIBXSMM_SME_X_LDC );
  } else {
    libxsmm_sme_mov( c, LIBXSMM_SME_X_CST, LIBXSMM_SME_X_PREV );
    libxsmm_sme_mov( c, LIBXSMM_SME_X_CCOL, LIBXSMM_SME_X_PREVLD );
  }
}

/* pointers and predicate of the background update of the predecessor: x12 = x14 = its C,
 * x15 = column stride, x13 = dump, pn14 = its rows */
LIBXSMM_API_INLINE void libxsmm_sme_bg_setup( libxsmm_sme_ctx* x, const libxsmm_sme_prev* p ) {
  libxsmm_generated_code* c = x->code;
  libxsmm_sme_prev_ptr( x, p->kind );
  libxsmm_sme_mov( c, LIBXSMM_SME_X_CLD, LIBXSMM_SME_X_CST );
  libxsmm_sme_add_imm( c, LIBXSMM_SME_X_DUMP, LIBXSMM_SME_X_WS, x->dump_off );
  libxsmm_aarch64_instruction_alu_set_imm64( c, LIBXSMM_SME_X_T0, p->mb );
  libxsmm_sme_whilelt( &x->t, c, LIBXSMM_SME_PN_CU, 2, LIBXSMM_SME_XZR, LIBXSMM_SME_X_T0 );
}

/* ZA -> dump: column c (2VL rows) at ws + dump_off + LIBXSMM_SME_BLKB*c; swap: ZA holds C^T, vertical slices */
LIBXSMM_API_INLINE void libxsmm_sme_dump_readout( libxsmm_sme_ctx* x, const libxsmm_sme_block* b ) {
  libxsmm_generated_code* c = x->code;
  const libxsmm_sme_type* t = &x->t;
  const unsigned int l_nouter = (0 != x->swap) ? b->tm : b->tn;   /* tiles along the C columns */
  const unsigned int l_ninner = (0 != x->swap) ? b->tn : b->tm;   /* tiles along the C rows */
  const unsigned int l_ncols = (0 != x->swap) ? b->mb : b->nb;
  unsigned int l_nbk = 0, l_o, l_s0, l_i, l_q;
  libxsmm_sme_wset( t, c );
  libxsmm_sme_add_imm( c, LIBXSMM_SME_X_T0, LIBXSMM_SME_X_WS, x->dump_off );
  for ( l_o = 0; l_o < l_nouter; ++l_o ) {
    for ( l_s0 = 0; l_s0 < t->vl; l_s0 += 4 ) {
      const unsigned int l_sh = 4 * (l_nbk % 2);   /* alternate register banks */
      if ( t->vl * l_o + l_s0 >= l_ncols ) continue;
      ++l_nbk;
      for ( l_i = 0; l_i < l_ninner; ++l_i ) {
        const unsigned int l_tile = (0 != x->swap) ? libxsmm_sme_tile( b, l_o, l_i ) : libxsmm_sme_tile( b, l_i, l_o );
        libxsmm_sme_mova( t, c, 0, x->swap, l_tile, l_s0 / 4, LIBXSMM_SME_Z_C + LIBXSMM_SME_ZSTRIDE2 * l_i + l_sh );
      }
      for ( l_q = 0; l_q < 4; ++l_q ) {
        const unsigned int l_col = t->vl * l_o + l_s0 + l_q;
        if ( l_col >= l_ncols ) continue;
        if ( 0 == l_col % LIBXSMM_SME_OFFW && 0 != l_col ) {
          libxsmm_sme_add_imm( c, LIBXSMM_SME_X_T0, LIBXSMM_SME_X_T0, LIBXSMM_SME_OFFW * LIBXSMM_SME_BLKB );
        }
        if ( 1 == l_ninner ) {
          libxsmm_sme_add_imm( c, LIBXSMM_SME_X_T1, LIBXSMM_SME_X_T0, (l_col % LIBXSMM_SME_OFFW) * LIBXSMM_SME_BLKB );
          libxsmm_sme_ldst( t, c, 1, LIBXSMM_SME_Z_C + l_q + l_sh, 1, 0, LIBXSMM_SME_X_T1, 0, LIBXSMM_SME_P_ALL );
        } else {
          libxsmm_sme_ldst( t, c, 1, LIBXSMM_SME_Z_C + l_q + l_sh, 2, 1, LIBXSMM_SME_X_T0,
                               (int)(l_col % LIBXSMM_SME_OFFW) * 2, LIBXSMM_SME_PN_ALL );
        }
      }
    }
  }
}

/* registers of column c of the background C update: dump in z, z+1 and C in z+2, z+3 (2 vectors each) */
LIBXSMM_API_INLINE unsigned int libxsmm_sme_cureg( unsigned int c ) {
  return LIBXSMM_SME_Z_C + 4 * (c % (LIBXSMM_SME_NZ_C / 4));
}

/* C (x14, mb x nb, column stride x15) = dump + beta*C */
LIBXSMM_API_INLINE void libxsmm_sme_sync_update( libxsmm_sme_ctx* x, unsigned int mb, unsigned int nb ) {
  libxsmm_generated_code* c = x->code;
  const libxsmm_sme_type* t = &x->t;
  unsigned int l_c, l_h;
  libxsmm_sme_mov( c, LIBXSMM_SME_X_CLD, LIBXSMM_SME_X_CST );
  libxsmm_sme_add_imm( c, LIBXSMM_SME_X_DUMP, LIBXSMM_SME_X_WS, x->dump_off );
  libxsmm_aarch64_instruction_alu_set_imm64( c, LIBXSMM_SME_X_T0, mb );
  libxsmm_sme_whilelt( t, c, LIBXSMM_SME_PN_CU, 2, LIBXSMM_SME_XZR, LIBXSMM_SME_X_T0 );
  for ( l_c = 0; l_c < nb + LIBXSMM_SME_SYNC_LAG; ++l_c ) {
    if ( l_c < nb ) {
      const unsigned int l_r = libxsmm_sme_cureg( l_c );
      libxsmm_sme_ldst( t, c, 0, l_r, 2, 0, LIBXSMM_SME_X_DUMP, 0, LIBXSMM_SME_PN_ALL );
      libxsmm_sme_add_imm( c, LIBXSMM_SME_X_DUMP, LIBXSMM_SME_X_DUMP, LIBXSMM_SME_BLKB );
      if ( 0 == x->beta0 ) {
        libxsmm_sme_ldst( t, c, 0, l_r + 2, 2, 0, LIBXSMM_SME_X_CLD, 0, LIBXSMM_SME_PN_CU );
        libxsmm_sme_alu_reg( c, LIBXSMM_AARCH64_INSTR_GP_ADD_SR, LIBXSMM_SME_X_CLD, LIBXSMM_SME_X_CLD, LIBXSMM_SME_X_CCOL, 0 );
      }
    }
    if ( l_c >= LIBXSMM_SME_SYNC_LAG ) {
      const unsigned int l_r = libxsmm_sme_cureg( l_c - LIBXSMM_SME_SYNC_LAG );
      if ( 0 == x->beta0 ) {
        for ( l_h = 0; l_h < 2; ++l_h ) {
          libxsmm_sme_add( t, c, l_r + l_h, l_r + l_h, l_r + 2 + l_h );
        }
      }
      libxsmm_sme_ldst( t, c, 1, l_r, 2, 0, LIBXSMM_SME_X_CST, 0, LIBXSMM_SME_PN_CU );
      libxsmm_sme_alu_reg( c, LIBXSMM_AARCH64_INSTR_GP_ADD_SR, LIBXSMM_SME_X_CST, LIBXSMM_SME_X_CST, LIBXSMM_SME_X_CCOL, 0 );
    }
  }
}

/* background C update in the rolled k-loop: chunks of cpi columns per iteration of
 * LIBXSMM_SME_KUNROLL k-steps; which: LIBXSMM_SME_IT_LOAD / _BOTH / _STORE.
 * Column c of a chunk lives in z(16+4c) .. z(19+4c): dump (2 vectors), C (2 vectors); one add per k-step. */
LIBXSMM_API_INLINE void libxsmm_sme_iter_ops( libxsmm_sme_ctx* x, unsigned int which, unsigned int cpi, unsigned int kk ) {
  libxsmm_generated_code* c = x->code;
  const libxsmm_sme_type* t = &x->t;
  unsigned int l_c, l_h;
  for ( l_c = 0; l_c < cpi; ++l_c ) {
    const unsigned int l_r = libxsmm_sme_cureg( l_c );
    const unsigned int l_k0 = 2 * l_c;   /* k-step of the first add of the column */
    if ( LIBXSMM_SME_IT_BOTH == which || LIBXSMM_SME_IT_STORE == which ) {
      for ( l_h = 0; l_h < 2; ++l_h ) {
        if ( 0 == x->beta0 && kk == l_k0 + l_h ) {
          libxsmm_sme_add( t, c, l_r + l_h, l_r + l_h, l_r + 2 + l_h );
        }
      }
      if ( kk == l_k0 + 1 + LIBXSMM_SME_SDIST ) {   /* after the second (last) add of the column */
        libxsmm_sme_ldst( t, c, 1, l_r, 2, 0, LIBXSMM_SME_X_CST, 0, LIBXSMM_SME_PN_CU );
        libxsmm_sme_alu_reg( c, LIBXSMM_AARCH64_INSTR_GP_ADD_SR, LIBXSMM_SME_X_CST, LIBXSMM_SME_X_CST, LIBXSMM_SME_X_CCOL, 0 );
      }
    }
    if ( (LIBXSMM_SME_IT_LOAD == which || LIBXSMM_SME_IT_BOTH == which) && kk == LIBXSMM_MIN(l_k0 + 2 + LIBXSMM_SME_SDIST, LIBXSMM_SME_KUNROLL - 1) ) {
      libxsmm_sme_ldst( t, c, 0, l_r, 2, 0, LIBXSMM_SME_X_DUMP, 0, LIBXSMM_SME_PN_ALL );
      libxsmm_sme_add_imm( c, LIBXSMM_SME_X_DUMP, LIBXSMM_SME_X_DUMP, LIBXSMM_SME_BLKB );
      if ( 0 == x->beta0 ) {
        libxsmm_sme_ldst( t, c, 0, l_r + 2, 2, 0, LIBXSMM_SME_X_CLD, 0, LIBXSMM_SME_PN_CU );
        libxsmm_sme_alu_reg( c, LIBXSMM_AARCH64_INSTR_GP_ADD_SR, LIBXSMM_SME_X_CLD, LIBXSMM_SME_X_CLD, LIBXSMM_SME_X_CCOL, 0 );
      }
    }
  }
}

/* cnt iterations of LIBXSMM_SME_KUNROLL k-steps starting at k-step k0 (a multiple of LIBXSMM_SME_NSETS) */
LIBXSMM_API_INLINE void libxsmm_sme_iters( libxsmm_sme_ctx* x, const libxsmm_sme_block* b, unsigned int k0, unsigned int cnt,
                                              unsigned int which, unsigned int cpi, unsigned int pa, unsigned int pb ) {
  libxsmm_generated_code* c = x->code;
  const unsigned int l_nf = b->tm * b->tn;
  unsigned int l_kk, l_i;
  if ( 0 == cnt ) return;
  if ( cnt > 1 ) {
    libxsmm_generator_loop_header_aarch64( c, &x->lt, LIBXSMM_SME_X_LK, cnt );
  }
  for ( l_kk = 0; l_kk < LIBXSMM_SME_KUNROLL; ++l_kk ) {
    libxsmm_sme_load( x, b, k0 + l_kk + LIBXSMM_SME_DIST, pa, pb );
    for ( l_i = 0; l_i < l_nf; ++l_i ) {
      libxsmm_sme_mopa_one( x, b, k0 + l_kk, l_i );
      if ( 0 == l_i && LIBXSMM_SME_IT_NONE != which ) {
        libxsmm_sme_iter_ops( x, which, cpi, l_kk );
      }
    }
  }
  if ( cnt > 1 ) {
    libxsmm_generator_loop_footer_aarch64( c, &x->lt, LIBXSMM_SME_X_LK, 1 );
  }
}

/* one block in dump mode with a rolled k-loop: op(A) from x21, op(B) from x22; the C update of
 * the predecessor p runs in the background of the k-loop if it fits, else after it */
LIBXSMM_API_INLINE void libxsmm_sme_block_dump( libxsmm_sme_ctx* x, const libxsmm_sme_block* b, const libxsmm_sme_prev* p ) {
  libxsmm_generated_code* c = x->code;
  const unsigned int K = x->k, D = LIBXSMM_SME_DIST, U = LIBXSMM_SME_KUNROLL;
  const unsigned int l_niter = (K - D) / U;
  const unsigned int l_nf = b->tm * b->tn;
  const unsigned int l_s0 = LIBXSMM_SME_START;
  unsigned int l_pa, l_pb, l_cpi = 0, l_nch = 0, l_kk, l_i;
  libxsmm_sme_oppreds( x, b, &l_pa, &l_pb );
  libxsmm_aarch64_instruction_sme_zero( c, LIBXSMM_SME_ZA_ALL );
  if ( NULL != p ) {   /* columns per iteration: as few as fit (one register set per column at most) */
    const unsigned int l_try[] = { 1, 2, LIBXSMM_SME_NZ_C / 4 };
    for ( l_i = 0; l_i < sizeof(l_try) / sizeof(*l_try); ++l_i ) {
      if ( 0 == p->nb % l_try[l_i] && l_s0 + p->nb / l_try[l_i] + 1 <= l_niter ) {
        l_cpi = l_try[l_i];
        l_nch = p->nb / l_cpi;
        break;
      }
    }
  }
  libxsmm_sme_mov( c, LIBXSMM_SME_X_PA, LIBXSMM_SME_X_ABLK );
  libxsmm_sme_mov( c, LIBXSMM_SME_X_PB, LIBXSMM_SME_X_BBLK );
  for ( l_kk = 0; l_kk < LIBXSMM_MIN(D, K); ++l_kk ) {
    libxsmm_sme_load( x, b, l_kk, l_pa, l_pb );
  }
  if ( 0 != l_cpi ) {
    libxsmm_sme_bg_setup( x, p );
    libxsmm_sme_iters( x, b, 0, l_s0, LIBXSMM_SME_IT_NONE, l_cpi, l_pa, l_pb );
    libxsmm_sme_iters( x, b, 0, 1, LIBXSMM_SME_IT_LOAD, l_cpi, l_pa, l_pb );
    libxsmm_sme_iters( x, b, 0, l_nch - 1, LIBXSMM_SME_IT_BOTH, l_cpi, l_pa, l_pb );
    libxsmm_sme_iters( x, b, 0, 1, LIBXSMM_SME_IT_STORE, l_cpi, l_pa, l_pb );
    libxsmm_sme_iters( x, b, 0, l_niter - l_s0 - l_nch - 1, LIBXSMM_SME_IT_NONE, l_cpi, l_pa, l_pb );
  } else {
    libxsmm_sme_iters( x, b, 0, l_niter, LIBXSMM_SME_IT_NONE, 0, l_pa, l_pb );
  }
  for ( l_kk = l_niter * U; l_kk < K; ++l_kk ) {
    if ( l_kk + D < K ) {
      libxsmm_sme_load( x, b, l_kk + D, l_pa, l_pb );
    }
    for ( l_i = 0; l_i < l_nf; ++l_i ) {
      libxsmm_sme_mopa_one( x, b, l_kk, l_i );
    }
  }
  if ( NULL != p && 0 == l_cpi ) {   /* no room in the k-loop: update the predecessor now */
    libxsmm_sme_prev_ptr( x, p->kind );
    libxsmm_sme_sync_update( x, p->mb, p->nb );
  }
  libxsmm_sme_dump_readout( x, b );
}

/* dump mode for all blocks, op(B) native or packed up front (x22 base): panels of 2VL columns,
 * 2VL-row blocks + an optional edge row block; every block updates its predecessor */
LIBXSMM_API_INLINE void libxsmm_sme_bg_all( libxsmm_sme_ctx* x, unsigned int abase ) {
  libxsmm_generated_code* c = x->code;
  const libxsmm_sme_type* t = &x->t;
  unsigned int l_run, l_prev_nb = 0;
  libxsmm_sme_add_imm( c, LIBXSMM_SME_X_PREV, LIBXSMM_SME_X_WS, x->dummy_off );
  libxsmm_aarch64_instruction_alu_set_imm64( c, LIBXSMM_SME_X_PREVLD, LIBXSMM_SME_BLKB );
  libxsmm_sme_mov( c, LIBXSMM_SME_X_CPNL, LIBXSMM_SME_X_C );
  for ( l_run = 0; l_run < LIBXSMM_SME_NPART; ++l_run ) {   /* full panels, edge panel */
    const unsigned int l_nb = (0 == l_run) ? t->blk : x->nedge;
    const unsigned int l_cnt = (0 == l_run) ? x->nfull : ((0 != x->nedge) ? 1 : 0);
    libxsmm_sme_block l_full, l_edge;
    libxsmm_sme_prev l_p;
    if ( 0 == l_cnt ) continue;
    l_full.mb = t->blk; l_full.nb = l_nb; l_full.tm = LIBXSMM_SME_TDUMP; l_full.tn = libxsmm_sme_cdiv( l_nb, t->vl );
    l_edge.mb = x->medge; l_edge.nb = l_nb; l_edge.tm = libxsmm_sme_cdiv( x->medge, t->vl ); l_edge.tn = l_full.tn;
    if ( l_cnt > 1 ) {
      libxsmm_generator_loop_header_aarch64( c, &x->lt, LIBXSMM_SME_X_LPNL, l_cnt );
    }
    libxsmm_sme_mov( c, LIBXSMM_SME_X_ABLK, abase );
    libxsmm_sme_mov( c, LIBXSMM_SME_X_CBLK, LIBXSMM_SME_X_CPNL );
    l_p.mb = x->last_mb; l_p.nb = (0 == l_prev_nb) ? l_nb : l_prev_nb; l_p.kind = LIBXSMM_SME_PREV_PANEL;
    libxsmm_sme_block_dump( x, &l_full, &l_p );
    libxsmm_sme_add_imm( c, LIBXSMM_SME_X_ABLK, LIBXSMM_SME_X_ABLK, LIBXSMM_SME_BLKB );
    libxsmm_sme_add_imm( c, LIBXSMM_SME_X_CBLK, LIBXSMM_SME_X_CBLK, LIBXSMM_SME_BLKB );
    l_p.mb = t->blk; l_p.nb = l_nb; l_p.kind = LIBXSMM_SME_PREV_WITHIN;
    if ( x->fcnt > 1 ) {
      if ( x->fcnt > 2 ) {
        libxsmm_generator_loop_header_aarch64( c, &x->lt, LIBXSMM_SME_X_LBLK, x->fcnt - 1 );
      }
      libxsmm_sme_block_dump( x, &l_full, &l_p );
      libxsmm_sme_add_imm( c, LIBXSMM_SME_X_ABLK, LIBXSMM_SME_X_ABLK, LIBXSMM_SME_BLKB );
      libxsmm_sme_add_imm( c, LIBXSMM_SME_X_CBLK, LIBXSMM_SME_X_CBLK, LIBXSMM_SME_BLKB );
      if ( x->fcnt > 2 ) {
        libxsmm_generator_loop_footer_aarch64( c, &x->lt, LIBXSMM_SME_X_LBLK, 1 );
      }
    }
    if ( 0 != x->medge ) {
      libxsmm_sme_block_dump( x, &l_edge, &l_p );
    }
    /* predecessor of the next panel's first block: the last block of this panel */
    libxsmm_sme_add_imm( c, LIBXSMM_SME_X_PREV, LIBXSMM_SME_X_CPNL, (long long)t->eb * x->last_i0 );
    libxsmm_sme_mov( c, LIBXSMM_SME_X_PREVLD, LIBXSMM_SME_X_LDC );
    libxsmm_sme_add_imm( c, LIBXSMM_SME_X_BBLK, LIBXSMM_SME_X_BBLK, (long long)t->eb * l_nb );
    libxsmm_sme_add_imm( c, LIBXSMM_SME_X_CPNL, LIBXSMM_SME_X_CPNL, (long long)t->eb * l_nb * x->ldc );
    if ( l_cnt > 1 ) {
      libxsmm_generator_loop_footer_aarch64( c, &x->lt, LIBXSMM_SME_X_LPNL, 1 );
    }
    l_prev_nb = l_nb;
  }
  /* the last block of the call: synchronous update */
  libxsmm_sme_prev_ptr( x, LIBXSMM_SME_PREV_PANEL );
  libxsmm_sme_sync_update( x, x->last_mb, l_prev_nb );
}

/* ------------------------------------------------------------------------------------ background transposition */
/* bytes of a scratch piece: the r 4-vector groups of stage 1 */
LIBXSMM_API_INLINE unsigned int libxsmm_sme_scr_bytes( const libxsmm_sme_type* t ) {
  return 4 * t->r * LIBXSMM_SME_VBYTES;
}

/* ops transposing G k-groups (VL k each) of the next panel: x8 = source (column 0 of the next panel,
 * first k-group of this block), x9 = destination row of that k-group, x26 = first k of that k-group.
 * Per VL x VL piece: stage 1 loads r groups of 4 columns, zips each group and stores it to a scratch
 * buffer; stage 2 reloads them crosswise (r vectors), zips again and stores VL rows of the panel. */
LIBXSMM_API_INLINE void libxsmm_sme_tr_ops( libxsmm_sme_ctx* x, unsigned int G, unsigned int pred ) {
  const libxsmm_sme_type* t = &x->t;
  const long long l_bcol = libxsmm_sme_bcol( x );
  unsigned int l_qlast[LIBXSMM_SME_NTRB][LIBXSMM_SME_RMAX], l_qlast_n[LIBXSMM_SME_NTRB] = { 0, 0 };
  unsigned int l_g, l_h, l_gq, l_q, l_mm, l_nn, l_i;
  for ( l_g = 0; l_g < G; ++l_g ) {
    unsigned int l_pr = LIBXSMM_SME_P_ALL, l_wl = 0, l_ploads[LIBXSMM_SME_NPLAST], l_nploads = 0;
    if ( 0 != pred ) {
      const unsigned int l_pi = l_g % LIBXSMM_SME_NP_TR;
      l_pr = LIBXSMM_SME_P_TR + l_pi;
      l_wl = libxsmm_sme_op_begin( x );
      libxsmm_sme_add_imm( &x->opcode, LIBXSMM_SME_X_T1, LIBXSMM_SME_X_TK, t->vl * l_g );
      libxsmm_aarch64_instruction_alu_set_imm64( &x->opcode, LIBXSMM_SME_X_T0, x->k );
      libxsmm_sme_whilelt( t, &x->opcode, l_pr, 1, LIBXSMM_SME_X_T1, LIBXSMM_SME_X_T0 );
      for ( l_i = 0; l_i < x->plast_n[l_pi]; ++l_i ) libxsmm_sme_op_dep( x, l_wl, x->plast[l_pi][l_i], 0 );
      libxsmm_sme_op_end( x, l_wl, 0 );
    }
    for ( l_h = 0; l_h < LIBXSMM_SME_TDUMP; ++l_h ) {
      const unsigned int l_piece = LIBXSMM_SME_TDUMP * l_g + l_h;
      const unsigned int l_scr = x->scr_off + libxsmm_sme_scr_bytes( t ) * (l_piece % LIBXSMM_SME_NSCR);
      unsigned int l_st1[LIBXSMM_SME_RMAX], l_ld2[LIBXSMM_SME_SCR_VEC], l_nld2 = 0;
      for ( l_gq = 0; l_gq < t->r; ++l_gq ) {
        const unsigned int l_qi = l_gq % LIBXSMM_SME_NTRB, l_qb = LIBXSMM_SME_Z_TR + 4 * l_qi;
        unsigned int l_lds[4], l_z, l_st;
        for ( l_q = 0; l_q < 4; ++l_q ) {
          const unsigned int l_col = t->vl * l_h + t->r * l_q + l_gq;
          l_lds[l_q] = libxsmm_sme_op_begin( x );
          libxsmm_sme_add_imm( &x->opcode, LIBXSMM_SME_X_T0, LIBXSMM_SME_X_TSRC, l_bcol * l_col );
          libxsmm_sme_ldst( t, &x->opcode, 0, l_qb + l_q, 1, 0, LIBXSMM_SME_X_T0, (int)l_g, l_pr );
          for ( l_i = 0; l_i < l_qlast_n[l_qi]; ++l_i ) libxsmm_sme_op_dep( x, l_lds[l_q], l_qlast[l_qi][l_i], 0 );
          if ( 0 != pred ) libxsmm_sme_op_dep( x, l_lds[l_q], l_wl, 0 );
          libxsmm_sme_op_end( x, l_lds[l_q], 0 );
          if ( l_nploads < LIBXSMM_SME_NPLAST ) l_ploads[l_nploads++] = l_lds[l_q];
        }
        l_z = libxsmm_sme_op_begin( x );
        libxsmm_aarch64_instruction_sme2_zip( &x->opcode, t->zip4, l_qb, l_qb );
        for ( l_q = 0; l_q < 4; ++l_q ) libxsmm_sme_op_dep( x, l_z, l_lds[l_q], x->d_load );
        libxsmm_sme_op_end( x, l_z, 1 );
        l_st = libxsmm_sme_op_begin( x );
        libxsmm_sme_add_imm( &x->opcode, LIBXSMM_SME_X_T1, LIBXSMM_SME_X_WS, l_scr );
        libxsmm_sme_ldst( t, &x->opcode, 1, l_qb, 4, 0, LIBXSMM_SME_X_T1, 4 * (int)l_gq, LIBXSMM_SME_PN_ALL );
        libxsmm_sme_op_dep( x, l_st, l_z, LIBXSMM_SME_D_ZIP );
        for ( l_i = 0; l_i < x->scr_last_n[l_piece % LIBXSMM_SME_NSCR]; ++l_i ) {
          libxsmm_sme_op_dep( x, l_st, x->scr_last[l_piece % LIBXSMM_SME_NSCR][l_i], 0 );
        }
        libxsmm_sme_op_end( x, l_st, 0 );
        l_qlast[l_qi][0] = l_st;
        l_qlast_n[l_qi] = 1;
        l_st1[l_gq] = l_st;
      }
      for ( l_mm = 0; l_mm < 4; ++l_mm ) {
        const unsigned int l_qi = l_mm % LIBXSMM_SME_NTRB, l_qb = LIBXSMM_SME_Z_TR + 4 * l_qi;
        unsigned int l_lds[LIBXSMM_SME_RMAX], l_z;
        for ( l_gq = 0; l_gq < t->r; ++l_gq ) {
          const unsigned int l_idx = 4 * l_gq + l_mm;   /* vector of the scratch piece */
          l_lds[l_gq] = libxsmm_sme_op_begin( x );
          libxsmm_sme_add_imm( &x->opcode, LIBXSMM_SME_X_T1, LIBXSMM_SME_X_WS,
                                  l_scr + (l_idx / LIBXSMM_SME_OFFW) * LIBXSMM_SME_OFFW * LIBXSMM_SME_VBYTES );
          libxsmm_sme_ldst( t, &x->opcode, 0, l_qb + l_gq, 1, 0, LIBXSMM_SME_X_T1, (int)(l_idx % LIBXSMM_SME_OFFW), LIBXSMM_SME_P_ALL );
          libxsmm_sme_op_dep( x, l_lds[l_gq], l_st1[l_gq], x->d_mem );
          for ( l_i = 0; l_i < l_qlast_n[l_qi]; ++l_i ) libxsmm_sme_op_dep( x, l_lds[l_gq], l_qlast[l_qi][l_i], 0 );
          libxsmm_sme_op_end( x, l_lds[l_gq], 0 );
          l_ld2[l_nld2++] = l_lds[l_gq];
        }
        l_z = libxsmm_sme_op_begin( x );
        libxsmm_aarch64_instruction_sme2_zip( &x->opcode, t->zipr, l_qb, l_qb );
        for ( l_gq = 0; l_gq < t->r; ++l_gq ) libxsmm_sme_op_dep( x, l_z, l_lds[l_gq], x->d_load );
        libxsmm_sme_op_end( x, l_z, 1 );
        for ( l_nn = 0; l_nn < t->r; ++l_nn ) {
          const unsigned int l_row = t->vl * l_g + t->r * l_mm + l_nn;
          const unsigned int l_st = libxsmm_sme_op_begin( x );
          libxsmm_sme_add_imm( &x->opcode, LIBXSMM_SME_X_T0, LIBXSMM_SME_X_TDST,
                                  (long long)l_row * LIBXSMM_SME_BLKB + LIBXSMM_SME_VBYTES * l_h );
          libxsmm_sme_ldst( t, &x->opcode, 1, l_qb + l_nn, 1, 0, LIBXSMM_SME_X_T0, 0, LIBXSMM_SME_P_ALL );
          libxsmm_sme_op_dep( x, l_st, l_z, LIBXSMM_SME_D_ZIP );
          libxsmm_sme_op_end( x, l_st, 0 );
          l_qlast[l_qi][l_nn] = l_st;
        }
        l_qlast_n[l_qi] = t->r;
      }
      for ( l_i = 0; l_i < l_nld2; ++l_i ) x->scr_last[l_piece % LIBXSMM_SME_NSCR][l_i] = l_ld2[l_i];
      x->scr_last_n[l_piece % LIBXSMM_SME_NSCR] = l_nld2;
    }
    if ( 0 != pred ) {
      for ( l_i = 0; l_i < l_nploads; ++l_i ) x->plast[l_g % LIBXSMM_SME_NP_TR][l_i] = l_ploads[l_i];
      x->plast_n[l_g % LIBXSMM_SME_NP_TR] = l_nploads;
    }
  }
}

/* x16 = C of column col of the background update */
LIBXSMM_API_INLINE void libxsmm_sme_cu_col( libxsmm_sme_ctx* x, unsigned int col ) {
  if ( 0 != col ) {
    libxsmm_aarch64_instruction_alu_set_imm64( &x->opcode, LIBXSMM_SME_X_T1, col );
    libxsmm_aarch64_instruction_alu_compute_madd( &x->opcode, LIBXSMM_AARCH64_INSTR_GP_MADD, LIBXSMM_SME_X_T1, LIBXSMM_SME_X_CCOL,
                                                  LIBXSMM_SME_X_CLD, LIBXSMM_SME_X_T0 );
  } else {
    libxsmm_sme_mov( &x->opcode, LIBXSMM_SME_X_T0, LIBXSMM_SME_X_CLD );
  }
}

/* ops of the background update of the predecessor's C, columns 0 .. pnb-1 (x12 = C, x15 = column
 * stride, x13 = dump, pn14 = rows); two register sets z16-z19, z20-z23 */
LIBXSMM_API_INLINE void libxsmm_sme_cu_ops( libxsmm_sme_ctx* x, unsigned int pnb ) {
  const libxsmm_sme_type* t = &x->t;
  unsigned int l_last[LIBXSMM_SME_NCU] = { 0, 0 }, l_has_last[LIBXSMM_SME_NCU] = { 0, 0 }, l_c, l_h;
  for ( l_c = 0; l_c < pnb; ++l_c ) {
    const unsigned int l_set = l_c % LIBXSMM_SME_NCU;
    const unsigned int l_s = LIBXSMM_SME_Z_C + 4 * l_set;
    unsigned int l_ldd, l_ldc = 0, l_f[2] = { 0, 0 }, l_st;
    l_ldd = libxsmm_sme_op_begin( x );
    libxsmm_sme_add_imm( &x->opcode, LIBXSMM_SME_X_T0, LIBXSMM_SME_X_DUMP, LIBXSMM_SME_BLKB * l_c );
    libxsmm_sme_ldst( t, &x->opcode, 0, l_s, 2, 0, LIBXSMM_SME_X_T0, 0, LIBXSMM_SME_PN_ALL );
    if ( 0 != l_has_last[l_set] ) libxsmm_sme_op_dep( x, l_ldd, l_last[l_set], 0 );
    libxsmm_sme_op_end( x, l_ldd, 0 );
    if ( 0 == x->beta0 ) {
      l_ldc = libxsmm_sme_op_begin( x );
      libxsmm_sme_cu_col( x, l_c );
      libxsmm_sme_ldst( t, &x->opcode, 0, l_s + 2, 2, 0, LIBXSMM_SME_X_T0, 0, LIBXSMM_SME_PN_CU );
      if ( 0 != l_has_last[l_set] ) libxsmm_sme_op_dep( x, l_ldc, l_last[l_set], 0 );
      libxsmm_sme_op_end( x, l_ldc, 0 );
      for ( l_h = 0; l_h < 2; ++l_h ) {
        l_f[l_h] = libxsmm_sme_op_begin( x );
        libxsmm_sme_add( t, &x->opcode, l_s + l_h, l_s + l_h, l_s + 2 + l_h );
        libxsmm_sme_op_dep( x, l_f[l_h], l_ldd, x->d_load );
        libxsmm_sme_op_dep( x, l_f[l_h], l_ldc, x->d_load );
        libxsmm_sme_op_end( x, l_f[l_h], 1 );
      }
    }
    l_st = libxsmm_sme_op_begin( x );
    libxsmm_sme_cu_col( x, l_c );
    libxsmm_sme_ldst( t, &x->opcode, 1, l_s, 2, 0, LIBXSMM_SME_X_T0, 0, LIBXSMM_SME_PN_CU );
    if ( 0 == x->beta0 ) {
      for ( l_h = 0; l_h < 2; ++l_h ) libxsmm_sme_op_dep( x, l_st, l_f[l_h], LIBXSMM_SME_D_ADD );
    } else {
      libxsmm_sme_op_dep( x, l_st, l_ldd, x->d_load );
    }
    libxsmm_sme_op_end( x, l_st, 0 );
    l_last[l_set] = l_st;
    l_has_last[l_set] = 1;
  }
}

/* greedy list scheduling of ops [o0, o1) (priority = creation order) into k-steps [k0, k1):
 * <= max_extra ops and <= LIBXSMM_SME_MAX_VEC vector-pipe ops per k-step (including what used_n/used_v hold) */
LIBXSMM_API_INLINE int libxsmm_sme_schedule( libxsmm_sme_ctx* x, unsigned int o0, unsigned int o1, unsigned int k0, unsigned int k1 ) {
  unsigned int l_left = o1 - o0, l_kk, l_o, l_d;
  for ( l_o = o0; l_o < o1; ++l_o ) x->ops[l_o].k = -1;
  for ( l_kk = k0; l_kk < k1 && 0 != l_left; ++l_kk ) {
    unsigned int l_nvec = x->used_v[l_kk], l_nex = x->used_n[l_kk];
    for ( l_o = o0; l_o < o1; ++l_o ) {
      libxsmm_sme_op* l_op = &x->ops[l_o];
      int l_ok = 1;
      if ( l_nex >= x->max_extra ) break;
      if ( l_op->k >= 0 ) continue;
      for ( l_d = 0; l_d < l_op->d_cnt; ++l_d ) {
        const unsigned int* l_pair = &x->deps[l_op->d_off + LIBXSMM_SME_DEPW * l_d];   /* op, distance */
        const libxsmm_sme_op* l_dep = &x->ops[l_pair[0]];
        if ( l_dep->k < 0 || (unsigned int)l_dep->k + l_pair[1] > l_kk ) {
          l_ok = 0;
          break;
        }
      }
      if ( 0 == l_ok || (0 != l_op->vec && l_nvec >= LIBXSMM_SME_MAX_VEC) ) continue;
      l_op->k = (int)l_kk;
      l_nvec += (unsigned int)l_op->vec;
      ++l_nex;
      --l_left;
    }
    x->used_v[l_kk] = (unsigned char)l_nvec;
    x->used_n[l_kk] = (unsigned char)l_nex;
  }
  return (0 == l_left) ? 0 : -1;
}

/* dump-mode block with a fully unrolled k-loop and scheduled background work (C update of the
 * predecessor p, transposition of G k-groups of the next panel); emit = 0: check only */
LIBXSMM_API_INLINE int libxsmm_sme_block_sched( libxsmm_sme_ctx* x, const libxsmm_sme_block* b, const libxsmm_sme_prev* p,
                                                   unsigned int emit ) {
  libxsmm_generated_code* c = x->code;
  const unsigned int K = x->k, D = LIBXSMM_SME_DIST;
  const unsigned int l_nf = b->tm * b->tn;
  unsigned int l_ntr, l_pa, l_pb, l_kk, l_i, l_o;
  x->nops = 0; x->nwords = 0; x->ndeps = 0;
  x->scr_last_n[0] = x->scr_last_n[1] = 0;
  x->plast_n[0] = x->plast_n[1] = 0;
  memset( x->used_n, 0, K );
  memset( x->used_v, 0, K );
  if ( 0 != x->G ) libxsmm_sme_tr_ops( x, x->G, x->pred );
  l_ntr = x->nops;
  if ( NULL != p ) libxsmm_sme_cu_ops( x, p->nb );
  if ( 0 != c->last_error ) return -1;
  if ( 0 != libxsmm_sme_schedule( x, 0, l_ntr, LIBXSMM_SME_TR_START, K ) ) return -1;
  if ( 0 != libxsmm_sme_schedule( x, l_ntr, x->nops, LIBXSMM_SME_CU_START, K ) ) return -1;
  if ( 0 == emit ) return 0;

  libxsmm_sme_oppreds( x, b, &l_pa, &l_pb );
  libxsmm_aarch64_instruction_sme_zero( c, LIBXSMM_SME_ZA_ALL );
  if ( NULL != p ) libxsmm_sme_bg_setup( x, p );
  libxsmm_sme_mov( c, LIBXSMM_SME_X_PA, LIBXSMM_SME_X_ABLK );
  libxsmm_sme_mov( c, LIBXSMM_SME_X_PB, LIBXSMM_SME_X_BBLK );
  for ( l_kk = 0; l_kk < LIBXSMM_MIN(D, K); ++l_kk ) {
    libxsmm_sme_load( x, b, l_kk, l_pa, l_pb );
  }
  for ( l_kk = 0; l_kk < K; ++l_kk ) {
    unsigned int l_ex[LIBXSMM_SME_MAX_EXTRA], l_nex = 0, l_slot[LIBXSMM_SME_MAX_EXTRA], l_ordered = 0, l_nrest = 0;
    if ( l_kk + D < K ) {
      libxsmm_sme_load( x, b, l_kk + D, l_pa, l_pb );
    }
    for ( l_o = 0; l_o < x->nops; ++l_o ) {
      if ( x->ops[l_o].k == (int)l_kk && l_nex < LIBXSMM_SME_MAX_EXTRA ) l_ex[l_nex++] = l_o;
    }
    /* vector-pipe ops after the first MOPA, the others spread over the following ones; keep
     * creation order if a dependency within this k-step would be reversed */
    for ( l_i = 0; l_i < l_nex; ++l_i ) {
      if ( 0 != x->ops[l_ex[l_i]].vec ) {
        l_slot[l_i] = 0;
      } else {
        l_slot[l_i] = (l_nf > 1) ? (1 + l_nrest) % l_nf : 0;
        ++l_nrest;
      }
    }
    for ( l_i = 0; l_i < l_nex && 0 == l_ordered; ++l_i ) {
      const libxsmm_sme_op* l_op = &x->ops[l_ex[l_i]];
      unsigned int l_d, l_j;
      for ( l_d = 0; l_d < l_op->d_cnt; ++l_d ) {
        const unsigned int l_dep = x->deps[l_op->d_off + LIBXSMM_SME_DEPW * l_d];
        for ( l_j = 0; l_j < l_nex; ++l_j ) {
          if ( l_ex[l_j] == l_dep && (l_slot[l_j] > l_slot[l_i] || (l_slot[l_j] == l_slot[l_i] && l_j > l_i)) ) l_ordered = 1;
        }
      }
    }
    for ( l_i = 0; l_i < l_nf; ++l_i ) {
      unsigned int l_j;
      libxsmm_sme_mopa_one( x, b, l_kk, l_i );
      for ( l_j = 0; l_j < l_nex; ++l_j ) {
        if ( (0 != l_ordered) ? (0 == l_i) : (l_slot[l_j] == l_i) ) libxsmm_sme_op_emit( x, l_ex[l_j] );
      }
    }
  }
  libxsmm_sme_dump_readout( x, b );
  return 0;
}

/* block structure of a panel and the transposition share G of each block */
LIBXSMM_API_INLINE void libxsmm_sme_bgt_layout( libxsmm_sme_ctx* x ) {
  const unsigned int l_nbl = x->fcnt + ((0 != x->medge) ? 1 : 0);
  const unsigned int l_nkg = libxsmm_sme_cdiv( x->k, x->t.vl );
  x->G = libxsmm_sme_cdiv( l_nkg, l_nbl );
  x->pred = (0 != x->k % x->t.vl || x->G * l_nbl != l_nkg) ? 1 : 0;
}

/* full and edge row block of a full panel */
LIBXSMM_API_INLINE void libxsmm_sme_bgt_blocks( const libxsmm_sme_ctx* x, libxsmm_sme_block* full, libxsmm_sme_block* edge ) {
  full->mb = x->t.blk; full->nb = x->t.blk; full->tm = LIBXSMM_SME_TDUMP; full->tn = LIBXSMM_SME_TDUMP;
  edge->mb = x->medge; edge->nb = x->t.blk; edge->tm = libxsmm_sme_cdiv( x->medge, x->t.vl ); edge->tn = LIBXSMM_SME_TDUMP;
}

/* scheduling distances from conservative to aggressive, the first that fits for the full and the
 * edge block is used */
LIBXSMM_API_INLINE int libxsmm_sme_bgt_feasible( libxsmm_sme_ctx* x ) {
  /* k-steps load -> use, k-steps store -> reload of the scratch buffer, background ops per k-step */
  static const struct { unsigned int d_load, d_mem, max_extra; } l_dist[] = { { 12, 8, 2 }, { 4, 4, 2 }, { 3, 4, 3 } };
  libxsmm_sme_block l_full, l_edge;
  libxsmm_sme_prev l_p;
  unsigned int l_i;
  if ( 0 != x->tb || x->nfull < 2 ) return 0;   /* a next full panel to transpose is needed */
  libxsmm_sme_bgt_layout( x );
  if ( x->G > LIBXSMM_SME_MAX_G ) return 0;
  libxsmm_sme_bgt_blocks( x, &l_full, &l_edge );
  l_p.mb = x->t.blk; l_p.nb = x->t.blk; l_p.kind = LIBXSMM_SME_PREV_WITHIN;
  for ( l_i = 0; l_i < sizeof(l_dist) / sizeof(*l_dist); ++l_i ) {
    x->d_load = l_dist[l_i].d_load;
    x->d_mem = l_dist[l_i].d_mem;
    x->max_extra = l_dist[l_i].max_extra;
    if ( 0 != libxsmm_sme_block_sched( x, &l_full, &l_p, 0 ) ) continue;
    x->op_words = x->nwords;   /* background instruction words of a full block */
    if ( 0 != x->medge && 0 != libxsmm_sme_block_sched( x, &l_edge, &l_p, 0 ) ) continue;
    return 1;
  }
  return 0;
}

/* x16 = PB0 ^ PB1: toggles between the two panel buffers */
LIBXSMM_API_INLINE void libxsmm_sme_bgt_toggle( libxsmm_sme_ctx* x ) {
  libxsmm_generated_code* c = x->code;
  libxsmm_sme_add_imm( c, LIBXSMM_SME_X_T0, LIBXSMM_SME_X_WS, x->pb0 );
  libxsmm_sme_add_imm( c, LIBXSMM_SME_X_T1, LIBXSMM_SME_X_WS, x->pb1 );
  libxsmm_sme_alu_reg( c, LIBXSMM_AARCH64_INSTR_GP_EOR_SR, LIBXSMM_SME_X_T0, LIBXSMM_SME_X_T0, LIBXSMM_SME_X_T1, 0 );
}

/* next row block: op(A) and C (swap: the blocks step along C columns) */
LIBXSMM_API_INLINE void libxsmm_sme_bgt_advance( libxsmm_sme_ctx* x ) {
  libxsmm_generated_code* c = x->code;
  libxsmm_sme_add_imm( c, LIBXSMM_SME_X_ABLK, LIBXSMM_SME_X_ABLK, LIBXSMM_SME_BLKB );
  if ( 0 != x->swap ) {
    libxsmm_sme_alu_reg( c, LIBXSMM_AARCH64_INSTR_GP_ADD_SR, LIBXSMM_SME_X_CBLK, LIBXSMM_SME_X_CBLK, LIBXSMM_SME_X_LDC, x->t.blk_log2 );
  } else {
    libxsmm_sme_add_imm( c, LIBXSMM_SME_X_CBLK, LIBXSMM_SME_X_CBLK, LIBXSMM_SME_BLKB );
  }
}

/* next transposition share: G k-groups of VL k each */
LIBXSMM_API_INLINE void libxsmm_sme_bgt_advance_tr( libxsmm_sme_ctx* x ) {
  libxsmm_generated_code* c = x->code;
  libxsmm_sme_add_imm( c, LIBXSMM_SME_X_TSRC, LIBXSMM_SME_X_TSRC, LIBXSMM_SME_VBYTES * x->G );
  libxsmm_sme_add_imm( c, LIBXSMM_SME_X_TDST, LIBXSMM_SME_X_TDST, (long long)x->t.vl * LIBXSMM_SME_BLKB * x->G );
  libxsmm_sme_add_imm( c, LIBXSMM_SME_X_TK, LIBXSMM_SME_X_TK, x->t.vl * x->G );
}

/* predecessor of the next panel's first block: the last block of this panel */
LIBXSMM_API_INLINE void libxsmm_sme_bgt_prev_panel( libxsmm_sme_ctx* x ) {
  libxsmm_generated_code* c = x->code;
  const long long l_last = (long long)x->t.eb * x->last_i0;
  libxsmm_sme_add_imm( c, LIBXSMM_SME_X_PREV, LIBXSMM_SME_X_CPNL, (0 != x->swap) ? l_last * x->ldc : l_last );
  libxsmm_sme_mov( c, LIBXSMM_SME_X_PREVLD, LIBXSMM_SME_X_LDC );
}

/* all blocks in dump mode with background transposition of op(B) (tb = N); swap: the problem is
 * C^T = B A (TT), ZA holds C^T */
LIBXSMM_API_INLINE void libxsmm_sme_bgt_all( libxsmm_sme_ctx* x, unsigned int abase ) {
  libxsmm_generated_code* c = x->code;
  const libxsmm_sme_type* t = &x->t;
  const long long l_bpanel = libxsmm_sme_bcol( x ) * t->blk;   /* bytes of B per panel */
  libxsmm_sme_block l_full, l_edge;
  libxsmm_sme_prev l_p;
  unsigned int l_prev_nb = t->blk;
  libxsmm_sme_bgt_blocks( x, &l_full, &l_edge );
  x->b_stride_reg = LIBXSMM_AARCH64_GP_REG_UNDEF;
  x->b_stride_imm = LIBXSMM_SME_BLKB;
  /* up front: panel 0 -> PB0, edge panel -> PBE (through ZA) */
  libxsmm_sme_add_imm( c, LIBXSMM_SME_X_PBUF, LIBXSMM_SME_X_WS, x->pb0 );
  libxsmm_sme_pack( x, LIBXSMM_SME_X_B, libxsmm_sme_bcol( x ), x->k, t->blk, LIBXSMM_SME_X_PBUF, LIBXSMM_SME_BLKB );
  if ( 0 != x->nedge ) {
    libxsmm_sme_add_imm( c, LIBXSMM_SME_X_T0, LIBXSMM_SME_X_B, l_bpanel * x->nfull );
    libxsmm_sme_add_imm( c, LIBXSMM_SME_X_TDST, LIBXSMM_SME_X_WS, x->pbe );
    libxsmm_sme_pack( x, LIBXSMM_SME_X_T0, libxsmm_sme_bcol( x ), x->k, x->nedge, LIBXSMM_SME_X_TDST, LIBXSMM_SME_BLKB );
  }
  libxsmm_sme_add_imm( c, LIBXSMM_SME_X_PBUF, LIBXSMM_SME_X_WS, x->pb0 );
  libxsmm_sme_add_imm( c, LIBXSMM_SME_X_NEXT, LIBXSMM_SME_X_B, l_bpanel );   /* source of panel 1 */
  libxsmm_sme_add_imm( c, LIBXSMM_SME_X_PREV, LIBXSMM_SME_X_WS, x->dummy_off );
  libxsmm_aarch64_instruction_alu_set_imm64( c, LIBXSMM_SME_X_PREVLD, LIBXSMM_SME_BLKB );
  libxsmm_sme_mov( c, LIBXSMM_SME_X_CPNL, LIBXSMM_SME_X_C );
  libxsmm_generator_loop_header_aarch64( c, &x->lt, LIBXSMM_SME_X_LPNL, x->nfull );
  /* per panel: op(B) from x28; transposition source x8: the next panel, for the last panel panel 0
   * again (harmless): x8 = x1 + (x19 - x1) * [x24 > 1], [x24 > 1] = (x24 - 1) / (x24 - 1) (udiv by 0 is 0) */
  libxsmm_sme_mov( c, LIBXSMM_SME_X_ABLK, abase );
  libxsmm_sme_mov( c, LIBXSMM_SME_X_CBLK, LIBXSMM_SME_X_CPNL );
  libxsmm_sme_mov( c, LIBXSMM_SME_X_BBLK, LIBXSMM_SME_X_PBUF );
  libxsmm_sme_add_imm( c, LIBXSMM_SME_X_T0, LIBXSMM_SME_X_LPNL, -1 );
  libxsmm_sme_alu_reg( c, LIBXSMM_AARCH64_INSTR_GP_UDIV, LIBXSMM_SME_X_T1, LIBXSMM_SME_X_T0, LIBXSMM_SME_X_T0, 0 );
  libxsmm_sme_alu_reg( c, LIBXSMM_AARCH64_INSTR_GP_SUB_SR, LIBXSMM_SME_X_T0, LIBXSMM_SME_X_NEXT, LIBXSMM_SME_X_B, 0 );
  libxsmm_aarch64_instruction_alu_compute_madd( c, LIBXSMM_AARCH64_INSTR_GP_MADD, LIBXSMM_SME_X_T0, LIBXSMM_SME_X_T1,
                                                LIBXSMM_SME_X_B, LIBXSMM_SME_X_TSRC );
  /* destination x9: the other panel buffer */
  libxsmm_sme_bgt_toggle( x );
  libxsmm_sme_alu_reg( c, LIBXSMM_AARCH64_INSTR_GP_EOR_SR, LIBXSMM_SME_X_TDST, LIBXSMM_SME_X_PBUF, LIBXSMM_SME_X_T0, 0 );
  libxsmm_aarch64_instruction_alu_set_imm64( c, LIBXSMM_SME_X_TK, 0 );
  l_p.mb = (0 != x->swap) ? t->blk : x->last_mb;
  l_p.nb = (0 != x->swap) ? x->last_mb : t->blk;
  l_p.kind = LIBXSMM_SME_PREV_PANEL;
  libxsmm_sme_block_sched( x, &l_full, &l_p, 1 );
  libxsmm_sme_bgt_advance( x );
  libxsmm_sme_bgt_advance_tr( x );
  l_p.mb = t->blk; l_p.nb = t->blk; l_p.kind = LIBXSMM_SME_PREV_WITHIN;
  if ( x->fcnt > 1 ) {
    if ( x->fcnt > 2 ) {
      libxsmm_generator_loop_header_aarch64( c, &x->lt, LIBXSMM_SME_X_LBLK, x->fcnt - 1 );
    }
    libxsmm_sme_block_sched( x, &l_full, &l_p, 1 );
    libxsmm_sme_bgt_advance( x );
    libxsmm_sme_bgt_advance_tr( x );
    if ( x->fcnt > 2 ) {
      libxsmm_generator_loop_footer_aarch64( c, &x->lt, LIBXSMM_SME_X_LBLK, 1 );
    }
  }
  if ( 0 != x->medge ) {
    libxsmm_sme_block_sched( x, &l_edge, &l_p, 1 );
  }
  /* next panel: toggle the buffers, advance the transposition source */
  libxsmm_sme_bgt_toggle( x );
  libxsmm_sme_alu_reg( c, LIBXSMM_AARCH64_INSTR_GP_EOR_SR, LIBXSMM_SME_X_PBUF, LIBXSMM_SME_X_PBUF, LIBXSMM_SME_X_T0, 0 );
  libxsmm_sme_add_imm( c, LIBXSMM_SME_X_NEXT, LIBXSMM_SME_X_NEXT, l_bpanel );
  libxsmm_sme_bgt_prev_panel( x );
  libxsmm_sme_add_imm( c, LIBXSMM_SME_X_CPNL, LIBXSMM_SME_X_CPNL,
                          (0 != x->swap) ? (long long)LIBXSMM_SME_BLKB : (long long)t->eb * t->blk * x->ldc );
  libxsmm_generator_loop_footer_aarch64( c, &x->lt, LIBXSMM_SME_X_LPNL, 1 );

  if ( 0 != x->nedge ) {   /* edge panel: op(B) from PBE, background C update only */
    libxsmm_sme_block l_ef, l_ee;
    l_ef.mb = t->blk; l_ef.nb = x->nedge; l_ef.tm = LIBXSMM_SME_TDUMP; l_ef.tn = libxsmm_sme_cdiv( x->nedge, t->vl );
    l_ee.mb = x->medge; l_ee.nb = x->nedge; l_ee.tm = libxsmm_sme_cdiv( x->medge, t->vl ); l_ee.tn = l_ef.tn;
    libxsmm_sme_add_imm( c, LIBXSMM_SME_X_BBLK, LIBXSMM_SME_X_WS, x->pbe );
    libxsmm_sme_mov( c, LIBXSMM_SME_X_ABLK, abase );
    libxsmm_sme_mov( c, LIBXSMM_SME_X_CBLK, LIBXSMM_SME_X_CPNL );
    l_p.mb = (0 != x->swap) ? t->blk : x->last_mb;
    l_p.nb = (0 != x->swap) ? x->last_mb : t->blk;
    l_p.kind = LIBXSMM_SME_PREV_PANEL;
    libxsmm_sme_block_dump( x, &l_ef, &l_p );
    libxsmm_sme_bgt_advance( x );
    l_p.mb = (0 != x->swap) ? x->nedge : t->blk;
    l_p.nb = (0 != x->swap) ? t->blk : x->nedge;
    l_p.kind = LIBXSMM_SME_PREV_WITHIN;
    if ( x->fcnt > 1 ) {
      if ( x->fcnt > 2 ) {
        libxsmm_generator_loop_header_aarch64( c, &x->lt, LIBXSMM_SME_X_LBLK, x->fcnt - 1 );
      }
      libxsmm_sme_block_dump( x, &l_ef, &l_p );
      libxsmm_sme_bgt_advance( x );
      if ( x->fcnt > 2 ) {
        libxsmm_generator_loop_footer_aarch64( c, &x->lt, LIBXSMM_SME_X_LBLK, 1 );
      }
    }
    if ( 0 != x->medge ) {
      libxsmm_sme_block_dump( x, &l_ee, &l_p );
    }
    libxsmm_sme_bgt_prev_panel( x );
    l_prev_nb = x->nedge;
  }
  /* the last block of the call: synchronous update */
  libxsmm_sme_prev_ptr( x, LIBXSMM_SME_PREV_PANEL );
  if ( 0 != x->swap ) {
    libxsmm_sme_sync_update( x, l_prev_nb, x->last_mb );
  } else {
    libxsmm_sme_sync_update( x, x->last_mb, l_prev_nb );
  }
}

/* ------------------------------------------------------------------------------------ ZA mode */
/* For smaller k, or when dump mode would need more blocks, C is computed in blocks of up to 4 tiles
 * (VL x 4VL, 2VL x 2VL, 3VL x VL, 4VL x VL) in row strips that minimize the number of blocks (a block
 * costs >= 4 cycles per k-step whatever its tile count). C (beta = 1) is loaded into z16-z31 in rounds
 * inside the k-loop and added to ZA with (f)add za[.., vgx4] (~1 cycle per 4 vectors, against ~1.5
 * cycles per vector loading ZA slices directly); a single-block kernel loads C early and adds it after
 * the k-loop (its C loads wait for the C stores of the previous call). ZA is read out with mova into
 * alternating register banks, so the next mova does not wait for the stores. */
typedef struct libxsmm_sme_strip {
  unsigned int i0, mb, tm, width;     /* first row, rows, tile rows, block width */
} libxsmm_sme_strip;

/* row strips of 1..4 tile rows (blocks of VL x 4VL / 2VL x 2VL / 3VL x VL / 4VL x VL); returns the
 * number of strips (0: m too large), nblocks = number of blocks */
LIBXSMM_API_INLINE unsigned int libxsmm_sme_plan_strips( const libxsmm_sme_type* t, unsigned int m, unsigned int n,
                                                            libxsmm_sme_strip* strips, unsigned int* nblocks ) {
  const unsigned int l_units = libxsmm_sme_cdiv( m, t->vl );
  const unsigned int l_hs[LIBXSMM_SME_TMAX] = { 2, 4, 1, 3 };   /* tile rows of a strip in the order of preference */
  unsigned int l_width[LIBXSMM_SME_TMAX + 1];                   /* block width for 1..4 tile rows */
  unsigned int l_best[LIBXSMM_SME_MAX_STRIPS + 1], l_choice[LIBXSMM_SME_MAX_STRIPS + 1], l_u, l_i, l_ns = 0, l_i0 = 0;
  *nblocks = 0;
  if ( 0 == l_units || l_units > LIBXSMM_SME_ZA_MAX_M / t->vl ) return 0;
  l_width[0] = 0;
  for ( l_i = 1; l_i <= LIBXSMM_SME_TMAX; ++l_i ) l_width[l_i] = t->vl * (LIBXSMM_SME_TMAX / l_i);
  l_best[l_units] = 0;
  for ( l_u = l_units; l_u-- > 0; ) {   /* cost in 1/100 blocks, strips leaving a tile unused slightly penalized */
    l_best[l_u] = LIBXSMM_SME_NONE;
    l_choice[l_u] = 1;
    for ( l_i = 0; l_i < LIBXSMM_SME_TMAX; ++l_i ) {
      const unsigned int l_h = l_hs[l_i];
      if ( l_u + l_h <= l_units ) {
        const unsigned int l_cost = LIBXSMM_SME_BLOCK_COST * libxsmm_sme_cdiv( n, l_width[l_h] )
                                  + ((0 != LIBXSMM_SME_TMAX % l_h) ? LIBXSMM_SME_SPARE_COST : 0) + l_best[l_u + l_h];
        if ( l_cost < l_best[l_u] ) {
          l_best[l_u] = l_cost;
          l_choice[l_u] = l_h;
        }
      }
    }
  }
  /* m % VL != 0, m <= 4VL: rather one strip of full columns, if that costs at most one block more */
  if ( 0 != m % t->vl && m <= LIBXSMM_SME_TMAX * t->vl && l_choice[0] != l_units &&
       LIBXSMM_SME_BLOCK_COST * libxsmm_sme_cdiv( n, l_width[l_units] ) <= l_best[0] + LIBXSMM_SME_BLOCK_COST ) {
    l_choice[0] = l_units;
  }
  for ( l_u = 0; l_u < l_units; l_u += l_choice[l_u] ) {
    const unsigned int l_h = l_choice[l_u];
    strips[l_ns].i0 = l_i0;
    strips[l_ns].mb = LIBXSMM_MIN( t->vl * l_h, m - l_i0 );
    strips[l_ns].tm = libxsmm_sme_cdiv( strips[l_ns].mb, t->vl );
    strips[l_ns].width = l_width[l_h];
    *nblocks += libxsmm_sme_cdiv( n, l_width[l_h] );
    l_i0 += strips[l_ns].mb;
    ++l_ns;
  }
  return l_ns;
}

/* C registers: column q (0..3 of a group of 4) of tile row ib; cnreg vectors per column, moved with
 * one load/store of 1, 2 or 4 registers (3 tile rows: 4) */
LIBXSMM_API_INLINE unsigned int libxsmm_sme_cnreg( const libxsmm_sme_block* b ) {
  return (b->tm > 2) ? 4 : b->tm;
}

LIBXSMM_API_INLINE unsigned int libxsmm_sme_creg( const libxsmm_sme_block* b, unsigned int q, unsigned int ib ) {
  return LIBXSMM_SME_Z_C + q + ((1 == b->tm) ? 0 : ((2 == b->tm) ? LIBXSMM_SME_ZSTRIDE2 : LIBXSMM_SME_ZSTRIDE4)) * ib;
}

/* C groups per round of the C initialization (z16-z31) */
LIBXSMM_API_INLINE unsigned int libxsmm_sme_cper( const libxsmm_sme_block* b ) {
  return LIBXSMM_SME_NZ_C / (4 * libxsmm_sme_cnreg( b ));
}

/* C group g: columns VL*jb+s+r*q (q = 0..3, s < r = VL/4), i.e. the vgx4 group of slices s, s+r, s+2r,
 * s+3r of the tiles of tile column jb */
LIBXSMM_API_INLINE int libxsmm_sme_cgroup( const libxsmm_sme_type* t, const libxsmm_sme_block* b, unsigned int g,
                                              unsigned int* jb, unsigned int* s ) {
  unsigned int l_jb, l_s, l_i = 0;
  for ( l_jb = 0; l_jb < b->tn; ++l_jb ) {
    for ( l_s = 0; l_s < t->r; ++l_s ) {
      if ( t->vl * l_jb + l_s < b->nb ) {
        if ( l_i == g ) {
          *jb = l_jb;
          *s = l_s;
          return 1;
        }
        ++l_i;
      }
    }
  }
  return 0;
}

/* load i of round r: C column VL*jb+s+r*q of group i/4 of the round (q = i%4) -> registers z16.. */
LIBXSMM_API_INLINE void libxsmm_sme_cload( libxsmm_sme_ctx* x, const libxsmm_sme_block* b, unsigned int pc, unsigned int r, unsigned int i ) {
  libxsmm_generated_code* c = x->code;
  const libxsmm_sme_type* t = &x->t;
  const unsigned int l_cn = libxsmm_sme_cnreg( b ), l_gi = i / 4, l_q = i % 4;
  unsigned int l_jb, l_s, l_col, l_ib;
  if ( 0 == libxsmm_sme_cgroup( t, b, r * libxsmm_sme_cper( b ) + l_gi, &l_jb, &l_s ) ) return;
  l_col = t->vl * l_jb + l_s + t->r * l_q;
  if ( l_col >= b->nb ) {
    for ( l_ib = 0; l_ib < l_cn; ++l_ib ) {
      libxsmm_sme_zeroz( c, libxsmm_sme_creg( b, l_q, l_ib ) + 4 * l_gi );
    }
    return;
  }
  libxsmm_sme_add_imm( c, LIBXSMM_SME_X_T0, LIBXSMM_SME_X_CBLK, (long long)t->eb * l_col * x->ldc );
  libxsmm_sme_ldst( t, c, 0, libxsmm_sme_creg( b, l_q, 0 ) + 4 * l_gi, l_cn, (l_cn > 1) ? 1 : 0, LIBXSMM_SME_X_T0, 0, pc );
}

LIBXSMM_API_INLINE unsigned int libxsmm_sme_cnloads( const libxsmm_sme_type* t, const libxsmm_sme_block* b, unsigned int r ) {
  const unsigned int l_per = libxsmm_sme_cper( b );
  unsigned int l_gi, l_jb, l_s, l_n = 0;
  for ( l_gi = 0; l_gi < l_per; ++l_gi ) {
    if ( 0 != libxsmm_sme_cgroup( t, b, r * l_per + l_gi, &l_jb, &l_s ) ) l_n += 4;
  }
  return l_n;
}

/* ZA array vectors vec + 16q (q = 0..3; vec = ntiles * slice + tile) += z .. z+3 */
LIBXSMM_API_INLINE void libxsmm_sme_za_add( const libxsmm_sme_type* t, libxsmm_generated_code* c, unsigned int vec, unsigned int z ) {
  /* vector group offsets 0..7: groups 0-7 relative to w8 = 0, groups 8-15 relative to w9 = 8 */
  libxsmm_aarch64_instruction_sme2_za_vgx4( c, t->add_za, (vec < 8) ? LIBXSMM_SME_W_VG0 : LIBXSMM_SME_W_VG1, vec % 8, z );
}

/* adds of round r: ZA vgx4 group (tile (ib, jb), slices s + r*q) += C columns VL*jb+s+r*q */
LIBXSMM_API_INLINE void libxsmm_sme_cadds( libxsmm_sme_ctx* x, const libxsmm_sme_block* b, unsigned int r ) {
  const libxsmm_sme_type* t = &x->t;
  const unsigned int l_per = libxsmm_sme_cper( b );
  unsigned int l_gi, l_jb, l_s, l_ib;
  for ( l_gi = 0; l_gi < l_per; ++l_gi ) {
    if ( 0 == libxsmm_sme_cgroup( t, b, r * l_per + l_gi, &l_jb, &l_s ) ) break;
    for ( l_ib = 0; l_ib < b->tm; ++l_ib ) {
      libxsmm_sme_za_add( t, x->code, t->ntiles * l_s + libxsmm_sme_tile( b, l_ib, l_jb ),
                             libxsmm_sme_creg( b, 0, l_ib ) + 4 * l_gi );
    }
  }
}

/* C contiguous (ldc == m, m % VL != 0) and the block covers whole columns: C is moved as a flat image
 * of 64-byte granules (each granule stored once: several stores into one granule serialize) */
LIBXSMM_API_INLINE int libxsmm_sme_flat( const libxsmm_sme_ctx* x, const libxsmm_sme_block* b ) {
  return (x->ldc == x->m && 0 != x->m % x->t.vl && b->mb == x->m) ? 1 : 0;
}

LIBXSMM_API_INLINE void libxsmm_sme_whilelt_n( const libxsmm_sme_type* t, libxsmm_generated_code* c, unsigned int pred, unsigned int n ) {
  libxsmm_aarch64_instruction_alu_set_imm64( c, LIBXSMM_SME_X_T1, n );
  libxsmm_sme_whilelt( t, c, pred, 1, LIBXSMM_SME_XZR, LIBXSMM_SME_X_T1 );
}

/* flat store for m < VL: the columns (m lanes each) are compacted into the flat image with splice,
 * z12 = pending lanes (*r valid), z11 = output, x16 = destination */
LIBXSMM_API_INLINE void libxsmm_sme_flat_append( libxsmm_sme_ctx* x, unsigned int z, unsigned int* r ) {
  libxsmm_generated_code* c = x->code;
  const libxsmm_sme_type* t = &x->t;
  const unsigned int L = x->m;
  if ( 0 == *r ) {
    libxsmm_sme_movz( c, LIBXSMM_SME_Z_FPEND, z );
    *r = L;
    return;
  }
  libxsmm_sme_whilelt_n( t, c, LIBXSMM_SME_P_TMP, *r );
  if ( *r + L < t->vl ) {
    libxsmm_aarch64_instruction_sve_ext_splice( c, t->splice, z, LIBXSMM_SME_P_TMP, LIBXSMM_SME_Z_FPEND );
    *r += L;
    return;
  }
  libxsmm_sme_movz( c, LIBXSMM_SME_Z_FOUT, LIBXSMM_SME_Z_FPEND );
  libxsmm_aarch64_instruction_sve_ext_splice( c, t->splice, z, LIBXSMM_SME_P_TMP, LIBXSMM_SME_Z_FOUT );
  libxsmm_sme_ldst( t, c, 1, LIBXSMM_SME_Z_FOUT, 1, 0, LIBXSMM_SME_X_T0, 0, LIBXSMM_SME_P_ALL );
  libxsmm_sme_add_imm( c, LIBXSMM_SME_X_T0, LIBXSMM_SME_X_T0, LIBXSMM_SME_VBYTES );
  if ( *r + L > t->vl ) {   /* the rest of column z: rotate its remaining lanes down */
    libxsmm_sme_movz( c, LIBXSMM_SME_Z_FPEND, z );
    libxsmm_aarch64_instruction_sve_ext_splice( c, LIBXSMM_AARCH64_INSTR_SVE_EXT_V, LIBXSMM_SME_Z_FPEND, t->eb * (t->vl - *r),
                                                LIBXSMM_SME_Z_FPEND );
  }
  *r = *r + L - t->vl;
}

LIBXSMM_API_INLINE void libxsmm_sme_cstore_flat1( libxsmm_sme_ctx* x, const libxsmm_sme_block* b ) {
  libxsmm_generated_code* c = x->code;
  const libxsmm_sme_type* t = &x->t;
  unsigned int l_r = 0, l_jb, l_s0, l_q;
  libxsmm_sme_mov( c, LIBXSMM_SME_X_T0, LIBXSMM_SME_X_CBLK );
  for ( l_jb = 0; l_jb < b->tn; ++l_jb ) {
    for ( l_s0 = 0; l_s0 < t->vl; l_s0 += 4 ) {
      if ( t->vl * l_jb + l_s0 >= b->nb ) continue;
      libxsmm_sme_mova( t, c, 0, 0, libxsmm_sme_tile( b, 0, l_jb ), l_s0 / 4, LIBXSMM_SME_Z_C );
      for ( l_q = 0; l_q < 4; ++l_q ) {
        if ( t->vl * l_jb + l_s0 + l_q < b->nb ) libxsmm_sme_flat_append( x, LIBXSMM_SME_Z_C + l_q, &l_r );
      }
    }
  }
  if ( 0 != l_r ) {
    libxsmm_sme_whilelt_n( t, c, LIBXSMM_SME_P_TMP, l_r );
    libxsmm_sme_ldst( t, c, 1, LIBXSMM_SME_Z_FPEND, 1, 0, LIBXSMM_SME_X_T0, 0, LIBXSMM_SME_P_TMP );
  }
}

/* register of granule g of the flat image: two banks of 4 registers */
LIBXSMM_API_INLINE unsigned int libxsmm_sme_granreg( unsigned int g ) {
  return LIBXSMM_SME_Z_GRAN + g % 8;
}

/* flat store for VL < m <= 4VL: every output granule comes from at most two columns j, j+1: ext (column
 * j from row r0) + splice (rows 0.. of column j+1), no chain between granules; granules in z0-z7, stored
 * 4 at a time; columns of the current mova group: C registers, column j+1 of the next group: z8;
 * pend = npend consecutive granules, total = lanes of the flat image */
LIBXSMM_API_INLINE void libxsmm_sme_flat_flush( libxsmm_sme_ctx* x, const unsigned int* pend, unsigned int npend, unsigned int total ) {
  libxsmm_generated_code* c = x->code;
  const libxsmm_sme_type* t = &x->t;
  unsigned int l_i;
  if ( 0 == npend ) return;
  libxsmm_sme_add_imm( c, LIBXSMM_SME_X_T0, LIBXSMM_SME_X_CBLK, (long long)LIBXSMM_SME_VBYTES * pend[0] );
  if ( 4 == npend && total >= t->vl * (pend[0] + 4) ) {
    libxsmm_sme_ldst( t, c, 1, libxsmm_sme_granreg( pend[0] ), 4, 0, LIBXSMM_SME_X_T0, 0, LIBXSMM_SME_PN_ALL );
    return;
  }
  for ( l_i = 0; l_i < npend; ++l_i ) {
    const unsigned int l_rem = total - t->vl * pend[l_i];
    unsigned int l_p = LIBXSMM_SME_P_ALL;
    if ( l_rem < t->vl ) {
      libxsmm_sme_whilelt_n( t, c, LIBXSMM_SME_P_TMP2, l_rem );
      l_p = LIBXSMM_SME_P_TMP2;
    }
    libxsmm_sme_ldst( t, c, 1, libxsmm_sme_granreg( pend[l_i] ), 1, 0, LIBXSMM_SME_X_T0, (int)l_i, l_p );
  }
}

LIBXSMM_API_INLINE void libxsmm_sme_cstore_flat_wide( libxsmm_sme_ctx* x, const libxsmm_sme_block* b ) {
  libxsmm_generated_code* c = x->code;
  const libxsmm_sme_type* t = &x->t;
  const unsigned int m = x->m, tm = b->tm, l_total = m * b->nb, l_ng = libxsmm_sme_cdiv( l_total, t->vl );
  unsigned int l_loaded = LIBXSMM_SME_NONE, l_pend[4], l_npend = 0, l_g, l_ib;
  for ( l_g = 0; l_g < l_ng; ++l_g ) {
    const unsigned int l_j = (t->vl * l_g) / m, l_r0 = (t->vl * l_g) % m, L = m - l_r0;
    const unsigned int l_grp = l_j / 4;   /* mova group: 4 slices of a tile column */
    const unsigned int l_q = l_j % 4;
    const unsigned int l_ibr = l_r0 / t->vl, l_sh = l_r0 % t->vl;
    const unsigned int l_t = libxsmm_sme_granreg( l_g );
    if ( l_grp != l_loaded ) {
      for ( l_ib = 0; l_ib < tm; ++l_ib ) {
        libxsmm_sme_mova( t, c, 0, 0, libxsmm_sme_tile( b, l_ib, l_j / t->vl ), (l_j % t->vl) / 4,
                             libxsmm_sme_creg( b, 0, l_ib ) );
      }
      l_loaded = l_grp;
    }
    libxsmm_sme_movz( c, l_t, libxsmm_sme_creg( b, l_q, l_ibr ) );
    if ( L >= t->vl ) {
      if ( 0 != l_sh ) {
        libxsmm_aarch64_instruction_sve_ext_splice( c, LIBXSMM_AARCH64_INSTR_SVE_EXT_V, libxsmm_sme_creg( b, l_q, l_ibr + 1 ), t->eb * l_sh, l_t );
      }
    } else {
      const unsigned int l_nxt = (l_ibr + 1 < tm && l_sh + L > t->vl) ? libxsmm_sme_creg( b, l_q, l_ibr + 1 ) : libxsmm_sme_creg( b, l_q, l_ibr );
      if ( 0 != l_sh ) {
        libxsmm_aarch64_instruction_sve_ext_splice( c, LIBXSMM_AARCH64_INSTR_SVE_EXT_V, l_nxt, t->eb * l_sh, l_t );
      }
      if ( l_j + 1 < b->nb ) {
        const unsigned int l_j1 = l_j + 1;
        unsigned int l_v0 = libxsmm_sme_creg( b, l_j1 % 4, 0 );
        if ( l_j1 / 4 != l_loaded ) {
          libxsmm_sme_mova_slice( t, c, libxsmm_sme_tile( b, 0, l_j1 / t->vl ), l_j1 % t->vl, LIBXSMM_SME_P_ALL, LIBXSMM_SME_Z_FNEXT );
          l_v0 = LIBXSMM_SME_Z_FNEXT;
        }
        libxsmm_sme_whilelt_n( t, c, LIBXSMM_SME_P_TMP, L );
        libxsmm_aarch64_instruction_sve_ext_splice( c, t->splice, l_v0, LIBXSMM_SME_P_TMP, l_t );
      }
    }
    l_pend[l_npend++] = l_g;
    if ( 4 == l_npend ) {
      libxsmm_sme_flat_flush( x, l_pend, l_npend, l_total );
      l_npend = 0;
    }
  }
  libxsmm_sme_flat_flush( x, l_pend, l_npend, l_total );
}

/* 1x1-tile block: all of C in z16-z31 (column s+r*q in z16+4s+q), loaded before the k-loop, added after it;
 * flat (C contiguous, the image fits into z16-z31): the flat image in z16.., the columns are cut out at
 * the end (ext) */
LIBXSMM_API_INLINE void libxsmm_sme_clate( libxsmm_sme_ctx* x, const libxsmm_sme_block* b, unsigned int pc, unsigned int add ) {
  libxsmm_generated_code* c = x->code;
  const libxsmm_sme_type* t = &x->t;
  unsigned int l_s, l_q;
  if ( 0 != libxsmm_sme_flat( x, b ) && b->nb * x->m <= LIBXSMM_SME_NZ_C * t->vl ) {
    const unsigned int l_nflat = libxsmm_sme_cdiv( b->nb * x->m, t->vl );
    unsigned int l_v;
    if ( 0 == add ) {
      for ( l_v = 0; l_v < l_nflat; ++l_v ) {
        const unsigned int l_rem = b->nb * x->m - t->vl * l_v;
        unsigned int l_p = LIBXSMM_SME_P_ALL;
        if ( l_rem < t->vl ) {
          libxsmm_sme_whilelt_n( t, c, LIBXSMM_SME_P_TMP, l_rem );
          l_p = LIBXSMM_SME_P_TMP;
        }
        if ( 0 == l_v % LIBXSMM_SME_OFFW ) {
          libxsmm_sme_add_imm( c, LIBXSMM_SME_X_T0, LIBXSMM_SME_X_CBLK, (long long)LIBXSMM_SME_VBYTES * l_v );
        }
        libxsmm_sme_ldst( t, c, 0, LIBXSMM_SME_Z_C + l_v, 1, 0, LIBXSMM_SME_X_T0, (int)(l_v % LIBXSMM_SME_OFFW), l_p );
      }
    } else {
      for ( l_s = 0; l_s < t->r; ++l_s ) {
        for ( l_q = 0; l_q < 4; ++l_q ) {
          const unsigned int l_col = l_s + t->r * l_q, l_z = LIBXSMM_SME_Z_CUT + 4 * l_s + l_q;
          const unsigned int l_lane = l_col * x->m;   /* first lane of the column in the flat image */
          if ( l_col >= b->nb ) {
            libxsmm_sme_zeroz( c, l_z );
          } else if ( 0 == l_lane % t->vl ) {
            libxsmm_sme_movz( c, l_z, LIBXSMM_SME_Z_C + l_lane / t->vl );
          } else {
            libxsmm_aarch64_instruction_sve_ext_splice( c, LIBXSMM_AARCH64_INSTR_SVE2_EXT_V, LIBXSMM_SME_Z_C + l_lane / t->vl,
                                                        t->eb * (l_lane % t->vl), l_z );
          }
        }
      }
      for ( l_s = 0; l_s < LIBXSMM_MIN(t->r, b->nb); ++l_s ) {
        libxsmm_sme_za_add( t, c, t->ntiles * l_s, LIBXSMM_SME_Z_CUT + 4 * l_s );
      }
    }
    return;
  }
  for ( l_s = 0; l_s < t->r; ++l_s ) {
    if ( 0 != add ) {
      if ( l_s < b->nb ) {
        libxsmm_sme_za_add( t, c, t->ntiles * l_s, LIBXSMM_SME_Z_C + 4 * l_s );
      }
    } else {
      for ( l_q = 0; l_q < 4; ++l_q ) {
        const unsigned int l_col = l_s + t->r * l_q, l_r = LIBXSMM_SME_Z_C + 4 * l_s + l_q;
        if ( l_col >= b->nb ) {
          libxsmm_sme_zeroz( c, l_r );
        } else {
          libxsmm_sme_add_imm( c, LIBXSMM_SME_X_T0, LIBXSMM_SME_X_CBLK, (long long)t->eb * l_col * x->ldc );
          libxsmm_sme_ldst( t, c, 0, l_r, 1, 0, LIBXSMM_SME_X_T0, 0, pc );
        }
      }
    }
  }
}

/* ZA -> C: 4 slices per mova into alternating register banks, then one store per C column */
LIBXSMM_API_INLINE void libxsmm_sme_creadout( libxsmm_sme_ctx* x, const libxsmm_sme_block* b, unsigned int pc ) {
  libxsmm_generated_code* c = x->code;
  const libxsmm_sme_type* t = &x->t;
  const unsigned int l_cn = libxsmm_sme_cnreg( b );
  unsigned int l_nbk = 0, l_jb, l_s0, l_ib, l_q;
  if ( 0 != libxsmm_sme_flat( x, b ) ) {
    if ( 1 == b->tm ) {
      libxsmm_sme_cstore_flat1( x, b );
    } else {
      libxsmm_sme_cstore_flat_wide( x, b );
    }
    return;
  }
  for ( l_jb = 0; l_jb < b->tn; ++l_jb ) {
    for ( l_s0 = 0; l_s0 < t->vl; l_s0 += 4 ) {
      int l_sh;   /* bank: 1 / 2 tile rows: the next 4 registers of the C registers, else z0-z15 */
      if ( t->vl * l_jb + l_s0 >= b->nb ) continue;
      if ( b->tm <= 2 ) l_sh = 4 * (int)(l_nbk % libxsmm_sme_cper( b ));
      else l_sh = (0 == l_nbk % 2) ? 0 : (LIBXSMM_SME_Z_OP - LIBXSMM_SME_Z_C);
      ++l_nbk;
      for ( l_ib = 0; l_ib < b->tm; ++l_ib ) {
        libxsmm_sme_mova( t, c, 0, 0, libxsmm_sme_tile( b, l_ib, l_jb ), l_s0 / 4,
                             (unsigned int)((int)libxsmm_sme_creg( b, 0, l_ib ) + l_sh) );
      }
      for ( l_q = 0; l_q < 4; ++l_q ) {
        const unsigned int l_col = t->vl * l_jb + l_s0 + l_q;
        if ( l_col >= b->nb ) continue;
        libxsmm_sme_add_imm( c, LIBXSMM_SME_X_T0, LIBXSMM_SME_X_CBLK, (long long)t->eb * l_col * x->ldc );
        libxsmm_sme_ldst( t, c, 1, (unsigned int)((int)libxsmm_sme_creg( b, l_q, 0 ) + l_sh), l_cn, (l_cn > 1) ? 1 : 0,
                             LIBXSMM_SME_X_T0, 0, pc );
      }
    }
  }
}

/* one block in ZA mode with batch-reduce: the k-loop once per batch of the group (their number at ws + 24), op(A)
 * and op(B) jump to the next batch after it; C is added after the last batch and stored once, i.e., stays in ZA
 * over the batches (the k-loops use z0-z14 only, C z16-z31 and ZA); op(A), op(B) of the first batch at x21, x22 */
LIBXSMM_API_INLINE void libxsmm_sme_block_za_br( libxsmm_sme_ctx* x, const libxsmm_sme_block* b, unsigned int first ) {
  libxsmm_generated_code* c = x->code;
  const libxsmm_sme_type* t = &x->t;
  const unsigned int K = x->k, D = LIBXSMM_SME_DIST, U = LIBXSMM_SME_KUNROLL;
  const unsigned int l_nf = b->tm * b->tn, l_cn = libxsmm_sme_cnreg( b ), l_per = libxsmm_sme_cper( b );
  const unsigned int l_late = (1 == b->tm && 1 == b->tn) ? 1 : 0;
  const unsigned int l_peel = (K <= LIBXSMM_SME_ZA_UNROLL) ? K : 0;   /* fully unrolled */
  unsigned int l_ng = 0, l_nr, l_niter = 0, l_pa, l_pb, l_pc, l_kk, l_i, l_r, l_l, l_jb;
  for ( l_jb = 0; l_jb < b->tn; ++l_jb ) l_ng += LIBXSMM_MIN( t->r, b->nb - t->vl * l_jb );
  l_nr = (0 != x->beta0 || 0 != l_late) ? 0 : libxsmm_sme_cdiv( l_ng, l_per );
  libxsmm_sme_oppreds( x, b, &l_pa, &l_pb );
  l_pc = libxsmm_sme_pred( t, c, b->mb, l_cn, (1 == l_cn) ? LIBXSMM_SME_P_C : LIBXSMM_SME_PN_C );
  if ( 0 == first ) libxsmm_aarch64_instruction_sme_zero( c, LIBXSMM_SME_ZA_ALL );
  if ( 0 != l_late && 0 == x->beta0 ) libxsmm_sme_clate( x, b, l_pc, 0 );
  libxsmm_sme_mov( c, LIBXSMM_SME_X_PA, LIBXSMM_SME_X_ABLK );
  libxsmm_sme_mov( c, LIBXSMM_SME_X_PB, LIBXSMM_SME_X_BBLK );
  libxsmm_aarch64_instruction_alu_move( c, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF, LIBXSMM_SME_X_WS, LIBXSMM_AARCH64_GP_REG_UNDEF, 24,
                                        LIBXSMM_SME_X_LBR );
  libxsmm_aarch64_instruction_register_jump_back_label( c, &x->lt );
  for ( l_kk = 0; l_kk < LIBXSMM_MIN(D, K); ++l_kk ) {
    libxsmm_sme_load( x, b, l_kk, l_pa, l_pb );
  }
  for ( l_kk = 0; l_kk < l_peel; ++l_kk ) {
    if ( l_kk + D < K ) libxsmm_sme_load( x, b, l_kk + D, l_pa, l_pb );
    for ( l_i = 0; l_i < l_nf; ++l_i ) libxsmm_sme_mopa_one( x, b, l_kk, l_i );
  }
  if ( K > l_peel ) {
    if ( K - l_peel > D ) l_niter = (K - l_peel - D) / U;
    libxsmm_sme_iters( x, b, l_peel, l_niter, 0, 0, l_pa, l_pb );
    for ( l_kk = l_peel + l_niter * U; l_kk < K; ++l_kk ) {
      if ( l_kk + D < K ) libxsmm_sme_load( x, b, l_kk + D, l_pa, l_pb );
      for ( l_i = 0; l_i < l_nf; ++l_i ) libxsmm_sme_mopa_one( x, b, l_kk, l_i );
    }
  }
  libxsmm_sme_add_imm( c, LIBXSMM_SME_X_PA, LIBXSMM_SME_X_PA, x->br_ja );
  libxsmm_sme_add_imm( c, LIBXSMM_SME_X_PB, LIBXSMM_SME_X_PB, x->br_jb );
  libxsmm_generator_loop_footer_aarch64( c, &x->lt, LIBXSMM_SME_X_LBR, 1 );
  if ( 0 != l_late && 0 == x->beta0 ) libxsmm_sme_clate( x, b, l_pc, 1 );
  for ( l_r = 0; l_r < l_nr; ++l_r ) {
    for ( l_l = 0; l_l < libxsmm_sme_cnloads( t, b, l_r ); ++l_l ) libxsmm_sme_cload( x, b, l_pc, l_r, l_l );
    libxsmm_sme_cadds( x, b, l_r );
  }
  libxsmm_sme_creadout( x, b, l_pc );
}

/* one block in ZA mode: op(A) from x21, op(B) from x22, C at x23; first: ZA is zero already;
 * single: the only block of the call */
LIBXSMM_API_INLINE void libxsmm_sme_block_za( libxsmm_sme_ctx* x, const libxsmm_sme_block* b, unsigned int first, unsigned int single ) {
  libxsmm_generated_code* c = x->code;
  const libxsmm_sme_type* t = &x->t;
  const unsigned int K = x->k, D = LIBXSMM_SME_DIST, U = LIBXSMM_SME_KUNROLL;
  const unsigned int CR = LIBXSMM_SME_CROUND, CA = LIBXSMM_SME_CADD;
  const unsigned int l_nf = b->tm * b->tn, l_cn = libxsmm_sme_cnreg( b ), l_per = libxsmm_sme_cper( b );
  const unsigned int l_late = (1 == b->tm && 1 == b->tn) ? 1 : 0;
  unsigned int l_ng = 0, l_nr, l_nin = 0, l_peel, l_niter = 0, l_pa, l_pb, l_pc, l_kk, l_i, l_r, l_l, l_jb;
  if ( 0 != x->br ) {
    libxsmm_sme_block_za_br( x, b, first );
    return;
  }
  for ( l_jb = 0; l_jb < b->tn; ++l_jb ) l_ng += LIBXSMM_MIN( t->r, b->nb - t->vl * l_jb );
  l_nr = (0 != x->beta0 || 0 != l_late) ? 0 : libxsmm_sme_cdiv( l_ng, l_per );
  if ( 0 == single ) {   /* round r inside the k-loop: C loads from k-step CR*r on (LIBXSMM_SME_CLPK per k-step), adds at CR*r + CA */
    while ( l_nin < l_nr && CR * l_nin + CA + 1 <= K ) ++l_nin;
  }
  libxsmm_sme_oppreds( x, b, &l_pa, &l_pb );
  l_pc = libxsmm_sme_pred( t, c, b->mb, l_cn, (1 == l_cn) ? LIBXSMM_SME_P_C : LIBXSMM_SME_PN_C );
  if ( 0 == first ) libxsmm_aarch64_instruction_sme_zero( c, LIBXSMM_SME_ZA_ALL );
  if ( 0 != l_late && 0 == x->beta0 ) libxsmm_sme_clate( x, b, l_pc, 0 );
  libxsmm_sme_mov( c, LIBXSMM_SME_X_PA, LIBXSMM_SME_X_ABLK );
  libxsmm_sme_mov( c, LIBXSMM_SME_X_PB, LIBXSMM_SME_X_BBLK );
  for ( l_kk = 0; l_kk < LIBXSMM_MIN(D, K); ++l_kk ) {
    libxsmm_sme_load( x, b, l_kk, l_pa, l_pb );
  }
  if ( K <= LIBXSMM_SME_ZA_UNROLL ) l_peel = K;   /* fully unrolled */
  else if ( 0 != single && 0 != l_nr ) l_peel = U;
  else if ( 0 != l_nin ) l_peel = libxsmm_sme_rup( CR * (l_nin - 1) + CA + 1, U );
  else l_peel = 0;
  for ( l_kk = 0; l_kk < l_peel; ++l_kk ) {
    if ( l_kk + D < K ) {
      libxsmm_sme_load( x, b, l_kk + D, l_pa, l_pb );
    }
    for ( l_i = 0; l_i < l_nf; ++l_i ) {
      libxsmm_sme_mopa_one( x, b, l_kk, l_i );
      if ( 0 != l_i ) continue;
      if ( 0 != single && 0 != l_nr && 0 == l_kk ) {
        for ( l_l = 0; l_l < libxsmm_sme_cnloads( t, b, 0 ); ++l_l ) libxsmm_sme_cload( x, b, l_pc, 0, l_l );
      }
      for ( l_r = 0; l_r < l_nin; ++l_r ) {
        for ( l_l = 0; l_l < libxsmm_sme_cnloads( t, b, l_r ); ++l_l ) {
          if ( CR * l_r + l_l / LIBXSMM_SME_CLPK == l_kk ) libxsmm_sme_cload( x, b, l_pc, l_r, l_l );
        }
        if ( CR * l_r + CA == l_kk ) libxsmm_sme_cadds( x, b, l_r );
      }
    }
  }
  if ( K > l_peel ) {
    if ( K - l_peel > D ) l_niter = (K - l_peel - D) / U;
    libxsmm_sme_iters( x, b, l_peel, l_niter, 0, 0, l_pa, l_pb );
    for ( l_kk = l_peel + l_niter * U; l_kk < K; ++l_kk ) {
      if ( l_kk + D < K ) {
        libxsmm_sme_load( x, b, l_kk + D, l_pa, l_pb );
      }
      for ( l_i = 0; l_i < l_nf; ++l_i ) {
        libxsmm_sme_mopa_one( x, b, l_kk, l_i );
      }
    }
  }
  /* what did not fit into the k-loop */
  if ( 0 != l_late && 0 == x->beta0 ) libxsmm_sme_clate( x, b, l_pc, 1 );
  for ( l_r = (0 != single) ? 0 : l_nin; l_r < l_nr; ++l_r ) {
    if ( 0 == single || 0 != l_r ) {
      for ( l_l = 0; l_l < libxsmm_sme_cnloads( t, b, l_r ); ++l_l ) libxsmm_sme_cload( x, b, l_pc, l_r, l_l );
    }
    libxsmm_sme_cadds( x, b, l_r );
  }
  libxsmm_sme_creadout( x, b, l_pc );
}

/* ZA mode for all blocks: strip by strip (x19/x20 = op(A)/C at the strip, x21 = op(A) at the strip,
 * x22 = op(B) at the block, x23 = C block), loops over identical blocks of a strip and over identical
 * strips (x24); alone: the only row group of the call */
LIBXSMM_API_INLINE void libxsmm_sme_za_all( libxsmm_sme_ctx* x, unsigned int abase, unsigned int bbase, unsigned int alone ) {
  libxsmm_generated_code* c = x->code;
  const libxsmm_sme_type* t = &x->t;
  libxsmm_sme_strip l_strips[LIBXSMM_SME_MAX_STRIPS];
  unsigned int l_nblocks, l_ns, l_st, l_scnt, l_run, l_first = alone;
  l_ns = libxsmm_sme_plan_strips( t, x->m, x->n, l_strips, &l_nblocks );
  libxsmm_sme_mov( c, LIBXSMM_SME_X_ASTRIP, abase );
  libxsmm_sme_mov( c, LIBXSMM_SME_X_CPNL, LIBXSMM_SME_X_C );
  for ( l_st = 0; l_st < l_ns; l_st += l_scnt ) {
    const libxsmm_sme_strip* l_p = &l_strips[l_st];
    for ( l_scnt = 1; l_st + l_scnt < l_ns && l_strips[l_st + l_scnt].mb == l_p->mb && l_strips[l_st + l_scnt].width == l_p->width; ++l_scnt );
    if ( l_scnt > 1 ) {
      libxsmm_generator_loop_header_aarch64( c, &x->lt, LIBXSMM_SME_X_LPNL, l_scnt );
    }
    libxsmm_sme_mov( c, LIBXSMM_SME_X_ABLK, LIBXSMM_SME_X_ASTRIP );
    libxsmm_sme_mov( c, LIBXSMM_SME_X_CBLK, LIBXSMM_SME_X_CPNL );
    libxsmm_sme_mov( c, LIBXSMM_SME_X_BBLK, bbase );
    for ( l_run = 0; l_run < LIBXSMM_SME_NPART; ++l_run ) {   /* blocks of full width, then the edge block */
      const unsigned int l_nb = (0 == l_run) ? l_p->width : x->n % l_p->width;
      const unsigned int l_cnt = (0 == l_run) ? x->n / l_p->width : ((0 != l_nb) ? 1 : 0);
      libxsmm_sme_block l_b;
      if ( 0 == l_cnt ) continue;
      l_b.mb = l_p->mb; l_b.nb = l_nb; l_b.tm = l_p->tm; l_b.tn = libxsmm_sme_cdiv( l_nb, t->vl );
      if ( l_cnt > 1 ) {
        libxsmm_generator_loop_header_aarch64( c, &x->lt, LIBXSMM_SME_X_LBLK, l_cnt );
      }
      libxsmm_sme_block_za( x, &l_b, (0 != l_first && 1 == l_cnt && 1 == l_scnt) ? 1 : 0, (0 != alone && 1 == l_nblocks) ? 1 : 0 );
      l_first = 0;
      libxsmm_sme_add_imm( c, LIBXSMM_SME_X_BBLK, LIBXSMM_SME_X_BBLK, (long long)t->eb * l_nb );
      libxsmm_sme_add_imm( c, LIBXSMM_SME_X_CBLK, LIBXSMM_SME_X_CBLK, (long long)t->eb * l_nb * x->ldc );
      if ( l_cnt > 1 ) {
        libxsmm_generator_loop_footer_aarch64( c, &x->lt, LIBXSMM_SME_X_LBLK, 1 );
      }
    }
    libxsmm_sme_add_imm( c, LIBXSMM_SME_X_ASTRIP, LIBXSMM_SME_X_ASTRIP, (long long)t->eb * l_p->mb );
    libxsmm_sme_add_imm( c, LIBXSMM_SME_X_CPNL, LIBXSMM_SME_X_CPNL, (long long)t->eb * l_p->mb );
    if ( l_scnt > 1 ) {
      libxsmm_generator_loop_footer_aarch64( c, &x->lt, LIBXSMM_SME_X_LPNL, 1 );
    }
  }
}

/* ------------------------------------------------------------------------------------ planning */
/* the row-dependent part of the plan for m rows (the whole problem or a row group); up to
 * LIBXSMM_SME_TMAX vectors of rows are a single row strip of ZA mode */
LIBXSMM_API_INLINE int libxsmm_sme_set_rows( libxsmm_sme_ctx* x, unsigned int m ) {
  const libxsmm_sme_type* t = &x->t;
  if ( m <= t->blk || (m <= LIBXSMM_SME_TMAX * t->vl && 0 != m % t->vl) ) return 0;
  x->m = m;
  x->fcnt = m / t->blk;
  x->medge = m % t->blk;
  x->last_i0 = (0 != x->medge) ? t->blk * x->fcnt : t->blk * (x->fcnt - 1);
  x->last_mb = (0 != x->medge) ? x->medge : t->blk;
  return 1;
}

/* elements of a k-step of op(A) packed for the given rows: full blocks of LIBXSMM_SME_TMAX tiles (the
 * packing through ZA), full vectors (the packing of a plain int8 A) */
LIBXSMM_API_INLINE unsigned int libxsmm_sme_apad( const libxsmm_sme_ctx* x, unsigned int rows ) {
  return libxsmm_sme_rup( rows, (0 != x->a_plain) ? x->t.vl : LIBXSMM_SME_TMAX * x->t.vl );
}

/* padded sizes of the packed operands: rows / columns to full blocks of LIBXSMM_SME_TMAX tiles,
 * k to full rounds of the packing */
LIBXSMM_API_INLINE void libxsmm_sme_set_pads( libxsmm_sme_ctx* x ) {
  const libxsmm_sme_type* t = &x->t;
  x->mpad = libxsmm_sme_apad( x, x->m );
  x->npad = libxsmm_sme_rup( x->n, LIBXSMM_SME_TMAX * t->vl );
  x->kpad = libxsmm_sme_rup( x->k, t->blk );
}

/* fills the plan of the (possibly swapped) problem; returns 1 if dump mode applies */
LIBXSMM_API_INLINE int libxsmm_sme_plan( libxsmm_sme_ctx* x ) {
  const libxsmm_sme_type* t = &x->t;
  if ( x->k < LIBXSMM_SME_MINK || x->n <= t->vl || 0 == libxsmm_sme_set_rows( x, x->m ) ) return 0;
  x->nfull = x->n / t->blk;
  x->nedge = x->n % t->blk;
  libxsmm_sme_set_pads( x );
  return 1;
}

typedef struct libxsmm_sme_variant {   /* plan of a row group */
  unsigned int m, G, pred, d_load, d_mem, max_extra, op_words, panel;
} libxsmm_sme_variant;

/* plan of a row group of m rows, with (bgt) or without background transposition */
LIBXSMM_API_INLINE int libxsmm_sme_variant_plan( libxsmm_sme_ctx* x, unsigned int m, unsigned int bgt, libxsmm_sme_variant* v ) {
  const libxsmm_sme_type* t = &x->t;
  memset( v, 0, sizeof(*v) );
  if ( 0 == libxsmm_sme_set_rows( x, m ) ) return 0;
  v->m = m;
  if ( 0 != bgt ) {
    if ( 0 == libxsmm_sme_bgt_feasible( x ) ) return 0;
    v->G = x->G; v->pred = x->pred; v->op_words = x->op_words;
    v->d_load = x->d_load; v->d_mem = x->d_mem; v->max_extra = x->max_extra;
    /* panel buffer: the k transposed by all row blocks (full rounds), a row of the panel each */
    v->panel = libxsmm_sme_rup( (x->fcnt + ((0 != x->medge) ? 1 : 0)) * x->G * t->vl, t->blk ) * LIBXSMM_SME_BLKB;
  }
  return 1;
}

LIBXSMM_API_INLINE void libxsmm_sme_variant_use( libxsmm_sme_ctx* x, const libxsmm_sme_variant* v ) {
  libxsmm_sme_set_rows( x, v->m );
  x->G = v->G; x->pred = v->pred; x->op_words = v->op_words;
  x->d_load = v->d_load; x->d_mem = v->d_mem; x->max_extra = v->max_extra;
}

/* code size of the fully unrolled k-loops of a variant with background transposition: up to 3 block
 * variants, per k-step 2 loads, 2 adds, 4 MOPAs, plus the background ops */
LIBXSMM_API_INLINE unsigned long long libxsmm_sme_variant_code( const libxsmm_sme_ctx* x, const libxsmm_sme_variant* v ) {
  const unsigned long long l_nvar = LIBXSMM_SME_NFULLVAR + ((0 != v->m % x->t.blk) ? 1 : 0);
  return (unsigned long long)LIBXSMM_SME_IW * l_nvar *
         ((unsigned long long)LIBXSMM_SME_KSTEP_WORDS * x->k + v->op_words + LIBXSMM_SME_BLOCK_WORDS);
}

/* the problem in k-steps (int8: 4 k per k-step, a 32-bit lane each) */
LIBXSMM_API_INLINE void libxsmm_sme_set_problem( libxsmm_sme_ctx* x, const libxsmm_gemm_descriptor* d, unsigned int swap ) {
  x->swap = swap;
  x->k = (LIBXSMM_SME_KIND_I8 == x->t.kind) ? ((unsigned int)d->k / LIBXSMM_SME_I8_PACK) : (unsigned int)d->k;
  x->ldc = (unsigned int)d->ldc;
  x->beta0 = ((d->flags & LIBXSMM_GEMM_FLAG_BETA_0) != 0) ? 1 : 0;
  if ( 0 == swap ) {
    x->m = (unsigned int)d->m; x->n = (unsigned int)d->n;
    x->lda = (unsigned int)d->lda; x->ldb = (unsigned int)d->ldb;
    x->ta = ((d->flags & LIBXSMM_GEMM_FLAG_TRANS_A) != 0) ? 1 : 0;
    x->tb = ((d->flags & LIBXSMM_GEMM_FLAG_TRANS_B) != 0) ? 1 : 0;
    x->a_plain = (LIBXSMM_SME_KIND_I8 == x->t.kind && 0 == (d->flags & LIBXSMM_GEMM_FLAG_VNNI_A)) ? 1 : 0;
  } else {   /* C^T = B A: A' = B (n x k, not transposed), B' = A (k x m, not transposed) */
    x->m = (unsigned int)d->n; x->n = (unsigned int)d->m;
    x->lda = (unsigned int)d->ldb; x->ldb = (unsigned int)d->lda;
    x->ta = 0;
    x->tb = 0;
    x->a_plain = 0;
  }
}

/* a chunk of the problem (the descriptor's coordinates; k in k-steps) */
typedef struct libxsmm_sme_sub {
  unsigned int m, n, k, beta0;
} libxsmm_sme_sub;

/* the problem, or the chunk s of it if s is given */
LIBXSMM_API_INLINE void libxsmm_sme_set_sub( libxsmm_sme_ctx* x, const libxsmm_gemm_descriptor* d, unsigned int swap,
                                                const libxsmm_sme_sub* s ) {
  libxsmm_sme_set_problem( x, d, swap );
  if ( NULL != s ) {
    x->m = (0 == swap) ? s->m : s->n;
    x->n = (0 == swap) ? s->n : s->m;
    x->k = s->k;
    x->beta0 = s->beta0;
  }
}

/* bytes of an op(A) packed into the workspace (a transposed A, a plain int8 A): k-steps of mpad elements;
 * the packing through ZA writes full rounds of k, the packing of a plain int8 A the k-steps only */
LIBXSMM_API_INLINE unsigned int libxsmm_sme_pa_bytes( const libxsmm_sme_ctx* x ) {
  if ( 0 == x->a_packed ) return 0;
  return ((0 != x->a_plain) ? x->k : x->kpad) * x->mpad * x->t.eb;
}

/* packs op(A) of the m rows at x0 (the row group) into the workspace */
LIBXSMM_API_INLINE void libxsmm_sme_pack_a( libxsmm_sme_ctx* x ) {
  const libxsmm_sme_type* t = &x->t;
  if ( 0 != x->a_plain ) {   /* int8: 4 columns of A are a k-step of 32-bit elements */
    libxsmm_sme_pack_vnni( x, LIBXSMM_SME_X_A, x->m, LIBXSMM_SME_X_WS, x->mpad * t->eb );
  } else {                   /* op(A)[i, k] = A[k + i*lda]: columns i of A are contiguous over k */
    libxsmm_sme_pack( x, LIBXSMM_SME_X_A, (long long)t->eb * x->lda, x->k, x->m, LIBXSMM_SME_X_WS, x->mpad * t->eb );
  }
}

/* x0 = A of the next row group (after the m rows of this one) */
LIBXSMM_API_INLINE void libxsmm_sme_next_a( libxsmm_sme_ctx* x ) {
  const long long l_bytes = (0 != x->a_plain) ? (long long)x->m : (long long)x->t.eb * x->m * x->lda;
  libxsmm_sme_add_imm( x->code, LIBXSMM_SME_X_A, LIBXSMM_SME_X_A, l_bytes );
}

/* dump mode layout of the planned problem: row groups if all of op(A) packed does not fit into the
 * workspace (op(A) of a group of R rows packed, then all panels; op(B) is transposed again for every
 * group), background transposition if it fits; returns 1 if the workspace fits */
LIBXSMM_API_INLINE int libxsmm_sme_dump_layout( libxsmm_sme_ctx* x, libxsmm_sme_variant* var, unsigned int* nfr, unsigned int* rem ) {
  const libxsmm_sme_type* t = &x->t;
  const unsigned int l_m = x->m;
  const unsigned int l_area = t->blk * LIBXSMM_SME_BLKB;   /* bytes of a block of full columns */
  unsigned int l_ng;
  x->a_packed = (0 != x->ta || 0 != x->a_plain) ? 1 : 0;
  x->b_packed = (0 == x->tb) ? 1 : 0;
  for ( l_ng = 1; ; ++l_ng ) {
    unsigned int l_rows;
    if ( l_ng > 1 && (0 == x->a_packed || 0 != x->swap) ) return 0;
    l_rows = (1 == l_ng) ? l_m : libxsmm_sme_rup( libxsmm_sme_cdiv( l_m, l_ng ), t->blk );
    if ( l_rows < LIBXSMM_SME_MIN_RBLK * t->blk ) return 0;
    *nfr = l_m / l_rows;
    *rem = l_m % l_rows;
    /* all groups with background transposition, if that fits */
    x->bgt = (0 != libxsmm_sme_variant_plan( x, l_rows, 1, &var[0] ) &&
              (0 == *rem || 0 != libxsmm_sme_variant_plan( x, *rem, 1, &var[1] )) &&
              libxsmm_sme_variant_code( x, &var[0] ) + ((0 != *rem) ? libxsmm_sme_variant_code( x, &var[1] ) : 0)
                + LIBXSMM_SME_CODE_MARGIN <= LIBXSMM_SME_MAX_CODE) ? 1 : 0;
    if ( 0 == x->bgt ) {   /* else op(B) packed up front */
      if ( 0 != x->swap ) return 0;
      if ( 0 == libxsmm_sme_variant_plan( x, l_rows, 0, &var[0] ) ||
           (0 != *rem && 0 == libxsmm_sme_variant_plan( x, *rem, 0, &var[1] )) ) continue;
    }
    x->mpad = libxsmm_sme_apad( x, l_rows );
    x->pa_bytes = libxsmm_sme_pa_bytes( x );
    if ( 0 != x->bgt ) {   /* the panel in use, the panel in the making, the edge panel */
      const unsigned int l_panel = LIBXSMM_MAX( var[0].panel, (0 != *rem) ? var[1].panel : 0 );
      x->pb_bytes = 0;
      x->pb0 = x->pa_bytes;
      x->pb1 = x->pb0 + l_panel;
      x->pbe = x->pb1 + l_panel;
      x->dump_off = x->pbe + ((0 != x->nedge) ? x->kpad * LIBXSMM_SME_BLKB : 0);
    } else {
      x->pb_bytes = (0 != x->b_packed) ? x->kpad * x->npad * t->eb : 0;
      x->dump_off = x->pa_bytes + x->pb_bytes;
    }
    x->dummy_off = x->dump_off + l_area;   /* behind the dump buffer */
    x->scr_off = x->dummy_off + l_area;    /* behind the dummy area */
    x->ws_bytes = x->scr_off + LIBXSMM_SME_NSCR * libxsmm_sme_scr_bytes( t );
    if ( x->ws_bytes <= LIBXSMM_SME_MAX_WS ) return 1;
  }
}

/* k-stride of an op(B) packed up front: an immediate, or a register if it does not fit */
LIBXSMM_API_INLINE void libxsmm_sme_packed_b_stride( libxsmm_sme_ctx* x, unsigned int reg ) {
  x->b_stride_reg = LIBXSMM_AARCH64_GP_REG_UNDEF;
  x->b_stride_imm = x->npad * x->t.eb;
  if ( x->b_stride_imm >= (1U << 12) ) {
    libxsmm_aarch64_instruction_alu_set_imm64( x->code, reg, x->b_stride_imm );
    x->b_stride_reg = reg;
  }
}

/* dump mode between prologue and epilogue: A, B, C at x0-x2 (TT: B, A, C), the plan of the first row group in use */
LIBXSMM_API_INLINE void libxsmm_sme_dump_body( libxsmm_sme_ctx* x, const libxsmm_sme_variant* var, unsigned int nfr, unsigned int rem ) {
  libxsmm_generated_code* c = x->code;
  const libxsmm_sme_type* t = &x->t;
  unsigned int l_abase, l_g;
  l_abase = (0 != x->a_packed) ? LIBXSMM_SME_X_WS : LIBXSMM_SME_X_A;
  x->a_stride_reg = LIBXSMM_SME_X_KA;
  if ( 0 == x->bgt ) {
    if ( 0 != x->b_packed ) {   /* op(B)[k, j] = B[k + j*ldb]: columns j of B are contiguous over k */
      libxsmm_sme_add_imm( c, LIBXSMM_SME_X_PK_DSTK, LIBXSMM_SME_X_WS, x->pa_bytes );
      libxsmm_sme_pack( x, LIBXSMM_SME_X_B, libxsmm_sme_bcol( x ), x->k, x->n, LIBXSMM_SME_X_PK_DSTK, x->npad * t->eb );
      libxsmm_sme_packed_b_stride( x, LIBXSMM_SME_X_BSTR );
    } else {
      x->b_stride_reg = LIBXSMM_SME_X_LDB;
    }
  }
  for ( l_g = 0; l_g < LIBXSMM_SME_NPART; ++l_g ) {   /* full row groups (x3 counts them), then the rest */
    const unsigned int l_cnt = (0 == l_g) ? nfr : ((0 != rem) ? 1 : 0);
    if ( 0 == l_cnt ) continue;
    libxsmm_sme_variant_use( x, &var[l_g] );
    if ( l_cnt > 1 ) {
      libxsmm_generator_loop_header_aarch64( c, &x->lt, LIBXSMM_SME_X_LGRP, l_cnt );
    }
    if ( 0 != x->a_packed ) {
      libxsmm_sme_pack_a( x );
    }
    if ( 0 != x->bgt ) {
      libxsmm_sme_bgt_all( x, l_abase );
    } else {
      if ( 0 != x->b_packed ) {
        libxsmm_sme_add_imm( c, LIBXSMM_SME_X_BBLK, LIBXSMM_SME_X_WS, x->pa_bytes );
      } else {
        libxsmm_sme_mov( c, LIBXSMM_SME_X_BBLK, LIBXSMM_SME_X_B );
      }
      libxsmm_sme_bg_all( x, l_abase );
    }
    if ( 0 == l_g && (l_cnt > 1 || 0 != rem) ) {   /* next row group */
      libxsmm_sme_next_a( x );
      libxsmm_sme_add_imm( c, LIBXSMM_SME_X_C, LIBXSMM_SME_X_C, (long long)t->eb * x->m );
    }
    if ( l_cnt > 1 ) {
      libxsmm_generator_loop_footer_aarch64( c, &x->lt, LIBXSMM_SME_X_LGRP, 1 );
    }
  }
}

LIBXSMM_API_INLINE void libxsmm_sme_dump_generate( libxsmm_sme_ctx* x, const libxsmm_sme_variant* var, unsigned int nfr, unsigned int rem ) {
  libxsmm_reset_loop_label_tracker( &x->lt );
  libxsmm_sme_variant_use( x, &var[0] );
  libxsmm_sme_prologue( x );
  libxsmm_sme_dump_body( x, var, nfr, rem );
  libxsmm_sme_epilogue( x );
}

/* ZA mode layout (op(A) / op(B) packed up front if transposed, a plain int8 A too); row groups if the
 * packed plain int8 A does not fit into the workspace (as many vectors of rows as fit: full blocks of
 * LIBXSMM_SME_TMAX tiles, else 2 or 1; op(B) is packed once); returns 1 if the workspace fits */
LIBXSMM_API_INLINE int libxsmm_sme_za_layout( libxsmm_sme_ctx* x, unsigned int* nfr, unsigned int* rem ) {
  const libxsmm_sme_type* t = &x->t;
  libxsmm_sme_strip l_strips[LIBXSMM_SME_MAX_STRIPS];
  unsigned int l_nblocks;
  *nfr = 1;
  *rem = 0;
  if ( 0 == libxsmm_sme_plan_strips( t, x->m, x->n, l_strips, &l_nblocks ) ) return 0;
  libxsmm_sme_set_pads( x );
  x->a_packed = (0 != x->ta || 0 != x->a_plain) ? 1 : 0;
  x->b_packed = (0 == x->tb) ? 1 : 0;
  x->pa_bytes = libxsmm_sme_pa_bytes( x );
  x->pb_bytes = (0 != x->b_packed) ? x->kpad * x->npad * t->eb : 0;
  x->bgt = 0;
  if ( 0 != x->a_plain && x->pa_bytes + x->pb_bytes > LIBXSMM_SME_MAX_WS ) {
    const unsigned int l_bytes = x->k * t->vl * t->eb;   /* of a vector of rows of op(A) packed */
    unsigned int l_nv;                                   /* vectors of rows of a group */
    if ( x->pb_bytes + l_bytes > LIBXSMM_SME_MAX_WS ) return 0;
    l_nv = (LIBXSMM_SME_MAX_WS - x->pb_bytes) / l_bytes;
    l_nv = (l_nv >= LIBXSMM_SME_TMAX) ? (l_nv - l_nv % LIBXSMM_SME_TMAX) : ((l_nv >= 2) ? 2 : 1);
    x->mpad = l_nv * t->vl;
    *nfr = x->m / x->mpad;
    *rem = x->m % x->mpad;
    x->pa_bytes = libxsmm_sme_pa_bytes( x );
  }
  x->ws_bytes = x->pa_bytes + x->pb_bytes;
  return (x->ws_bytes <= LIBXSMM_SME_MAX_WS) ? 1 : 0;
}

/* ZA mode between prologue and epilogue: A, B, C at x0-x2 */
LIBXSMM_API_INLINE void libxsmm_sme_za_body( libxsmm_sme_ctx* x, unsigned int nfr, unsigned int rem ) {
  libxsmm_generated_code* c = x->code;
  const libxsmm_sme_type* t = &x->t;
  const unsigned int l_alone = (1 == nfr && 0 == rem) ? 1 : 0;
  unsigned int l_abase = LIBXSMM_SME_X_A, l_bbase = LIBXSMM_SME_X_B, l_rows[LIBXSMM_SME_NPART], l_g;
  l_rows[0] = (x->m - rem) / nfr;   /* rows of a full row group, of the rest */
  l_rows[1] = rem;
  /* w8 = 0, w9 = 8: vector select of the vgx4 groups of ZA */
  libxsmm_aarch64_instruction_alu_move_imm16( c, LIBXSMM_AARCH64_INSTR_GP_MOVZ, LIBXSMM_SME_W_VG0, 0, 0 );
  libxsmm_aarch64_instruction_alu_move_imm16( c, LIBXSMM_AARCH64_INSTR_GP_MOVZ, LIBXSMM_SME_W_VG1, 0, 8 );
  x->a_stride_reg = LIBXSMM_SME_X_KA;
  x->b_stride_reg = LIBXSMM_SME_X_LDB;
  if ( 0 != x->a_packed ) {   /* all rows here, row groups one by one below */
    if ( 0 != l_alone ) {
      libxsmm_sme_pack_a( x );
    }
    l_abase = LIBXSMM_SME_X_WS;
  }
  if ( 0 != x->b_packed ) {   /* op(B)[k, j] = B[k + j*ldb]: columns j of B are contiguous over k */
    libxsmm_sme_add_imm( c, LIBXSMM_SME_X_PBUF, LIBXSMM_SME_X_WS, x->pa_bytes );
    libxsmm_sme_pack( x, LIBXSMM_SME_X_B, libxsmm_sme_bcol( x ), x->k, x->n, LIBXSMM_SME_X_PBUF, x->npad * t->eb );
    l_bbase = LIBXSMM_SME_X_PBUF;
    libxsmm_sme_packed_b_stride( x, LIBXSMM_SME_X_BSTR_ZA );
  }
  for ( l_g = 0; l_g < LIBXSMM_SME_NPART; ++l_g ) {   /* full row groups (x3 counts them), then the rest */
    const unsigned int l_cnt = (0 == l_g) ? nfr : ((0 != rem) ? 1 : 0);
    if ( 0 == l_cnt ) continue;
    x->m = l_rows[l_g];
    if ( l_cnt > 1 ) {
      libxsmm_generator_loop_header_aarch64( c, &x->lt, LIBXSMM_SME_X_LGRP, l_cnt );
    }
    if ( 0 != x->a_packed && 0 == l_alone ) {
      libxsmm_sme_pack_a( x );
    }
    libxsmm_sme_za_all( x, l_abase, l_bbase, l_alone );
    if ( 0 == l_g && (l_cnt > 1 || 0 != rem) ) {   /* next row group */
      libxsmm_sme_next_a( x );
      libxsmm_sme_add_imm( c, LIBXSMM_SME_X_C, LIBXSMM_SME_X_C, (long long)t->eb * x->m );
    }
    if ( l_cnt > 1 ) {
      libxsmm_generator_loop_footer_aarch64( c, &x->lt, LIBXSMM_SME_X_LGRP, 1 );
    }
  }
}

LIBXSMM_API_INLINE void libxsmm_sme_za_generate( libxsmm_sme_ctx* x, unsigned int nfr, unsigned int rem ) {
  libxsmm_reset_loop_label_tracker( &x->lt );
  libxsmm_sme_prologue( x );
  libxsmm_sme_za_body( x, nfr, rem );
  libxsmm_sme_epilogue( x );
}

LIBXSMM_API_INLINE int libxsmm_sme_alloc( libxsmm_sme_ctx* x ) {
  if ( NULL != x->ops ) return 1;
  x->ops_cap = LIBXSMM_SME_OPS_CAP;      /* background ops of one block: <= ~1200 (8 k-groups + C update) */
  x->words_cap = LIBXSMM_SME_WORDS_CAP;
  x->deps_cap = LIBXSMM_SME_DEPS_CAP;
  x->ops = (libxsmm_sme_op*)malloc( sizeof(libxsmm_sme_op) * x->ops_cap );
  x->words = (unsigned int*)malloc( sizeof(unsigned int) * x->words_cap );
  x->deps = (unsigned int*)malloc( sizeof(unsigned int) * x->deps_cap );
  x->used_n = (unsigned char*)malloc( (size_t)x->k + 1 );
  x->used_v = (unsigned char*)malloc( (size_t)x->k + 1 );
  x->opcode = *x->code;
  x->opcode.last_error = 0;
  return (NULL != x->ops && NULL != x->words && NULL != x->deps && NULL != x->used_n && NULL != x->used_v) ? 1 : 0;
}

/* ------------------------------------------------------------------------------------ entry point */
/* datatypes, flags and sizes of the kernels generated here; fills the element type; returns 1 if supported */
LIBXSMM_API_INLINE int libxsmm_sme_supported( const libxsmm_gemm_descriptor* d, libxsmm_sme_type* t ) {
  /* stride batch-reduce: a loop over the batches around the chunks (libxsmm_sme_chunk_generate) */
  const unsigned int l_flags = (unsigned int)d->flags & ~(unsigned int)(LIBXSMM_GEMM_FLAG_BETA_0 | LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE);
  const unsigned int l_trans = LIBXSMM_GEMM_FLAG_TRANS_A | LIBXSMM_GEMM_FLAG_TRANS_B;
  const int l_ab = LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( d->datatype );
  const int l_c = LIBXSMM_GEMM_GETENUM_C_PREC( d->datatype );
  if ( d->m <= 0 || d->n <= 0 || d->k <= 0 ) return 0;
  if ( (LIBXSMM_DATATYPE_F32 == l_ab && LIBXSMM_DATATYPE_F32 == l_c) ||
       (LIBXSMM_DATATYPE_F64 == l_ab && LIBXSMM_DATATYPE_F64 == l_c) ) {
    /* SGEMM / DGEMM with the XGEMM ABI, alpha = 1, beta = 0/1, op(A) and op(B) */
    if ( (l_flags & ~l_trans) != LIBXSMM_GEMM_FLAG_USE_XGEMM_ABI ) return 0;
    libxsmm_sme_type_init( t, (LIBXSMM_DATATYPE_F32 == l_ab) ? LIBXSMM_SME_KIND_F32 : LIBXSMM_SME_KIND_F64, 0, 0 );
    return 1;
  }
  if ( LIBXSMM_DATATYPE_I8 == l_ab && LIBXSMM_DATATYPE_I32 == l_c ) {
    /* int8 (signed or unsigned), C: int32. A in VNNI4 format (4 k per row packed), and either B as is
     * (k contiguous) or B^T in VNNI4 format; or A and B as is (A is packed into the VNNI4 format here) */
    const unsigned int l_vnnit_b = LIBXSMM_GEMM_FLAG_TRANS_B | LIBXSMM_GEMM_FLAG_VNNI_B;
    const unsigned int l_fb = l_flags & l_vnnit_b;
    if ( (l_flags & ~(l_vnnit_b | LIBXSMM_GEMM_FLAG_VNNI_A)) != LIBXSMM_GEMM_FLAG_USE_XGEMM_ABI ||
         (0 != l_fb && (l_vnnit_b != l_fb || 0 == (l_flags & LIBXSMM_GEMM_FLAG_VNNI_A))) ||
         0 != d->k % LIBXSMM_SME_I8_PACK ||
         LIBXSMM_SME_I8_PACK != libxsmm_cpuid_dot_pack_factor( LIBXSMM_DATATYPE_I8 ) ) {
      return 0;
    }
    libxsmm_sme_type_init( t, LIBXSMM_SME_KIND_I8, (unsigned int)LIBXSMM_GEMM_GETENUM_A_UNSIGNED( d->datatype ),
                              (unsigned int)LIBXSMM_GEMM_GETENUM_B_UNSIGNED( d->datatype ) );
    return 1;
  }
  return 0;
}

/* plans the problem, or its chunk s: TT as C^T = B A with background transposition of A if that applies; else
 * dump mode if it does not need more blocks than ZA mode (a block costs >= 4 cycles per k-step whatever its
 * tile count, updating C costs ZA mode ~60 cycles per block), else ZA mode, else dump mode anyway (e.g. the ZA
 * mode workspace does not fit); returns the mode, the plan is in x */
LIBXSMM_API_INLINE unsigned int libxsmm_sme_select( libxsmm_sme_ctx* x, const libxsmm_gemm_descriptor* d, const libxsmm_sme_sub* s,
                                                       libxsmm_sme_variant* var, unsigned int* nfr, unsigned int* rem ) {
  const unsigned int l_trans = LIBXSMM_GEMM_FLAG_TRANS_A | LIBXSMM_GEMM_FLAG_TRANS_B;
  unsigned int l_dump, l_tried = 0;
  if ( ((unsigned int)d->flags & l_trans) == l_trans ) {
    libxsmm_sme_set_sub( x, d, 1, s );
    if ( 0 != libxsmm_sme_plan( x ) && 0 != libxsmm_sme_alloc( x ) && 0 != libxsmm_sme_dump_layout( x, var, nfr, rem ) ) {
      return LIBXSMM_SME_MODE_DUMP;
    }
  }
  libxsmm_sme_set_sub( x, d, 0, s );
  l_dump = (unsigned int)libxsmm_sme_plan( x );
  if ( 0 != l_dump ) {
    const unsigned long long l_kcyc = (unsigned long long)LIBXSMM_SME_CYC_KSTEP * x->k;
    const unsigned long long l_nbg = (unsigned long long)libxsmm_sme_cdiv( x->m, x->t.blk ) * libxsmm_sme_cdiv( x->n, x->t.blk );
    libxsmm_sme_strip l_strips[LIBXSMM_SME_MAX_STRIPS];
    unsigned int l_nza;
    libxsmm_sme_plan_strips( &x->t, x->m, x->n, l_strips, &l_nza );
    if ( 0 == l_nza ) l_nza = LIBXSMM_SME_NONE;
    if ( l_nbg * (l_kcyc + LIBXSMM_SME_CYC_DUMP_BLK) + LIBXSMM_SME_CYC_DUMP < (unsigned long long)l_nza * (l_kcyc + LIBXSMM_SME_CYC_ZA_BLK) ) {
      l_tried = 1;
      if ( 0 != libxsmm_sme_alloc( x ) && 0 != libxsmm_sme_dump_layout( x, var, nfr, rem ) ) return LIBXSMM_SME_MODE_DUMP;
    }
  }
  libxsmm_sme_set_sub( x, d, 0, s );
  if ( 0 != libxsmm_sme_za_layout( x, nfr, rem ) ) return LIBXSMM_SME_MODE_ZA;
  if ( 0 != l_dump && 0 == l_tried ) {
    libxsmm_sme_plan( x );
    if ( 0 != libxsmm_sme_alloc( x ) && 0 != libxsmm_sme_dump_layout( x, var, nfr, rem ) ) return LIBXSMM_SME_MODE_DUMP;
  }
  return LIBXSMM_SME_MODE_NONE;
}

/* ------------------------------------------------------------------------------------ chunks */
/* If the workspace or the code of the problem does not fit, C += A B is computed in chunks: k-chunks (outer
 * loop; the first chunk with the given beta, the others with beta = 1), m- and n-chunks (independent). Per
 * dimension, chunks of the same size are looped (a part), the rest is a part of its own; every combination of
 * parts is a body, planned and generated as a problem of its own. The pointers to A, B, C of the chunk and the
 * loop counters live in the workspace, as the bodies use all registers. */
typedef struct libxsmm_sme_part {
  unsigned int size, count, beta0;    /* chunk size (k: k-steps), number of chunks, beta = 0 (k only) */
} libxsmm_sme_part;

typedef struct libxsmm_sme_chunks {
  libxsmm_sme_part p[3][LIBXSMM_SME_NPART];   /* parts of k (for the beta of the current batch), m, n */
  unsigned int np[3];
  unsigned int k, kc;                 /* k-steps of the problem, of a k-chunk */
  unsigned int br;                    /* stride batch-reduce: a loop over the batches around the chunks */
  unsigned int st;                    /* workspace offset of the chunk state */
} libxsmm_sme_chunks;

/* parts of dimension dim (0: k, 1: m, 2: n) of total elements in chunks of size; k: the first chunk takes the
 * rest and the given beta, the others are alike */
LIBXSMM_API_INLINE void libxsmm_sme_chunk_parts( libxsmm_sme_chunks* ch, unsigned int dim, unsigned int total, unsigned int size,
                                                    unsigned int beta0 ) {
  libxsmm_sme_part* p = ch->p[dim];
  ch->np[dim] = 0;
  if ( 0 == dim ) {
    const unsigned int l_n = libxsmm_sme_cdiv( total, size ), l_first = total - (l_n - 1) * size;
    if ( 1 == l_n ) {
      p[0].size = total; p[0].count = 1; p[0].beta0 = beta0; ch->np[0] = 1;
    } else if ( l_first == size && 0 == beta0 ) {
      p[0].size = size; p[0].count = l_n; p[0].beta0 = 0; ch->np[0] = 1;
    } else {
      p[0].size = l_first; p[0].count = 1; p[0].beta0 = beta0;
      p[1].size = size; p[1].count = l_n - 1; p[1].beta0 = 0; ch->np[0] = 2;
    }
  } else {
    if ( total >= size ) { p[ch->np[dim]].size = size; p[ch->np[dim]].count = total / size; p[ch->np[dim]].beta0 = 0; ++ch->np[dim]; }
    if ( 0 != total % size ) { p[ch->np[dim]].size = total % size; p[ch->np[dim]].count = 1; p[ch->np[dim]].beta0 = 0; ++ch->np[dim]; }
  }
}

LIBXSMM_API_INLINE unsigned int libxsmm_sme_chunk_split( const libxsmm_sme_chunks* ch, unsigned int dim ) {
  return (ch->np[dim] > 1 || ch->p[dim][0].count > 1) ? 1 : 0;
}

/* byte offsets in A, B, C of the descriptor: row i, column j, k-step kk */
LIBXSMM_API_INLINE long long libxsmm_sme_aoff( const libxsmm_sme_ctx* x, const libxsmm_gemm_descriptor* d, long long i, long long kk ) {
  const long long l_lda = d->lda, l_eb = x->t.eb;
  if ( 0 != (d->flags & LIBXSMM_GEMM_FLAG_TRANS_A) ) return (i * l_lda + kk) * l_eb;   /* op(A)[i, k] = A[k + i*lda] */
  if ( LIBXSMM_SME_KIND_I8 == x->t.kind && 0 == (d->flags & LIBXSMM_GEMM_FLAG_VNNI_A) ) {
    return i + kk * LIBXSMM_SME_I8_PACK * l_lda;                                     /* plain int8 A: 4 columns per k-step */
  }
  return (i + kk * l_lda) * l_eb;                                                       /* (VNNI4) A[i + k*lda] */
}

LIBXSMM_API_INLINE long long libxsmm_sme_boff( const libxsmm_sme_ctx* x, const libxsmm_gemm_descriptor* d, long long kk, long long j ) {
  const long long l_ldb = d->ldb, l_eb = x->t.eb;
  if ( 0 != (d->flags & LIBXSMM_GEMM_FLAG_TRANS_B) ) return (kk * l_ldb + j) * l_eb;   /* op(B)[k, j] = B[j + k*ldb] (int8: VNNI4) */
  return kk * l_eb + j * l_ldb * x->t.b_ld;                                             /* B[k + j*ldb] (int8: 4 k per k-step) */
}

LIBXSMM_API_INLINE long long libxsmm_sme_coff( const libxsmm_sme_ctx* x, const libxsmm_gemm_descriptor* d, long long i, long long j ) {
  return (i + j * (long long)d->ldc) * x->t.eb;
}

/* x10 = chunk state; slot: byte offset in the state */
LIBXSMM_API_INLINE void libxsmm_sme_st_base( libxsmm_sme_ctx* x, const libxsmm_sme_chunks* ch ) {
  libxsmm_sme_add_imm( x->code, LIBXSMM_SME_X_ST, LIBXSMM_SME_X_WS, ch->st );
}

LIBXSMM_API_INLINE void libxsmm_sme_st_move( libxsmm_sme_ctx* x, unsigned int store, unsigned int slot, unsigned int reg ) {
  libxsmm_aarch64_instruction_alu_move( x->code, (0 != store) ? LIBXSMM_AARCH64_INSTR_GP_STR_I_OFF : LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF,
                                        LIBXSMM_SME_X_ST, LIBXSMM_AARCH64_GP_REG_UNDEF, (int)slot, reg );
}

/* state slot += bytes */
LIBXSMM_API_INLINE void libxsmm_sme_st_add( libxsmm_sme_ctx* x, const libxsmm_sme_chunks* ch, unsigned int slot, long long bytes ) {
  if ( 0 == bytes ) return;
  libxsmm_sme_st_base( x, ch );
  libxsmm_sme_st_move( x, 0, slot, LIBXSMM_SME_X_T0 );
  libxsmm_sme_add_imm( x->code, LIBXSMM_SME_X_T0, LIBXSMM_SME_X_T0, bytes );
  libxsmm_sme_st_move( x, 1, slot, LIBXSMM_SME_X_T0 );
}

/* loop over the chunks of a part, the counter of dimension dim in the state */
LIBXSMM_API_INLINE void libxsmm_sme_chunk_loop( libxsmm_sme_ctx* x, const libxsmm_sme_chunks* ch, unsigned int dim, unsigned int count,
                                                   unsigned int begin ) {
  libxsmm_generated_code* c = x->code;
  const unsigned int l_slot = 24 + 8 * dim;
  libxsmm_sme_st_base( x, ch );
  if ( 0 != begin ) {
    libxsmm_aarch64_instruction_alu_set_imm64( c, LIBXSMM_SME_X_T0, count );
    libxsmm_sme_st_move( x, 1, l_slot, LIBXSMM_SME_X_T0 );
    libxsmm_aarch64_instruction_register_jump_back_label( c, &x->lt );
  } else {
    libxsmm_sme_st_move( x, 0, l_slot, LIBXSMM_SME_X_T0 );
    libxsmm_aarch64_instruction_alu_compute_imm12( c, LIBXSMM_AARCH64_INSTR_GP_SUB_I, LIBXSMM_SME_X_T0, LIBXSMM_SME_X_T0, 1, 0 );
    libxsmm_sme_st_move( x, 1, l_slot, LIBXSMM_SME_X_T0 );
    libxsmm_aarch64_instruction_cond_jump_back_to_label( c, LIBXSMM_AARCH64_INSTR_GP_CBNZ, LIBXSMM_SME_X_T0, &x->lt );
  }
}

/* one body: the chunk s at the pointers of the state (A at 0, B at 8, C at 16) */
LIBXSMM_API_INLINE void libxsmm_sme_chunk_body( libxsmm_sme_ctx* x, const libxsmm_gemm_descriptor* d, const libxsmm_sme_chunks* ch,
                                                   const libxsmm_sme_sub* s ) {
  libxsmm_generated_code* c = x->code;
  libxsmm_sme_variant l_var[LIBXSMM_SME_NPART];
  unsigned int l_nfr = 1, l_rem = 0;
  const unsigned int l_mode = libxsmm_sme_select( x, d, s, l_var, &l_nfr, &l_rem );
  if ( LIBXSMM_SME_MODE_NONE == l_mode ) {
    LIBXSMM_HANDLE_ERROR( c, LIBXSMM_ERR_GENERAL );
    return;
  }
  libxsmm_sme_st_base( x, ch );
  libxsmm_sme_st_move( x, 0, (0 != x->swap) ? 8 : 0, LIBXSMM_SME_X_A );   /* TT: A' = B, B' = A */
  libxsmm_sme_st_move( x, 0, (0 != x->swap) ? 0 : 8, LIBXSMM_SME_X_B );
  libxsmm_sme_st_move( x, 0, 16, LIBXSMM_SME_X_C );
  if ( LIBXSMM_SME_MODE_DUMP == l_mode ) libxsmm_sme_variant_use( x, &l_var[0] );
  /* what the prologue sets up for a single problem (the bodies may differ, e.g. in swap): leading dimensions,
   * k-stride of op(A), slice index registers, ZA = 0 */
  libxsmm_aarch64_instruction_alu_set_imm64( c, LIBXSMM_SME_X_LDB, (unsigned long long)x->t.eb * x->ldb );
  libxsmm_aarch64_instruction_alu_set_imm64( c, LIBXSMM_SME_X_LDC, (unsigned long long)x->t.eb * x->ldc );
  libxsmm_aarch64_instruction_alu_set_imm64( c, LIBXSMM_SME_X_KA, (unsigned long long)x->t.eb * ((0 != x->a_packed) ? x->mpad : x->lda) );
  libxsmm_sme_wset( &x->t, c );
  libxsmm_aarch64_instruction_sme_zero( c, LIBXSMM_SME_ZA_ALL );
  if ( LIBXSMM_SME_MODE_DUMP == l_mode ) {
    libxsmm_sme_dump_body( x, l_var, l_nfr, l_rem );
  } else {
    libxsmm_sme_za_body( x, l_nfr, l_rem );
  }
}

/* the chunks of a batch (of the problem without batch-reduce): loops k { m { n { body } } }, the first k-chunk
 * with beta0 */
LIBXSMM_API_INLINE void libxsmm_sme_chunk_sweep( libxsmm_sme_ctx* x, const libxsmm_gemm_descriptor* d, libxsmm_sme_chunks* ch,
                                                    unsigned int beta0 ) {
  const unsigned int l_m = (unsigned int)d->m, l_n = (unsigned int)d->n;
  libxsmm_sme_sub l_s;
  unsigned int l_ik, l_im, l_in;
  libxsmm_sme_chunk_parts( ch, 0, ch->k, ch->kc, beta0 );
  for ( l_ik = 0; l_ik < ch->np[0]; ++l_ik ) {
    const libxsmm_sme_part* l_pk = &ch->p[0][l_ik];
    if ( l_pk->count > 1 ) libxsmm_sme_chunk_loop( x, ch, 0, l_pk->count, 1 );
    for ( l_im = 0; l_im < ch->np[1]; ++l_im ) {
      const libxsmm_sme_part* l_pm = &ch->p[1][l_im];
      if ( l_pm->count > 1 ) libxsmm_sme_chunk_loop( x, ch, 1, l_pm->count, 1 );
      for ( l_in = 0; l_in < ch->np[2]; ++l_in ) {
        const libxsmm_sme_part* l_pn = &ch->p[2][l_in];
        if ( l_pn->count > 1 ) libxsmm_sme_chunk_loop( x, ch, 2, l_pn->count, 1 );
        l_s.m = l_pm->size; l_s.n = l_pn->size; l_s.k = l_pk->size; l_s.beta0 = l_pk->beta0;
        libxsmm_sme_chunk_body( x, d, ch, &l_s );
        if ( 0 != libxsmm_sme_chunk_split( ch, 2 ) ) {   /* next n-chunk */
          libxsmm_sme_st_add( x, ch, 8, libxsmm_sme_boff( x, d, 0, l_pn->size ) );
          libxsmm_sme_st_add( x, ch, 16, libxsmm_sme_coff( x, d, 0, l_pn->size ) );
        }
        if ( l_pn->count > 1 ) libxsmm_sme_chunk_loop( x, ch, 2, 0, 0 );
      }
      if ( 0 != libxsmm_sme_chunk_split( ch, 2 ) ) {     /* back to n = 0 */
        libxsmm_sme_st_add( x, ch, 8, -libxsmm_sme_boff( x, d, 0, l_n ) );
        libxsmm_sme_st_add( x, ch, 16, -libxsmm_sme_coff( x, d, 0, l_n ) );
      }
      if ( 0 != libxsmm_sme_chunk_split( ch, 1 ) ) {     /* next m-chunk */
        libxsmm_sme_st_add( x, ch, 0, libxsmm_sme_aoff( x, d, l_pm->size, 0 ) );
        libxsmm_sme_st_add( x, ch, 16, libxsmm_sme_coff( x, d, l_pm->size, 0 ) );
      }
      if ( l_pm->count > 1 ) libxsmm_sme_chunk_loop( x, ch, 1, 0, 0 );
    }
    if ( 0 != libxsmm_sme_chunk_split( ch, 1 ) ) {       /* back to m = 0 */
      libxsmm_sme_st_add( x, ch, 0, -libxsmm_sme_aoff( x, d, l_m, 0 ) );
      libxsmm_sme_st_add( x, ch, 16, -libxsmm_sme_coff( x, d, l_m, 0 ) );
    }
    if ( 0 != libxsmm_sme_chunk_split( ch, 0 ) ) {       /* next k-chunk */
      libxsmm_sme_st_add( x, ch, 0, libxsmm_sme_aoff( x, d, 0, l_pk->size ) );
      libxsmm_sme_st_add( x, ch, 8, libxsmm_sme_boff( x, d, l_pk->size, 0 ) );
    }
    if ( l_pk->count > 1 ) libxsmm_sme_chunk_loop( x, ch, 0, 0, 0 );
  }
  if ( 0 != ch->br && 0 != libxsmm_sme_chunk_split( ch, 0 ) ) {   /* back to k = 0 */
    libxsmm_sme_st_add( x, ch, 0, -libxsmm_sme_aoff( x, d, 0, ch->k ) );
    libxsmm_sme_st_add( x, ch, 8, -libxsmm_sme_boff( x, d, ch->k, 0 ) );
  }
}

/* loop over the batches (their number in the state at 48, the counter at 56); rest: all batches but the first,
 * jumps over the loop if there is none */
LIBXSMM_API_INLINE void libxsmm_sme_batch_loop( libxsmm_sme_ctx* x, const libxsmm_sme_chunks* ch, libxsmm_jump_label_tracker* jt,
                                                   unsigned int rest, unsigned int begin ) {
  libxsmm_generated_code* c = x->code;
  libxsmm_sme_st_base( x, ch );
  if ( 0 != begin ) {
    libxsmm_sme_st_move( x, 0, 48, LIBXSMM_SME_X_T0 );
    if ( 0 != rest ) {
      libxsmm_aarch64_instruction_alu_compute_imm12( c, LIBXSMM_AARCH64_INSTR_GP_SUB_I, LIBXSMM_SME_X_T0, LIBXSMM_SME_X_T0, 1, 0 );
      libxsmm_aarch64_instruction_cond_jump_to_label( c, LIBXSMM_AARCH64_INSTR_GP_CBZ, LIBXSMM_SME_X_T0, 0, jt );
    }
    libxsmm_sme_st_move( x, 1, 56, LIBXSMM_SME_X_T0 );
    libxsmm_aarch64_instruction_register_jump_back_label( c, &x->lt );
  } else {
    libxsmm_sme_st_move( x, 0, 56, LIBXSMM_SME_X_T0 );
    libxsmm_aarch64_instruction_alu_compute_imm12( c, LIBXSMM_AARCH64_INSTR_GP_SUB_I, LIBXSMM_SME_X_T0, LIBXSMM_SME_X_T0, 1, 0 );
    libxsmm_sme_st_move( x, 1, 56, LIBXSMM_SME_X_T0 );
    libxsmm_aarch64_instruction_cond_jump_back_to_label( c, LIBXSMM_AARCH64_INSTR_GP_CBNZ, LIBXSMM_SME_X_T0, &x->lt );
    if ( 0 != rest ) libxsmm_aarch64_instruction_register_jump_label( c, 0, jt );
  }
}

/* next batch: A and B by the strides of the descriptor */
LIBXSMM_API_INLINE void libxsmm_sme_batch_next( libxsmm_sme_ctx* x, const libxsmm_gemm_descriptor* d, const libxsmm_sme_chunks* ch ) {
  libxsmm_sme_st_add( x, ch, 0, (long long)d->c1 );
  libxsmm_sme_st_add( x, ch, 8, (long long)d->c2 );
}

/* the kernel in chunks: batch-reduce { k { m { n { body } } } } */
LIBXSMM_API_INLINE void libxsmm_sme_chunk_generate( libxsmm_sme_ctx* x, const libxsmm_gemm_descriptor* d, libxsmm_sme_chunks* ch ) {
  libxsmm_generated_code* c = x->code;
  const unsigned int l_beta0 = (0 != (d->flags & LIBXSMM_GEMM_FLAG_BETA_0)) ? 1 : 0;
  libxsmm_sme_variant l_var[LIBXSMM_SME_NPART];
  libxsmm_sme_sub l_s;
  libxsmm_jump_label_tracker* l_jt = NULL;
  unsigned int l_nfr = 1, l_rem = 0;
  libxsmm_reset_loop_label_tracker( &x->lt );
  if ( 0 != ch->br && 0 != l_beta0 ) {
    l_jt = (libxsmm_jump_label_tracker*)malloc( sizeof(libxsmm_jump_label_tracker) );
    if ( NULL == l_jt ) {
      LIBXSMM_HANDLE_ERROR( c, LIBXSMM_ERR_ALLOC );
      return;
    }
    libxsmm_reset_jump_label_tracker( l_jt );
  }
  /* prologue as for the first body, with the workspace of all bodies and the chunk state */
  libxsmm_sme_chunk_parts( ch, 0, ch->k, ch->kc, l_beta0 );
  l_s.m = ch->p[1][0].size; l_s.n = ch->p[2][0].size; l_s.k = ch->p[0][0].size; l_s.beta0 = ch->p[0][0].beta0;
  if ( LIBXSMM_SME_MODE_DUMP == libxsmm_sme_select( x, d, &l_s, l_var, &l_nfr, &l_rem ) ) libxsmm_sme_variant_use( x, &l_var[0] );
  x->ws_bytes = ch->st + LIBXSMM_SME_ST_BYTES;
  if ( 0 != ch->br ) {   /* number of batches: *op.tertiary (x0 = param struct; x3 is not used by the prologue) */
    libxsmm_aarch64_instruction_alu_move( c, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF, LIBXSMM_SME_X(0), LIBXSMM_AARCH64_GP_REG_UNDEF,
                                          (int)(offsetof( libxsmm_gemm_param, op ) + offsetof( libxsmm_matrix_op_arg, tertiary )), LIBXSMM_SME_X_LGRP );
    libxsmm_aarch64_instruction_alu_move( c, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF, LIBXSMM_SME_X_LGRP, LIBXSMM_AARCH64_GP_REG_UNDEF, 0, LIBXSMM_SME_X_LGRP );
  }
  libxsmm_sme_prologue( x );
  libxsmm_sme_st_base( x, ch );
  libxsmm_sme_st_move( x, 1, 0, (0 != x->swap) ? LIBXSMM_SME_X_B : LIBXSMM_SME_X_A );
  libxsmm_sme_st_move( x, 1, 8, (0 != x->swap) ? LIBXSMM_SME_X_A : LIBXSMM_SME_X_B );
  libxsmm_sme_st_move( x, 1, 16, LIBXSMM_SME_X_C );
  if ( 0 == ch->br ) {
    libxsmm_sme_chunk_sweep( x, d, ch, l_beta0 );
  } else {
    libxsmm_sme_st_move( x, 1, 48, LIBXSMM_SME_X_LGRP );
    if ( 0 != l_beta0 ) {   /* the first batch with beta = 0, then the others */
      libxsmm_sme_chunk_sweep( x, d, ch, 1 );
      libxsmm_sme_batch_next( x, d, ch );
    }
    libxsmm_sme_batch_loop( x, ch, l_jt, l_beta0, 1 );
    libxsmm_sme_chunk_sweep( x, d, ch, 0 );
    libxsmm_sme_batch_next( x, d, ch );
    libxsmm_sme_batch_loop( x, ch, l_jt, l_beta0, 0 );
  }
  libxsmm_sme_epilogue( x );
  free( l_jt );
}

/* chunk sizes for a dimension of total elements: total, then about total / q for q = 2, 3, 4, 5, 6, 8, 10, ...
 * (+25% per step), rounded up to a multiple of unit, down to lo (>= unit); returns the number of sizes */
LIBXSMM_API_INLINE unsigned int libxsmm_sme_chunk_sizes( unsigned int total, unsigned int unit, unsigned int lo, unsigned int* sizes,
                                                            unsigned int max ) {
  unsigned int l_n = 1, l_q;
  sizes[0] = total;
  if ( total <= lo ) return 1;
  for ( l_q = 2; l_n < max; l_q += LIBXSMM_MAX( 1, l_q / 4 ) ) {
    const unsigned int l_s = LIBXSMM_MAX( lo, libxsmm_sme_rup( libxsmm_sme_cdiv( total, l_q ), unit ) );
    if ( l_s < sizes[l_n - 1] ) sizes[l_n++] = l_s;
    if ( l_s <= lo ) break;
  }
  return l_n;
}

/* 1 if every body of the chunks has a plan; ws: the largest workspace of the bodies */
LIBXSMM_API_INLINE int libxsmm_sme_chunk_plans( libxsmm_sme_ctx* x, const libxsmm_gemm_descriptor* d, libxsmm_sme_chunks* ch,
                                                   unsigned int* ws ) {
  const unsigned int l_beta0 = (0 != (d->flags & LIBXSMM_GEMM_FLAG_BETA_0)) ? 1 : 0;
  libxsmm_sme_variant l_var[LIBXSMM_SME_NPART];
  libxsmm_sme_sub l_s;
  unsigned int l_nfr, l_rem, l_ib, l_ik, l_im, l_in;
  *ws = 0;
  for ( l_ib = 0; l_ib < ((0 != ch->br && 0 != l_beta0) ? 2 : 1); ++l_ib ) {   /* batch-reduce: the first batch, the others */
    libxsmm_sme_chunk_parts( ch, 0, ch->k, ch->kc, (0 == l_ib) ? l_beta0 : 0 );
    for ( l_ik = 0; l_ik < ch->np[0]; ++l_ik ) for ( l_im = 0; l_im < ch->np[1]; ++l_im ) for ( l_in = 0; l_in < ch->np[2]; ++l_in ) {
      l_s.m = ch->p[1][l_im].size; l_s.n = ch->p[2][l_in].size; l_s.k = ch->p[0][l_ik].size; l_s.beta0 = ch->p[0][l_ik].beta0;
      x->code->last_error = 0;
      x->opcode.last_error = 0;
      if ( LIBXSMM_SME_MODE_NONE == libxsmm_sme_select( x, d, &l_s, l_var, &l_nfr, &l_rem ) || 0 != x->code->last_error ) return 0;
      *ws = LIBXSMM_MAX( *ws, x->ws_bytes );
    }
  }
  return 1;
}

/* 1 if the code of the chunks fits: generated into a scratch buffer */
LIBXSMM_API_INLINE int libxsmm_sme_chunk_fits( libxsmm_sme_ctx* x, const libxsmm_gemm_descriptor* d, libxsmm_sme_chunks* ch ) {
  libxsmm_generated_code* l_code = x->code;
  libxsmm_generated_code l_try = *l_code;
  int l_fits;
  l_try.generated_code = malloc( l_code->buffer_size );
  if ( NULL == l_try.generated_code ) return 0;
  l_try.last_error = 0;
  x->code = &l_try;
  x->opcode.last_error = 0;
  libxsmm_sme_chunk_generate( x, d, ch );
  l_fits = (0 == l_try.last_error) ? 1 : 0;
  x->code = l_code;
  x->opcode.last_error = 0;
  free( l_try.generated_code );
  return l_fits;
}

/* chunking of a problem that does not fit: k-chunks of >= LIBXSMM_SME_MINK k-steps (multiples of VL) and
 * n-chunks (multiples of LIBXSMM_SME_TMAX vectors), then also m-chunks (multiples of 2VL); the first
 * candidate (largest k-chunks, then largest n-chunks) whose bodies have plans and whose code fits */
LIBXSMM_API_INLINE int libxsmm_sme_chunk_plan( libxsmm_sme_ctx* x, const libxsmm_gemm_descriptor* d, libxsmm_sme_chunks* ch ) {
  const libxsmm_sme_type* t = &x->t;
  const unsigned int l_beta0 = (0 != (d->flags & LIBXSMM_GEMM_FLAG_BETA_0)) ? 1 : 0;
  libxsmm_generated_code* l_code = x->code;
  libxsmm_generated_code l_dry = *l_code;   /* planning errors of a candidate are not errors of the kernel */
  unsigned int l_ks[32], l_ms[32], l_ns[32], l_nk, l_nm, l_nn, l_ik, l_im, l_in, l_pass, l_ws, l_k;
  int l_found = 0;
  libxsmm_sme_set_sub( x, d, 0, NULL );   /* scheduler arrays for all k */
  l_k = x->k;
  if ( 0 == libxsmm_sme_alloc( x ) ) return 0;
  ch->k = l_k;
  ch->br = (0 != (d->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE)) ? 1 : 0;
  l_nk = libxsmm_sme_chunk_sizes( l_k, t->vl, LIBXSMM_SME_MINK, l_ks, 32 );
  l_nm = libxsmm_sme_chunk_sizes( (unsigned int)d->m, t->blk, t->blk, l_ms, 32 );
  l_nn = libxsmm_sme_chunk_sizes( (unsigned int)d->n, LIBXSMM_SME_TMAX * t->vl, LIBXSMM_SME_TMAX * t->vl, l_ns, 32 );
  x->code = &l_dry;
  for ( l_pass = 0; l_pass < 2 && 0 == l_found; ++l_pass ) {   /* without, then with m-chunks */
    for ( l_ik = 0; l_ik < l_nk && 0 == l_found; ++l_ik ) {
      for ( l_in = 0; l_in < l_nn && 0 == l_found; ++l_in ) {
        for ( l_im = l_pass; l_im < ((0 == l_pass) ? 1 : l_nm) && 0 == l_found; ++l_im ) {
          if ( 0 == ch->br && 0 == l_ik && 0 == l_in && 0 == l_im ) continue;   /* the problem itself (did not fit) */
          ch->kc = l_ks[l_ik];
          libxsmm_sme_chunk_parts( ch, 0, l_k, l_ks[l_ik], l_beta0 );
          libxsmm_sme_chunk_parts( ch, 1, (unsigned int)d->m, l_ms[l_im], 0 );
          libxsmm_sme_chunk_parts( ch, 2, (unsigned int)d->n, l_ns[l_in], 0 );
          if ( 0 == libxsmm_sme_chunk_plans( x, d, ch, &l_ws ) ) continue;
          ch->st = libxsmm_sme_rup( l_ws, 16 );
          x->code = l_code;
          l_found = libxsmm_sme_chunk_fits( x, d, ch );
          x->code = &l_dry;
        }
      }
    }
  }
  x->code = l_code;
  x->opcode.last_error = 0;
  return l_found;
}

/* ------------------------------------------------------------------------------------ batch-reduce in ZA mode */
/* Stride batch-reduce whose batches are planned in ZA mode (smaller k): every block loops over the batches with C
 * in ZA (libxsmm_sme_block_za_br). What is packed (a transposed op(A), a plain int8 A, a not transposed op(B))
 * is packed for a group of batches, as many as fit into the workspace (a slot per batch): op(A) up front, op(B)
 * per panel of 2VL columns before its blocks; C is updated once per group. Workspace:
 * A and B of the group at 0 and 8, batches left at 16, batches of the group at 24, panels left at 32, B of the
 * panel at 40, the slots from LIBXSMM_SME_ST_BYTES on. */
typedef struct libxsmm_sme_brza {
  unsigned int slot, boff;            /* bytes of a slot, offset of op(B) in it */
  unsigned int group;                 /* batches per group; 0: nothing to pack, all batches are one group */
} libxsmm_sme_brza;

/* 1 if a batch is planned in ZA mode as a single row group and a slot fits; the plan is in x. Against dump mode
 * (a batch loop around the chunks), the estimate of ZA mode leaves out the C update per block, as C stays in ZA
 * over the batches, while dump mode updates C per batch */
LIBXSMM_API_INLINE int libxsmm_sme_brza_plan( libxsmm_sme_ctx* x, const libxsmm_gemm_descriptor* d, libxsmm_sme_brza* p ) {
  unsigned int l_nfr = 1, l_rem = 0;
  libxsmm_sme_set_sub( x, d, 0, NULL );
  if ( 0 != libxsmm_sme_plan( x ) ) {
    const unsigned long long l_kcyc = (unsigned long long)LIBXSMM_SME_CYC_KSTEP * x->k;
    const unsigned long long l_nbg = (unsigned long long)libxsmm_sme_cdiv( x->m, x->t.blk ) * libxsmm_sme_cdiv( x->n, x->t.blk );
    libxsmm_sme_strip l_strips[LIBXSMM_SME_MAX_STRIPS];
    unsigned int l_nza;
    libxsmm_sme_plan_strips( &x->t, x->m, x->n, l_strips, &l_nza );
    if ( 0 == l_nza || l_nbg * (l_kcyc + LIBXSMM_SME_CYC_DUMP_BLK) + LIBXSMM_SME_CYC_DUMP < (unsigned long long)l_nza * l_kcyc ) return 0;
  }
  libxsmm_sme_set_sub( x, d, 0, NULL );
  if ( 0 == libxsmm_sme_za_layout( x, &l_nfr, &l_rem ) || 1 != l_nfr || 0 != l_rem ) return 0;
  /* a packed op(B) per panel of 2VL columns: more batches per group, i.e., fewer C updates (M4, fp32, 16 batches:
   * 64^3 1597 GFLOPS against 1514 with panels of 4VL, 512x512x64 1899 against 1796 with panels of VL) */
  if ( 0 != x->b_packed ) x->npad = x->t.blk;
  p->boff = libxsmm_sme_rup( x->pa_bytes, LIBXSMM_SME_VBYTES );
  p->slot = p->boff + ((0 != x->b_packed) ? x->kpad * x->npad * x->t.eb : 0);
  if ( 0 == p->slot ) {
    p->group = 0;
    return 1;
  }
  p->group = (LIBXSMM_SME_MAX_WS - LIBXSMM_SME_ST_BYTES) / p->slot;
  return (0 != p->group) ? 1 : 0;
}

/* one group of batches (batches left at 16: the group takes up to p->group of them): packed into the slots, then
 * all blocks, then A, B to the next group */
LIBXSMM_API_INLINE void libxsmm_sme_brza_group( libxsmm_sme_ctx* x, const libxsmm_gemm_descriptor* d, libxsmm_sme_brza* p,
                                                   unsigned int beta0 ) {
  libxsmm_generated_code* c = x->code;
  const libxsmm_sme_type* t = &x->t;
  libxsmm_sme_brza_plan( x, d, p );
  x->beta0 = beta0;
  x->br = 1;
  x->br_ja = ((0 != x->a_packed) ? (long long)p->slot : (long long)d->c1) - (long long)x->k * t->eb * ((0 != x->a_packed) ? x->mpad : x->lda);
  x->br_jb = ((0 != x->b_packed) ? (long long)p->slot : (long long)d->c2) - (long long)x->k * t->eb * ((0 != x->b_packed) ? x->npad : x->ldb);
  /* batches of the group: min(left, group) = group + (d & (d >> 63)), d = left - group */
  libxsmm_aarch64_instruction_alu_move( c, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF, LIBXSMM_SME_X_WS, LIBXSMM_AARCH64_GP_REG_UNDEF, 16, LIBXSMM_SME_X_T0 );
  if ( 0 != p->group ) {
    libxsmm_aarch64_instruction_alu_set_imm64( c, LIBXSMM_SME_X_T1, p->group );
    libxsmm_sme_alu_reg( c, LIBXSMM_AARCH64_INSTR_GP_SUB_SR, LIBXSMM_SME_X_T0, LIBXSMM_SME_X_T0, LIBXSMM_SME_X_T1, 0 );
    libxsmm_aarch64_instruction_alu_set_imm64( c, LIBXSMM_SME_X_LGRP, 63 );
    libxsmm_sme_alu_reg( c, LIBXSMM_AARCH64_INSTR_GP_ASR_SR, LIBXSMM_SME_X_LGRP, LIBXSMM_SME_X_T0, LIBXSMM_SME_X_LGRP, 0 );
    libxsmm_sme_alu_reg( c, LIBXSMM_AARCH64_INSTR_GP_AND_SR, LIBXSMM_SME_X_T0, LIBXSMM_SME_X_T0, LIBXSMM_SME_X_LGRP, 0 );
    libxsmm_sme_alu_reg( c, LIBXSMM_AARCH64_INSTR_GP_ADD_SR, LIBXSMM_SME_X_T0, LIBXSMM_SME_X_T0, LIBXSMM_SME_X_T1, 0 );
  }
  libxsmm_aarch64_instruction_alu_move( c, LIBXSMM_AARCH64_INSTR_GP_STR_I_OFF, LIBXSMM_SME_X_WS, LIBXSMM_AARCH64_GP_REG_UNDEF, 24, LIBXSMM_SME_X_T0 );
  x->a_stride_reg = LIBXSMM_SME_X_KA;
  if ( 0 != x->a_packed ) {   /* op(A) of the batches into the slots (x0 = A of the batch, x28 = slot) */
    libxsmm_aarch64_instruction_alu_move( c, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF, LIBXSMM_SME_X_WS, LIBXSMM_AARCH64_GP_REG_UNDEF, 0, LIBXSMM_SME_X_A );
    libxsmm_sme_add_imm( c, LIBXSMM_SME_X_PBUF, LIBXSMM_SME_X_WS, LIBXSMM_SME_ST_BYTES );
    libxsmm_sme_mov( c, LIBXSMM_SME_X_LBR, LIBXSMM_SME_X_T0 );
    libxsmm_aarch64_instruction_register_jump_back_label( c, &x->lt );
    if ( 0 != x->a_plain ) {
      libxsmm_sme_pack_vnni( x, LIBXSMM_SME_X_A, x->m, LIBXSMM_SME_X_PBUF, x->mpad * t->eb );
    } else {
      libxsmm_sme_pack( x, LIBXSMM_SME_X_A, (long long)t->eb * x->lda, x->k, x->m, LIBXSMM_SME_X_PBUF, x->mpad * t->eb );
    }
    libxsmm_sme_add_imm( c, LIBXSMM_SME_X_A, LIBXSMM_SME_X_A, (long long)d->c1 );
    libxsmm_sme_add_imm( c, LIBXSMM_SME_X_PBUF, LIBXSMM_SME_X_PBUF, p->slot );
    libxsmm_generator_loop_footer_aarch64( c, &x->lt, LIBXSMM_SME_X_LBR, 1 );
  }
  if ( 0 == x->b_packed ) {   /* all blocks; op(A) / op(B) of the first batch of the group (op(A) from slot 0 if packed) */
    if ( 0 != x->a_packed ) {
      libxsmm_sme_add_imm( c, LIBXSMM_SME_X_A, LIBXSMM_SME_X_WS, LIBXSMM_SME_ST_BYTES );
    } else {
      libxsmm_aarch64_instruction_alu_move( c, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF, LIBXSMM_SME_X_WS, LIBXSMM_AARCH64_GP_REG_UNDEF, 0, LIBXSMM_SME_X_A );
    }
    libxsmm_aarch64_instruction_alu_move( c, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF, LIBXSMM_SME_X_WS, LIBXSMM_AARCH64_GP_REG_UNDEF, 8, LIBXSMM_SME_X_B );
    x->b_stride_reg = LIBXSMM_SME_X_LDB;
    libxsmm_sme_za_all( x, LIBXSMM_SME_X_A, LIBXSMM_SME_X_B, 0 );
  } else {   /* per panel of op(B): the panel of the batches into the slots, then the blocks of the panel */
    const unsigned int l_n = x->n, l_pw = x->npad;
    unsigned int l_run;
    libxsmm_aarch64_instruction_alu_move( c, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF, LIBXSMM_SME_X_WS, LIBXSMM_AARCH64_GP_REG_UNDEF, 8, LIBXSMM_SME_X_T0 );
    libxsmm_aarch64_instruction_alu_move( c, LIBXSMM_AARCH64_INSTR_GP_STR_I_OFF, LIBXSMM_SME_X_WS, LIBXSMM_AARCH64_GP_REG_UNDEF, 40, LIBXSMM_SME_X_T0 );
    for ( l_run = 0; l_run < LIBXSMM_SME_NPART; ++l_run ) {   /* full panels, the edge panel */
      const unsigned int l_cols = (0 == l_run) ? l_pw : l_n % l_pw;
      const unsigned int l_cnt = (0 == l_run) ? l_n / l_pw : ((0 != l_n % l_pw) ? 1 : 0);
      if ( 0 == l_cnt ) continue;
      if ( l_cnt > 1 ) {
        libxsmm_aarch64_instruction_alu_set_imm64( c, LIBXSMM_SME_X_T0, l_cnt );
        libxsmm_aarch64_instruction_alu_move( c, LIBXSMM_AARCH64_INSTR_GP_STR_I_OFF, LIBXSMM_SME_X_WS, LIBXSMM_AARCH64_GP_REG_UNDEF, 32, LIBXSMM_SME_X_T0 );
        libxsmm_aarch64_instruction_register_jump_back_label( c, &x->lt );
      }
      /* the panel of op(B) of the batches (x1 = B of the batch, x28 = slot) */
      libxsmm_aarch64_instruction_alu_move( c, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF, LIBXSMM_SME_X_WS, LIBXSMM_AARCH64_GP_REG_UNDEF, 40, LIBXSMM_SME_X_B );
      libxsmm_sme_add_imm( c, LIBXSMM_SME_X_PBUF, LIBXSMM_SME_X_WS, LIBXSMM_SME_ST_BYTES + p->boff );
      libxsmm_aarch64_instruction_alu_move( c, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF, LIBXSMM_SME_X_WS, LIBXSMM_AARCH64_GP_REG_UNDEF, 24, LIBXSMM_SME_X_LBR );
      libxsmm_aarch64_instruction_register_jump_back_label( c, &x->lt );
      libxsmm_sme_pack( x, LIBXSMM_SME_X_B, libxsmm_sme_bcol( x ), x->k, l_cols, LIBXSMM_SME_X_PBUF, l_pw * t->eb );
      libxsmm_sme_add_imm( c, LIBXSMM_SME_X_B, LIBXSMM_SME_X_B, (long long)d->c2 );
      libxsmm_sme_add_imm( c, LIBXSMM_SME_X_PBUF, LIBXSMM_SME_X_PBUF, p->slot );
      libxsmm_generator_loop_footer_aarch64( c, &x->lt, LIBXSMM_SME_X_LBR, 1 );
      /* the blocks of the panel */
      if ( 0 != x->a_packed ) {
        libxsmm_sme_add_imm( c, LIBXSMM_SME_X_A, LIBXSMM_SME_X_WS, LIBXSMM_SME_ST_BYTES );
      } else {
        libxsmm_aarch64_instruction_alu_move( c, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF, LIBXSMM_SME_X_WS, LIBXSMM_AARCH64_GP_REG_UNDEF, 0, LIBXSMM_SME_X_A );
      }
      libxsmm_sme_add_imm( c, LIBXSMM_SME_X_B, LIBXSMM_SME_X_WS, LIBXSMM_SME_ST_BYTES + p->boff );
      libxsmm_sme_packed_b_stride( x, LIBXSMM_SME_X_BSTR_ZA );
      x->n = l_cols;
      libxsmm_sme_za_all( x, LIBXSMM_SME_X_A, LIBXSMM_SME_X_B, 0 );
      x->n = l_n;
      /* next panel: C, B of the panel */
      libxsmm_sme_add_imm( c, LIBXSMM_SME_X_C, LIBXSMM_SME_X_C, (long long)t->eb * l_cols * x->ldc );
      libxsmm_aarch64_instruction_alu_move( c, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF, LIBXSMM_SME_X_WS, LIBXSMM_AARCH64_GP_REG_UNDEF, 40, LIBXSMM_SME_X_T0 );
      libxsmm_sme_add_imm( c, LIBXSMM_SME_X_T0, LIBXSMM_SME_X_T0, libxsmm_sme_bcol( x ) * l_cols );
      libxsmm_aarch64_instruction_alu_move( c, LIBXSMM_AARCH64_INSTR_GP_STR_I_OFF, LIBXSMM_SME_X_WS, LIBXSMM_AARCH64_GP_REG_UNDEF, 40, LIBXSMM_SME_X_T0 );
      if ( l_cnt > 1 ) {
        libxsmm_aarch64_instruction_alu_move( c, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF, LIBXSMM_SME_X_WS, LIBXSMM_AARCH64_GP_REG_UNDEF, 32, LIBXSMM_SME_X_T0 );
        libxsmm_aarch64_instruction_alu_compute_imm12( c, LIBXSMM_AARCH64_INSTR_GP_SUB_I, LIBXSMM_SME_X_T0, LIBXSMM_SME_X_T0, 1, 0 );
        libxsmm_aarch64_instruction_alu_move( c, LIBXSMM_AARCH64_INSTR_GP_STR_I_OFF, LIBXSMM_SME_X_WS, LIBXSMM_AARCH64_GP_REG_UNDEF, 32, LIBXSMM_SME_X_T0 );
        libxsmm_aarch64_instruction_cond_jump_back_to_label( c, LIBXSMM_AARCH64_INSTR_GP_CBNZ, LIBXSMM_SME_X_T0, &x->lt );
      }
    }
    libxsmm_sme_add_imm( c, LIBXSMM_SME_X_C, LIBXSMM_SME_X_C, -(long long)t->eb * l_n * x->ldc );   /* back to the first panel */
  }
  /* batches left -= batches of the group, A and B of the next group */
  libxsmm_aarch64_instruction_alu_move( c, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF, LIBXSMM_SME_X_WS, LIBXSMM_AARCH64_GP_REG_UNDEF, 24, LIBXSMM_SME_X_T0 );
  libxsmm_aarch64_instruction_alu_move( c, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF, LIBXSMM_SME_X_WS, LIBXSMM_AARCH64_GP_REG_UNDEF, 16, LIBXSMM_SME_X_T1 );
  libxsmm_sme_alu_reg( c, LIBXSMM_AARCH64_INSTR_GP_SUB_SR, LIBXSMM_SME_X_T1, LIBXSMM_SME_X_T1, LIBXSMM_SME_X_T0, 0 );
  libxsmm_aarch64_instruction_alu_move( c, LIBXSMM_AARCH64_INSTR_GP_STR_I_OFF, LIBXSMM_SME_X_WS, LIBXSMM_AARCH64_GP_REG_UNDEF, 16, LIBXSMM_SME_X_T1 );
  {
    const long long l_stride[2] = { (long long)d->c1, (long long)d->c2 };
    unsigned int l_i;
    for ( l_i = 0; l_i < 2; ++l_i ) {
      libxsmm_aarch64_instruction_alu_move( c, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF, LIBXSMM_SME_X_WS, LIBXSMM_AARCH64_GP_REG_UNDEF, (int)(8 * l_i),
                                            LIBXSMM_SME_X_LGRP );
      libxsmm_aarch64_instruction_alu_set_imm64( c, LIBXSMM_SME_X_T1, (unsigned long long)l_stride[l_i] );
      libxsmm_aarch64_instruction_alu_compute_madd( c, LIBXSMM_AARCH64_INSTR_GP_MADD, LIBXSMM_SME_X_T0, LIBXSMM_SME_X_T1,
                                                    LIBXSMM_SME_X_LGRP, LIBXSMM_SME_X_LGRP );
      libxsmm_aarch64_instruction_alu_move( c, LIBXSMM_AARCH64_INSTR_GP_STR_I_OFF, LIBXSMM_SME_X_WS, LIBXSMM_AARCH64_GP_REG_UNDEF, (int)(8 * l_i),
                                            LIBXSMM_SME_X_LGRP );
    }
  }
}

/* the kernel: groups of batches; with beta = 0 the first group of its own */
LIBXSMM_API_INLINE void libxsmm_sme_brza_generate( libxsmm_sme_ctx* x, const libxsmm_gemm_descriptor* d, libxsmm_sme_brza* p ) {
  libxsmm_generated_code* c = x->code;
  const unsigned int l_beta0 = (0 != (d->flags & LIBXSMM_GEMM_FLAG_BETA_0)) ? 1 : 0;
  libxsmm_jump_label_tracker* l_jt = NULL;
  libxsmm_reset_loop_label_tracker( &x->lt );
  if ( 0 != p->group && 0 != l_beta0 ) {
    l_jt = (libxsmm_jump_label_tracker*)malloc( sizeof(libxsmm_jump_label_tracker) );
    if ( NULL == l_jt ) {
      LIBXSMM_HANDLE_ERROR( c, LIBXSMM_ERR_ALLOC );
      return;
    }
    libxsmm_reset_jump_label_tracker( l_jt );
  }
  libxsmm_sme_brza_plan( x, d, p );
  x->ws_bytes = LIBXSMM_SME_ST_BYTES + p->group * p->slot;
  /* number of batches: *op.tertiary (x0 = param struct; x3 is not used by the prologue) */
  libxsmm_aarch64_instruction_alu_move( c, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF, LIBXSMM_SME_X(0), LIBXSMM_AARCH64_GP_REG_UNDEF,
                                        (int)(offsetof( libxsmm_gemm_param, op ) + offsetof( libxsmm_matrix_op_arg, tertiary )), LIBXSMM_SME_X_LGRP );
  libxsmm_aarch64_instruction_alu_move( c, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF, LIBXSMM_SME_X_LGRP, LIBXSMM_AARCH64_GP_REG_UNDEF, 0, LIBXSMM_SME_X_LGRP );
  libxsmm_sme_prologue( x );
  /* w8 = 0, w9 = 8: vector select of the vgx4 groups of ZA */
  libxsmm_aarch64_instruction_alu_move_imm16( c, LIBXSMM_AARCH64_INSTR_GP_MOVZ, LIBXSMM_SME_W_VG0, 0, 0 );
  libxsmm_aarch64_instruction_alu_move_imm16( c, LIBXSMM_AARCH64_INSTR_GP_MOVZ, LIBXSMM_SME_W_VG1, 0, 8 );
  libxsmm_aarch64_instruction_alu_move( c, LIBXSMM_AARCH64_INSTR_GP_STR_I_OFF, LIBXSMM_SME_X_WS, LIBXSMM_AARCH64_GP_REG_UNDEF, 0, LIBXSMM_SME_X_A );
  libxsmm_aarch64_instruction_alu_move( c, LIBXSMM_AARCH64_INSTR_GP_STR_I_OFF, LIBXSMM_SME_X_WS, LIBXSMM_AARCH64_GP_REG_UNDEF, 8, LIBXSMM_SME_X_B );
  libxsmm_aarch64_instruction_alu_move( c, LIBXSMM_AARCH64_INSTR_GP_STR_I_OFF, LIBXSMM_SME_X_WS, LIBXSMM_AARCH64_GP_REG_UNDEF, 16, LIBXSMM_SME_X_LGRP );
  if ( 0 == p->group ) {          /* all batches one group */
    libxsmm_sme_brza_group( x, d, p, l_beta0 );
  } else {
    if ( 0 != l_beta0 ) {         /* the first group with beta = 0, the loop over the others only if there are any */
      libxsmm_sme_brza_group( x, d, p, 1 );
      libxsmm_aarch64_instruction_alu_move( c, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF, LIBXSMM_SME_X_WS, LIBXSMM_AARCH64_GP_REG_UNDEF, 16, LIBXSMM_SME_X_T0 );
      libxsmm_aarch64_instruction_cond_jump_to_label( c, LIBXSMM_AARCH64_INSTR_GP_CBZ, LIBXSMM_SME_X_T0, 0, l_jt );
    }
    libxsmm_aarch64_instruction_register_jump_back_label( c, &x->lt );
    libxsmm_sme_brza_group( x, d, p, 0 );
    libxsmm_aarch64_instruction_alu_move( c, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF, LIBXSMM_SME_X_WS, LIBXSMM_AARCH64_GP_REG_UNDEF, 16, LIBXSMM_SME_X_T0 );
    libxsmm_aarch64_instruction_cond_jump_back_to_label( c, LIBXSMM_AARCH64_INSTR_GP_CBNZ, LIBXSMM_SME_X_T0, &x->lt );
    if ( 0 != l_beta0 ) libxsmm_aarch64_instruction_register_jump_label( c, 0, l_jt );
  }
  libxsmm_sme_epilogue( x );
  x->br = 0;
  free( l_jt );
}

/* 1 if batch-reduce in ZA mode applies and its code fits (generated into a scratch buffer) */
LIBXSMM_API_INLINE int libxsmm_sme_brza_fits( libxsmm_sme_ctx* x, const libxsmm_gemm_descriptor* d, libxsmm_sme_brza* p ) {
  libxsmm_generated_code* l_code = x->code;
  libxsmm_generated_code l_try = *l_code;
  int l_fits = 0;
  l_try.generated_code = malloc( l_code->buffer_size );
  if ( NULL == l_try.generated_code ) return 0;
  l_try.last_error = 0;
  x->code = &l_try;
  x->opcode.last_error = 0;
  if ( 0 != libxsmm_sme_brza_plan( x, d, p ) && 0 == l_try.last_error ) {
    libxsmm_sme_brza_generate( x, d, p );
    l_fits = (0 == l_try.last_error) ? 1 : 0;
  }
  x->code = l_code;
  x->opcode.last_error = 0;
  free( l_try.generated_code );
  return l_fits;
}

LIBXSMM_API_INTERN
int libxsmm_generator_gemm_aarch64_kernel_sme( libxsmm_generated_code*        io_generated_code,
                                                  const libxsmm_gemm_descriptor* i_xgemm_desc ) {
  libxsmm_sme_ctx* x;
  libxsmm_sme_variant l_var[LIBXSMM_SME_NPART];   /* full row groups, the rest */
  libxsmm_sme_chunks l_ch;
  libxsmm_sme_brza l_brza;
  unsigned int l_nfr = 1, l_rem = 0, l_mode;
  int l_result = 1;

  if ( io_generated_code->arch != LIBXSMM_AARCH64_APPL_M4 || io_generated_code->code_type <= 1 ) return 0;
  x = (libxsmm_sme_ctx*)calloc( 1, sizeof(libxsmm_sme_ctx) );
  if ( NULL == x ) return 0;
  if ( 0 == libxsmm_sme_supported( i_xgemm_desc, &x->t ) ) {
    free( x );
    return 0;
  }
  x->code = io_generated_code;

  /* stride batch-reduce: always in chunks (a loop over the batches around them) */
  l_mode = (0 == (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE))
         ? libxsmm_sme_select( x, i_xgemm_desc, NULL, l_var, &l_nfr, &l_rem ) : LIBXSMM_SME_MODE_NONE;
  if ( LIBXSMM_SME_MODE_DUMP == l_mode ) {
    libxsmm_sme_dump_generate( x, l_var, l_nfr, l_rem );
  } else if ( LIBXSMM_SME_MODE_ZA == l_mode ) {
    libxsmm_sme_za_generate( x, l_nfr, l_rem );
  } else if ( 0 != io_generated_code->last_error ) {
    l_result = 0;
  } else if ( 0 != (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) && 0 != libxsmm_sme_brza_fits( x, i_xgemm_desc, &l_brza ) ) {
    libxsmm_sme_brza_generate( x, i_xgemm_desc, &l_brza );   /* batches in ZA mode, C in ZA over the batches */
  } else if ( 0 != libxsmm_sme_chunk_plan( x, i_xgemm_desc, &l_ch ) ) {
    libxsmm_sme_chunk_generate( x, i_xgemm_desc, &l_ch );   /* also batch-reduce with larger k: a batch loop around the chunks */
  } else {
    l_result = 0;
  }

  free( x->ops );
  free( x->words );
  free( x->deps );
  free( x->used_n );
  free( x->used_v );
  free( x );
  return l_result;   /* 1: code was emitted (errors are reported in io_generated_code) */
}
