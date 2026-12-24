/******************************************************************************
* Copyright (c) Intel Corporation - All rights reserved.                      *
* This file is part of the LIBXSMM library.                                   *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/libxsmm/libxsmm/                    *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
/* Alexander Heinecke (Intel Corp.)
******************************************************************************/
#ifndef GENERATOR_GEMM_X86_REGBLOCK_H
#define GENERATOR_GEMM_X86_REGBLOCK_H

#include "generator_common.h"
#include "generator_gemm_common.h"

#define LIBXSMM_X86_RB_MAX_PASSES 4
#define LIBXSMM_X86_RB_MAX_MSEGS 4

/* register layouts (micro_kernel_config.rb_layout) */
#define LIBXSMM_X86_RB_LAYOUT_LEGACY 0  /* historic layout of the microkernel */
#define LIBXSMM_X86_RB_LAYOUT_AREG   1  /* all A vectors in registers, one B broadcast register reused per column */
#define LIBXSMM_X86_RB_LAYOUT_ACCK   2  /* AVX-512 single vector: extra accumulator sets live across the whole K loop */

/* ISA classes of the cost model */
#define LIBXSMM_X86_RB_ISA_AVX2   0
#define LIBXSMM_X86_RB_ISA_VL512  1
#define LIBXSMM_X86_RB_ISA_VL256  2
#define LIBXSMM_X86_RB_ISA_SSE    3
#define LIBXSMM_X86_RB_ISA_AVX    4

/* core types the code of one arch may run on (hybrid parts: P and E core) */
#define LIBXSMM_X86_RB_MAX_UARCH 2

/* microkernel families (libxsmm_x86_rb_kcaps.kind) */
#define LIBXSMM_X86_RB_KIND_GREEDY 0  /* not planned: greedy M blocking, N from the register formula (also AMX/ACE tile kernels) */
#define LIBXSMM_X86_RB_KIND_FP     1  /* F32/F64 FMA kernels (layouts AREG/ACCK, fitted cost model) */
#define LIBXSMM_X86_RB_KIND_LP     2  /* other SIMD kernels: N limited by the microkernel's register formula */

/* rows [m_off, m_off+m_range) are processed by a runtime loop with blocks of m_block rows */
typedef struct libxsmm_x86_rb_mseg {
  unsigned int m_off;
  unsigned int m_range;
  unsigned int m_block;
  unsigned int use_mask;
  unsigned int layout;
  unsigned int c_prefetch; /* C prefetch at tile start: 1 = this tile, 2 = next M tile */
} libxsmm_x86_rb_mseg;

/* columns [n_off, n_off+n_range) are processed by a runtime loop with blocks of n_block columns;
   inside each N block the M segments are emitted in order */
typedef struct libxsmm_x86_rb_npass {
  unsigned int n_off;
  unsigned int n_range;
  unsigned int n_block;
  unsigned int n_mseg;
  libxsmm_x86_rb_mseg mseg[LIBXSMM_X86_RB_MAX_MSEGS];
} libxsmm_x86_rb_npass;

typedef struct libxsmm_x86_rb_plan {
  unsigned int n_pass;
  libxsmm_x86_rb_npass pass[LIBXSMM_X86_RB_MAX_PASSES];
} libxsmm_x86_rb_plan;

/* ISA and throughput/latency parameters of a core, in cycles and instructions per cycle (vector width of the ISA) */
typedef struct libxsmm_x86_rb_uarch {
  unsigned int isa;
  unsigned int max_vecs;    /* largest M block in vectors */
  unsigned int max_layout;  /* layouts 0..max_layout are available */
  unsigned int areg_max_vecs; /* largest M block in vectors for the AREG layout */
  double fma_ipc;     /* FMAs per cycle */
  double fma_lat;     /* FMA latency */
  double ld_ipc;      /* loads per cycle */
  double width;       /* allocated uops per cycle */
  double c_per_acc;   /* cycles per accumulator for loading/storing C */
  double tile_const;  /* fixed cycles per tile (loop, pointer updates) */
  double mask_uops;   /* extra uops per masked A load */
  double areg_k;      /* extra cycles per K step of the AREG layout */
  double strm_k;      /* extra cycles per K step of the legacy layout with streamed A (AVX2, 4 vectors) */
  double areg_f;      /* factor on the K-step time of AREG tiles with at least 2 vectors */
  double fp_uops;     /* uops per accumulator update: 1 (FMA) or 2 (mul + add) */
  double b_shuf;      /* shuffles per B column and K step (SSE F32 broadcast), one shuffle per cycle */
  unsigned int acck;  /* single-vector tiles get the ACCK accumulator sets also in a K loop (K > 23) */
  double a_l2;        /* cycles per cache line of A streamed from L2 */
  double br_const;    /* cycles per batch and tile of a batch-reduce (pointer reloads, loop) */
  const struct libxsmm_x86_rb_kcaps* kcaps; /* microkernel of the GEMM (LP kind: register formula and cost per step) */
} libxsmm_x86_rb_uarch;

/* one M strip of a planner candidate: rows [m_off, m_off+m_range) in blocks of m_block rows, N blocked with at most n_cap columns */
typedef struct libxsmm_x86_rb_strip {
  unsigned int m_off;
  unsigned int m_range;
  unsigned int m_block;
  unsigned int n_cap;
  unsigned int layout;
} libxsmm_x86_rb_strip;

/* register formula of a microkernel: blocks of m vectors and n columns fit if r_mn*m*n + r_m*m + r_n*n + r_c <= r_total */
typedef struct libxsmm_x86_rb_regs {
  unsigned int r_mn, r_m, r_n, r_c, r_total;
} libxsmm_x86_rb_regs;

/* register blocking capabilities of the SIMD microkernel of a GEMM */
typedef struct libxsmm_x86_rb_kcaps {
  unsigned int m_max;       /* greedy M blocking: largest block in rows (0: unsupported) */
  unsigned int m_nomask;    /* greedy M blocking: blocks of a multiple of these rows need no mask */
  unsigned int n_cap;       /* greedy N blocking: largest block */
  unsigned int n_fit;       /* greedy N blocking: n_cap is reduced by reg_greedy for the first M block */
  libxsmm_x86_rb_regs reg_greedy;
  unsigned int kind;        /* LIBXSMM_X86_RB_KIND_* */
  /* LP kind: planner limits and cost per microkernel step (one VNNI pack of K) */
  libxsmm_x86_rb_regs reg_plan;
  unsigned int max_vecs;    /* largest M block in vectors */
  unsigned int n_hard;      /* largest N block */
  unsigned int n_avx2;      /* N limit of the AVX2 FMA/dot kernel: 7 for one vector, 3 for four (streamed A), else (16-m)/(m+1) */
  unsigned int fsdbcst;     /* AVX-512: single-vector blocks use the broadcast-operand kernel (N up to 28) */
  unsigned int k_pack;      /* K elements per microkernel step */
  unsigned int a_den;       /* packed A elements per byte of the type size (INT4 2, INT2 4, INT1 8; as the K rewind of advance_m) */
  double u_mn, u_m, u_n;    /* vector ops per accumulator, per A vector, per B column */
  double l_mn, l_m, l_n;    /* loads per accumulator, per A vector, per B column */
  double p_m, p_n;          /* cycles per A vector and per B column of conversions bound to a single port */
  double passes;            /* latency of the accumulator chain per step in FMA latencies */
  unsigned int mask_col;    /* the masked A vector is loaded and converted per column (u_m, l_m per column, plus a mask load) */
} libxsmm_x86_rb_kcaps;

/* capabilities of the microkernel the driver will use (i_xgemm_desc: after the driver's datatype/flag rewrite) */
LIBXSMM_API_INTERN void libxsmm_generator_gemm_x86_rb_get_kcaps( libxsmm_generated_code*            io_generated_code,
                                                                 const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                 const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                 const libxsmm_gemm_descriptor*     i_xgemm_desc_orig,
                                                                 libxsmm_x86_rb_kcaps*              o_kcaps );

/* largest N block of the greedy blocking for an arch (before any register fit) */
LIBXSMM_API_INTERN unsigned int libxsmm_generator_gemm_x86_rb_greedy_n_cap( const libxsmm_gemm_descriptor* i_xgemm_desc,
                                                                            unsigned int                   i_arch );

/* largest n <= i_n_cap with r_mn*m*n + r_m*m + r_n*n + r_c <= r_total for i_m_vecs vectors (0 if none) */
LIBXSMM_API_INTERN unsigned int libxsmm_generator_gemm_x86_rb_regs_n( const libxsmm_x86_rb_regs* i_regs,
                                                                      unsigned int               i_m_vecs,
                                                                      unsigned int               i_n_cap );

/* N blocking of the greedy plan: blocks for the first M block (i_xgemm_desc->m rows at most m_max) */
LIBXSMM_API_INTERN unsigned int libxsmm_generator_gemm_x86_rb_greedy_n( const libxsmm_x86_rb_kcaps*        i_kcaps,
                                                                        const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                        const libxsmm_gemm_descriptor*     i_xgemm_desc );

/* joint M/N tile blocking of the ACE tile kernels (rows and columns of C, at most 8 tiles of 16x16) */
LIBXSMM_API_INTERN void libxsmm_generator_gemm_x86_rb_ace_m_n( const libxsmm_gemm_descriptor* i_xgemm_desc,
                                                               unsigned int*                  o_m_blocking,
                                                               unsigned int*                  o_n_blocking );

/* applies the M-masking state of a segment (as get_m_blocking does) */
LIBXSMM_API_INTERN void libxsmm_generator_gemm_x86_rb_set_masking( libxsmm_micro_kernel_config* io_micro_kernel_config,
                                                                   unsigned int                 i_use_mask );

/* greedy plan: largest M blocks plus one remainder block, the given (equalized) N blocking; returns 0 or an error code */
LIBXSMM_API_INTERN unsigned int libxsmm_generator_gemm_x86_rb_plan_legacy( libxsmm_x86_rb_plan*               o_plan,
                                                                           const libxsmm_x86_rb_kcaps*        i_kcaps,
                                                                           const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                           const unsigned int                 i_n_N[2],
                                                                           const unsigned int                 i_n_n[2] );

/* register blocking plan: planner if the kernel qualifies (LIBXSMM_X86_GEMM_REGBLOCK=0 disables), greedy plan otherwise */
LIBXSMM_API_INTERN unsigned int libxsmm_generator_gemm_x86_rb_plan_create( libxsmm_x86_rb_plan*               o_plan,
                                                                           const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                           const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                           const libxsmm_gemm_descriptor*     i_xgemm_desc_orig,
                                                                           unsigned int                       i_arch,
                                                                           const libxsmm_x86_rb_kcaps*        i_kcaps,
                                                                           const unsigned int                 i_n_N[2],
                                                                           const unsigned int                 i_n_n[2] );

/* prints the plan if LIBXSMM_X86_GEMM_RB_VERBOSE is set */
LIBXSMM_API_INTERN void libxsmm_generator_gemm_x86_rb_plan_print( const libxsmm_x86_rb_plan*     i_plan,
                                                                  const libxsmm_gemm_descriptor* i_xgemm_desc,
                                                                  unsigned int                   i_arch );

/* moves all pointers of the kernel (A, B, C, prefetch, scaling factors, batch-reduce pointer arrays) by whole rows/columns of C */
LIBXSMM_API_INTERN void libxsmm_generator_gemm_x86_rb_move_ptrs( libxsmm_generated_code*            io_generated_code,
                                                                 libxsmm_loop_label_tracker*        io_loop_label_tracker,
                                                                 const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                 const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                 const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                 int                                i_rows,
                                                                 int                                i_cols );

/* prefetcht0 of every cache line of the C tile at C + i_offset bytes */
LIBXSMM_API_INTERN void libxsmm_generator_gemm_x86_rb_prefetch_C( libxsmm_generated_code*            io_generated_code,
                                                                  const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                  const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                  const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                  unsigned int                       i_m_blocking,
                                                                  unsigned int                       i_n_blocking,
                                                                  int                                i_offset );

#endif /* GENERATOR_GEMM_X86_REGBLOCK_H */
