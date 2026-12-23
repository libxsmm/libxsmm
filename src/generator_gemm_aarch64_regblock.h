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
#ifndef GENERATOR_GEMM_AARCH64_REGBLOCK_H
#define GENERATOR_GEMM_AARCH64_REGBLOCK_H

#include "generator_common.h"
#include "generator_gemm_common.h"

#define LIBXSMM_AARCH64_RB_MAX_PASSES 4
#define LIBXSMM_AARCH64_RB_MAX_MSEGS 4

/* microkernel families (libxsmm_aarch64_rb_kcaps.kind) */
#define LIBXSMM_AARCH64_RB_KIND_GREEDY 0  /* not planned: historic blocking */
#define LIBXSMM_AARCH64_RB_KIND_ASIMD  1  /* ASIMD FMLA (by element): A in m registers, B columns (K values) in n registers */
#define LIBXSMM_AARCH64_RB_KIND_SVE    2  /* SVE FMLA/BFDOT/SDOT: A in m registers, B broadcast from memory into one register */
#define LIBXSMM_AARCH64_RB_KIND_ADOT   3  /* ASIMD int8 dot: A in m registers, B broadcast from memory into one register */
#define LIBXSMM_AARCH64_RB_KIND_MMLA   4  /* SVE BFMMLA/SMMLA: 2x2 blocks of C per accumulator register, fixed register map */

/* microkernel variants (micro_kernel_config.rb_layout) */
#define LIBXSMM_AARCH64_RB_LAYOUT_LEGACY 0  /* historic code */
#define LIBXSMM_AARCH64_RB_LAYOUT_IADDR  1  /* SVE/ADOT: B column (and A vector) addresses independent of each other, no
                                               pointer increment chain per K step */
#define LIBXSMM_AARCH64_RB_LAYOUT_MMLA_PACK 2  /* SVE MMLA: B in 0..2p-1, A below the accumulators packed at the top
                                                 (p column pairs, up to 7 for one A register pair) */

/* rows [m_off, m_off+m_range) are processed by a runtime loop with blocks of m_block rows */
typedef struct libxsmm_aarch64_rb_mseg {
  unsigned int m_off;
  unsigned int m_range;
  unsigned int m_block;
  unsigned int layout;
} libxsmm_aarch64_rb_mseg;

/* columns [n_off, n_off+n_range) are processed by a runtime loop with blocks of n_block columns;
   inside each N block the M segments are emitted in order */
typedef struct libxsmm_aarch64_rb_npass {
  unsigned int n_off;
  unsigned int n_range;
  unsigned int n_block;
  unsigned int n_mseg;
  libxsmm_aarch64_rb_mseg mseg[LIBXSMM_AARCH64_RB_MAX_MSEGS];
} libxsmm_aarch64_rb_npass;

typedef struct libxsmm_aarch64_rb_plan {
  unsigned int n_pass;
  libxsmm_aarch64_rb_npass pass[LIBXSMM_AARCH64_RB_MAX_PASSES];
} libxsmm_aarch64_rb_plan;

/* register blocking capabilities and cost per microkernel step (one k_pack of K) of the microkernel of a GEMM */
typedef struct libxsmm_aarch64_rb_kcaps {
  unsigned int kind;      /* LIBXSMM_AARCH64_RB_KIND_* */
  unsigned int m_unit;    /* rows per M register block (vector length; MMLA: rows of one A register pair) */
  unsigned int max_vecs;  /* largest M block in units */
  unsigned int n_hard;    /* largest N block */
  unsigned int r_mn, r_m, r_n, r_c, r_total; /* blocks of m units and n columns fit if r_mn*m*n + r_m*m + r_n*n + r_c <= r_total */
  unsigned int k_pack;    /* K elements per microkernel step */
  double u_mn, u_m, u_n;  /* vector ops per accumulator, per A unit, per B column */
  double l_m, l_n;        /* loads per A unit, per B column */
  double c_m, c_n;        /* historic code: serial pointer increments per A unit, per B column (one chain per K step) */
  double i_m, i_n;        /* IADDR variant: other ops per A unit, per B column (instead of u_m, u_n) */
  double ci_m;            /* IADDR variant: serial pointer increments per A unit */
  double v_m, v_n;        /* MMLA: vector pipe slots per A unit and per B column besides the MMLAs */
  double a_bytes;         /* bytes of A per row and microkernel step */
} libxsmm_aarch64_rb_kcaps;

/* throughput/latency parameters of a core, in cycles and instructions per cycle */
typedef struct libxsmm_aarch64_rb_uarch {
  double fma_ipc;     /* vector FMAs (dot, MMLA) per cycle */
  double fma_lat;     /* FMA latency */
  double mmla_ipc;    /* MMLA instructions per cycle */
  double mmla_lat;    /* MMLA latency (dependent accumulation) */
  double add_lat;     /* latency of a pointer increment (chains of the historic SVE/ADOT code) */
  double ld_ipc;      /* vector loads per cycle */
  double ld_l2;       /* B loads per cycle if B (re-read by several M tiles) comes from L2 */
  double l1_total;    /* L1 data cache */
  double width;       /* instructions per cycle (front-end) */
  double c_per_acc;   /* cycles per accumulator for loading/storing C */
  double tile_const;  /* fixed cycles per tile (loop, pointer updates, K-loop setup) */
  double mask_ops;    /* extra instructions per K step for a partial A vector */
  double l1_bytes;    /* L1 data cache available for A */
  double a_l2;        /* cycles per cache line of A streamed from L2 */
  double br_const;    /* cycles per batch and tile of a batch-reduce */
  double line;        /* cache line bytes */
} libxsmm_aarch64_rb_uarch;

/* register blocking plan of an AArch64 GEMM: the historic (greedy) blocking, or the planner's if the kernel qualifies
   (LIBXSMM_AARCH64_GEMM_REGBLOCK=0 disables); i_xgemm_desc: as passed to the driver, i_xgemm_desc_opa: after op(A);
   i_model_arch: arch before the driver's F32/F64 rewrite (selects the core model) */
LIBXSMM_API_INTERN unsigned int libxsmm_generator_gemm_aarch64_rb_plan_create( libxsmm_generated_code*        io_generated_code,
                                                                               libxsmm_micro_kernel_config*   io_micro_kernel_config,
                                                                               const libxsmm_gemm_descriptor* i_xgemm_desc,
                                                                               const libxsmm_gemm_descriptor* i_xgemm_desc_opa,
                                                                               const unsigned int             i_n_N[2],
                                                                               const unsigned int             i_n_n[2],
                                                                               unsigned int                   i_use_mmla,
                                                                               unsigned int                   i_model_arch,
                                                                               libxsmm_aarch64_rb_plan*       o_plan );

/* prints the plan if LIBXSMM_AARCH64_GEMM_RB_VERBOSE is set */
LIBXSMM_API_INTERN void libxsmm_generator_gemm_aarch64_rb_plan_print( const libxsmm_aarch64_rb_plan* i_plan,
                                                                      const libxsmm_gemm_descriptor* i_xgemm_desc,
                                                                      unsigned int                   i_arch );

/* moves A, B (not transposed) and C by whole rows/columns of C */
LIBXSMM_API_INTERN void libxsmm_generator_gemm_aarch64_rb_move_ptrs( libxsmm_generated_code*            io_generated_code,
                                                                     const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                     const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                     const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                     unsigned int                       i_a_vnni_factor,
                                                                     int                                i_rows,
                                                                     int                                i_cols );

#endif /* GENERATOR_GEMM_AARCH64_REGBLOCK_H */
