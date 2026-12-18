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

/* rows [m_off, m_off+m_range) are processed by a runtime loop with blocks of m_block rows */
typedef struct libxsmm_x86_rb_mseg {
  unsigned int m_off;
  unsigned int m_range;
  unsigned int m_block;
  unsigned int use_mask;
  unsigned int layout;
  unsigned int clate; /* beta=1 as beta=0 plus C added after the K loop (libxsmm_generator_gemm_x86_rb_add_C) */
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

/* ISA classes of the cost model */
#define LIBXSMM_X86_RB_ISA_AVX2   0
#define LIBXSMM_X86_RB_ISA_VL512  1
#define LIBXSMM_X86_RB_ISA_VL256  2
#define LIBXSMM_X86_RB_ISA_SSE    3
#define LIBXSMM_X86_RB_ISA_AVX    4

/* core types the code of one arch may run on (hybrid parts: P and E core) */
#define LIBXSMM_X86_RB_MAX_UARCH 2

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
} libxsmm_x86_rb_uarch;

/* one M strip of a planner candidate: rows [m_off, m_off+m_range) in blocks of m_block rows, N blocked with at most n_cap columns */
typedef struct libxsmm_x86_rb_strip {
  unsigned int m_off;
  unsigned int m_range;
  unsigned int m_block;
  unsigned int n_cap;
  unsigned int layout;
} libxsmm_x86_rb_strip;

/* applies the M-masking state of a segment (as get_m_blocking does) */
LIBXSMM_API_INTERN void libxsmm_generator_gemm_x86_rb_set_masking( libxsmm_micro_kernel_config* io_micro_kernel_config,
                                                                   unsigned int                 i_use_mask );

/* reproduces the historic greedy M blocking and the given (equalized) N blocking; returns 0 or an error code */
LIBXSMM_API_INTERN unsigned int libxsmm_generator_gemm_x86_rb_plan_legacy( libxsmm_x86_rb_plan*               o_plan,
                                                                           const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                           const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                           unsigned int                       i_arch,
                                                                           const unsigned int                 i_n_N[2],
                                                                           const unsigned int                 i_n_n[2] );

/* register blocking plan: planner if the kernel qualifies (LIBXSMM_X86_GEMM_REGBLOCK=0 disables), legacy otherwise */
LIBXSMM_API_INTERN unsigned int libxsmm_generator_gemm_x86_rb_plan_create( libxsmm_x86_rb_plan*               o_plan,
                                                                           const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                           const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                           const libxsmm_gemm_descriptor*     i_xgemm_desc_orig,
                                                                           unsigned int                       i_arch,
                                                                           const unsigned int                 i_n_N[2],
                                                                           const unsigned int                 i_n_n[2] );

/* prints the plan if LIBXSMM_X86_GEMM_RB_VERBOSE is set */
LIBXSMM_API_INTERN void libxsmm_generator_gemm_x86_rb_plan_print( const libxsmm_x86_rb_plan*     i_plan,
                                                                  const libxsmm_gemm_descriptor* i_xgemm_desc,
                                                                  unsigned int                   i_arch );

/* moves A, B and C (and the A prefetch pointer) by whole rows/columns of C; compile-time LDs only, no VNNI */
LIBXSMM_API_INTERN void libxsmm_generator_gemm_x86_rb_move_ptrs( libxsmm_generated_code*            io_generated_code,
                                                                 const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                 const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                 const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                 int                                i_rows,
                                                                 int                                i_cols );

/* accumulators += C (F32/F64, M-masking as load_C); uses vreg 0 (and ymm1 as AVX2 mask), free after the K loop */
LIBXSMM_API_INTERN void libxsmm_generator_gemm_x86_rb_add_C( libxsmm_generated_code*            io_generated_code,
                                                             const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                             const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                             const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                             unsigned int                       i_m_blocking,
                                                             unsigned int                       i_n_blocking );

/* prefetcht0 of every cache line of the C tile at C + i_offset bytes */
LIBXSMM_API_INTERN void libxsmm_generator_gemm_x86_rb_prefetch_C( libxsmm_generated_code*            io_generated_code,
                                                                  const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                  const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                  const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                  unsigned int                       i_m_blocking,
                                                                  unsigned int                       i_n_blocking,
                                                                  int                                i_offset );

#endif /* GENERATOR_GEMM_X86_REGBLOCK_H */
