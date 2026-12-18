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
#include "generator_gemm_x86_regblock.h"
#include "generator_gemm_sse_avx_avx2_avx512.h"
#include "generator_x86_instructions.h"
#include "generator_common_x86.h"


LIBXSMM_API_INTERN void libxsmm_generator_gemm_x86_rb_move_ptrs( libxsmm_generated_code*            io_generated_code,
                                                                 const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                 const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                 const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                 int                                i_rows,
                                                                 int                                i_cols ) {
  const long long l_a = ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) != 0 )
    ? (long long)i_rows * i_xgemm_desc->lda * i_micro_kernel_config->datatype_size_in
    : (long long)i_rows * i_micro_kernel_config->datatype_size_in;
  const long long l_b = ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) != 0 )
    ? (long long)i_cols * i_micro_kernel_config->datatype_size_in2
    : (long long)i_cols * i_xgemm_desc->ldb * i_micro_kernel_config->datatype_size_in2;
  const long long l_c = ((long long)i_rows + (long long)i_cols * i_xgemm_desc->ldc) * i_micro_kernel_config->datatype_size_out;
  if ( l_a != 0 ) {
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_a, l_a );
    if ( i_xgemm_desc->prefetch == LIBXSMM_GEMM_PREFETCH_AL2 ) {
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_a_prefetch, l_a );
    }
  }
  if ( l_b != 0 ) {
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_b, l_b );
  }
  if ( l_c != 0 ) {
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_c, l_c );
  }
}


LIBXSMM_API_INTERN void libxsmm_generator_gemm_x86_rb_set_masking( libxsmm_micro_kernel_config* io_micro_kernel_config,
                                                                   unsigned int                 i_use_mask ) {
  io_micro_kernel_config->use_masking_a_c = i_use_mask;
  if ( i_use_mask != 0 ) {
    io_micro_kernel_config->c_vmove_nts_instruction = ( io_micro_kernel_config->c_vmove_nts_instruction == LIBXSMM_X86_INSTR_VMOVNTPS ) ? LIBXSMM_X86_INSTR_VMOVAPS : io_micro_kernel_config->c_vmove_nts_instruction;
    io_micro_kernel_config->c_vmove_nts_instruction = ( io_micro_kernel_config->c_vmove_nts_instruction == LIBXSMM_X86_INSTR_VMOVNTPD ) ? LIBXSMM_X86_INSTR_VMOVAPD : io_micro_kernel_config->c_vmove_nts_instruction;
  } else {
    io_micro_kernel_config->c_vmove_nts_instruction = ( io_micro_kernel_config->c_vmove_nts_instruction == LIBXSMM_X86_INSTR_VMOVAPS ) ? LIBXSMM_X86_INSTR_VMOVNTPS : io_micro_kernel_config->c_vmove_nts_instruction;
    io_micro_kernel_config->c_vmove_nts_instruction = ( io_micro_kernel_config->c_vmove_nts_instruction == LIBXSMM_X86_INSTR_VMOVAPD ) ? LIBXSMM_X86_INSTR_VMOVNTPD : io_micro_kernel_config->c_vmove_nts_instruction;
  }
}


LIBXSMM_API_INTERN unsigned int libxsmm_generator_gemm_x86_rb_plan_legacy( libxsmm_x86_rb_plan*               o_plan,
                                                                           const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                           const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                           unsigned int                       i_arch,
                                                                           const unsigned int                 i_n_N[2],
                                                                           const unsigned int                 i_n_n[2] ) {
  libxsmm_micro_kernel_config l_config = *i_micro_kernel_config;
  libxsmm_x86_rb_npass l_pass;
  const unsigned int l_m = (unsigned int)i_xgemm_desc->m;
  const unsigned int l_n = (unsigned int)i_xgemm_desc->n;
  unsigned int l_m_done = 0, l_n_done = 0, l_i = 0;
  unsigned int l_m_blocking = libxsmm_generator_gemm_sse_avx_avx2_avx512_get_m_blocking( &l_config, i_xgemm_desc, i_arch, 0 );

  memset( o_plan, 0, sizeof(*o_plan) );
  memset( &l_pass, 0, sizeof(l_pass) );

  while ( l_m_done != l_m ) {
    const unsigned int l_m_done_old = l_m_done;
    if ( l_m_blocking == 0 ) {
      return LIBXSMM_ERR_M_BLOCK;
    }
    l_m_done += ((l_m - l_m_done_old) / l_m_blocking) * l_m_blocking;
    if ( (l_m_done != l_m_done_old) && (l_m_done > 0) ) {
      if ( l_pass.n_mseg == LIBXSMM_X86_RB_MAX_MSEGS ) {
        return LIBXSMM_ERR_M_BLOCK;
      }
      l_pass.mseg[l_pass.n_mseg].m_off = l_m_done_old;
      l_pass.mseg[l_pass.n_mseg].m_range = l_m_done - l_m_done_old;
      l_pass.mseg[l_pass.n_mseg].m_block = l_m_blocking;
      l_pass.mseg[l_pass.n_mseg].use_mask = l_config.use_masking_a_c;
      ++l_pass.n_mseg;
    }
    l_m_blocking = libxsmm_generator_gemm_sse_avx_avx2_avx512_get_m_blocking( &l_config, i_xgemm_desc, i_arch, l_m_blocking );
  }

  while ( l_n_done != l_n ) {
    if ( (l_i == 2) || (i_n_N[l_i] == 0) ) {
      return LIBXSMM_ERR_N_BLOCK;
    }
    o_plan->pass[l_i] = l_pass;
    o_plan->pass[l_i].n_off = l_n_done;
    o_plan->pass[l_i].n_range = i_n_N[l_i];
    o_plan->pass[l_i].n_block = i_n_n[l_i];
    l_n_done += i_n_N[l_i];
    ++l_i;
  }
  o_plan->n_pass = l_i;

  return 0;
}


#define LIBXSMM_X86_RB_ISA_AVX2   0
#define LIBXSMM_X86_RB_ISA_VL512  1
#define LIBXSMM_X86_RB_ISA_VL256  2
#define LIBXSMM_X86_RB_ISA_SSE    3
#define LIBXSMM_X86_RB_ISA_AVX    4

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

#define LIBXSMM_X86_RB_MAX_UARCH 2

/* one M strip: rows [m_off, m_off+m_range) in blocks of m_block rows, N blocked with at most n_cap columns */
typedef struct libxsmm_x86_rb_strip {
  unsigned int m_off;
  unsigned int m_range;
  unsigned int m_block;
  unsigned int n_cap;
  unsigned int layout;
} libxsmm_x86_rb_strip;

LIBXSMM_API_INTERN void libxsmm_generator_gemm_x86_rb_set_avx2_params( libxsmm_x86_rb_uarch* o_uarch, double i_fma_ipc, double i_fma_lat,
                                                                       double i_ld_ipc, double i_width, double i_c_per_acc,
                                                                       double i_areg_k, double i_strm_k ) {
  o_uarch->fma_ipc = i_fma_ipc; o_uarch->fma_lat = i_fma_lat; o_uarch->ld_ipc = i_ld_ipc; o_uarch->width = i_width;
  o_uarch->c_per_acc = i_c_per_acc; o_uarch->tile_const = 0.0; o_uarch->areg_k = i_areg_k; o_uarch->strm_k = i_strm_k;
  o_uarch->areg_f = 1.0; o_uarch->fp_uops = 1.0; o_uarch->b_shuf = 0.0; o_uarch->acck = 0; o_uarch->a_l2 = 2.5; o_uarch->br_const = 3.0;
}

/* models of the core types the code of i_arch runs on; returns their number. AVX2 parameters are effective values
   fitted to tile sweeps (rb_x86/fit_model.py, tiles with at least 6 accumulators), not documented uarch numbers */
LIBXSMM_API_INTERN unsigned int libxsmm_generator_gemm_x86_rb_get_uarch( unsigned int i_arch, libxsmm_x86_rb_uarch o_uarch[LIBXSMM_X86_RB_MAX_UARCH] ) {
  unsigned int l_n = 1;
  libxsmm_x86_rb_uarch* l_u = &o_uarch[0];
  l_u->isa = LIBXSMM_X86_RB_ISA_AVX2; l_u->max_vecs = 7; l_u->max_layout = LIBXSMM_X86_RB_LAYOUT_AREG;
  l_u->areg_max_vecs = 7; l_u->mask_uops = 1.0;
  /* P-core (Raptor Cove fit), also used for Haswell..Skylake client */
  libxsmm_generator_gemm_x86_rb_set_avx2_params( l_u, 1.5, 4.6, 2.5, 3.1, 0.05, -0.44, -0.1 );
  if ( i_arch == LIBXSMM_X86_AVX2_ADL ) {
    /* ADL code also runs on Gracemont E-cores (RPL-E, TWL fit): AREG tiles with m > 1 vector are ~13% slower
       there than modeled by throughput (e.g. 2x5 AREG 58 vs 2x3 legacy 68 GFLOPS) */
    o_uarch[1] = *l_u; l_n = 2;
    libxsmm_generator_gemm_x86_rb_set_avx2_params( &o_uarch[1], 1.43, 4.3, 1.38, 6.0, 0.55, -0.29, 0.16 );
    o_uarch[1].areg_f = 1.13;
  } else if ( i_arch == LIBXSMM_X86_AVX2_SRF ) {
    /* Lion Cove (LNL-P) and Skymont/Darkmont (LNL-E, CWF) */
    libxsmm_generator_gemm_x86_rb_set_avx2_params( l_u, 1.36, 4.9, 1.38, 6.0, 0.0, -0.29, -0.06 );
    o_uarch[1] = *l_u; l_n = 2;
    libxsmm_generator_gemm_x86_rb_set_avx2_params( &o_uarch[1], 1.55, 4.3, 1.38, 6.0, 0.2, 0.15, -0.2 );
  } else if ( i_arch <= LIBXSMM_X86_AVX ) {
    /* not fitted yet: mul + add on two ports (one accumulator update per cycle), add latency on the chain */
    libxsmm_generator_gemm_x86_rb_set_avx2_params( l_u, 1.0, 4.0, 2.0, 4.0, 1.0, 0.0, 0.0 );
    l_u->isa = ( i_arch == LIBXSMM_X86_AVX ) ? LIBXSMM_X86_RB_ISA_AVX : LIBXSMM_X86_RB_ISA_SSE;
    l_u->max_layout = LIBXSMM_X86_RB_LAYOUT_LEGACY; l_u->areg_max_vecs = 0; l_u->fp_uops = 2.0;
    /* SSE masked loads are scalar move sequences, AVX uses VMASKMOVPS/PD */
    l_u->mask_uops = ( i_arch == LIBXSMM_X86_AVX ) ? 1.0 : 4.0;
  } else if ( i_arch >= LIBXSMM_X86_AVX512_VL256_SKX ) {
    o_uarch->fma_ipc = 2.0; o_uarch->fma_lat = 4.0; o_uarch->ld_ipc = 2.0; o_uarch->width = 4.0;
    o_uarch->c_per_acc = 1.5; o_uarch->tile_const = 12.0; o_uarch->areg_k = 0.0; o_uarch->strm_k = 0.0; o_uarch->areg_f = 1.0; o_uarch->fp_uops = 1.0; o_uarch->b_shuf = 0.0;
    o_uarch->a_l2 = 2.5; o_uarch->br_const = 3.0;
    /* AVX-512 microkernels have a single (historic) layout per vector length; masking is free */
    o_uarch->isa = ( i_arch < LIBXSMM_X86_AVX512_SKX ) ? LIBXSMM_X86_RB_ISA_VL256 : LIBXSMM_X86_RB_ISA_VL512;
    o_uarch->max_vecs = 8; o_uarch->max_layout = LIBXSMM_X86_RB_LAYOUT_LEGACY; o_uarch->mask_uops = 0.0;
    if ( i_arch >= LIBXSMM_X86_AVX512_SPR ) {
      o_uarch->width = 6.0;
    }
  }
  return l_n;
}

/* largest N block of the microkernel for a block of i_m_vecs vectors */
LIBXSMM_API_INTERN unsigned int libxsmm_generator_gemm_x86_rb_n_max( const libxsmm_x86_rb_uarch* i_uarch, unsigned int i_m_vecs, unsigned int i_layout ) {
  if ( (i_m_vecs == 0) || (i_m_vecs > i_uarch->max_vecs) || (i_layout > i_uarch->max_layout) ) {
    return 0;
  } else if ( i_uarch->isa == LIBXSMM_X86_RB_ISA_SSE ) {
    /* n B + A (one vector) or one A/product temporary (A reloaded per column) + m*n accumulators */
    return ( i_m_vecs == 1 ) ? 7 : 15 / (i_m_vecs + 1);
  } else if ( i_uarch->isa == LIBXSMM_X86_RB_ISA_AVX ) {
    /* n B + m A (one streamed A for 1 or >= 3 vectors) + at least one product temporary + m*n accumulators */
    return ( i_m_vecs == 1 ) ? 7 : ( ( i_m_vecs == 2 ) ? 4 : 14 / (i_m_vecs + 1) );
  } else if ( i_uarch->isa != LIBXSMM_X86_RB_ISA_AVX2 ) {
    if ( i_m_vecs == 1 ) {
      return 28;                           /* fsdbcst: B as broadcast memory operand of the FMA */
    } else if ( i_uarch->isa == LIBXSMM_X86_RB_ISA_VL256 ) {
      return 31 / (i_m_vecs + 1);          /* n B broadcasts + 1 streamed A + m*n accumulators */
    }
    return (32 - i_m_vecs - 1) / i_m_vecs; /* m A + 1 B broadcast + m*n accumulators */
  } else if ( i_layout == LIBXSMM_X86_RB_LAYOUT_AREG ) {
    if ( i_m_vecs > i_uarch->areg_max_vecs ) return 0;
    return (16 - i_m_vecs - 1) / i_m_vecs; /* m A + 1 B broadcast + m*n accumulators */
  } else if ( i_m_vecs == 1 ) {
    return 7;                              /* n B broadcasts + 1 A + n accumulators */
  } else if ( i_m_vecs == 4 ) {
    return 3;                              /* n B broadcasts + 1 streamed A + 4n accumulators */
  }
  return (16 - i_m_vecs) / (i_m_vecs + 1); /* n B broadcasts + m A + m*n accumulators */
}

/* batches of a strided batch-reduce: the count is a runtime value, assumed 16 */
LIBXSMM_API_INTERN double libxsmm_generator_gemm_x86_rb_batches( const libxsmm_gemm_descriptor* i_xgemm_desc ) {
  return ( 0 != (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) ) ? 16.0 : 1.0;
}

/* cache lines of A per K step that a tile of i_m_block rows streams from L2; 0 if A stays in L1 (AVX-512 parts: 48 KB
   L1 of which A gets ~40 KB (EMR BR16: 36 KB stays, 43 KB streams), else 32 KB). Every M tile and N block re-streams
   all batches of a batch-reduce (EMR 33x1x61 BR16: M split 0.53x) */
LIBXSMM_API_INTERN double libxsmm_generator_gemm_x86_rb_a_lines( const libxsmm_x86_rb_uarch*    i_uarch,
                                                                 const libxsmm_gemm_descriptor* i_xgemm_desc,
                                                                 unsigned int                   i_m_block,
                                                                 unsigned int                   i_n ) {
  const unsigned int l_size = LIBXSMM_TYPESIZE( (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) );
  const unsigned int l_col = (unsigned int)i_xgemm_desc->lda * l_size;
  const unsigned int l_bytes = i_m_block * l_size;
  const double l_l1 = ( (i_uarch->isa == LIBXSMM_X86_RB_ISA_VL512) || (i_uarch->isa == LIBXSMM_X86_RB_ISA_VL256) ) ? 40960.0 : 32768.0;
  unsigned int l_align = 64;
  if ( (double)l_col * (double)i_xgemm_desc->k * libxsmm_generator_gemm_x86_rb_batches( i_xgemm_desc ) <= l_l1 ) return 0.0;
  while ( 0 != (l_col % l_align) ) l_align >>= 1;
  /* bytes plus the misalignment of the column starts; a tile of several columns reads at least one line per column
     (EMR F64 8x2x54 BR16: two 4-row tiles 0.66x, single-column tiles win: F32 16x1x41..100 Zen5 1.3-1.45x), lines
     across tile boundaries count once (CWF: touched lines lose 40-row AREG tiles, 0.89x); a full column shares lines
     with the next */
  return LIBXSMM_MIN( LIBXSMM_MAX( (i_n > 1) ? 1.0 : 0.0, (double)(l_bytes + 64 - l_align) / 64.0 ), (double)l_col / 64.0 );
}

/* i_batches > 1: batch-reduce, the K loop runs per batch and each batch costs loop overhead (CWF K=1: N block 2 vs 3) */
LIBXSMM_API_INTERN double libxsmm_generator_gemm_x86_rb_tile_cost( const libxsmm_x86_rb_uarch* i_uarch, unsigned int i_m_vecs,
                                                                   unsigned int i_n, unsigned int i_mask, unsigned int i_layout, unsigned int i_k,
                                                                   double i_a_lines, double i_batches ) {
  const double l_fma = (double)(i_m_vecs * i_n);
  /* SSE multiplies in place, so with more than one vector all but the last A vector are reloaded per column */
  const double l_ld = ( (i_uarch->isa == LIBXSMM_X86_RB_ISA_SSE) && (i_m_vecs > 1) ) ? (double)((i_m_vecs - 1) * i_n + 1 + i_n) : (double)(i_m_vecs + i_n);
  const unsigned int l_avx512 = ( (i_uarch->isa == LIBXSMM_X86_RB_ISA_VL512) || (i_uarch->isa == LIBXSMM_X86_RB_ISA_VL256) ) ? 1 : 0;
  /* the AVX-512 model (hand-set C costs) ranks plans of batch-reduce kernels best per batch (EMR: per-call scaling 0.91x) */
  const double l_batches = ( 0 != l_avx512 ) ? 1.0 : i_batches;
  const double l_uops = l_fma * i_uarch->fp_uops + l_ld + (double)i_n * i_uarch->b_shuf + 2.0 + ((i_mask != 0) ? i_uarch->mask_uops : 0.0);
  /* the AVX-512 single-vector kernel rotates over extra accumulator sets to hide the FMA latency; in a K loop
     the sets are reduced at the end of every unrolled body, which serializes again (measured on EMR), unless ACCK
     keeps them across the whole K loop */
  const double l_acc_sets = ( (0 != l_avx512) && (i_m_vecs == 1) &&
                              ((i_k <= 23) || (0 != i_uarch->acck) || (LIBXSMM_X86_RB_LAYOUT_ACCK == i_layout)) ) ? ( (i_n >= 12) ? 1.0 : ( (i_n >= 6) ? 2.0 : 4.0 ) ) : 1.0;
  double l_t_k = l_fma / i_uarch->fma_ipc;
  l_t_k = LIBXSMM_MAX( l_t_k, l_ld / i_uarch->ld_ipc );
  l_t_k = LIBXSMM_MAX( l_t_k, (double)i_n * i_uarch->b_shuf );
  l_t_k = LIBXSMM_MAX( l_t_k, i_uarch->fma_lat / LIBXSMM_MIN( l_acc_sets, (double)LIBXSMM_MAX( i_k, 1 ) ) );
  l_t_k = LIBXSMM_MAX( l_t_k, l_uops / i_uarch->width );
  l_t_k = LIBXSMM_MAX( l_t_k, i_a_lines * i_uarch->a_l2 );
  if ( i_layout == LIBXSMM_X86_RB_LAYOUT_AREG ) {
    l_t_k += i_uarch->areg_k;
    if ( i_m_vecs >= 2 ) l_t_k *= i_uarch->areg_f;
  } else if ( (i_uarch->isa == LIBXSMM_X86_RB_ISA_AVX2) && (i_m_vecs == 4) ) {
    l_t_k += i_uarch->strm_k;
  }
  return l_batches * ((double)i_k * l_t_k + ((l_batches > 1.0) ? i_uarch->br_const : 0.0)) + i_uarch->c_per_acc * l_fma + i_uarch->tile_const;
}

/* cost of a strip, N equalized with blocks of at most i_n_cap columns */
LIBXSMM_API_INTERN double libxsmm_generator_gemm_x86_rb_strip_cost( const libxsmm_x86_rb_uarch*    i_uarch,
                                                                    const libxsmm_gemm_descriptor* i_xgemm_desc,
                                                                    unsigned int                   i_vlen,
                                                                    const libxsmm_x86_rb_strip*    i_strip ) {
  const unsigned int l_m_vecs = LIBXSMM_UPDIV( i_strip->m_block, i_vlen );
  const unsigned int l_mask = ( (i_strip->m_block % i_vlen) != 0 ) ? 1 : 0;
  const unsigned int l_m_tiles = i_strip->m_range / i_strip->m_block;
  const double l_batches = libxsmm_generator_gemm_x86_rb_batches( i_xgemm_desc );
  unsigned int l_N1 = 0, l_n1 = 0, l_N2 = 0, l_n2 = 0;
  double l_cost = 0.0;
  libxsmm_compute_equalized_blocking( (unsigned int)i_xgemm_desc->n, i_strip->n_cap, &l_N1, &l_n1, &l_N2, &l_n2 );
  l_cost += (double)(l_N1 / l_n1) * libxsmm_generator_gemm_x86_rb_tile_cost( i_uarch, l_m_vecs, l_n1, l_mask, i_strip->layout, (unsigned int)i_xgemm_desc->k,
    libxsmm_generator_gemm_x86_rb_a_lines( i_uarch, i_xgemm_desc, i_strip->m_block, l_n1 ), l_batches );
  if ( l_n2 != 0 ) {
    l_cost += (double)(l_N2 / l_n2) * libxsmm_generator_gemm_x86_rb_tile_cost( i_uarch, l_m_vecs, l_n2, l_mask, i_strip->layout, (unsigned int)i_xgemm_desc->k,
      libxsmm_generator_gemm_x86_rb_a_lines( i_uarch, i_xgemm_desc, i_strip->m_block, l_n2 ), l_batches );
  }
  return (double)l_m_tiles * l_cost;
}

/* picks layout and N cap of a strip with the lowest cost (ties keep the historic layout) */
LIBXSMM_API_INTERN double libxsmm_generator_gemm_x86_rb_strip_best_n( const libxsmm_x86_rb_uarch*    i_uarch,
                                                                      const libxsmm_gemm_descriptor* i_xgemm_desc,
                                                                      unsigned int                   i_vlen,
                                                                      libxsmm_x86_rb_strip*          io_strip ) {
  double l_best = -1.0;
  unsigned int l_layout;
  for ( l_layout = LIBXSMM_X86_RB_LAYOUT_LEGACY; l_layout <= i_uarch->max_layout; ++l_layout ) {
    const unsigned int l_m_vecs = LIBXSMM_UPDIV( io_strip->m_block, i_vlen );
    const unsigned int l_n_max = LIBXSMM_MIN( libxsmm_generator_gemm_x86_rb_n_max( i_uarch, l_m_vecs, l_layout ), (unsigned int)i_xgemm_desc->n );
    const unsigned int l_n_legacy = libxsmm_generator_gemm_x86_rb_n_max( i_uarch, l_m_vecs, LIBXSMM_X86_RB_LAYOUT_LEGACY );
    unsigned int l_n;
    for ( l_n = 1; l_n <= l_n_max; ++l_n ) {
      libxsmm_x86_rb_strip l_strip = *io_strip;
      double l_cost;
      if ( LIBXSMM_X86_RB_LAYOUT_AREG == l_layout ) {
        unsigned int l_N1 = 0, l_n1 = 0, l_N2 = 0, l_n2 = 0;
        libxsmm_compute_equalized_blocking( (unsigned int)i_xgemm_desc->n, l_n, &l_N1, &l_n1, &l_N2, &l_n2 );
        /* AREG only for N blocks beyond the legacy limit: the tile sweeps (model fit) measured AREG only there */
        if ( LIBXSMM_MAX( l_n1, l_n2 ) <= l_n_legacy ) continue;
      }
      l_strip.n_cap = l_n;
      l_strip.layout = l_layout;
      l_cost = libxsmm_generator_gemm_x86_rb_strip_cost( i_uarch, i_xgemm_desc, i_vlen, &l_strip );
      if ( (l_best < 0.0) || (l_cost < l_best) ) {
        l_best = l_cost;
        io_strip->n_cap = l_n;
        io_strip->layout = l_layout;
      }
    }
  }
  return l_best;
}

LIBXSMM_API_INTERN unsigned int libxsmm_generator_gemm_x86_rb_plan_from_strips( libxsmm_x86_rb_plan*               o_plan,
                                                                                const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                unsigned int                       i_vlen,
                                                                                const libxsmm_x86_rb_strip*        i_strips,
                                                                                unsigned int                       i_n_strips ) {
  unsigned int l_s;
  memset( o_plan, 0, sizeof(*o_plan) );
  for ( l_s = 0; l_s < i_n_strips; ++l_s ) {
    unsigned int l_N[2] = { 0, 0 }, l_nb[2] = { 0, 0 }, l_p, l_n_done = 0;
    libxsmm_compute_equalized_blocking( (unsigned int)i_xgemm_desc->n, i_strips[l_s].n_cap, &l_N[0], &l_nb[0], &l_N[1], &l_nb[1] );
    for ( l_p = 0; l_p < 2; ++l_p ) {
      libxsmm_x86_rb_npass* l_pass;
      if ( l_N[l_p] == 0 ) continue;
      if ( o_plan->n_pass == LIBXSMM_X86_RB_MAX_PASSES ) return LIBXSMM_ERR_N_BLOCK;
      l_pass = &(o_plan->pass[o_plan->n_pass++]);
      l_pass->n_off = l_n_done;
      l_pass->n_range = l_N[l_p];
      l_pass->n_block = l_nb[l_p];
      l_pass->n_mseg = 1;
      l_pass->mseg[0].m_off = i_strips[l_s].m_off;
      l_pass->mseg[0].m_range = i_strips[l_s].m_range;
      l_pass->mseg[0].m_block = i_strips[l_s].m_block;
      l_pass->mseg[0].use_mask = ( (i_strips[l_s].m_block % i_vlen) != 0 ) ? 1 : 0;
      l_pass->mseg[0].layout = i_strips[l_s].layout;
      l_n_done += l_N[l_p];
    }
  }
  return 0;
}

/* modeled cost of an arbitrary plan */
LIBXSMM_API_INTERN double libxsmm_generator_gemm_x86_rb_plan_cost( const libxsmm_x86_rb_uarch*    i_uarch,
                                                                   const libxsmm_gemm_descriptor* i_xgemm_desc,
                                                                   unsigned int                   i_vlen,
                                                                   const libxsmm_x86_rb_plan*     i_plan ) {
  double l_cost = 0.0;
  unsigned int l_p, l_s;
  for ( l_p = 0; l_p < i_plan->n_pass; ++l_p ) {
    const libxsmm_x86_rb_npass* l_pass = &(i_plan->pass[l_p]);
    for ( l_s = 0; l_s < l_pass->n_mseg; ++l_s ) {
      const libxsmm_x86_rb_mseg* l_seg = &(l_pass->mseg[l_s]);
      l_cost += (double)(l_pass->n_range / l_pass->n_block) * (double)(l_seg->m_range / l_seg->m_block) *
        libxsmm_generator_gemm_x86_rb_tile_cost( i_uarch, LIBXSMM_UPDIV( l_seg->m_block, i_vlen ), l_pass->n_block,
                                                 l_seg->use_mask, l_seg->layout, (unsigned int)i_xgemm_desc->k,
                                                 libxsmm_generator_gemm_x86_rb_a_lines( i_uarch, i_xgemm_desc, l_seg->m_block, l_pass->n_block ),
                                                 libxsmm_generator_gemm_x86_rb_batches( i_xgemm_desc ) );
    }
  }
  return l_cost;
}

/* strips for main blocks of i_m_block rows plus one leftover block; returns the number of strips or 0 if infeasible */
LIBXSMM_API_INTERN unsigned int libxsmm_generator_gemm_x86_rb_make_strips( unsigned int i_m, unsigned int i_vlen, unsigned int i_m_block,
                                                                           unsigned int i_max_vecs, libxsmm_x86_rb_strip o_strips[2] ) {
  const unsigned int l_q = i_m / i_m_block;
  const unsigned int l_r = i_m - l_q * i_m_block;
  unsigned int l_n_strips = 0;
  if ( (0 == i_m_block) || (LIBXSMM_UPDIV( i_m_block, i_vlen ) > i_max_vecs) ) {
    return 0;
  }
  if ( (l_r != 0) && (LIBXSMM_UPDIV( l_r, i_vlen ) > i_max_vecs) ) {
    return 0;
  }
  if ( l_q > 0 ) {
    o_strips[l_n_strips].m_off = 0;
    o_strips[l_n_strips].m_range = l_q * i_m_block;
    o_strips[l_n_strips].m_block = i_m_block;
    o_strips[l_n_strips].n_cap = 0;
    o_strips[l_n_strips].layout = LIBXSMM_X86_RB_LAYOUT_LEGACY;
    ++l_n_strips;
  }
  if ( l_r > 0 ) {
    o_strips[l_n_strips].m_off = l_q * i_m_block;
    o_strips[l_n_strips].m_range = l_r;
    o_strips[l_n_strips].m_block = l_r;
    o_strips[l_n_strips].n_cap = 0;
    o_strips[l_n_strips].layout = LIBXSMM_X86_RB_LAYOUT_LEGACY;
    ++l_n_strips;
  }
  return l_n_strips;
}

LIBXSMM_API_INTERN unsigned int libxsmm_generator_gemm_x86_rb_is_applicable( const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                             const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                             const libxsmm_gemm_descriptor*     i_xgemm_desc_orig,
                                                                             unsigned int                       i_arch ) {
  const unsigned int l_excl_flags = LIBXSMM_GEMM_FLAG_USE_XGEMM_EXT_ABI | LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS | LIBXSMM_GEMM_FLAG_BATCH_REDUCE_OFFSET |
                                    LIBXSMM_GEMM_FLAG_VNNI_A | LIBXSMM_GEMM_FLAG_VNNI_B | LIBXSMM_GEMM_FLAG_TRANS_A | LIBXSMM_GEMM_FLAG_DECOMPRESS_A_VIA_BITMASK;
  const libxsmm_datatype l_dt = (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_ABC_COMMON_PREC( i_xgemm_desc_orig->datatype );
  if ( ((i_arch < LIBXSMM_X86_SSE3) || (i_arch > LIBXSMM_X86_AVX2_SRF)) &&
       ((i_arch < LIBXSMM_X86_AVX512_VL256_SKX) || (i_arch > LIBXSMM_X86_AVX512_ACE2_HPC) || (i_arch == LIBXSMM_X86_AVX512_VL128_SKX)) ) return 0;
  if ( (l_dt != LIBXSMM_DATATYPE_F32) && (l_dt != LIBXSMM_DATATYPE_F64) ) return 0;
  /* F32/F64 never take AMX; on ACE2_HPC they use the TOP1PS/TOP1PD outer-product kernel */
  if ( libxsmm_x86_is_ace_hpc_gemm( i_arch, i_xgemm_desc_orig ) != 0 ) return 0;
  if ( l_dt != (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_COMP_PREC( i_xgemm_desc_orig->datatype ) ) return 0;
  if ( (i_xgemm_desc_orig->flags & l_excl_flags) != 0 ) return 0;
  if ( libxsmm_is_runtime_set_ld_gemm( i_xgemm_desc_orig ) != 0 ) return 0;
  if ( (i_micro_kernel_config->vnni_format_C != 0) || (i_xgemm_desc->m != i_xgemm_desc_orig->m) ) return 0;
  return 1;
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_x86_rb_add_C( libxsmm_generated_code*            io_generated_code,
                                                             const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                             const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                             const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                             unsigned int                       i_m_blocking,
                                                             unsigned int                       i_n_blocking ) {
  const unsigned int l_vlen = i_micro_kernel_config->vector_length;
  const unsigned int l_m_vecs = LIBXSMM_UPDIV( i_m_blocking, l_vlen );
  const unsigned int l_acc = i_micro_kernel_config->vector_reg_count - (i_n_blocking * l_m_vecs);
  unsigned int l_m, l_n;
  if ( (i_micro_kernel_config->instruction_set < LIBXSMM_X86_AVX512_VL256_SKX) && (i_micro_kernel_config->use_masking_a_c != 0) ) {
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_AVX2_MASK_PTR, i_gp_reg_mapping->gp_reg_help_1 );
    libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, LIBXSMM_X86_INSTR_VMOVUPS,
                                      i_gp_reg_mapping->gp_reg_help_1, LIBXSMM_X86_GP_REG_UNDEF, 0, 0, 'y', 1, 0, 0, 0 );
  }
  for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
    for ( l_m = 0; l_m < l_m_vecs; l_m++ ) {
      const unsigned int l_reg = l_acc + l_m + (l_m_vecs * l_n);
      libxsmm_x86_instruction_unified_vec_move( io_generated_code, i_micro_kernel_config->c_vmove_instruction,
                                                i_gp_reg_mapping->gp_reg_c, LIBXSMM_X86_GP_REG_UNDEF, 0,
                                                (int)(((l_n * i_xgemm_desc->ldc) + (l_m * l_vlen)) * i_micro_kernel_config->datatype_size_out),
                                                i_micro_kernel_config->vector_name, 0,
                                                ( l_m == (l_m_vecs - 1) ) ? i_micro_kernel_config->use_masking_a_c : 0, 1, 0 );
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, i_micro_kernel_config->vadd_instruction,
                                                i_micro_kernel_config->vector_name, 0, l_reg, l_reg );
    }
  }
}

/* K <= 23 is fully unrolled and already uses the acc sets; for tiny K the extra zero/reduce costs (EMR: K=1 0.77x) */
LIBXSMM_API_INTERN unsigned int libxsmm_generator_gemm_x86_rb_acck_on( const libxsmm_x86_rb_uarch* i_uarch, unsigned int i_k ) {
  const char *const l_env_acck = getenv("LIBXSMM_X86_GEMM_RB_ACCK");
  return ( ((NULL == l_env_acck) || (0 != atoi(l_env_acck))) && (i_k > 23) &&
           ((i_uarch->isa == LIBXSMM_X86_RB_ISA_VL512) || (i_uarch->isa == LIBXSMM_X86_RB_ISA_VL256)) ) ? 1 : 0;
}

/* K-loop options of the planner, on by default (LIBXSMM_X86_GEMM_RB_ACCK=0 / _CLATE=0 / _CPF=0 disable) */
LIBXSMM_API_INTERN void libxsmm_generator_gemm_x86_rb_plan_kopts( libxsmm_x86_rb_plan*               io_plan,
                                                                  const libxsmm_x86_rb_uarch*        i_uarch,
                                                                  const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                  const libxsmm_gemm_descriptor*     i_xgemm_desc ) {
  const char *const l_env_clate = getenv("LIBXSMM_X86_GEMM_RB_CLATE");
  const char *const l_env_cpf = getenv("LIBXSMM_X86_GEMM_RB_CPF");
  const unsigned int l_vlen = i_micro_kernel_config->vector_length;
  const unsigned int l_k = (unsigned int)i_xgemm_desc->k;
  const unsigned int l_acck = libxsmm_generator_gemm_x86_rb_acck_on( i_uarch, l_k );
  /* add_C emits VEX code; the product sum is rounded (and may overflow) before C is added, see documentation/libxsmm_mm.md.
     K=0 keeps C as is: +0 accumulators would turn a -0 in C into +0 */
  const unsigned int l_clate = ( ((NULL == l_env_clate) || (0 != atoi(l_env_clate))) && (0 == (LIBXSMM_GEMM_FLAG_BETA_0 & i_xgemm_desc->flags)) &&
                                 (0 == i_micro_kernel_config->fused_colbias) && (i_uarch->isa != LIBXSMM_X86_RB_ISA_SSE) && (l_k > 0) ) ? 1 : 0;
  const unsigned int l_cpf_env = ( NULL != l_env_cpf ) ? (unsigned int)atoi(l_env_cpf) : 3;
  /* 1: current tile (needs a K loop to hide the latency), 2: next M tile, 3 (default): by K. Cold-C bench (EMR/GNR/Zen5,
     C from memory): K >= 64 this tile +12-52%, K = 16 next tile +10-24%, K = 4 next tile -5..-11%; hot C <= 1% cost */
  const unsigned int l_cpf = ( (1 == l_cpf_env) && (l_k > 23) ) ? 1 : ( (2 == l_cpf_env) ? 2 :
                             ( (3 == l_cpf_env) ? ( (l_k > 23) ? 1 : ((l_k >= 16) ? 2 : 0) ) : 0 ) );
  unsigned int l_p, l_s;
  for ( l_p = 0; l_p < io_plan->n_pass; ++l_p ) {
    for ( l_s = 0; l_s < io_plan->pass[l_p].n_mseg; ++l_s ) {
      libxsmm_x86_rb_mseg* l_seg = &(io_plan->pass[l_p].mseg[l_s]);
      const unsigned int l_accs = LIBXSMM_UPDIV( l_seg->m_block, l_vlen ) * io_plan->pass[l_p].n_block;
      if ( (l_acck != 0) && (l_seg->m_block <= l_vlen) ) l_seg->layout = LIBXSMM_X86_RB_LAYOUT_ACCK;
      /* the extra add per accumulator costs throughput-bound tiles at small K (LNL-P K=4, >= 8 accs: down to 0.83x) */
      l_seg->clate = ( (l_clate != 0) && ((l_accs < 8) || (l_k >= 16)) ) ? 1 : 0;
      l_seg->c_prefetch = l_cpf;
    }
  }
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_x86_rb_prefetch_C( libxsmm_generated_code*            io_generated_code,
                                                                  const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                  const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                  const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                  unsigned int                       i_m_blocking,
                                                                  unsigned int                       i_n_blocking,
                                                                  int                                i_offset ) {
  const unsigned int l_bytes = i_m_blocking * i_micro_kernel_config->datatype_size_out;
  unsigned int l_n, l_off;
  for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
    for ( l_off = 0; l_off < l_bytes; l_off += 64 ) {
      libxsmm_x86_instruction_prefetch( io_generated_code, LIBXSMM_X86_INSTR_PREFETCHT0, i_gp_reg_mapping->gp_reg_c, LIBXSMM_X86_GP_REG_UNDEF, 0,
                                        (int)((l_n * i_xgemm_desc->ldc * i_micro_kernel_config->datatype_size_out) + l_off) + i_offset );
    }
  }
}

LIBXSMM_API_INTERN unsigned int libxsmm_generator_gemm_x86_rb_plan_create( libxsmm_x86_rb_plan*               o_plan,
                                                                           const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                           const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                           const libxsmm_gemm_descriptor*     i_xgemm_desc_orig,
                                                                           unsigned int                       i_arch,
                                                                           const unsigned int                 i_n_N[2],
                                                                           const unsigned int                 i_n_n[2] ) {
  const char *const l_env = getenv("LIBXSMM_X86_GEMM_REGBLOCK");
  const char *const l_env_plan = getenv("LIBXSMM_X86_GEMM_RB_PLAN");
  const unsigned int l_m = (unsigned int)i_xgemm_desc->m;
  const unsigned int l_vlen = i_micro_kernel_config->vector_length;
  libxsmm_x86_rb_uarch l_uarchs[LIBXSMM_X86_RB_MAX_UARCH];
  const libxsmm_x86_rb_uarch* l_uarch = &l_uarchs[0];
  libxsmm_x86_rb_plan l_legacy, l_tmp;
  double l_legacy_cost[LIBXSMM_X86_RB_MAX_UARCH];
  libxsmm_x86_rb_strip l_best[2], l_cand[2];
  unsigned int l_n_best = 0, l_mv, l_max_vecs, l_n_uarch, l_u, l_t;
  double l_best_score = -1.0;

  /* empty C: no N passes (the emitter expects at least one M segment per pass, the planner a non-zero N) */
  if ( (0 == i_xgemm_desc->m) || (0 == i_xgemm_desc->n) ) {
    memset( o_plan, 0, sizeof(*o_plan) );
    return 0;
  }

  /* SSE/AVX only on request (LIBXSMM_X86_GEMM_REGBLOCK=1) until their models are fitted; K=0 has no K loop to optimize */
  if ( ((NULL != l_env) && (0 == atoi(l_env))) || ((NULL == l_env) && (i_arch < LIBXSMM_X86_AVX2)) || (l_vlen == 0) || (0 == i_xgemm_desc->k) ||
       (libxsmm_generator_gemm_x86_rb_is_applicable( i_micro_kernel_config, i_xgemm_desc, i_xgemm_desc_orig, i_arch ) == 0) ) {
    return libxsmm_generator_gemm_x86_rb_plan_legacy( o_plan, i_micro_kernel_config, i_xgemm_desc, i_arch, i_n_N, i_n_n );
  }
  l_n_uarch = libxsmm_generator_gemm_x86_rb_get_uarch( i_arch, l_uarchs );
  l_max_vecs = l_uarch->max_vecs;
  if ( (LIBXSMM_X86_RB_ISA_SSE == l_uarch->isa) && (LIBXSMM_DATATYPE_F32 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) ) {
    for ( l_u = 0; l_u < l_n_uarch; ++l_u ) l_uarchs[l_u].b_shuf = 1.0;
  }

  /* forced plan "<rows>x<n>[,<n>]": main blocks of <rows> rows with N block <n>, optional N block of the leftover strip */
  if ( NULL != l_env_plan ) {
    unsigned int l_rows = 0, l_n0 = 0, l_n1 = 0;
    const int l_nargs = sscanf( l_env_plan, "%ux%u,%u", &l_rows, &l_n0, &l_n1 );
    /* blocks of rows % vlen != 0 shift the following tiles off the alignment of aligned A/C moves */
    const unsigned int l_aligned = ( (l_rows >= l_m) || (0 == (l_rows % l_vlen)) ||
                                     (0 == (i_xgemm_desc->flags & (LIBXSMM_GEMM_FLAG_ALIGN_A | LIBXSMM_GEMM_FLAG_ALIGN_C))) ) ? 1 : 0;
    if ( (l_nargs >= 2) && (l_rows > 0) && (0 != l_aligned) ) {
      l_n_best = libxsmm_generator_gemm_x86_rb_make_strips( l_m, l_vlen, l_rows, l_max_vecs, l_best );
      if ( l_n_best > 0 ) {
        unsigned int l_s, l_ok = 1;
        for ( l_s = 0; l_s < l_n_best; ++l_s ) {
          const unsigned int l_m_vecs = LIBXSMM_UPDIV( l_best[l_s].m_block, l_vlen );
          const unsigned int l_n_legacy = libxsmm_generator_gemm_x86_rb_n_max( l_uarch, l_m_vecs, LIBXSMM_X86_RB_LAYOUT_LEGACY );
          const unsigned int l_n_areg = libxsmm_generator_gemm_x86_rb_n_max( l_uarch, l_m_vecs, LIBXSMM_X86_RB_LAYOUT_AREG );
          const unsigned int l_n_req = ( (l_best[l_s].m_block == l_rows) || (l_nargs < 3) ) ? l_n0 : l_n1;
          if ( (l_n_legacy == 0) && (l_n_areg == 0) ) l_ok = 0;
          l_best[l_s].layout = ( (l_n_req > l_n_legacy) && (l_n_areg > l_n_legacy) ) ? LIBXSMM_X86_RB_LAYOUT_AREG : LIBXSMM_X86_RB_LAYOUT_LEGACY;
          l_best[l_s].n_cap = LIBXSMM_MAX( 1, LIBXSMM_MIN( l_n_req, ( LIBXSMM_X86_RB_LAYOUT_AREG == l_best[l_s].layout ) ? l_n_areg : l_n_legacy ) );
        }
        if ( l_ok != 0 ) {
          const unsigned int l_err = libxsmm_generator_gemm_x86_rb_plan_from_strips( o_plan, i_xgemm_desc, l_vlen, l_best, l_n_best );
          if ( 0 == l_err ) libxsmm_generator_gemm_x86_rb_plan_kopts( o_plan, l_uarch, i_micro_kernel_config, i_xgemm_desc );
          return l_err;
        }
      }
    }
  }

  if ( libxsmm_generator_gemm_x86_rb_plan_legacy( &l_legacy, i_micro_kernel_config, i_xgemm_desc, i_arch, i_n_N, i_n_n ) != 0 ) {
    return libxsmm_generator_gemm_x86_rb_plan_legacy( o_plan, i_micro_kernel_config, i_xgemm_desc, i_arch, i_n_N, i_n_n );
  }
  for ( l_t = 0; l_t < l_n_uarch; ++l_t ) {
    l_legacy_cost[l_t] = libxsmm_generator_gemm_x86_rb_plan_cost( &l_uarchs[l_t], i_xgemm_desc, l_vlen, &l_legacy );
  }
  /* candidates are scored with the accumulator sets kopts will emit, the legacy estimate above without (planner-off code) */
  for ( l_t = 0; l_t < l_n_uarch; ++l_t ) {
    l_uarchs[l_t].acck = libxsmm_generator_gemm_x86_rb_acck_on( &l_uarchs[l_t], (unsigned int)i_xgemm_desc->k );
  }
  /* candidates are optimal for one of the core models; the score is the worst ratio to the historic plan over all
     core types the code may run on (hybrid parts) */
  for ( l_u = 0; l_u < l_n_uarch; ++l_u ) {
    for ( l_mv = 1; l_mv <= l_max_vecs; ++l_mv ) {
      const unsigned int l_n_cand = libxsmm_generator_gemm_x86_rb_make_strips( l_m, l_vlen, l_mv * l_vlen, l_max_vecs, l_cand );
      double l_score = 0.0;
      unsigned int l_s;
      if ( (l_n_cand == 0) || (libxsmm_generator_gemm_x86_rb_n_max( &l_uarchs[l_u], l_mv, LIBXSMM_X86_RB_LAYOUT_LEGACY ) == 0) ) continue;
      /* K=1: single-vector AVX-512 strips load every B element once per FMA (BR16 9x23x1, 15x28x1: Zen5 0.74x, EMR 0.94x) */
      if ( (1 == l_mv) && (l_m > l_vlen) && (1 == i_xgemm_desc->k) &&
           ((LIBXSMM_X86_RB_ISA_VL512 == l_uarch->isa) || (LIBXSMM_X86_RB_ISA_VL256 == l_uarch->isa)) ) continue;
      for ( l_s = 0; l_s < l_n_cand; ++l_s ) {
        libxsmm_generator_gemm_x86_rb_strip_best_n( &l_uarchs[l_u], i_xgemm_desc, l_vlen, &(l_cand[l_s]) );
      }
      if ( libxsmm_generator_gemm_x86_rb_plan_from_strips( &l_tmp, i_xgemm_desc, l_vlen, l_cand, l_n_cand ) != 0 ) continue;
      for ( l_t = 0; l_t < l_n_uarch; ++l_t ) {
        /* a zero-cost legacy estimate (no work modeled) gives no reason to change the plan */
        const double l_cost = libxsmm_generator_gemm_x86_rb_plan_cost( &l_uarchs[l_t], i_xgemm_desc, l_vlen, &l_tmp );
        const double l_ratio = ( l_legacy_cost[l_t] > 0.0 ) ? (l_cost / l_legacy_cost[l_t]) : 1.0;
        l_score = LIBXSMM_MAX( l_score, l_ratio );
      }
      if ( (l_best_score < 0.0) || (l_score < l_best_score) ) {
        l_best_score = l_score;
        l_n_best = l_n_cand;
        l_best[0] = l_cand[0];
        if ( l_n_cand > 1 ) l_best[1] = l_cand[1];
      }
    }
  }
  /* keep the historic code unless the models predict a clear gain on all core types */
  if ( (l_n_best == 0) || (l_best_score >= 0.95) ) {
    *o_plan = l_legacy;
  } else if ( libxsmm_generator_gemm_x86_rb_plan_from_strips( o_plan, i_xgemm_desc, l_vlen, l_best, l_n_best ) != 0 ) {
    return LIBXSMM_ERR_N_BLOCK;
  }
  libxsmm_generator_gemm_x86_rb_plan_kopts( o_plan, l_uarch, i_micro_kernel_config, i_xgemm_desc );
  return 0;
}


LIBXSMM_API_INTERN void libxsmm_generator_gemm_x86_rb_plan_print( const libxsmm_x86_rb_plan*     i_plan,
                                                                  const libxsmm_gemm_descriptor* i_xgemm_desc,
                                                                  unsigned int                   i_arch ) {
  const char *const l_env = getenv("LIBXSMM_X86_GEMM_RB_VERBOSE");
  unsigned int l_p, l_s;
  if ( (NULL == l_env) || (0 == atoi(l_env)) ) {
    return;
  }
  fprintf( stderr, "LIBXSMM_X86_GEMM_RB: arch=%u M=%u N=%u K=%u:", i_arch,
           (unsigned int)i_xgemm_desc->m, (unsigned int)i_xgemm_desc->n, (unsigned int)i_xgemm_desc->k );
  for ( l_p = 0; l_p < i_plan->n_pass; ++l_p ) {
    const libxsmm_x86_rb_npass* l_pass = &(i_plan->pass[l_p]);
    fprintf( stderr, " [n %u+%u/%u:", l_pass->n_off, l_pass->n_range, l_pass->n_block );
    for ( l_s = 0; l_s < l_pass->n_mseg; ++l_s ) {
      fprintf( stderr, " m %u+%u/%u%s%s%s%s%s", l_pass->mseg[l_s].m_off, l_pass->mseg[l_s].m_range,
               l_pass->mseg[l_s].m_block, (0 != l_pass->mseg[l_s].use_mask) ? "m" : "",
               (LIBXSMM_X86_RB_LAYOUT_AREG == l_pass->mseg[l_s].layout) ? "a" : "",
               (LIBXSMM_X86_RB_LAYOUT_ACCK == l_pass->mseg[l_s].layout) ? "k" : "",
               (0 != l_pass->mseg[l_s].clate) ? "c" : "", (1 == l_pass->mseg[l_s].c_prefetch) ? "p" : ((2 == l_pass->mseg[l_s].c_prefetch) ? "q" : "") );
    }
    fprintf( stderr, "]" );
  }
  fprintf( stderr, "\n" );
}
