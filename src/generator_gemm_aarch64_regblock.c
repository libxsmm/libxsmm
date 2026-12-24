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
#include "generator_gemm_aarch64_regblock.h"
#include "generator_aarch64_instructions.h"
#include "generator_gemm_common_aarch64.h"
#include "generator_gemm_aarch64.h"
#include "generator_common_aarch64.h"


LIBXSMM_API_INTERN unsigned int libxsmm_generator_gemm_aarch64_rb_is_asimd( unsigned int i_arch ) {
  return ( (i_arch == LIBXSMM_AARCH64_V81) || (i_arch == LIBXSMM_AARCH64_V82) || (i_arch == LIBXSMM_AARCH64_APPL_M1) ||
           (i_arch == LIBXSMM_AARCH64_APPL_M4) ) ? 1 : 0;
}


LIBXSMM_API_INTERN void libxsmm_generator_gemm_aarch64_rb_move_ptrs( libxsmm_generated_code*            io_generated_code,
                                                                     const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                     const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                     const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                     unsigned int                       i_a_vnni_factor,
                                                                     int                                i_rows,
                                                                     int                                i_cols ) {
  long long l_ptr[3];
  unsigned int l_reg[3];
  unsigned int l_i;
  l_ptr[0] = (long long)i_rows * i_micro_kernel_config->datatype_size_in * i_a_vnni_factor;
  l_ptr[1] = (long long)i_cols * i_xgemm_desc->ldb * i_micro_kernel_config->datatype_size_in;
  l_ptr[2] = ((long long)i_rows + (long long)i_cols * i_xgemm_desc->ldc) * i_micro_kernel_config->datatype_size_out;
  l_reg[0] = i_gp_reg_mapping->gp_reg_a;
  l_reg[1] = i_gp_reg_mapping->gp_reg_b;
  l_reg[2] = i_gp_reg_mapping->gp_reg_c;
  for ( l_i = 0; l_i < 3; ++l_i ) {
    if ( 0 != l_ptr[l_i] ) {
      libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code, (0 < l_ptr[l_i]) ? LIBXSMM_AARCH64_INSTR_GP_META_ADD : LIBXSMM_AARCH64_INSTR_GP_META_SUB,
                                                     l_reg[l_i], i_gp_reg_mapping->gp_reg_help_0, l_reg[l_i], (0 < l_ptr[l_i]) ? l_ptr[l_i] : -l_ptr[l_i] );
    }
  }
}


/* historic blocking: M blocks of get_initial_m_blocking/update_m_blocking (MMLA: 16/32 rows), N blocks of setup_n_blocking */
LIBXSMM_API_INTERN unsigned int libxsmm_generator_gemm_aarch64_rb_plan_legacy( libxsmm_generated_code*        io_generated_code,
                                                                               libxsmm_micro_kernel_config*   io_micro_kernel_config,
                                                                               const libxsmm_gemm_descriptor* i_xgemm_desc,
                                                                               const libxsmm_gemm_descriptor* i_xgemm_desc_opa,
                                                                               const unsigned int             i_n_N[2],
                                                                               const unsigned int             i_n_n[2],
                                                                               unsigned int                   i_use_mmla,
                                                                               libxsmm_aarch64_rb_plan*       o_plan ) {
  const unsigned int l_arch = io_generated_code->arch;
  const unsigned int l_m = (unsigned int)i_xgemm_desc_opa->m;
  const unsigned int l_n = (unsigned int)i_xgemm_desc_opa->n;
  libxsmm_aarch64_rb_npass l_pass;
  unsigned int l_m_blocking, l_m_done = 0, l_n_done = 0, l_i = 0;

  memset( o_plan, 0, sizeof(*o_plan) );
  memset( &l_pass, 0, sizeof(l_pass) );
  if ( 0 == l_n ) {
    return 0;
  }
  l_m_blocking = libxsmm_generator_gemm_aarch64_get_initial_m_blocking( io_micro_kernel_config, i_xgemm_desc, l_arch );
  if ( 0 != i_use_mmla ) {
    l_m_blocking = ( (l_arch <= LIBXSMM_AARCH64_NEOV2) || (l_arch == LIBXSMM_AARCH64_APPL_M4) ) ? 16 : 32;
  }
  while ( l_m_done != l_m ) {
    const unsigned int l_m_done_old = l_m_done;
    if ( 0 == l_m_blocking ) {
      return LIBXSMM_ERR_M_BLOCK;
    }
    l_m_done += ((l_m - l_m_done_old) / l_m_blocking) * l_m_blocking;
    if ( (l_m_done != l_m_done_old) && (l_m_done > 0) ) {
      if ( l_pass.n_mseg == LIBXSMM_AARCH64_RB_MAX_MSEGS ) {
        return LIBXSMM_ERR_M_BLOCK;
      }
      l_pass.mseg[l_pass.n_mseg].m_off = l_m_done_old;
      l_pass.mseg[l_pass.n_mseg].m_range = l_m_done - l_m_done_old;
      l_pass.mseg[l_pass.n_mseg].m_block = l_m_blocking;
      ++l_pass.n_mseg;
    }
    l_m_blocking = libxsmm_generator_gemm_aarch64_update_m_blocking( io_micro_kernel_config, i_xgemm_desc_opa, l_arch, l_m_blocking );
  }
  while ( l_n_done != l_n ) {
    if ( (l_i == 2) || (0 == i_n_N[l_i]) || (0 == i_n_n[l_i]) ) {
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


/* microkernel of the GEMM (as selected by libxsmm_generator_gemm_aarch64_kloop) and its register formula and costs */
LIBXSMM_API_INTERN void libxsmm_generator_gemm_aarch64_rb_get_kcaps( unsigned int                       i_arch,
                                                                     const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                     const libxsmm_gemm_descriptor*     i_xgemm_desc_opa,
                                                                     unsigned int                       i_use_mmla,
                                                                     libxsmm_aarch64_rb_kcaps*          o_kcaps ) {
  const libxsmm_datatype l_ab = (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc_opa->datatype );
  const libxsmm_datatype l_c = (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc_opa->datatype );
  const unsigned int l_asimd = libxsmm_generator_gemm_aarch64_rb_is_asimd( i_arch );
  const unsigned int l_sve = ( (i_arch >= LIBXSMM_AARCH64_SVE128) && (i_arch < LIBXSMM_AARCH64_APPL_M4) ) ? 1 : 0;
  const unsigned int l_vnni_a = ( 0 != (i_xgemm_desc_opa->flags & LIBXSMM_GEMM_FLAG_VNNI_A) ) ? 1 : 0;
  const unsigned int l_vlen = i_micro_kernel_config->vector_length;
  const unsigned int l_size = i_micro_kernel_config->datatype_size_in;

  memset( o_kcaps, 0, sizeof(*o_kcaps) );
  o_kcaps->kind = LIBXSMM_AARCH64_RB_KIND_GREEDY;
  o_kcaps->r_total = 32; o_kcaps->r_mn = 1; o_kcaps->r_m = 1;
  o_kcaps->k_pack = 1; o_kcaps->m_unit = l_vlen; o_kcaps->n_hard = 30;
  o_kcaps->u_mn = 1.0;
  if ( 0 == l_vlen ) return;

/* B broadcast from memory into one register, m A registers; historic code: one pointer increment per load (chain) */
#define LIBXSMM_AARCH64_RB_SVE_CAPS(KPACK) do { \
    o_kcaps->kind = LIBXSMM_AARCH64_RB_KIND_SVE; o_kcaps->k_pack = (KPACK); o_kcaps->r_c = 1; o_kcaps->max_vecs = 8; \
    o_kcaps->l_m = 1.0; o_kcaps->l_n = 1.0; o_kcaps->u_m = 1.0; o_kcaps->u_n = 1.0; o_kcaps->c_m = 1.0; o_kcaps->c_n = 1.0; \
    o_kcaps->i_m = 0.0; o_kcaps->i_n = 1.0; o_kcaps->ci_m = 0.0; \
  } while (0)
/* BFMMLA/SMMLA (register map packed by the planner: B 0..2p-1, A pair, accumulators 2 per A register pair and column pair;
   A and B addressed without increment chains); the tile time is the sum of per-core costs (uarch mmla_acc/m/n) */
#define LIBXSMM_AARCH64_RB_MMLA_CAPS(KPACK) do { \
    o_kcaps->kind = LIBXSMM_AARCH64_RB_KIND_MMLA; o_kcaps->k_pack = (KPACK); o_kcaps->max_vecs = 4; o_kcaps->n_hard = 14; \
    o_kcaps->m_unit = ( (i_arch == LIBXSMM_AARCH64_SVE256) || (i_arch == LIBXSMM_AARCH64_NEOV1) ) ? 8 : 4; \
    o_kcaps->l_m = 2.0; o_kcaps->l_n = 1.0; o_kcaps->u_n = 1.5; \
    o_kcaps->u_mn = 0.5; \
  } while (0)
  if ( ((LIBXSMM_DATATYPE_F32 == l_ab) || (LIBXSMM_DATATYPE_F64 == l_ab)) && (l_ab == l_c) &&
       (l_ab == (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_COMP_PREC( i_xgemm_desc_opa->datatype )) && (0 == l_vnni_a) ) {
    if ( 0 != l_asimd ) {
      /* FMLA by element: n B registers (K values of a column, reloaded every 4 (F32) or 2 (F64) K), m A registers;
         C is loaded/stored with LD1/ST1 of at most 4 registers; the B offsets of more than 6 columns (one ALU op
         per column) are hidden for F64 (Grace F64 2x18x98: 9 columns 1.2x faster than 6; F32 without them lost 3%) */
      o_kcaps->kind = LIBXSMM_AARCH64_RB_KIND_ASIMD;
      o_kcaps->r_n = 1; o_kcaps->max_vecs = 4;
      o_kcaps->l_m = 1.0; o_kcaps->l_n = (8 == l_size) ? 0.5 : 0.25;
      o_kcaps->u_m = 0.25; o_kcaps->u_n = (8 == l_size) ? 0.0 : 0.25;
    } else if ( 0 != l_sve ) {
      LIBXSMM_AARCH64_RB_SVE_CAPS( 1 );
    }
    o_kcaps->a_bytes = (double)l_size;
  } else if ( (LIBXSMM_DATATYPE_BF16 == l_ab) && (0 != l_vnni_a) && (0 != l_sve) &&
              ((LIBXSMM_DATATYPE_F32 == l_c) || (LIBXSMM_DATATYPE_BF16 == l_c)) ) {
    if ( 0 != i_use_mmla ) {
      LIBXSMM_AARCH64_RB_MMLA_CAPS( 4 );
      if ( 0 == libxsmm_generator_gemm_aarch64_bfmmla_iaddr( i_arch ) ) {
        /* historic pointer increments (Neoverse V2 r0p0, see the kernel); dropping their cost lost 11% (Grace) */
        o_kcaps->u_m = 1.0; o_kcaps->c_m = 1.0; o_kcaps->c_n = 1.0;
      }
    } else {
      /* BFDOT on VNNI2 A */
      LIBXSMM_AARCH64_RB_SVE_CAPS( 2 );
    }
    o_kcaps->a_bytes = 2.0 * o_kcaps->k_pack;
  } else if ( (LIBXSMM_DATATYPE_I8 == l_ab) && (0 != l_vnni_a) && (LIBXSMM_DATATYPE_I32 == l_c) ) {
    if ( (0 != i_use_mmla) && (0 != l_sve) ) {
      LIBXSMM_AARCH64_RB_MMLA_CAPS( 8 );
    } else if ( (0 == i_use_mmla) && (0 != l_sve) ) {
      LIBXSMM_AARCH64_RB_SVE_CAPS( 4 );
    } else if ( (0 == i_use_mmla) && (0 != l_asimd) ) {
      /* SDOT/UDOT/USDOT: B broadcast (LD1R) into v0, A (post-increment loads) in v1..vm, without I8MM a mixed-sign
         product is emulated (0x80 constant and a temporary after the A registers, extra SDOT/SUB per column or vector) */
      const unsigned int l_emu = libxsmm_generator_gemm_aarch64_asimd_i8dot_emu( i_arch, i_xgemm_desc_opa );
      o_kcaps->kind = LIBXSMM_AARCH64_RB_KIND_ADOT;
      o_kcaps->k_pack = 4; o_kcaps->r_c = 1 + ( (0 != l_emu) ? 2 : 0 ); o_kcaps->max_vecs = 4;
      o_kcaps->l_m = 1.0; o_kcaps->l_n = 1.0; o_kcaps->c_m = 1.0; o_kcaps->c_n = 1.0; o_kcaps->ci_m = 1.0; o_kcaps->i_n = 1.0;
      if ( 1 == l_emu ) { o_kcaps->u_mn = 2.0; o_kcaps->u_m = 1.0; o_kcaps->u_n = 2.0; o_kcaps->i_m = 1.0; o_kcaps->i_n = 3.0; }
      if ( 2 == l_emu ) { o_kcaps->u_mn = 2.0; o_kcaps->u_m = 2.0; o_kcaps->u_n = 1.0; o_kcaps->i_m = 2.0; o_kcaps->i_n = 2.0; }
    }
    o_kcaps->a_bytes = (double)o_kcaps->k_pack;
  }
#undef LIBXSMM_AARCH64_RB_SVE_CAPS
#undef LIBXSMM_AARCH64_RB_MMLA_CAPS
}


/* core models, effective values fitted to tile sweeps (samples/xgemm/perf_regression/tile_sweep_a64.sh, K=16):
   Apple M1/M4 (also generic ASIMD), Neoverse V2 (Grace; SVE128 and the ASIMD code of F32/F64) and Neoverse V1
   (SVE256; also SVE512, which uses the SVE256 blocking) */
LIBXSMM_API_INTERN void libxsmm_generator_gemm_aarch64_rb_get_uarch( unsigned int i_model_arch, libxsmm_aarch64_rb_uarch* o_uarch ) {
  memset( o_uarch, 0, sizeof(*o_uarch) );
  /* Neoverse V2: 4x128-bit FMA, accumulator forwarding (2.25 cycles per dependent step), 2 loads per cycle, 64 KB L1 */
  o_uarch->fma_ipc = 4.0; o_uarch->fma_lat = 2.25; o_uarch->add_lat = 1.0; o_uarch->ld_ipc = 2.0; o_uarch->width = 5.0;
  /* MMLA tiles (cycles per K step, sum of MMLAs, B zips and A loads); Grace tile fits (BFMMLA 0.37 per accumulator,
     4.4 cycles latency, 0.22 per column) chose 12+6 instead of 16+2 rows (BF16 18x15x68 0.83x): kept the V1-like set */
  o_uarch->mmla_acc = 0.25; o_uarch->mmla_m = 1.05; o_uarch->mmla_n = 0.385; o_uarch->mmla_lat = 5.0;
  o_uarch->ld_l2 = 1.0; o_uarch->l1_total = 65536.0;
  o_uarch->c_per_acc = 1.5; o_uarch->tile_const = 15.0; o_uarch->mask_ops = 2.0;
  o_uarch->l1_bytes = 49152.0; o_uarch->a_l2 = 4.0; o_uarch->br_const = 3.0; o_uarch->line = 64.0;
  if ( (i_model_arch == LIBXSMM_AARCH64_APPL_M1) || (i_model_arch == LIBXSMM_AARCH64_APPL_M4) ) {
    /* Apple Firestorm/M4 P-core: 4x128-bit FMA with 4 cycles latency (16 accumulators), 128 KB L1 */
    o_uarch->fma_lat = 4.0; o_uarch->ld_ipc = 1.5; o_uarch->width = 5.0;
    o_uarch->l1_bytes = 98304.0; o_uarch->l1_total = 131072.0; o_uarch->line = 128.0; o_uarch->a_l2 = 3.0;
  } else if ( (i_model_arch == LIBXSMM_AARCH64_SVE256) || (i_model_arch == LIBXSMM_AARCH64_NEOV1) ||
              (i_model_arch == LIBXSMM_AARCH64_SVE512) || (i_model_arch == LIBXSMM_AARCH64_A64FX) ) {
    /* Neoverse V1: 2x256-bit FMA, broadcast loads ~1.5 per cycle (0.7 from L2); A re-streamed from L2 per N block
       (F64 84x5x15 with 7-vector M blocks and two N blocks 0.6x) */
    o_uarch->fma_ipc = 2.0; o_uarch->fma_lat = 2.5; o_uarch->ld_ipc = 1.5; o_uarch->ld_l2 = 0.7; o_uarch->width = 5.0;
    /* V1 MMLA tiles (BF16 and I8): 0.39 per accumulator, 0.85 per A unit, 0.33 per column */
    o_uarch->mmla_acc = 0.39; o_uarch->mmla_m = 0.85; o_uarch->mmla_n = 0.33; o_uarch->mmla_lat = 3.0;
    o_uarch->a_l2 = 5.0;
  }
}


/* largest N block of a block of i_m units */
LIBXSMM_API_INTERN unsigned int libxsmm_generator_gemm_aarch64_rb_n_max( const libxsmm_aarch64_rb_kcaps* i_kcaps, unsigned int i_m ) {
  unsigned int l_n = i_kcaps->n_hard;
  if ( (0 == i_m) || (i_m > i_kcaps->max_vecs) ) return 0;
  if ( LIBXSMM_AARCH64_RB_KIND_MMLA == i_kcaps->kind ) {
    /* p column pairs: 2p B registers, two A registers, 2*m*p accumulators */
    while ( (l_n > 0) && (2 * LIBXSMM_UPDIV( l_n, 2 ) * (1 + i_m) + 2 > i_kcaps->r_total) ) --l_n;
    return l_n;
  }
  while ( (l_n > 0) && ((i_kcaps->r_mn * i_m * l_n) + (i_kcaps->r_m * i_m) + (i_kcaps->r_n * l_n) + i_kcaps->r_c > i_kcaps->r_total) ) {
    --l_n;
  }
  return l_n;
}


LIBXSMM_API_INTERN double libxsmm_generator_gemm_aarch64_rb_batches( const libxsmm_gemm_descriptor* i_xgemm_desc ) {
  return ( 0 != (i_xgemm_desc->flags & (LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE | LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS |
                                        LIBXSMM_GEMM_FLAG_BATCH_REDUCE_OFFSET)) ) ? 16.0 : 1.0;
}


/* cache lines of A per microkernel step that a tile of i_m_block rows streams from L2; 0 if A (all batches) stays in L1 */
LIBXSMM_API_INTERN double libxsmm_generator_gemm_aarch64_rb_a_lines( const libxsmm_aarch64_rb_uarch* i_uarch,
                                                                     const libxsmm_aarch64_rb_kcaps* i_kcaps,
                                                                     const libxsmm_gemm_descriptor*  i_xgemm_desc,
                                                                     unsigned int                    i_m_block,
                                                                     unsigned int                    i_n ) {
  const double l_col = (double)i_xgemm_desc->lda * i_kcaps->a_bytes; /* bytes of A per microkernel step */
  const double l_bytes = (double)i_m_block * i_kcaps->a_bytes;
  /* MMLA: no one-line floor (BF16 37x2x92: 32+5 rows 1.2x faster than 24+13) */
  const double l_floor = ( (i_n > 1) && (LIBXSMM_AARCH64_RB_KIND_MMLA != i_kcaps->kind) ) ? 1.0 : 0.0;
  if ( l_col / (double)i_kcaps->k_pack * (double)i_xgemm_desc->k * libxsmm_generator_gemm_aarch64_rb_batches( i_xgemm_desc ) <= i_uarch->l1_bytes ) return 0.0;
  return LIBXSMM_MIN( LIBXSMM_MAX( l_floor, l_bytes / i_uarch->line ), l_col / i_uarch->line );
}


LIBXSMM_API_INTERN double libxsmm_generator_gemm_aarch64_rb_tile_cost( const libxsmm_aarch64_rb_uarch* i_uarch,
                                                                       const libxsmm_aarch64_rb_kcaps* i_kcaps,
                                                                       const libxsmm_gemm_descriptor*  i_xgemm_desc,
                                                                       unsigned int                    i_m_block,
                                                                       unsigned int                    i_n,
                                                                       unsigned int                    i_layout,
                                                                       unsigned int                    i_m_tiles ) {
  const unsigned int l_m = LIBXSMM_UPDIV( i_m_block, i_kcaps->m_unit );
  const unsigned int l_mask = ( 0 != (i_m_block % i_kcaps->m_unit) ) ? 1 : 0;
  const unsigned int l_iaddr = ( LIBXSMM_AARCH64_RB_LAYOUT_IADDR == i_layout ) ? 1 : 0;
  /* MMLA: one accumulator per A register pair and column pair */
  const double l_n = ( LIBXSMM_AARCH64_RB_KIND_MMLA == i_kcaps->kind ) ? (double)(2 * LIBXSMM_UPDIV( i_n, 2 )) : (double)i_n;
  const double l_accs = (double)l_m * l_n;
  const double l_steps = (double)LIBXSMM_UPDIV( LIBXSMM_MAX( (unsigned int)i_xgemm_desc->k, 1 ), i_kcaps->k_pack );
  const double l_batches = libxsmm_generator_gemm_aarch64_rb_batches( i_xgemm_desc );
  const double l_fma = i_kcaps->u_mn * l_accs;
  const double l_lds = i_kcaps->l_m * (double)l_m + i_kcaps->l_n * l_n;
  /* ASIMD: the B offsets of more than 6 columns are set per column */
  const double l_u_n = ( (LIBXSMM_AARCH64_RB_KIND_ASIMD == i_kcaps->kind) && (i_n <= 6) ) ? 0.0 : i_kcaps->u_n;
  const double l_other = ( 0 != l_iaddr ) ? (i_kcaps->i_m * (double)l_m + i_kcaps->i_n * l_n) : (i_kcaps->u_m * (double)l_m + l_u_n * l_n);
  const double l_chain = i_uarch->add_lat * ( ( 0 != l_iaddr ) ? (i_kcaps->ci_m * (double)l_m + 1.0) : (i_kcaps->c_m * (double)l_m + i_kcaps->c_n * l_n) );
  const double l_ops = l_fma + l_lds + l_other + 2.0 + ( (0 != l_mask) ? i_uarch->mask_ops : 0.0 );
  /* B is read again by every M tile: if A and B of all batches exceed L1, B comes from L2 and its loads are slower
     (V1 F32 32x15x96 BR16: 16-row tiles 0.68x, 8-row 0.44x of one 32-row tile) */
  const double l_ab_bytes = ((double)i_xgemm_desc->lda * (double)i_xgemm_desc->k + (double)i_xgemm_desc->ldb * (double)i_xgemm_desc->n) *
                            i_kcaps->a_bytes / (double)i_kcaps->k_pack * l_batches;
  const double l_ld_b = ( (1 < i_m_tiles) && (l_ab_bytes > i_uarch->l1_total) ) ? i_uarch->ld_l2 : i_uarch->ld_ipc;
  double l_t = ( LIBXSMM_AARCH64_RB_KIND_MMLA == i_kcaps->kind )
             ? (i_uarch->mmla_acc * l_accs + i_uarch->mmla_m * (double)l_m + i_uarch->mmla_n * l_n) : l_fma / i_uarch->fma_ipc;
  l_t = LIBXSMM_MAX( l_t, i_kcaps->l_m * (double)l_m / i_uarch->ld_ipc + i_kcaps->l_n * l_n / l_ld_b );
  l_t = LIBXSMM_MAX( l_t, (LIBXSMM_AARCH64_RB_KIND_MMLA == i_kcaps->kind) ? i_uarch->mmla_lat : i_uarch->fma_lat );
  l_t = LIBXSMM_MAX( l_t, l_chain );
  l_t = LIBXSMM_MAX( l_t, l_ops / i_uarch->width );
  l_t = LIBXSMM_MAX( l_t, libxsmm_generator_gemm_aarch64_rb_a_lines( i_uarch, i_kcaps, i_xgemm_desc, i_m_block, i_n ) * i_uarch->a_l2 );
  return l_batches * (l_steps * l_t + ((l_batches > 1.0) ? i_uarch->br_const : 0.0)) + i_uarch->c_per_acc * l_accs + i_uarch->tile_const;
}


/* M tiles that read each column of B: the tiles of the passes that start at column 0 (one per strip) */
LIBXSMM_API_INTERN unsigned int libxsmm_generator_gemm_aarch64_rb_plan_m_tiles( const libxsmm_aarch64_rb_plan* i_plan ) {
  unsigned int l_tiles = 0, l_p, l_s;
  for ( l_p = 0; l_p < i_plan->n_pass; ++l_p ) {
    if ( 0 != i_plan->pass[l_p].n_off ) continue;
    for ( l_s = 0; l_s < i_plan->pass[l_p].n_mseg; ++l_s ) {
      l_tiles += i_plan->pass[l_p].mseg[l_s].m_range / i_plan->pass[l_p].mseg[l_s].m_block;
    }
  }
  return l_tiles;
}


LIBXSMM_API_INTERN double libxsmm_generator_gemm_aarch64_rb_plan_cost( const libxsmm_aarch64_rb_uarch* i_uarch,
                                                                       const libxsmm_aarch64_rb_kcaps* i_kcaps,
                                                                       const libxsmm_gemm_descriptor*  i_xgemm_desc,
                                                                       const libxsmm_aarch64_rb_plan*  i_plan ) {
  const unsigned int l_m_tiles = libxsmm_generator_gemm_aarch64_rb_plan_m_tiles( i_plan );
  double l_cost = 0.0;
  unsigned int l_p, l_s;
  for ( l_p = 0; l_p < i_plan->n_pass; ++l_p ) {
    const libxsmm_aarch64_rb_npass* l_pass = &(i_plan->pass[l_p]);
    for ( l_s = 0; l_s < l_pass->n_mseg; ++l_s ) {
      const libxsmm_aarch64_rb_mseg* l_seg = &(l_pass->mseg[l_s]);
      l_cost += (double)(l_pass->n_range / l_pass->n_block) * (double)(l_seg->m_range / l_seg->m_block) *
        libxsmm_generator_gemm_aarch64_rb_tile_cost( i_uarch, i_kcaps, i_xgemm_desc, l_seg->m_block, l_pass->n_block, l_seg->layout, l_m_tiles );
    }
  }
  return l_cost;
}


/* N blocking of a strip with blocks of at most i_n_cap columns: equalized, or for BFMMLA/SMMLA (column pairs) blocks of
   i_n_cap columns and the remainder (V1 BF16 tiles of 7 columns take longer than of 8) */
LIBXSMM_API_INTERN void libxsmm_generator_gemm_aarch64_rb_n_blocking( unsigned int i_layout, unsigned int i_n, unsigned int i_n_cap,
                                                                      unsigned int o_N[2], unsigned int o_nb[2] ) {
  if ( (LIBXSMM_AARCH64_RB_LAYOUT_MMLA_PACK == i_layout) && (i_n_cap < i_n) ) {
    o_N[0] = (i_n / i_n_cap) * i_n_cap; o_nb[0] = i_n_cap;
    o_N[1] = i_n - o_N[0]; o_nb[1] = o_N[1];
  } else {
    libxsmm_compute_equalized_blocking( i_n, i_n_cap, &o_N[0], &o_nb[0], &o_N[1], &o_nb[1] );
  }
}


/* plan of up to two strips (rows [m_off, m_off+m_range) in blocks of m_block, N equalized with blocks of at most n_cap) */
LIBXSMM_API_INTERN unsigned int libxsmm_generator_gemm_aarch64_rb_plan_from_strips( libxsmm_aarch64_rb_plan*       o_plan,
                                                                                    const libxsmm_gemm_descriptor* i_xgemm_desc,
                                                                                    const unsigned int             i_strips[2][4],
                                                                                    unsigned int                   i_n_strips,
                                                                                    unsigned int                   i_layout ) {
  unsigned int l_s;
  memset( o_plan, 0, sizeof(*o_plan) );
  for ( l_s = 0; l_s < i_n_strips; ++l_s ) {
    unsigned int l_N[2] = { 0, 0 }, l_nb[2] = { 0, 0 }, l_p, l_n_done = 0;
    libxsmm_generator_gemm_aarch64_rb_n_blocking( i_layout, (unsigned int)i_xgemm_desc->n, i_strips[l_s][3], l_N, l_nb );
    for ( l_p = 0; l_p < 2; ++l_p ) {
      libxsmm_aarch64_rb_npass* l_pass;
      if ( 0 == l_N[l_p] ) continue;
      if ( o_plan->n_pass == LIBXSMM_AARCH64_RB_MAX_PASSES ) return LIBXSMM_ERR_N_BLOCK;
      l_pass = &(o_plan->pass[o_plan->n_pass++]);
      l_pass->n_off = l_n_done;
      l_pass->n_range = l_N[l_p];
      l_pass->n_block = l_nb[l_p];
      l_pass->n_mseg = 1;
      l_pass->mseg[0].m_off = i_strips[l_s][0];
      l_pass->mseg[0].m_range = i_strips[l_s][1];
      l_pass->mseg[0].m_block = i_strips[l_s][2];
      l_pass->mseg[0].layout = i_layout;
      l_n_done += l_N[l_p];
    }
  }
  return 0;
}


/* strips for main blocks of i_m_block rows plus one leftover block ({m_off, m_range, m_block, n_cap}); 0 if infeasible */
LIBXSMM_API_INTERN unsigned int libxsmm_generator_gemm_aarch64_rb_make_strips( const libxsmm_aarch64_rb_kcaps* i_kcaps, unsigned int i_m,
                                                                               unsigned int i_m_block, unsigned int o_strips[2][4] ) {
  const unsigned int l_q = i_m / i_m_block;
  const unsigned int l_r = i_m - l_q * i_m_block;
  unsigned int l_n_strips = 0;
  if ( (0 == i_m_block) || (LIBXSMM_UPDIV( i_m_block, i_kcaps->m_unit ) > i_kcaps->max_vecs) ) return 0;
  if ( l_q > 0 ) {
    o_strips[l_n_strips][0] = 0; o_strips[l_n_strips][1] = l_q * i_m_block; o_strips[l_n_strips][2] = i_m_block; o_strips[l_n_strips][3] = 0;
    ++l_n_strips;
  }
  if ( l_r > 0 ) {
    o_strips[l_n_strips][0] = l_q * i_m_block; o_strips[l_n_strips][1] = l_r; o_strips[l_n_strips][2] = l_r; o_strips[l_n_strips][3] = 0;
    ++l_n_strips;
  }
  return l_n_strips;
}


/* N cap of a strip with the lowest cost */
LIBXSMM_API_INTERN double libxsmm_generator_gemm_aarch64_rb_strip_best_n( const libxsmm_aarch64_rb_uarch* i_uarch,
                                                                          const libxsmm_aarch64_rb_kcaps* i_kcaps,
                                                                          const libxsmm_gemm_descriptor*  i_xgemm_desc,
                                                                          unsigned int                    i_layout,
                                                                          unsigned int                    i_m_tiles,
                                                                          unsigned int                    io_strip[4] ) {
  const unsigned int l_n_max = LIBXSMM_MIN( libxsmm_generator_gemm_aarch64_rb_n_max( i_kcaps, LIBXSMM_UPDIV( io_strip[2], i_kcaps->m_unit ) ),
                                            (unsigned int)i_xgemm_desc->n );
  double l_best = -1.0;
  unsigned int l_n;
  for ( l_n = 1; l_n <= l_n_max; ++l_n ) {
    unsigned int l_N[2] = { 0, 0 }, l_nb[2] = { 0, 0 };
    double l_cost;
    /* MMLA: column pairs (an odd block only as the remainder of N) */
    if ( (LIBXSMM_AARCH64_RB_LAYOUT_MMLA_PACK == i_layout) && (0 != (l_n & 1)) && (l_n < (unsigned int)i_xgemm_desc->n) ) continue;
    libxsmm_generator_gemm_aarch64_rb_n_blocking( i_layout, (unsigned int)i_xgemm_desc->n, l_n, l_N, l_nb );
    l_cost = (double)(io_strip[1] / io_strip[2]) * ( (double)(l_N[0] / l_nb[0]) * libxsmm_generator_gemm_aarch64_rb_tile_cost( i_uarch, i_kcaps, i_xgemm_desc, io_strip[2], l_nb[0], i_layout, i_m_tiles ) +
      ( (0 != l_nb[1]) ? (double)(l_N[1] / l_nb[1]) * libxsmm_generator_gemm_aarch64_rb_tile_cost( i_uarch, i_kcaps, i_xgemm_desc, io_strip[2], l_nb[1], i_layout, i_m_tiles ) : 0.0 ) );
    if ( (l_best < 0.0) || (l_cost < l_best) ) {
      l_best = l_cost;
      io_strip[3] = l_n;
    }
  }
  return l_best;
}


LIBXSMM_API_INTERN unsigned int libxsmm_generator_gemm_aarch64_rb_is_applicable( const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                 const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                 const libxsmm_gemm_descriptor*     i_xgemm_desc_opa ) {
  const unsigned int l_excl_flags = LIBXSMM_GEMM_FLAG_USE_XGEMM_EXT_ABI | LIBXSMM_GEMM_FLAG_VNNI_B | LIBXSMM_GEMM_FLAG_VNNI_C |
                                    LIBXSMM_GEMM_FLAG_TRANS_A | LIBXSMM_GEMM_FLAG_TRANS_B | LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS;
  if ( ((i_xgemm_desc->flags & l_excl_flags) != 0) || ((i_xgemm_desc_opa->flags & l_excl_flags) != 0) ) return 0;
  if ( (0 == i_xgemm_desc->m) || (0 == i_xgemm_desc->n) || (0 == i_xgemm_desc->k) ) return 0;
  if ( (i_xgemm_desc->m != i_xgemm_desc_opa->m) || (i_xgemm_desc->lda != i_xgemm_desc_opa->lda) || (i_xgemm_desc->ldb != i_xgemm_desc_opa->ldb) ) return 0;
  if ( libxsmm_is_runtime_set_ld_gemm( i_xgemm_desc ) != 0 ) return 0;
  if ( (0 != i_micro_kernel_config->vnni_format_C) || (0 != i_micro_kernel_config->fused_eltwise) ||
       (0 != i_micro_kernel_config->avnni_gemm_stack_alloc_tensors) || (0 != i_micro_kernel_config->atvnni_gemm_stack_alloc_tensors) ||
       (0 != i_micro_kernel_config->avnni_btrans_gemm_stack_alloc_tensors) || (0 != i_micro_kernel_config->atvnni_btrans_gemm_stack_alloc_tensors) ) return 0;
  return 1;
}


LIBXSMM_API_INTERN unsigned int libxsmm_generator_gemm_aarch64_rb_plan_create( libxsmm_generated_code*        io_generated_code,
                                                                               libxsmm_micro_kernel_config*   io_micro_kernel_config,
                                                                               const libxsmm_gemm_descriptor* i_xgemm_desc,
                                                                               const libxsmm_gemm_descriptor* i_xgemm_desc_opa,
                                                                               const unsigned int             i_n_N[2],
                                                                               const unsigned int             i_n_n[2],
                                                                               unsigned int                   i_use_mmla,
                                                                               unsigned int                   i_model_arch,
                                                                               libxsmm_aarch64_rb_plan*       o_plan ) {
  const char *const l_env = getenv("LIBXSMM_AARCH64_GEMM_REGBLOCK");
  const char *const l_env_plan = getenv("LIBXSMM_AARCH64_GEMM_RB_PLAN");
  const char *const l_env_verbose = getenv("LIBXSMM_AARCH64_GEMM_RB_VERBOSE");
  const int l_verbose = ( NULL != l_env_verbose ) ? atoi(l_env_verbose) : 0;
  const unsigned int l_m = (unsigned int)i_xgemm_desc_opa->m;
  libxsmm_aarch64_rb_kcaps l_kcaps;
  libxsmm_aarch64_rb_uarch l_uarch;
  libxsmm_aarch64_rb_plan l_tmp;
  unsigned int l_best[2][4], l_cand[2][4];
  unsigned int l_err, l_mv, l_n_best = 0, l_applicable, l_layout, l_p, l_s;
  double l_legacy_cost, l_best_score = -1.0;

  /* the applicability check reads the stack-transform flags of the configuration that plan_legacy re-initializes */
  l_applicable = libxsmm_generator_gemm_aarch64_rb_is_applicable( io_micro_kernel_config, i_xgemm_desc, i_xgemm_desc_opa );
  l_err = libxsmm_generator_gemm_aarch64_rb_plan_legacy( io_generated_code, io_micro_kernel_config, i_xgemm_desc, i_xgemm_desc_opa,
                                                         i_n_N, i_n_n, i_use_mmla, o_plan );
  if ( (0 != l_err) || (0 == l_applicable) || ((NULL != l_env) && (0 == atoi(l_env))) ) {
    return l_err;
  }
  libxsmm_generator_gemm_aarch64_rb_get_kcaps( io_generated_code->arch, io_micro_kernel_config, i_xgemm_desc_opa, i_use_mmla, &l_kcaps );
  if ( LIBXSMM_AARCH64_RB_KIND_GREEDY == l_kcaps.kind ) {
    return 0;
  }
  libxsmm_generator_gemm_aarch64_rb_get_uarch( i_model_arch, &l_uarch );
  /* the planner's code: B (and A) addresses without increment chains in the SVE and ASIMD dot kernels */
  l_layout = ( (LIBXSMM_AARCH64_RB_KIND_SVE == l_kcaps.kind) || (LIBXSMM_AARCH64_RB_KIND_ADOT == l_kcaps.kind) ) ?
             LIBXSMM_AARCH64_RB_LAYOUT_IADDR : ( (LIBXSMM_AARCH64_RB_KIND_MMLA == l_kcaps.kind) ? LIBXSMM_AARCH64_RB_LAYOUT_MMLA_PACK :
             LIBXSMM_AARCH64_RB_LAYOUT_LEGACY );

  /* forced plan "<rows>x<n>[,<n>]": main blocks of <rows> rows with N block <n>, optional N block of the leftover strip */
  if ( NULL != l_env_plan ) {
    unsigned int l_rows = 0, l_n0 = 0, l_n1 = 0;
    const int l_nargs = sscanf( l_env_plan, "%ux%u,%u", &l_rows, &l_n0, &l_n1 );
    /* main blocks must be whole units (masks are set up for M % unit) */
    if ( (l_nargs >= 2) && (l_rows > 0) && ((l_rows >= l_m) || (0 == (l_rows % l_kcaps.m_unit))) ) {
      const unsigned int l_n_strips = libxsmm_generator_gemm_aarch64_rb_make_strips( &l_kcaps, l_m, LIBXSMM_MIN( l_rows, l_m ), l_best );
      unsigned int l_ok = ( 0 < l_n_strips ) ? 1 : 0;
      for ( l_s = 0; l_s < l_n_strips; ++l_s ) {
        const unsigned int l_n_max = libxsmm_generator_gemm_aarch64_rb_n_max( &l_kcaps, LIBXSMM_UPDIV( l_best[l_s][2], l_kcaps.m_unit ) );
        const unsigned int l_n_req = ( (l_best[l_s][2] == LIBXSMM_MIN( l_rows, l_m )) || (l_nargs < 3) ) ? l_n0 : l_n1;
        if ( 0 == l_n_max ) l_ok = 0;
        l_best[l_s][3] = LIBXSMM_MAX( 1, LIBXSMM_MIN( l_n_req, l_n_max ) );
      }
      if ( 0 != l_ok ) {
        return libxsmm_generator_gemm_aarch64_rb_plan_from_strips( o_plan, i_xgemm_desc_opa, (const unsigned int (*)[4])l_best, l_n_strips, l_layout );
      }
    }
  }

  /* the historic plan is estimated with the historic code */
  l_legacy_cost = libxsmm_generator_gemm_aarch64_rb_plan_cost( &l_uarch, &l_kcaps, i_xgemm_desc_opa, o_plan );
  for ( l_mv = 1; l_mv <= l_kcaps.max_vecs; ++l_mv ) {
    const unsigned int l_n_cand = libxsmm_generator_gemm_aarch64_rb_make_strips( &l_kcaps, l_m, l_mv * l_kcaps.m_unit, l_cand );
    double l_cost;
    if ( 0 == l_n_cand ) continue;
    if ( (l_mv > 1) && ((l_mv - 1) * l_kcaps.m_unit >= l_m) ) break; /* the same single strip as a smaller block */
    for ( l_s = 0; l_s < l_n_cand; ++l_s ) {
      const unsigned int l_m_tiles = l_cand[0][1] / l_cand[0][2] + ( (1 < l_n_cand) ? 1 : 0 );
      libxsmm_generator_gemm_aarch64_rb_strip_best_n( &l_uarch, &l_kcaps, i_xgemm_desc_opa, l_layout, l_m_tiles, l_cand[l_s] );
      if ( 0 == l_cand[l_s][3] ) break;
    }
    if ( l_s != l_n_cand ) continue;
    if ( libxsmm_generator_gemm_aarch64_rb_plan_from_strips( &l_tmp, i_xgemm_desc_opa, (const unsigned int (*)[4])l_cand, l_n_cand, l_layout ) != 0 ) continue;
    l_cost = libxsmm_generator_gemm_aarch64_rb_plan_cost( &l_uarch, &l_kcaps, i_xgemm_desc_opa, &l_tmp );
    l_cost = ( l_legacy_cost > 0.0 ) ? (l_cost / l_legacy_cost) : 1.0;
    if ( 1 < l_verbose ) {
      fprintf( stderr, "LIBXSMM_AARCH64_GEMM_RB candidate: %u units, cost %.3f of %.1f, strips %ux%u %ux%u\n", l_mv, l_cost, l_legacy_cost,
               l_cand[0][2], l_cand[0][3], (1 < l_n_cand) ? l_cand[1][2] : 0, (1 < l_n_cand) ? l_cand[1][3] : 0 );
    }
    if ( (l_best_score < 0.0) || (l_cost < l_best_score) ) {
      l_best_score = l_cost;
      l_n_best = l_n_cand;
      memcpy( l_best, l_cand, sizeof(l_best) );
    }
  }
  /* keep the historic blocking unless the model predicts a clear gain */
  if ( (0 != l_n_best) && (l_best_score < 0.95) ) {
    return libxsmm_generator_gemm_aarch64_rb_plan_from_strips( o_plan, i_xgemm_desc_opa, (const unsigned int (*)[4])l_best, l_n_best, l_layout );
  }
  for ( l_p = 0; l_p < o_plan->n_pass; ++l_p ) {
    for ( l_s = 0; l_s < o_plan->pass[l_p].n_mseg; ++l_s ) o_plan->pass[l_p].mseg[l_s].layout = l_layout;
  }
  return 0;
}


LIBXSMM_API_INTERN void libxsmm_generator_gemm_aarch64_rb_plan_print( const libxsmm_aarch64_rb_plan* i_plan,
                                                                      const libxsmm_gemm_descriptor* i_xgemm_desc,
                                                                      unsigned int                   i_arch ) {
  const char *const l_env = getenv("LIBXSMM_AARCH64_GEMM_RB_VERBOSE");
  unsigned int l_p, l_s;
  if ( (NULL == l_env) || (0 == atoi(l_env)) ) {
    return;
  }
  fprintf( stderr, "LIBXSMM_AARCH64_GEMM_RB: arch=%u M=%u N=%u K=%u:", i_arch,
           (unsigned int)i_xgemm_desc->m, (unsigned int)i_xgemm_desc->n, (unsigned int)i_xgemm_desc->k );
  for ( l_p = 0; l_p < i_plan->n_pass; ++l_p ) {
    const libxsmm_aarch64_rb_npass* l_pass = &(i_plan->pass[l_p]);
    fprintf( stderr, " [n %u+%u/%u:", l_pass->n_off, l_pass->n_range, l_pass->n_block );
    for ( l_s = 0; l_s < l_pass->n_mseg; ++l_s ) {
      fprintf( stderr, " m %u+%u/%u%s", l_pass->mseg[l_s].m_off, l_pass->mseg[l_s].m_range, l_pass->mseg[l_s].m_block,
               (LIBXSMM_AARCH64_RB_LAYOUT_IADDR == l_pass->mseg[l_s].layout) ? "i" :
               ( (LIBXSMM_AARCH64_RB_LAYOUT_MMLA_PACK == l_pass->mseg[l_s].layout) ? "p" : "" ) );
    }
    fprintf( stderr, "]" );
  }
  fprintf( stderr, "\n" );
}
