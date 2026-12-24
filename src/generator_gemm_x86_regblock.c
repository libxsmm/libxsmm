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
#include "generator_gemm_avx512_microkernel.h"
#include "generator_x86_instructions.h"
#include "generator_common_x86.h"

/* --- INT8 VNNI-A blocking heuristics --- */
/* N-tile ceiling: initial upper bound on N-columns per microkernel.
 * Register trim loop will reduce this if m_blocks * n + m_blocks + 1 > 32.
 * Only meaningful for m_blocking=16 (where trim allows up to 30). */
static inline unsigned int libxsmm_i8_heuristic_max_n_blocking(
    unsigned int m, unsigned int n, unsigned int k, unsigned int arch)
{
  (void)arch;
  /* N-alignment cap: when N<=64 and M>16, cap n=8 for exact N=64/8=8 trips (zero waste).
   * With m=32 (trim_n=14), n=8 gives 2*8+3=19<=32 budget OK.
   * With m=64 (trim_n=6), this cap is irrelevant (trim reduces to 6 anyway).
   * For N<=48 with M>16: cap=6 aligns with m=64's natural trim (no waste for N=48: 48/6=8). */
  if (m > 16) {
    if (n <= 48) {
      return 6;   /* N=48: 48/6=8 exact trips; N=32: 32/6=6 trips (waste=4, but N small) */
    } else if (n <= 64) {
      return 8;   /* N=64: 64/8=8 exact trips, zero waste */
    }
  }
  return 28;
}

/* Preferred M-tile width in elements (must be multiple of 16).
 * This is the most consequential parameter: it selects the microkernel path.
 * 16 -> fsdbcst (n_accs active, up to 30 N-columns, latency hiding via chains)
 * 32 -> nofsdbcst (2 ZMM rows, up to 14 N-columns, ILP from 2*n accumulators)
 * 48 -> nofsdbcst (3 ZMM rows, up to 9 N-columns, ILP from 3*n accumulators)
 * 64 -> nofsdbcst (4 ZMM rows, up to 6 N-columns, ILP from 4*n accumulators)
 * Actual tile = min(returned_value, m), rounded to multiples of 16. */
static inline unsigned int libxsmm_i8_heuristic_m_blocking(
    unsigned int m, unsigned int n, unsigned int k, unsigned int arch)
{
  (void)arch;
  /* Multi-tier m_blocking routing based on N-waste and ILP analysis:
   *
   * Tier 1: N<=64, M>16 -> m=32 for N-alignment.
   *   With m=32, trim_n=14. F2 caps to n=8 (N<=64) or n=6 (N<=48).
   *   N=64/n=8: 8 exact trips, ILP=2*8=16 chains. Zero waste.
   *   N=48/n=6: 8 exact trips, ILP=2*6=12 chains. Zero waste.
   *   Better than m=64 (trim_n=6, N=64: 11 trips, waste=2).
   *
   * Tier 2: M=48-96, N>64 -> m=48 for ILP=27 (3*9=27 chains).
   *   m=48: m_blocks=3, trim_n=9, ILP=27. Better than m=64 (ILP=24).
   *   For M=48: strips=1, m=32 gives strips=2 (better reuse), but ILP=28.
   *   For M=65-96: m=48 fits exactly (M/48=1-2 strips). ILP=27>24.
   *   N%9 waste: N=128->128%9=2, N=256->256%9=4. Acceptable vs m=64's N%6.
   *   N=128: m=48->ceil(128/9)=15 trips; m=64->ceil(128/6)=22 trips. Fewer trips!
   *
   * Tier 3: all others -> m=64 for maximum ILP=24 with Zen 5 native 512-bit.
   *   m=64 amortises well for large M (many M-strips reuse B-panel).
   */
  if (m > 16 && n <= 64) {
    return 32;  /* N-alignment: F2 will cap n=8 (N<=64) for zero waste */
  }
  /* m=48 for M=48-63 and M=80-96 with N>64: ILP=27, fewer N-trips than m=64.
   * EXCLUDE M=64: m=64 gives 1 full strip (ILP=24), m=48 gives 1 strip + remainder
   * of 16 (poor amortisation). M=64 is better served by m=64 directly.
   * EXCLUDE M=65-79: m=48 gives 1 strip + 17-31 remainder (m=32 tail), inconsistent.
   * For M=48: strips=1 full + 0 remainder. ILP=27 vs m=32 ILP=28 (better N-trips).
   * For M=80-96: strips=1-2 full. ILP=27 > m=64's 24. */
  if (((m >= 48 && m < 64) || (m >= 80 && m <= 96)) && n > 64) {
    return 48;  /* ILP=27 chains, fewer N-trips than m=64 for N=128+ */
  }
  return 64;  /* default: widest tile, ILP=24, best for large M */
}
/* --- end INT8 VNNI-A blocking heuristics --- */

/* --- BF16 VNNI-A blocking heuristics --- */
static inline unsigned int libxsmm_bf16_heuristic_gemm_m_blocking(
    unsigned int m, unsigned int k)
{
  if (m == 48)                          return (k <= 64) ? 32 : 64;
  if (m < 64)                           return 64;
  if (m % 64 == 48)                     return (k <= 64) ? 32 : 64;
  if (m % 64 == 0)                      return 64;
  if (m <= 96 || m > 128)               return 32;
  return 64;
}

static inline unsigned int libxsmm_bf16_heuristic_max_n_blocking(
    unsigned int m, unsigned int n, unsigned int k, unsigned int arch)
{
  unsigned int m_blocking, actual, m_blocks, trim_n;
  (void)arch;
  if (n == 1)                            return 1;
  if (m <= 16)                           return 28;
  if (n < 16)                            return 28;
  m_blocking = libxsmm_bf16_heuristic_gemm_m_blocking(m, k);
  actual = (m < m_blocking) ? m : m_blocking;
  m_blocks = (actual + 15) / 16;
  trim_n = (31 - m_blocks) / m_blocks;
  return (trim_n < 28) ? trim_n : 28;
}

static inline unsigned int libxsmm_bf16_heuristic_m_blocking(
    unsigned int m, unsigned int n, unsigned int k, unsigned int arch)
{
  (void)arch;

  if (n == 1 && m <= 16)                 return 16;

  if (m <= 16) {
    if (n > 4 && m >= 11 && m <= 15)     return m;
    return 16;
  }

  if (n == 1) {
    if (m >= 64)                         return 64;
    if (m == 48)                         return 48;
    return 32;
  }

  if (n < 16) {
    if (m == 48 || m >= 64)              return 64;
    return 32;
  }

  return libxsmm_bf16_heuristic_gemm_m_blocking(m, k);
}

/* N blocking after the register fit (trim_n): prefers a divisor of N; 0 keeps trim_n */
static inline unsigned int libxsmm_bf16_heuristic_n_blocking_override(
    unsigned int m, unsigned int n, unsigned int k, unsigned int arch,
    unsigned int trim_n)
{
  unsigned int m_blocking, lo, d, n_accs, chains, best_d, best_chains;
  (void)arch;
  if (n == 1)                            return 0;
  if (m <= 16)                           return 0;
  if (n < 16)                            return 0;
  m_blocking = libxsmm_bf16_heuristic_gemm_m_blocking(m, k);
  if (!((m_blocking == 32 || m < m_blocking) && n > trim_n)) return 0;
  lo = (trim_n >= 2) ? (trim_n / 2) : 1;
  best_d = 0;
  best_chains = 0;
  for (d = lo; d <= trim_n; d++) {
    if (n % d != 0) continue;
    if      (d >= 16) n_accs = 1;
    else if (d >= 11) n_accs = 2;
    else if (d >= 8)  n_accs = 3;
    else if (d >= 6)  n_accs = 4;
    else              n_accs = 5;
    if (n_accs * d > 31) n_accs = 31 / d;
    if (n_accs < 1) n_accs = 1;
    chains = n_accs * d;
    if (chains > best_chains || (chains == best_chains && d > best_d)) {
      best_chains = chains;
      best_d = d;
    }
  }
  if (best_d > 0) return best_d;
  return 0;
}
/* --- end BF16 VNNI-A blocking heuristics --- */


LIBXSMM_API_INTERN void libxsmm_generator_gemm_x86_rb_move_ptrs( libxsmm_generated_code*            io_generated_code,
                                                                 libxsmm_loop_label_tracker*        io_loop_label_tracker,
                                                                 const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                 const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                 const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                 int                                i_rows,
                                                                 int                                i_cols ) {
  const libxsmm_datatype l_dt = (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_ABC_COMMON_PREC( i_xgemm_desc->datatype );
  if ( ((LIBXSMM_DATATYPE_F32 != l_dt) && (LIBXSMM_DATATYPE_F64 != l_dt)) ||
       (0 != (i_xgemm_desc->flags & (LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS | LIBXSMM_GEMM_FLAG_VNNI_A))) ) {
    /* every pointer of the kernel as the M and N loops move them */
    if ( 0 != i_rows ) {
      libxsmm_generator_gemm_x86_advance_m( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, i_rows, 0 );
    }
    if ( 0 != i_cols ) {
      libxsmm_generator_gemm_x86_advance_n( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, i_cols, 0 );
    }
  } else {
    /* F32/F64: A, B, C and the A prefetch pointer */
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
                                                                           const libxsmm_x86_rb_kcaps*        i_kcaps,
                                                                           const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                           const unsigned int                 i_n_N[2],
                                                                           const unsigned int                 i_n_n[2] ) {
  libxsmm_x86_rb_npass l_pass;
  const unsigned int l_m = (unsigned int)i_xgemm_desc->m;
  const unsigned int l_n = (unsigned int)i_xgemm_desc->n;
  unsigned int l_m_done = 0, l_n_done = 0, l_i = 0;

  memset( o_plan, 0, sizeof(*o_plan) );
  memset( &l_pass, 0, sizeof(l_pass) );

  if ( (0 != l_m) && ((0 == i_kcaps->m_max) || (0 == i_kcaps->m_nomask)) ) {
    return LIBXSMM_ERR_M_BLOCK;
  }
  /* blocks of m_max rows, then one block of the remainder */
  while ( l_m_done != l_m ) {
    const unsigned int l_m_block = ( 0 == l_m_done ) ? LIBXSMM_MIN( l_m, i_kcaps->m_max ) : (l_m % i_kcaps->m_max);
    const unsigned int l_m_range = ( 0 == l_m_done ) ? (l_m / l_m_block) * l_m_block : l_m_block;
    if ( l_pass.n_mseg == LIBXSMM_X86_RB_MAX_MSEGS ) {
      return LIBXSMM_ERR_M_BLOCK;
    }
    l_pass.mseg[l_pass.n_mseg].m_off = l_m_done;
    l_pass.mseg[l_pass.n_mseg].m_range = l_m_range;
    l_pass.mseg[l_pass.n_mseg].m_block = l_m_block;
    l_pass.mseg[l_pass.n_mseg].use_mask = ( 0 != (l_m_block % i_kcaps->m_nomask) ) ? 1 : 0;
    ++l_pass.n_mseg;
    l_m_done += l_m_range;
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


LIBXSMM_API_INTERN unsigned int libxsmm_generator_gemm_x86_rb_regs_n( const libxsmm_x86_rb_regs* i_regs,
                                                                      unsigned int               i_m_vecs,
                                                                      unsigned int               i_n_cap ) {
  unsigned int l_n = i_n_cap;
  while ( (l_n > 0) && ((i_regs->r_mn * i_m_vecs * l_n) + (i_regs->r_m * i_m_vecs) + (i_regs->r_n * l_n) + i_regs->r_c > i_regs->r_total) ) {
    --l_n;
  }
  return l_n;
}


LIBXSMM_API_INTERN unsigned int libxsmm_generator_gemm_x86_rb_greedy_n( const libxsmm_x86_rb_kcaps*        i_kcaps,
                                                                        const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                        const libxsmm_gemm_descriptor*     i_xgemm_desc ) {
  unsigned int l_n = i_kcaps->n_cap;
  if ( 0 != i_kcaps->n_fit ) {
    const unsigned int l_m_first = ( 0 == i_kcaps->m_max ) ? 0 : LIBXSMM_MIN( (unsigned int)i_xgemm_desc->m, i_kcaps->m_max );
    l_n = libxsmm_generator_gemm_x86_rb_regs_n( &(i_kcaps->reg_greedy), LIBXSMM_UPDIV( l_m_first, i_micro_kernel_config->vector_length ), i_kcaps->n_cap );
  }
  if ( (0 != i_kcaps->tuned) && LIBXSMM_GENERATOR_GEMM_IS_BF16_VNNI_A( i_xgemm_desc ) ) {
    const unsigned int l_override = libxsmm_bf16_heuristic_n_blocking_override( (unsigned int)i_xgemm_desc->m, (unsigned int)i_xgemm_desc->n,
                                                                                (unsigned int)i_xgemm_desc->k, 0, l_n );
    if ( (l_override >= 1) && (l_override <= l_n) ) l_n = l_override;
  }
  return l_n;
}


LIBXSMM_API_INTERN unsigned int libxsmm_generator_gemm_x86_rb_greedy_n_cap( const libxsmm_gemm_descriptor* i_xgemm_desc,
                                                                            unsigned int                   i_arch ) {
  if ( (i_arch >= LIBXSMM_X86_GENERIC) && ( (libxsmm_x86_is_Amxfp4_Bfp32_gemm( i_xgemm_desc ) > 0) || (libxsmm_x86_is_Amxfp4_Bbf16_gemm( i_xgemm_desc ) > 0) ||
                                            (libxsmm_x86_is_Amxfp4_Bi8_gemm( i_xgemm_desc ) > 0) ) ) {
    return 4;
  } else if ( (i_arch >= LIBXSMM_X86_GENERIC) && (i_arch < LIBXSMM_X86_AVX512_VL256_SKX) ) {
    if ( i_arch == LIBXSMM_X86_AVX2_SRF ) {
      if ( libxsmm_x86_is_Ai2_Bi8_gemm( i_xgemm_desc ) > 0 ) {
        return 2;
      } else if ( libxsmm_x86_is_Ai1_Bi8_gemm( i_xgemm_desc ) > 0 ) {
        return 6;
      } else {
        return libxsmm_cpuid_x86_srf_gemm_set_n_max_blocking();
      }
    } else {
      return 3;
    }
  } else if ( (i_arch >= LIBXSMM_X86_AVX512_VL256_SKX) && (i_arch <= LIBXSMM_X86_ALLFEAT) ) {
    return 28;
  }
  return 0;
}


/* largest M block (rows) and the rows of an unmasked block of the greedy M blocking */
LIBXSMM_API_INTERN void libxsmm_generator_gemm_x86_rb_greedy_m( const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                unsigned int                       i_arch,
                                                                unsigned int*                      o_max,
                                                                unsigned int*                      o_nomask ) {
  const libxsmm_datatype l_ab = (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype );
  const libxsmm_datatype l_c = (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype );
  const libxsmm_datatype l_a = (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_A_PREC( i_xgemm_desc->datatype );
  const libxsmm_datatype l_b = (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_B_PREC( i_xgemm_desc->datatype );
  const unsigned int l_vnni_a = ( 0 != (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) ) ? 1 : 0;
  const unsigned int l_decompress = ( 0 != (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_DECOMPRESS_A_VIA_BITMASK) ) ? 1 : 0;
  const unsigned int l_is_Amxfp4 = ( (libxsmm_x86_is_Amxfp4_Bfp32_gemm( i_xgemm_desc ) > 0) || (libxsmm_x86_is_Amxfp4_Bi8_gemm( i_xgemm_desc ) > 0) ||
                                     (libxsmm_x86_is_Amxfp4_Bbf16_gemm( i_xgemm_desc ) > 0) ) ? 1 : 0;
  /* i4 x f16 (A=I4X2, B=F16, C=F16/F32) takes the (F16==B && I8==A) branch */
  const unsigned int l_is_Ai4_Bf16 = ( (LIBXSMM_DATATYPE_I4X2 == l_a) && (LIBXSMM_DATATYPE_F16 == l_b) &&
                                       ((LIBXSMM_DATATYPE_F16 == l_c) || (LIBXSMM_DATATYPE_F32 == l_c)) ) ? 1 : 0;
  unsigned int l_max = 0, l_nomask = 0;

#define LIBXSMM_X86_RB_M(MAX, NOMASK) do { l_max = (MAX); l_nomask = (NOMASK); } while (0)
  if ( ( i_arch <= LIBXSMM_X86_SSE42 ) && ( LIBXSMM_DATATYPE_F32 == l_ab ) ) {
    if ( i_micro_kernel_config->fused_relu == 1 ) {
      LIBXSMM_X86_RB_M( 8, 4 );
    } else {
      LIBXSMM_X86_RB_M( 12, 4 );
    }
  } else if ( ( i_arch <= LIBXSMM_X86_SSE42 ) && ( LIBXSMM_DATATYPE_F64 == l_ab ) ) {
    if ( i_micro_kernel_config->fused_relu == 1 ) {
      LIBXSMM_X86_RB_M( 4, 2 );
    } else {
      LIBXSMM_X86_RB_M( 6, 2 );
    }
  } else if ( ( i_arch <= LIBXSMM_X86_SSE42 ) && ( (LIBXSMM_DATATYPE_I8 == l_ab) || (LIBXSMM_DATATYPE_I16 == l_ab) || (LIBXSMM_DATATYPE_BF16 == l_ab) ) ) {
    LIBXSMM_X86_RB_M( 8, 4 );
  } else if ( ( i_arch == LIBXSMM_X86_AVX ) && ( LIBXSMM_DATATYPE_F32 == l_ab ) ) {
    LIBXSMM_X86_RB_M( 24, 8 );
  } else if ( ( i_arch == LIBXSMM_X86_AVX ) && ( LIBXSMM_DATATYPE_F64 == l_ab ) ) {
    LIBXSMM_X86_RB_M( 12, 4 );
  } else if ( ( i_arch >= LIBXSMM_X86_AVX2 ) && ( 0 != l_is_Amxfp4 ) ) {
    if ( i_xgemm_desc->n == 1 ) {
      LIBXSMM_X86_RB_M( 32, 8 );
    } else {
      LIBXSMM_X86_RB_M( 8, 8 );
    }
  } else if ( (i_arch == LIBXSMM_X86_AVX2_SRF) && ( (LIBXSMM_DATATYPE_F32 == l_c) || (LIBXSMM_DATATYPE_BF16 == l_c) ||
                                                    ( (LIBXSMM_DATATYPE_F16 == l_c) && (libxsmm_x86_is_f16_vnni_f32acc_gemm( i_arch, i_xgemm_desc ) != 0) ) ||
                                                    (LIBXSMM_DATATYPE_I32 == l_c) ) ) {
    LIBXSMM_X86_RB_M( (libxsmm_cpuid_x86_srf_gemm_set_n_max_blocking() <= 3) ? 32 : ( (libxsmm_cpuid_x86_srf_gemm_set_n_max_blocking() <= 5) ? 16 : 8), 8 );
  } else if ( (i_arch >= LIBXSMM_X86_AVX2) && (i_arch < LIBXSMM_X86_AVX512_VL128_SKX) && (libxsmm_x86_is_f16_vnni_f32acc_emu_gemm( i_arch, i_xgemm_desc ) != 0) ) {
    /* even/odd B broadcasts and three A temporaries leave room for 2x3 accumulators */
    LIBXSMM_X86_RB_M( 16, 8 );
  } else if ( ( (i_arch >= LIBXSMM_X86_AVX2) && (i_arch < LIBXSMM_X86_AVX512_VL128_SKX) ) &&
              ( (LIBXSMM_DATATYPE_F32 == l_c) || (LIBXSMM_DATATYPE_BF16 == l_c) || (LIBXSMM_DATATYPE_I32 == l_c) ) ) {
    LIBXSMM_X86_RB_M( 32, 8 );
  } else if ( (i_arch == LIBXSMM_X86_AVX2_SRF) && ( LIBXSMM_DATATYPE_F64 == l_ab ) ) {
    LIBXSMM_X86_RB_M( (libxsmm_cpuid_x86_srf_gemm_set_n_max_blocking() <= 3) ? 16 : ( (libxsmm_cpuid_x86_srf_gemm_set_n_max_blocking() <= 5) ? 8 : 4), 4 );
  } else if ( ( (i_arch >= LIBXSMM_X86_AVX2) && (i_arch < LIBXSMM_X86_AVX512_VL128_SKX) ) && ( LIBXSMM_DATATYPE_F64 == l_ab ) ) {
    LIBXSMM_X86_RB_M( 16, 4 );
  } else if ( ((i_arch >= LIBXSMM_X86_AVX512_VL256_SKX) && (i_arch < LIBXSMM_X86_AVX512_SKX)) && ( LIBXSMM_DATATYPE_BF16 == l_ab ) && (0 == l_vnni_a) ) {
    LIBXSMM_X86_RB_M( 8, 8 );
  } else if ( ((i_arch >= LIBXSMM_X86_AVX512_CPX) && (i_arch <= LIBXSMM_X86_AVX512_DMR)) && ( LIBXSMM_DATATYPE_BF16 == l_ab ) && (0 == l_vnni_a) && (0 == l_decompress) ) {
    LIBXSMM_X86_RB_M( 64, 16 );
  } else if ( ((i_arch >= LIBXSMM_X86_AVX512_SKX) && (i_arch <= LIBXSMM_X86_AVX512_DMR)) && ( LIBXSMM_DATATYPE_BF16 == l_ab ) && (0 == l_vnni_a) && (0 == l_decompress) ) {
    LIBXSMM_X86_RB_M( 16, 16 );
  } else if ( libxsmm_x86_is_ace_hpc_gemm( i_arch, i_xgemm_desc ) != 0 ) {
    /* up to 4 tiles in M: 16 FP32 or 8 FP64 rows of C per tile */
    if ( LIBXSMM_DATATYPE_F64 == l_ab ) {
      LIBXSMM_X86_RB_M( 32, 8 );
    } else {
      LIBXSMM_X86_RB_M( 64, 16 );
    }
  } else if ( (( i_arch >= LIBXSMM_X86_AVX512_ACE1 ) && ( i_arch <= LIBXSMM_X86_ALLFEAT )) &&
               ( ( libxsmm_x86_is_16bit_ace_gemm( i_arch, i_xgemm_desc ) != 0 ) ||
                 ( LIBXSMM_DATATYPE_BF8 == l_ab ) || ( LIBXSMM_DATATYPE_HF8 == l_ab ) || ( LIBXSMM_DATATYPE_I8 == l_ab ) ||
                 ( LIBXSMM_DATATYPE_MXBF8 == l_ab ) || ( LIBXSMM_DATATYPE_MXHF8 == l_ab ) || ( LIBXSMM_DATATYPE_MXINT8 == l_ab ) ||
                 ( LIBXSMM_DATATYPE_MXBF6 == l_ab ) || ( LIBXSMM_DATATYPE_MXHF6 == l_ab ) ||
                 ( LIBXSMM_DATATYPE_MXFP4X2 == l_ab ) || ( LIBXSMM_DATATYPE_NVFP4X2 == l_ab ) ||
                 ( libxsmm_x86_is_Amxint4_Bmxint4_gemm( i_xgemm_desc ) != 0 ) ||
                 ( libxsmm_generator_gemm_use_ace_fp32_via_bf16( i_xgemm_desc ) != 0 ) ) ) {
    if ( (((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) != 0)) &&
         (((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_B) == 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) != 0)) ) {
      LIBXSMM_X86_RB_M( 32, 16 );
    } else {
      LIBXSMM_X86_RB_M( 64, 16 );
    }
  } else if ( (i_arch == LIBXSMM_X86_AVX512_VL256_SKX) && ( (LIBXSMM_DATATYPE_I8 == l_ab) || (LIBXSMM_DATATYPE_I16 == l_ab) ) ) {
    LIBXSMM_X86_RB_M( 8, 8 );
  } else if ( (i_arch == LIBXSMM_X86_AVX512_SKX) && ( (LIBXSMM_DATATYPE_I8 == l_ab) || (LIBXSMM_DATATYPE_I16 == l_ab) ) ) {
    LIBXSMM_X86_RB_M( 16, 16 );
  } else if ( (i_arch >= LIBXSMM_X86_AVX512_CPX) && (i_arch <= LIBXSMM_X86_ALLFEAT) && (LIBXSMM_DATATYPE_I32 == l_c) &&
              (LIBXSMM_DATATYPE_I8 == l_a) && (LIBXSMM_DATATYPE_I8 == l_b) && (0 != l_vnni_a) ) {
    /* VNNI: 6 vectors x 4 columns; the flat kernel reserves 8 registers and holds at most 4 vectors */
    LIBXSMM_X86_RB_M( 96, 16 );
  } else if ( ( ((LIBXSMM_DATATYPE_F16 == l_c) || (LIBXSMM_DATATYPE_F32 == l_c)) && (LIBXSMM_DATATYPE_F16 == l_ab) ) ||
              ( ((LIBXSMM_DATATYPE_F16 == l_c) || (LIBXSMM_DATATYPE_F32 == l_c)) && (LIBXSMM_DATATYPE_F16 == l_b) &&
                ((LIBXSMM_DATATYPE_I8 == l_a) || (LIBXSMM_DATATYPE_BF8 == l_a)) ) || (0 != l_is_Ai4_Bf16) ) {
    if ( LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_COMP_PREC( i_xgemm_desc->datatype ) ) {
      if ( ( i_arch <= LIBXSMM_X86_ALLFEAT ) && ( LIBXSMM_X86_HAS_AVX512_FP16(i_arch) ) ) {
        LIBXSMM_X86_RB_M( 128, 32 );
      } else if ( ( i_arch <= LIBXSMM_X86_ALLFEAT ) && ( i_arch >= LIBXSMM_X86_AVX512_SKX ) ) {
        LIBXSMM_X86_RB_M( 64, 16 );
      } else if ( ( i_arch <= LIBXSMM_X86_ALLFEAT ) && ( i_arch >= LIBXSMM_X86_AVX512_VL256_SKX ) ) {
        LIBXSMM_X86_RB_M( 32, 8 );
      }
    } else {
      if ( ( i_arch <= LIBXSMM_X86_ALLFEAT ) && ( i_arch >= LIBXSMM_X86_AVX512_SKX ) && (0 != l_vnni_a) &&
           (libxsmm_x86_is_f16_vnni_f32acc_emu_gemm( i_arch, i_xgemm_desc ) != 0) ) {
        LIBXSMM_X86_RB_M( 32, 16 );
      } else if ( ( i_arch <= LIBXSMM_X86_ALLFEAT ) && ( i_arch >= LIBXSMM_X86_AVX512_SKX ) ) {
        LIBXSMM_X86_RB_M( 64, 16 );
      } else if ( ( i_arch <= LIBXSMM_X86_ALLFEAT ) && ( i_arch >= LIBXSMM_X86_AVX512_VL256_SKX ) ) {
        LIBXSMM_X86_RB_M( 32, 8 );
      }
    }
  } else if ( ( (i_arch >= LIBXSMM_X86_AVX512_VL256_SKX ) && (i_arch < LIBXSMM_X86_AVX512_SKX) ) &&
              ( (LIBXSMM_DATATYPE_F32 == l_c) || (LIBXSMM_DATATYPE_I32 == l_c) ||
                ((LIBXSMM_DATATYPE_BF16 == l_c) && (0 != l_vnni_a)) || (LIBXSMM_DATATYPE_BF8 == l_c) || (LIBXSMM_DATATYPE_HF8 == l_c) ) ) {
    /* output datatype: covers BF16 in, F32/I32 out with the same logic */
    LIBXSMM_X86_RB_M( 64, 8 );
  } else if ( ( (i_arch >= LIBXSMM_X86_AVX512_VL256_SKX ) && (i_arch < LIBXSMM_X86_AVX512_SKX ) ) && ( LIBXSMM_DATATYPE_F64 == l_ab ) ) {
    LIBXSMM_X86_RB_M( 32, 4 );
  } else if ( ((LIBXSMM_DATATYPE_BF16 == l_c) || (LIBXSMM_DATATYPE_F32 == l_c)) && (LIBXSMM_DATATYPE_BF16 == l_b) && (LIBXSMM_DATATYPE_I8 == l_a) ) {
    if ( ( i_arch <= LIBXSMM_X86_ALLFEAT ) && ( i_arch >= LIBXSMM_X86_AVX512_SKX ) ) {
      LIBXSMM_X86_RB_M( 64, 16 );
    } else if ( ( i_arch <= LIBXSMM_X86_ALLFEAT ) && ( i_arch >= LIBXSMM_X86_AVX512_VL256_SKX ) ) {
      LIBXSMM_X86_RB_M( 32, 8 );
    }
  } else if ( ( i_arch <= LIBXSMM_X86_ALLFEAT ) &&
              ( (LIBXSMM_DATATYPE_F32 == l_c) || (LIBXSMM_DATATYPE_I32 == l_c) ||
                ((LIBXSMM_DATATYPE_BF16 == l_c) && ((0 != l_vnni_a) || (0 != l_decompress))) ||
                (LIBXSMM_DATATYPE_BF8 == l_c) || (LIBXSMM_DATATYPE_HF8 == l_c) ) ) {
    /* output datatype: covers BF16 in, F32/I32 out with the same logic */
    LIBXSMM_X86_RB_M( 64, 16 );
  } else if ( ( i_arch <= LIBXSMM_X86_ALLFEAT ) && ( LIBXSMM_DATATYPE_F64 == l_ab ) ) {
    LIBXSMM_X86_RB_M( 32, 8 );
  }
#undef LIBXSMM_X86_RB_M
  *o_max = l_max;
  *o_nomask = l_nomask;
}


/* planner capabilities of the non-F32/F64 SIMD microkernels (selection as in the kloop kernels of each ISA); kinds the
   planner cannot block freely stay GREEDY: AMX/ACE tile kernels, MXFP4 (AVX2 kernel), INT2, INT1 on SRF, AVX */
LIBXSMM_API_INTERN void libxsmm_generator_gemm_x86_rb_lp_caps( libxsmm_generated_code*            io_generated_code,
                                                               const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                               const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                               const libxsmm_gemm_descriptor*     i_xgemm_desc_orig,
                                                               libxsmm_x86_rb_kcaps*              io_kcaps ) {
  const unsigned int l_arch = io_generated_code->arch;
  const libxsmm_datatype l_ab = (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype );
  const libxsmm_datatype l_ab_orig = (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc_orig->datatype );
  const libxsmm_datatype l_a = (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_A_PREC( i_xgemm_desc->datatype );
  const libxsmm_datatype l_b = (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_B_PREC( i_xgemm_desc->datatype );
  const unsigned int l_vnni_a = ( 0 != (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) ) ? 1 : 0;
  const unsigned int l_i8_uu_ss = ( (LIBXSMM_DATATYPE_I8 == l_ab) &&
                                    (LIBXSMM_GEMM_GETENUM_A_UNSIGNED( i_xgemm_desc->datatype ) == LIBXSMM_GEMM_GETENUM_B_UNSIGNED( i_xgemm_desc->datatype )) ) ? 1 : 0;
  const unsigned int l_is_Ai4_Bf16 = ( (0 != l_vnni_a) && (LIBXSMM_DATATYPE_I4X2 == l_a) && (LIBXSMM_DATATYPE_F16 == l_b) ) ? 1 : 0;
  const unsigned int l_is_Ai8_Bf16 = ( ((LIBXSMM_DATATYPE_I8 == l_a) && (LIBXSMM_DATATYPE_F16 == l_b)) || (0 != l_is_Ai4_Bf16) ) ? 1 : 0;
  const unsigned int l_is_Ai8_Bbf16 = ( (LIBXSMM_DATATYPE_I8 == l_a) && (LIBXSMM_DATATYPE_BF16 == l_b) ) ? 1 : 0;
  const unsigned int l_is_quant = ( (0 != l_is_Ai8_Bbf16) || (0 != l_is_Ai4_Bf16) || (libxsmm_x86_is_Ai4_Bi8_gemm( i_xgemm_desc ) > 0) ||
                                    (libxsmm_x86_is_Ai2_Bi8_gemm( i_xgemm_desc ) > 0) || (libxsmm_x86_is_Ai1_Bi8_gemm( i_xgemm_desc ) > 0) ||
                                    (0 != (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_DECOMPRESS_A_VIA_BITMASK)) ) ? 1 : 0;
  const unsigned int l_is_flat = ( (libxsmm_x86_is_ABF16_BBF16_flat_cpx_gemm( io_generated_code, i_xgemm_desc ) != 0) ||
                                   (libxsmm_x86_is_Ai16_Bi16_flat_gemm( i_xgemm_desc ) != 0) || (libxsmm_x86_is_Ai8_Bi8_flat_gemm( i_xgemm_desc ) != 0) ) ? 1 : 0;
  const unsigned int l_f16c = ( (0 != l_vnni_a) && (libxsmm_x86_is_f16_vnni_f32acc_emu_gemm( l_arch, i_xgemm_desc ) != 0) ) ? 1 : 0;
  libxsmm_x86_rb_regs* l_r = &(io_kcaps->reg_plan);
  /* tile kernels (AMX TDP, ACE TOP) of the ACE paths keep their own blocking */
  const unsigned int l_tiles = ( (libxsmm_generator_gemm_avx512_use_ace( io_generated_code, i_xgemm_desc_orig ) != 0) &&
                                 ( (libxsmm_x86_is_16bit_ace_gemm( l_arch, i_xgemm_desc_orig ) != 0) || (libxsmm_x86_is_fp8_gemm( i_xgemm_desc_orig ) != 0) ||
                                   (libxsmm_x86_is_int8_gemm( i_xgemm_desc_orig ) != 0) ||
                                   (LIBXSMM_DATATYPE_MXBF8 == l_ab_orig) || (LIBXSMM_DATATYPE_MXHF8 == l_ab_orig) || (LIBXSMM_DATATYPE_MXINT8 == l_ab_orig) ||
                                   (LIBXSMM_DATATYPE_MXBF6 == l_ab_orig) || (LIBXSMM_DATATYPE_MXHF6 == l_ab_orig) ||
                                   (libxsmm_x86_is_Amxfp6_Bmxfp6_gemm( i_xgemm_desc_orig ) != 0) ||
                                   (LIBXSMM_DATATYPE_MXFP4X2 == l_ab_orig) || (LIBXSMM_DATATYPE_NVFP4X2 == l_ab_orig) ||
                                   (libxsmm_x86_is_Amxint4_Bmxint4_gemm( i_xgemm_desc_orig ) != 0) ||
                                   (libxsmm_x86_is_ace_hpc_gemm( l_arch, i_xgemm_desc_orig ) != 0) ||
                                   (libxsmm_generator_gemm_use_ace_fp32_via_bf16( i_xgemm_desc_orig ) != 0) ) ) ? 1 : 0;

  if ( (0 != l_tiles) || (0 == io_kcaps->m_max) || (LIBXSMM_X86_AVX == l_arch) || (0 != l_is_flat) ||
       (libxsmm_x86_is_Amxfp4_Bfp32_gemm( i_xgemm_desc ) > 0) || (libxsmm_x86_is_Amxfp4_Bbf16_gemm( i_xgemm_desc ) > 0) ||
       (libxsmm_x86_is_Amxfp4_Bi8_gemm( i_xgemm_desc ) > 0) ||
       /* AVX-512 INT2: one load holds the packed A of four vectors, M blocks must start at multiples of 4 vectors */
       (libxsmm_x86_is_Ai2_Bi8_gemm( i_xgemm_desc ) > 0) ||
       ( (l_arch < LIBXSMM_X86_AVX512_VL256_SKX) && (libxsmm_x86_is_Ai1_Bi8_gemm( i_xgemm_desc ) > 0) ) ) {
    return;
  }

  io_kcaps->kind = LIBXSMM_X86_RB_KIND_LP;
  io_kcaps->max_vecs = LIBXSMM_UPDIV( io_kcaps->m_max, i_micro_kernel_config->vector_length );
  io_kcaps->k_pack = 1;
  if ( (0 != l_vnni_a) || (0 != l_is_flat) ) {
    io_kcaps->k_pack = (unsigned int)libxsmm_cpuid_dot_pack_factor( ( (libxsmm_x86_is_Ai4_Bi8_gemm( i_xgemm_desc ) > 0) ||
                                                                      (libxsmm_x86_is_Ai2_Bi8_gemm( i_xgemm_desc ) > 0) ||
                                                                      (libxsmm_x86_is_Ai1_Bi8_gemm( i_xgemm_desc ) > 0) ) ? LIBXSMM_DATATYPE_I8 : l_ab );
    if ( 0 == io_kcaps->k_pack ) io_kcaps->k_pack = 1;
  }
  io_kcaps->a_den = ( (0 != l_is_Ai4_Bf16) || (libxsmm_x86_is_Ai4_Bi8_gemm( i_xgemm_desc ) > 0) ) ? 2 :
                    ( (libxsmm_x86_is_Ai2_Bi8_gemm( i_xgemm_desc ) > 0) ? 4 : ( (libxsmm_x86_is_Ai1_Bi8_gemm( i_xgemm_desc ) > 0) ? 8 : 1 ) );
  /* AVX-512 quantized kernels step K as libxsmm_generator_gemm_avx512_kloop_kernel does (flat I8xBF16 via VDPBF16PS: 2) */
  if ( (l_arch >= LIBXSMM_X86_AVX512_VL256_SKX) && (0 != l_is_quant) ) {
    if ( ((0 != l_is_Ai8_Bbf16) && (LIBXSMM_X86_INSTR_VDPBF16PS == i_micro_kernel_config->vmul_instruction)) || (0 != l_is_Ai4_Bf16) ) {
      io_kcaps->k_pack = 2;
    } else if ( libxsmm_x86_is_Ai4_Bi8_gemm( i_xgemm_desc ) > 0 ) {
      io_kcaps->k_pack = 2 * io_kcaps->k_pack;
    } else if ( (libxsmm_x86_is_Ai2_Bi8_gemm( i_xgemm_desc ) > 0) || (libxsmm_x86_is_Ai1_Bi8_gemm( i_xgemm_desc ) > 0) ) {
      io_kcaps->k_pack = 4;
    } else {
      io_kcaps->k_pack = 1;
    }
  }
  /* default: dot product/FMA per accumulator, A vectors and B broadcasts loaded once per step */
  *l_r = io_kcaps->reg_greedy;
  io_kcaps->n_hard = 28;
  io_kcaps->u_mn = 1.0; io_kcaps->u_m = 0.0; io_kcaps->u_n = 0.0;
  io_kcaps->l_mn = 0.0; io_kcaps->l_m = 1.0; io_kcaps->l_n = 1.0;
  io_kcaps->passes = 1.0;

  if ( l_arch <= LIBXSMM_X86_SSE42 ) {
    /* SSE: all low-precision kernels allow at most 3 columns */
    l_r->r_mn = 1; l_r->r_m = 0; l_r->r_n = 1; l_r->r_c = 1; l_r->r_total = 16;
    io_kcaps->n_hard = 3;
    io_kcaps->u_mn = 4.0; io_kcaps->l_mn = 1.0; io_kcaps->passes = 2.0;
  } else if ( l_arch < LIBXSMM_X86_AVX512_VL256_SKX ) {
    /* AVX2: B broadcasts in registers 0..n-1, one A/product temporary, accumulators from the top; op counts per step
       as generated by the microkernels (generator_gemm_avx2_microkernel.c) */
    l_r->r_mn = 1; l_r->r_m = 0; l_r->r_n = 1; l_r->r_c = 1; l_r->r_total = 16;
    io_kcaps->n_hard = 7;
    if ( (0 != l_i8_uu_ss) && (l_arch < LIBXSMM_X86_AVX2_SRF) ) {
      /* two passes: A unpacked per vector (6 ops), VPMADDWD+VPADDD with A from a stack copy (HSW) or VPDPWSSD (ADL) */
      const unsigned int l_hsw = (l_arch < LIBXSMM_X86_AVX2_ADL) ? 1 : 0;
      io_kcaps->u_mn = (0 != l_hsw) ? 4.0 : 2.0; io_kcaps->l_mn = (0 != l_hsw) ? 2.0 : 0.0;
      io_kcaps->u_m = 11.0; io_kcaps->l_m = (0 != l_hsw) ? 4.0 : 2.0; io_kcaps->u_n = 2.0; io_kcaps->l_n = 2.0;
      io_kcaps->passes = (0 != l_hsw) ? 0.5 : 2.0; io_kcaps->mask_col = 1;
      /* HSW: A goes through a stack copy that every column reloads; more than 3 columns lose (LNL-P: 6 vs 3 0.75-0.9x) */
      if ( 0 != l_hsw ) io_kcaps->n_hard = 3;
    } else if ( ((LIBXSMM_DATATYPE_I8 == l_ab) || (LIBXSMM_DATATYPE_I16 == l_ab)) && (l_arch < LIBXSMM_X86_AVX2_ADL) ) {
      /* A reloaded per accumulator, VPMADDUBSW + VPMADDWD (constant from memory) + VPADDD; the chain is VPADDD */
      const unsigned int l_i8 = (LIBXSMM_DATATYPE_I8 == l_ab) ? 1 : 0;
      io_kcaps->u_mn = (0 != l_i8) ? 3.0 : 2.0; io_kcaps->l_mn = (0 != l_i8) ? 2.0 : 1.0; io_kcaps->l_m = 0.0;
      io_kcaps->passes = 0.25; io_kcaps->mask_col = 1;
    } else if ( (LIBXSMM_DATATYPE_BF16 == l_ab) && (0 == l_vnni_a) ) {
      /* flat: A widened per vector, B shifted per column, one FMA per accumulator (LNL-P sweep: u_m 2, u_n 0.3) */
      io_kcaps->u_m = 2.0; io_kcaps->u_n = 0.3; io_kcaps->mask_col = 1;
    } else if ( (LIBXSMM_DATATYPE_BF16 == l_ab) && (l_arch < LIBXSMM_X86_AVX2_SRF) ) {
      /* two passes (odd/even K): A blended/shifted per vector, B masked/shifted per column, two FMAs per accumulator */
      io_kcaps->u_mn = 2.0; io_kcaps->u_m = 2.0; io_kcaps->u_n = 1.0; io_kcaps->l_m = 2.0; io_kcaps->l_n = 2.0;
      io_kcaps->passes = 2.0; io_kcaps->mask_col = 1;
    } else if ( 0 != l_f16c ) {
      /* even/odd B broadcasts (2n), two A temporaries and one spare below the accumulators; the F16C conversions and
         shuffles of A and B are bound to one port (LNL-P: m=1 saturates at 4 columns, 2x3 best) */
      l_r->r_n = 2; l_r->r_c = 3;
      io_kcaps->u_mn = 2.0; io_kcaps->p_m = 1.3; io_kcaps->p_n = 1.3; io_kcaps->passes = 2.0;
    } else if ( 0 != l_vnni_a && ((LIBXSMM_DATATYPE_BF16 == l_ab) || (libxsmm_x86_is_f16_vnni_f32acc_gemm( l_arch, i_xgemm_desc ) != 0)) ) {
      /* AVX-NE-CONVERT: even/odd elements converted while loading, two FMAs per accumulator; the F16 broadcast
         conversions cost an FMA port slot each (LNL-P: 4x3 best, 1x7 0.7x), the BF16 ones a quarter */
      io_kcaps->u_mn = 2.0; io_kcaps->u_n = (LIBXSMM_DATATYPE_BF16 == l_ab) ? 0.5 : 2.0; io_kcaps->l_m = 2.0; io_kcaps->l_n = 2.0;
      io_kcaps->passes = 2.0; io_kcaps->mask_col = (LIBXSMM_DATATYPE_BF16 == l_ab) ? 1 : 0;
    } else {
      /* FMA/dot kernel of F32 (native AVX-VNNI on ADL and later) */
      io_kcaps->n_avx2 = 1;
    }
  } else {
    /* AVX-512: same kernel selection as libxsmm_generator_gemm_avx512_kloop_kernel; the greedy register formula holds */
    const unsigned int l_bf16_emu = ( (LIBXSMM_DATATYPE_BF16 == l_ab) && (LIBXSMM_X86_AVX512_CPX != l_arch) && (LIBXSMM_X86_AVX512_ZEN6 != l_arch) && (LIBXSMM_X86_AVX512_NVL != l_arch) &&
                                      (LIBXSMM_X86_AVX512_VL256_CPX != l_arch) && (LIBXSMM_X86_AVX512_VL256_NVL != l_arch) ) ? 1 : 0;
    const unsigned int l_i8_emu = ( (0 != l_i8_uu_ss) && (LIBXSMM_X86_AVX512_NVL != l_arch) && (LIBXSMM_X86_AVX512_VL256_NVL != l_arch) ) ? 1 : 0;
    /* as l_is_not_cpx_bf16 of the kloop kernel: BF16 VNNI uses the broadcast-operand kernel on CPX/NVL (VL512) only */
    const unsigned int l_bf16_vnni_nobcst = ( (LIBXSMM_DATATYPE_BF16 == l_ab) && (0 != l_vnni_a) && (LIBXSMM_X86_AVX512_CPX != l_arch) && (LIBXSMM_X86_AVX512_ZEN6 != l_arch) &&
                                              (LIBXSMM_X86_AVX512_NVL != l_arch) ) ? 1 : 0;
    if ( 0 != l_is_quant ) {
      /* dequantization of A per vector */
      io_kcaps->u_m = 4.0;
    } else if ( 0 != l_f16c ) {
      /* per column a broadcast and a VCVTPH2PS (FMA ports), per vector two VCVTPH2PS from memory, two FMAs per block
         (EMR/Zen5/GNR: 2x6 beats 1x8 by 1.2x) */
      io_kcaps->u_mn = 2.0; io_kcaps->u_m = 4.0; io_kcaps->u_n = 2.0; io_kcaps->l_m = 2.0; io_kcaps->l_n = 1.0;
    } else if ( 0 != l_bf16_emu ) {
      io_kcaps->u_mn = 2.0; io_kcaps->u_m = 2.0; io_kcaps->l_m = 2.0; io_kcaps->u_n = 2.0; io_kcaps->l_n = 2.0; io_kcaps->passes = 2.0;
    } else if ( 0 != l_i8_emu ) {
      /* two passes: A unpacked per vector, B widened per column, VPMADDWD+VPADDD (SKX) or VPDPWSSD per accumulator */
      const unsigned int l_skx = ( (LIBXSMM_X86_AVX512_SKX == l_arch) || (LIBXSMM_X86_AVX512_VL256_SKX == l_arch) ) ? 1 : 0;
      io_kcaps->u_mn = (0 != l_skx) ? 4.0 : 2.0; io_kcaps->u_m = 6.0; io_kcaps->l_m = 2.0; io_kcaps->u_n = 2.0; io_kcaps->l_n = 2.0;
      io_kcaps->passes = (0 != l_skx) ? 0.5 : 2.0;
    }
    io_kcaps->fsdbcst = ( (0 == l_is_quant) && (0 == l_is_Ai8_Bf16) && (0 == l_i8_uu_ss) && (0 == l_is_flat) &&
                          ( !((LIBXSMM_DATATYPE_F16 == l_a) && (LIBXSMM_DATATYPE_F16 == l_b)) || (libxsmm_x86_is_f16_native_bcst_gemm( l_arch, i_xgemm_desc ) != 0) ) &&
                          !((LIBXSMM_DATATYPE_BF8 == l_a) && (LIBXSMM_DATATYPE_F16 == l_b)) && (LIBXSMM_DATATYPE_BF8 != l_ab) &&
                          (0 == l_bf16_vnni_nobcst) && (libxsmm_is_runtime_set_ld_gemm( i_xgemm_desc ) == 0) ) ? 1 : 0;
  }
}


LIBXSMM_API_INTERN void libxsmm_generator_gemm_x86_rb_get_kcaps( libxsmm_generated_code*            io_generated_code,
                                                                 const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                 const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                 const libxsmm_gemm_descriptor*     i_xgemm_desc_orig,
                                                                 libxsmm_x86_rb_kcaps*              o_kcaps ) {
  const unsigned int l_arch = io_generated_code->arch;
  const libxsmm_datatype l_a = (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_A_PREC( i_xgemm_desc->datatype );
  const libxsmm_datatype l_b = (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_B_PREC( i_xgemm_desc->datatype );
  const libxsmm_datatype l_c = (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype );
  const libxsmm_datatype l_a_orig = (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_A_PREC( i_xgemm_desc_orig->datatype );
  const libxsmm_datatype l_b_orig = (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_B_PREC( i_xgemm_desc_orig->datatype );
  const libxsmm_datatype l_c_orig = (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc_orig->datatype );
  /* predicates as the driver evaluates them: on the original descriptor (o) or the rewritten one */
  const unsigned int l_is_Ai4_Bf16_o = ( (0 != (i_xgemm_desc_orig->flags & LIBXSMM_GEMM_FLAG_VNNI_A)) && (LIBXSMM_DATATYPE_I4X2 == l_a_orig) &&
                                         (LIBXSMM_DATATYPE_F16 == l_b_orig) && ((LIBXSMM_DATATYPE_F16 == l_c_orig) || (LIBXSMM_DATATYPE_F32 == l_c_orig)) ) ? 1 : 0;
  const unsigned int l_is_Ai8_Bbf16_o = ( (LIBXSMM_DATATYPE_I8 == l_a_orig) && (libxsmm_x86_is_Amxfp4_Bbf16_gemm( i_xgemm_desc_orig ) == 0) &&
                                          (LIBXSMM_DATATYPE_BF16 == l_b_orig) && ((LIBXSMM_DATATYPE_BF16 == l_c_orig) || (LIBXSMM_DATATYPE_F32 == l_c_orig)) ) ? 1 : 0;
  const unsigned int l_is_Ai8_Bf16 = ( (LIBXSMM_DATATYPE_I8 == l_a) && (LIBXSMM_DATATYPE_F16 == l_b) &&
                                       ((LIBXSMM_DATATYPE_F16 == l_c) || (LIBXSMM_DATATYPE_F32 == l_c)) ) ? 1 : 0;
  const unsigned int l_col_scf = ( 0 != (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_USE_COL_VEC_SCF) ) ? 1 : 0;
  const unsigned int l_col_zpt = ( 0 != (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_USE_COL_VEC_ZPT) ) ? 1 : 0;
  const unsigned int l_mxk_zpt = ( 0 != (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_USE_MxK_ZPT) ) ? 1 : 0;
  libxsmm_x86_rb_regs* l_r = &(o_kcaps->reg_greedy);

  memset( o_kcaps, 0, sizeof(*o_kcaps) );
  libxsmm_generator_gemm_x86_rb_greedy_m( i_micro_kernel_config, i_xgemm_desc, l_arch, &(o_kcaps->m_max), &(o_kcaps->m_nomask) );
  o_kcaps->n_cap = libxsmm_generator_gemm_x86_rb_greedy_n_cap( i_xgemm_desc, l_arch );
  o_kcaps->n_fit = ( 3 < o_kcaps->n_cap ) ? 1 : 0;

  /* register formula of the greedy N blocking */
  l_r->r_total = i_micro_kernel_config->vector_reg_count;
  l_r->r_mn = 1;
  if ( (0 != l_is_Ai8_Bf16) || (0 != l_is_Ai4_Bf16_o) ) {
    /* scaling factor (and zero point) registers */
    unsigned int l_scf_m = ( 0 == l_col_scf ) ? ( (0 != l_is_Ai4_Bf16_o) ? 1 : 0 ) : ( (0 != l_is_Ai4_Bf16_o) ? 2 : 1 );
    const unsigned int l_scf_c = ( 0 == l_col_scf ) ? ( (0 != l_is_Ai4_Bf16_o) ? 3 : 1 ) : ( (0 != l_is_Ai4_Bf16_o) ? 2 : 0 );
    if ( 0 != l_col_zpt ) l_scf_m += 1;
    if ( (l_arch >= LIBXSMM_X86_AVX512_VL256_SKX) && (l_arch < LIBXSMM_X86_AVX512_SKX) && (0 == l_is_Ai4_Bf16_o) ) {
      l_r->r_n = 1; l_r->r_m = l_scf_m; l_r->r_c = 1 + l_scf_c;
    } else {
      l_r->r_m = 1 + l_scf_m; l_r->r_c = 1 + l_scf_c;
    }
  } else if ( 0 != l_is_Ai8_Bbf16_o ) {
    l_r->r_m = 1 + l_col_scf; l_r->r_c = 2 + (1 - l_col_scf);
  } else if ( libxsmm_x86_is_Ai4_Bi8_gemm( i_xgemm_desc_orig ) > 0 ) {
    l_r->r_m = 2 + ( ((0 != l_col_zpt) || (0 != l_mxk_zpt)) ? 1 : 0 ); l_r->r_c = 4;
  } else if ( libxsmm_x86_is_Ai2_Bi8_gemm( i_xgemm_desc_orig ) > 0 ) {
    l_r->r_m = 1; l_r->r_c = 4;
  } else if ( libxsmm_x86_is_Ai1_Bi8_gemm( i_xgemm_desc_orig ) > 0 ) {
    l_r->r_m = 1; l_r->r_c = 3;
  } else if ( (libxsmm_x86_is_f16_vnni_f32acc_emu_gemm( l_arch, i_xgemm_desc ) != 0) && (0 != (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A)) ) {
    if ( l_arch >= LIBXSMM_X86_AVX512_VL256_SKX ) {
      /* two pair-interleaved accumulators per block, one B broadcast per column, two A temporaries */
      l_r->r_mn = 2; l_r->r_n = 1; l_r->r_c = 2;
    } else {
      /* even/odd B broadcast per column plus two A temporaries */
      l_r->r_n = 2; l_r->r_c = 2;
    }
  } else if ( (libxsmm_x86_is_ABF16_BBF16_flat_cpx_gemm( io_generated_code, i_xgemm_desc_orig ) != 0) ||
              (libxsmm_x86_is_Ai16_Bi16_flat_gemm( i_xgemm_desc_orig ) != 0) || (libxsmm_x86_is_Ai8_Bi8_flat_gemm( i_xgemm_desc_orig ) != 0) ) {
    l_r->r_c = 8;
  } else if ( (l_arch >= LIBXSMM_X86_AVX2_SRF) && (l_arch < LIBXSMM_X86_AVX512_SKX) ) {
    l_r->r_n = 1; l_r->r_c = 1;
  } else {
    l_r->r_m = 1; l_r->r_c = 1;
  }

  o_kcaps->kind = LIBXSMM_X86_RB_KIND_GREEDY;
  if ( (LIBXSMM_DATATYPE_F32 == (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_ABC_COMMON_PREC( i_xgemm_desc_orig->datatype )) ||
       (LIBXSMM_DATATYPE_F64 == (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_ABC_COMMON_PREC( i_xgemm_desc_orig->datatype )) ) {
    o_kcaps->kind = LIBXSMM_X86_RB_KIND_FP;
  } else {
    libxsmm_generator_gemm_x86_rb_lp_caps( io_generated_code, i_micro_kernel_config, i_xgemm_desc, i_xgemm_desc_orig, o_kcaps );
  }

  /* tuned INT8/BF16 VNNI-A blocking: overrides the greedy limits (after lp_caps, which derives the limits of forced plans) */
  if ( (l_arch >= LIBXSMM_X86_AVX512_VL256_SKX) && (l_arch <= LIBXSMM_X86_ALLFEAT) &&
       (LIBXSMM_GENERATOR_GEMM_IS_U8S8_VNNI_A( i_xgemm_desc ) || LIBXSMM_GENERATOR_GEMM_IS_BF16_VNNI_A( i_xgemm_desc )) ) {
    const unsigned int l_m = (unsigned int)i_xgemm_desc->m, l_n = (unsigned int)i_xgemm_desc->n, l_k = (unsigned int)i_xgemm_desc->k;
    const unsigned int l_i8 = LIBXSMM_GENERATOR_GEMM_IS_U8S8_VNNI_A( i_xgemm_desc ) ? 1 : 0;
    o_kcaps->tuned = 1;
    o_kcaps->n_cap = ( 0 != l_i8 ) ? libxsmm_i8_heuristic_max_n_blocking( l_m, l_n, l_k, l_arch ) : libxsmm_bf16_heuristic_max_n_blocking( l_m, l_n, l_k, l_arch );
    o_kcaps->n_fit = ( 3 < o_kcaps->n_cap ) ? 1 : 0;
    /* M: only the default 4x16 blocking; not the 96 rows of I32 output, SKX, VL256, and the ACE tile kernels */
    if ( (l_arch >= LIBXSMM_X86_AVX512_SKX) && (l_arch < LIBXSMM_X86_AVX512_ACE1) && (64 == o_kcaps->m_max) && (16 == o_kcaps->m_nomask) ) {
      o_kcaps->m_max = ( 0 != l_i8 ) ? libxsmm_i8_heuristic_m_blocking( l_m, l_n, l_k, l_arch ) : libxsmm_bf16_heuristic_m_blocking( l_m, l_n, l_k, l_arch );
    }
  }
  LIBXSMM_UNUSED( l_c );
}


LIBXSMM_API_INTERN void libxsmm_generator_gemm_x86_rb_set_avx2_params( libxsmm_x86_rb_uarch* o_uarch, double i_fma_ipc, double i_fma_lat,
                                                                       double i_ld_ipc, double i_width, double i_c_per_acc,
                                                                       double i_areg_k, double i_strm_k ) {
  o_uarch->fma_ipc = i_fma_ipc; o_uarch->fma_lat = i_fma_lat; o_uarch->ld_ipc = i_ld_ipc; o_uarch->width = i_width;
  o_uarch->c_per_acc = i_c_per_acc; o_uarch->tile_const = 0.0; o_uarch->areg_k = i_areg_k; o_uarch->strm_k = i_strm_k;
  o_uarch->areg_f = 1.0; o_uarch->fp_uops = 1.0; o_uarch->b_shuf = 0.0; o_uarch->acck = 0; o_uarch->a_l2 = 2.5; o_uarch->br_const = 3.0;
}

/* models of the core types the code of i_arch runs on; returns their number. AVX2 parameters are effective values
   fitted to tile sweeps (samples/xgemm/perf_regression/fit_model.py, tiles with at least 6 accumulators), not documented uarch numbers */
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
  if ( (NULL != i_uarch->kcaps) && (LIBXSMM_X86_RB_KIND_LP == i_uarch->kcaps->kind) ) {
    const libxsmm_x86_rb_kcaps* l_kc = i_uarch->kcaps;
    if ( (i_m_vecs == 0) || (i_m_vecs > l_kc->max_vecs) || (i_layout != LIBXSMM_X86_RB_LAYOUT_LEGACY) ) {
      return 0;
    } else if ( 0 != l_kc->n_avx2 ) {
      return ( i_m_vecs == 1 ) ? 7 : ( (i_m_vecs == 4) ? 3 : (16 - i_m_vecs) / (i_m_vecs + 1) );
    } else if ( (i_m_vecs == 1) && (0 != l_kc->fsdbcst) ) {
      return 28;
    }
    return libxsmm_generator_gemm_x86_rb_regs_n( &(l_kc->reg_plan), i_m_vecs, l_kc->n_hard );
  } else if ( (i_m_vecs == 0) || (i_m_vecs > i_uarch->max_vecs) || (i_layout > i_uarch->max_layout) ) {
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

/* batches of a batch-reduce: the count is a runtime value, assumed 16 */
LIBXSMM_API_INTERN double libxsmm_generator_gemm_x86_rb_batches( const libxsmm_gemm_descriptor* i_xgemm_desc ) {
  return ( 0 != (i_xgemm_desc->flags & (LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE | LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS |
                                        LIBXSMM_GEMM_FLAG_BATCH_REDUCE_OFFSET)) ) ? 16.0 : 1.0;
}

/* cycles per batch and tile to rewrite the pointer arrays of an address batch-reduce (each M and N block step loops over them) */
LIBXSMM_API_INTERN double libxsmm_generator_gemm_x86_rb_br_ptr_cost( const libxsmm_gemm_descriptor* i_xgemm_desc ) {
  return ( 0 != (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS) ) ? 2.0 : 0.0;
}

/* cache lines of A per K step that a tile of i_m_block rows streams from L2; 0 if A stays in L1 (AVX-512 parts: 48 KB
   L1 of which A gets ~40 KB (EMR BR16: 36 KB stays, 43 KB streams), else 32 KB). Every M tile and N block re-streams
   all batches of a batch-reduce (EMR 33x1x61 BR16: M split 0.53x) */
LIBXSMM_API_INTERN double libxsmm_generator_gemm_x86_rb_a_lines( const libxsmm_x86_rb_uarch*    i_uarch,
                                                                 const libxsmm_gemm_descriptor* i_xgemm_desc,
                                                                 unsigned int                   i_m_block,
                                                                 unsigned int                   i_n ) {
  const unsigned int l_size = LIBXSMM_TYPESIZE( (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_A_PREC( i_xgemm_desc->datatype ) );
  const unsigned int l_col = (unsigned int)i_xgemm_desc->lda * l_size;
  /* LP kinds step over one VNNI pack of K (rows hold k_pack elements, steps are k_pack columns apart); packed sub-byte A: a_den per byte */
  const unsigned int l_lp = ( (NULL != i_uarch->kcaps) && (LIBXSMM_X86_RB_KIND_LP == i_uarch->kcaps->kind) ) ? 1 : 0;
  const unsigned int l_kp = ( (0 != l_lp) && (1 < i_uarch->kcaps->k_pack) ) ? i_uarch->kcaps->k_pack : 1;
  const unsigned int l_den = ( (0 != l_lp) && (1 < i_uarch->kcaps->a_den) ) ? i_uarch->kcaps->a_den : 1;
  const unsigned int l_step = LIBXSMM_MAX( 1, (l_col * l_kp) / l_den );
  const unsigned int l_bytes = LIBXSMM_MAX( 1, (i_m_block * l_size * l_kp) / l_den );
  const double l_l1 = ( (i_uarch->isa == LIBXSMM_X86_RB_ISA_VL512) || (i_uarch->isa == LIBXSMM_X86_RB_ISA_VL256) ) ? 40960.0 : 32768.0;
  unsigned int l_align = 64;
  if ( (double)l_col * (double)i_xgemm_desc->k * libxsmm_generator_gemm_x86_rb_batches( i_xgemm_desc ) / (double)l_den <= l_l1 ) return 0.0;
  while ( 0 != (l_step % l_align) ) l_align >>= 1;
  /* bytes plus the misalignment of the column starts; a tile of several columns reads at least one line per column
     (EMR F64 8x2x54 BR16: two 4-row tiles 0.66x, single-column tiles win: F32 16x1x41..100 Zen5 1.3-1.45x), lines
     across tile boundaries count once (CWF: touched lines lose 40-row AREG tiles, 0.89x); a full column shares lines
     with the next */
  return LIBXSMM_MIN( LIBXSMM_MAX( (i_n > 1) ? 1.0 : 0.0, (double)(l_bytes + 64 - l_align) / 64.0 ), (double)l_step / 64.0 );
}

/* i_batches > 1: batch-reduce, the K loop runs per batch and each batch costs loop overhead (CWF K=1: N block 2 vs 3) */
LIBXSMM_API_INTERN double libxsmm_generator_gemm_x86_rb_tile_cost( const libxsmm_x86_rb_uarch* i_uarch, unsigned int i_m_vecs,
                                                                   unsigned int i_n, unsigned int i_mask, unsigned int i_layout, unsigned int i_k,
                                                                   double i_a_lines, double i_batches, double i_br_ptr ) {
  if ( (NULL != i_uarch->kcaps) && (LIBXSMM_X86_RB_KIND_LP == i_uarch->kcaps->kind) ) {
    /* per microkernel step (one VNNI pack of K): vector ops, loads and the dependent accumulator updates */
    const libxsmm_x86_rb_kcaps* l_kc = i_uarch->kcaps;
    const double l_m = (double)i_m_vecs, l_n = (double)i_n, l_mn = l_m * l_n;
    const double l_steps = (double)LIBXSMM_UPDIV( LIBXSMM_MAX( i_k, 1 ), l_kc->k_pack );
    const double l_mcol = ( (0 != i_mask) && (0 != l_kc->mask_col) ) ? (l_n - 1.0) : 0.0;
    const double l_ops = l_kc->u_mn * l_mn + l_kc->u_m * (l_m + l_mcol) + l_kc->u_n * l_n;
    const double l_lds = l_kc->l_mn * l_mn + l_kc->l_m * (l_m + l_mcol) + l_kc->l_n * l_n + ( (0.0 < l_mcol) ? l_n : 0.0 );
    const unsigned int l_avx512 = ( (i_uarch->isa == LIBXSMM_X86_RB_ISA_VL512) || (i_uarch->isa == LIBXSMM_X86_RB_ISA_VL256) ) ? 1 : 0;
    const double l_batches = ( 0 != l_avx512 ) ? 1.0 : i_batches;
    /* the broadcast-operand kernel rotates over 4/2/1 accumulator sets when fully unrolled or with ACCK */
    const double l_acc_sets = ( (0 != l_kc->fsdbcst) && (i_m_vecs == 1) && ((l_steps <= 23.0) || (0 != i_uarch->acck)) ) ? ( (i_n >= 12) ? 1.0 : ( (i_n >= 6) ? 2.0 : 4.0 ) ) : 1.0;
    double l_t = l_ops / i_uarch->fma_ipc;
    l_t = LIBXSMM_MAX( l_t, l_lds / i_uarch->ld_ipc );
    l_t = LIBXSMM_MAX( l_t, l_kc->p_m * l_m + l_kc->p_n * l_n );
    l_t = LIBXSMM_MAX( l_t, l_kc->passes * i_uarch->fma_lat / LIBXSMM_MIN( l_acc_sets, l_steps ) );
    l_t = LIBXSMM_MAX( l_t, (l_ops + l_lds + 2.0 + ((i_mask != 0) ? i_uarch->mask_uops : 0.0)) / i_uarch->width );
    l_t = LIBXSMM_MAX( l_t, i_a_lines * i_uarch->a_l2 );
    LIBXSMM_UNUSED( i_layout );
    return l_batches * (l_steps * l_t + ((l_batches > 1.0) ? i_uarch->br_const : 0.0) + i_br_ptr) + i_uarch->c_per_acc * l_mn + i_uarch->tile_const;
  } else {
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
  return l_batches * ((double)i_k * l_t_k + ((l_batches > 1.0) ? i_uarch->br_const : 0.0) + i_br_ptr) + i_uarch->c_per_acc * l_fma + i_uarch->tile_const;
  }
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
    libxsmm_generator_gemm_x86_rb_a_lines( i_uarch, i_xgemm_desc, i_strip->m_block, l_n1 ), l_batches, libxsmm_generator_gemm_x86_rb_br_ptr_cost( i_xgemm_desc ) );
  if ( l_n2 != 0 ) {
    l_cost += (double)(l_N2 / l_n2) * libxsmm_generator_gemm_x86_rb_tile_cost( i_uarch, l_m_vecs, l_n2, l_mask, i_strip->layout, (unsigned int)i_xgemm_desc->k,
      libxsmm_generator_gemm_x86_rb_a_lines( i_uarch, i_xgemm_desc, i_strip->m_block, l_n2 ), l_batches, libxsmm_generator_gemm_x86_rb_br_ptr_cost( i_xgemm_desc ) );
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
                                                 libxsmm_generator_gemm_x86_rb_batches( i_xgemm_desc ), libxsmm_generator_gemm_x86_rb_br_ptr_cost( i_xgemm_desc ) );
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
                                                                             unsigned int                       i_arch,
                                                                             const libxsmm_x86_rb_kcaps*        i_kcaps ) {
  const unsigned int l_excl_flags = LIBXSMM_GEMM_FLAG_USE_XGEMM_EXT_ABI | LIBXSMM_GEMM_FLAG_VNNI_B |
                                    LIBXSMM_GEMM_FLAG_TRANS_A | LIBXSMM_GEMM_FLAG_DECOMPRESS_A_VIA_BITMASK;
  const libxsmm_datatype l_dt = (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_ABC_COMMON_PREC( i_xgemm_desc_orig->datatype );
  if ( ((i_arch < LIBXSMM_X86_SSE3) || (i_arch > LIBXSMM_X86_AVX2_SRF)) &&
       ((i_arch < LIBXSMM_X86_AVX512_VL256_SKX) || (i_arch > LIBXSMM_X86_AVX512_ACE2_HPC) || (i_arch == LIBXSMM_X86_AVX512_VL128_SKX)) ) return 0;
  if ( LIBXSMM_X86_RB_KIND_GREEDY == i_kcaps->kind ) return 0;
  if ( LIBXSMM_X86_RB_KIND_FP == i_kcaps->kind ) {
    /* F32/F64 never take AMX; on ACE2_HPC they use the TOP1PS/TOP1PD outer-product kernel */
    if ( libxsmm_x86_is_ace_hpc_gemm( i_arch, i_xgemm_desc_orig ) != 0 ) return 0;
    if ( l_dt != (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_COMP_PREC( i_xgemm_desc_orig->datatype ) ) return 0;
    if ( (i_xgemm_desc_orig->flags & LIBXSMM_GEMM_FLAG_VNNI_A) != 0 ) return 0;
  }
  if ( (i_xgemm_desc_orig->flags & l_excl_flags) != 0 ) return 0;
  if ( libxsmm_is_runtime_set_ld_gemm( i_xgemm_desc_orig ) != 0 ) return 0;
  if ( (i_micro_kernel_config->vnni_format_C != 0) || (i_xgemm_desc->m != i_xgemm_desc_orig->m) ) return 0;
  return 1;
}

/* K <= 23 is fully unrolled and already uses the acc sets; for tiny K the extra zero/reduce costs (EMR: K=1 0.77x).
   LP kernels: the broadcast-operand kernel only, its sets are reduced with the configuration's (typed) vector add */
LIBXSMM_API_INTERN unsigned int libxsmm_generator_gemm_x86_rb_acck_on( const libxsmm_x86_rb_uarch* i_uarch, const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                        unsigned int i_k ) {
  const char *const l_env_acck = getenv("LIBXSMM_X86_GEMM_RB_ACCK");
  const unsigned int l_kind_ok = ( (NULL == i_uarch->kcaps) || (LIBXSMM_X86_RB_KIND_FP == i_uarch->kcaps->kind) ||
                                   ( (LIBXSMM_X86_RB_KIND_LP == i_uarch->kcaps->kind) && (0 != i_uarch->kcaps->fsdbcst) &&
                                     (LIBXSMM_X86_INSTR_UNDEF != i_micro_kernel_config->vadd_instruction) ) ) ? 1 : 0;
  return ( (0 != l_kind_ok) && ((NULL == l_env_acck) || (0 != atoi(l_env_acck))) && (i_k > 23) &&
           ((i_uarch->isa == LIBXSMM_X86_RB_ISA_VL512) || (i_uarch->isa == LIBXSMM_X86_RB_ISA_VL256)) ) ? 1 : 0;
}

/* K-loop options of the planner, on by default (LIBXSMM_X86_GEMM_RB_ACCK=0 / _CPF=0 disable) */
LIBXSMM_API_INTERN void libxsmm_generator_gemm_x86_rb_plan_kopts( libxsmm_x86_rb_plan*               io_plan,
                                                                  const libxsmm_x86_rb_uarch*        i_uarch,
                                                                  const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                  const libxsmm_gemm_descriptor*     i_xgemm_desc ) {
  const char *const l_env_cpf = getenv("LIBXSMM_X86_GEMM_RB_CPF");
  const unsigned int l_vlen = i_micro_kernel_config->vector_length;
  const unsigned int l_k = (unsigned int)i_xgemm_desc->k;
  const unsigned int l_acck = libxsmm_generator_gemm_x86_rb_acck_on( i_uarch, i_micro_kernel_config, l_k );
  const unsigned int l_cpf_env = ( NULL != l_env_cpf ) ? (unsigned int)atoi(l_env_cpf) : 3;
  /* 1: current tile (needs a K loop to hide the latency), 2: next M tile, 3 (default): by K. Cold-C bench (EMR/GNR/Zen5,
     C from memory): K >= 64 this tile +12-52%, K = 16 next tile +10-24%, K = 4 next tile -5..-11%; hot C <= 1% cost */
  const unsigned int l_cpf = ( (1 == l_cpf_env) && (l_k > 23) ) ? 1 : ( (2 == l_cpf_env) ? 2 :
                             ( (3 == l_cpf_env) ? ( (l_k > 23) ? 1 : ((l_k >= 16) ? 2 : 0) ) : 0 ) );
  unsigned int l_p, l_s;
  for ( l_p = 0; l_p < io_plan->n_pass; ++l_p ) {
    for ( l_s = 0; l_s < io_plan->pass[l_p].n_mseg; ++l_s ) {
      libxsmm_x86_rb_mseg* l_seg = &(io_plan->pass[l_p].mseg[l_s]);
      if ( (l_acck != 0) && (l_seg->m_block <= l_vlen) ) l_seg->layout = LIBXSMM_X86_RB_LAYOUT_ACCK;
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
                                                                           const libxsmm_x86_rb_kcaps*        i_kcaps,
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
  const unsigned int l_f16_bcst = libxsmm_x86_is_f16_native_bcst_gemm( i_arch, i_xgemm_desc );
  unsigned int l_n_best = 0, l_mv, l_max_vecs, l_n_uarch, l_u, l_t;
  double l_best_score = -1.0;

  /* empty C: no N passes (the emitter expects at least one M segment per pass, the planner a non-zero N) */
  if ( (0 == i_xgemm_desc->m) || (0 == i_xgemm_desc->n) ) {
    memset( o_plan, 0, sizeof(*o_plan) );
    return 0;
  }

  /* LIBXSMM_X86_GEMM_REGBLOCK=0 keeps the historic blocking; K=0 has no K loop to optimize */
  if ( ((NULL != l_env) && (0 == atoi(l_env))) || (l_vlen == 0) || (0 == i_xgemm_desc->k) ||
       (libxsmm_generator_gemm_x86_rb_is_applicable( i_micro_kernel_config, i_xgemm_desc, i_xgemm_desc_orig, i_arch, i_kcaps ) == 0) ) {
    return libxsmm_generator_gemm_x86_rb_plan_legacy( o_plan, i_kcaps, i_xgemm_desc, i_n_N, i_n_n );
  }
  l_n_uarch = libxsmm_generator_gemm_x86_rb_get_uarch( i_arch, l_uarchs );
  for ( l_u = 0; l_u < l_n_uarch; ++l_u ) {
    l_uarchs[l_u].kcaps = i_kcaps;
    /* the low-precision microkernels have no AREG layout and no ACCK sets */
    if ( LIBXSMM_X86_RB_KIND_LP == i_kcaps->kind ) {
      l_uarchs[l_u].max_vecs = i_kcaps->max_vecs; l_uarchs[l_u].max_layout = LIBXSMM_X86_RB_LAYOUT_LEGACY; l_uarchs[l_u].areg_max_vecs = 0;
    }
    /* native F16 on Zen6: single-vector blocks keep their rate when A streams from L2 (64x1, 128x1 up to K=1024) */
    if ( 0 != l_f16_bcst ) l_uarchs[l_u].a_l2 = 1.0;
  }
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

  /* tuned INT8/BF16 VNNI-A kernels: the heuristics define the plan, the cost model is not consulted */
  if ( 0 != i_kcaps->tuned ) {
    return libxsmm_generator_gemm_x86_rb_plan_legacy( o_plan, i_kcaps, i_xgemm_desc, i_n_N, i_n_n );
  }

  if ( libxsmm_generator_gemm_x86_rb_plan_legacy( &l_legacy, i_kcaps, i_xgemm_desc, i_n_N, i_n_n ) != 0 ) {
    return libxsmm_generator_gemm_x86_rb_plan_legacy( o_plan, i_kcaps, i_xgemm_desc, i_n_N, i_n_n );
  }
  for ( l_t = 0; l_t < l_n_uarch; ++l_t ) {
    l_legacy_cost[l_t] = libxsmm_generator_gemm_x86_rb_plan_cost( &l_uarchs[l_t], i_xgemm_desc, l_vlen, &l_legacy );
  }
  /* candidates are scored with the accumulator sets kopts will emit, the legacy estimate above without (planner-off code) */
  for ( l_t = 0; l_t < l_n_uarch; ++l_t ) {
    l_uarchs[l_t].acck = libxsmm_generator_gemm_x86_rb_acck_on( &l_uarchs[l_t], i_micro_kernel_config, (unsigned int)i_xgemm_desc->k );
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
      /* native F16 on Zen6: for short K the FMA latency overlaps with the next tile or call, single-vector strips only add
         loads and tile overhead (64x1x32: 0.75x); from K=64 (masked remainder: 128) on their accumulator sets win (64x1x512: 1.7x) */
      if ( (1 == l_mv) && (l_m > l_vlen) && (0 != l_f16_bcst) && ((( 0 == (l_m % l_vlen) ) ? 64u : 128u) > i_xgemm_desc->k) ) continue;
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
      fprintf( stderr, " m %u+%u/%u%s%s%s%s", l_pass->mseg[l_s].m_off, l_pass->mseg[l_s].m_range,
               l_pass->mseg[l_s].m_block, (0 != l_pass->mseg[l_s].use_mask) ? "m" : "",
               (LIBXSMM_X86_RB_LAYOUT_AREG == l_pass->mseg[l_s].layout) ? "a" : "",
               (LIBXSMM_X86_RB_LAYOUT_ACCK == l_pass->mseg[l_s].layout) ? "k" : "",
               (1 == l_pass->mseg[l_s].c_prefetch) ? "p" : ((2 == l_pass->mseg[l_s].c_prefetch) ? "q" : "") );
    }
    fprintf( stderr, "]" );
  }
  fprintf( stderr, "\n" );
}
