/******************************************************************************
* Copyright (c) Intel Corporation - All rights reserved.                      *
* This file is part of the LIBXSMM library.                                   *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/libxsmm/libxsmm/                    *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
/* Alexander Heinecke, Evangelos Georganas (Intel Corp.)
******************************************************************************/
#include "generator_mateltwise_transform_avx512.h"
#include "generator_gemm_avx512_microkernel.h"
#include "generator_gemm_x86_regblock.h"
#include "generator_x86_instructions.h"
#include "generator_common_x86.h"
/* --- INT8 VNNI-A blocking heuristics --- */
/* Accumulator chain count for latency hiding (fsdbcst path ONLY, m_blocking=16).
 * More chains = better VPDPBUSD pipeline utilisation.
 * Capped at k_iters (= k_blocking base value). Default base=4 -> cap=4.
 * To unlock higher n_accs, raise k_blocking base in function 1. */
static inline unsigned int libxsmm_i8_heuristic_n_accs(unsigned int n_blocking, unsigned int k_iters) {
  unsigned int l_n_accs;

  if (n_blocking == 0)
    return 1;

  l_n_accs = 31 / n_blocking;
  if (k_iters <= 4 && n_blocking >= 6 && l_n_accs > 2) {
    l_n_accs = 2;
  }

  if (l_n_accs * n_blocking > 31)
    l_n_accs = 31 / n_blocking;
  if (l_n_accs > k_iters)
    l_n_accs = k_iters;
  if (l_n_accs < 1)
    l_n_accs = 1;
  return l_n_accs;
}

/* nofsdbcst (m>16) A-matrix prefetch distance in K-iterations.
 * Controls PREFETCHT0 emission: how many K-iterations ahead to prefetch A.
 * 0 = no prefetch (default, same as env var LIBXSMM_GEMM_K_A_PF_DIST not set).
 * 1-8 = prefetch distance. Each K-iter processes k_blocking*4 A-bytes per m-vector.
 * Only activates when the caller has AL2 prefetch enabled. */
static inline unsigned int libxsmm_i8_heuristic_prefetch_distance(
  unsigned int m, unsigned int n, unsigned int k, unsigned int arch, unsigned int m_blocking, unsigned int k_iters) {
  (void)m;
  (void)n;
  (void)k;
  (void)arch;
  (void)m_blocking;
  (void)k_iters;
  /* PROVEN HARMFUL on Zen 5 (Run 7): distance>0 always regresses.
   * Default distance=1 matches Zen 5 L1->L2 latency. DO NOT change. */
  return 0;
}

/* --- end INT8 VNNI-A blocking heuristics --- */

/* --- BF16 VNNI-A blocking heuristics (microkernel) --- */

static inline unsigned int libxsmm_bf16_heuristic_n_accs(
  unsigned int n_blocking, unsigned int k_iters, unsigned int m, unsigned int n) {
  unsigned int l_n_accs;
  (void)m;
  (void)n;

  if (n_blocking == 1) {
    l_n_accs = (k_iters < 8) ? k_iters : 8;
    if (l_n_accs < 1)
      l_n_accs = 1;
    return l_n_accs;
  }

  if (n_blocking >= 16)
    l_n_accs = 1;
  else if (n_blocking >= 11)
    l_n_accs = 2;
  else if (n_blocking >= 8)
    l_n_accs = 3;
  else if (n_blocking >= 6)
    l_n_accs = 4;
  else
    l_n_accs = 5;

  if (n_blocking > 0 && l_n_accs * n_blocking > 31)
    l_n_accs = 31 / n_blocking;
  if (l_n_accs > k_iters)
    l_n_accs = k_iters;
  if (l_n_accs < 1)
    l_n_accs = 1;
  return l_n_accs;
}

static inline unsigned int libxsmm_bf16_heuristic_prefetch_distance(
  unsigned int m, unsigned int n, unsigned int k, unsigned int arch, unsigned int m_blocking, unsigned int k_iters) {
  (void)m;
  (void)n;
  (void)k;
  (void)arch;
  (void)m_blocking;
  (void)k_iters;
  return 0;
}
/* --- end BF16 VNNI-A blocking heuristics --- */

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_avx512_kloop_kernel( libxsmm_generated_code*            io_generated_code,
                                                 const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                 const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                 const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                 const unsigned int                 i_m_blocking,
                                                 const unsigned int                 i_n_blocking,
                                                 const unsigned int                 i_k_blocking )
{
  unsigned int l_k = 0;
  unsigned int l_k_pack_factor = 1;
  unsigned int l_m_vector = ( i_m_blocking % i_micro_kernel_config->vector_length  == 0 ) ? i_m_blocking/i_micro_kernel_config->vector_length : (i_m_blocking/i_micro_kernel_config->vector_length)+1;
  unsigned int l_is_Abf8_Bf16_gemm = ((LIBXSMM_DATATYPE_BF8 == LIBXSMM_GEMM_GETENUM_A_PREC( i_xgemm_desc->datatype )) &&
                                     (LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_B_PREC( i_xgemm_desc->datatype ))) ? 1 : 0;
  /* On main i4 x f16 used A=I8, so l_is_Ai8_Bf16_gemm was 1 and the whole f16/i8 load+dequant
   * path was reused. Our refactor encodes A as I4X2, so include the i4f16 case here to honor that. */
  unsigned int l_is_Ai8_Bf16_gemm = (((LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_A_PREC( i_xgemm_desc->datatype )) &&
                                      (LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_B_PREC( i_xgemm_desc->datatype ))) ||
                                     (((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) > 0) &&
                                      (LIBXSMM_DATATYPE_I4X2 == LIBXSMM_GEMM_GETENUM_A_PREC( i_xgemm_desc->datatype )) &&
                                      (LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_B_PREC( i_xgemm_desc->datatype )) &&
                                      ((LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype )) || (LIBXSMM_DATATYPE_F32 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype ))))) ? 1 : 0;
  unsigned int l_is_Ai8_Bbf16_gemm = ((LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_A_PREC( i_xgemm_desc->datatype )) && (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_B_PREC( i_xgemm_desc->datatype ))) ? 1 : 0;
  unsigned int l_is_Ai4_Bf16_gemm = (((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) > 0) &&
                                     ((LIBXSMM_DATATYPE_I4X2 == LIBXSMM_GEMM_GETENUM_A_PREC( i_xgemm_desc->datatype )) &&
                                      (LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_B_PREC( i_xgemm_desc->datatype )) &&
                                      ((LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype )) || (LIBXSMM_DATATYPE_F32 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype ))))) ? 1 : 0;
  unsigned int l_is_Ai4_Bi8_gemm = libxsmm_x86_is_Ai4_Bi8_gemm(i_xgemm_desc);
  unsigned int l_is_Ai2_Bi8_gemm = libxsmm_x86_is_Ai2_Bi8_gemm(i_xgemm_desc);
  unsigned int l_is_Ai1_Bi8_gemm = libxsmm_x86_is_Ai1_Bi8_gemm(i_xgemm_desc);
  unsigned int l_is_Af16_Bf16_gemm =((LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_A_PREC( i_xgemm_desc->datatype )) &&
                                     (LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_B_PREC( i_xgemm_desc->datatype ))) ? 1 : 0;
  unsigned int l_is_Ai8_Bbf16_gemm_bf16fma = ((l_is_Ai8_Bbf16_gemm > 0) && (i_micro_kernel_config->vmul_instruction == LIBXSMM_X86_INSTR_VDPBF16PS)) ? 1 : 0;

  unsigned int l_is_i8_uu_ss_gemm = (LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) &&
                                    ( ( (LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) == 0) && (LIBXSMM_GEMM_GETENUM_B_UNSIGNED(i_xgemm_desc->datatype) == 0) ) ||
                                      ( (LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) >  0) && (LIBXSMM_GEMM_GETENUM_B_UNSIGNED(i_xgemm_desc->datatype) >  0) ) );
  unsigned int l_is_not_cpx_bf16 = ((io_generated_code->arch != LIBXSMM_X86_AVX512_CPX) && (io_generated_code->arch != LIBXSMM_X86_AVX512_ZEN6) && (io_generated_code->arch != LIBXSMM_X86_AVX512_NVL) && (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) > 0));
  unsigned int l_is_Ai16_Bi16_flat_gemm = libxsmm_x86_is_Ai16_Bi16_flat_gemm(i_xgemm_desc);
  unsigned int l_is_Ai8_Bi8_flat_gemm = libxsmm_x86_is_Ai8_Bi8_flat_gemm(i_xgemm_desc);
  unsigned int l_is_ABF16_BBF16_flat_cpx_gemm = libxsmm_x86_is_ABF16_BBF16_flat_cpx_gemm(io_generated_code, i_xgemm_desc);
  unsigned int l_ace_is_avnni = ( ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) == 0) &&
                                    ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A)  != 0) );
  unsigned int l_ace_is_atrans = ( ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) != 0) &&
                                     ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A)  == 0) );
  unsigned int l_ace_is_bvnni_trans = ( ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) != 0) &&
                                    ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_B)  != 0) );
  unsigned int l_ace_is_btrans = ( ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) != 0) &&
                                     ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_B)  == 0) );
  unsigned int l_is_Amx8_Bmx8_gemm = libxsmm_x86_is_Amx8_Bmx8_gemm(i_xgemm_desc);
  unsigned int l_is_Amxfp6_Bmxfp6_gemm = libxsmm_x86_is_Amxfp6_Bmxfp6_gemm(i_xgemm_desc);
  unsigned int l_is_Af32_Bf32_ace_fp32_via_bf16_gemm = (libxsmm_generator_gemm_use_ace_fp32_via_bf16( i_xgemm_desc ) != 0) ? 1 : 0;
  unsigned int l_ace_disable_pf = 0;

  if ( libxsmm_x86_is_ace_hpc_gemm( io_generated_code->arch, i_xgemm_desc ) != 0 ) {
    libxsmm_generator_gemm_avx512_microkernel_ace_hpc( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config,
                                                       i_xgemm_desc, i_m_blocking, i_n_blocking, i_k_blocking );
    return;
  }

  if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == LIBXSMM_GEMM_FLAG_VNNI_A ) {
    l_k_pack_factor = ( (l_is_Ai4_Bi8_gemm > 0) || (l_is_Ai2_Bi8_gemm > 0) || (l_is_Ai1_Bi8_gemm > 0) )
      ? libxsmm_cpuid_dot_pack_factor( LIBXSMM_DATATYPE_I8 )
      : libxsmm_cpuid_dot_pack_factor( (libxsmm_x86_is_mixed_fp8_gemm( i_xgemm_desc ) != 0) ? (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_A_PREC_RAW( i_xgemm_desc->datatype ) : (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) );
  }
  if ( (l_is_Ai16_Bi16_flat_gemm != 0) || (l_is_Ai8_Bi8_flat_gemm != 0) || (l_is_ABF16_BBF16_flat_cpx_gemm != 0) ) {
    l_k_pack_factor = libxsmm_cpuid_dot_pack_factor( (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) );
  }

  if (  ( l_m_vector == 1 ) &&
        ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_DECOMPRESS_A_VIA_BITMASK) == 0) &&
        (l_is_Abf8_Bf16_gemm == 0) && (l_is_Ai8_Bf16_gemm == 0) && (l_is_Ai8_Bbf16_gemm == 0) && (l_is_Ai4_Bf16_gemm == 0) &&
        (l_is_Ai4_Bi8_gemm == 0) && ((l_is_Af16_Bf16_gemm == 0) || (libxsmm_x86_is_f16_native_bcst_gemm( io_generated_code->arch, i_xgemm_desc ) != 0)) && (l_is_i8_uu_ss_gemm == 0) && (l_is_Ai2_Bi8_gemm == 0) && (l_is_Ai1_Bi8_gemm == 0) &&
        (LIBXSMM_DATATYPE_BF8 != LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) ) &&
        (l_is_not_cpx_bf16 == 0) && (libxsmm_is_runtime_set_ld_gemm( i_xgemm_desc) == 0) &&
        (libxsmm_generator_gemm_avx512_use_ace(io_generated_code, i_xgemm_desc) == 0) &&
        (l_is_ABF16_BBF16_flat_cpx_gemm == 0) && (l_is_Ai16_Bi16_flat_gemm == 0) && (l_is_Ai8_Bi8_flat_gemm == 0) ) {
    libxsmm_generator_gemm_avx512_microkernel_fsdbcst( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config,
                                                       i_xgemm_desc, i_n_blocking, i_k_blocking );
  } else {
    void (*l_generator_microkernel)(libxsmm_generated_code*, const libxsmm_gp_reg_mapping*, const libxsmm_micro_kernel_config*,
                                    const libxsmm_gemm_descriptor*, const unsigned int, const unsigned int);

    if (l_is_Ai8_Bbf16_gemm > 0 || l_is_Ai4_Bf16_gemm > 0 || ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_DECOMPRESS_A_VIA_BITMASK) > 0) || l_is_Ai4_Bi8_gemm > 0 || l_is_Ai2_Bi8_gemm > 0 || l_is_Ai1_Bi8_gemm > 0) {
      if (l_is_Ai8_Bbf16_gemm_bf16fma > 0 || l_is_Ai4_Bf16_gemm > 0) {
        l_k_pack_factor = 2;
      } else if (l_is_Ai4_Bi8_gemm > 0) {
        l_k_pack_factor *= 2;
      } else if (l_is_Ai2_Bi8_gemm > 0 || l_is_Ai1_Bi8_gemm > 0) {
        l_k_pack_factor = 4;
      } else {
        l_k_pack_factor = 1;
      }
      l_generator_microkernel = libxsmm_generator_gemm_avx512_microkernel_nofsdbcst;
    } else if ( (io_generated_code->arch >= LIBXSMM_X86_AVX512_VL256_SKX) && (io_generated_code->arch < LIBXSMM_X86_AVX512_SKX) ) {
      if ( (libxsmm_x86_is_f16_vnni_f32acc_emu_gemm( io_generated_code->arch, i_xgemm_desc ) != 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) > 0) ) {
        l_generator_microkernel = libxsmm_generator_gemm_avx512_microkernel_f16_vnni_f16c;
      } else if ( (io_generated_code->arch != LIBXSMM_X86_AVX512_VL256_CPX) && (io_generated_code->arch != LIBXSMM_X86_AVX512_VL256_NVL) && ( LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) ) {
        l_generator_microkernel = libxsmm_generator_gemm_avx512_microkernel_m8_bf16_emu_nofsdbcst;
      } else if ( (l_is_i8_uu_ss_gemm != 0) && (io_generated_code->arch != LIBXSMM_X86_AVX512_VL256_NVL) ) {
        l_generator_microkernel = libxsmm_generator_gemm_avx512_microkernel_m8_i8_ss_uu_emu_nofsdbcst;
      } else {
        l_generator_microkernel = libxsmm_generator_gemm_avx512_microkernel_m8_nofsdbcst;
      }
    } else if ( (libxsmm_generator_gemm_avx512_use_ace(io_generated_code, i_xgemm_desc) != 0) && (l_is_Af32_Bf32_ace_fp32_via_bf16_gemm != 0) ) {
      /* ACE FP32 emulated via BF16: A and B precisions are F32. */
      l_ace_disable_pf = 1;
      if ( ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) == 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) == 0) ) {
        l_k_pack_factor = 4;
      } else if ( ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) == 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) != 0) ) {
        l_k_pack_factor = 2;
      } else if ( ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) != 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) == 0) ) {
        l_k_pack_factor = 4;
      } else if ( ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) != 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) != 0) ) {
        l_k_pack_factor = 4;
      } else {
        /* shouldn't happen */
      }
      l_generator_microkernel = libxsmm_generator_gemm_avx512_microkernel_ace_fp32_via_bf16;
    } else if ( (libxsmm_generator_gemm_avx512_use_ace(io_generated_code, i_xgemm_desc) != 0) && ( ( libxsmm_x86_is_16bit_ace_gemm( io_generated_code->arch, i_xgemm_desc ) != 0 ) ||
                                                                                                   ( libxsmm_x86_is_fp8_gemm( i_xgemm_desc ) != 0 ) ||
                                                                                                   ( libxsmm_x86_is_int8_gemm( i_xgemm_desc ) != 0 ) ||
                                                                                                   ( LIBXSMM_DATATYPE_MXBF8  == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) ||
                                                                                                   ( LIBXSMM_DATATYPE_MXHF8  == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) ||
                                                                                                   ( LIBXSMM_DATATYPE_MXINT8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) ||
                                                                                                   ( LIBXSMM_DATATYPE_MXBF6  == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) ||
                                                                                                   ( LIBXSMM_DATATYPE_MXHF6  == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) ||
                                                                                                   ( l_is_Amxfp6_Bmxfp6_gemm != 0 ) ||
                                                                                                   ( LIBXSMM_DATATYPE_MXFP4X2  == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) ||
                                                                                                   ( LIBXSMM_DATATYPE_NVFP4X2  == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) ||
                   ( libxsmm_x86_is_Amxint4_Bmxint4_gemm( i_xgemm_desc ) != 0 ) ) ) {
      if ( ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) != 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) == 0) &&
           ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_B) != 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) != 0) ) {
        if ( libxsmm_x86_is_Amx4_Bmx4_gemm( i_xgemm_desc ) != 0 ) {
          l_k_pack_factor = libxsmm_generator_gemm_mx_block_size( i_xgemm_desc );
          l_ace_disable_pf = 1;
          if (io_generated_code->arch < LIBXSMM_X86_AVX512_ACE2) {
            l_generator_microkernel = libxsmm_generator_gemm_avx512_microkernel_ace_mxfp4_via_mxfp8;
          } else {
            l_generator_microkernel = libxsmm_generator_gemm_avx512_microkernel_ace_mxfp8_mxfp4;
          }
        } else if (l_is_Amx8_Bmx8_gemm > 0) {
          l_k_pack_factor = 32;
          l_ace_disable_pf = 1;
          l_generator_microkernel = libxsmm_generator_gemm_avx512_microkernel_ace_mxfp8_mxfp4;
        } else if (l_is_Amxfp6_Bmxfp6_gemm > 0) {
          l_k_pack_factor = 32;
          l_ace_disable_pf = 1;
          l_generator_microkernel = libxsmm_generator_gemm_avx512_microkernel_ace_mxfp6_via_mxfp8;
        } else {
          if ( i_k_blocking % (4*l_k_pack_factor) == 0 ) {
            l_k_pack_factor = 4*l_k_pack_factor;
            l_generator_microkernel = libxsmm_generator_gemm_avx512_microkernel_ace_unrollk4;
          } else {
            l_generator_microkernel = libxsmm_generator_gemm_avx512_microkernel_ace;
          }
        }
      } else if ( libxsmm_generator_gemm_use_inline_transform_ace( io_generated_code, i_xgemm_desc ) != 0 ) {
        if ( libxsmm_x86_is_fp8_gemm( i_xgemm_desc ) != 0 ) {
          l_k_pack_factor = 16;
        } else if ( libxsmm_x86_is_int8_gemm( i_xgemm_desc ) != 0 ) {
          l_k_pack_factor = 16;
        } else if ( libxsmm_x86_is_16bit_ace_gemm( io_generated_code->arch, i_xgemm_desc ) != 0 ) {
          l_k_pack_factor = 8;
        } else {
          /* shouldn't happen */
        }
        l_generator_microkernel = libxsmm_generator_gemm_avx512_microkernel_ace_unrollk4_inline_trans;
      } else {
        /* shouldn't happen */
        LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_GENERAL );
        return;
      }
    } else if ( (libxsmm_x86_is_f16_vnni_f32acc_emu_gemm( io_generated_code->arch, i_xgemm_desc ) != 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) > 0) ) {
      l_generator_microkernel = libxsmm_generator_gemm_avx512_microkernel_f16_vnni_f16c;
    } else if ( (io_generated_code->arch != LIBXSMM_X86_AVX512_CPX) && (io_generated_code->arch != LIBXSMM_X86_AVX512_ZEN6) && (io_generated_code->arch != LIBXSMM_X86_AVX512_NVL) && (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) ) {
      l_generator_microkernel = libxsmm_generator_gemm_avx512_microkernel_bf16_emu_nofsdbcst;
    } else if ( (l_is_i8_uu_ss_gemm != 0) && (io_generated_code->arch != LIBXSMM_X86_AVX512_NVL) ) {
      l_generator_microkernel = libxsmm_generator_gemm_avx512_microkernel_i8_ss_uu_emu_nofsdbcst;
    } else {
      l_generator_microkernel = libxsmm_generator_gemm_avx512_microkernel_nofsdbcst;
    }

    for ( l_k = 0; l_k < i_k_blocking; l_k += l_k_pack_factor) {
      if ( (libxsmm_generator_gemm_avx512_use_ace(io_generated_code, i_xgemm_desc) != 0) && (i_k_blocking == 4*l_k_pack_factor) && (l_k_pack_factor == 8) && (l_ace_disable_pf == 0) ) {
        libxsmm_micro_kernel_config l_micro_kernel_config;
        memcpy( &l_micro_kernel_config, i_micro_kernel_config, sizeof(libxsmm_micro_kernel_config) );
        if ( (l_ace_is_avnni != 0) && (l_ace_is_bvnni_trans != 0) ) {
          if ( l_k ==  0 ) {
            l_micro_kernel_config.ace_a_prefetch_ctrl = 1;
            l_micro_kernel_config.ace_b_prefetch_ctrl = 1;
          } else if ( l_k == l_k_pack_factor ) {
            l_micro_kernel_config.ace_a_prefetch_ctrl = 1;
            l_micro_kernel_config.ace_b_prefetch_ctrl = 1;
          } else if ( l_k == 2*l_k_pack_factor ) {
            l_micro_kernel_config.ace_a_prefetch_ctrl = 1;
            l_micro_kernel_config.ace_b_prefetch_ctrl = 1;
          } else if ( l_k == 3*l_k_pack_factor ) {
            l_micro_kernel_config.ace_a_prefetch_ctrl = 1;
            l_micro_kernel_config.ace_b_prefetch_ctrl = 1;
          }
        } else if ( (l_ace_is_atrans != 0) && (l_ace_is_btrans == 0) ) {
          if ( l_k ==  0 ) {
            l_micro_kernel_config.ace_a_prefetch_ctrl = 1;
            l_micro_kernel_config.ace_b_prefetch_ctrl = 0;
          } else if ( l_k == l_k_pack_factor ) {
            l_micro_kernel_config.ace_a_prefetch_ctrl = 0;
            l_micro_kernel_config.ace_b_prefetch_ctrl = 1;
          } else if ( l_k == 2*l_k_pack_factor ) {
            l_micro_kernel_config.ace_a_prefetch_ctrl = 2;
            l_micro_kernel_config.ace_b_prefetch_ctrl = 0;
          } else if ( l_k == 3*l_k_pack_factor ) {
            l_micro_kernel_config.ace_a_prefetch_ctrl = 0;
            l_micro_kernel_config.ace_b_prefetch_ctrl = 2;
          }
        } else if ( ((l_ace_is_atrans == 0) && (l_ace_is_avnni == 0) && (l_ace_is_btrans == 0)) ||
                    ((l_ace_is_atrans == 0) && (l_ace_is_avnni != 0) && (l_ace_is_btrans == 0))    ) {
          if ( l_k ==  0 ) {
            l_micro_kernel_config.ace_a_prefetch_ctrl = 1;
            l_micro_kernel_config.ace_b_prefetch_ctrl = 0;
          } else if ( l_k == l_k_pack_factor ) {
            l_micro_kernel_config.ace_a_prefetch_ctrl = 1;
            l_micro_kernel_config.ace_b_prefetch_ctrl = 1;
          } else if ( l_k == 2*l_k_pack_factor ) {
            l_micro_kernel_config.ace_a_prefetch_ctrl = 1;
            l_micro_kernel_config.ace_b_prefetch_ctrl = 0;
          } else if ( l_k == 3*l_k_pack_factor ) {
            l_micro_kernel_config.ace_a_prefetch_ctrl = 1;
            l_micro_kernel_config.ace_b_prefetch_ctrl = 2;
          }
        } else if ( (l_ace_is_atrans != 0) && (l_ace_is_btrans != 0) ) {
          if ( l_k ==  0 ) {
            l_micro_kernel_config.ace_a_prefetch_ctrl = 1;
            l_micro_kernel_config.ace_b_prefetch_ctrl = 1;
          } else if ( l_k == l_k_pack_factor ) {
            l_micro_kernel_config.ace_a_prefetch_ctrl = 0;
            l_micro_kernel_config.ace_b_prefetch_ctrl = 1;
          } else if ( l_k == 2*l_k_pack_factor ) {
            l_micro_kernel_config.ace_a_prefetch_ctrl = 2;
            l_micro_kernel_config.ace_b_prefetch_ctrl = 1;
          } else if ( l_k == 3*l_k_pack_factor ) {
            l_micro_kernel_config.ace_a_prefetch_ctrl = 0;
            l_micro_kernel_config.ace_b_prefetch_ctrl = 1;
          }
        } else if ( (l_ace_is_avnni == 0) && (l_ace_is_atrans == 0) && (l_ace_is_btrans != 0) ) {
          if ( l_k ==  0 ) {
            l_micro_kernel_config.ace_a_prefetch_ctrl = 1;
            l_micro_kernel_config.ace_b_prefetch_ctrl = 1;
          } else if ( l_k == l_k_pack_factor ) {
            l_micro_kernel_config.ace_a_prefetch_ctrl = 1;
            l_micro_kernel_config.ace_b_prefetch_ctrl = 1;
          } else if ( l_k == 2*l_k_pack_factor ) {
            l_micro_kernel_config.ace_a_prefetch_ctrl = 1;
            l_micro_kernel_config.ace_b_prefetch_ctrl = 1;
          } else if ( l_k == 3*l_k_pack_factor ) {
            l_micro_kernel_config.ace_a_prefetch_ctrl = 1;
            l_micro_kernel_config.ace_b_prefetch_ctrl = 1;
          }
        }
        if ( libxsmm_cpuid_x86_use_ace_disable_swpf_a() != 0 ) {
          l_micro_kernel_config.ace_a_prefetch_ctrl = 0;
        }
        if ( libxsmm_cpuid_x86_use_ace_disable_swpf_b() != 0 ) {
          l_micro_kernel_config.ace_b_prefetch_ctrl = 0;
        }
        l_generator_microkernel(io_generated_code, i_gp_reg_mapping, &l_micro_kernel_config,
                                i_xgemm_desc, i_m_blocking, i_n_blocking);
      } else if ( (libxsmm_generator_gemm_avx512_use_ace(io_generated_code, i_xgemm_desc) != 0) && (i_k_blocking == 2*l_k_pack_factor) && (l_k_pack_factor == 16) && (l_ace_disable_pf == 0) ) {
        libxsmm_micro_kernel_config l_micro_kernel_config;
        memcpy( &l_micro_kernel_config, i_micro_kernel_config, sizeof(libxsmm_micro_kernel_config) );
        if ( (l_ace_is_avnni != 0) && (l_ace_is_bvnni_trans != 0) ) {
          if ( l_k ==  0 ) {
            l_micro_kernel_config.ace_a_prefetch_ctrl = 1;
            l_micro_kernel_config.ace_b_prefetch_ctrl = 1;
          } else if ( l_k == l_k_pack_factor ) {
            l_micro_kernel_config.ace_a_prefetch_ctrl = 1;
            l_micro_kernel_config.ace_b_prefetch_ctrl = 1;
          } else if ( l_k == 2*l_k_pack_factor ) {
            l_micro_kernel_config.ace_a_prefetch_ctrl = 1;
            l_micro_kernel_config.ace_b_prefetch_ctrl = 1;
          } else if ( l_k == 3*l_k_pack_factor ) {
            l_micro_kernel_config.ace_a_prefetch_ctrl = 1;
            l_micro_kernel_config.ace_b_prefetch_ctrl = 1;
          }
        } else if ( ((l_ace_is_atrans == 0) && (l_ace_is_avnni == 0) && (l_ace_is_btrans == 0)) ||
                    ((l_ace_is_atrans == 0) && (l_ace_is_avnni != 0) && (l_ace_is_btrans == 0))    ) {
          if ( l_k ==  0 ) {
            l_micro_kernel_config.ace_a_prefetch_ctrl = 1;
            l_micro_kernel_config.ace_b_prefetch_ctrl = 1;
          } else if ( l_k == l_k_pack_factor ) {
            l_micro_kernel_config.ace_a_prefetch_ctrl = 1;
            l_micro_kernel_config.ace_b_prefetch_ctrl = 0;
          } else if ( l_k == 2*l_k_pack_factor ) {
            l_micro_kernel_config.ace_a_prefetch_ctrl = 1;
            l_micro_kernel_config.ace_b_prefetch_ctrl = 2;
          } else if ( l_k == 3*l_k_pack_factor ) {
            l_micro_kernel_config.ace_a_prefetch_ctrl = 1;
            l_micro_kernel_config.ace_b_prefetch_ctrl = 0;
          }
        }
        if ( libxsmm_cpuid_x86_use_ace_disable_swpf_a() != 0 ) {
          l_micro_kernel_config.ace_a_prefetch_ctrl = 0;
        }
        if ( libxsmm_cpuid_x86_use_ace_disable_swpf_b() != 0 ) {
          l_micro_kernel_config.ace_b_prefetch_ctrl = 0;
        }
        l_generator_microkernel(io_generated_code, i_gp_reg_mapping, &l_micro_kernel_config,
                                i_xgemm_desc, i_m_blocking, i_n_blocking);
      } else {
        l_generator_microkernel(io_generated_code, i_gp_reg_mapping, i_micro_kernel_config,
                                i_xgemm_desc, i_m_blocking, i_n_blocking);
      }
    }
  }
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_loadNinterleave_A_pair_k_i8_to_bf16( libxsmm_generated_code*            io_generated_code,
                                                                                                       const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                                       const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                                       const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                                       unsigned int                       io_A_vreg,
                                                                                                       unsigned int                       i_tmp_vreg,
                                                                                                       unsigned int                       i_interleave_vreg,
                                                                                                       unsigned int                       i_m_blocking,
                                                                                                       unsigned int                       i_m  ) {
  unsigned int l_vec_scf_a;
  unsigned int l_is_Ai8_Bbf16_gemm_bf16fma = (i_micro_kernel_config->vmul_instruction == LIBXSMM_X86_INSTR_VDPBF16PS) ? 1 : 0;
  unsigned int l_i8toi32_cvt_instr = (LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) > 0) ? LIBXSMM_X86_INSTR_VPMOVZXBD : LIBXSMM_X86_INSTR_VPMOVSXBD;
  unsigned int l_i16toi32_cvt_instr = (LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) > 0) ? LIBXSMM_X86_INSTR_VPMOVZXWD : LIBXSMM_X86_INSTR_VPMOVSXWD;
  unsigned int l_a_vmove_instruction = ((i_m == i_m_blocking-1) && (i_micro_kernel_config->use_masking_a_c > 0)) ? LIBXSMM_X86_INSTR_VMOVDQU8 : l_i8toi32_cvt_instr;

  if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_USE_COL_VEC_SCF) > 0) {
    l_vec_scf_a = 1 + i_m;
  } else {
    l_vec_scf_a = 1;
  }
  /* Load "even k"  */
  libxsmm_x86_instruction_vec_move( io_generated_code,
      i_micro_kernel_config->instruction_set,
      l_a_vmove_instruction,
      i_gp_reg_mapping->gp_reg_a,
      LIBXSMM_X86_GP_REG_UNDEF, 0,
      (i_micro_kernel_config->datatype_size_in) * (i_micro_kernel_config->vector_length) * i_m,
      i_micro_kernel_config->vector_name,
      io_A_vreg, ( i_m == (i_m_blocking - 1) ) ? i_micro_kernel_config->use_masking_a_c : 0, 1, 0 );
  if (l_a_vmove_instruction == LIBXSMM_X86_INSTR_VMOVDQU8) {
    libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, l_i8toi32_cvt_instr, i_micro_kernel_config->vector_name, io_A_vreg, io_A_vreg);
  }

  if (l_is_Ai8_Bbf16_gemm_bf16fma > 0) {
    /* Load "odd" k  */
    libxsmm_x86_instruction_vec_move( io_generated_code,
        i_micro_kernel_config->instruction_set,
        l_a_vmove_instruction,
        i_gp_reg_mapping->gp_reg_a,
        LIBXSMM_X86_GP_REG_UNDEF, 0,
        (i_micro_kernel_config->datatype_size_in) * (i_micro_kernel_config->vector_length) * i_m + i_xgemm_desc->lda * i_micro_kernel_config->datatype_size_in,
        i_micro_kernel_config->vector_name,
        i_tmp_vreg, ( i_m == (i_m_blocking - 1) ) ? i_micro_kernel_config->use_masking_a_c : 0, 1, 0 );
    if (l_a_vmove_instruction == LIBXSMM_X86_INSTR_VMOVDQU8) {
      libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, l_i8toi32_cvt_instr, i_micro_kernel_config->vector_name, i_tmp_vreg, i_tmp_vreg);
    }
  }

  libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTDQ2PS, i_micro_kernel_config->vector_name, io_A_vreg, io_A_vreg );
  libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VMULPS, i_micro_kernel_config->vector_name, io_A_vreg, l_vec_scf_a, io_A_vreg);
  if (l_is_Ai8_Bbf16_gemm_bf16fma > 0) {
    libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTNEPS2BF16, i_micro_kernel_config->vector_name, io_A_vreg, io_A_vreg );
  } else {
    libxsmm_generator_vcvtneps2bf16_avx512_preppedstack( io_generated_code, i_micro_kernel_config->vector_name, io_A_vreg, io_A_vreg, i_tmp_vreg, i_interleave_vreg, 6, 7, 0 );
  }

  if (l_is_Ai8_Bbf16_gemm_bf16fma > 0) {
    libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTDQ2PS, i_micro_kernel_config->vector_name, i_tmp_vreg, i_tmp_vreg );
    libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VMULPS, i_micro_kernel_config->vector_name, i_tmp_vreg, l_vec_scf_a, i_tmp_vreg);
    libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTNEPS2BF16, i_micro_kernel_config->vector_name, i_tmp_vreg, i_tmp_vreg);

    /* Interleave "odd" and "even" A vregs */
    libxsmm_x86_instruction_vec_compute_3reg(io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name, i_tmp_vreg, i_interleave_vreg, io_A_vreg);
  } else {
    libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, l_i16toi32_cvt_instr, i_micro_kernel_config->vector_name, io_A_vreg, io_A_vreg);
    libxsmm_x86_instruction_vec_compute_2reg_imm8(io_generated_code, LIBXSMM_X86_INSTR_VPSLLD_I, i_micro_kernel_config->vector_name, io_A_vreg, io_A_vreg, 16);
  }
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_process_vreg_A_for_i4i8 ( libxsmm_generated_code*            io_generated_code,
                                                                                  const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                  const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                  unsigned int                       i_m,
                                                                                  unsigned int                       i_m_blocking,
                                                                                  unsigned int                       io_A_vreg ) {
  unsigned int l_subtract_zpt = 0, l_vec_zpt_a = 3;
  unsigned int tmp_lo_vreg = io_A_vreg;
  unsigned int tmp_hi_vreg = io_A_vreg + i_m_blocking;
  unsigned int l_vreg_mask_0f = 0;
  unsigned int l_vreg_mask_f0 = 1;
  if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_USE_COL_VEC_ZPT) > 0 || (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_USE_MxK_ZPT) > 0) {
    l_subtract_zpt = 1;
    l_vec_zpt_a = 3 + i_m;
  }
  /* Mask higher 4 bits*/
  libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,  LIBXSMM_X86_INSTR_VPANDD, i_micro_kernel_config->vector_name, io_A_vreg, l_vreg_mask_f0, tmp_hi_vreg);
  /* Shift and Subtract zero pts */
  libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSRLD_I, i_micro_kernel_config->vector_name, tmp_hi_vreg, tmp_hi_vreg, 4);
  if (l_subtract_zpt > 0) {
    libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPSUBB, i_micro_kernel_config->vector_name, l_vec_zpt_a, tmp_hi_vreg, tmp_hi_vreg);
  }
  /* Mask lower 4 bits*/
  libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,  LIBXSMM_X86_INSTR_VPANDD, i_micro_kernel_config->vector_name, io_A_vreg, l_vreg_mask_0f, tmp_lo_vreg);
  /* Subtract zero pts */
  if (l_subtract_zpt > 0) {
    libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPSUBB, i_micro_kernel_config->vector_name, l_vec_zpt_a, tmp_lo_vreg, tmp_lo_vreg);
  }
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_process_vreg_A_for_i1i8 ( libxsmm_generated_code*  io_generated_code,
                                                                                  const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                  unsigned int                       i_mask_in,
                                                                                  unsigned int                       i_vreg_out,
                                                                                  unsigned int                       i_vreg_zero,
                                                                                  unsigned int                       i_vreg_ones) {
  libxsmm_x86_instruction_vec_compute_3reg_mask( io_generated_code,
          LIBXSMM_X86_INSTR_VPBLENDMB,
          i_micro_kernel_config->vector_name,
          i_vreg_zero,
          i_vreg_ones,
          i_vreg_out,
          i_mask_in,
          0 );
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_process_vreg_A_for_i2i8 ( libxsmm_generated_code*  io_generated_code,
                                                                                  const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                  const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                  unsigned int                       i_m_blocking,
                                                                                  unsigned int                       i_vreg_in,
                                                                                  unsigned int                       i_vreg_A_start) {
  unsigned int vperm01_reg = 0;
  unsigned int vperm23_reg = 1;
  unsigned int vperm45_reg = 2;
  libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMB, i_micro_kernel_config->vector_name, vperm01_reg, i_vreg_in, i_vreg_A_start + 0);
  if (i_m_blocking > 1) {
    libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMB, i_micro_kernel_config->vector_name, vperm23_reg, i_vreg_in, i_vreg_A_start + 1);
  }
  if (i_m_blocking > 2) {
    libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMB, i_micro_kernel_config->vector_name, vperm45_reg, i_vreg_in, i_vreg_A_start + 2);
  }
  if (i_m_blocking > 3) {
    libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSRLD_I, 'z', i_vreg_in, i_vreg_in, 2 );
    libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMB, i_micro_kernel_config->vector_name, vperm45_reg, i_vreg_in, i_vreg_A_start + 3);
  }
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_process_vreg_A( libxsmm_generated_code*            io_generated_code,
                                                                                  const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                  const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                  char                               i_vname_cvt,
                                                                                  unsigned int                       i_is_Ai8_Bf16_gemm,
                                                                                  unsigned int                       i_is_Abf8_Bf16_gemm,
                                                                                  unsigned int                       i_is_Af16_Bf16_gemm,
                                                                                  unsigned int                       i_use_f16_replacement_fma,
                                                                                  unsigned int                       i_use_f32_compute_with_f16_inp,
                                                                                  unsigned int                       i_m,
                                                                                  unsigned int                       i_m_blocking,
                                                                                  unsigned int                       io_A_vreg ) {
  unsigned int l_vec_scf_a = 0, l_vec_zpt_a = 0;
  unsigned int l_is_Ai4_Bf16_gemm = (((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) > 0) &&
                                     ((LIBXSMM_DATATYPE_I4X2 == LIBXSMM_GEMM_GETENUM_A_PREC( i_xgemm_desc->datatype )) &&
                                      (LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_B_PREC( i_xgemm_desc->datatype )) &&
                                      ((LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype )) || (LIBXSMM_DATATYPE_F32 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype ))))) ? 1 : 0;
  unsigned int l_subtract_zpt = 0;
  unsigned int lut_vreg = 0;

  if (i_is_Ai8_Bf16_gemm > 0) {
    if (l_is_Ai4_Bf16_gemm > 0) {
      unsigned int l_use_perm_based_cvt = (io_generated_code->arch == LIBXSMM_X86_AVX512_VL256_SKX || io_generated_code->arch == LIBXSMM_X86_AVX512_VL256_CLX  || io_generated_code->arch == LIBXSMM_X86_AVX512_VL256_CPX || io_generated_code->arch == LIBXSMM_X86_AVX512_VL256_NVL) ? 0 : 1;
      unsigned int tmp_lo_vreg = io_A_vreg;
      unsigned int tmp_hi_vreg = io_A_vreg + i_m_blocking;
      if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_USE_COL_VEC_SCF) > 0) {
        l_vec_scf_a = 2+i_m;
      } else {
        l_vec_scf_a = 2;
      }
      if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_USE_COL_VEC_ZPT) > 0 || (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_USE_MxK_ZPT) > 0) {
        l_subtract_zpt = 1;
        l_vec_zpt_a = l_vec_scf_a + i_m_blocking;
      }
      if (l_use_perm_based_cvt > 0) {
        if (i_use_f32_compute_with_f16_inp > 0 || i_use_f16_replacement_fma > 0) {
          unsigned int l_i8toi32_cvt_instr = (LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) > 0) ? LIBXSMM_X86_INSTR_VPMOVZXBD : LIBXSMM_X86_INSTR_VPMOVSXBD;
          libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, l_i8toi32_cvt_instr, i_micro_kernel_config->vector_name, io_A_vreg, tmp_lo_vreg);
          libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSRAD_I, i_micro_kernel_config->vector_name, tmp_lo_vreg, tmp_hi_vreg, 4);
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMD, i_micro_kernel_config->vector_name, lut_vreg, tmp_lo_vreg, tmp_lo_vreg);
          if (l_subtract_zpt > 0) {
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VSUBPS, i_micro_kernel_config->vector_name, l_vec_zpt_a, tmp_lo_vreg, tmp_lo_vreg);
            if (i_use_f16_replacement_fma > 0) {
              libxsmm_x86_instruction_vec_compute_2reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VCVTPS2PH, i_micro_kernel_config->vector_name, tmp_lo_vreg, tmp_lo_vreg, 0,
                  (io_generated_code->arch < LIBXSMM_X86_AVX512_SKX) ? 0 : 1, (io_generated_code->arch < LIBXSMM_X86_AVX512_SKX) ? 0 : 1, 0x00 );
              libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTPH2PS, i_micro_kernel_config->vector_name, tmp_lo_vreg, tmp_lo_vreg);
            }
          }
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VMULPS, i_micro_kernel_config->vector_name, tmp_lo_vreg, l_vec_scf_a, tmp_lo_vreg);
          if (i_use_f16_replacement_fma > 0) {
            libxsmm_x86_instruction_vec_compute_2reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VCVTPS2PH, i_micro_kernel_config->vector_name, tmp_lo_vreg, tmp_lo_vreg, 0,
                (io_generated_code->arch < LIBXSMM_X86_AVX512_SKX) ? 0 : 1, (io_generated_code->arch < LIBXSMM_X86_AVX512_SKX) ? 0 : 1, 0x00 );
            libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTPH2PS, i_micro_kernel_config->vector_name, tmp_lo_vreg, tmp_lo_vreg);
          }
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMD, i_micro_kernel_config->vector_name, lut_vreg, tmp_hi_vreg, tmp_hi_vreg);
          if (l_subtract_zpt > 0) {
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VSUBPS, i_micro_kernel_config->vector_name, l_vec_zpt_a, tmp_hi_vreg, tmp_hi_vreg);
            if (i_use_f16_replacement_fma > 0) {
              libxsmm_x86_instruction_vec_compute_2reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VCVTPS2PH, i_micro_kernel_config->vector_name, tmp_hi_vreg, tmp_hi_vreg, 0,
                  (io_generated_code->arch < LIBXSMM_X86_AVX512_SKX) ? 0 : 1, (io_generated_code->arch < LIBXSMM_X86_AVX512_SKX) ? 0 : 1, 0x00 );
              libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTPH2PS, i_micro_kernel_config->vector_name, tmp_hi_vreg, tmp_hi_vreg);
            }
          }
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VMULPS, i_micro_kernel_config->vector_name, tmp_hi_vreg, l_vec_scf_a, tmp_hi_vreg);
          if (i_use_f16_replacement_fma > 0) {
            libxsmm_x86_instruction_vec_compute_2reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VCVTPS2PH, i_micro_kernel_config->vector_name, tmp_hi_vreg, tmp_hi_vreg, 0,
                (io_generated_code->arch < LIBXSMM_X86_AVX512_SKX) ? 0 : 1, (io_generated_code->arch < LIBXSMM_X86_AVX512_SKX) ? 0 : 1, 0x00 );
            libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTPH2PS, i_micro_kernel_config->vector_name, tmp_hi_vreg, tmp_hi_vreg);
          }
        } else {
          unsigned int l_i8toi16_cvt_instr = (LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) > 0) ? LIBXSMM_X86_INSTR_VPMOVZXBW : LIBXSMM_X86_INSTR_VPMOVSXBW;
          libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, l_i8toi16_cvt_instr, i_micro_kernel_config->vector_name, io_A_vreg, tmp_lo_vreg);
          libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSRAW_I, i_micro_kernel_config->vector_name, tmp_lo_vreg, tmp_hi_vreg, 4);
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMW, i_micro_kernel_config->vector_name, lut_vreg, tmp_lo_vreg, tmp_lo_vreg);
          if (l_subtract_zpt > 0) {
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VSUBPH, i_micro_kernel_config->vector_name, l_vec_zpt_a, tmp_lo_vreg, tmp_lo_vreg);
          }
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VMULPH, i_micro_kernel_config->vector_name, tmp_lo_vreg, l_vec_scf_a, tmp_lo_vreg);
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMW, i_micro_kernel_config->vector_name, lut_vreg, tmp_hi_vreg, tmp_hi_vreg);
          if (l_subtract_zpt > 0) {
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VSUBPH, i_micro_kernel_config->vector_name, l_vec_zpt_a, tmp_hi_vreg, tmp_hi_vreg);
          }
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VMULPH, i_micro_kernel_config->vector_name, tmp_hi_vreg, l_vec_scf_a, tmp_hi_vreg);
        }
      } else {
        unsigned int l_vreg_mask_0f = 0;
        unsigned int l_vreg_mask_f0 = 1;
        unsigned int l_i8toi32_cvt_instr = (LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) > 0) ? LIBXSMM_X86_INSTR_VPMOVZXBD : LIBXSMM_X86_INSTR_VPMOVSXBD;
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,  LIBXSMM_X86_INSTR_VPANDD, 'x', io_A_vreg, l_vreg_mask_f0, tmp_hi_vreg);
        libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, l_i8toi32_cvt_instr, i_micro_kernel_config->vector_name, tmp_hi_vreg, tmp_hi_vreg);
        libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSRAD_I, i_micro_kernel_config->vector_name, tmp_hi_vreg, tmp_hi_vreg, 4);
        libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTDQ2PS, i_micro_kernel_config->vector_name, tmp_hi_vreg, tmp_hi_vreg );
        if (l_subtract_zpt > 0) {
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VSUBPS, i_micro_kernel_config->vector_name, l_vec_zpt_a, tmp_hi_vreg, tmp_hi_vreg);
          if (i_use_f16_replacement_fma > 0) {
            libxsmm_x86_instruction_vec_compute_2reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VCVTPS2PH, i_micro_kernel_config->vector_name, tmp_hi_vreg, tmp_hi_vreg, 0,
                (io_generated_code->arch < LIBXSMM_X86_AVX512_SKX) ? 0 : 1, (io_generated_code->arch < LIBXSMM_X86_AVX512_SKX) ? 0 : 1, 0x00 );
            libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTPH2PS, i_micro_kernel_config->vector_name, tmp_hi_vreg, tmp_hi_vreg);
          }
        }
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VMULPS, i_micro_kernel_config->vector_name, tmp_hi_vreg, l_vec_scf_a, tmp_hi_vreg);
        if (i_use_f16_replacement_fma > 0) {
          libxsmm_x86_instruction_vec_compute_2reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VCVTPS2PH, i_micro_kernel_config->vector_name, tmp_hi_vreg, tmp_hi_vreg, 0,
              (io_generated_code->arch < LIBXSMM_X86_AVX512_SKX) ? 0 : 1, (io_generated_code->arch < LIBXSMM_X86_AVX512_SKX) ? 0 : 1, 0x00 );
          libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTPH2PS, i_micro_kernel_config->vector_name, tmp_hi_vreg, tmp_hi_vreg);
        }
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,  LIBXSMM_X86_INSTR_VPANDD, 'x', io_A_vreg, l_vreg_mask_0f, tmp_lo_vreg);
        libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSLLW_I, 'x', tmp_lo_vreg, tmp_lo_vreg, 4);
        libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, l_i8toi32_cvt_instr, i_micro_kernel_config->vector_name, tmp_lo_vreg, tmp_lo_vreg);
        libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSRAD_I, i_micro_kernel_config->vector_name, tmp_lo_vreg, tmp_lo_vreg, 4);
        libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTDQ2PS, i_micro_kernel_config->vector_name, tmp_lo_vreg, tmp_lo_vreg );
        if (l_subtract_zpt > 0) {
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VSUBPS, i_micro_kernel_config->vector_name, l_vec_zpt_a, tmp_lo_vreg, tmp_lo_vreg);
          if (i_use_f16_replacement_fma > 0) {
            libxsmm_x86_instruction_vec_compute_2reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VCVTPS2PH, i_micro_kernel_config->vector_name, tmp_lo_vreg, tmp_lo_vreg, 0,
                (io_generated_code->arch < LIBXSMM_X86_AVX512_SKX) ? 0 : 1, (io_generated_code->arch < LIBXSMM_X86_AVX512_SKX) ? 0 : 1, 0x00 );
            libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTPH2PS, i_micro_kernel_config->vector_name, tmp_lo_vreg, tmp_lo_vreg);
          }
        }
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VMULPS, i_micro_kernel_config->vector_name, tmp_lo_vreg, l_vec_scf_a, tmp_lo_vreg);
        if (i_use_f16_replacement_fma > 0) {
          libxsmm_x86_instruction_vec_compute_2reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VCVTPS2PH, i_micro_kernel_config->vector_name, tmp_lo_vreg, tmp_lo_vreg, 0,
              (io_generated_code->arch < LIBXSMM_X86_AVX512_SKX) ? 0 : 1, (io_generated_code->arch < LIBXSMM_X86_AVX512_SKX) ? 0 : 1, 0x00 );
          libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTPH2PS, i_micro_kernel_config->vector_name, tmp_lo_vreg, tmp_lo_vreg);
        }
      }
    } else {
      if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_USE_COL_VEC_SCF) > 0) {
        l_vec_scf_a = i_m;
      } else {
        l_vec_scf_a = 0;
      }
      if (i_use_f16_replacement_fma > 0) {
        libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VPMOVSXBD, i_vname_cvt, io_A_vreg, io_A_vreg);
        libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTDQ2PS, i_vname_cvt, io_A_vreg, io_A_vreg );
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VMULPS, i_vname_cvt, io_A_vreg, l_vec_scf_a, io_A_vreg);
        libxsmm_x86_instruction_vec_compute_2reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VCVTPS2PH, i_vname_cvt, io_A_vreg, io_A_vreg, 0,
            (io_generated_code->arch < LIBXSMM_X86_AVX512_SKX) ? 0 : 1, (io_generated_code->arch < LIBXSMM_X86_AVX512_SKX) ? 0 : 1, 0x00 );
        libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTPH2PS, i_vname_cvt, io_A_vreg, io_A_vreg);
      } else {
        if (i_use_f32_compute_with_f16_inp > 0) {
          libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VPMOVSXBD, i_vname_cvt, io_A_vreg, io_A_vreg);
          libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTDQ2PS, i_vname_cvt, io_A_vreg, io_A_vreg );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VMULPS, i_vname_cvt, io_A_vreg, l_vec_scf_a, io_A_vreg);
        } else {
          libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VPMOVSXBW, i_micro_kernel_config->vector_name, io_A_vreg, io_A_vreg);
          libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTW2PH, i_micro_kernel_config->vector_name, io_A_vreg, io_A_vreg );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VMULPH, i_micro_kernel_config->vector_name, io_A_vreg, l_vec_scf_a, io_A_vreg);
        }
      }
    }
  }

  if (i_is_Af16_Bf16_gemm > 0 && (i_use_f16_replacement_fma > 0 || i_use_f32_compute_with_f16_inp > 0)) {
    libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTPH2PS, i_vname_cvt, io_A_vreg, io_A_vreg );
  }

  if (i_is_Abf8_Bf16_gemm > 0) {
    if (i_use_f16_replacement_fma > 0 || i_use_f32_compute_with_f16_inp > 0) {
      libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VPMOVSXBW, i_vname_cvt, io_A_vreg, io_A_vreg);
      libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSLLW_I, i_vname_cvt, io_A_vreg, io_A_vreg, 8 );
      libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTPH2PS, i_vname_cvt, io_A_vreg, io_A_vreg);
    } else {
      libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VPMOVSXBW, i_micro_kernel_config->vector_name, io_A_vreg, io_A_vreg);
      libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSLLW_I, i_micro_kernel_config->vector_name, io_A_vreg, io_A_vreg, 8 );
    }
  }

}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_nofsdbcst( libxsmm_generated_code*            io_generated_code,
                                                                             const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                             const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                             const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                             const unsigned int                 i_m_blocking,
                                                                             const unsigned int                 i_n_blocking )
{
  /* deriving register blocking from kernel config */
  unsigned int l_m_blocking = ( i_m_blocking % i_micro_kernel_config->vector_length  == 0 ) ? i_m_blocking/i_micro_kernel_config->vector_length : (i_m_blocking/i_micro_kernel_config->vector_length)+1;
  /* register blocking counter in n */
  unsigned int l_n = 0;
  /* register blocking counter in m */
  unsigned int l_m = 0;
  unsigned int l_k = 0;
  /* start register of accumulator */
  unsigned int l_vec_reg_acc_start = i_micro_kernel_config->vector_reg_count - (i_n_blocking * l_m_blocking);
  unsigned int l_vreg_ab_offset = 0;
  /* temp variable for b-offset to handle no-trans/trans B */
  int l_b_offset = 0;
  unsigned int l_b_idx_reg = LIBXSMM_X86_GP_REG_UNDEF, l_b_scale = 0;
  /* k packing factor for VNNI */
  unsigned int l_k_pack_factor = 1;
  unsigned int l_is_Abf8_Bf16_gemm = ((LIBXSMM_DATATYPE_BF8 == LIBXSMM_GEMM_GETENUM_A_PREC( i_xgemm_desc->datatype )) &&
                                     (LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_B_PREC( i_xgemm_desc->datatype ))) ? 1 : 0;
  /* On main i4 x f16 used A=I8, so l_is_Ai8_Bf16_gemm was 1 and the whole f16/i8 load+dequant
   * path was reused. Our refactor encodes A as I4X2, so include the i4f16 case here to honor that. */
  unsigned int l_is_Ai8_Bf16_gemm = (((LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_A_PREC( i_xgemm_desc->datatype )) &&
                                      (LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_B_PREC( i_xgemm_desc->datatype ))) ||
                                     (((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) > 0) &&
                                      (LIBXSMM_DATATYPE_I4X2 == LIBXSMM_GEMM_GETENUM_A_PREC( i_xgemm_desc->datatype )) &&
                                      (LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_B_PREC( i_xgemm_desc->datatype )) &&
                                      ((LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype )) || (LIBXSMM_DATATYPE_F32 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype ))))) ? 1 : 0;
  unsigned int l_is_Ai4_Bf16_gemm = (((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) > 0) &&
                                     ((LIBXSMM_DATATYPE_I4X2 == LIBXSMM_GEMM_GETENUM_A_PREC( i_xgemm_desc->datatype )) &&
                                      (LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_B_PREC( i_xgemm_desc->datatype )) &&
                                      ((LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype )) || (LIBXSMM_DATATYPE_F32 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype ))))) ? 1 : 0;
  unsigned int l_is_Ai16_Bi16_flat_gemm = libxsmm_x86_is_Ai16_Bi16_flat_gemm(i_xgemm_desc);
  unsigned int l_is_Ai8_Bi8_flat_gemm = libxsmm_x86_is_Ai8_Bi8_flat_gemm(i_xgemm_desc);
  unsigned int l_is_ABF16_BBF16_flat_cpx_gemm = libxsmm_x86_is_ABF16_BBF16_flat_cpx_gemm(io_generated_code, i_xgemm_desc);
  unsigned int l_is_Ai4_Bi8_gemm = libxsmm_x86_is_Ai4_Bi8_gemm(i_xgemm_desc);
  unsigned int l_is_Ai2_Bi8_gemm = libxsmm_x86_is_Ai2_Bi8_gemm(i_xgemm_desc);
  unsigned int l_is_Ai1_Bi8_gemm = libxsmm_x86_is_Ai1_Bi8_gemm(i_xgemm_desc);
  unsigned int l_k_iters = (l_is_Ai4_Bf16_gemm > 0 || l_is_Ai4_Bi8_gemm > 0) ? 2 : 1;
  /* F16 via VDPPHPS (AVX10.2) consumes VNNI2 pairs natively, no conversion to F32 */
  unsigned int l_is_Af16_Bf16_gemm =((LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_A_PREC( i_xgemm_desc->datatype )) &&
                                     (LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_B_PREC( i_xgemm_desc->datatype )) &&
                                     (i_micro_kernel_config->vmul_instruction != LIBXSMM_X86_INSTR_VDPPHPS)) ? 1 : 0;
  unsigned int l_is_Ai8_Bbf16_gemm = ((LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_A_PREC( i_xgemm_desc->datatype )) && (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_B_PREC( i_xgemm_desc->datatype ))) ? 1 : 0;
  unsigned int l_is_Ai8_Bbf16_gemm_bf16fma = ((l_is_Ai8_Bbf16_gemm > 0) && (i_micro_kernel_config->vmul_instruction == LIBXSMM_X86_INSTR_VDPBF16PS)) ? 1 : 0;
  unsigned int l_use_f16_replacement_fma = (((l_is_Ai8_Bf16_gemm > 0 || l_is_Abf8_Bf16_gemm > 0 || l_is_Af16_Bf16_gemm > 0) && !LIBXSMM_X86_HAS_AVX512_FP16(io_generated_code->arch) && LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_COMP_PREC( i_xgemm_desc->datatype ))) ? 1 : 0;
  unsigned int l_use_f32_compute_with_f16_inp = (((l_is_Ai8_Bf16_gemm > 0 || l_is_Abf8_Bf16_gemm > 0 || l_is_Af16_Bf16_gemm > 0) && LIBXSMM_DATATYPE_F32 == LIBXSMM_GEMM_GETENUM_COMP_PREC( i_xgemm_desc->datatype ))) ? 1 : 0;
  unsigned int l_mask_load_i1 = 1;
  unsigned int l_aload_m_blocking = l_m_blocking;

  char vname_cvt = i_micro_kernel_config->vector_name;

  if (l_is_Ai8_Bf16_gemm > 0) {
    if (l_is_Ai4_Bf16_gemm > 0) {
      l_vreg_ab_offset = 3;
      if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_USE_COL_VEC_SCF) > 0) {
        l_vreg_ab_offset = 2 + l_m_blocking;
      }
    } else {
      l_vreg_ab_offset = 1;
      if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_USE_COL_VEC_SCF) > 0) {
        l_vreg_ab_offset = l_m_blocking;
      }
    }
    if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_USE_COL_VEC_ZPT) > 0 || (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_USE_MxK_ZPT) > 0) {
      l_vreg_ab_offset += l_m_blocking;
    }
  }

  if (l_is_Ai8_Bbf16_gemm > 0) {
    l_vreg_ab_offset = 2;
    if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_USE_COL_VEC_SCF) > 0) {
      l_vreg_ab_offset = 1 + l_m_blocking;
    }
  }

  if (l_is_Ai4_Bi8_gemm > 0) {
    l_vreg_ab_offset = 3;
    if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_USE_COL_VEC_ZPT) > 0 || (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_USE_MxK_ZPT) > 0) {
      l_vreg_ab_offset += l_m_blocking;
    }
  }

  if (l_is_Ai2_Bi8_gemm > 0) {
    l_vreg_ab_offset = 3;
  }

  if (l_is_Ai1_Bi8_gemm > 0) {
    l_vreg_ab_offset = 2;
  }

#if !defined(NDEBUG)
  if ( (i_n_blocking > 30) || (i_n_blocking < 1) ) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_N_BLOCK );
    return;
  }

  if ( io_generated_code->arch >= LIBXSMM_X86_AVX512_VL256_SKX && io_generated_code->arch < LIBXSMM_X86_AVX512_SKX) {
      if (l_is_Ai8_Bbf16_gemm > 0) {
        if ( ((l_m_blocking*i_n_blocking) + l_m_blocking + 1) > 32 ) {
          LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_REG_BLOCK );
          return;
        }
      } else if (l_is_Ai4_Bf16_gemm > 0)  {
        int l_m_scf_vregs = ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_USE_COL_VEC_SCF) == 0) ?  3 + l_m_blocking : 2 + 2*l_m_blocking;
        if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_USE_COL_VEC_ZPT) > 0) {
          l_m_scf_vregs += l_m_blocking;
        }
        if ( ((l_m_blocking*i_n_blocking) + l_m_blocking + 1 + l_m_scf_vregs) > 32 ) {
          LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_REG_BLOCK );
          return;
        }
      } else {
        if ( ((l_m_blocking*i_n_blocking) + i_n_blocking + 1) > 32 ) {
          LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_REG_BLOCK );
          return;
        }
      }
      if ( (l_m_blocking < 1) || (l_m_blocking > 8) ) {
        LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_M_BLOCK );
        return;
      }
  } else {
      /* more than 4 vectors: plain F32/F64 tiles of the x86 register-blocking planner */
      if ( (l_m_blocking < 1) || (l_m_blocking > 8) || ((l_m_blocking > 4) && (0 != l_vreg_ab_offset)) ) {
        LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_M_BLOCK );
        return;
      }
      if ( (((l_m_blocking*i_n_blocking) + l_m_blocking + 1) > 32) && ((i_n_blocking < 7) || (l_m_blocking > 4)) ) {
        LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_REG_BLOCK );
        return;
      }
  }
#endif

  /* for VNNI we are stepping through to pack ks */
  if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == LIBXSMM_GEMM_FLAG_VNNI_A ) {
    l_k_pack_factor = ( (l_is_Ai4_Bi8_gemm > 0) || (l_is_Ai2_Bi8_gemm > 0) || (l_is_Ai1_Bi8_gemm > 0) )
      ? libxsmm_cpuid_dot_pack_factor( LIBXSMM_DATATYPE_I8 )
      : libxsmm_cpuid_dot_pack_factor( (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype) );
  }
  if ( (l_is_Ai16_Bi16_flat_gemm != 0) || (l_is_Ai8_Bi8_flat_gemm != 0) || (l_is_ABF16_BBF16_flat_cpx_gemm != 0) ) {
    l_k_pack_factor = libxsmm_cpuid_dot_pack_factor( (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype) );
  }

  if ( (l_is_Ai16_Bi16_flat_gemm != 0) || (l_is_ABF16_BBF16_flat_cpx_gemm != 0) ) {
    if ( l_m_blocking == 1 ) {
      l_aload_m_blocking = 2;
    } else if ( l_m_blocking == 3 ) {
      l_aload_m_blocking = 4;
    } else {
      l_aload_m_blocking = l_m_blocking;
    }
  }
  if ( l_is_Ai8_Bi8_flat_gemm != 0 ) {
    l_aload_m_blocking = 4;
  }

  /* load column vectors of A upfront */
  for ( l_m = 0; l_m < l_aload_m_blocking; l_m++ ) {
    const char *const l_env_a_k_pf_dist = getenv("LIBXSMM_GEMM_K_A_PF_DIST");
    unsigned l_a_k_pf_dist = (l_env_a_k_pf_dist == 0) ? 0 : atoi(l_env_a_k_pf_dist);
    if (LIBXSMM_GENERATOR_GEMM_IS_U8S8_VNNI_A(i_xgemm_desc)) {
      unsigned int l_i8_dist = libxsmm_i8_heuristic_prefetch_distance((unsigned int)i_xgemm_desc->m, (unsigned int)i_xgemm_desc->n,
        (unsigned int)i_xgemm_desc->k, io_generated_code->arch, i_m_blocking, l_k_iters);
      if (l_i8_dist > 0 && l_i8_dist <= 8) {
        l_a_k_pf_dist = l_i8_dist;
      }
      else if (l_i8_dist != 0) {
        fprintf(stderr,
          "LIBXSMM WARNING: INT8 heuristic prefetch_distance ignored: returned %u, valid range [1..8] (M=%u N=%u K=%u)\n",
          l_i8_dist, (unsigned int)i_xgemm_desc->m, (unsigned int)i_xgemm_desc->n, (unsigned int)i_xgemm_desc->k);
      }
    }
    if (LIBXSMM_GENERATOR_GEMM_IS_BF16_VNNI_A(i_xgemm_desc)) {
      unsigned int l_bf16_dist = libxsmm_bf16_heuristic_prefetch_distance((unsigned int)i_xgemm_desc->m,
        (unsigned int)i_xgemm_desc->n, (unsigned int)i_xgemm_desc->k, io_generated_code->arch, i_m_blocking, l_k_iters);
      if (l_bf16_dist > 0 && l_bf16_dist <= 8) {
        l_a_k_pf_dist = l_bf16_dist;
      }
    }
    char l_a_vname = (l_is_Ai8_Bf16_gemm == 0 && l_is_Abf8_Bf16_gemm == 0) ? i_micro_kernel_config->vector_name : ((l_use_f32_compute_with_f16_inp) ? (i_micro_kernel_config->vector_name == 'z' ? 'x' : 'x') : ((l_use_f16_replacement_fma > 0) ? (i_micro_kernel_config->vector_name == 'z' ? 'x' : 'x') : (i_micro_kernel_config->vector_name == 'z' ? 'y' : 'x')));
    unsigned int l_a_vmove_instruction = ((l_is_Ai8_Bf16_gemm > 0 || l_is_Abf8_Bf16_gemm > 0) && (io_generated_code->arch < LIBXSMM_X86_AVX512_SKX) && (l_m != (l_m_blocking - 1)) ) ? LIBXSMM_X86_INSTR_VMOVSD : i_micro_kernel_config->a_vmove_instruction;

    if (l_is_Af16_Bf16_gemm > 0) {
      if ( l_use_f32_compute_with_f16_inp > 0 || l_use_f16_replacement_fma > 0 ) {
        l_a_vname = (i_micro_kernel_config->vector_name == 'z') ? 'y' : 'x';
      }
    }

    if (l_use_f16_replacement_fma > 0) {
      vname_cvt = (l_a_vname == 'y') ? 'z' : ((l_a_vname == 'x') ? ((io_generated_code->arch < LIBXSMM_X86_AVX512_SKX) ? 'y' : 'z') : i_micro_kernel_config->vector_name);
    }

    if (l_is_Ai8_Bbf16_gemm > 0) {
      libxsmm_generator_gemm_avx512_microkernel_loadNinterleave_A_pair_k_i8_to_bf16( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
          1+l_m+l_vreg_ab_offset, l_vreg_ab_offset, 0, l_m_blocking, l_m );
    } else if ( (l_is_Ai16_Bi16_flat_gemm != 0) || (l_is_ABF16_BBF16_flat_cpx_gemm != 0) ) {
      unsigned int l_a_reg_map[4] = { 0, 6, 5, 7 };
      unsigned int l_k_regs[4] = { 0, 0, 0, 0 };
      char l_vname[4] = { 'z', 'z', 'z', 'z' };
      unsigned int l_a_offset_flat = (i_micro_kernel_config->datatype_size_in * i_micro_kernel_config->vector_length * (l_m/2) * l_k_pack_factor) +
                                     (i_micro_kernel_config->datatype_size_in * (l_m%2) * i_xgemm_desc->lda);
      unsigned int l_a_lp_vmove_instr = LIBXSMM_X86_INSTR_VMOVDQU16;

      if ( (l_m_blocking == 4) && (i_m_blocking % 32 != 0) ) {
        l_k_regs[0] =  0 ; l_k_regs[1] =  0 ; l_k_regs[2] =  3 ; l_k_regs[3] =  3 ;
        l_vname[0]  = 'z'; l_vname[1]  = 'z'; l_vname[2]  = 'z', l_vname[3]  = 'z';
      } else if ( (l_m_blocking == 3) && (i_m_blocking % 32 != 0) ) {
        l_k_regs[0] =  0 ; l_k_regs[1] =  0 ; l_k_regs[2] =  3 ; l_k_regs[3] =  3 ;
        l_vname[0]  = 'z'; l_vname[1]  = 'z'; l_vname[2]  = 'y', l_vname[3]  = 'y';
      } else if ( (l_m_blocking == 2) && (i_m_blocking % 32 != 0) ) {
        l_k_regs[0] =  3 ; l_k_regs[1] =  3 ; l_k_regs[2] =  3 ; l_k_regs[3] =  3 ;
        l_vname[0]  = 'z'; l_vname[1]  = 'z'; l_vname[2]  = 'y', l_vname[3]  = 'y';
      } else if ( (l_m_blocking == 1) && (i_m_blocking % 32 != 0) ) {
        l_k_regs[0] =  3 ; l_k_regs[1] =  3 ; l_k_regs[2] =  3 ; l_k_regs[3] =  3 ;
        l_vname[0]  = 'y'; l_vname[1]  = 'y'; l_vname[2]  = 'y', l_vname[3]  = 'y';
      }

      libxsmm_x86_instruction_vec_move( io_generated_code,
          i_micro_kernel_config->instruction_set,
          l_a_lp_vmove_instr,
          i_gp_reg_mapping->gp_reg_a,
          LIBXSMM_X86_GP_REG_UNDEF, 0,
          l_a_offset_flat,
          l_vname[l_m],
          l_a_reg_map[l_m], l_k_regs[l_m], 1, 0 );
    } else if (l_is_Ai8_Bi8_flat_gemm != 0) {
      unsigned int l_a_reg_map[4] = { 1, 2, 3, 4 };
      unsigned int l_k_regs[4] = { 0, 0, 0, 0 };
      char l_vname[4] = { 'z', 'z', 'z', 'z' };
      unsigned int l_a_offset_flat = /*(i_micro_kernel_config->datatype_size_in * i_micro_kernel_config->vector_length * (l_m/2) * l_k_pack_factor) +*/
                                     (i_micro_kernel_config->datatype_size_in * (l_m%4) * i_xgemm_desc->lda);
      unsigned int l_a_lp_vmove_instr = LIBXSMM_X86_INSTR_VMOVDQU8;

      if ( (l_m_blocking == 4) && (i_m_blocking % 64 != 0) ) {
        l_k_regs[0] =  3 ; l_k_regs[1] =  3 ; l_k_regs[2] =  3 ; l_k_regs[3] =  3 ;
        l_vname[0]  = 'z'; l_vname[1]  = 'z'; l_vname[2]  = 'z', l_vname[3]  = 'z';
      } else if ( l_m_blocking == 3 ) {
        l_k_regs[0] =  3 ; l_k_regs[1] =  3 ; l_k_regs[2] =  3 ; l_k_regs[3] =  3 ;
        l_vname[0]  = 'z'; l_vname[1]  = 'z'; l_vname[2]  = 'z', l_vname[3]  = 'z';
      } else if ( l_m_blocking == 2 ) {
        if ( i_m_blocking % 32 == 0 ) {
          l_k_regs[0] =  0 ; l_k_regs[1] =  0 ; l_k_regs[2] =  0 ; l_k_regs[3] =  0;
          l_vname[0]  = 'y'; l_vname[1]  = 'y'; l_vname[2]  = 'y', l_vname[3]  = 'y';
        } else {
          l_k_regs[0] =  3 ; l_k_regs[1] =  3 ; l_k_regs[2] =  3 ; l_k_regs[3] =  3;
          l_vname[0]  = 'z'; l_vname[1]  = 'z'; l_vname[2]  = 'z', l_vname[3]  = 'z';
        }
      } else if ( (l_m_blocking == 1) && (i_m_blocking % 32 != 0) ) {
        if ( i_m_blocking % 16 == 0 ) {
          l_k_regs[0] =  0 ; l_k_regs[1] =  0 ; l_k_regs[2] =  0 ; l_k_regs[3] =  0;
          l_vname[0]  = 'x'; l_vname[1]  = 'x'; l_vname[2]  = 'x', l_vname[3]  = 'x';
        } else {
          l_k_regs[0] =  3 ; l_k_regs[1] =  3 ; l_k_regs[2] =  3 ; l_k_regs[3] =  3;
          l_vname[0]  = 'z'; l_vname[1]  = 'z'; l_vname[2]  = 'z', l_vname[3]  = 'z';
        }
      }

      libxsmm_x86_instruction_vec_move( io_generated_code,
          i_micro_kernel_config->instruction_set,
          l_a_lp_vmove_instr,
          i_gp_reg_mapping->gp_reg_a,
          LIBXSMM_X86_GP_REG_UNDEF, 0,
          l_a_offset_flat,
          l_vname[l_m],
          l_a_reg_map[l_m], l_k_regs[l_m], 1, 0 );
    } else {
      if (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_DECOMPRESS_A_VIA_BITMASK) {
        unsigned int l_current_mask_reg = (3+l_m)%8;
        char decompress_vname = (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_DECOMPRESS_A_VIA_BITMASK) > 0)) ? (i_micro_kernel_config->vector_name == 'z' ? 'y' : 'x') : i_micro_kernel_config->vector_name;
        /* Load bit mask for current expand operation */
        libxsmm_x86_instruction_mask_move_mem( io_generated_code,
            (LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype)) ? LIBXSMM_X86_INSTR_KMOVD_LD : LIBXSMM_X86_INSTR_KMOVW_LD,
            i_gp_reg_mapping->gp_reg_bitmap_a,
            LIBXSMM_X86_GP_REG_UNDEF, 0,
            (i_micro_kernel_config->vector_length/8) * l_m * l_k_pack_factor,
            l_current_mask_reg );

        libxsmm_x86_instruction_prefetch(io_generated_code,
            LIBXSMM_X86_INSTR_PREFETCHT0,
            i_gp_reg_mapping->gp_reg_bitmap_a,
            LIBXSMM_X86_GP_REG_UNDEF, 0,
            (i_micro_kernel_config->vector_length/8) * l_m * l_k_pack_factor +  16 * 64);

        /* Expand operation */
        libxsmm_x86_instruction_vec_compute_mem_2reg_mask_imm8( io_generated_code,
                                                     (LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype) || LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype)) ? LIBXSMM_X86_INSTR_VPEXPANDW : LIBXSMM_X86_INSTR_VPEXPANDD,
                                                     decompress_vname,
                                                     i_gp_reg_mapping->gp_reg_a,
                                                     i_gp_reg_mapping->gp_reg_decompressed_elts,
                                                     i_micro_kernel_config->datatype_size_in,
                                                     0,
                                                     0,
                                                     LIBXSMM_X86_VEC_REG_UNDEF,
                                                     1+l_m+l_vreg_ab_offset,
                                                     l_current_mask_reg,
                                                     1,
                                                     0);
        if (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype)) {
          /* Convert bf16 to f32 */
          libxsmm_generator_cvtbf16ps_sse_avx2_avx512( io_generated_code, i_micro_kernel_config->vector_name, 1+l_m+l_vreg_ab_offset, 1+l_m+l_vreg_ab_offset);
        }

        libxsmm_x86_instruction_prefetch(io_generated_code,
            LIBXSMM_X86_INSTR_PREFETCHT0,
            i_gp_reg_mapping->gp_reg_a,
            i_gp_reg_mapping->gp_reg_decompressed_elts, i_micro_kernel_config->datatype_size_in,
            16 * 64);

        /* Move zmm to reg */
        libxsmm_x86_instruction_mask_move( io_generated_code,
          (LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype)) ? LIBXSMM_X86_INSTR_KMOVD_GPR_ST : LIBXSMM_X86_INSTR_KMOVW_GPR_ST,
          i_gp_reg_mapping->gp_reg_popcnt,
          l_current_mask_reg );
        /* Popcount */
        libxsmm_x86_instruction_alu_reg( io_generated_code,
            LIBXSMM_X86_INSTR_POPCNT,
            i_gp_reg_mapping->gp_reg_popcnt,
            i_gp_reg_mapping->gp_reg_popcnt);
        /* Adjust count of decompressed elements */
        libxsmm_x86_instruction_alu_reg( io_generated_code,
            LIBXSMM_X86_INSTR_ADDQ,
            i_gp_reg_mapping->gp_reg_popcnt,
            i_gp_reg_mapping->gp_reg_decompressed_elts);
      } else {
        if (l_is_Ai1_Bi8_gemm > 0) {
          libxsmm_x86_instruction_mask_move_mem( io_generated_code, LIBXSMM_X86_INSTR_KMOVQ_LD, i_gp_reg_mapping->gp_reg_a, LIBXSMM_X86_GP_REG_UNDEF, 0, ((i_micro_kernel_config->datatype_size_in) * (i_micro_kernel_config->vector_length) * l_m * l_k_pack_factor)/8, l_mask_load_i1+l_m%7);
        } else {
          libxsmm_x86_instruction_vec_move( io_generated_code,
              i_micro_kernel_config->instruction_set,
#if 0
              LIBXSMM_X86_INSTR_VMOVRSD,
#else
              l_a_vmove_instruction,
#endif
              i_gp_reg_mapping->gp_reg_a,
              LIBXSMM_X86_GP_REG_UNDEF, 0,
              (i_micro_kernel_config->datatype_size_in) * (i_micro_kernel_config->vector_length) * l_m * l_k_pack_factor,
              l_a_vname,
              (l_is_Ai2_Bi8_gemm > 0) ? l_m+l_vreg_ab_offset : 1+l_m+l_vreg_ab_offset, ( l_m == (l_m_blocking - 1) ) ? i_micro_kernel_config->use_masking_a_c : 0, 1, 0 );
        }

        if ( libxsmm_is_runtime_set_lda_gemm( i_xgemm_desc ) == 0 ) {
          if ((((i_micro_kernel_config->datatype_size_in) * (i_micro_kernel_config->vector_length) * l_m * l_k_pack_factor) % 64 == 0) && (l_a_k_pf_dist > 0)) {
            libxsmm_x86_instruction_prefetch( io_generated_code,
                LIBXSMM_X86_INSTR_PREFETCHT0,
                i_gp_reg_mapping->gp_reg_a,
                LIBXSMM_X86_GP_REG_UNDEF, 0,
                (i_micro_kernel_config->datatype_size_in) * (i_micro_kernel_config->vector_length) * l_m * l_k_pack_factor + l_a_k_pf_dist * i_xgemm_desc->lda * i_micro_kernel_config->datatype_size_in);
          }
        }
      }
    }

    if (l_is_Ai4_Bi8_gemm > 0) {
      /* Process vreg A in case of i4i8 */
      libxsmm_generator_gemm_avx512_microkernel_process_vreg_A_for_i4i8 (io_generated_code, i_micro_kernel_config, i_xgemm_desc,
          l_m, l_m_blocking, 1+l_m+l_vreg_ab_offset);
    } else if (l_is_Ai2_Bi8_gemm > 0) {
      /* Process vreg A in case of i2i8 */
      libxsmm_generator_gemm_avx512_microkernel_process_vreg_A_for_i2i8 (io_generated_code, i_micro_kernel_config, i_xgemm_desc, l_m_blocking, l_m+l_vreg_ab_offset, 1+l_m+l_vreg_ab_offset);
      break;
    } else if (l_is_Ai1_Bi8_gemm > 0) {
      libxsmm_generator_gemm_avx512_microkernel_process_vreg_A_for_i1i8 (io_generated_code, i_micro_kernel_config, l_mask_load_i1+l_m%7,  1+l_m+l_vreg_ab_offset, 0, 1);
    } else {
      /* Process vreg A in case of f16/i8 */
      libxsmm_generator_gemm_avx512_microkernel_process_vreg_A( io_generated_code, i_micro_kernel_config, i_xgemm_desc,
          vname_cvt, l_is_Ai8_Bf16_gemm, l_is_Abf8_Bf16_gemm, l_is_Af16_Bf16_gemm, l_use_f16_replacement_fma, l_use_f32_compute_with_f16_inp, l_m, l_m_blocking, 1+l_m+l_vreg_ab_offset);
    }

    /* prefetch a different A matrix provided by the prefetch pointers */
    if ( (i_xgemm_desc->prefetch == LIBXSMM_GEMM_PREFETCH_AL2) /*|| (i_xgemm_desc->prefetch == LIBXSMM_GEMM_PREFETCH_AL2BL2) || (i_xgemm_desc->prefetch == LIBXSMM_GEMM_PREFETCH_AL2BL2CL1)*/ ) {
      libxsmm_x86_instruction_prefetch( io_generated_code,
          LIBXSMM_X86_INSTR_PREFETCHT1,
          i_gp_reg_mapping->gp_reg_a_prefetch,
          LIBXSMM_X86_GP_REG_UNDEF, 0,
          (i_micro_kernel_config->datatype_size_in) * (i_micro_kernel_config->vector_length) * l_m * l_k_pack_factor);
    }
  }

  if ( (l_is_Ai16_Bi16_flat_gemm != 0) || (l_is_ABF16_BBF16_flat_cpx_gemm != 0) ) {
    unsigned int l_a_reg_map[4] = { 0, 5, 6, 7 };
    for ( l_m = 0; l_m < l_aload_m_blocking; l_m++ ) {
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
          ( l_m%2 == 1 ) ? LIBXSMM_X86_INSTR_VPUNPCKHWD : LIBXSMM_X86_INSTR_VPUNPCKLWD,
          i_micro_kernel_config->vector_name,
          l_a_reg_map[l_m/2 + 2],
          l_a_reg_map[l_m/2],
          1+l_m+l_vreg_ab_offset );
    }
    if ( l_m_blocking == 1 ) {
      libxsmm_x86_instruction_vec_compute_3reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VINSERTI32X8, 'z', 2, 1, 1, 0x1 );
    } else if ( l_m_blocking == 3 ) {
      libxsmm_x86_instruction_vec_compute_3reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VINSERTI32X8, 'z', 4, 3, 3, 0x1 );
    } else {
      /* nothing to do */
    }
  }
  if (l_is_Ai8_Bi8_flat_gemm != 0) {
    unsigned int l_a_in_reg_map[4] = { 1, 2, 3, 4 };
    unsigned int l_a_tmp_reg_map[4] = { 0, 5, 6, 7 };
    if ( l_m_blocking == 4 ) {
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKLBW, i_micro_kernel_config->vector_name,
                                                l_a_in_reg_map[1], l_a_in_reg_map[0], l_a_tmp_reg_map[0] );
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKHBW, i_micro_kernel_config->vector_name,
                                                l_a_in_reg_map[1], l_a_in_reg_map[0], l_a_tmp_reg_map[1] );
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKLBW, i_micro_kernel_config->vector_name,
                                                l_a_in_reg_map[3], l_a_in_reg_map[2], l_a_tmp_reg_map[2] );
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKHBW, i_micro_kernel_config->vector_name,
                                                l_a_in_reg_map[3], l_a_in_reg_map[2], l_a_tmp_reg_map[3] );

      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKLWD, i_micro_kernel_config->vector_name,
                                                l_a_tmp_reg_map[2], l_a_tmp_reg_map[0], l_a_in_reg_map[0] );
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKHWD, i_micro_kernel_config->vector_name,
                                                l_a_tmp_reg_map[2], l_a_tmp_reg_map[0], l_a_in_reg_map[1] );
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKLWD, i_micro_kernel_config->vector_name,
                                                l_a_tmp_reg_map[3], l_a_tmp_reg_map[1], l_a_in_reg_map[2] );
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKHWD, i_micro_kernel_config->vector_name,
                                                l_a_tmp_reg_map[3], l_a_tmp_reg_map[1], l_a_in_reg_map[3] );
    } else if ( l_m_blocking == 3 ) {
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKLBW, i_micro_kernel_config->vector_name,
                                                l_a_in_reg_map[1], l_a_in_reg_map[0], l_a_tmp_reg_map[0] );
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKHBW, i_micro_kernel_config->vector_name,
                                                l_a_in_reg_map[1], l_a_in_reg_map[0], l_a_tmp_reg_map[1] );
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKLBW, i_micro_kernel_config->vector_name,
                                                l_a_in_reg_map[3], l_a_in_reg_map[2], l_a_tmp_reg_map[2] );
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKHBW, i_micro_kernel_config->vector_name,
                                                l_a_in_reg_map[3], l_a_in_reg_map[2], l_a_tmp_reg_map[3] );

      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKLWD, i_micro_kernel_config->vector_name,
                                                l_a_tmp_reg_map[2], l_a_tmp_reg_map[0], l_a_in_reg_map[0] );
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKHWD, i_micro_kernel_config->vector_name,
                                                l_a_tmp_reg_map[2], l_a_tmp_reg_map[0], l_a_in_reg_map[1] );
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKLWD, i_micro_kernel_config->vector_name,
                                                l_a_tmp_reg_map[3], l_a_tmp_reg_map[1], l_a_in_reg_map[2] );
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKHWD, i_micro_kernel_config->vector_name,
                                                l_a_tmp_reg_map[3], l_a_tmp_reg_map[1], l_a_in_reg_map[3] );

      /* extract 2x 128bit */
      libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VEXTRACTI32X4, 'z',
                                                     l_a_in_reg_map[3], l_a_tmp_reg_map[0], 0x1 );

      libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VEXTRACTI32X4, 'z',
                                                     l_a_in_reg_map[3], l_a_tmp_reg_map[1], 0x2 );

      /* insert 2x 128bit into zmm1-zmm3 */
      libxsmm_x86_instruction_vec_compute_3reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VINSERTI32X4, 'z',
                                                     l_a_in_reg_map[3], l_a_in_reg_map[0], l_a_in_reg_map[0], 0x3 );
      libxsmm_x86_instruction_vec_compute_3reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VINSERTI32X4, 'z',
                                                     l_a_tmp_reg_map[0], l_a_in_reg_map[1], l_a_in_reg_map[1], 0x3 );
      libxsmm_x86_instruction_vec_compute_3reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VINSERTI32X4, 'z',
                                                     l_a_tmp_reg_map[1], l_a_in_reg_map[2], l_a_in_reg_map[2], 0x3 );
    } else if ( l_m_blocking == 2 ) {
      /* unpack bytes */
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKLBW, 'y',
                                                l_a_in_reg_map[1], l_a_in_reg_map[0], l_a_tmp_reg_map[0] );
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKHBW, 'y',
                                                l_a_in_reg_map[1], l_a_in_reg_map[0], l_a_tmp_reg_map[1] );
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKLBW, 'y',
                                                l_a_in_reg_map[3], l_a_in_reg_map[2], l_a_tmp_reg_map[2] );
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKHBW, 'y',
                                                l_a_in_reg_map[3], l_a_in_reg_map[2], l_a_tmp_reg_map[3] );

      /* pack ymm with high portion into zmm upper part of low portion */
      libxsmm_x86_instruction_vec_compute_3reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VINSERTI32X8, 'z',
                                                     l_a_tmp_reg_map[1], l_a_tmp_reg_map[0], l_a_tmp_reg_map[0], 0x1 );
      libxsmm_x86_instruction_vec_compute_3reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VINSERTI32X8, 'z',
                                                     l_a_tmp_reg_map[3], l_a_tmp_reg_map[2], l_a_tmp_reg_map[2], 0x1 );

      /* unpack at word-level */
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKLWD, i_micro_kernel_config->vector_name,
                                                l_a_tmp_reg_map[2], l_a_tmp_reg_map[0], l_a_in_reg_map[0] );
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKHWD, i_micro_kernel_config->vector_name,
                                                l_a_tmp_reg_map[2], l_a_tmp_reg_map[0], l_a_in_reg_map[1] );
    } else {
      /* unpack bytes */
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKLBW, 'x',
                                                l_a_in_reg_map[1], l_a_in_reg_map[0], l_a_tmp_reg_map[0] );
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKHBW, 'x',
                                                l_a_in_reg_map[1], l_a_in_reg_map[0], l_a_tmp_reg_map[1] );
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKLBW, 'x',
                                                l_a_in_reg_map[3], l_a_in_reg_map[2], l_a_tmp_reg_map[2] );
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKHBW, 'x',
                                                l_a_in_reg_map[3], l_a_in_reg_map[2], l_a_tmp_reg_map[3] );

      /* pack ymm with high portion into zmm upper part of low portion */
      libxsmm_x86_instruction_vec_compute_3reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VINSERTI32X4, 'y',
                                                     l_a_tmp_reg_map[1], l_a_tmp_reg_map[0], l_a_tmp_reg_map[0], 0x1 );
      libxsmm_x86_instruction_vec_compute_3reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VINSERTI32X4, 'y',
                                                     l_a_tmp_reg_map[3], l_a_tmp_reg_map[2], l_a_tmp_reg_map[2], 0x1 );

      /* unpack at word-level */
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKLWD, 'y',
                                                l_a_tmp_reg_map[2], l_a_tmp_reg_map[0], l_a_in_reg_map[0] );
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKHWD, 'y',
                                                l_a_tmp_reg_map[2], l_a_tmp_reg_map[0], l_a_in_reg_map[1] );

      /* pack ymm with high portion into zmm upper part of low portion */
      libxsmm_x86_instruction_vec_compute_3reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VINSERTI32X8, 'z',
                                                     l_a_in_reg_map[1], l_a_in_reg_map[0], l_a_in_reg_map[0], 0x1 );
    }
  }

  for ( l_k = 0; l_k < l_k_iters; l_k++ ) {
    for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
      char l_b_vname = i_micro_kernel_config->vector_name;
      unsigned int l_b_vmove_instruction = i_micro_kernel_config->b_vmove_instruction;

      if (l_is_Af16_Bf16_gemm > 0 || l_is_Ai8_Bf16_gemm > 0 || l_is_Abf8_Bf16_gemm > 0) {
        if ( l_use_f32_compute_with_f16_inp > 0 || l_use_f16_replacement_fma > 0 ) {
          l_b_vname = (i_micro_kernel_config->vector_name == 'z') ? 'y' : 'x';
        }
      }

      if ((l_is_Ai8_Bbf16_gemm > 0) && (l_is_Ai8_Bbf16_gemm_bf16fma == 0)) {
        l_b_vmove_instruction = LIBXSMM_X86_INSTR_VPBROADCASTW;
      }

      if (l_is_ABF16_BBF16_flat_cpx_gemm != 0) {
        l_b_vmove_instruction = LIBXSMM_X86_INSTR_VPBROADCASTD;
      }

      l_b_vname = (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_DECOMPRESS_A_VIA_BITMASK) > 0)) ? (l_b_vname == 'z' ? 'y' : 'x') : l_b_vname;
      /* handle trans B */
      {
        unsigned int l_k_pack_advance = (l_is_Ai8_Bbf16_gemm > 0) ? ((l_is_Ai8_Bbf16_gemm_bf16fma == 0) ? 1 : 2) : l_k_pack_factor;
        /* trans B: the ldb-strided dimension is k (index l_k), otherwise it is n (index l_n) */
        const unsigned int l_b_trans = ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0) ? 1 : 0;
        int l_b_ld_free_offset;
        if ( l_b_trans ) {
          l_b_ld_free_offset = l_n * i_micro_kernel_config->datatype_size_in2 * l_k_pack_advance;
          l_b_offset = l_b_ld_free_offset + (i_micro_kernel_config->datatype_size_in2 * l_k * i_xgemm_desc->ldb) ;
        } else {
          l_b_ld_free_offset = l_k * l_k_pack_advance * i_micro_kernel_config->datatype_size_in2;
          l_b_offset = i_xgemm_desc->ldb * l_n * i_micro_kernel_config->datatype_size_in2 + l_b_ld_free_offset;
        }
        libxsmm_generator_gemm_x86_b_column_sib( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, libxsmm_is_runtime_set_ldb_gemm( i_xgemm_desc ),
                                                 l_b_trans ? l_k : l_n, l_b_trans ? l_k_iters : i_n_blocking,
                                                 l_b_offset, l_b_ld_free_offset, &l_b_idx_reg, &l_b_scale, &l_b_offset );

        libxsmm_x86_instruction_vec_move( io_generated_code,
            i_micro_kernel_config->instruction_set,
            l_b_vmove_instruction,
            i_gp_reg_mapping->gp_reg_b,
            l_b_idx_reg, l_b_scale,
            l_b_offset,
            l_b_vname,
            l_vreg_ab_offset, 0, 1, 0 );
      }

      if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_DECOMPRESS_A_VIA_BITMASK) > 0 &&  LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype)) {
        /* Convert bf16 to f32 */
        libxsmm_generator_cvtbf16ps_sse_avx2_avx512( io_generated_code, i_micro_kernel_config->vector_name, l_vreg_ab_offset, l_vreg_ab_offset);
      }

      if ((l_is_Af16_Bf16_gemm > 0 || l_is_Ai8_Bf16_gemm > 0 || l_is_Abf8_Bf16_gemm > 0) && (l_use_f16_replacement_fma > 0 || l_use_f32_compute_with_f16_inp > 0)) {
        libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTPH2PS, vname_cvt, l_vreg_ab_offset, l_vreg_ab_offset );
      }

      if ( l_is_Ai8_Bbf16_gemm > 0 && l_is_Ai8_Bbf16_gemm_bf16fma == 0 ) {
        libxsmm_x86_instruction_vec_compute_2reg_imm8(io_generated_code, LIBXSMM_X86_INSTR_VPSLLD_I, i_micro_kernel_config->vector_name, l_vreg_ab_offset, l_vreg_ab_offset, 16);
      }

      if (l_n == i_n_blocking - 1) {
        /* handle trans B */
        if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
          l_b_offset = i_xgemm_desc->ldb * i_micro_kernel_config->datatype_size_in2 * l_k_iters;
        } else {
          unsigned int l_k_pack_advance = (l_is_Ai8_Bbf16_gemm > 0) ? ((l_is_Ai8_Bbf16_gemm_bf16fma == 0) ? 1 : 2) : l_k_pack_factor;
          l_b_offset = i_micro_kernel_config->datatype_size_in2 * l_k_pack_advance * l_k_iters;
        }

        /* only the trans-B advance depends on ldb */
        if (l_k == (l_k_iters-1)) {
          libxsmm_generator_gemm_x86_advance_ptr_by_ld_reg( io_generated_code, i_micro_kernel_config,
                                                            ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0) ? libxsmm_is_runtime_set_ldb_gemm( i_xgemm_desc ) : 0,
                                                            i_gp_reg_mapping->gp_reg_b, i_gp_reg_mapping->gp_reg_help_1, i_gp_reg_mapping->gp_reg_help_2,
                                                            (long long)i_micro_kernel_config->datatype_size_in2 * l_k_iters, l_b_offset );
        }
      }

      for ( l_m = 0; l_m < l_m_blocking; l_m++ ) {
        unsigned int l_compute_instr = (l_is_ABF16_BBF16_flat_cpx_gemm != 0 ) ? LIBXSMM_X86_INSTR_VDPBF16PS : i_micro_kernel_config->vmul_instruction;

        /* post increment early */
        if ( (l_m == 0) && (l_n == i_n_blocking-1) && (l_k == 0)) {
          unsigned int l_k_pack_advance = (l_is_Ai8_Bbf16_gemm > 0) ? ((l_is_Ai8_Bbf16_gemm_bf16fma == 0) ? 1 : 2): l_k_pack_factor;
          unsigned int l_a_adjust = (l_is_Ai2_Bi8_gemm > 0) ? 4 : ((l_is_Ai1_Bi8_gemm > 0) ? 8 : 1);

          if (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_DECOMPRESS_A_VIA_BITMASK) {
            libxsmm_x86_instruction_alu_imm( io_generated_code,
                i_micro_kernel_config->alu_add_instruction,
                i_gp_reg_mapping->gp_reg_bitmap_a,
                (long long)(i_xgemm_desc->lda/8) * l_k_pack_advance);
          } else {
            libxsmm_generator_gemm_x86_advance_ptr_by_ld_reg( io_generated_code, i_micro_kernel_config, libxsmm_is_runtime_set_lda_gemm( i_xgemm_desc ),
                                                              i_gp_reg_mapping->gp_reg_a, i_gp_reg_mapping->gp_reg_help_0, LIBXSMM_X86_GP_REG_UNDEF, 1,
                                                              (long long)i_xgemm_desc->lda * i_micro_kernel_config->datatype_size_in * l_k_pack_advance/l_a_adjust );
          }

          /* if we prefetch next A into L2, we need to also increment the prefetch pointer */
          if ( (i_xgemm_desc->prefetch == LIBXSMM_GEMM_PREFETCH_AL2) /*|| (i_xgemm_desc->prefetch == LIBXSMM_GEMM_PREFETCH_AL2BL2) || (i_xgemm_desc->prefetch == LIBXSMM_GEMM_PREFETCH_AL2BL2CL1)*/ ) {
            libxsmm_generator_gemm_x86_advance_ptr_by_ld_reg( io_generated_code, i_micro_kernel_config, libxsmm_is_runtime_set_lda_gemm( i_xgemm_desc ),
                                                              i_gp_reg_mapping->gp_reg_a_prefetch, i_gp_reg_mapping->gp_reg_help_0, LIBXSMM_X86_GP_REG_UNDEF, 1,
                                                              (long long)i_xgemm_desc->lda * i_micro_kernel_config->datatype_size_in * l_k_pack_factor/l_a_adjust );
          }
        }
        /* issue fma */
        if ( LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) ) {
          const int l_a_unsigned = (LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) > 0) ? 1 : 0;
          const int l_b_unsigned = (LIBXSMM_GEMM_GETENUM_B_UNSIGNED(i_xgemm_desc->datatype) > 0) ? 1 : 0;
          if ( l_a_unsigned == l_b_unsigned ) {
            /* uu/ss: AVX10.2 (NVL) only, the dispatcher routes older archs to the emulation kernel */
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                (l_a_unsigned != 0) ? LIBXSMM_X86_INSTR_VPDPBUUD : LIBXSMM_X86_INSTR_VPDPBSSD,
                i_micro_kernel_config->vector_name,
                1+l_m+l_vreg_ab_offset + l_k * l_m_blocking,
                l_vreg_ab_offset,
                l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
          } else if ( l_a_unsigned != 0 ) {
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                l_compute_instr,
                i_micro_kernel_config->vector_name,
                l_vreg_ab_offset,
                1+l_m+l_vreg_ab_offset + l_k * l_m_blocking,
                l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
          } else {
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                l_compute_instr,
                i_micro_kernel_config->vector_name,
                1+l_m+l_vreg_ab_offset + l_k * l_m_blocking,
                l_vreg_ab_offset,
                l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
          }
        } else if (l_use_f16_replacement_fma > 0) {
          libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTPH2PS, vname_cvt, l_vec_reg_acc_start + l_m + (l_m_blocking * l_n), l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
              l_compute_instr,
              vname_cvt,
              1+l_m+l_vreg_ab_offset + l_k * l_m_blocking,
              l_vreg_ab_offset,
              l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
          libxsmm_x86_instruction_vec_compute_2reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VCVTPS2PH, vname_cvt, l_vec_reg_acc_start + l_m + (l_m_blocking * l_n), l_vec_reg_acc_start + l_m + (l_m_blocking * l_n), 0,
                                                                  (io_generated_code->arch < LIBXSMM_X86_AVX512_SKX) ? 0 : 1, (io_generated_code->arch < LIBXSMM_X86_AVX512_SKX) ? 0 : 1, 0x00 );
        } else {
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
              l_compute_instr,
              i_micro_kernel_config->vector_name,
              1+l_m+l_vreg_ab_offset + l_k * l_m_blocking,
              l_vreg_ab_offset,
              l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
        }
      }
    }
  }
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_f16_vnni_f16c( libxsmm_generated_code*            io_generated_code,
                                                                                const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                const unsigned int                 i_m_blocking,
                                                                                const unsigned int                 i_n_blocking )
{
  /* one k-pair per call, no even/odd split: A pairs convert in memory order and B pairs broadcast as [b0,b1,b0,b1,..],
   * so the accumulators keep pair-interleaved partial sums: (m-block, n) -> lower half in the regular accumulator, upper half in an extra register */
  const unsigned int l_m_blocking = LIBXSMM_UPDIV( i_m_blocking, i_micro_kernel_config->vector_length );
  const unsigned int l_k_pack_factor = 2;
  const char l_vname = i_micro_kernel_config->vector_name;
  const char l_hname = (l_vname == 'z') ? 'y' : 'x';
  const unsigned int l_half_bytes = i_micro_kernel_config->datatype_size_in * i_micro_kernel_config->vector_length;
  const unsigned int l_vreg_a0 = i_n_blocking;
  const unsigned int l_vreg_a1 = l_vreg_a0 + 1;
  const unsigned int l_vreg_hi_start = l_vreg_a0 + 2;
  const unsigned int l_vec_reg_acc_start = i_micro_kernel_config->vector_reg_count - (i_n_blocking * l_m_blocking);
  unsigned int l_b_idx_reg = LIBXSMM_X86_GP_REG_UNDEF, l_b_scale = 0;
  int l_b_offset = 0;
  unsigned int l_n = 0;
  unsigned int l_m = 0;

  if ( (i_n_blocking < 1) || ((l_vreg_hi_start + (i_n_blocking * l_m_blocking)) > l_vec_reg_acc_start) ) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_N_BLOCK );
    return;
  }
  if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_TRANS_B );
    return;
  }

  for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
    l_b_offset = i_xgemm_desc->ldb * l_n * i_micro_kernel_config->datatype_size_in2;
    libxsmm_generator_gemm_x86_b_column_sib( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, libxsmm_is_runtime_set_ldb_gemm( i_xgemm_desc ),
                                             l_n, i_n_blocking, l_b_offset, 0, &l_b_idx_reg, &l_b_scale, &l_b_offset );
    libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, LIBXSMM_X86_INSTR_VPBROADCASTD,
                                      i_gp_reg_mapping->gp_reg_b, l_b_idx_reg, l_b_scale, l_b_offset, l_hname, l_n, 0, 1, 0 );
    libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTPH2PS, l_vname, l_n, l_n );
  }
  libxsmm_generator_gemm_x86_advance_ptr_by_ld_reg( io_generated_code, i_micro_kernel_config, 0,
                                                    i_gp_reg_mapping->gp_reg_b, i_gp_reg_mapping->gp_reg_help_1, i_gp_reg_mapping->gp_reg_help_2,
                                                    i_micro_kernel_config->datatype_size_in2, (long long)i_micro_kernel_config->datatype_size_in2 * l_k_pack_factor );

  for ( l_m = 0; l_m < l_m_blocking; l_m++ ) {
    const int l_a_offset = (int)(2 * l_half_bytes * l_m);
    if ( (i_micro_kernel_config->use_masking_a_c != 0) && (l_m == (l_m_blocking - 1)) ) {
      /* the mask covers pairs (dwords), so load first and convert the halves from registers */
      libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, i_micro_kernel_config->a_vmove_instruction,
                                        i_gp_reg_mapping->gp_reg_a, LIBXSMM_X86_GP_REG_UNDEF, 0, l_a_offset,
                                        l_vname, l_vreg_a1, 1, 1, 0 );
      libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTPH2PS, l_vname, l_vreg_a1, l_vreg_a0 );
      libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, (l_vname == 'z') ? LIBXSMM_X86_INSTR_VEXTRACTI64X4 : LIBXSMM_X86_INSTR_VEXTRACTF32X4,
                                                     l_vname, l_vreg_a1, l_vreg_a1, 0x1 );
      libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTPH2PS, l_vname, l_vreg_a1, l_vreg_a1 );
    } else {
      libxsmm_x86_instruction_vec_compute_mem_2reg_mask_imm8( io_generated_code, LIBXSMM_X86_INSTR_VCVTPH2PS, l_vname,
                                                              i_gp_reg_mapping->gp_reg_a, LIBXSMM_X86_GP_REG_UNDEF, 0, l_a_offset, 0,
                                                              LIBXSMM_X86_VEC_REG_UNDEF, l_vreg_a0, 0, 0, 0 );
      libxsmm_x86_instruction_vec_compute_mem_2reg_mask_imm8( io_generated_code, LIBXSMM_X86_INSTR_VCVTPH2PS, l_vname,
                                                              i_gp_reg_mapping->gp_reg_a, LIBXSMM_X86_GP_REG_UNDEF, 0, l_a_offset + (int)l_half_bytes, 0,
                                                              LIBXSMM_X86_VEC_REG_UNDEF, l_vreg_a1, 0, 0, 0 );
    }

    if ( l_m == (l_m_blocking - 1) ) {
      libxsmm_generator_gemm_x86_advance_ptr_by_ld_reg( io_generated_code, i_micro_kernel_config, libxsmm_is_runtime_set_lda_gemm( i_xgemm_desc ),
                                                        i_gp_reg_mapping->gp_reg_a, i_gp_reg_mapping->gp_reg_help_0, LIBXSMM_X86_GP_REG_UNDEF, 1,
                                                        (long long)i_xgemm_desc->lda*i_micro_kernel_config->datatype_size_in*l_k_pack_factor );
    }

    for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, i_micro_kernel_config->vmul_instruction, l_vname,
                                                l_vreg_a0, l_n, l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, i_micro_kernel_config->vmul_instruction, l_vname,
                                                l_vreg_a1, l_n, l_vreg_hi_start + l_m + (l_m_blocking * l_n) );
    }
  }
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_f16_vnni_f16c_acc_split( libxsmm_generated_code*            io_generated_code,
                                                                               const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                               const unsigned int                 i_m_blocking,
                                                                               const unsigned int                 i_n_blocking )
{
  /* inverse of the merge: C into the even lanes of the pair-interleaved accumulators, odd lanes zero */
  const unsigned int l_m_blocking = LIBXSMM_UPDIV( i_m_blocking, i_micro_kernel_config->vector_length );
  const char l_vname = i_micro_kernel_config->vector_name;
  const unsigned int l_vreg_zero = i_n_blocking;
  const unsigned int l_vreg_hi_start = i_n_blocking + 2;
  const unsigned int l_vec_reg_acc_start = i_micro_kernel_config->vector_reg_count - (i_n_blocking * l_m_blocking);
  unsigned int l_i = 0;

  libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPXORD, l_vname, l_vreg_zero, l_vreg_zero, l_vreg_zero );
  for ( l_i = 0; l_i < i_n_blocking * l_m_blocking; l_i++ ) {
    const unsigned int l_acc = l_vec_reg_acc_start + l_i;
    const unsigned int l_hi = l_vreg_hi_start + l_i;
    if ( l_vname == 'z' ) {
      libxsmm_x86_instruction_vec_compute_3reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VSHUFF64X2, l_vname, l_acc, l_acc, l_acc, 0xd8 );
    }
    libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPERMPD_I, l_vname, l_acc, l_acc, 0xd8 );
    libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VUNPCKHPS, l_vname, l_vreg_zero, l_acc, l_hi );
    libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VUNPCKLPS, l_vname, l_vreg_zero, l_acc, l_acc );
  }
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_f16_vnni_f16c_acc_merge( libxsmm_generated_code*            io_generated_code,
                                                                               const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                               const unsigned int                 i_m_blocking,
                                                                               const unsigned int                 i_n_blocking )
{
  /* add the even/odd k partial sums and restore the m order of the regular accumulators */
  const unsigned int l_m_blocking = LIBXSMM_UPDIV( i_m_blocking, i_micro_kernel_config->vector_length );
  const char l_vname = i_micro_kernel_config->vector_name;
  const unsigned int l_vreg_tmp = i_n_blocking;
  const unsigned int l_vreg_hi_start = i_n_blocking + 2;
  const unsigned int l_vec_reg_acc_start = i_micro_kernel_config->vector_reg_count - (i_n_blocking * l_m_blocking);
  unsigned int l_i = 0;

  for ( l_i = 0; l_i < i_n_blocking * l_m_blocking; l_i++ ) {
    const unsigned int l_acc = l_vec_reg_acc_start + l_i;
    const unsigned int l_hi = l_vreg_hi_start + l_i;
    libxsmm_x86_instruction_vec_compute_3reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VSHUFPS, l_vname, l_hi, l_acc, l_vreg_tmp, 0x88 );
    libxsmm_x86_instruction_vec_compute_3reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VSHUFPS, l_vname, l_hi, l_acc, l_acc, 0xdd );
    libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VADDPS, l_vname, l_vreg_tmp, l_acc, l_acc );
    libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPERMPD_I, l_vname, l_acc, l_acc, 0xd8 );
    if ( l_vname == 'z' ) {
      libxsmm_x86_instruction_vec_compute_3reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VSHUFF64X2, l_vname, l_acc, l_acc, l_acc, 0xd8 );
    }
  }
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_m8_nofsdbcst( libxsmm_generated_code*            io_generated_code,
                                                                                const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                const unsigned int                 i_m_blocking,
                                                                                const unsigned int                 i_n_blocking )
{
  /* deriving register blocking from kernel config */
  unsigned int l_m_blocking = ( i_m_blocking % i_micro_kernel_config->vector_length  == 0 ) ? i_m_blocking/i_micro_kernel_config->vector_length : (i_m_blocking/i_micro_kernel_config->vector_length)+1;
  /* register blocking counter in n */
  unsigned int l_n = 0;
  /* register blocking counter in m */
  unsigned int l_m = 0;
  /* start register of accumulator */
  unsigned int l_vec_reg_acc_start = i_micro_kernel_config->vector_reg_count - (i_n_blocking * l_m_blocking);
  /* temp variable for b-offset to handle no-trans/trans B */
  int l_b_offset = 0;
  unsigned int l_b_idx_reg = LIBXSMM_X86_GP_REG_UNDEF, l_b_scale = 0;
  /* only the non-trans B column addressing depends on ldb */
  const unsigned int l_b_col_runtime_ld = ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0) ? 0 : libxsmm_is_runtime_set_ldb_gemm( i_xgemm_desc );
  /* k packing factor for VNNI */
  unsigned int l_k_pack_factor = 1;
  unsigned int l_vreg_ab_offset = 0;
  unsigned int l_is_Ai8_Bf16_gemm = ((LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_A_PREC( i_xgemm_desc->datatype )) &&
                                     (LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_B_PREC( i_xgemm_desc->datatype ))) ? 1 : 0;
  unsigned int l_is_Abf8_Bf16_gemm = ((LIBXSMM_DATATYPE_BF8 == LIBXSMM_GEMM_GETENUM_A_PREC( i_xgemm_desc->datatype )) &&
                                     (LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_B_PREC( i_xgemm_desc->datatype ))) ? 1 : 0;
  unsigned int l_is_Af16_Bf16_gemm =((LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_A_PREC( i_xgemm_desc->datatype )) &&
                                     (LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_B_PREC( i_xgemm_desc->datatype )) &&
                                     (i_micro_kernel_config->vmul_instruction != LIBXSMM_X86_INSTR_VDPPHPS)) ? 1 : 0;
  unsigned int l_use_f16_replacement_fma = (((l_is_Ai8_Bf16_gemm > 0 || l_is_Abf8_Bf16_gemm > 0 || l_is_Af16_Bf16_gemm > 0) && !LIBXSMM_X86_HAS_AVX512_FP16(io_generated_code->arch) && LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_COMP_PREC( i_xgemm_desc->datatype ))) ? 1 : 0;
  unsigned int l_use_f32_compute_with_f16_inp = (((l_is_Ai8_Bf16_gemm > 0 || l_is_Abf8_Bf16_gemm > 0 || l_is_Af16_Bf16_gemm > 0) && LIBXSMM_DATATYPE_F32 == LIBXSMM_GEMM_GETENUM_COMP_PREC( i_xgemm_desc->datatype ))) ? 1 : 0;
  char vname_cvt = i_micro_kernel_config->vector_name;

  if (l_is_Ai8_Bf16_gemm > 0) {
    l_vreg_ab_offset = 1;
    if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_USE_COL_VEC_SCF) > 0) {
      l_vreg_ab_offset = l_m_blocking;
    }
  }

  /* for VNNI we are stepping through to pack ks */
  if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == LIBXSMM_GEMM_FLAG_VNNI_A ) {
    l_k_pack_factor = libxsmm_cpuid_dot_pack_factor( (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype) );
  }

  /* load column vectors of A upfront */
  for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
    char l_b_vname = i_micro_kernel_config->vector_name;

    if (l_is_Af16_Bf16_gemm > 0 || l_is_Ai8_Bf16_gemm > 0 || l_is_Abf8_Bf16_gemm > 0) {
      if ( l_use_f32_compute_with_f16_inp > 0 || l_use_f16_replacement_fma > 0 ) {
        l_b_vname = (i_micro_kernel_config->vector_name == 'z') ? 'y' : 'x';
      }
    }

    if (l_use_f16_replacement_fma > 0) {
      vname_cvt = (l_b_vname == 'y') ? 'z' : ((l_b_vname == 'x') ? 'y' : i_micro_kernel_config->vector_name);
    }

    /* handle trans B */
    if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
      l_b_offset = l_n * i_micro_kernel_config->datatype_size_in2 * l_k_pack_factor;
    } else {
      l_b_offset = i_xgemm_desc->ldb * l_n * i_micro_kernel_config->datatype_size_in2;
    }
    libxsmm_generator_gemm_x86_b_column_sib( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, l_b_col_runtime_ld,
                                             l_n, i_n_blocking, l_b_offset, 0, &l_b_idx_reg, &l_b_scale, &l_b_offset );

    libxsmm_x86_instruction_vec_move( io_generated_code,
        i_micro_kernel_config->instruction_set,
        i_micro_kernel_config->b_vmove_instruction,
        i_gp_reg_mapping->gp_reg_b,
        l_b_idx_reg, l_b_scale,
        l_b_offset,
        l_b_vname,
        l_vreg_ab_offset+1+l_n, 0, 1, 0 );

    if ((l_is_Af16_Bf16_gemm > 0 || l_is_Ai8_Bf16_gemm > 0 || l_is_Abf8_Bf16_gemm > 0) && (l_use_f16_replacement_fma > 0 || l_use_f32_compute_with_f16_inp > 0)) {
      libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTPH2PS, vname_cvt, l_vreg_ab_offset+1+l_n, l_vreg_ab_offset+1+l_n );
    }

    if (l_n == i_n_blocking - 1) {
      /* handle trans B */
      if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
        l_b_offset = i_xgemm_desc->ldb * i_micro_kernel_config->datatype_size_in2;
      } else {
        l_b_offset = i_micro_kernel_config->datatype_size_in2 * l_k_pack_factor;
      }

      /* only the trans-B advance depends on ldb */
      libxsmm_generator_gemm_x86_advance_ptr_by_ld_reg( io_generated_code, i_micro_kernel_config,
                                                        ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0) ? libxsmm_is_runtime_set_ldb_gemm( i_xgemm_desc ) : 0,
                                                        i_gp_reg_mapping->gp_reg_b, i_gp_reg_mapping->gp_reg_help_1, i_gp_reg_mapping->gp_reg_help_2,
                                                        i_micro_kernel_config->datatype_size_in2, l_b_offset );
    }
  }

  for ( l_m = 0; l_m < l_m_blocking; l_m++ ) {
    char l_a_vname = (l_is_Ai8_Bf16_gemm == 0 && l_is_Abf8_Bf16_gemm == 0) ? i_micro_kernel_config->vector_name : ((l_use_f32_compute_with_f16_inp) ? (i_micro_kernel_config->vector_name == 'z' ? 'x' : 'x') : ((l_use_f16_replacement_fma > 0) ? (i_micro_kernel_config->vector_name == 'z' ? 'x' : 'x') : (i_micro_kernel_config->vector_name == 'z' ? 'y' : 'x')));
    unsigned int l_a_vmove_instruction = ((l_is_Ai8_Bf16_gemm > 0 || l_is_Abf8_Bf16_gemm > 0) && (io_generated_code->arch < LIBXSMM_X86_AVX512_SKX) && (l_m != (l_m_blocking - 1)) ) ? LIBXSMM_X86_INSTR_VMOVSD : i_micro_kernel_config->a_vmove_instruction;

    if (l_is_Af16_Bf16_gemm > 0) {
      if ( l_use_f32_compute_with_f16_inp > 0 || l_use_f16_replacement_fma > 0 ) {
        l_a_vname = (i_micro_kernel_config->vector_name == 'z') ? 'y' : 'x';
      }
    }

    libxsmm_x86_instruction_vec_move( io_generated_code,
        i_micro_kernel_config->instruction_set,
        l_a_vmove_instruction,
        i_gp_reg_mapping->gp_reg_a,
        LIBXSMM_X86_GP_REG_UNDEF, 0,
        (i_micro_kernel_config->datatype_size_in) * (i_micro_kernel_config->vector_length) * l_m * l_k_pack_factor,
        l_a_vname,
        l_vreg_ab_offset, ( l_m == (l_m_blocking - 1) ) ? i_micro_kernel_config->use_masking_a_c : 0, 1, 0 );

    /* Process vreg A in case of f16/i8 */
    libxsmm_generator_gemm_avx512_microkernel_process_vreg_A( io_generated_code, i_micro_kernel_config, i_xgemm_desc,
        vname_cvt, l_is_Ai8_Bf16_gemm, l_is_Abf8_Bf16_gemm, l_is_Af16_Bf16_gemm, l_use_f16_replacement_fma, l_use_f32_compute_with_f16_inp, l_m, l_m_blocking, l_vreg_ab_offset);

    /* prefetch a different A matrix provided by the prefetch pointers */
    if ( (i_xgemm_desc->prefetch == LIBXSMM_GEMM_PREFETCH_AL2) /*|| (i_xgemm_desc->prefetch == LIBXSMM_GEMM_PREFETCH_AL2BL2) || (i_xgemm_desc->prefetch == LIBXSMM_GEMM_PREFETCH_AL2BL2CL1)*/ ) {
      libxsmm_x86_instruction_prefetch( io_generated_code,
          LIBXSMM_X86_INSTR_PREFETCHT1,
          i_gp_reg_mapping->gp_reg_a_prefetch,
          LIBXSMM_X86_GP_REG_UNDEF, 0,
          (i_micro_kernel_config->datatype_size_in) * (i_micro_kernel_config->vector_length) * l_m * l_k_pack_factor);
    }

    for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
      /* post increment early */
      if ( (l_n == 0) && (l_m == l_m_blocking-1) ) {
        libxsmm_generator_gemm_x86_advance_ptr_by_ld_reg( io_generated_code, i_micro_kernel_config, libxsmm_is_runtime_set_lda_gemm( i_xgemm_desc ),
                                                          i_gp_reg_mapping->gp_reg_a, i_gp_reg_mapping->gp_reg_help_0, LIBXSMM_X86_GP_REG_UNDEF, 1,
                                                          (long long)i_xgemm_desc->lda*i_micro_kernel_config->datatype_size_in*l_k_pack_factor );

        /* if we prefetch next A into L2, we need to also increment the prefetch pointer */
        if ( (i_xgemm_desc->prefetch == LIBXSMM_GEMM_PREFETCH_AL2) /*|| (i_xgemm_desc->prefetch == LIBXSMM_GEMM_PREFETCH_AL2BL2) || (i_xgemm_desc->prefetch == LIBXSMM_GEMM_PREFETCH_AL2BL2CL1)*/ ) {
          libxsmm_generator_gemm_x86_advance_ptr_by_ld_reg( io_generated_code, i_micro_kernel_config, libxsmm_is_runtime_set_lda_gemm( i_xgemm_desc ),
                                                            i_gp_reg_mapping->gp_reg_a_prefetch, i_gp_reg_mapping->gp_reg_help_0, LIBXSMM_X86_GP_REG_UNDEF, 1,
                                                            (long long)i_xgemm_desc->lda*i_micro_kernel_config->datatype_size_in*l_k_pack_factor );
        }
      }
      /* issue fma */
      if ( LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) ) {
        const int l_a_unsigned = (LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) > 0) ? 1 : 0;
        const int l_b_unsigned = (LIBXSMM_GEMM_GETENUM_B_UNSIGNED(i_xgemm_desc->datatype) > 0) ? 1 : 0;
        if ( l_a_unsigned == l_b_unsigned ) {
          /* uu/ss: AVX10.2 (VL256_NVL) only, the dispatcher routes older archs to the emulation kernel */
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
              (l_a_unsigned != 0) ? LIBXSMM_X86_INSTR_VPDPBUUD : LIBXSMM_X86_INSTR_VPDPBSSD,
              i_micro_kernel_config->vector_name,
              l_vreg_ab_offset,
              l_vreg_ab_offset+1+l_n,
              l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
        } else if ( l_a_unsigned != 0 ) {
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
              i_micro_kernel_config->vmul_instruction,
              i_micro_kernel_config->vector_name,
              l_vreg_ab_offset+1+l_n,
              l_vreg_ab_offset,
              l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
        } else {
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
              i_micro_kernel_config->vmul_instruction,
              i_micro_kernel_config->vector_name,
              l_vreg_ab_offset,
              l_vreg_ab_offset+1+l_n,
              l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
        }
      } else if (l_use_f16_replacement_fma > 0) {
        libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTPH2PS, vname_cvt, l_vec_reg_acc_start + l_m + (l_m_blocking * l_n), l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
            i_micro_kernel_config->vmul_instruction,
            vname_cvt,
            l_vreg_ab_offset+1+l_n,
            l_vreg_ab_offset,
            l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
        libxsmm_x86_instruction_vec_compute_2reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VCVTPS2PH, vname_cvt, l_vec_reg_acc_start + l_m + (l_m_blocking * l_n), l_vec_reg_acc_start + l_m + (l_m_blocking * l_n), 0,
                                                                (io_generated_code->arch < LIBXSMM_X86_AVX512_SKX) ? 0 : 1, (io_generated_code->arch < LIBXSMM_X86_AVX512_SKX) ? 0 : 1, 0x00 );
      } else {
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
            i_micro_kernel_config->vmul_instruction,
            i_micro_kernel_config->vector_name,
            l_vreg_ab_offset+1+l_n,
            l_vreg_ab_offset,
            l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
      }
    }
  }
}


LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_i8_ss_uu_emu_nofsdbcst( libxsmm_generated_code*            io_generated_code,
                                                                                          const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                          const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                          const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                          const unsigned int                 i_m_blocking,
                                                                                          const unsigned int                 i_n_blocking )
{
  /* deriving register blocking from kernel config */
  unsigned int l_m_blocking = ( i_m_blocking % i_micro_kernel_config->vector_length  == 0 ) ? i_m_blocking/i_micro_kernel_config->vector_length : (i_m_blocking/i_micro_kernel_config->vector_length)+1;
  /* register blocking counter in n */
  unsigned int l_n = 0;
  /* register blocking counter in m */
  unsigned int l_m = 0;
  /* start register of accumulator */
  unsigned int l_vec_reg_acc_start = i_micro_kernel_config->vector_reg_count - (i_n_blocking * l_m_blocking);
  /* temp variable for b-offset to handle no-trans/trans B */
  int l_b_offset = 0;
  /* we need 2 passes as we unpack the bf16 data on the spot */
  unsigned int l_pass = 0;
  /* k packing factor for VNNI */
  unsigned int l_k_pack_factor = 1;

#if !defined(NDEBUG)
  if ( (i_n_blocking > 30) || (i_n_blocking < 1) ) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_N_BLOCK );
    return;
  }
  if ( (l_m_blocking < 1) || (l_m_blocking > 8) ) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_M_BLOCK );
    return;
  }
  if ( (((l_m_blocking*i_n_blocking) + l_m_blocking + 1) > 32) && ((i_n_blocking < 7) || (l_m_blocking > 4)) ) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_REG_BLOCK );
    return;
  }
#endif

  /* for VNNI we are stepping through to pack ks */
  if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == LIBXSMM_GEMM_FLAG_VNNI_A ) {
    l_k_pack_factor = libxsmm_cpuid_dot_pack_factor( (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype) );
  }

  for ( l_pass = 0; l_pass < 2; ++l_pass ) {
    /* load column vectors of A upfront */
    for ( l_m = 0; l_m < l_m_blocking; l_m++ ) {
      if ( l_pass == 0 ) {
        if ( i_micro_kernel_config->use_masking_a_c != 0 ) {
          libxsmm_x86_instruction_vec_move( io_generated_code,
            i_micro_kernel_config->instruction_set,
            i_micro_kernel_config->a_vmove_instruction,
            i_gp_reg_mapping->gp_reg_a,
            LIBXSMM_X86_GP_REG_UNDEF, 0,
            (i_micro_kernel_config->datatype_size_in) * (i_micro_kernel_config->vector_length) * l_m * l_k_pack_factor,
            i_micro_kernel_config->vector_name,
            1+l_m, ( l_m == (l_m_blocking - 1) ) ? i_micro_kernel_config->use_masking_a_c : 0, 1, 0 );

          /* we put "1" elements of B matrix into zmm 1+l_m */
          libxsmm_x86_instruction_vec_compute_2reg_mask(io_generated_code, LIBXSMM_X86_INSTR_VMOVDQU16_LD,
                                                        i_micro_kernel_config->vector_name, 1+l_m, 1+l_m, 3, 1);
        } else {
          /* we put "1" elements of B matrix into zmm 1+l_m */
          libxsmm_x86_instruction_vec_move( io_generated_code,
            i_micro_kernel_config->instruction_set,
            LIBXSMM_X86_INSTR_VMOVDQU16_LD,
            i_gp_reg_mapping->gp_reg_a,
            LIBXSMM_X86_GP_REG_UNDEF, 0,
            (i_micro_kernel_config->datatype_size_in) * (i_micro_kernel_config->vector_length) * l_m * l_k_pack_factor,
            i_micro_kernel_config->vector_name,
            1+l_m, 3, 1, 0 );
        }
      } else {
        libxsmm_x86_instruction_vec_move( io_generated_code,
            i_micro_kernel_config->instruction_set,
            i_micro_kernel_config->a_vmove_instruction,
            i_gp_reg_mapping->gp_reg_a,
            LIBXSMM_X86_GP_REG_UNDEF, 0,
            (i_micro_kernel_config->datatype_size_in) * (i_micro_kernel_config->vector_length) * l_m * l_k_pack_factor,
            i_micro_kernel_config->vector_name,
            1+l_m, ( l_m == (l_m_blocking - 1) ) ? i_micro_kernel_config->use_masking_a_c : 0, 1, 0 );

        /* we put "0" elements of B matrix into zmm 1+l_m */
        libxsmm_x86_instruction_vec_compute_2reg_imm8(io_generated_code, LIBXSMM_X86_INSTR_VPSRLD_I,
                                                      i_micro_kernel_config->vector_name, 1+l_m, 1+l_m, 16);
      }
      /* convert 32bit int to 16bit int */
      libxsmm_x86_instruction_vec_compute_2reg(io_generated_code, LIBXSMM_X86_INSTR_VPMOVUSDW,
                                               'z', 1+l_m, 1+l_m);
      /* convert 8bit ints to 16bit ints */
      if ( LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) > 0 ) {
        libxsmm_x86_instruction_vec_compute_2reg(io_generated_code, LIBXSMM_X86_INSTR_VPMOVZXBW,
                                                 'z', 1+l_m, 1+l_m);
      } else {
        libxsmm_x86_instruction_vec_compute_2reg(io_generated_code, LIBXSMM_X86_INSTR_VPMOVSXBW,
                                                 'z', 1+l_m, 1+l_m);
      }
    }

    for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
      /* handle trans B */
      if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
        l_b_offset = l_n * i_micro_kernel_config->datatype_size_in2 * l_k_pack_factor;
      } else {
        l_b_offset = i_xgemm_desc->ldb * l_n * i_micro_kernel_config->datatype_size_in2;
      }

      if ( l_pass == 1 ) {
        l_b_offset += 2;
      }

      libxsmm_x86_instruction_vec_move( io_generated_code,
          i_micro_kernel_config->instruction_set,
          LIBXSMM_X86_INSTR_VPBROADCASTW,
          i_gp_reg_mapping->gp_reg_b,
          LIBXSMM_X86_GP_REG_UNDEF, 0,
          l_b_offset,
          'y',
          0, 0, 1, 0 );

      if ((l_n == i_n_blocking - 1) && (l_pass == 1)) {
        /* handle trans B */
        if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
          l_b_offset = i_xgemm_desc->ldb * i_micro_kernel_config->datatype_size_in2;
        } else {
          l_b_offset = i_micro_kernel_config->datatype_size_in2 * l_k_pack_factor;
        }

        libxsmm_x86_instruction_alu_imm( io_generated_code,
            i_micro_kernel_config->alu_add_instruction,
            i_gp_reg_mapping->gp_reg_b,
            l_b_offset );
      }

      if ( LIBXSMM_GEMM_GETENUM_B_UNSIGNED(i_xgemm_desc->datatype) > 0 ) {
        libxsmm_x86_instruction_vec_compute_2reg(io_generated_code, LIBXSMM_X86_INSTR_VPMOVZXBW,
                                                 'z', 0, 0);
      } else {
        libxsmm_x86_instruction_vec_compute_2reg(io_generated_code, LIBXSMM_X86_INSTR_VPMOVSXBW,
                                                 'z', 0, 0);
      }

      for ( l_m = 0; l_m < l_m_blocking; l_m++ ) {
        /* post increment early */
        if ( (l_m == 0) && (l_n == i_n_blocking-1) && (l_pass == 1) ) {
          libxsmm_x86_instruction_alu_imm( io_generated_code,
              i_micro_kernel_config->alu_add_instruction,
              i_gp_reg_mapping->gp_reg_a,
              (long long)i_xgemm_desc->lda*i_micro_kernel_config->datatype_size_in*l_k_pack_factor );
        }
        /* issue fma */
        if ( io_generated_code->arch == LIBXSMM_X86_AVX512_SKX ) {
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                    LIBXSMM_X86_INSTR_VPMADDWD,
                                                    i_micro_kernel_config->vector_name,
                                                    1+l_m,
                                                    0,
                                                    l_vec_reg_acc_start - 1 );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                    LIBXSMM_X86_INSTR_VPADDD,
                                                    i_micro_kernel_config->vector_name,
                                                    l_vec_reg_acc_start - 1,
                                                    l_vec_reg_acc_start + l_m + (l_m_blocking * l_n),
                                                    l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
        } else {
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
              LIBXSMM_X86_INSTR_VPDPWSSD,
              i_micro_kernel_config->vector_name,
              1+l_m,
              0,
              l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
        }
      }
    }
  }
}


LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_m8_i8_ss_uu_emu_nofsdbcst( libxsmm_generated_code*            io_generated_code,
                                                                                             const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                             const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                             const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                             const unsigned int                 i_m_blocking,
                                                                                             const unsigned int                 i_n_blocking )
{
  /* deriving register blocking from kernel config */
  unsigned int l_m_blocking = ( i_m_blocking % i_micro_kernel_config->vector_length  == 0 ) ? i_m_blocking/i_micro_kernel_config->vector_length : (i_m_blocking/i_micro_kernel_config->vector_length)+1;
  /* register blocking counter in n */
  unsigned int l_n = 0;
  /* register blocking counter in m */
  unsigned int l_m = 0;
  /* start register of accumulator */
  unsigned int l_vec_reg_acc_start = i_micro_kernel_config->vector_reg_count - (i_n_blocking * l_m_blocking);
  /* temp variable for b-offset to handle no-trans/trans B */
  int l_b_offset = 0;
  /* we need 2 passes as we unpack the bf16 data on the spot */
  unsigned int l_pass = 0;
  /* k packing factor for VNNI */
  unsigned int l_k_pack_factor = 1;

#if !defined(NDEBUG)
  if ( (i_n_blocking > 30) || (i_n_blocking < 1) ) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_N_BLOCK );
    return;
  }

  if ( io_generated_code->arch == LIBXSMM_X86_AVX512_VL256_SKX ||io_generated_code->arch == LIBXSMM_X86_AVX512_VL256_CLX
       || io_generated_code->arch == LIBXSMM_X86_AVX512_VL256_CPX) {
      if ( ((l_m_blocking*i_n_blocking) + i_n_blocking + 1) > 32 ) {
        LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_REG_BLOCK );
        return;
      }
      if ( (l_m_blocking < 1) || (l_m_blocking > 8) ) {
        LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_M_BLOCK );
        return;
      }
  } else {
      if ( (l_m_blocking < 1) || (l_m_blocking > 4) ) {
        LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_M_BLOCK );
        return;
      }
      if ( (((l_m_blocking*i_n_blocking) + l_m_blocking + 1) > 32) && (i_n_blocking < 7) ) {
        LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_REG_BLOCK );
        return;
      }
  }
#endif

  /* for VNNI we are stepping through to pack ks */
  if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == LIBXSMM_GEMM_FLAG_VNNI_A ) {
    l_k_pack_factor = libxsmm_cpuid_dot_pack_factor( (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype) );
  }

  for ( l_pass = 0; l_pass < 2; ++l_pass ) {
    /* load column vectors of A upfront */
    for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
      /* handle trans B */
      if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
        l_b_offset = l_n * i_micro_kernel_config->datatype_size_in2 * l_k_pack_factor;
      } else {
        l_b_offset = i_xgemm_desc->ldb * l_n * i_micro_kernel_config->datatype_size_in2;
      }

      if ( l_pass == 1 ) {
        l_b_offset += 2;
      }

      libxsmm_x86_instruction_vec_move( io_generated_code,
          i_micro_kernel_config->instruction_set,
          LIBXSMM_X86_INSTR_VPBROADCASTW,
          i_gp_reg_mapping->gp_reg_b,
          LIBXSMM_X86_GP_REG_UNDEF, 0,
          l_b_offset,
          'x',
          1+l_n, 0, 1, 0 );

      if ((l_n == i_n_blocking - 1) && (l_pass == 1)) {
        /* handle trans B */
        if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
          l_b_offset = i_xgemm_desc->ldb * i_micro_kernel_config->datatype_size_in2;
        } else {
          l_b_offset = i_micro_kernel_config->datatype_size_in2 * l_k_pack_factor;
        }

        libxsmm_x86_instruction_alu_imm( io_generated_code,
            i_micro_kernel_config->alu_add_instruction,
            i_gp_reg_mapping->gp_reg_b,
            l_b_offset );
      }

      if ( LIBXSMM_GEMM_GETENUM_B_UNSIGNED(i_xgemm_desc->datatype) > 0 ) {
        libxsmm_x86_instruction_vec_compute_2reg(io_generated_code, LIBXSMM_X86_INSTR_VPMOVZXBW,
                                                 'y', 1+l_n, 1+l_n);
      } else {
        libxsmm_x86_instruction_vec_compute_2reg(io_generated_code, LIBXSMM_X86_INSTR_VPMOVSXBW,
                                                 'y', 1+l_n, 1+l_n);
      }
    }
    for ( l_m = 0; l_m < l_m_blocking; l_m++ ) {
      if ( l_pass == 0 ) {
        if ( i_micro_kernel_config->use_masking_a_c != 0 ) {
          libxsmm_x86_instruction_vec_move( io_generated_code,
            i_micro_kernel_config->instruction_set,
            i_micro_kernel_config->a_vmove_instruction,
            i_gp_reg_mapping->gp_reg_a,
            LIBXSMM_X86_GP_REG_UNDEF, 0,
            (i_micro_kernel_config->datatype_size_in) * (i_micro_kernel_config->vector_length) * l_m * l_k_pack_factor,
            i_micro_kernel_config->vector_name,
            0, ( l_m == (l_m_blocking - 1) ) ? i_micro_kernel_config->use_masking_a_c : 0, 1, 0 );

          /* we put "1" elements of B matrix into zmm 1+l_m */
          libxsmm_x86_instruction_vec_compute_2reg_mask(io_generated_code, LIBXSMM_X86_INSTR_VMOVDQU16_LD,
                                                        i_micro_kernel_config->vector_name, 0, 0, 3, 1);
        } else {
          /* we put "1" elements of B matrix into zmm 1+l_m */
          libxsmm_x86_instruction_vec_move( io_generated_code,
            i_micro_kernel_config->instruction_set,
            LIBXSMM_X86_INSTR_VMOVDQU16_LD,
            i_gp_reg_mapping->gp_reg_a,
            LIBXSMM_X86_GP_REG_UNDEF, 0,
            (i_micro_kernel_config->datatype_size_in) * (i_micro_kernel_config->vector_length) * l_m * l_k_pack_factor,
            i_micro_kernel_config->vector_name,
            0, 3, 1, 0 );
        }
      } else {
        libxsmm_x86_instruction_vec_move( io_generated_code,
            i_micro_kernel_config->instruction_set,
            i_micro_kernel_config->a_vmove_instruction,
            i_gp_reg_mapping->gp_reg_a,
            LIBXSMM_X86_GP_REG_UNDEF, 0,
            (i_micro_kernel_config->datatype_size_in) * (i_micro_kernel_config->vector_length) * l_m * l_k_pack_factor,
            i_micro_kernel_config->vector_name,
            0, ( l_m == (l_m_blocking - 1) ) ? i_micro_kernel_config->use_masking_a_c : 0, 1, 0 );

        /* we put "0" elements of B matrix into zmm 1+l_m */
        libxsmm_x86_instruction_vec_compute_2reg_imm8(io_generated_code, LIBXSMM_X86_INSTR_VPSRLD_I,
                                                      i_micro_kernel_config->vector_name, 0, 0, 16);
      }

      /* convert 32bit int to 16bit int */
      libxsmm_x86_instruction_vec_compute_2reg(io_generated_code, LIBXSMM_X86_INSTR_VPMOVUSDW,
                                               'y', 0, 0);
      /* convert 8bit ints to 16bit ints */
      if ( LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) > 0 ) {
        libxsmm_x86_instruction_vec_compute_2reg(io_generated_code, LIBXSMM_X86_INSTR_VPMOVZXBW,
                                                 'y', 0, 0);
      } else {
        libxsmm_x86_instruction_vec_compute_2reg(io_generated_code, LIBXSMM_X86_INSTR_VPMOVSXBW,
                                                 'y', 0, 0);
      }

      for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
        /* post increment early */
        if ( (l_n == 0) && (l_m == l_m_blocking-1) && (l_pass == 1) ) {
          libxsmm_x86_instruction_alu_imm( io_generated_code,
              i_micro_kernel_config->alu_add_instruction,
              i_gp_reg_mapping->gp_reg_a,
              (long long)i_xgemm_desc->lda*i_micro_kernel_config->datatype_size_in*l_k_pack_factor );
        }
        /* issue fma */
        if ( io_generated_code->arch == LIBXSMM_X86_AVX512_VL256_SKX ) {
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                    LIBXSMM_X86_INSTR_VPMADDWD,
                                                    i_micro_kernel_config->vector_name,
                                                    1+l_n,
                                                    0,
                                                    l_vec_reg_acc_start - 1 );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                    LIBXSMM_X86_INSTR_VPADDD,
                                                    i_micro_kernel_config->vector_name,
                                                    l_vec_reg_acc_start - 1,
                                                    l_vec_reg_acc_start + l_m + (l_m_blocking * l_n),
                                                    l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
        } else {
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
              LIBXSMM_X86_INSTR_VPDPWSSD,
              i_micro_kernel_config->vector_name,
              1+l_n,
              0,
              l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
        }
      }
    }
  }
}


LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_bf16_emu_nofsdbcst( libxsmm_generated_code*            io_generated_code,
                                                                                      const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                      const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                      const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                      const unsigned int                 i_m_blocking,
                                                                                      const unsigned int                 i_n_blocking )
{
  /* deriving register blocking from kernel config */
  unsigned int l_m_blocking = ( i_m_blocking % i_micro_kernel_config->vector_length  == 0 ) ? i_m_blocking/i_micro_kernel_config->vector_length : (i_m_blocking/i_micro_kernel_config->vector_length)+1;
  /* register blocking counter in n */
  unsigned int l_n = 0;
  /* register blocking counter in m */
  unsigned int l_m = 0;
  /* start register of accumulator */
  unsigned int l_vec_reg_acc_start = i_micro_kernel_config->vector_reg_count - (i_n_blocking * l_m_blocking);
  /* temp variable for b-offset to handle no-trans/trans B */
  int l_b_offset = 0;
  /* we need 2 passes as we unpack the bf16 data on the spot */
  unsigned int l_pass = 0;
  /* k packing factor for VNNI */
  unsigned int l_k_pack_factor = 1;

#if !defined(NDEBUG)
  if ( (i_n_blocking > 30) || (i_n_blocking < 1) ) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_N_BLOCK );
    return;
  }
  if ( (l_m_blocking < 1) || (l_m_blocking > 4) ) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_M_BLOCK );
    return;
  }
  if ( (((l_m_blocking*i_n_blocking) + l_m_blocking + 1) > 32) && (i_n_blocking < 7) ) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_REG_BLOCK );
    return;
  }
#endif

  /* for VNNI we are stepping through to pack ks */
  if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == LIBXSMM_GEMM_FLAG_VNNI_A ) {
    l_k_pack_factor = libxsmm_cpuid_dot_pack_factor( (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype) );
  }

  for ( l_pass = 0; l_pass < 2; ++l_pass ) {
    /* load column vectors of A upfront */
    for ( l_m = 0; l_m < l_m_blocking; l_m++ ) {
      if ( l_pass == 0 ) {
        if ( i_micro_kernel_config->use_masking_a_c != 0 ) {
          libxsmm_x86_instruction_vec_move( io_generated_code,
            i_micro_kernel_config->instruction_set,
            i_micro_kernel_config->a_vmove_instruction,
            i_gp_reg_mapping->gp_reg_a,
            LIBXSMM_X86_GP_REG_UNDEF, 0,
            (i_micro_kernel_config->datatype_size_in) * (i_micro_kernel_config->vector_length) * l_m * l_k_pack_factor,
            i_micro_kernel_config->vector_name,
            1+l_m, ( l_m == (l_m_blocking - 1) ) ? i_micro_kernel_config->use_masking_a_c : 0, 1, 0 );

          /* we put "1" elements of B matrix into zmm 1+l_m */
          libxsmm_x86_instruction_vec_compute_2reg_mask(io_generated_code, LIBXSMM_X86_INSTR_VMOVDQU16_LD,
                                                        i_micro_kernel_config->vector_name, 1+l_m, 1+l_m, 3, 1);
        } else {
          /* we put "1" elements of B matrix into zmm 1+l_m */
          libxsmm_x86_instruction_vec_move( io_generated_code,
            i_micro_kernel_config->instruction_set,
            LIBXSMM_X86_INSTR_VMOVDQU16_LD,
            i_gp_reg_mapping->gp_reg_a,
            LIBXSMM_X86_GP_REG_UNDEF, 0,
            (i_micro_kernel_config->datatype_size_in) * (i_micro_kernel_config->vector_length) * l_m * l_k_pack_factor,
            i_micro_kernel_config->vector_name,
            1+l_m, 3, 1, 0 );
        }
      } else {
        libxsmm_x86_instruction_vec_move( io_generated_code,
            i_micro_kernel_config->instruction_set,
            i_micro_kernel_config->a_vmove_instruction,
            i_gp_reg_mapping->gp_reg_a,
            LIBXSMM_X86_GP_REG_UNDEF, 0,
            (i_micro_kernel_config->datatype_size_in) * (i_micro_kernel_config->vector_length) * l_m * l_k_pack_factor,
            i_micro_kernel_config->vector_name,
            1+l_m, ( l_m == (l_m_blocking - 1) ) ? i_micro_kernel_config->use_masking_a_c : 0, 1, 0 );

        /* we put "0" elements of B matrix into zmm 1+l_m */
        libxsmm_x86_instruction_vec_compute_2reg_imm8(io_generated_code, LIBXSMM_X86_INSTR_VPSLLD_I,
                                                      i_micro_kernel_config->vector_name, 1+l_m, 1+l_m, 16);
      }
    }

    for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
      /* handle trans B */
      if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
        l_b_offset = l_n * i_micro_kernel_config->datatype_size_in2 * l_k_pack_factor;
      } else {
        l_b_offset = i_xgemm_desc->ldb * l_n * i_micro_kernel_config->datatype_size_in2;
      }

      libxsmm_x86_instruction_vec_move( io_generated_code,
          i_micro_kernel_config->instruction_set,
          i_micro_kernel_config->b_vmove_instruction,
          i_gp_reg_mapping->gp_reg_b,
          LIBXSMM_X86_GP_REG_UNDEF, 0,
          l_b_offset,
          i_micro_kernel_config->vector_name,
          0, 0, 1, 0 );

      if ((l_n == i_n_blocking - 1) && (l_pass == 1)) {
        /* handle trans B */
        if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
          l_b_offset = i_xgemm_desc->ldb * i_micro_kernel_config->datatype_size_in2;
        } else {
          l_b_offset = i_micro_kernel_config->datatype_size_in2 * l_k_pack_factor;
        }

        libxsmm_x86_instruction_alu_imm( io_generated_code,
            i_micro_kernel_config->alu_add_instruction,
            i_gp_reg_mapping->gp_reg_b,
            l_b_offset );
      }

      if ( l_pass == 0 ) {
        /* we put "1" elements of B matrix into zmm0 */
        libxsmm_x86_instruction_vec_compute_2reg_mask(io_generated_code, LIBXSMM_X86_INSTR_VMOVDQU16_LD,
                                                      i_micro_kernel_config->vector_name, 0, 0, 3, 1);
      } else {
        /* we put "0" elements of B matrix into zmm0 */
        libxsmm_x86_instruction_vec_compute_2reg_imm8(io_generated_code, LIBXSMM_X86_INSTR_VPSLLD_I,
                                                      i_micro_kernel_config->vector_name, 0, 0, 16);
      }

      for ( l_m = 0; l_m < l_m_blocking; l_m++ ) {
        /* post increment early */
        if ( (l_m == 0) && (l_n == i_n_blocking-1) && (l_pass == 1) ) {
          libxsmm_x86_instruction_alu_imm( io_generated_code,
              i_micro_kernel_config->alu_add_instruction,
              i_gp_reg_mapping->gp_reg_a,
              (long long)i_xgemm_desc->lda*i_micro_kernel_config->datatype_size_in*l_k_pack_factor );
        }
        /* issue fma */
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
            LIBXSMM_X86_INSTR_VFMADD231PS,
            i_micro_kernel_config->vector_name,
            1+l_m,
            0,
            l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
      }
    }
  }
}


LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_m8_bf16_emu_nofsdbcst( libxsmm_generated_code*            io_generated_code,
                                                                                         const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                         const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                         const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                         const unsigned int                 i_m_blocking,
                                                                                         const unsigned int                 i_n_blocking )
{
  /* deriving register blocking from kernel config */
  unsigned int l_m_blocking = ( i_m_blocking % i_micro_kernel_config->vector_length  == 0 ) ? i_m_blocking/i_micro_kernel_config->vector_length : (i_m_blocking/i_micro_kernel_config->vector_length)+1;
  /* register blocking counter in n */
  unsigned int l_n = 0;
  /* register blocking counter in m */
  unsigned int l_m = 0;
  /* start register of accumulator */
  unsigned int l_vec_reg_acc_start = i_micro_kernel_config->vector_reg_count - (i_n_blocking * l_m_blocking);
  /* temp variable for b-offset to handle no-trans/trans B */
  int l_b_offset = 0;
  /* we need 2 passes as we unpack the bf16 data on the spot */
  unsigned int l_pass = 0;
  /* k packing factor for VNNI */
  unsigned int l_k_pack_factor = 1;

#if !defined(NDEBUG)
  if ( (i_n_blocking > 30) || (i_n_blocking < 1) ) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_N_BLOCK );
    return;
  }

  if ( io_generated_code->arch == LIBXSMM_X86_AVX512_VL256_SKX ||io_generated_code->arch == LIBXSMM_X86_AVX512_VL256_CLX
       || io_generated_code->arch == LIBXSMM_X86_AVX512_VL256_CPX) {
      if ( ((l_m_blocking*i_n_blocking) + i_n_blocking + 1) > 32 ) {
        LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_REG_BLOCK );
        return;
      }
      if ( (l_m_blocking < 1) || (l_m_blocking > 8) ) {
        LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_M_BLOCK );
        return;
      }
  } else {
      if ( (l_m_blocking < 1) || (l_m_blocking > 4) ) {
        LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_M_BLOCK );
        return;
      }
      if ( (((l_m_blocking*i_n_blocking) + l_m_blocking + 1) > 32) && (i_n_blocking < 7) ) {
        LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_REG_BLOCK );
        return;
      }
  }
#endif

  /* for VNNI we are stepping through to pack ks */
  if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == LIBXSMM_GEMM_FLAG_VNNI_A ) {
    l_k_pack_factor = libxsmm_cpuid_dot_pack_factor( (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype) );
  }

  for ( l_pass = 0; l_pass < 2; ++l_pass ) {
    /* load column vectors of A upfront */
    for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
      /* handle trans B */
      if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
        l_b_offset = l_n * i_micro_kernel_config->datatype_size_in2 * l_k_pack_factor;
      } else {
        l_b_offset = i_xgemm_desc->ldb * l_n * i_micro_kernel_config->datatype_size_in2;
      }

      libxsmm_x86_instruction_vec_move( io_generated_code,
          i_micro_kernel_config->instruction_set,
          i_micro_kernel_config->b_vmove_instruction,
          i_gp_reg_mapping->gp_reg_b,
          LIBXSMM_X86_GP_REG_UNDEF, 0,
          l_b_offset,
          i_micro_kernel_config->vector_name,
          1+l_n, 0, 1, 0 );

      if ((l_n == i_n_blocking - 1) && (l_pass == 1)) {
        /* handle trans B */
        if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
          l_b_offset = i_xgemm_desc->ldb * i_micro_kernel_config->datatype_size_in2;
        } else {
          l_b_offset = i_micro_kernel_config->datatype_size_in2 * l_k_pack_factor;
        }

        libxsmm_x86_instruction_alu_imm( io_generated_code,
            i_micro_kernel_config->alu_add_instruction,
            i_gp_reg_mapping->gp_reg_b,
            l_b_offset );
      }

      if ( l_pass == 0 ) {
        /* we put "1" elements of B matrix into zmm0 */
        libxsmm_x86_instruction_vec_compute_2reg_mask(io_generated_code, LIBXSMM_X86_INSTR_VMOVDQU16_LD,
                                                      i_micro_kernel_config->vector_name, 1+l_n, 1+l_n, 3, 1);
      } else {
        /* we put "0" elements of B matrix into zmm0 */
        libxsmm_x86_instruction_vec_compute_2reg_imm8(io_generated_code, LIBXSMM_X86_INSTR_VPSLLD_I,
                                                      i_micro_kernel_config->vector_name, 1+l_n, 1+l_n, 16);
      }
    }
    for ( l_m = 0; l_m < l_m_blocking; l_m++ ) {
      if ( l_pass == 0 ) {
        if ( i_micro_kernel_config->use_masking_a_c != 0 ) {
          libxsmm_x86_instruction_vec_move( io_generated_code,
            i_micro_kernel_config->instruction_set,
            i_micro_kernel_config->a_vmove_instruction,
            i_gp_reg_mapping->gp_reg_a,
            LIBXSMM_X86_GP_REG_UNDEF, 0,
            (i_micro_kernel_config->datatype_size_in) * (i_micro_kernel_config->vector_length) * l_m * l_k_pack_factor,
            i_micro_kernel_config->vector_name,
            0, ( l_m == (l_m_blocking - 1) ) ? i_micro_kernel_config->use_masking_a_c : 0, 1, 0 );

          /* we put "1" elements of B matrix into zmm 1+l_m */
          libxsmm_x86_instruction_vec_compute_2reg_mask(io_generated_code, LIBXSMM_X86_INSTR_VMOVDQU16_LD,
                                                        i_micro_kernel_config->vector_name, 0, 0, 3, 1);
        } else {
          /* we put "1" elements of B matrix into zmm 1+l_m */
          libxsmm_x86_instruction_vec_move( io_generated_code,
            i_micro_kernel_config->instruction_set,
            LIBXSMM_X86_INSTR_VMOVDQU16_LD,
            i_gp_reg_mapping->gp_reg_a,
            LIBXSMM_X86_GP_REG_UNDEF, 0,
            (i_micro_kernel_config->datatype_size_in) * (i_micro_kernel_config->vector_length) * l_m * l_k_pack_factor,
            i_micro_kernel_config->vector_name,
            0, 3, 1, 0 );
        }
      } else {
        libxsmm_x86_instruction_vec_move( io_generated_code,
            i_micro_kernel_config->instruction_set,
            i_micro_kernel_config->a_vmove_instruction,
            i_gp_reg_mapping->gp_reg_a,
            LIBXSMM_X86_GP_REG_UNDEF, 0,
            (i_micro_kernel_config->datatype_size_in) * (i_micro_kernel_config->vector_length) * l_m * l_k_pack_factor,
            i_micro_kernel_config->vector_name,
            0, ( l_m == (l_m_blocking - 1) ) ? i_micro_kernel_config->use_masking_a_c : 0, 1, 0 );

        /* we put "0" elements of B matrix into zmm 1+l_m */
        libxsmm_x86_instruction_vec_compute_2reg_imm8(io_generated_code, LIBXSMM_X86_INSTR_VPSLLD_I,
                                                      i_micro_kernel_config->vector_name, 0, 0, 16);
      }

      for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
        /* post increment early */
        if ( (l_n == 0) && (l_m == l_m_blocking-1) && (l_pass == 1) ) {
          libxsmm_x86_instruction_alu_imm( io_generated_code,
              i_micro_kernel_config->alu_add_instruction,
              i_gp_reg_mapping->gp_reg_a,
              (long long)i_xgemm_desc->lda*i_micro_kernel_config->datatype_size_in*l_k_pack_factor );
        }
        /* issue fma */
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
            LIBXSMM_X86_INSTR_VFMADD231PS,
            i_micro_kernel_config->vector_name,
            1+l_n,
            0,
            l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
      }
    }
  }
}


LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_fsdbcst( libxsmm_generated_code*            io_generated_code,
                                                                           const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                           const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                           const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                           const unsigned int                 i_n_blocking,
                                                                           const unsigned int                 i_k_blocking )
{
  unsigned int  l_n;
  unsigned int  l_k;
  unsigned int  l_n_accs = 0;
  unsigned int  l_acck = 0;
  unsigned char l_vec_name_ld_a = i_micro_kernel_config->vector_name;
  unsigned int  l_vreg_ab_offset = 0;
  unsigned int  l_k_pack_factor = 1;
  unsigned int  l_k_iters = i_k_blocking;
  unsigned int  l_a_vmove_instruction = i_micro_kernel_config->a_vmove_instruction;

#if !defined(NDEBUG)
  if ( i_n_blocking > 28 ) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_N_BLOCK );
    return;
  }
#endif

  if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == LIBXSMM_GEMM_FLAG_VNNI_A ) {
    l_k_pack_factor = libxsmm_cpuid_dot_pack_factor( (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype) );
    l_k_iters = i_k_blocking / l_k_pack_factor;
    if ( i_k_blocking % l_k_pack_factor != 0 ) {
      LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_K_BLOCK );
      return;
    }
  }

  /* compute number of n accumulators to hide FMA latencies */
  if (i_n_blocking >= 12) {
    l_n_accs = 1;
  } else if (i_n_blocking >= 6) {
    l_n_accs = 2;
  } else {
    l_n_accs = 4;
  }
  if ( l_n_accs > l_k_iters ) {
    l_n_accs = l_k_iters;
    l_n_accs = (l_n_accs == 0) ? 1 : l_n_accs;
  }
  /* ACCK: sets are zeroed/reduced around the K loop (all sets, independent of this body's K) */
  l_acck = ( (LIBXSMM_X86_RB_LAYOUT_ACCK == i_micro_kernel_config->rb_layout) && (l_k_iters > 0) ) ? 1 : 0;
  if ( l_acck != 0 ) {
    l_n_accs = (i_n_blocking >= 12) ? 1 : ( (i_n_blocking >= 6) ? 2 : 4 );
  } else if ( LIBXSMM_GENERATOR_GEMM_IS_U8S8_VNNI_A(i_xgemm_desc) ) {
    l_n_accs = libxsmm_i8_heuristic_n_accs(i_n_blocking, l_k_iters);
    {
      /* registers 0-1 hold A, SKX and VL256 need 2-3 for the 16bit 1's and the product */
      const unsigned int l_n_free = ( (io_generated_code->arch < LIBXSMM_X86_AVX512_CLX) && (io_generated_code->arch != LIBXSMM_X86_AVX512_VL256_NVL) ) ? 28 : 30;
      if ( l_n_accs * i_n_blocking > l_n_free ) {
        l_n_accs = LIBXSMM_MAX(l_n_free / i_n_blocking, 1);
      }
    }
  } else if ( LIBXSMM_GENERATOR_GEMM_IS_BF16_VNNI_A(i_xgemm_desc) ) {
    l_n_accs = libxsmm_bf16_heuristic_n_accs(i_n_blocking, l_k_iters, (unsigned int)i_xgemm_desc->m, (unsigned int)i_xgemm_desc->n);
  }

  /* for flat VNNI layout kernel set masking register */
  if ( (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) &&
         ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0) ) {
    unsigned int l_mask[16] = {0xffff0000, 0xffff0000, 0xffff0000, 0xffff0000,
                               0xffff0000, 0xffff0000, 0xffff0000, 0xffff0000,
                               0xffff0000, 0xffff0000, 0xffff0000, 0xffff0000,
                               0xffff0000, 0xffff0000, 0xffff0000, 0xffff0000 };
    libxsmm_x86_instruction_full_vec_load_of_constants ( io_generated_code,
                                                         (const unsigned char *)l_mask,
                                                         "my_bf16_mask",
                                                         i_micro_kernel_config->vector_name,
                                                         3 );
    /* setting vector length for a load to 'y' */
    l_vec_name_ld_a = 'y';
  }

  /* xor additional accumulator, if needed */
  for ( l_k = 1; (l_acck == 0) && (l_k < l_n_accs); l_k++) {
    for ( l_n = 0; l_n < i_n_blocking; l_n++) {
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                           i_micro_kernel_config->vxor_instruction,
                                           i_micro_kernel_config->vector_name,
                                           i_micro_kernel_config->vector_reg_count - (i_n_blocking*(l_k+1)) + l_n,
                                           i_micro_kernel_config->vector_reg_count - (i_n_blocking*(l_k+1)) + l_n,
                                           i_micro_kernel_config->vector_reg_count - (i_n_blocking*(l_k+1)) + l_n );
    }
  }

  /* in case of int8 GEMM on SKX use zmm2 for 16bit 1's */
  if ( (LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) &&
         ((io_generated_code->arch == LIBXSMM_X86_AVX512_VL256_SKX) ||(io_generated_code->arch == LIBXSMM_X86_AVX512_VL256_CLX)
          || (io_generated_code->arch == LIBXSMM_X86_AVX512_VL256_CPX))
      ) {
    short l_all_ones[16] = { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,1};
    libxsmm_x86_instruction_full_vec_load_of_constants ( io_generated_code,
                                                         (const unsigned char *)l_all_ones,
                                                         "my_int16_ones",
                                                         i_micro_kernel_config->vector_name,
                                                         2 );
  } else if ( (LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) &&
         (io_generated_code->arch < LIBXSMM_X86_AVX512_CLX) ) {
    short l_all_ones[32] = { 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 };
    libxsmm_x86_instruction_full_vec_load_of_constants ( io_generated_code,
                                                         (const unsigned char *)l_all_ones,
                                                         "my_int16_ones",
                                                         i_micro_kernel_config->vector_name,
                                                         2 );
  }

  /* apply k blocking */
  for ( l_k = 0; l_k < l_k_iters; l_k++ ) {
    if ( l_k == 0 ) {
      /* load A */
      libxsmm_x86_instruction_vec_move( io_generated_code,
                                        io_generated_code->arch,
                                        l_a_vmove_instruction,
                                        i_gp_reg_mapping->gp_reg_a,
                                        LIBXSMM_X86_GP_REG_UNDEF, 0,
                                        i_xgemm_desc->lda * l_k * i_micro_kernel_config->datatype_size_in * l_k_pack_factor,
                                        l_vec_name_ld_a,
                                        0 + l_vreg_ab_offset,
                                        i_micro_kernel_config->use_masking_a_c, 1, 0 );

      if ( l_k_iters > 1 ) {
        /* second A load in first iteration, in case of large blockings -> hiding L1 latencies */
        libxsmm_x86_instruction_vec_move( io_generated_code,
                                          io_generated_code->arch,
                                          l_a_vmove_instruction,
                                          i_gp_reg_mapping->gp_reg_a,
                                          LIBXSMM_X86_GP_REG_UNDEF, 0,
                                          i_xgemm_desc->lda * (l_k+1) * i_micro_kernel_config->datatype_size_in * l_k_pack_factor,
                                          l_vec_name_ld_a,
                                          1 + l_vreg_ab_offset,
                                          i_micro_kernel_config->use_masking_a_c, 1, 0 );

      }
    } else if ( l_k < (l_k_iters - 1) ) {
      /* pipelined load of A, one k iteration ahead */
      libxsmm_x86_instruction_vec_move( io_generated_code,
                                        io_generated_code->arch,
                                        l_a_vmove_instruction,
                                        i_gp_reg_mapping->gp_reg_a,
                                        LIBXSMM_X86_GP_REG_UNDEF, 0,
                                        i_xgemm_desc->lda * (l_k+1) * i_micro_kernel_config->datatype_size_in * l_k_pack_factor,
                                        l_vec_name_ld_a,
                                        (l_k+1)%2 + l_vreg_ab_offset,
                                        i_micro_kernel_config->use_masking_a_c, 1, 0 );

    }

    /* in last k-iteration: advance pointers */
    if ( l_k == (l_k_iters - 1) ) {
      libxsmm_x86_instruction_alu_imm( io_generated_code,
                                       i_micro_kernel_config->alu_add_instruction,
                                       i_gp_reg_mapping->gp_reg_a,
                                       (long long)i_k_blocking * i_micro_kernel_config->datatype_size_in * i_xgemm_desc->lda );
    }

    if ( (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) &&
         ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0) ) {
      /* convert 16 bit values into 32 bit (integer convert) */
      libxsmm_x86_instruction_vec_compute_2reg( io_generated_code,
            LIBXSMM_X86_INSTR_VPMOVSXWD,
            i_micro_kernel_config->vector_name,
            l_k%2, l_k%2 );
      libxsmm_x86_instruction_vec_compute_2reg_imm8(io_generated_code,
            LIBXSMM_X86_INSTR_VPSLLD_I,
            i_micro_kernel_config->vector_name,
            l_k%2, l_k%2, 16 );
    }

    /* compute vectorwidth (A) * column broadcast (B) */
    if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) == 0 ) {
      for ( l_n = 0; l_n < i_n_blocking; l_n++) {
        /* determining base, idx and scale values */
        unsigned int l_b_reg = i_gp_reg_mapping->gp_reg_b;
        unsigned int l_b_idx = LIBXSMM_X86_GP_REG_UNDEF;
        unsigned int l_scale = 0;
        unsigned int l_disp = (l_k*i_micro_kernel_config->datatype_size_in2*l_k_pack_factor)+(l_n*i_xgemm_desc->ldb*i_micro_kernel_config->datatype_size_in2);

        if ( LIBXSMM_DATATYPE_F32  == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )       ||
             LIBXSMM_DATATYPE_F64  == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )       ||
             LIBXSMM_DATATYPE_F16  == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )       ||
             ( (LIBXSMM_DATATYPE_I16  == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) &&
               (io_generated_code->arch != LIBXSMM_X86_AVX512_VL256_SKX)                                &&
               (io_generated_code->arch != LIBXSMM_X86_AVX512_SKX)                                  )     ||
             ( (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) &&
               ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) > 0) )                                   ||
             ( (LIBXSMM_DATATYPE_I8  == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ))  &&
               (LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) > 0)                               &&
               (io_generated_code->arch != LIBXSMM_X86_AVX512_VL256_SKX)                                &&
               (io_generated_code->arch != LIBXSMM_X86_AVX512_SKX)                                      ) ) {
          unsigned int l_compute_instr = 0;
          if ( LIBXSMM_DATATYPE_F32  == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) ||
               LIBXSMM_DATATYPE_F64  == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) ||
               LIBXSMM_DATATYPE_F16  == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) ) {
            l_compute_instr = i_micro_kernel_config->vmul_instruction;
          } else if ( LIBXSMM_DATATYPE_BF16  == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) ) {
            l_compute_instr = LIBXSMM_X86_INSTR_VDPBF16PS;
          } else if ( LIBXSMM_DATATYPE_I16  == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) ) {
            l_compute_instr = LIBXSMM_X86_INSTR_VPDPWSSD;
          } else if (  LIBXSMM_DATATYPE_I8  == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) ) {
            l_compute_instr = LIBXSMM_X86_INSTR_VPDPBUSD;
          }

          libxsmm_x86_instruction_vec_compute_mem_2reg( io_generated_code,
                                                        l_compute_instr,
                                                        i_micro_kernel_config->vector_name,
                                                        l_b_reg,
                                                        l_b_idx,
                                                        l_scale,
                                                        l_disp,
                                                        1,
                                                        l_k%2 + l_vreg_ab_offset,
                                                        i_micro_kernel_config->vector_reg_count - (i_n_blocking*((l_k%l_n_accs)+1)) + l_n );
        } else if ( (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) &&
                    ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0) ) {
          /* broadcast pair of B matrix values into zmm2 */
          libxsmm_x86_instruction_vec_move( io_generated_code,
                                            io_generated_code->arch,
                                            LIBXSMM_X86_INSTR_VPBROADCASTW,
                                            l_b_reg,
                                            l_b_idx, l_scale,
                                            l_disp,
                                            i_micro_kernel_config->vector_name,
                                            2, 0, 1, 0 );

          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                LIBXSMM_X86_INSTR_VPANDD, i_micro_kernel_config->vector_name,
                2, 3, 2 );

          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                    LIBXSMM_X86_INSTR_VFMADD231PS,
                                                    i_micro_kernel_config->vector_name,
                                                    l_k%2,
                                                    2,
                                                    i_micro_kernel_config->vector_reg_count - (i_n_blocking*((l_k%l_n_accs)+1)) + l_n );
        } else if ( (LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) &&
                    (LIBXSMM_GEMM_GETENUM_B_UNSIGNED(i_xgemm_desc->datatype) > 0)                             &&
                    (io_generated_code->arch != LIBXSMM_X86_AVX512_VL256_SKX)                              &&
                    (io_generated_code->arch != LIBXSMM_X86_AVX512_SKX)                                       ) {
          libxsmm_x86_instruction_vec_move( io_generated_code,
                                            io_generated_code->arch,
                                            LIBXSMM_X86_INSTR_VPBROADCASTD,
                                            l_b_reg,
                                            l_b_idx, l_scale,
                                            l_disp,
                                            i_micro_kernel_config->vector_name,
                                            3, 0, 1, 0 );

          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                            LIBXSMM_X86_INSTR_VPDPBUSD,
                                            i_micro_kernel_config->vector_name,
                                            l_k%2,
                                            3,
                                            i_micro_kernel_config->vector_reg_count - (i_n_blocking*((l_k%l_n_accs)+1)) + l_n );
        } else if ( (LIBXSMM_DATATYPE_I16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) &&
                    ((io_generated_code->arch == LIBXSMM_X86_AVX512_VL256_SKX) ||
                     (io_generated_code->arch == LIBXSMM_X86_AVX512_SKX) )                                      ) {
          libxsmm_x86_instruction_vec_move( io_generated_code,
                                            io_generated_code->arch,
                                            LIBXSMM_X86_INSTR_VPBROADCASTD,
                                            l_b_reg,
                                            l_b_idx, l_scale,
                                            l_disp,
                                            i_micro_kernel_config->vector_name,
                                            3, 0, 1, 0 );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                            LIBXSMM_X86_INSTR_VPMADDWD,
                                            i_micro_kernel_config->vector_name,
                                            l_k%2,
                                            3,
                                            3 );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                            LIBXSMM_X86_INSTR_VPADDD,
                                            i_micro_kernel_config->vector_name,
                                            3,
                                            i_micro_kernel_config->vector_reg_count - (i_n_blocking*((l_k%l_n_accs)+1)) + l_n,
                                            i_micro_kernel_config->vector_reg_count - (i_n_blocking*((l_k%l_n_accs)+1)) + l_n );
        } else if ( (LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) &&
                    ((io_generated_code->arch == LIBXSMM_X86_AVX512_VL256_SKX) ||
                     (io_generated_code->arch == LIBXSMM_X86_AVX512_SKX) )                                      ) {
          /* let's broadcast B into zmm3 */
          libxsmm_x86_instruction_vec_move( io_generated_code,
                                            io_generated_code->arch,
                                            LIBXSMM_X86_INSTR_VPBROADCASTD,
                                            l_b_reg,
                                            l_b_idx, l_scale,
                                            l_disp,
                                            i_micro_kernel_config->vector_name,
                                              3, 0, 1, 0 );

          /* 8 bit mix-sign Mul */
          if ( LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) > 0  ) {
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                      LIBXSMM_X86_INSTR_VPMADDUBSW,
                                                      i_micro_kernel_config->vector_name,
                                                      3,
                                                      l_k%2,
                                                      3 );
          } else if ( LIBXSMM_GEMM_GETENUM_B_UNSIGNED(i_xgemm_desc->datatype) > 0 ) {
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                      LIBXSMM_X86_INSTR_VPMADDUBSW,
                                                      i_micro_kernel_config->vector_name,
                                                      l_k%2,
                                                      3,
                                                      3 );
          }

          /* 16 bit mul with 1 */
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                            LIBXSMM_X86_INSTR_VPMADDWD,
                                            i_micro_kernel_config->vector_name,
                                            2,
                                            3,
                                            3 );

          /* add to accumulator */
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                            LIBXSMM_X86_INSTR_VPADDD,
                                            i_micro_kernel_config->vector_name,
                                            3,
                                            i_micro_kernel_config->vector_reg_count - (i_n_blocking*((l_k%l_n_accs)+1)) + l_n,
                                            i_micro_kernel_config->vector_reg_count - (i_n_blocking*((l_k%l_n_accs)+1)) + l_n );
        } else {
          /* should not happen */
        }
      }
    } else {
      for ( l_n = 0; l_n < i_n_blocking; l_n++) {
        /* determining base, idx and scale values */
        unsigned int l_b_reg = i_gp_reg_mapping->gp_reg_b;
        unsigned int l_b_idx = LIBXSMM_X86_GP_REG_UNDEF;
        unsigned int l_scale = 0;
        unsigned int l_disp = (l_k*i_xgemm_desc->ldb*i_micro_kernel_config->datatype_size_in2*l_k_pack_factor) + (l_n*i_micro_kernel_config->datatype_size_in2);

        if ( LIBXSMM_DATATYPE_F32 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) || LIBXSMM_DATATYPE_F64 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) ||
             LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) ) {
          libxsmm_x86_instruction_vec_compute_mem_2reg( io_generated_code,
                                                        i_micro_kernel_config->vmul_instruction,
                                                        i_micro_kernel_config->vector_name,
                                                        l_b_reg,
                                                        l_b_idx,
                                                        l_scale,
                                                        l_disp,
                                                        1,
                                                        l_k%2 + l_vreg_ab_offset,
                                                        i_micro_kernel_config->vector_reg_count - (i_n_blocking*((l_k%l_n_accs)+1)) + l_n );
        } else {
          /* should not happen */
        }
      }
    }
  }

  if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) == 0 ) {
    /* advance pointers of B */
    libxsmm_x86_instruction_alu_imm( io_generated_code,
                                     i_micro_kernel_config->alu_add_instruction,
                                     i_gp_reg_mapping->gp_reg_b,
                                     (long long)i_k_blocking * i_micro_kernel_config->datatype_size_in2 );
  } else {
    /* advance B ptr by K rows */
    libxsmm_x86_instruction_alu_imm( io_generated_code,
                                     i_micro_kernel_config->alu_add_instruction,
                                     i_gp_reg_mapping->gp_reg_b,
                                     (long long)i_k_blocking * i_micro_kernel_config->datatype_size_in2 * i_xgemm_desc->ldb );
  }

  /* add additional accumulators, if needed */
  for ( l_k = 1; (l_acck == 0) && (l_k < l_n_accs); l_k++) {
    for ( l_n = 0; l_n < i_n_blocking; l_n++) {
      if ( (LIBXSMM_DATATYPE_F32  == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) ||
           (LIBXSMM_DATATYPE_F64  == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) ||
           (LIBXSMM_DATATYPE_F16  == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) ||
           (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) ) {
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                             i_micro_kernel_config->vadd_instruction,
                                             i_micro_kernel_config->vector_name,
                                             i_micro_kernel_config->vector_reg_count - (i_n_blocking*(l_k+1)) + l_n,
                                             i_micro_kernel_config->vector_reg_count - i_n_blocking + l_n,
                                             i_micro_kernel_config->vector_reg_count - i_n_blocking + l_n );
      } else if ( (LIBXSMM_DATATYPE_I16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) ||
                  (LIBXSMM_DATATYPE_I8  == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ))    ) {
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                             LIBXSMM_X86_INSTR_VPADDD,
                                             i_micro_kernel_config->vector_name,
                                             i_micro_kernel_config->vector_reg_count - (i_n_blocking*(l_k+1)) + l_n,
                                             i_micro_kernel_config->vector_reg_count - i_n_blocking + l_n,
                                             i_micro_kernel_config->vector_reg_count - i_n_blocking + l_n );
      } else {
        /* should not happen */
      }
    }
  }
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_fsdbcst_acc_sets( libxsmm_generated_code*            io_generated_code,
                                                                        const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                        const unsigned int                 i_n_blocking,
                                                                        const unsigned int                 i_reduce ) {
  const unsigned int l_n_accs = (i_n_blocking >= 12) ? 1 : ( (i_n_blocking >= 6) ? 2 : 4 );
  const unsigned int l_top = i_micro_kernel_config->vector_reg_count;
  unsigned int l_k, l_n;
  for ( l_k = 1; l_k < l_n_accs; l_k++) {
    for ( l_n = 0; l_n < i_n_blocking; l_n++) {
      const unsigned int l_set = l_top - (i_n_blocking*(l_k+1)) + l_n;
      if ( i_reduce == 0 ) {
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, i_micro_kernel_config->vxor_instruction,
                                                  i_micro_kernel_config->vector_name, l_set, l_set, l_set );
      } else {
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, i_micro_kernel_config->vadd_instruction,
                                                  i_micro_kernel_config->vector_name, l_set,
                                                  l_top - i_n_blocking + l_n, l_top - i_n_blocking + l_n );
      }
    }
  }
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_load_A_ace( libxsmm_generated_code*            io_generated_code,
                                                                                const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                const unsigned int                 i_m_blocking,
                                                                                const unsigned int                 i_m_start,
                                                                                const unsigned int                 i_m_end,
                                                                                const unsigned int                 i_a_start,
                                                                                const unsigned int                 i_tmp_start,
                                                                                const unsigned int                 i_use_m_masking )
{
  /* temp variable for a-offset to handle no-trans/trans A */
  int l_a_offset = 0;
  /* k packing factor for VNNI */
  /* @TODO: datatype size should be 0.5 */
  unsigned int l_k_pack_factor = (libxsmm_x86_is_mixed_fp8_gemm( i_xgemm_desc ) != 0) ? libxsmm_cpuid_dot_pack_factor( (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_A_PREC_RAW( i_xgemm_desc->datatype) ) : ((libxsmm_x86_is_Amx4_Bmx4_gemm( i_xgemm_desc ) != 0) ? 4 : libxsmm_cpuid_dot_pack_factor( (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype) ));

  /* load columns of A */
  if ( ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) > 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) == 0) ) {
    unsigned int l_m = 0;
    for ( l_m = i_m_start; l_m < LIBXSMM_MIN(i_m_end, i_m_blocking); l_m++ ) {
      long long l_a_off = (long long)i_micro_kernel_config->datatype_size_in * 16 * l_m * l_k_pack_factor;
      libxsmm_x86_instruction_vec_move( io_generated_code,
          i_micro_kernel_config->instruction_set,
          LIBXSMM_X86_INSTR_VMOVDQU64,
          i_gp_reg_mapping->gp_reg_a,
          LIBXSMM_X86_GP_REG_UNDEF, 0,
          l_a_off,
          'z',
          i_a_start + l_m, ( l_m == (i_m_blocking - 1) ) ? i_micro_kernel_config->use_masking_a_c : 0, 1, 0 );

      if ( i_micro_kernel_config->ace_a_prefetch_ctrl != 0 ) {
        unsigned int l_is_strd_brgemm = (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE);
        long long l_a_off_prefetch = l_a_off + (int)i_xgemm_desc->c1;
        if ( l_is_strd_brgemm != 0 ) {
          libxsmm_x86_instruction_prefetch(io_generated_code,
              LIBXSMM_X86_INSTR_PREFETCHT0,
              i_gp_reg_mapping->gp_reg_a,
              LIBXSMM_X86_GP_REG_UNDEF, 0,
              l_a_off_prefetch);
        }
      }

      if ( l_m == i_m_blocking - 1 ) {
        /* Adjust A address */
        libxsmm_x86_instruction_alu_imm( io_generated_code,
            i_micro_kernel_config->alu_add_instruction,
            i_gp_reg_mapping->gp_reg_a,
            (long long)i_xgemm_desc->lda * l_k_pack_factor * i_micro_kernel_config->datatype_size_in );
      }
    }
  } else if ( ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) == 0) ) {
    if ( libxsmm_x86_is_16bit_ace_gemm( io_generated_code->arch, i_xgemm_desc ) != 0 ) {
      if ( (LIBXSMM_MIN(i_m_end, i_m_blocking) - i_m_start) % 2 == 0 ) {
        unsigned int l_m = 0;
        unsigned int l_k = 0;

        for ( l_m = i_m_start; l_m < LIBXSMM_MIN(i_m_end, i_m_blocking); l_m+=2 ) {
          for ( l_k = 0; l_k < 2; l_k++ ) {
            long long l_a_off = (long long)i_micro_kernel_config->datatype_size_in * (16 * l_m + (long long)i_xgemm_desc->lda * l_k);
            libxsmm_x86_instruction_vec_move( io_generated_code,
                i_micro_kernel_config->instruction_set,
                LIBXSMM_X86_INSTR_VMOVDQU64,
                i_gp_reg_mapping->gp_reg_a,
                LIBXSMM_X86_GP_REG_UNDEF, 0,
                l_a_off,
                'z',
                ( (io_generated_code->arch < LIBXSMM_X86_AVX512_ACE2) && (libxsmm_generator_gemm_use_vnnild_unpck_A_bf16(io_generated_code, i_xgemm_desc) == 0) ) ? i_a_start + l_m + l_k : i_tmp_start + l_m + l_k, (( l_m == (i_m_blocking - 2) ) && i_micro_kernel_config->use_masking_a_c ) ? 3 : 0, 1, 0 );
          }
        }

        for ( l_m = i_m_start; l_m < LIBXSMM_MIN(i_m_end, i_m_blocking); l_m+=2 ) {
          if ( libxsmm_generator_gemm_use_vnnild_unpck_A_bf16(io_generated_code, i_xgemm_desc) == 0 ) {
            if ( io_generated_code->arch < LIBXSMM_X86_AVX512_ACE2 ) {
              unsigned int l_vnni_lo_reg = 30;
              unsigned int l_vnni_hi_reg = 31;
              libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VMOVDQU64_LD, i_micro_kernel_config->vector_name,
                                                        i_a_start + l_m, i_tmp_start );
              libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name,
                                                        i_a_start + l_m+1, l_vnni_lo_reg, i_a_start + l_m );
              libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name,
                                                        i_tmp_start, l_vnni_hi_reg, i_a_start + l_m+1 );
            } else {
              libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPINTERLEAVELW, i_micro_kernel_config->vector_name,
                                                        i_tmp_start + l_m + 1, i_tmp_start + l_m, i_a_start + l_m );
              libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPINTERLEAVEHW, i_micro_kernel_config->vector_name,
                                                        i_tmp_start + l_m + 1, i_tmp_start + l_m, i_a_start + l_m+1 );
            }
          } else {
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKLWD, i_micro_kernel_config->vector_name,
                                                      i_tmp_start + l_m + 1, i_tmp_start + l_m, i_a_start + l_m );
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKHWD, i_micro_kernel_config->vector_name,
                                                      i_tmp_start + l_m + 1, i_tmp_start + l_m, i_a_start + l_m+1 );
          }

          if ( i_micro_kernel_config->ace_a_prefetch_ctrl != 0 ) {
            for ( l_k = 0; l_k < 2; l_k++ ) {
              unsigned int l_is_strd_brgemm = (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE);
              long long l_a_off_prefetch = ((long long)i_micro_kernel_config->datatype_size_in * (16 * l_m + (long long)i_xgemm_desc->lda * l_k)) + (int)i_xgemm_desc->c1;
              if ( l_is_strd_brgemm != 0 ) {
                libxsmm_x86_instruction_prefetch(io_generated_code,
                    LIBXSMM_X86_INSTR_PREFETCHT0,
                    i_gp_reg_mapping->gp_reg_a,
                    LIBXSMM_X86_GP_REG_UNDEF, 0,
                    l_a_off_prefetch);
              }
            }
          }

          if ( l_m == i_m_blocking - 2 ) {
            /* Adjust A address */
            libxsmm_x86_instruction_alu_imm( io_generated_code,
                i_micro_kernel_config->alu_add_instruction,
                i_gp_reg_mapping->gp_reg_a,
                (long long)i_xgemm_desc->lda * l_k_pack_factor * i_micro_kernel_config->datatype_size_in );
          }
        }
      } else {
        unsigned int l_m = 0;
        unsigned int l_k = 0;
        for ( l_m = i_m_start; l_m < LIBXSMM_MIN(i_m_end, i_m_blocking); l_m++ ) {
          for ( l_k = 0; l_k < 2; l_k++ ) {
            long long l_a_off = (long long)i_micro_kernel_config->datatype_size_in * (16 * l_m + (long long)i_xgemm_desc->lda * l_k);
            libxsmm_x86_instruction_vec_move( io_generated_code,
                i_micro_kernel_config->instruction_set,
                LIBXSMM_X86_INSTR_VMOVDQU64,
                i_gp_reg_mapping->gp_reg_a,
                LIBXSMM_X86_GP_REG_UNDEF, 0,
                l_a_off,
                'y',
                (l_k == 0) ? i_a_start + l_m : i_tmp_start + l_m, (( l_m == (i_m_blocking - 1) ) && i_micro_kernel_config->use_masking_a_c ) ? 3 : 0, 1, 0 );
          }
        }
        for ( l_m = i_m_start; l_m < LIBXSMM_MIN(i_m_end, i_m_blocking); l_m++ ) {
          if ( io_generated_code->arch < LIBXSMM_X86_AVX512_ACE2 ) {
            unsigned int l_vnni_lo_reg = 30;
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name,
                                                      i_tmp_start + l_m, l_vnni_lo_reg, i_a_start + l_m );
          } else {
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPINTERLEAVELW, i_micro_kernel_config->vector_name,
                                                      i_tmp_start + l_m, i_a_start + l_m, i_a_start + l_m );
          }

          if ( i_micro_kernel_config->ace_a_prefetch_ctrl != 0 ) {
            for ( l_k = 0; l_k < 2; l_k++ ) {
              unsigned int l_is_strd_brgemm = (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE);
              long long l_a_off_prefetch = ((long long)i_micro_kernel_config->datatype_size_in * (16 * l_m + (long long)i_xgemm_desc->lda * l_k)) + (int)i_xgemm_desc->c1;
              if ( l_is_strd_brgemm != 0 ) {
                libxsmm_x86_instruction_prefetch(io_generated_code,
                    LIBXSMM_X86_INSTR_PREFETCHT0,
                    i_gp_reg_mapping->gp_reg_a,
                    LIBXSMM_X86_GP_REG_UNDEF, 0,
                    l_a_off_prefetch);
              }
            }
          }

          if ( l_m == i_m_blocking - 1 ) {
            /* Adjust A address */
            libxsmm_x86_instruction_alu_imm( io_generated_code,
                i_micro_kernel_config->alu_add_instruction,
                i_gp_reg_mapping->gp_reg_a,
                (long long)i_xgemm_desc->lda * l_k_pack_factor * i_micro_kernel_config->datatype_size_in );
          }
        }
      }
    } else {
      if ( ((LIBXSMM_MIN(i_m_end, i_m_blocking) - i_m_start) % 4 == 0) && (i_m_start == 0) ) {
        unsigned int l_k = 0;

        for ( l_k = 0; l_k < 4; l_k++ ) {
          long long l_a_off = (long long)i_micro_kernel_config->datatype_size_in * ((long long)i_xgemm_desc->lda * l_k);
          libxsmm_x86_instruction_vec_move( io_generated_code,
              i_micro_kernel_config->instruction_set,
              LIBXSMM_X86_INSTR_VMOVDQU64,
              i_gp_reg_mapping->gp_reg_a,
              LIBXSMM_X86_GP_REG_UNDEF, 0,
              l_a_off,
              'z',
              ( (io_generated_code->arch < LIBXSMM_X86_AVX512_ACE2) && (libxsmm_generator_gemm_use_vnnild_unpck_A_fp8(io_generated_code, i_xgemm_desc) == 0) ) ?
                  i_a_start + (l_k/2) + (l_k%2)*2 : i_a_start + l_k, i_micro_kernel_config->use_masking_a_c ? 3 : 0, 1, 0 );
        }


        if ( libxsmm_generator_gemm_use_vnnild_unpck_A_fp8(io_generated_code, i_xgemm_desc) == 0 ) {
          if ( io_generated_code->arch < LIBXSMM_X86_AVX512_ACE2 ) {
            unsigned int l_vnni_08lo_reg = 28;
            unsigned int l_vnni_08hi_reg = 29;
            unsigned int l_vnni_16lo_reg = 30;
            unsigned int l_vnni_16hi_reg = 31;

            libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VMOVDQU64_LD, i_micro_kernel_config->vector_name,
                                                      i_a_start + 0, i_tmp_start + 0 );
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2B, i_micro_kernel_config->vector_name,
                                                      i_a_start + 2, l_vnni_08lo_reg, i_a_start + 0 );
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2B, i_micro_kernel_config->vector_name,
                                                      i_tmp_start + 0, l_vnni_08hi_reg, i_a_start + 2 );
            libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VMOVDQU64_LD, i_micro_kernel_config->vector_name,
                                                      i_a_start + 1, i_tmp_start + 1 );
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2B, i_micro_kernel_config->vector_name,
                                                      i_a_start + 3, l_vnni_08lo_reg, i_a_start + 1 );
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2B, i_micro_kernel_config->vector_name,
                                                      i_tmp_start + 1, l_vnni_08hi_reg, i_a_start + 3 );

            libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VMOVDQU64_LD, i_micro_kernel_config->vector_name,
                                                      i_a_start + 0, i_tmp_start + 2 );
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name,
                                                      i_a_start + 1, l_vnni_16lo_reg, i_a_start + 0);
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name,
                                                    i_tmp_start + 2, l_vnni_16hi_reg, i_a_start + 1 );
            libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VMOVDQU64_LD, i_micro_kernel_config->vector_name,
                                                      i_a_start + 2, i_tmp_start + 3 );
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name,
                                                      i_a_start + 3, l_vnni_16lo_reg, i_a_start + 2);
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name,
                                                      i_tmp_start + 3, l_vnni_16hi_reg, i_a_start + 3 );
          } else {
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPINTERLEAVELB, i_micro_kernel_config->vector_name,
                                                      i_a_start + 1, i_a_start + 0, i_tmp_start + 0 );
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPINTERLEAVEHB, i_micro_kernel_config->vector_name,
                                                      i_a_start + 1, i_a_start + 0, i_tmp_start + 1 );
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPINTERLEAVELB, i_micro_kernel_config->vector_name,
                                                      i_a_start + 3, i_a_start + 2, i_tmp_start + 2 );
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPINTERLEAVEHB, i_micro_kernel_config->vector_name,
                                                      i_a_start + 3, i_a_start + 2, i_tmp_start + 3 );

            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPINTERLEAVELW, i_micro_kernel_config->vector_name,
                                                      i_tmp_start + 2, i_tmp_start + 0, i_a_start + 0 );
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPINTERLEAVEHW, i_micro_kernel_config->vector_name,
                                                      i_tmp_start + 2, i_tmp_start + 0, i_a_start + 1 );
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPINTERLEAVELW, i_micro_kernel_config->vector_name,
                                                      i_tmp_start + 3, i_tmp_start + 1, i_a_start + 2 );
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPINTERLEAVEHW, i_micro_kernel_config->vector_name,
                                                      i_tmp_start + 3, i_tmp_start + 1, i_a_start + 3 );
          }
        } else {
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKLBW, i_micro_kernel_config->vector_name,
                                                    i_a_start + 1, i_a_start + 0, i_tmp_start + 0 );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKHBW, i_micro_kernel_config->vector_name,
                                                    i_a_start + 1, i_a_start + 0, i_tmp_start + 1 );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKLBW, i_micro_kernel_config->vector_name,
                                                    i_a_start + 3, i_a_start + 2, i_tmp_start + 2 );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKHBW, i_micro_kernel_config->vector_name,
                                                    i_a_start + 3, i_a_start + 2, i_tmp_start + 3 );

          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKLWD, i_micro_kernel_config->vector_name,
                                                    i_tmp_start + 2, i_tmp_start + 0, i_a_start + 0 );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKHWD, i_micro_kernel_config->vector_name,
                                                    i_tmp_start + 2, i_tmp_start + 0, i_a_start + 1 );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKLWD, i_micro_kernel_config->vector_name,
                                                    i_tmp_start + 3, i_tmp_start + 1, i_a_start + 2 );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKHWD, i_micro_kernel_config->vector_name,
                                                    i_tmp_start + 3, i_tmp_start + 1, i_a_start + 3 );
        }

        if ( i_micro_kernel_config->ace_a_prefetch_ctrl != 0 ) {
          for ( l_k = 0; l_k < 4; l_k++ ) {
            unsigned int l_is_strd_brgemm = (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE);
            long long l_a_off_prefetch = ((long long)i_micro_kernel_config->datatype_size_in * ((long long)i_xgemm_desc->lda * l_k)) + (int)i_xgemm_desc->c1;
            if ( l_is_strd_brgemm != 0 ) {
              libxsmm_x86_instruction_prefetch(io_generated_code,
                  LIBXSMM_X86_INSTR_PREFETCHT0,
                  i_gp_reg_mapping->gp_reg_a,
                  LIBXSMM_X86_GP_REG_UNDEF, 0,
                  l_a_off_prefetch);
            }
          }
        }

        if ( i_m_start == i_m_blocking - 4 ) {
          /* Adjust A address */
          libxsmm_x86_instruction_alu_imm( io_generated_code,
              i_micro_kernel_config->alu_add_instruction,
              i_gp_reg_mapping->gp_reg_a,
              (long long)i_xgemm_desc->lda * l_k_pack_factor * i_micro_kernel_config->datatype_size_in );
        }
      } else if ( ((LIBXSMM_MIN(i_m_end, i_m_blocking) - i_m_start) % 2 == 0) && (i_m_start == 0) ) {
        unsigned int l_k = 0;
        unsigned int l_vnni_08lo_reg = 28;
        unsigned int l_vnni_16lo_reg = 30;
        unsigned int l_vnni_16hi_reg = 31;

        for ( l_k = 0; l_k < 4; l_k++ ) {
          long long l_a_off = (long long)i_micro_kernel_config->datatype_size_in * ((long long)i_xgemm_desc->lda * l_k);
          libxsmm_x86_instruction_vec_move( io_generated_code,
              i_micro_kernel_config->instruction_set,
              LIBXSMM_X86_INSTR_VMOVDQU64,
              i_gp_reg_mapping->gp_reg_a,
              LIBXSMM_X86_GP_REG_UNDEF, 0,
              l_a_off,
              'y',
              ( io_generated_code->arch < LIBXSMM_X86_AVX512_ACE2 ) ? i_a_start + (l_k/2) + (l_k%2)*2 : i_a_start + l_k, i_micro_kernel_config->use_masking_a_c ? 3 : 0, 1, 0 );
        }

        if ( io_generated_code->arch < LIBXSMM_X86_AVX512_ACE2 ) {
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2B, i_micro_kernel_config->vector_name,
                                                    i_a_start + 2, l_vnni_08lo_reg, i_a_start );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2B, i_micro_kernel_config->vector_name,
                                                    i_a_start + 3, l_vnni_08lo_reg, i_a_start + 1 );

          libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VMOVDQU64_LD, i_micro_kernel_config->vector_name,
                                                    i_a_start + 0, i_tmp_start + 0 );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name,
                                                    i_a_start + 1, l_vnni_16lo_reg, i_a_start + 0);
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name,
                                                    i_tmp_start + 0, l_vnni_16hi_reg, i_a_start + 1 );
        } else {
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPINTERLEAVELB, i_micro_kernel_config->vector_name,
                                                    i_a_start + 1, i_a_start + 0, i_tmp_start + 2 );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPINTERLEAVELB, i_micro_kernel_config->vector_name,
                                                    i_a_start + 3, i_a_start + 2, i_tmp_start + 3 );

          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPINTERLEAVELW, i_micro_kernel_config->vector_name,
                                                    i_tmp_start + 3, i_tmp_start + 2, i_a_start + 0 );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPINTERLEAVEHW, i_micro_kernel_config->vector_name,
                                                    i_tmp_start + 3, i_tmp_start + 2, i_a_start + 1 );
        }

        if ( i_micro_kernel_config->ace_a_prefetch_ctrl != 0 ) {
          for ( l_k = 0; l_k < 4; l_k++ ) {
            unsigned int l_is_strd_brgemm = (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE);
            long long l_a_off_prefetch = ((long long)i_micro_kernel_config->datatype_size_in * ((long long)i_xgemm_desc->lda * l_k)) + (int)i_xgemm_desc->c1;
            if ( l_is_strd_brgemm != 0 ) {
              libxsmm_x86_instruction_prefetch(io_generated_code,
                  LIBXSMM_X86_INSTR_PREFETCHT0,
                  i_gp_reg_mapping->gp_reg_a,
                  LIBXSMM_X86_GP_REG_UNDEF, 0,
                  l_a_off_prefetch);
            }
          }
        }

        if ( i_m_start == i_m_blocking - 2 ) {
          /* Adjust A address */
          libxsmm_x86_instruction_alu_imm( io_generated_code,
              i_micro_kernel_config->alu_add_instruction,
              i_gp_reg_mapping->gp_reg_a,
              (long long)i_xgemm_desc->lda * l_k_pack_factor * i_micro_kernel_config->datatype_size_in );
        }
      } else {
        unsigned int l_m = 0;
        unsigned int l_k = 0;
        for ( l_m = i_m_start; l_m < LIBXSMM_MIN(i_m_end, i_m_blocking); l_m++ ) {
          unsigned int l_vnni_08lo_reg = 28;
          unsigned int l_vnni_16lo_reg = 30;

          for ( l_k = 0; l_k < 4; l_k++ ) {
            long long l_a_off = (long long)i_micro_kernel_config->datatype_size_in * (16 * l_m + (long long)i_xgemm_desc->lda * l_k);
            libxsmm_x86_instruction_vec_move( io_generated_code,
                i_micro_kernel_config->instruction_set,
                LIBXSMM_X86_INSTR_VMOVDQU64,
                i_gp_reg_mapping->gp_reg_a,
                LIBXSMM_X86_GP_REG_UNDEF, 0,
                l_a_off,
                'x',
                (l_k == 0) ? i_a_start + l_m : i_tmp_start + l_k, (( l_m == (i_m_blocking - 1) ) && i_micro_kernel_config->use_masking_a_c ) ? 3 : 0, 1, 0 );
          }

          if ( io_generated_code->arch < LIBXSMM_X86_AVX512_ACE2 ) {
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2B, i_micro_kernel_config->vector_name,
                                                      i_tmp_start + 1, l_vnni_08lo_reg, i_a_start + l_m );
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2B, i_micro_kernel_config->vector_name,
                                                      i_tmp_start + 3, l_vnni_08lo_reg, i_tmp_start + 2 );
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name,
                                                      i_tmp_start + 2, l_vnni_16lo_reg, i_a_start + l_m );
          } else {
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPINTERLEAVELB, i_micro_kernel_config->vector_name,
                                                      i_tmp_start + 1, i_a_start + l_m, i_a_start + l_m );
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPINTERLEAVELB, i_micro_kernel_config->vector_name,
                                                      i_tmp_start + 3, i_tmp_start + 2, i_tmp_start + 2 );
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPINTERLEAVELW, i_micro_kernel_config->vector_name,
                                                      i_tmp_start + 2, i_a_start + l_m, i_a_start + l_m );
          }

          if ( i_micro_kernel_config->ace_a_prefetch_ctrl != 0 ) {
            for ( l_k = 0; l_k < 4; l_k++ ) {
              unsigned int l_is_strd_brgemm = (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE);
              long long l_a_off_prefetch = ((long long)i_micro_kernel_config->datatype_size_in * (16 * l_m + (long long)i_xgemm_desc->lda * l_k)) + (int)i_xgemm_desc->c1;
              if ( l_is_strd_brgemm != 0 ) {
                libxsmm_x86_instruction_prefetch(io_generated_code,
                    LIBXSMM_X86_INSTR_PREFETCHT0,
                    i_gp_reg_mapping->gp_reg_a,
                    LIBXSMM_X86_GP_REG_UNDEF, 0,
                    l_a_off_prefetch);
              }
            }
          }

          if ( l_m == i_m_blocking - 1 ) {
            /* Adjust A address */
            libxsmm_x86_instruction_alu_imm( io_generated_code,
                i_micro_kernel_config->alu_add_instruction,
                i_gp_reg_mapping->gp_reg_a,
                (long long)i_xgemm_desc->lda * l_k_pack_factor * i_micro_kernel_config->datatype_size_in );
          }
        }
      }
    }
  } else if ( ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) != 0) ) {
    unsigned int l_m = 0;
    for ( l_m = i_m_start; l_m < LIBXSMM_MIN(i_m_end, i_m_blocking); l_m++ ) {
      {
        /* load 4 registers with four quarter rows */
        unsigned int l_m_i = 0, l_m_o = 0, l_m_flat = 0;
        unsigned int l_mask_regs[4] = { 0 };
        l_mask_regs[0] = 4;    l_mask_regs[1] = 5;
        l_mask_regs[2] = 6;    l_mask_regs[3] = 7;
        for ( l_m_i = 0; l_m_i < 4; l_m_i++ ) {
          for ( l_m_o = 0; l_m_o < 4; l_m_o++ ) {
            l_m_flat = l_m_o + l_m_i * 4;
            l_a_offset = l_m_flat * i_xgemm_desc->lda * i_micro_kernel_config->datatype_size_in;
            if ( ( l_m < (i_m_blocking - 1)) || (i_use_m_masking == 0) || ( ( l_m == (i_m_blocking - 1)) && (l_m_flat < i_use_m_masking) ) ) {
              if ( l_m_i == 0 ) {
                libxsmm_x86_instruction_vec_move( io_generated_code,
                    i_micro_kernel_config->instruction_set,
                    LIBXSMM_X86_INSTR_VMOVDQU64,
                    i_gp_reg_mapping->gp_reg_a,
                    LIBXSMM_X86_GP_REG_UNDEF, 0,
                    l_a_offset, 'x', i_a_start + 4*l_m + l_m_o, 0, 1, 0 );
              } else {
                libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
                                                  LIBXSMM_X86_INSTR_VBROADCASTI32X4,
                                                  i_gp_reg_mapping->gp_reg_a, LIBXSMM_X86_GP_REG_UNDEF, 0,
                                                  l_a_offset, 'z',
                                                  i_a_start + 4*l_m + l_m_o, l_mask_regs[l_m_i], (l_m_i == 0) ? 1 : 0, 0 );
              }
            } else if ( l_m_flat < 4 ) {
              libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPXORD, i_micro_kernel_config->vector_name,
                                                        i_a_start + 4*l_m + l_m_o, i_a_start + 4*l_m + l_m_o, i_a_start + 4*l_m + l_m_o );
            }
          }
        }
      }

      /* transpose four 4x4 blocks */
      libxsmm_generator_transform_four_4x4_32bit_norm_to_normt_avx512( io_generated_code, i_micro_kernel_config->vector_name, i_a_start + 4*l_m, 24 );

      if ( i_micro_kernel_config->ace_a_prefetch_ctrl != 0 ) {
        unsigned int l_is_strd_brgemm = (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE);
        unsigned int l_m_i = 0, l_m_o = 0, l_m_flat = 0;
        unsigned int l_m_i_start = (i_micro_kernel_config->ace_a_prefetch_ctrl == 1) ? 0 : 2;
        unsigned int l_m_i_end   = (i_micro_kernel_config->ace_a_prefetch_ctrl == 1) ? 2 : 4;
        for ( l_m_i = l_m_i_start; l_m_i < l_m_i_end; l_m_i++ ) {
          for ( l_m_o = 0; l_m_o < 4; l_m_o++ ) {
            l_m_flat = l_m_o + l_m_i * 4;
            if ( l_is_strd_brgemm != 0 ) {
              int l_prefetch_offset = (i_micro_kernel_config->ace_a_prefetch_ctrl == 1) ? 0 : 32;
              l_a_offset = ((l_m_flat * i_xgemm_desc->lda * i_micro_kernel_config->datatype_size_in) - l_prefetch_offset) + (int)i_xgemm_desc->c1;
              libxsmm_x86_instruction_prefetch(io_generated_code,
                  LIBXSMM_X86_INSTR_PREFETCHT0,
                  i_gp_reg_mapping->gp_reg_a,
                  LIBXSMM_X86_GP_REG_UNDEF, 0,
                  l_a_offset);
            }
          }
        }
      }

      if ( l_m == i_m_blocking - 1 ) {
        libxsmm_x86_instruction_alu_imm( io_generated_code,
                i_micro_kernel_config->alu_add_instruction,
                i_gp_reg_mapping->gp_reg_a,
                ((long long)l_k_pack_factor * 4 * i_micro_kernel_config->datatype_size_in) - ((long long)(i_m_blocking-1) * 16 * i_xgemm_desc->lda * i_micro_kernel_config->datatype_size_in) );
      } else {
        libxsmm_x86_instruction_alu_imm( io_generated_code,
                i_micro_kernel_config->alu_add_instruction,
                i_gp_reg_mapping->gp_reg_a,
                (long long)i_xgemm_desc->lda * 16 * i_micro_kernel_config->datatype_size_in );
      }
    }
  } else {
    /* should happen */
  }
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_load_B_ace( libxsmm_generated_code*            io_generated_code,
                                                                                const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                const unsigned int                 i_n_blocking,
                                                                                const unsigned int                 i_n_start,
                                                                                const unsigned int                 i_n_end,
                                                                                const unsigned int                 i_b_start,
                                                                                const unsigned int                 i_tmp_start,
                                                                                const unsigned int                 i_use_n_masking )
{
  /* temp variable for b-offset to handle no-trans/trans B */
  int l_b_offset = 0;
  /* @TODO: datatype size should be 0.5 */
  unsigned int l_k_pack_factor = (libxsmm_x86_is_mixed_fp8_gemm( i_xgemm_desc ) != 0) ? libxsmm_cpuid_dot_pack_factor( (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_A_PREC_RAW( i_xgemm_desc->datatype) ) : ((libxsmm_x86_is_Amx4_Bmx4_gemm( i_xgemm_desc ) != 0) ? 4 : libxsmm_cpuid_dot_pack_factor( (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype) ));

  /* load column vectors of B upfront */
  if ( ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_B) > 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0) ) {
    unsigned int l_n = 0;
    for ( l_n = i_n_start; l_n < LIBXSMM_MIN(i_n_blocking, i_n_end); l_n++ ) {
      l_b_offset = l_n * 16 * l_k_pack_factor * i_micro_kernel_config->datatype_size_in2;

      libxsmm_x86_instruction_vec_move( io_generated_code,
          i_micro_kernel_config->instruction_set,
          LIBXSMM_X86_INSTR_VMOVDQU64,
          i_gp_reg_mapping->gp_reg_b,
          LIBXSMM_X86_GP_REG_UNDEF, 0,
          l_b_offset,
          'z',
          i_b_start + l_n, ( (l_n == i_n_blocking - 1) && ( i_use_n_masking != 0 ) ) ? 7 : 0, 1, 0 );

      if ( i_micro_kernel_config->ace_b_prefetch_ctrl != 0 ) {
        unsigned int l_is_strd_brgemm = (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE);
        long long l_b_off_prefetch = l_b_offset + (int)i_xgemm_desc->c2;
        if ( l_is_strd_brgemm != 0 ) {
          libxsmm_x86_instruction_prefetch(io_generated_code,
              LIBXSMM_X86_INSTR_PREFETCHT0,
              i_gp_reg_mapping->gp_reg_b,
              LIBXSMM_X86_GP_REG_UNDEF, 0,
              l_b_off_prefetch);
        }
      }

      if ( l_n == i_n_blocking - 1 ) {
        l_b_offset = i_xgemm_desc->ldb * l_k_pack_factor * i_micro_kernel_config->datatype_size_in2;

        libxsmm_x86_instruction_alu_imm( io_generated_code,
            i_micro_kernel_config->alu_add_instruction,
            i_gp_reg_mapping->gp_reg_b,
            l_b_offset );
      }
    }
  } else if ( ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_B) == 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) == 0) ) {
    unsigned int l_n = 0;
    for ( l_n = i_n_start; l_n < LIBXSMM_MIN(i_n_blocking, i_n_end); l_n++ ) {
      {
        unsigned int l_n_i = 0, l_n_o = 0, l_n_flat = 0;
        unsigned int l_mask_regs[4] = { 0 };
        l_mask_regs[0] = 4;    l_mask_regs[1] = 5;
        l_mask_regs[2] = 6;    l_mask_regs[3] = 7;
        for ( l_n_i = 0; l_n_i < 4; l_n_i++ ) {
          for ( l_n_o = 0; l_n_o < 4; l_n_o++ ) {
            l_n_flat = l_n_o + l_n_i * 4;
            l_b_offset = l_n_flat * i_xgemm_desc->ldb * i_micro_kernel_config->datatype_size_in2;
            if ( ( l_n < (i_n_blocking - 1)) || (i_use_n_masking == 0) || ( ( l_n == (i_n_blocking - 1)) && (l_n_flat < i_use_n_masking) ) ) {
              if ( l_n_i == 0 ) {
                libxsmm_x86_instruction_vec_move( io_generated_code,
                    i_micro_kernel_config->instruction_set,
                    LIBXSMM_X86_INSTR_VMOVDQU64,
                    i_gp_reg_mapping->gp_reg_b,
                    LIBXSMM_X86_GP_REG_UNDEF, 0,
                    l_b_offset,
                    'x', i_b_start + 4*l_n + l_n_o, 0, 1, 0 );
              } else {
                libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
                                                  LIBXSMM_X86_INSTR_VBROADCASTI32X4,
                                                  i_gp_reg_mapping->gp_reg_b, LIBXSMM_X86_GP_REG_UNDEF, 0,
                                                  l_b_offset, 'z',
                                                  i_b_start + 4*l_n + l_n_o, l_mask_regs[l_n_i], (l_n_i == 0) ? 1 : 0, 0 );
              }
            } else if ( l_n_flat < 4 ) {
              libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPXORD, i_micro_kernel_config->vector_name,
                                                        i_b_start + 4*l_n + l_n_o, i_b_start + 4*l_n + l_n_o, i_b_start + 4*l_n + l_n_o );
            }
          }
        }
      }

      /* transpose four 4x4 blocks */
      libxsmm_generator_transform_four_4x4_32bit_norm_to_normt_avx512( io_generated_code, i_micro_kernel_config->vector_name, 16 + 4*l_n, 24 );

      if ( i_micro_kernel_config->ace_b_prefetch_ctrl != 0 ) {
        unsigned int l_is_strd_brgemm = (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE);
        unsigned int l_n_i = 0, l_n_o = 0, l_n_flat = 0;
        unsigned int l_n_i_start = (i_micro_kernel_config->ace_b_prefetch_ctrl == 1) ? 0 : 2;
        unsigned int l_n_i_end   = (i_micro_kernel_config->ace_b_prefetch_ctrl == 1) ? 2 : 4;
        for ( l_n_i = l_n_i_start; l_n_i < l_n_i_end; l_n_i++ ) {
          for ( l_n_o = 0; l_n_o < 4; l_n_o++ ) {
            l_n_flat = l_n_o + l_n_i * 4;
            if ( l_is_strd_brgemm != 0 ) {
              int l_prefetch_offset = (i_micro_kernel_config->ace_b_prefetch_ctrl == 1) ? 16 : 48;
              l_b_offset = ((l_n_flat * i_xgemm_desc->ldb * i_micro_kernel_config->datatype_size_in2) - l_prefetch_offset) + (int)i_xgemm_desc->c2;
              libxsmm_x86_instruction_prefetch(io_generated_code,
                  LIBXSMM_X86_INSTR_PREFETCHT0,
                  i_gp_reg_mapping->gp_reg_b,
                  LIBXSMM_X86_GP_REG_UNDEF, 0,
                  l_b_offset);
            }
          }
        }
      }

      if ( l_n == i_n_blocking - 1 ) {
        l_b_offset = (l_k_pack_factor * 4 * i_micro_kernel_config->datatype_size_in2) - (16 * (i_n_blocking-1) * i_xgemm_desc->ldb * i_micro_kernel_config->datatype_size_in2);
        libxsmm_x86_instruction_alu_imm( io_generated_code,
            i_micro_kernel_config->alu_add_instruction,
            i_gp_reg_mapping->gp_reg_b,
            l_b_offset );
      } else {
        l_b_offset = i_xgemm_desc->ldb * 16 * i_micro_kernel_config->datatype_size_in2;
        libxsmm_x86_instruction_alu_imm( io_generated_code,
            i_micro_kernel_config->alu_add_instruction,
            i_gp_reg_mapping->gp_reg_b,
            l_b_offset );
      }
    }
  } else if ( ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_B) == 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) != 0)  ) {
    if ( libxsmm_x86_is_16bit_ace_gemm( io_generated_code->arch, i_xgemm_desc ) != 0 ) {
      if ( (LIBXSMM_MIN(i_n_end, i_n_blocking) - i_n_start) % 2 == 0 ) {
        unsigned int l_n = 0;
        unsigned int l_k = 0;

        for ( l_n = i_n_start; l_n < LIBXSMM_MIN(i_n_end, i_n_blocking); l_n+=2 ) {
          for ( l_k = 0; l_k < 2; l_k++ ) {
            long long l_b_off = (long long)i_micro_kernel_config->datatype_size_in2 * (16 * l_n + (long long)i_xgemm_desc->ldb * l_k);
            libxsmm_x86_instruction_vec_move( io_generated_code,
                i_micro_kernel_config->instruction_set,
                LIBXSMM_X86_INSTR_VMOVDQU64,
                i_gp_reg_mapping->gp_reg_b,
                LIBXSMM_X86_GP_REG_UNDEF, 0,
                l_b_off,
                'z',
                ( (io_generated_code->arch < LIBXSMM_X86_AVX512_ACE2) && (libxsmm_generator_gemm_use_vnnild_unpck_B_bf16(io_generated_code, i_xgemm_desc) == 0) ) ? i_b_start + l_n + l_k : i_tmp_start + l_n + l_k, (( l_n == (i_n_blocking - 2) ) && i_use_n_masking ) ? 2 : 0, 1, 0 );
          }
        }

        for ( l_n = i_n_start; l_n < LIBXSMM_MIN(i_n_end, i_n_blocking); l_n+=2 ) {
          if ( libxsmm_generator_gemm_use_vnnild_unpck_B_bf16(io_generated_code, i_xgemm_desc) == 0 ) {
            if ( io_generated_code->arch < LIBXSMM_X86_AVX512_ACE2 ) {
              unsigned int l_vnni_lo_reg = 30;
              unsigned int l_vnni_hi_reg = 31;
              libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VMOVDQU64_LD, i_micro_kernel_config->vector_name,
                                                        i_b_start + l_n, i_tmp_start );
              libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name,
                                                        i_b_start + l_n+1, l_vnni_lo_reg, i_b_start + l_n );
              libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name,
                                                        i_tmp_start, l_vnni_hi_reg, i_b_start + l_n+1 );
            } else {
              libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPINTERLEAVELW, i_micro_kernel_config->vector_name,
                                                        i_tmp_start + l_n + 1, i_tmp_start + l_n, i_b_start + l_n );
              libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPINTERLEAVEHW, i_micro_kernel_config->vector_name,
                                                        i_tmp_start + l_n + 1, i_tmp_start + l_n, i_b_start + l_n+1 );
            }
          } else {
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKLWD, i_micro_kernel_config->vector_name,
                                                      i_tmp_start + l_n + 1, i_tmp_start + l_n, i_b_start + l_n );
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKHWD, i_micro_kernel_config->vector_name,
                                                      i_tmp_start + l_n + 1, i_tmp_start + l_n, i_b_start + l_n+1 );
          }

          if ( i_micro_kernel_config->ace_b_prefetch_ctrl != 0 ) {
            for ( l_k = 0; l_k < 2; l_k++ ) {
              unsigned int l_is_strd_brgemm = (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE);
              long long l_b_off_prefetch = ((long long)i_micro_kernel_config->datatype_size_in2 * (16 * l_n + (long long)i_xgemm_desc->ldb * l_k)) + (int)i_xgemm_desc->c2;
              if ( l_is_strd_brgemm != 0 ) {
                libxsmm_x86_instruction_prefetch(io_generated_code,
                    LIBXSMM_X86_INSTR_PREFETCHT0,
                    i_gp_reg_mapping->gp_reg_b,
                    LIBXSMM_X86_GP_REG_UNDEF, 0,
                    l_b_off_prefetch);
              }
            }
          }

          if ( l_n == i_n_blocking - 2 ) {
            /* Adjust B address */
            libxsmm_x86_instruction_alu_imm( io_generated_code,
                i_micro_kernel_config->alu_add_instruction,
                i_gp_reg_mapping->gp_reg_b,
                (long long)i_xgemm_desc->ldb * l_k_pack_factor * i_micro_kernel_config->datatype_size_in2);
          }
        }
      } else {
        unsigned int l_n = 0;
        unsigned int l_k = 0;
        for ( l_n = i_n_start; l_n < LIBXSMM_MIN(i_n_end, i_n_blocking); l_n++ ) {
          for ( l_k = 0; l_k < 2; l_k++ ) {
            long long l_b_off = (long long)i_micro_kernel_config->datatype_size_in2 * (16 * l_n + (long long)i_xgemm_desc->ldb * l_k);
            libxsmm_x86_instruction_vec_move( io_generated_code,
                i_micro_kernel_config->instruction_set,
                LIBXSMM_X86_INSTR_VMOVDQU64,
                i_gp_reg_mapping->gp_reg_b,
                LIBXSMM_X86_GP_REG_UNDEF, 0,
                l_b_off,
                'y',
                (l_k == 0) ? i_b_start + l_n : i_tmp_start + l_n, (( l_n == (i_n_blocking - 1) ) && i_use_n_masking ) ? 2 : 0, 1, 0 );
          }
        }
        for ( l_n = i_n_start; l_n < LIBXSMM_MIN(i_n_end, i_n_blocking); l_n++ ) {
          if ( io_generated_code->arch < LIBXSMM_X86_AVX512_ACE2 ) {
            unsigned int l_vnni_lo_reg = 30;
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name,
                                                      i_tmp_start + l_n, l_vnni_lo_reg, i_b_start + l_n );
          } else {
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPINTERLEAVELW, i_micro_kernel_config->vector_name,
                                                      i_tmp_start + l_n, i_b_start + l_n, i_b_start + l_n );
          }

          if ( i_micro_kernel_config->ace_b_prefetch_ctrl != 0 ) {
            for ( l_k = 0; l_k < 2; l_k++ ) {
              unsigned int l_is_strd_brgemm = (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE);
              long long l_b_off_prefetch = ((long long)i_micro_kernel_config->datatype_size_in2 * (16 * l_n + (long long)i_xgemm_desc->ldb * l_k)) + (int)i_xgemm_desc->c2;
              if ( l_is_strd_brgemm != 0 ) {
                libxsmm_x86_instruction_prefetch(io_generated_code,
                    LIBXSMM_X86_INSTR_PREFETCHT0,
                    i_gp_reg_mapping->gp_reg_b,
                    LIBXSMM_X86_GP_REG_UNDEF, 0,
                    l_b_off_prefetch);
              }
            }
          }

          if ( l_n == i_n_blocking - 1 ) {
            /* Adjust B address */
            libxsmm_x86_instruction_alu_imm( io_generated_code,
                i_micro_kernel_config->alu_add_instruction,
                i_gp_reg_mapping->gp_reg_b,
                (long long)i_xgemm_desc->ldb * l_k_pack_factor * i_micro_kernel_config->datatype_size_in2 );
          }
        }
      }
    } else {
      if ( ((LIBXSMM_MIN(i_n_end, i_n_blocking) - i_n_start) % 4 == 0) && (i_n_start == 0) ) {
        unsigned int l_k = 0;

        for ( l_k = 0; l_k < 4; l_k++ ) {
          long long l_a_off = (long long)i_micro_kernel_config->datatype_size_in2 * ((long long)i_xgemm_desc->ldb * l_k);
          libxsmm_x86_instruction_vec_move( io_generated_code,
              i_micro_kernel_config->instruction_set,
              LIBXSMM_X86_INSTR_VMOVDQU64,
              i_gp_reg_mapping->gp_reg_b,
              LIBXSMM_X86_GP_REG_UNDEF, 0,
              l_a_off,
              'z',
              ( (io_generated_code->arch < LIBXSMM_X86_AVX512_ACE2) && (libxsmm_generator_gemm_use_vnnild_unpck_B_fp8(io_generated_code, i_xgemm_desc) == 0) ) ?
                  i_b_start + (l_k/2) + (l_k%2)*2 : i_b_start + l_k, (i_use_n_masking != 0) ? 2 : 0, 1, 0 );
        }

        if ( libxsmm_generator_gemm_use_vnnild_unpck_B_fp8(io_generated_code, i_xgemm_desc) == 0 ) {
          if ( io_generated_code->arch < LIBXSMM_X86_AVX512_ACE2 ) {
            unsigned int l_vnni_08lo_reg = 28;
            unsigned int l_vnni_08hi_reg = 29;
            unsigned int l_vnni_16lo_reg = 30;
            unsigned int l_vnni_16hi_reg = 31;

            libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VMOVDQU64_LD, i_micro_kernel_config->vector_name,
                                                      i_b_start + 0, i_tmp_start + 0 );
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2B, i_micro_kernel_config->vector_name,
                                                      i_b_start + 2, l_vnni_08lo_reg, i_b_start + 0 );
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2B, i_micro_kernel_config->vector_name,
                                                      i_tmp_start + 0, l_vnni_08hi_reg, i_b_start + 2 );
            libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VMOVDQU64_LD, i_micro_kernel_config->vector_name,
                                                      i_b_start + 1, i_tmp_start + 1 );
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2B, i_micro_kernel_config->vector_name,
                                                      i_b_start + 3, l_vnni_08lo_reg, i_b_start + 1 );
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2B, i_micro_kernel_config->vector_name,
                                                      i_tmp_start + 1, l_vnni_08hi_reg, i_b_start + 3 );

            libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VMOVDQU64_LD, i_micro_kernel_config->vector_name,
                                                      i_b_start + 0, i_tmp_start + 2 );
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name,
                                                      i_b_start + 1, l_vnni_16lo_reg, i_b_start + 0);
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name,
                                                      i_tmp_start + 2, l_vnni_16hi_reg, i_b_start + 1 );
            libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VMOVDQU64_LD, i_micro_kernel_config->vector_name,
                                                      i_b_start + 2, i_tmp_start + 3 );
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name,
                                                      i_b_start + 3, l_vnni_16lo_reg, i_b_start + 2);
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name,
                                                      i_tmp_start + 3, l_vnni_16hi_reg, i_b_start + 3 );
          } else {
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPINTERLEAVELB, i_micro_kernel_config->vector_name,
                                                      i_b_start + 1, i_b_start + 0, i_tmp_start + 0 );
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPINTERLEAVEHB, i_micro_kernel_config->vector_name,
                                                      i_b_start + 1, i_b_start + 0, i_tmp_start + 1 );
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPINTERLEAVELB, i_micro_kernel_config->vector_name,
                                                      i_b_start + 3, i_b_start + 2, i_tmp_start + 2 );
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPINTERLEAVEHB, i_micro_kernel_config->vector_name,
                                                      i_b_start + 3, i_b_start + 2, i_tmp_start + 3 );

            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPINTERLEAVELW, i_micro_kernel_config->vector_name,
                                                      i_tmp_start + 2, i_tmp_start + 0, i_b_start + 0 );
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPINTERLEAVEHW, i_micro_kernel_config->vector_name,
                                                      i_tmp_start + 2, i_tmp_start + 0, i_b_start + 1 );
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPINTERLEAVELW, i_micro_kernel_config->vector_name,
                                                      i_tmp_start + 3, i_tmp_start + 1, i_b_start + 2 );
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPINTERLEAVEHW, i_micro_kernel_config->vector_name,
                                                      i_tmp_start + 3, i_tmp_start + 1, i_b_start + 3 );
          }
        } else {
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKLBW, i_micro_kernel_config->vector_name,
                                                    i_b_start + 1, i_b_start + 0, i_tmp_start + 0 );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKHBW, i_micro_kernel_config->vector_name,
                                                    i_b_start + 1, i_b_start + 0, i_tmp_start + 1 );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKLBW, i_micro_kernel_config->vector_name,
                                                    i_b_start + 3, i_b_start + 2, i_tmp_start + 2 );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKHBW, i_micro_kernel_config->vector_name,
                                                    i_b_start + 3, i_b_start + 2, i_tmp_start + 3 );

          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKLWD, i_micro_kernel_config->vector_name,
                                                    i_tmp_start + 2, i_tmp_start + 0, i_b_start + 0 );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKHWD, i_micro_kernel_config->vector_name,
                                                    i_tmp_start + 2, i_tmp_start + 0, i_b_start + 1 );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKLWD, i_micro_kernel_config->vector_name,
                                                    i_tmp_start + 3, i_tmp_start + 1, i_b_start + 2 );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKHWD, i_micro_kernel_config->vector_name,
                                                    i_tmp_start + 3, i_tmp_start + 1, i_b_start + 3 );
        }

        if ( i_micro_kernel_config->ace_b_prefetch_ctrl != 0 ) {
          for ( l_k = 0; l_k < 4; l_k++ ) {
            unsigned int l_is_strd_brgemm = (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE);
            long long l_b_off_prefetch = ((long long)i_micro_kernel_config->datatype_size_in2 * ((long long)i_xgemm_desc->ldb * l_k)) + (int)i_xgemm_desc->c2;
            if ( l_is_strd_brgemm != 0 ) {
              libxsmm_x86_instruction_prefetch(io_generated_code,
                  LIBXSMM_X86_INSTR_PREFETCHT0,
                  i_gp_reg_mapping->gp_reg_b,
                  LIBXSMM_X86_GP_REG_UNDEF, 0,
                  l_b_off_prefetch);
            }
          }
        }

        if ( i_n_start == i_n_blocking - 4 ) {
          /* Adjust A address */
          libxsmm_x86_instruction_alu_imm( io_generated_code,
              i_micro_kernel_config->alu_add_instruction,
              i_gp_reg_mapping->gp_reg_b,
              (long long)i_xgemm_desc->ldb * l_k_pack_factor * i_micro_kernel_config->datatype_size_in2 );
        }
      } else if ( ((LIBXSMM_MIN(i_n_end, i_n_blocking) - i_n_start) % 2 == 0) && (i_n_start == 0) ) {
        unsigned int l_k = 0;
        unsigned int l_vnni_08lo_reg = 28;
        unsigned int l_vnni_16lo_reg = 30;
        unsigned int l_vnni_16hi_reg = 31;

        for ( l_k = 0; l_k < 4; l_k++ ) {
          long long l_b_off = (long long)i_micro_kernel_config->datatype_size_in2 * ((long long)i_xgemm_desc->ldb * l_k);
          libxsmm_x86_instruction_vec_move( io_generated_code,
              i_micro_kernel_config->instruction_set,
              LIBXSMM_X86_INSTR_VMOVDQU64,
              i_gp_reg_mapping->gp_reg_b,
              LIBXSMM_X86_GP_REG_UNDEF, 0,
              l_b_off,
              'y',
              ( io_generated_code->arch < LIBXSMM_X86_AVX512_ACE2 ) ? i_b_start + (l_k/2) + (l_k%2)*2 : i_b_start + l_k, (i_use_n_masking != 0) ? 2 : 0, 1, 0 );
        }

        if ( io_generated_code->arch < LIBXSMM_X86_AVX512_ACE2 ) {
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2B, i_micro_kernel_config->vector_name,
                                                    i_b_start + 2, l_vnni_08lo_reg, i_b_start );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2B, i_micro_kernel_config->vector_name,
                                                    i_b_start + 3, l_vnni_08lo_reg, i_b_start + 1 );

          libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VMOVDQU64_LD, i_micro_kernel_config->vector_name,
                                                    i_b_start + 0, i_tmp_start + 0 );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name,
                                                    i_b_start + 1, l_vnni_16lo_reg, i_b_start + 0);
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name,
                                                    i_tmp_start + 0, l_vnni_16hi_reg, i_b_start + 1 );
        } else {
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPINTERLEAVELB, i_micro_kernel_config->vector_name,
                                                    i_b_start + 1, i_b_start + 0, i_tmp_start + 2 );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPINTERLEAVELB, i_micro_kernel_config->vector_name,
                                                    i_b_start + 3, i_b_start + 2, i_tmp_start + 3 );

          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPINTERLEAVELW, i_micro_kernel_config->vector_name,
                                                    i_tmp_start + 3, i_tmp_start + 2, i_b_start + 0 );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPINTERLEAVEHW, i_micro_kernel_config->vector_name,
                                                    i_tmp_start + 3, i_tmp_start + 2, i_b_start + 1 );
        }

        if ( i_micro_kernel_config->ace_b_prefetch_ctrl != 0 ) {
          for ( l_k = 0; l_k < 4; l_k++ ) {
            unsigned int l_is_strd_brgemm = (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE);
            long long l_b_off_prefetch = ((long long)i_micro_kernel_config->datatype_size_in2 * ((long long)i_xgemm_desc->ldb * l_k)) + (int)i_xgemm_desc->c2;
            if ( l_is_strd_brgemm != 0 ) {
              libxsmm_x86_instruction_prefetch(io_generated_code,
                  LIBXSMM_X86_INSTR_PREFETCHT0,
                  i_gp_reg_mapping->gp_reg_b,
                  LIBXSMM_X86_GP_REG_UNDEF, 0,
                  l_b_off_prefetch);
            }
          }
        }

        if ( i_n_start == i_n_blocking - 2 ) {
          /* Adjust A address */
          libxsmm_x86_instruction_alu_imm( io_generated_code,
              i_micro_kernel_config->alu_add_instruction,
              i_gp_reg_mapping->gp_reg_b,
              (long long)i_xgemm_desc->ldb * l_k_pack_factor * i_micro_kernel_config->datatype_size_in2 );
        }
      } else {
        unsigned int l_n = 0;
        unsigned int l_k = 0;
        for ( l_n = i_n_start; l_n < LIBXSMM_MIN(i_n_end, i_n_blocking); l_n++ ) {
          unsigned int l_vnni_08lo_reg = 28;
          unsigned int l_vnni_16lo_reg = 30;

          for ( l_k = 0; l_k < 4; l_k++ ) {
            long long l_b_off = (long long)i_micro_kernel_config->datatype_size_in2 * (16 * l_n + (long long)i_xgemm_desc->ldb * l_k);
            libxsmm_x86_instruction_vec_move( io_generated_code,
                i_micro_kernel_config->instruction_set,
                LIBXSMM_X86_INSTR_VMOVDQU64,
                i_gp_reg_mapping->gp_reg_b,
                LIBXSMM_X86_GP_REG_UNDEF, 0,
                l_b_off,
                'x',
                (l_k == 0) ? i_b_start + l_n : i_tmp_start + l_k, (( l_n == (i_n_blocking - 1) ) && i_use_n_masking ) ? 2 : 0, 1, 0 );
          }

          if ( io_generated_code->arch < LIBXSMM_X86_AVX512_ACE2 ) {
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2B, i_micro_kernel_config->vector_name,
                                                      i_tmp_start + 1, l_vnni_08lo_reg, i_b_start + l_n );
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2B, i_micro_kernel_config->vector_name,
                                                      i_tmp_start + 3, l_vnni_08lo_reg, i_tmp_start + 2 );
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name,
                                                      i_tmp_start + 2, l_vnni_16lo_reg, i_b_start + l_n );
          } else {
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPINTERLEAVELB, i_micro_kernel_config->vector_name,
                                                      i_tmp_start + 1, i_b_start + l_n, i_b_start + l_n );
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPINTERLEAVELB, i_micro_kernel_config->vector_name,
                                                      i_tmp_start + 3, i_tmp_start + 2, i_tmp_start + 2 );
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPINTERLEAVELW, i_micro_kernel_config->vector_name,
                                                      i_tmp_start + 2, i_b_start + l_n, i_b_start + l_n );
          }

          if ( i_micro_kernel_config->ace_b_prefetch_ctrl != 0 ) {
            for ( l_k = 0; l_k < 4; l_k++ ) {
              unsigned int l_is_strd_brgemm = (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE);
              long long l_b_off_prefetch = ((long long)i_micro_kernel_config->datatype_size_in2 * (16 * l_n + (long long)i_xgemm_desc->ldb * l_k)) + (int)i_xgemm_desc->c2;
              if ( l_is_strd_brgemm != 0 ) {
                libxsmm_x86_instruction_prefetch(io_generated_code,
                    LIBXSMM_X86_INSTR_PREFETCHT0,
                    i_gp_reg_mapping->gp_reg_b,
                    LIBXSMM_X86_GP_REG_UNDEF, 0,
                    l_b_off_prefetch);
              }
            }
          }

          if ( l_n == i_n_blocking - 1 ) {
            /* Adjust A address */
            libxsmm_x86_instruction_alu_imm( io_generated_code,
                i_micro_kernel_config->alu_add_instruction,
                i_gp_reg_mapping->gp_reg_b,
                (long long)i_xgemm_desc->ldb * l_k_pack_factor * i_micro_kernel_config->datatype_size_in2 );
          }
        }
      }
    }
  } else {
    /* should happen */
  }
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_load_B_k16_ace( libxsmm_generated_code*            io_generated_code,
                                                                                    const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                    const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                    const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                    const unsigned int                 i_n_blocking,
                                                                                    const unsigned int                 i_n_start,
                                                                                    const unsigned int                 i_n_end,
                                                                                    const unsigned int                 i_b_start )
{
  /* temp variable for b-offset to handle no-trans/trans B */
  int l_b_offset = 0;
  /* k packing factor for VNNI */
  unsigned int l_k_pack_factor = libxsmm_cpuid_dot_pack_factor( (libxsmm_datatype)((libxsmm_x86_is_mixed_fp8_gemm( i_xgemm_desc ) != 0) ? LIBXSMM_GEMM_GETENUM_A_PREC_RAW( i_xgemm_desc->datatype) : LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype)) );

  /* load column vectors of B upfront */
  if ( ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_B) > 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0) ) {
#if 0
    for ( l_n = i_n_start; l_n < LIBXSMM_MIN(i_n_blocking, i_n_end); l_n++ ) {
      l_b_offset = l_n * 16 * l_k_pack_factor * i_micro_kernel_config->datatype_size_in2;

      libxsmm_x86_instruction_vec_move( io_generated_code,
          i_micro_kernel_config->instruction_set,
          LIBXSMM_X86_INSTR_VMOVDQU64,
          i_gp_reg_mapping->gp_reg_b,
          LIBXSMM_X86_GP_REG_UNDEF, 0,
          l_b_offset,
          'z',
          i_b_start + l_n, 0, 1, 0 );

      if ( l_n == i_n_blocking - 1 ) {
        l_b_offset = i_xgemm_desc->ldb * l_k_pack_factor * i_micro_kernel_config->datatype_size_in2;

        libxsmm_x86_instruction_alu_imm( io_generated_code,
            i_micro_kernel_config->alu_add_instruction,
            i_gp_reg_mapping->gp_reg_b,
            l_b_offset );
      }
    }
#endif
  } else if ( ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_B) == 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) == 0) ) {
    unsigned int l_n = 0;
    for ( l_n = i_n_start; l_n < LIBXSMM_MIN(i_n_blocking, i_n_end); l_n++ ) {
      {
        unsigned int l_n_i = 0;
        {
          for ( l_n_i = 0; l_n_i < 8; l_n_i+=2 ) {
            l_b_offset = i_xgemm_desc->ldb * l_n_i/2 * i_micro_kernel_config->datatype_size_in2;
            libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
                                              LIBXSMM_X86_INSTR_VBROADCASTI32X8,
                                              i_gp_reg_mapping->gp_reg_b, LIBXSMM_X86_GP_REG_UNDEF, 0,
                                              l_b_offset, 'z',
                                              l_n_i + 8, 0, 0, 0 );
            l_b_offset = i_xgemm_desc->ldb * (l_n_i/2 + 4) * i_micro_kernel_config->datatype_size_in2;
            libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
                                              LIBXSMM_X86_INSTR_VBROADCASTI32X8,
                                              i_gp_reg_mapping->gp_reg_b, LIBXSMM_X86_GP_REG_UNDEF, 0,
                                              l_b_offset, 'z',
                                              l_n_i + 8, 7, 0, 0 );
            l_b_offset = i_xgemm_desc->ldb * (l_n_i/2 + 8) * i_micro_kernel_config->datatype_size_in2;
            libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
                                              LIBXSMM_X86_INSTR_VBROADCASTI32X8,
                                              i_gp_reg_mapping->gp_reg_b, LIBXSMM_X86_GP_REG_UNDEF, 0,
                                              l_b_offset, 'z',
                                              l_n_i+1+8, 0, 0, 0 );
            l_b_offset = i_xgemm_desc->ldb * (l_n_i/2 + 12) * i_micro_kernel_config->datatype_size_in2;
            libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
                                              LIBXSMM_X86_INSTR_VBROADCASTI32X8,
                                              i_gp_reg_mapping->gp_reg_b, LIBXSMM_X86_GP_REG_UNDEF, 0,
                                              l_b_offset, 'z',
                                              l_n_i+1+8, 7, 0, 0 );
          }
        }

        /* perform 128bit shuffle */
        for ( l_n_i = 0; l_n_i < 8; l_n_i+=2 ) {
          libxsmm_x86_instruction_vec_compute_3reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VSHUFI64X2,
              i_micro_kernel_config->vector_name, l_n_i + 1 + 8, l_n_i + 8, i_b_start + 4*l_n + l_n_i/2, 0x88 );

          libxsmm_x86_instruction_vec_compute_3reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VSHUFI64X2,
              i_micro_kernel_config->vector_name, l_n_i + 1 + 8, l_n_i + 8, i_b_start + 4*l_n + l_n_i/2 +8, 0xdd );
        }
      }

      /* transpose four 4x4 blocks */
      libxsmm_generator_transform_four_4x4_32bit_norm_to_normt_avx512( io_generated_code, i_micro_kernel_config->vector_name, i_b_start + 4*l_n, 8 );

      /* transpose four 4x4 blocks */
      libxsmm_generator_transform_four_4x4_32bit_norm_to_normt_avx512( io_generated_code, i_micro_kernel_config->vector_name, i_b_start + 4*l_n + 8, 8 );

      if ( l_n == i_n_blocking - 1 ) {
        l_b_offset = (l_k_pack_factor * 8 * i_micro_kernel_config->datatype_size_in2) - (16 * (i_n_blocking-1) * i_xgemm_desc->ldb * i_micro_kernel_config->datatype_size_in2);
        libxsmm_x86_instruction_alu_imm( io_generated_code,
            i_micro_kernel_config->alu_add_instruction,
            i_gp_reg_mapping->gp_reg_b,
            l_b_offset );
      } else {
        l_b_offset = i_xgemm_desc->ldb * 16 * i_micro_kernel_config->datatype_size_in2;
        libxsmm_x86_instruction_alu_imm( io_generated_code,
            i_micro_kernel_config->alu_add_instruction,
            i_gp_reg_mapping->gp_reg_b,
            l_b_offset );
      }
    }
  } else {
    /* should happen */
  }
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_load_A_ace_fp6( libxsmm_generated_code*            io_generated_code,
                                                                                    const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                    const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                    const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                    const unsigned int                 i_m_blocking,
                                                                                    const unsigned int                 i_m_start,
                                                                                    const unsigned int                 i_m_end,
                                                                                    const unsigned int                 i_a_start,
                                                                                    const unsigned int                 i_tmp_start,
                                                                                    const unsigned int                 i_use_m_masking )
{
  /* k packing factor for VNNI (A_PREC_RAW so mixed MXBF6/MXHF6 also yields 4) */
  unsigned int l_k_pack_factor = libxsmm_cpuid_dot_pack_factor( (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_A_PREC_RAW( i_xgemm_desc->datatype) );;

  /* load columns of A */
  if ( ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) > 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) == 0) ) {
    unsigned int l_m = 0;
    for ( l_m = i_m_start; l_m < LIBXSMM_MIN(i_m_end, i_m_blocking); l_m++ ) {
      long long l_a_off = (long long)12 * l_m * l_k_pack_factor; /* implied datatype size */
      libxsmm_x86_instruction_vec_move( io_generated_code,
          i_micro_kernel_config->instruction_set,
          LIBXSMM_X86_INSTR_VMOVDQU64,
          i_gp_reg_mapping->gp_reg_a,
          LIBXSMM_X86_GP_REG_UNDEF, 0,
          l_a_off,
          'z',
          i_a_start + l_m, 6, 1, 0 );

      if ( i_micro_kernel_config->ace_a_prefetch_ctrl != 0 ) {
        unsigned int l_is_strd_brgemm = (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE);
        long long l_a_off_prefetch = l_a_off + (int)i_xgemm_desc->c1;
        if ( l_is_strd_brgemm != 0 ) {
          libxsmm_x86_instruction_prefetch(io_generated_code,
              LIBXSMM_X86_INSTR_PREFETCHT0,
              i_gp_reg_mapping->gp_reg_a,
              LIBXSMM_X86_GP_REG_UNDEF, 0,
              l_a_off_prefetch);
        }
      }

      if ( l_m == i_m_blocking - 1 ) {
        /* Adjust A address */
        libxsmm_x86_instruction_alu_imm( io_generated_code,
            i_micro_kernel_config->alu_add_instruction,
            i_gp_reg_mapping->gp_reg_a,
            ((long long)i_xgemm_desc->lda * 6 * l_k_pack_factor)/8); /* implied datatype size */
      }
    }
  } else if ( ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) == 0) ) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_GENERAL );
    return;
  } else if ( ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) != 0) ) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_GENERAL );
    return;
  }
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_load_B_ace_fp6( libxsmm_generated_code*            io_generated_code,
                                                                                    const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                    const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                    const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                    const unsigned int                 i_n_blocking,
                                                                                    const unsigned int                 i_n_start,
                                                                                    const unsigned int                 i_n_end,
                                                                                    const unsigned int                 i_b_start,
                                                                                    const unsigned int                 i_tmp_start,
                                                                                    const unsigned int                 i_use_n_masking )
{
  /* k packing factor for VNNI (A_PREC_RAW so mixed MXBF6/MXHF6 also yields 4) */
  unsigned int l_k_pack_factor = libxsmm_cpuid_dot_pack_factor( (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_A_PREC_RAW( i_xgemm_desc->datatype) );

  /* load column vectors of B upfront */
  if ( ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_B) > 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0) ) {
    unsigned int l_n = 0;
    for ( l_n = i_n_start; l_n < LIBXSMM_MIN(i_n_blocking, i_n_end); l_n++ ) {
      int l_b_offset = l_n * 12 * l_k_pack_factor; /* implied datatype size */

      libxsmm_x86_instruction_vec_move( io_generated_code,
          i_micro_kernel_config->instruction_set,
          LIBXSMM_X86_INSTR_VMOVDQU64,
          i_gp_reg_mapping->gp_reg_b,
          LIBXSMM_X86_GP_REG_UNDEF, 0,
          l_b_offset,
          'z',
          i_b_start + l_n, 6, 1, 0 );

      if ( i_micro_kernel_config->ace_b_prefetch_ctrl != 0 ) {
        unsigned int l_is_strd_brgemm = (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE);
        long long l_b_off_prefetch = l_b_offset + (int)i_xgemm_desc->c2;
        if ( l_is_strd_brgemm != 0 ) {
          libxsmm_x86_instruction_prefetch(io_generated_code,
              LIBXSMM_X86_INSTR_PREFETCHT0,
              i_gp_reg_mapping->gp_reg_b,
              LIBXSMM_X86_GP_REG_UNDEF, 0,
              l_b_off_prefetch);
        }
      }

      if ( l_n == i_n_blocking - 1 ) {
        l_b_offset = (long long)i_xgemm_desc->ldb * 6 * l_k_pack_factor / 8; /* implied datatype size */

        libxsmm_x86_instruction_alu_imm( io_generated_code,
            i_micro_kernel_config->alu_add_instruction,
            i_gp_reg_mapping->gp_reg_b,
            l_b_offset );
      }
    }
  } else if ( ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_B) == 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) == 0) ) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_GENERAL );
    return;
  } else if ( ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_B) == 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) != 0)  ) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_GENERAL );
    return;
  } else {
    /* should happen */
  }
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_load_A_ace_fp32( libxsmm_generated_code*            io_generated_code,
                                                                                   const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                   const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                   const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                   const unsigned int                 i_m_blocking,
                                                                                   const unsigned int                 i_m_start,
                                                                                   const unsigned int                 i_m_end,
                                                                                   const unsigned int                 i_a_start,
                                                                                   const unsigned int                 i_tmp_start,
                                                                                   const unsigned int                 i_use_m_masking )
{
  /* k packing factor for VNNI */
  unsigned int l_k_pack_factor = 2;
  /* temp variable for a-offset to handle no-trans/trans B */
  int l_a_offset = 0;

  /* load columns of A */
  if ( ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) == 0) ) {
    unsigned int l_m = 0;
    unsigned int l_k = 0;
    for ( l_m = i_m_start; l_m < LIBXSMM_MIN(i_m_end, i_m_blocking); l_m++ ) {
      for ( l_k = 0; l_k < 2; l_k++ ) {
        long long l_a_off = (long long)i_micro_kernel_config->datatype_size_in * (16 * l_m + (long long)i_xgemm_desc->lda * l_k);
        unsigned int l_dest_reg = (l_k == 0) ? i_a_start + l_m : i_tmp_start + l_m;

        libxsmm_x86_instruction_vec_move( io_generated_code,
            i_micro_kernel_config->instruction_set,
            LIBXSMM_X86_INSTR_VMOVUPS,
            i_gp_reg_mapping->gp_reg_a,
            LIBXSMM_X86_GP_REG_UNDEF, 0,
            l_a_off,
            i_micro_kernel_config->vector_name,
            l_dest_reg, (( l_m == (i_m_blocking - 1) ) && i_micro_kernel_config->use_masking_a_c ) ? 3 : 0, 1, 0 );

        libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTNEPS2BF16, i_micro_kernel_config->vector_name,
                                                  l_dest_reg, l_dest_reg );
      }
    }
    for ( l_m = i_m_start; l_m < LIBXSMM_MIN(i_m_end, i_m_blocking); l_m++ ) {
      unsigned int l_vnni_lo_reg = 30;
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name,
                                                i_tmp_start + l_m, l_vnni_lo_reg, i_a_start + l_m );

      if ( i_micro_kernel_config->ace_a_prefetch_ctrl != 0 ) {
        for ( l_k = 0; l_k < 2; l_k++ ) {
          unsigned int l_is_strd_brgemm = (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE);
          long long l_a_off_prefetch = ((long long)i_micro_kernel_config->datatype_size_in * (16 * l_m + (long long)i_xgemm_desc->lda * l_k)) + (int)i_xgemm_desc->c1;
          if ( l_is_strd_brgemm != 0 ) {
            libxsmm_x86_instruction_prefetch(io_generated_code,
                LIBXSMM_X86_INSTR_PREFETCHT0,
                i_gp_reg_mapping->gp_reg_a,
                LIBXSMM_X86_GP_REG_UNDEF, 0,
                l_a_off_prefetch);
          }
        }
      }

      if ( l_m == i_m_blocking - 1 ) {
        /* Adjust A address */
        libxsmm_x86_instruction_alu_imm( io_generated_code,
            i_micro_kernel_config->alu_add_instruction,
            i_gp_reg_mapping->gp_reg_a,
            (long long)i_xgemm_desc->lda * l_k_pack_factor * i_micro_kernel_config->datatype_size_in );
      }
    }
  } else if ( ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) != 0) ) {
    unsigned int l_m = 0;
    for ( l_m = i_m_start; l_m < LIBXSMM_MIN(i_m_end, i_m_blocking); l_m++ ) {
      /* load 4 registers with four quarter rows */
      unsigned int l_m_i = 0, l_m_o = 0, l_m_flat = 0;
      unsigned int l_mask_regs[4] = { 0 };
      l_mask_regs[0] = 4;    l_mask_regs[1] = 5;
      l_mask_regs[2] = 6;    l_mask_regs[3] = 7;
      for ( l_m_i = 0; l_m_i < 4; l_m_i++ ) {
        for ( l_m_o = 0; l_m_o < 4; l_m_o++ ) {
          l_m_flat = l_m_o + l_m_i * 4;
          l_a_offset = l_m_flat * i_xgemm_desc->lda * i_micro_kernel_config->datatype_size_in;
          if ( ( l_m < (i_m_blocking - 1)) || (i_use_m_masking == 0) || ( ( l_m == (i_m_blocking - 1)) && (l_m_flat < i_use_m_masking) ) ) {
            if ( l_m_i == 0 ) {
              libxsmm_x86_instruction_vec_move( io_generated_code,
                  i_micro_kernel_config->instruction_set,
                  LIBXSMM_X86_INSTR_VMOVDQU64,
                  i_gp_reg_mapping->gp_reg_a,
                  LIBXSMM_X86_GP_REG_UNDEF, 0,
                  l_a_offset, 'x', i_a_start + 4*l_m + l_m_o, 0, 1, 0 );
            } else {
              libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
                                                LIBXSMM_X86_INSTR_VBROADCASTI32X4,
                                                i_gp_reg_mapping->gp_reg_a, LIBXSMM_X86_GP_REG_UNDEF, 0,
                                                l_a_offset, 'z',
                                                i_a_start + 4*l_m + l_m_o, l_mask_regs[l_m_i], (l_m_i == 0) ? 1 : 0, 0 );
            }
          } else if ( l_m_flat < 4 ) {
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPXORD, i_micro_kernel_config->vector_name,
                                                      i_a_start + 4*l_m + l_m_o, i_a_start + 4*l_m + l_m_o, i_a_start + 4*l_m + l_m_o );
          }
        }
      }

      /* transpose four 4x4 blocks */
      libxsmm_generator_transform_four_4x4_32bit_norm_to_normt_avx512( io_generated_code, i_micro_kernel_config->vector_name, i_a_start + 4*l_m, 24 );

      /* pack into BF16 */
      for ( l_m_o = 0; l_m_o < 4; l_m_o++ ) {
        libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTNEPS2BF16, i_micro_kernel_config->vector_name,
                                                  i_a_start + 4*l_m + l_m_o, i_a_start + 4*l_m + l_m_o);
      }

      /* interleave to n reg block */
      for ( l_m_o = 0; l_m_o < 4; l_m_o += 2 ) {
        unsigned int l_vnni_lo_reg = 30;
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name,
                                                  i_a_start + 4*l_m + l_m_o + 1, l_vnni_lo_reg, i_a_start + 4*l_m + l_m_o );
      }

      if ( i_micro_kernel_config->ace_a_prefetch_ctrl != 0 ) {
        unsigned int l_is_strd_brgemm = (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE);
        unsigned int l_m_i_start = (i_micro_kernel_config->ace_a_prefetch_ctrl == 1) ? 0 : 2;
        unsigned int l_m_i_end   = (i_micro_kernel_config->ace_a_prefetch_ctrl == 1) ? 2 : 4;
        for ( l_m_i = l_m_i_start; l_m_i < l_m_i_end; l_m_i++ ) {
          for ( l_m_o = 0; l_m_o < 4; l_m_o++ ) {
            l_m_flat = l_m_o + l_m_i * 4;
            if ( l_is_strd_brgemm != 0 ) {
              int l_prefetch_offset = (i_micro_kernel_config->ace_a_prefetch_ctrl == 1) ? 0 : 32;
              l_a_offset = ((l_m_flat * i_xgemm_desc->lda * i_micro_kernel_config->datatype_size_in) - l_prefetch_offset) + (int)i_xgemm_desc->c1;
              libxsmm_x86_instruction_prefetch(io_generated_code,
                  LIBXSMM_X86_INSTR_PREFETCHT0,
                  i_gp_reg_mapping->gp_reg_a,
                  LIBXSMM_X86_GP_REG_UNDEF, 0,
                  l_a_offset);
            }
          }
        }
      }

      if ( l_m == i_m_blocking - 1 ) {
        libxsmm_x86_instruction_alu_imm( io_generated_code,
                i_micro_kernel_config->alu_add_instruction,
                i_gp_reg_mapping->gp_reg_a,
                ((long long)4 * i_micro_kernel_config->datatype_size_in) - ((long long)(i_m_blocking-1) * 16 * i_xgemm_desc->lda * i_micro_kernel_config->datatype_size_in) );
      } else {
        libxsmm_x86_instruction_alu_imm( io_generated_code,
                i_micro_kernel_config->alu_add_instruction,
                i_gp_reg_mapping->gp_reg_a,
                (long long)i_xgemm_desc->lda * 16 * i_micro_kernel_config->datatype_size_in );
      }
    }
  } else {
    /* should happen */
  }
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_load_B_ace_fp32( libxsmm_generated_code*            io_generated_code,
                                                                                   const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                   const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                   const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                   const unsigned int                 i_n_blocking,
                                                                                   const unsigned int                 i_n_start,
                                                                                   const unsigned int                 i_n_end,
                                                                                   const unsigned int                 i_b_start,
                                                                                   const unsigned int                 i_tmp_start,
                                                                                   const unsigned int                 i_use_n_masking )
{
  /* k packing factor for VNNI */
  unsigned int l_k_pack_factor = 2;
  /* temp variable for b-offset to handle no-trans/trans B */
  int l_b_offset = 0;

  /* load column vectors of B upfront */
  if ( ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_B) == 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) == 0) ) {
    unsigned int l_n = 0;
    for ( l_n = i_n_start; l_n < LIBXSMM_MIN(i_n_blocking, i_n_end); l_n++ ) {
      unsigned int l_n_i = 0, l_n_o = 0, l_n_flat = 0;
      unsigned int l_mask_regs[4] = { 0 };
      l_mask_regs[0] = 4;    l_mask_regs[1] = 5;
      l_mask_regs[2] = 6;    l_mask_regs[3] = 7;
      for ( l_n_i = 0; l_n_i < 4; l_n_i++ ) {
        for ( l_n_o = 0; l_n_o < 4; l_n_o++ ) {
          l_n_flat = l_n_o + l_n_i * 4;
          l_b_offset = l_n_flat * i_xgemm_desc->ldb * i_micro_kernel_config->datatype_size_in2;
          if ( ( l_n < (i_n_blocking - 1)) || (i_use_n_masking == 0) || ( ( l_n == (i_n_blocking - 1)) && (l_n_flat < i_use_n_masking) ) ) {
            if ( l_n_i == 0 ) {
              libxsmm_x86_instruction_vec_move( io_generated_code,
                  i_micro_kernel_config->instruction_set,
                  LIBXSMM_X86_INSTR_VMOVDQU64,
                  i_gp_reg_mapping->gp_reg_b,
                  LIBXSMM_X86_GP_REG_UNDEF, 0,
                  l_b_offset,
                  'x', i_b_start + 4*l_n + l_n_o, 0, 1, 0 );
            } else {
              libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
                                                LIBXSMM_X86_INSTR_VBROADCASTI32X4,
                                                i_gp_reg_mapping->gp_reg_b, LIBXSMM_X86_GP_REG_UNDEF, 0,
                                                l_b_offset, 'z',
                                                i_b_start + 4*l_n + l_n_o, l_mask_regs[l_n_i], (l_n_i == 0) ? 1 : 0, 0 );
            }
          } else if ( l_n_flat < 4 ) {
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPXORD, i_micro_kernel_config->vector_name,
                                                      i_b_start + 4*l_n + l_n_o, i_b_start + 4*l_n + l_n_o, i_b_start + 4*l_n + l_n_o );
          }
        }
      }

      /* transpose four 4x4 blocks */
      libxsmm_generator_transform_four_4x4_32bit_norm_to_normt_avx512( io_generated_code, i_micro_kernel_config->vector_name, 16 + 4*l_n, 24 );

      /* pack into BF16 */
      for ( l_n_o = 0; l_n_o < 4; l_n_o++ ) {
        libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTNEPS2BF16, i_micro_kernel_config->vector_name,
                                                  16 + 4*l_n + l_n_o, 16 + 4*l_n + l_n_o);
      }

      /* interleave to n reg block */
      for ( l_n_o = 0; l_n_o < 4; l_n_o += 2 ) {
        unsigned int l_vnni_lo_reg = 30;
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name,
                                                  16 + 4*l_n + l_n_o + 1, l_vnni_lo_reg, 16 + 4*l_n + l_n_o );
      }

      if ( i_micro_kernel_config->ace_b_prefetch_ctrl != 0 ) {
        unsigned int l_is_strd_brgemm = (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE);
        unsigned int l_n_i_start = (i_micro_kernel_config->ace_b_prefetch_ctrl == 1) ? 0 : 2;
        unsigned int l_n_i_end   = (i_micro_kernel_config->ace_b_prefetch_ctrl == 1) ? 2 : 4;
        for ( l_n_i = l_n_i_start; l_n_i < l_n_i_end; l_n_i++ ) {
          for ( l_n_o = 0; l_n_o < 4; l_n_o++ ) {
            l_n_flat = l_n_o + l_n_i * 4;
            if ( l_is_strd_brgemm != 0 ) {
              int l_prefetch_offset = (i_micro_kernel_config->ace_b_prefetch_ctrl == 1) ? 16 : 48;
              l_b_offset = ((l_n_flat * i_xgemm_desc->ldb * i_micro_kernel_config->datatype_size_in2) - l_prefetch_offset) + (int)i_xgemm_desc->c2;
              libxsmm_x86_instruction_prefetch(io_generated_code,
                  LIBXSMM_X86_INSTR_PREFETCHT0,
                  i_gp_reg_mapping->gp_reg_b,
                  LIBXSMM_X86_GP_REG_UNDEF, 0,
                  l_b_offset);
            }
          }
        }
      }

      if ( l_n == i_n_blocking - 1 ) {
        l_b_offset = (4 * i_micro_kernel_config->datatype_size_in2) - (16 * (i_n_blocking-1) * i_xgemm_desc->ldb * i_micro_kernel_config->datatype_size_in2);
        libxsmm_x86_instruction_alu_imm( io_generated_code,
            i_micro_kernel_config->alu_add_instruction,
            i_gp_reg_mapping->gp_reg_b,
            l_b_offset );
      } else {
        l_b_offset = i_xgemm_desc->ldb * 16 * i_micro_kernel_config->datatype_size_in2;
        libxsmm_x86_instruction_alu_imm( io_generated_code,
            i_micro_kernel_config->alu_add_instruction,
            i_gp_reg_mapping->gp_reg_b,
            l_b_offset );
      }
    }
  } else if ( ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_B) == 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) != 0)  ) {
    unsigned int l_n = 0;
    unsigned int l_k = 0;
    for ( l_n = i_n_start; l_n < LIBXSMM_MIN(i_n_end, i_n_blocking); l_n++ ) {
      for ( l_k = 0; l_k < 2; l_k++ ) {
        long long l_b_off = (long long)i_micro_kernel_config->datatype_size_in2 * (16 * l_n + (long long)i_xgemm_desc->ldb * l_k);
        unsigned int l_dest_reg = (l_k == 0) ? i_b_start + l_n : i_tmp_start + l_n;

        libxsmm_x86_instruction_vec_move( io_generated_code,
            i_micro_kernel_config->instruction_set,
            LIBXSMM_X86_INSTR_VMOVUPS,
            i_gp_reg_mapping->gp_reg_b,
            LIBXSMM_X86_GP_REG_UNDEF, 0,
            l_b_off,
            i_micro_kernel_config->vector_name,
            l_dest_reg, (( l_n == (i_n_blocking - 1) ) && i_use_n_masking ) ? 2 : 0, 1, 0 );

        libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTNEPS2BF16, i_micro_kernel_config->vector_name,
                                                  l_dest_reg, l_dest_reg );
      }
    }
    for ( l_n = i_n_start; l_n < LIBXSMM_MIN(i_n_end, i_n_blocking); l_n++ ) {
      unsigned int l_vnni_lo_reg = 30;
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name,
                                                i_tmp_start + l_n, l_vnni_lo_reg, i_b_start + l_n );

      if ( i_micro_kernel_config->ace_b_prefetch_ctrl != 0 ) {
        for ( l_k = 0; l_k < 2; l_k++ ) {
          unsigned int l_is_strd_brgemm = (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE);
          long long l_b_off_prefetch = ((long long)i_micro_kernel_config->datatype_size_in2 * (16 * l_n + (long long)i_xgemm_desc->ldb * l_k)) + (int)i_xgemm_desc->c2;
          if ( l_is_strd_brgemm != 0 ) {
            libxsmm_x86_instruction_prefetch(io_generated_code,
                LIBXSMM_X86_INSTR_PREFETCHT0,
                i_gp_reg_mapping->gp_reg_b,
                LIBXSMM_X86_GP_REG_UNDEF, 0,
                l_b_off_prefetch);
          }
        }
      }

      if ( l_n == i_n_blocking - 1 ) {
        /* Adjust B address */
        libxsmm_x86_instruction_alu_imm( io_generated_code,
            i_micro_kernel_config->alu_add_instruction,
            i_gp_reg_mapping->gp_reg_b,
            (long long)i_xgemm_desc->ldb * l_k_pack_factor * i_micro_kernel_config->datatype_size_in2 );
      }
    }
  } else {
    /* should happen */
  }
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_compute_ace( libxsmm_generated_code*            io_generated_code,
                                                                                 const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                 const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                 const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                 const unsigned int                 i_m_blocking,
                                                                                 const unsigned int                 i_m_start,
                                                                                 const unsigned int                 i_m_end,
                                                                                 const unsigned int                 i_n_blocking,
                                                                                 const unsigned int                 i_n_start,
                                                                                 const unsigned int                 i_n_end,
                                                                                 const unsigned int                 i_a_start,
                                                                                 const unsigned int                 i_b_start,
                                                                                 const unsigned int                 i_a_mult )
{
  unsigned int l_m;
  unsigned int l_n;
  unsigned int l_compute_instr_reggroup = LIBXSMM_X86_INSTR_UNDEF;
  unsigned int l_is_Amx8_Bmx8_gemm = libxsmm_x86_is_Amx8_Bmx8_gemm(i_xgemm_desc);
  unsigned int l_is_Amxfp4_Bmxfp4_gemm = libxsmm_x86_is_Amxfp4_Bmxfp4_gemm(i_xgemm_desc);
  unsigned int l_is_Amxfp6_Bmxfp6_gemm = libxsmm_x86_is_Amxfp6_Bmxfp6_gemm(i_xgemm_desc);

  if ( LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) {
    l_compute_instr_reggroup = LIBXSMM_X86_INSTR_TOP2BF16PS;
  } else if ( LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) {
    l_compute_instr_reggroup = LIBXSMM_X86_INSTR_TOP2PHPS;
  } else if (  LIBXSMM_DATATYPE_BF8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) {
    l_compute_instr_reggroup = LIBXSMM_X86_INSTR_TOP4MXBF8PS;
  } else if (  LIBXSMM_DATATYPE_HF8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) {
    l_compute_instr_reggroup = LIBXSMM_X86_INSTR_TOP4MXHF8PS;
  } else if (  LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) {
    /* int8: select opcode by per-operand signedness (opcode letters are B-sign, A-sign). */
    if ( (LIBXSMM_GEMM_GETENUM_A_UNSIGNED( i_xgemm_desc->datatype ) > 0) && (LIBXSMM_GEMM_GETENUM_B_UNSIGNED( i_xgemm_desc->datatype ) > 0) ) {
      l_compute_instr_reggroup = LIBXSMM_X86_INSTR_TOP4BUUD;
    } else if ( (LIBXSMM_GEMM_GETENUM_A_UNSIGNED( i_xgemm_desc->datatype ) == 0) && (LIBXSMM_GEMM_GETENUM_B_UNSIGNED( i_xgemm_desc->datatype ) > 0) ) {
      l_compute_instr_reggroup = LIBXSMM_X86_INSTR_TOP4BUSD;
    } else if ( (LIBXSMM_GEMM_GETENUM_A_UNSIGNED( i_xgemm_desc->datatype ) > 0) && (LIBXSMM_GEMM_GETENUM_B_UNSIGNED( i_xgemm_desc->datatype ) == 0) ) {
      l_compute_instr_reggroup = LIBXSMM_X86_INSTR_TOP4BSUD;
    } else {
      l_compute_instr_reggroup = LIBXSMM_X86_INSTR_TOP4BSSD;
    }
  } else if ( ((LIBXSMM_GEMM_GETENUM_A_PREC_RAW( i_xgemm_desc->datatype ) == LIBXSMM_DATATYPE_BF8) ||
               (LIBXSMM_GEMM_GETENUM_A_PREC_RAW( i_xgemm_desc->datatype ) == LIBXSMM_DATATYPE_HF8)) &&
              ((LIBXSMM_GEMM_GETENUM_B_PREC_RAW( i_xgemm_desc->datatype ) == LIBXSMM_DATATYPE_BF8) ||
               (LIBXSMM_GEMM_GETENUM_B_PREC_RAW( i_xgemm_desc->datatype ) == LIBXSMM_DATATYPE_HF8)) ) {
    /* mixed A/B FP8 flavors (BF8=E5M2, HF8=E4M3). In the tile compute the first source
     * operand (EVEX.vvvv) holds the B-matrix data and the second source (ModRM.rm) holds the
     * A-matrix data, so the opcode flavor order is (B-flavor, A-flavor). */
    if ( (LIBXSMM_GEMM_GETENUM_A_PREC_RAW( i_xgemm_desc->datatype ) == LIBXSMM_DATATYPE_BF8) &&
         (LIBXSMM_GEMM_GETENUM_B_PREC_RAW( i_xgemm_desc->datatype ) == LIBXSMM_DATATYPE_HF8) ) {
      /* B=HF8 (src1), A=BF8 (src2) */
      l_compute_instr_reggroup = LIBXSMM_X86_INSTR_TOP4MXHBF8PS;
    } else {
      /* B=BF8 (src1), A=HF8 (src2) */
      l_compute_instr_reggroup = LIBXSMM_X86_INSTR_TOP4MXBHF8PS;
    }
  } else if (  LIBXSMM_DATATYPE_BF32 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) {
    l_compute_instr_reggroup = LIBXSMM_X86_INSTR_TOP2BF16PS;
  } else {
    /* shouldn't happen */
  }

  if (l_is_Amxfp4_Bmxfp4_gemm > 0) {
    if ( io_generated_code->arch < LIBXSMM_X86_AVX512_ACE2 ) {
      l_compute_instr_reggroup = LIBXSMM_X86_INSTR_TOP4MXBF8PS;
    } else {
      l_compute_instr_reggroup = LIBXSMM_X86_INSTR_TOP8MXBF4PS;
    }
  }
  if (l_is_Amxfp6_Bmxfp6_gemm > 0) {
    l_compute_instr_reggroup = LIBXSMM_X86_INSTR_TOP4MXHF8PS;
  }
  if (libxsmm_x86_is_Amxint4_Bmxint4_gemm( i_xgemm_desc ) != 0) {
    /* block-scaled int4: as for the other tile ops the first source (EVEX.vvvv) holds B and
     * the second source (ModRM.rm) holds A, so the opcode letters are ordered (B-sign, A-sign). */
    const int l_a_unsigned = LIBXSMM_GEMM_GETENUM_A_UNSIGNED( i_xgemm_desc->datatype );
    const int l_b_unsigned = LIBXSMM_GEMM_GETENUM_B_UNSIGNED( i_xgemm_desc->datatype );
    if ( (l_a_unsigned != 0) && (l_b_unsigned != 0) ) {
      l_compute_instr_reggroup = LIBXSMM_X86_INSTR_TOP8MXNUUPS;
    } else if ( (l_a_unsigned != 0) && (l_b_unsigned == 0) ) {
      l_compute_instr_reggroup = LIBXSMM_X86_INSTR_TOP8MXNSUPS;
    } else if ( (l_a_unsigned == 0) && (l_b_unsigned != 0) ) {
      l_compute_instr_reggroup = LIBXSMM_X86_INSTR_TOP8MXNUSPS;
    } else {
      l_compute_instr_reggroup = LIBXSMM_X86_INSTR_TOP8MXNSSPS;
    }
  }
  if (l_is_Amx8_Bmx8_gemm > 0) {
    if ( LIBXSMM_DATATYPE_MXINT8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) ) {
      /* MX-scaled int8; MXUINT8 normalizes to MXINT8 so the signedness comes from the raw precisions.
       * As for the other tile ops the opcode letters are ordered (B-sign, A-sign). */
      const int l_a_unsigned = LIBXSMM_GEMM_GETENUM_A_UNSIGNED( i_xgemm_desc->datatype );
      const int l_b_unsigned = LIBXSMM_GEMM_GETENUM_B_UNSIGNED( i_xgemm_desc->datatype );
      if ( (l_a_unsigned != 0) && (l_b_unsigned != 0) ) {
        l_compute_instr_reggroup = LIBXSMM_X86_INSTR_TOP4MXBUUPS;
      } else if ( (l_a_unsigned != 0) && (l_b_unsigned == 0) ) {
        l_compute_instr_reggroup = LIBXSMM_X86_INSTR_TOP4MXBSUPS;
      } else if ( (l_a_unsigned == 0) && (l_b_unsigned != 0) ) {
        l_compute_instr_reggroup = LIBXSMM_X86_INSTR_TOP4MXBUSPS;
      } else {
        l_compute_instr_reggroup = LIBXSMM_X86_INSTR_TOP4MXBSSPS;
      }
    } else if ( LIBXSMM_GEMM_GETENUM_A_PREC_RAW( i_xgemm_desc->datatype ) != LIBXSMM_GEMM_GETENUM_B_PREC_RAW( i_xgemm_desc->datatype ) ) {
      /* mixed MXBF8/MXHF8 flavors. As for plain mixed FP8, the first tile source (EVEX.vvvv)
       * holds the B-matrix data and the second source (ModRM.rm) holds the A-matrix data, so
       * the opcode flavor order is (B-flavor, A-flavor). */
      if ( LIBXSMM_GEMM_GETENUM_A_PREC_RAW( i_xgemm_desc->datatype ) == LIBXSMM_DATATYPE_MXBF8 ) {
        /* A=MXBF8 (src2), B=MXHF8 (src1) */
        l_compute_instr_reggroup = LIBXSMM_X86_INSTR_TOP4MXHBF8PS;
      } else {
        /* A=MXHF8 (src2), B=MXBF8 (src1) */
        l_compute_instr_reggroup = LIBXSMM_X86_INSTR_TOP4MXBHF8PS;
      }
    } else if ( LIBXSMM_DATATYPE_MXHF8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) ) {
      l_compute_instr_reggroup = LIBXSMM_X86_INSTR_TOP4MXHF8PS;
    } else {
      l_compute_instr_reggroup = LIBXSMM_X86_INSTR_TOP4MXBF8PS;
    }
  }

  for ( l_n = i_n_start ; l_n < LIBXSMM_MIN(i_n_end, i_n_blocking); l_n++ ) {
    for ( l_m = i_m_start; l_m < LIBXSMM_MIN(i_m_end, i_m_blocking); l_m++ ) {
      if ( ( l_compute_instr_reggroup == LIBXSMM_X86_INSTR_TOP2BF16PS ) ||
           ( l_compute_instr_reggroup == LIBXSMM_X86_INSTR_TOP2PHPS ) ||
           ( libxsmm_x86_is_int8_gemm( i_xgemm_desc ) != 0 ) ) {
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, l_compute_instr_reggroup, 'z',
                                                  i_b_start + l_n, i_a_start + (l_m*i_a_mult), l_m + (l_n * i_m_blocking) );
      } else {
        /* imm8[1:0]/[4:3] select this tile's A/B block-scale group in BSR and must be set for
           every block-scaled type; imm8[6] switches the scale format E8M0->E5M3, which NVFP4
           (load_bsr has converted the stored E4M3 scales to E5M3), FMXFP4 and FMXINT4 use. */
        unsigned int l_scale_imm = ((l_n) | (l_m << 3));
        if ( libxsmm_generator_gemm_use_e5m3_block_scales( i_xgemm_desc ) != 0 ) {
          l_scale_imm |= 0x40;
        }
        libxsmm_x86_instruction_vec_compute_3reg_imm8( io_generated_code, l_compute_instr_reggroup, 'z',
                                                       i_b_start + l_n, i_a_start + (l_m*i_a_mult), l_m + (l_n * i_m_blocking), l_scale_imm );
      }
    }
  }
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_ace_load_bsr( libxsmm_generated_code*            io_generated_code,
                                                                                  const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                  const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                  const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                  const unsigned int                 i_m_blocking,
                                                                                  const unsigned int                 i_n_blocking )
{
  /* m per reg */
  unsigned int l_m_per_reg = 16;
  /* n per reg */
  unsigned int l_n_per_reg = 16;
  /* deriving register blocking from kernel config */
  unsigned int l_m_blocking = ( i_m_blocking % l_m_per_reg == 0 ) ? i_m_blocking/l_m_per_reg : (i_m_blocking/l_m_per_reg)+1;
  unsigned int l_n_blocking = ( i_n_blocking % l_n_per_reg == 0 ) ? i_n_blocking/l_n_per_reg : (i_n_blocking/l_n_per_reg)+1;
#if 0
  unsigned int l_use_m_masking = ( i_m_blocking % l_m_per_reg == 0 ) ? 0 : i_m_blocking % l_m_per_reg;
  unsigned int l_use_n_masking = ( i_n_blocking % l_n_per_reg == 0 ) ? 0 : i_n_blocking % l_n_per_reg;
#endif

  unsigned int l_m_scf_masking = i_m_blocking % 16;
  unsigned int l_n_scf_masking = i_n_blocking % 16;

  /* A */
  /* init masks if needed */
  if ( (l_m_scf_masking != 0) || (l_m_blocking == 3) ) {
    libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_2 );
    libxsmm_generator_initialize_avx512_mask( io_generated_code, i_gp_reg_mapping->gp_reg_help_2, 3, 64 - (i_m_blocking % 64), LIBXSMM_DATATYPE_I8 );
    libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_2 );
  }

  /* load A at appropiated vector length */
  if ( l_m_blocking == 4 ) {
    libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
                                      LIBXSMM_X86_INSTR_VMOVDQU8,
                                      i_gp_reg_mapping->gp_reg_scf, LIBXSMM_X86_GP_REG_UNDEF, 0,
                                      0, 'z',
                                      0, ( l_m_scf_masking != 0 ) ? 3 : 0, 1, 0 );
  } else if ( l_m_blocking == 3 ) {
    libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
                                      LIBXSMM_X86_INSTR_VMOVDQU8,
                                      i_gp_reg_mapping->gp_reg_scf, LIBXSMM_X86_GP_REG_UNDEF, 0,
                                      0, 'z',
                                      0, 3, 1, 0 );
  } else if ( l_m_blocking == 2 ) {
    libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
                                      LIBXSMM_X86_INSTR_VMOVDQU8,
                                      i_gp_reg_mapping->gp_reg_scf, LIBXSMM_X86_GP_REG_UNDEF, 0,
                                      0, 'y',
                                      0, ( l_m_scf_masking != 0 ) ? 3 : 0, 1, 0 );
  } else if ( l_m_blocking == 1 ) {
    libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
                                      LIBXSMM_X86_INSTR_VMOVDQU8,
                                      i_gp_reg_mapping->gp_reg_scf, LIBXSMM_X86_GP_REG_UNDEF, 0,
                                      0, 'x',
                                      0, ( l_m_scf_masking != 0 ) ? 3 : 0, 1, 0 );
  }

  /* inter leave A scales */
  libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMB, 'z',
                                            0, 6, 0 );

  /* B */
  /* init masks if needed */
  if ( (l_n_scf_masking != 0) || (l_n_blocking == 3) ) {
    libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_2 );
    libxsmm_generator_initialize_avx512_mask( io_generated_code, i_gp_reg_mapping->gp_reg_help_2, 3, 64 - (i_n_blocking % 64), LIBXSMM_DATATYPE_I8 );
    libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_2 );
  }

  /* load A at appropiated vector length */
  if ( l_n_blocking == 4 ) {
    libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
                                      LIBXSMM_X86_INSTR_VMOVDQU8,
                                      i_gp_reg_mapping->gp_reg_zpt, LIBXSMM_X86_GP_REG_UNDEF, 0,
                                      0, 'z',
                                      1, ( l_n_scf_masking != 0 ) ? 3 : 0, 1, 0 );
  } else if ( l_n_blocking == 3 ) {
    libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
                                      LIBXSMM_X86_INSTR_VMOVDQU8,
                                      i_gp_reg_mapping->gp_reg_zpt, LIBXSMM_X86_GP_REG_UNDEF, 0,
                                      0, 'z',
                                      1, 3, 1, 0 );
  } else if ( l_n_blocking == 2 ) {
    libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
                                      LIBXSMM_X86_INSTR_VMOVDQU8,
                                      i_gp_reg_mapping->gp_reg_zpt, LIBXSMM_X86_GP_REG_UNDEF, 0,
                                      0, 'y',
                                      1, ( l_n_scf_masking != 0 ) ? 3 : 0, 1, 0 );
  } else if ( l_n_blocking == 1 ) {
    libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
                                      LIBXSMM_X86_INSTR_VMOVDQU8,
                                      i_gp_reg_mapping->gp_reg_zpt, LIBXSMM_X86_GP_REG_UNDEF, 0,
                                      0, 'x',
                                      1, ( l_n_scf_masking != 0 ) ? 3 : 0, 1, 0 );
  }

  /* inter leave A scales */
  libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMB, 'z',
                                            1, 6, 1 );
  /* Convert the E4M3 block scales to E5M3 in place via VPERMI2B over the persistent 128-entry
     LUT held in zmm30 (entries 0..63) and zmm31 (entries 64..127); the scale bytes in zmm0 (A)
     and zmm1 (B) act as the byte indices and are overwritten with the E5M3 result. Gated by the
     same predicate that loads the LUT, so the two can never disagree. */
  if ( libxsmm_generator_gemm_use_nvfp4_e4m3_to_e5m3_cvt( i_xgemm_desc ) != 0 ) {
    libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMI2B, 'z', 31, 30, 0 );
    libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMI2B, 'z', 31, 30, 1 );
  }
  /* Load BSR: reg0 holds A-scales (M-indexed, from gp_reg_scf), reg1 holds B-scales
     (N-indexed, from gp_reg_zpt). Per the ACE spec the A_SCALE field (imm8[1:0]) reads
     the upper BSR half and is applied to Operand 2 (ModRM.R/M), while B_SCALE (imm8[4:3])
     reads the lower half and is applied to Operand 3 (VVVV). In compute_ace the B-data
     register sits in Operand 2 and the A-data register in Operand 3, so the B-scales must
     go to the upper half and the A-scales to the lower half. BSRMOVF routes the dst arg to
     the upper 512-bit half and src0 to the lower half, hence src0=reg0 (A) and dst=reg1 (B). */
  libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8 ( io_generated_code, LIBXSMM_X86_INSTR_BSRMOVF_LD, 'z',
                                                           0, LIBXSMM_X86_VEC_REG_UNDEF, 1, 0, 0, 0, 0 );
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_ace( libxsmm_generated_code*            io_generated_code,
                                                                         const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                         const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                         const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                         const unsigned int                 i_m_blocking,
                                                                         const unsigned int                 i_n_blocking )
{
  unsigned int l_n;
  /* m per reg */
  unsigned int l_m_per_reg = 16;
  /* n per reg */
  unsigned int l_n_per_reg = 16;
  /* deriving register blocking from kernel config */
  unsigned int l_m_blocking = ( i_m_blocking % l_m_per_reg == 0 ) ? i_m_blocking/l_m_per_reg : (i_m_blocking/l_m_per_reg)+1;
  unsigned int l_n_blocking = ( i_n_blocking % l_n_per_reg == 0 ) ? i_n_blocking/l_n_per_reg : (i_n_blocking/l_n_per_reg)+1;
  unsigned int l_use_m_masking = ( i_m_blocking % l_m_per_reg == 0 ) ? 0 : i_m_blocking % l_m_per_reg;
  unsigned int l_use_n_masking = ( i_n_blocking % l_n_per_reg == 0 ) ? 0 : i_n_blocking % l_n_per_reg;
  /* start register of accumulator */
  unsigned int l_a_start = 0;
  unsigned int l_a_mult = 1;
  unsigned int l_b_start = 16;

  /* load A */
  libxsmm_generator_gemm_avx512_microkernel_load_A_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                          l_m_blocking, 0, l_m_blocking, l_a_start, 24, l_use_m_masking );

  /* load B and compute in groups of 2 and 4 */
  for ( l_n = 0; l_n < l_n_blocking; l_n++ ) {
    libxsmm_generator_gemm_avx512_microkernel_load_B_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                            l_n_blocking, l_n, l_n+1, l_b_start, 24, l_use_n_masking );

    libxsmm_generator_gemm_avx512_microkernel_compute_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                             l_m_blocking, 0, l_m_blocking, l_n_blocking, l_n, l_n+1, l_a_start, l_b_start, l_a_mult );
  }
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_ace_fp32_via_bf16( libxsmm_generated_code*            io_generated_code,
                                                                                     const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                     const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                     const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                     const unsigned int                 i_m_blocking,
                                                                                     const unsigned int                 i_n_blocking )
{
  unsigned int l_m;
  unsigned int l_n;
  unsigned int l_k;
  /* m per reg */
  unsigned int l_m_per_reg = 16;
  /* n per reg */
  unsigned int l_n_per_reg = 16;
  /* deriving register blocking from kernel config */
  unsigned int l_m_blocking = ( i_m_blocking % l_m_per_reg == 0 ) ? i_m_blocking/l_m_per_reg : (i_m_blocking/l_m_per_reg)+1;
  unsigned int l_n_blocking = ( i_n_blocking % l_n_per_reg == 0 ) ? i_n_blocking/l_n_per_reg : (i_n_blocking/l_n_per_reg)+1;
  unsigned int l_m_sub_blocking[2] = { 0 };
  unsigned int l_m_inc = 0;
  unsigned int l_use_m_masking = ( i_m_blocking % l_m_per_reg == 0 ) ? 0 : i_m_blocking % l_m_per_reg;
  unsigned int l_use_n_masking = ( i_n_blocking % l_n_per_reg == 0 ) ? 0 : i_n_blocking % l_n_per_reg;
  /* trans */
  unsigned int l_a_trans = ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) != 0);
  unsigned int l_b_trans = ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_B) == 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) != 0);
  /* start register of accumulator */
  unsigned int l_a_start = 0;
  unsigned int l_a_mult = (l_a_trans != 0) ? 4 : 1;
  unsigned int l_b_start = ( (l_n_blocking > 2) && (l_m_blocking <= 2) ) ? 8 : 16;

  /* compute m sub blockings */
  if ( l_a_trans != 0 ) {
    if ( l_m_blocking <= 2 ) {
      l_m_sub_blocking[0] = LIBXSMM_MIN(2, l_m_blocking);
      l_m_sub_blocking[1] = LIBXSMM_MAX(0, LIBXSMM_MIN(2, l_m_blocking-2));
    } else {
      l_m_sub_blocking[0] = 1;
      l_m_sub_blocking[1] = 1;
    }
  } else {
    l_m_sub_blocking[0] = l_m_blocking;
    l_m_sub_blocking[1] = 0;
  }

  l_m_inc = l_m_sub_blocking[0];
  for ( l_m = 0; l_m < l_m_blocking; l_m+=l_m_inc ) {
    /* NORM / VNNI x NORM case */
    if ( (l_a_trans == 0) && (l_b_trans == 0) ) {
      /* k packing factor for VNNI */
      unsigned int l_k_pack_factor = 2;
      if ( l_m == 0 ) {
        libxsmm_generator_gemm_avx512_microkernel_load_B_ace_fp32( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                                  l_n_blocking, 0, l_n_blocking, l_b_start, 24, l_use_n_masking );
      }
      for ( l_k = 0; l_k < l_k_pack_factor*2; l_k+=l_k_pack_factor ) {
        for ( l_n = 0; l_n < l_n_blocking; l_n++ ) {
          unsigned int l_a_reg = l_a_start + (l_m_blocking*l_k/l_k_pack_factor);
          unsigned int l_b_reg = (l_b_start-l_n) + l_k + l_n*4;
          if ( l_n == 0 ) {
            libxsmm_generator_gemm_avx512_microkernel_load_A_ace_fp32( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                                       l_m_blocking, l_m, l_m+l_m_inc, l_a_start + (l_m_blocking*l_k/l_k_pack_factor), 24, l_use_m_masking );

          }

          libxsmm_generator_gemm_avx512_microkernel_compute_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                                 l_m_blocking, l_m, l_m+l_m_inc, l_n_blocking, l_n, l_n+1, l_a_reg, l_b_reg, l_a_mult );
        }
      }
    /* TRANS x NORM case */
    } else if ( (l_a_trans != 0) && (l_b_trans == 0) ) {
      /* k packing factor for VNNI */
      unsigned int l_k_pack_factor = 2;
      libxsmm_generator_gemm_avx512_microkernel_load_A_ace_fp32( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                                 l_m_blocking, l_m, l_m+l_m_inc, l_a_start, 24, l_use_m_masking );

      if ( l_m == 0 ) {
        for ( l_n = 0; l_n < l_n_blocking; l_n++ ) {
          libxsmm_generator_gemm_avx512_microkernel_load_B_ace_fp32( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                                     l_n_blocking, l_n, l_n+1, l_b_start, 24, l_use_n_masking );
          for ( l_k = 0; l_k < l_k_pack_factor*2; l_k+=l_k_pack_factor ) {
            unsigned int l_a_reg = l_a_start + l_k;
            unsigned int l_b_reg = (l_b_start-l_n) + l_k + l_n*4;

            libxsmm_generator_gemm_avx512_microkernel_compute_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                                   l_m_blocking, l_m, l_m+l_m_inc, l_n_blocking, l_n, l_n+1, l_a_reg, l_b_reg, l_a_mult );
          }
        }
      } else {
        for ( l_k = 0; l_k < l_k_pack_factor*2; l_k+=l_k_pack_factor ) {
          for ( l_n = 0; l_n < l_n_blocking; l_n++ ) {
            unsigned int l_a_reg = l_a_start + l_k;
            unsigned int l_b_reg = (l_b_start-l_n) + l_k + l_n*4;

            libxsmm_generator_gemm_avx512_microkernel_compute_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                                   l_m_blocking, l_m, l_m+l_m_inc, l_n_blocking, l_n, l_n+1, l_a_reg, l_b_reg, l_a_mult );
          }
        }
      }
    /* NORM x TRANS case */
    } else if ( (l_a_trans == 0) && (l_b_trans != 0) ) {
      if ( l_m == 0 ) {
        libxsmm_generator_gemm_avx512_microkernel_load_B_ace_fp32( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                                   l_n_blocking, 0, l_n_blocking, l_b_start, 24, l_use_n_masking );
      }
      for ( l_n = 0; l_n < l_n_blocking; l_n++ ) {
        unsigned int l_a_reg = l_a_start + l_m_blocking;
        unsigned int l_b_reg = l_b_start;
        /* load A */
        if ( l_n == 0 ) {
          libxsmm_generator_gemm_avx512_microkernel_load_A_ace_fp32( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                                     l_m_blocking, l_m, l_m+l_m_inc, l_a_start + l_m_blocking, 24, l_use_m_masking );
        }

        libxsmm_generator_gemm_avx512_microkernel_compute_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                                  l_m_blocking, l_m, l_m+l_m_inc, l_n_blocking, l_n, l_n+1, l_a_reg, l_b_reg, l_a_mult );
      }
    /* TRANS x TRANS case */
    } else if ( (l_a_trans != 0) && (l_b_trans != 0) ) {
      /* k packing factor for VNNI */
      unsigned int l_k_pack_factor = 2;

      libxsmm_generator_gemm_avx512_microkernel_load_A_ace_fp32( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                                 l_m_blocking, l_m, l_m+l_m_inc, l_a_start, 24, l_use_m_masking );

      for ( l_k = 0; l_k < l_k_pack_factor*2; l_k+=l_k_pack_factor ) {
        if ( l_m == 0 ) {
          libxsmm_generator_gemm_avx512_microkernel_load_B_ace_fp32( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                                     l_n_blocking, 0, l_n_blocking, l_b_start + 2*(l_k/l_k_pack_factor), 24, l_use_n_masking );
        }
        for ( l_n = 0; l_n < l_n_blocking; l_n++ ) {
          unsigned int l_a_reg = l_a_start + l_k;
          unsigned int l_b_reg = l_b_start + l_k;

          libxsmm_generator_gemm_avx512_microkernel_compute_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                                   l_m_blocking, l_m, l_m+l_m_inc, l_n_blocking, l_n, l_n+1, l_a_reg, l_b_reg, l_a_mult );
        }
      }
    }

    if ( l_m != 0 ) {
      l_m_inc = l_m_sub_blocking[1];
    }
  }
}


LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_ace_hpc_load_trans_32bit( libxsmm_generated_code*            io_generated_code,
                                                                                 const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                 const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                 const unsigned int                 i_gp_reg_base,
                                                                                 const long long                    i_offset,
                                                                                 const long long                    i_ld_bytes,
                                                                                 const unsigned int                 i_valid_rows,
                                                                                 const unsigned int                 i_k_count,
                                                                                 const unsigned int                 i_dst_start )
{
  /* 16 rows of up to 4 consecutive FP32: register i_dst_start+o, lane l holds row o+4*l, afterwards
   * four in-lane 4x4 transposes leave value k of all 16 rows in register i_dst_start+k */
  unsigned int l_lane = 0, l_o = 0;

  for ( l_lane = 0; l_lane < 4; ++l_lane ) {
    unsigned int l_mask_reg = 4 + l_lane;
    if ( i_k_count < 4 ) {
      /* the preset lane masks cover 4 values; a k-remainder needs a narrower one to stay in bounds */
      libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_MOVQ, i_gp_reg_mapping->gp_reg_help_2,
                                       (long long)((1 << i_k_count) - 1) << (4*l_lane) );
      libxsmm_x86_instruction_mask_move( io_generated_code, LIBXSMM_X86_INSTR_KMOVW_GPR_LD, i_gp_reg_mapping->gp_reg_help_2, 3 );
      l_mask_reg = 3;
    }
    for ( l_o = 0; l_o < 4; ++l_o ) {
      const unsigned int l_row = l_o + 4*l_lane;
      if ( l_row < i_valid_rows ) {
        libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, LIBXSMM_X86_INSTR_VMOVUPS,
                                          i_gp_reg_base, LIBXSMM_X86_GP_REG_UNDEF, 0,
                                          (int)(i_offset + (l_row * i_ld_bytes) - (16 * l_lane)), 'z',
                                          i_dst_start + l_o, l_mask_reg, (l_lane == 0) ? 1 : 0, 0 );
      } else if ( l_lane == 0 ) {
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPXORD, 'z',
                                                  i_dst_start + l_o, i_dst_start + l_o, i_dst_start + l_o );
      }
    }
  }

  libxsmm_generator_transform_four_4x4_32bit_norm_to_normt_avx512( io_generated_code, 'z', i_dst_start, 24 );
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_ace_hpc_load_trans_64bit( libxsmm_generated_code*            io_generated_code,
                                                                                 const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                 const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                 const unsigned int                 i_gp_reg_base,
                                                                                 const long long                    i_offset,
                                                                                 const long long                    i_ld_bytes,
                                                                                 const unsigned int                 i_valid_rows,
                                                                                 const unsigned int                 i_k_count,
                                                                                 const unsigned int                 i_dst_k0,
                                                                                 const unsigned int                 i_dst_k1 )
{
  /* 8 rows of up to 2 consecutive FP64: register 28+o, lane l holds row o+2*l, afterwards
   * an in-lane 2x2 transpose (unpack lo/hi) gathers value k of all 8 rows */
  const unsigned int l_tmp[2] = { 28, 29 };
  unsigned int l_lane = 0, l_o = 0;

  if ( i_valid_rows == 0 ) {
    libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPXORD, 'z', i_dst_k0, i_dst_k0, i_dst_k0 );
    if ( i_k_count > 1 ) {
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPXORD, 'z', i_dst_k1, i_dst_k1, i_dst_k1 );
    }
    return;
  }

  for ( l_lane = 0; l_lane < 4; ++l_lane ) {
    unsigned int l_mask_reg = 4 + l_lane;
    if ( i_k_count < 2 ) {
      libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_MOVQ, i_gp_reg_mapping->gp_reg_help_2,
                                       (long long)((1 << i_k_count) - 1) << (2*l_lane) );
      libxsmm_x86_instruction_mask_move( io_generated_code, LIBXSMM_X86_INSTR_KMOVW_GPR_LD, i_gp_reg_mapping->gp_reg_help_2, 3 );
      l_mask_reg = 3;
    }
    for ( l_o = 0; l_o < 2; ++l_o ) {
      const unsigned int l_row = l_o + 2*l_lane;
      if ( l_row < i_valid_rows ) {
        libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, LIBXSMM_X86_INSTR_VMOVUPD,
                                          i_gp_reg_base, LIBXSMM_X86_GP_REG_UNDEF, 0,
                                          (int)(i_offset + (l_row * i_ld_bytes) - (16 * l_lane)), 'z',
                                          l_tmp[l_o], l_mask_reg, (l_lane == 0) ? 1 : 0, 0 );
      } else if ( l_lane == 0 ) {
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPXORD, 'z', l_tmp[l_o], l_tmp[l_o], l_tmp[l_o] );
      }
    }
  }

  /* operand order (src0 = ModRM.rm, src1 = vvvv): dst = { tmp0[k], tmp1[k] } per lane */
  libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VUNPCKLPD, 'z', l_tmp[1], l_tmp[0], i_dst_k0 );
  if ( i_k_count > 1 ) {
    libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VUNPCKHPD, 'z', l_tmp[1], l_tmp[0], i_dst_k1 );
  }
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_ace_hpc( libxsmm_generated_code*            io_generated_code,
                                                                           const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                           const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                           const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                           const unsigned int                 i_m_blocking,
                                                                           const unsigned int                 i_n_blocking,
                                                                           const unsigned int                 i_k_blocking )
{
  /* TOP1PS: tile = 16 columns (rows of the tile, B in ModRM.rm) x 16 FP32 rows of C (A in vvvv).
   * TOP1PD: tile = 16 columns (B as even-aligned zmm pair) x 8 FP64 rows of C. */
  const unsigned int l_is_f64 = ( LIBXSMM_DATATYPE_F64 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) ) ? 1 : 0;
  const unsigned int l_m_per_tile = (l_is_f64 != 0) ? 8 : 16;
  const unsigned int l_m_tiles = LIBXSMM_UPDIV( i_m_blocking, l_m_per_tile );
  const unsigned int l_n_tiles = LIBXSMM_UPDIV( i_n_blocking, 16 );
  const unsigned int l_m_rem = i_m_blocking % l_m_per_tile;
  const unsigned int l_n_rem = i_n_blocking % 16;
  const unsigned int l_a_trans = ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) != 0 ) ? 1 : 0;
  const unsigned int l_b_trans = ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) != 0 ) ? 1 : 0;
  const long long l_size = (long long)i_micro_kernel_config->datatype_size_in;
  const long long l_lda_bytes = (long long)i_xgemm_desc->lda * l_size;
  const long long l_ldb_bytes = (long long)i_xgemm_desc->ldb * l_size;
  /* k-values per inline transpose: one 128-bit lane of a row */
  const unsigned int l_k_chunk = (l_is_f64 != 0) ? 2 : 4;
  const unsigned int l_ld_instr = (l_is_f64 != 0) ? LIBXSMM_X86_INSTR_VMOVUPD : LIBXSMM_X86_INSTR_VMOVUPS;
  const unsigned int l_compute_instr = (l_is_f64 != 0) ? LIBXSMM_X86_INSTR_TOP1PD : LIBXSMM_X86_INSTR_TOP1PS;
  unsigned int l_k_done = 0, l_k_count = 0;
  unsigned int l_m, l_n, l_k;

  if ( (l_m_tiles * l_n_tiles > 8) || (l_m_tiles > 4) || (l_n_tiles > 4) ) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_REG_BLOCK );
    return;
  }

  for ( l_k_done = 0; l_k_done < i_k_blocking; l_k_done += l_k_count ) {
    const unsigned int l_needs_trans = ( (l_a_trans != 0) || (l_b_trans == 0) ) ? 1 : 0;
    unsigned int l_k_rem;
    l_k_count = LIBXSMM_MIN( l_k_chunk, i_k_blocking - l_k_done );
    l_k_rem = ( (l_k_count < l_k_chunk) && (l_needs_trans != 0) ) ? 1 : 0;

    if ( l_k_rem != 0 ) {
      libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_2 );
    }

    /* B in column-major: transpose 16 columns into one register per k */
    if ( l_b_trans == 0 ) {
      for ( l_n = 0; l_n < l_n_tiles; ++l_n ) {
        const unsigned int l_valid = ( (l_n == l_n_tiles - 1) && (l_n_rem != 0) ) ? l_n_rem : 16;
        if ( l_is_f64 == 0 ) {
          libxsmm_generator_gemm_avx512_ace_hpc_load_trans_32bit( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_gp_reg_mapping->gp_reg_b,
                                                                  (long long)l_n * 16 * l_ldb_bytes, l_ldb_bytes, l_valid, l_k_count, 16 + 4*l_n );
        } else {
          unsigned int l_h;
          for ( l_h = 0; l_h < 2; ++l_h ) {
            const unsigned int l_valid_h = ( l_valid > 8*l_h ) ? LIBXSMM_MIN( 8, l_valid - 8*l_h ) : 0;
            libxsmm_generator_gemm_avx512_ace_hpc_load_trans_64bit( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_gp_reg_mapping->gp_reg_b,
                                                                    (long long)(16*l_n + 8*l_h) * l_ldb_bytes, l_ldb_bytes, l_valid_h, l_k_count,
                                                                    16 + 4*l_n + l_h, 16 + 4*l_n + 2 + l_h );
          }
        }
      }
    }

    /* A in row-major (transposed): transpose the rows of each m-tile into one register per k */
    if ( l_a_trans != 0 ) {
      for ( l_m = 0; l_m < l_m_tiles; ++l_m ) {
        const unsigned int l_valid = ( (l_m == l_m_tiles - 1) && (l_m_rem != 0) ) ? l_m_rem : l_m_per_tile;
        if ( l_is_f64 == 0 ) {
          libxsmm_generator_gemm_avx512_ace_hpc_load_trans_32bit( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_gp_reg_mapping->gp_reg_a,
                                                                  (long long)l_m * 16 * l_lda_bytes, l_lda_bytes, l_valid, l_k_count, 4*l_m );
        } else {
          libxsmm_generator_gemm_avx512_ace_hpc_load_trans_64bit( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_gp_reg_mapping->gp_reg_a,
                                                                  (long long)l_m * 8 * l_lda_bytes, l_lda_bytes, l_valid, l_k_count, 2*l_m, 2*l_m + 1 );
        }
      }
    }

    if ( l_k_rem != 0 ) {
      libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_2 );
    }

    for ( l_k = 0; l_k < l_k_count; ++l_k ) {
      /* A in column-major: a column of A is contiguous */
      if ( l_a_trans == 0 ) {
        for ( l_m = 0; l_m < l_m_tiles; ++l_m ) {
          libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, l_ld_instr,
                                            i_gp_reg_mapping->gp_reg_a, LIBXSMM_X86_GP_REG_UNDEF, 0,
                                            (int)((l_k * l_lda_bytes) + (l_m * 64)), 'z',
                                            (l_k % 2)*4 + l_m, (l_m == l_m_tiles - 1) ? i_micro_kernel_config->use_masking_a_c : 0, 1, 0 );
        }
      }
      /* B in row-major (transposed): a row of B is contiguous */
      if ( l_b_trans != 0 ) {
        for ( l_n = 0; l_n < l_n_tiles; ++l_n ) {
          const unsigned int l_valid = ( (l_n == l_n_tiles - 1) && (l_n_rem != 0) ) ? l_n_rem : 16;
          if ( l_is_f64 == 0 ) {
            libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, l_ld_instr,
                                              i_gp_reg_mapping->gp_reg_b, LIBXSMM_X86_GP_REG_UNDEF, 0,
                                              (int)((l_k * l_ldb_bytes) + (l_n * 64)), 'z',
                                              16 + (l_k % 2)*4 + l_n, (l_valid < 16) ? 2 : 0, 1, 0 );
          } else {
            unsigned int l_h;
            for ( l_h = 0; l_h < 2; ++l_h ) {
              const unsigned int l_valid_h = ( l_valid > 8*l_h ) ? LIBXSMM_MIN( 8, l_valid - 8*l_h ) : 0;
              if ( l_valid_h == 0 ) {
                libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPXORD, 'z',
                                                          16 + 2*l_n + l_h, 16 + 2*l_n + l_h, 16 + 2*l_n + l_h );
              } else {
                libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, l_ld_instr,
                                                  i_gp_reg_mapping->gp_reg_b, LIBXSMM_X86_GP_REG_UNDEF, 0,
                                                  (int)((l_k * l_ldb_bytes) + (l_n * 128) + (l_h * 64)), 'z',
                                                  16 + 2*l_n + l_h, (l_valid_h < 8) ? 2 : 0, 1, 0 );
              }
            }
          }
        }
      }
      /* rank-1 update of every tile */
      for ( l_n = 0; l_n < l_n_tiles; ++l_n ) {
        unsigned int l_b_reg;
        if ( l_b_trans != 0 ) {
          l_b_reg = (l_is_f64 != 0) ? 16 + 2*l_n : 16 + (l_k % 2)*4 + l_n;
        } else {
          l_b_reg = (l_is_f64 != 0) ? 16 + 4*l_n + 2*l_k : 16 + 4*l_n + l_k;
        }
        for ( l_m = 0; l_m < l_m_tiles; ++l_m ) {
          unsigned int l_a_reg;
          if ( l_a_trans != 0 ) {
            l_a_reg = (l_is_f64 != 0) ? 2*l_m + l_k : 4*l_m + l_k;
          } else {
            l_a_reg = (l_k % 2)*4 + l_m;
          }
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, l_compute_instr, 'z',
                                                    l_b_reg, l_a_reg, l_m + (l_n * l_m_tiles) );
        }
      }
    }

    /* advance A and B by the consumed k */
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_a,
                                     (l_a_trans != 0) ? (long long)l_k_count * l_size : (long long)l_k_count * l_lda_bytes );
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_b,
                                     (l_b_trans != 0) ? (long long)l_k_count * l_ldb_bytes : (long long)l_k_count * l_size );
  }
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_ace_mxfp8_mxfp4( libxsmm_generated_code*            io_generated_code,
                                                                             const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                             const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                             const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                             const unsigned int                 i_m_blocking,
                                                                             const unsigned int                 i_n_blocking )
{
  unsigned int l_n;
  unsigned int l_k;
  /* m per reg */
  unsigned int l_m_per_reg = 16;
  /* n per reg */
  unsigned int l_n_per_reg = 16;
  /* deriving register blocking from kernel config */
  unsigned int l_m_blocking = ( i_m_blocking % l_m_per_reg == 0 ) ? i_m_blocking/l_m_per_reg : (i_m_blocking/l_m_per_reg)+1;
  unsigned int l_n_blocking = ( i_n_blocking % l_n_per_reg == 0 ) ? i_n_blocking/l_n_per_reg : (i_n_blocking/l_n_per_reg)+1;
  unsigned int l_use_m_masking = ( i_m_blocking % l_m_per_reg == 0 ) ? 0 : i_m_blocking % l_m_per_reg;
  unsigned int l_use_n_masking = ( i_n_blocking % l_n_per_reg == 0 ) ? 0 : i_n_blocking % l_n_per_reg;
  /* start register of accumulator */
  unsigned int l_a_start = 0;
  unsigned int l_a_mult = 1;
  unsigned int l_b_start = 16;
  unsigned int l_is_Amxfp8_Bmxfp8_gemm = libxsmm_x86_is_Amx8_Bmx8_gemm(i_xgemm_desc);
  /* k packing factor for VNNI */
  unsigned int l_k_pack_factor = (l_is_Amxfp8_Bmxfp8_gemm != 0) ? 4 : 8;
  unsigned int l_k_bound = libxsmm_generator_gemm_mx_block_size( i_xgemm_desc );
  libxsmm_loop_label_tracker l_loop_label_tracker;
  libxsmm_reset_loop_label_tracker( &l_loop_label_tracker );

  /* Load MX scale factors into BSR0 */
  libxsmm_generator_gemm_avx512_microkernel_ace_load_bsr( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config,
                                                            i_xgemm_desc, i_m_blocking, i_n_blocking );

  for ( l_k = 0; l_k < l_k_bound; l_k+=l_k_pack_factor ) {
    /* load A */
    libxsmm_generator_gemm_avx512_microkernel_load_A_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                            l_m_blocking, 0, l_m_blocking, /*l_a_start + 8 + (l_k/2 + l_m_blocking)%8*/ (l_a_start + l_k/2)%8+8, 0, l_use_m_masking );
    /* load B and compute in groups of 2 and 4 */
    for ( l_n = 0; l_n < l_n_blocking; l_n++ ) {
      libxsmm_generator_gemm_avx512_microkernel_load_B_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                              l_n_blocking, l_n, l_n+1, l_b_start + (2*(l_k/l_k_pack_factor))%8, 0, l_use_n_masking );

      libxsmm_generator_gemm_avx512_microkernel_compute_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                               l_m_blocking, 0, l_m_blocking, l_n_blocking, l_n, l_n+1, /*l_a_start + 8 + (l_k/2 + l_m_blocking)%8*/ (l_a_start + l_k/2)%8+8, l_b_start + (2*(l_k/l_k_pack_factor))%8, l_a_mult );
    }
  }
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_ace_mxfp4_via_mxfp8( libxsmm_generated_code*            io_generated_code,
                                                                                         const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                         const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                         const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                         const unsigned int                 i_m_blocking,
                                                                                         const unsigned int                 i_n_blocking )
{
  unsigned int l_m;
  unsigned int l_n;
  unsigned int l_k;
  /* m per reg */
  unsigned int l_m_per_reg = 16;
  /* n per reg */
  unsigned int l_n_per_reg = 16;
  /* deriving register blocking from kernel config */
  unsigned int l_m_blocking = ( i_m_blocking % l_m_per_reg == 0 ) ? i_m_blocking/l_m_per_reg : (i_m_blocking/l_m_per_reg)+1;
  unsigned int l_n_blocking = ( i_n_blocking % l_n_per_reg == 0 ) ? i_n_blocking/l_n_per_reg : (i_n_blocking/l_n_per_reg)+1;
  unsigned int l_use_m_masking = ( i_m_blocking % l_m_per_reg == 0 ) ? 0 : i_m_blocking % l_m_per_reg;
  unsigned int l_use_n_masking = ( i_n_blocking % l_n_per_reg == 0 ) ? 0 : i_n_blocking % l_n_per_reg;
  /* start register of accumulator */
  unsigned int l_a_start = 0;
  unsigned int l_a_mult = 1;
  unsigned int l_b_start = 16;
  /* k packing factor for VNNI */
  unsigned int l_k_pack_factor = 4; /* we emulate via MXFP8 */
  unsigned int l_lut_vreg = 31;
  libxsmm_loop_label_tracker l_loop_label_tracker;
  libxsmm_reset_loop_label_tracker( &l_loop_label_tracker );

  /* Load MX scale factors into BSR0 */
  libxsmm_generator_gemm_avx512_microkernel_ace_load_bsr( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config,
                                                          i_xgemm_desc, i_m_blocking, i_n_blocking );

  for ( l_k = 0; l_k < 32; l_k+=l_k_pack_factor ) {
    /* load A */
    if (l_k % 8 == 0) {
      libxsmm_generator_gemm_avx512_microkernel_load_A_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                              l_m_blocking, 0, l_m_blocking, (l_a_start + l_k)%8+8, 0, l_use_m_masking );
      /* Convert mxfp4 values to bf8 values for current and next K iteration*/
      for (l_m = 0; l_m < l_m_blocking; l_m++) {
        libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSRAW_I, i_micro_kernel_config->vector_name, (l_a_start + l_k)%8 + 8 + l_m, (l_a_start + l_k)%8 + 8 + l_m + l_k_pack_factor, 4);
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMB, i_micro_kernel_config->vector_name, l_lut_vreg, (l_a_start + l_k)%8 + 8 + l_m, (l_a_start + l_k)%8 + 8 + l_m);
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMB, i_micro_kernel_config->vector_name, l_lut_vreg, (l_a_start + l_k)%8 + 8 + l_m + l_k_pack_factor, (l_a_start + l_k)%8 + 8 + l_m + l_k_pack_factor);
      }
    }

    /* load B and compute in groups of 2 and 4 */
    for ( l_n = 0; l_n < l_n_blocking; l_n++ ) {
      if (l_k % 8 == 0) {
        libxsmm_generator_gemm_avx512_microkernel_load_B_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                                l_n_blocking, l_n, l_n+1, l_b_start + (2*(l_k/l_k_pack_factor))%8, 0, l_use_n_masking );
        /* Convert mxfp4 values to bf8 values for current and next K iteration.
         * The "next-K" register must be placed at the B-base stride (2, matching the
         * (2*(l_k/l_k_pack_factor))%8 advance) ahead of the current register, so that
         * the compute_ace call of the following l_k iteration reads it back. Using
         * l_n_blocking here is only correct when l_n_blocking == 2 and breaks for
         * partial n-blocks (e.g. n%32 == 16 -> l_n_blocking == 1). */
        libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSRAW_I, i_micro_kernel_config->vector_name, l_b_start + (2*(l_k/l_k_pack_factor))%8 + l_n, l_b_start + (2*(l_k/l_k_pack_factor))%8 + l_n + 2, 4);
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMB, i_micro_kernel_config->vector_name, l_lut_vreg, l_b_start + (2*(l_k/l_k_pack_factor))%8 + l_n, l_b_start + (2*(l_k/l_k_pack_factor))%8 + l_n);
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMB, i_micro_kernel_config->vector_name, l_lut_vreg, l_b_start + (2*(l_k/l_k_pack_factor))%8 + l_n + 2, l_b_start + (2*(l_k/l_k_pack_factor))%8 + l_n + 2);

      }
      libxsmm_generator_gemm_avx512_microkernel_compute_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                               l_m_blocking, 0, l_m_blocking, l_n_blocking, l_n, l_n+1, (l_a_start + l_k)%8 + 8, l_b_start + (2*(l_k/l_k_pack_factor))%8, l_a_mult );
    }
  }
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_ace_mxfp6_via_mxfp8( libxsmm_generated_code*            io_generated_code,
                                                                                         const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                         const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                         const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                         const unsigned int                 i_m_blocking,
                                                                                         const unsigned int                 i_n_blocking )
{
  unsigned int l_m;
  unsigned int l_n;
  unsigned int l_k;
  /* m per reg */
  unsigned int l_m_per_reg = 16;
  /* n per reg */
  unsigned int l_n_per_reg = 16;
  /* deriving register blocking from kernel config */
  unsigned int l_m_blocking = ( i_m_blocking % l_m_per_reg == 0 ) ? i_m_blocking/l_m_per_reg : (i_m_blocking/l_m_per_reg)+1;
  unsigned int l_n_blocking = ( i_n_blocking % l_n_per_reg == 0 ) ? i_n_blocking/l_n_per_reg : (i_n_blocking/l_n_per_reg)+1;
  unsigned int l_use_m_masking = ( i_m_blocking % l_m_per_reg == 0 ) ? 0 : i_m_blocking % l_m_per_reg;
  unsigned int l_use_n_masking = ( i_n_blocking % l_n_per_reg == 0 ) ? 0 : i_n_blocking % l_n_per_reg;
  /* start register of accumulator */
  unsigned int l_a_start = 8;
  unsigned int l_a_mult = 1;
  unsigned int l_b_start = 16;
  /* k packing factor for VNNI (A_PREC_RAW so mixed MXBF6/MXHF6 also yields 4, not the
   * UNSUPPORTED->1 that AB_COMMON_PREC returns for mixed operands) */
  unsigned int l_k_pack_factor = libxsmm_cpuid_dot_pack_factor( (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_A_PREC_RAW( i_xgemm_desc->datatype) );
  /* Per-operand fp6->hf8 LUT: A uses zmm29, B uses zmm7. For pure MXFP6 both hold the
   * same table; for mixed MXBF6/MXHF6 they hold the A- and B-operand tables respectively. */
  unsigned int l_lut_fp6fp8_a_vreg = 29;
  unsigned int l_lut_fp6fp8_b_vreg = 7;
  unsigned int l_lut_mshift_vreg = 30;
  unsigned int l_lut_unpack_vreg = 31;
  libxsmm_loop_label_tracker l_loop_label_tracker;
  libxsmm_reset_loop_label_tracker( &l_loop_label_tracker );

  /* Load MX scale factors into BSR0 */
  libxsmm_generator_gemm_avx512_microkernel_ace_load_bsr( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config,
                                                            i_xgemm_desc, i_m_blocking, i_n_blocking );

  for ( l_k = 0; l_k < 32; l_k+=l_k_pack_factor ) {
    /* load A */
    libxsmm_generator_gemm_avx512_microkernel_load_A_ace_fp6( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                                l_m_blocking, 0, l_m_blocking, l_a_start + l_k%8, 0, l_use_m_masking );

    /* Convert 64 fp6 values to 64 hf8 values for current and next K iteration*/
    for (l_m = 0; l_m < l_m_blocking; l_m++) {
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMB, i_micro_kernel_config->vector_name, l_a_start + l_k%8 + l_m, l_lut_unpack_vreg, l_a_start + l_k%8 + l_m);
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPMULTISHIFTQB, i_micro_kernel_config->vector_name, l_a_start + l_k%8 + l_m, l_lut_mshift_vreg, l_a_start + l_k%8 + l_m);
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMB, i_micro_kernel_config->vector_name, l_lut_fp6fp8_a_vreg, l_a_start + l_k%8 + l_m, l_a_start + l_k%8 + l_m);
    }

    /* load B and compute in groups of 2 and 4 */
    for ( l_n = 0; l_n < l_n_blocking; l_n++ ) {
      libxsmm_generator_gemm_avx512_microkernel_load_B_ace_fp6( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                                  l_n_blocking, l_n, l_n+1, l_b_start + (l_k/2)%4, 0, l_use_n_masking );
      /* Convert 64 fp6 values to 64 hf8 values for current and next K iteration*/
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMB, i_micro_kernel_config->vector_name, l_b_start + (l_k/2)%4 + l_n, l_lut_unpack_vreg, l_b_start + (l_k/2)%4 + l_n);
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPMULTISHIFTQB, i_micro_kernel_config->vector_name, l_b_start + (l_k/2)%4 + l_n, l_lut_mshift_vreg, l_b_start + (l_k/2)%4 + l_n);
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMB, i_micro_kernel_config->vector_name, l_lut_fp6fp8_b_vreg, l_b_start + (l_k/2)%4 + l_n, l_b_start + (l_k/2)%4 + l_n);

      libxsmm_generator_gemm_avx512_microkernel_compute_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                               l_m_blocking, 0, l_m_blocking, l_n_blocking, l_n, l_n+1, l_a_start + l_k%8, l_b_start + (l_k/2)%4, l_a_mult );
    }
  }
}



LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_ace_unrollk4( libxsmm_generated_code*            io_generated_code,
                                                                                  const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                  const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                  const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                  const unsigned int                 i_m_blocking,
                                                                                  const unsigned int                 i_n_blocking )
{
  unsigned int l_m;
  unsigned int l_n;
  unsigned int l_k;
  /* m per reg */
  unsigned int l_m_per_reg = 16;
  /* n per reg */
  unsigned int l_n_per_reg = 16;
  /* deriving register blocking from kernel config */
  unsigned int l_m_blocking = ( i_m_blocking % l_m_per_reg == 0 ) ? i_m_blocking/l_m_per_reg : (i_m_blocking/l_m_per_reg)+1;
  unsigned int l_n_blocking = ( i_n_blocking % l_n_per_reg == 0 ) ? i_n_blocking/l_n_per_reg : (i_n_blocking/l_n_per_reg)+1;
  unsigned int l_use_m_masking = ( i_m_blocking % l_m_per_reg == 0 ) ? 0 : i_m_blocking % l_m_per_reg;
  unsigned int l_use_n_masking = ( i_n_blocking % l_n_per_reg == 0 ) ? 0 : i_n_blocking % l_n_per_reg;
  /* start register of accumulator */
  unsigned int l_a_start = 0;
  unsigned int l_a_mult = 1;
  unsigned int l_b_start = ( (l_n_blocking > 2) && (l_m_blocking <= 2) ) ? 8 : 16;
  /* k packing factor for VNNI */
  unsigned int l_k_pack_factor = libxsmm_cpuid_dot_pack_factor( (libxsmm_datatype)((libxsmm_x86_is_mixed_fp8_gemm( i_xgemm_desc ) != 0) ? LIBXSMM_GEMM_GETENUM_A_PREC_RAW( i_xgemm_desc->datatype) : LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype)) );

#if 1
  LIBXSMM_UNUSED( l_m );
  for ( l_k = 0; l_k < l_k_pack_factor*4; l_k+=l_k_pack_factor ) {
    /* load A */
    libxsmm_generator_gemm_avx512_microkernel_load_A_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                            l_m_blocking, 0, l_m_blocking, l_a_start + l_k, 24, l_use_m_masking );

    /* load B and compute in groups of 2 and 4 */
    for ( l_n = 0; l_n < l_n_blocking; l_n++ ) {
      libxsmm_generator_gemm_avx512_microkernel_load_B_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                              l_n_blocking, l_n, l_n+1, l_b_start + 2*(l_k/l_k_pack_factor), 24, l_use_n_masking );

      libxsmm_generator_gemm_avx512_microkernel_compute_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                               l_m_blocking, 0, l_m_blocking, l_n_blocking, l_n, l_n+1, l_a_start + l_k, l_b_start + 2*(l_k/l_k_pack_factor), l_a_mult );
    }
  }
#else
  for ( l_k = 0; l_k < l_k_pack_factor*4; l_k+=l_k_pack_factor ) {
    /* load A */
    libxsmm_generator_gemm_avx512_microkernel_load_A_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                            l_m_blocking, 0, l_m_blocking, l_a_start + l_k, 24, l_use_m_masking );
  }
  /* load B and compute in groups of 2 and 4 */
  for ( l_k = 0; l_k < l_k_pack_factor*4; l_k+=l_k_pack_factor ) {
    for ( l_n = 0; l_n < l_n_blocking; l_n++ ) {
      libxsmm_generator_gemm_avx512_microkernel_load_B_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                              l_n_blocking, l_n, l_n+1, l_b_start + 2*(l_k/l_k_pack_factor), 24, l_use_n_masking );
    }
  }
  for ( l_n = 0; l_n < l_n_blocking; l_n++ ) {
    for ( l_m = 0; l_m < l_m_blocking; l_m++ ) {
      for ( l_k = 0; l_k < l_k_pack_factor*4; l_k+=l_k_pack_factor ) {
        libxsmm_generator_gemm_avx512_microkernel_compute_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                                 l_m_blocking, l_m, l_m+1, l_n_blocking, l_n, l_n+1, l_a_start + l_k, l_b_start + 2*(l_k/l_k_pack_factor), l_a_mult );

      }
    }
  }
#endif
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_ace_unrollk4_inline_trans( libxsmm_generated_code*            io_generated_code,
                                                                                               const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                               const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                               const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                               const unsigned int                 i_m_blocking,
                                                                                               const unsigned int                 i_n_blocking )
{
  unsigned int l_m;
  unsigned int l_n;
  unsigned int l_k;
  /* m per reg */
  unsigned int l_m_per_reg = 16;
  /* n per reg */
  unsigned int l_n_per_reg = 16;
  /* deriving register blocking from kernel config */
  unsigned int l_m_blocking = ( i_m_blocking % l_m_per_reg == 0 ) ? i_m_blocking/l_m_per_reg : (i_m_blocking/l_m_per_reg)+1;
  unsigned int l_n_blocking = ( i_n_blocking % l_n_per_reg == 0 ) ? i_n_blocking/l_n_per_reg : (i_n_blocking/l_n_per_reg)+1;
  unsigned int l_m_sub_blocking[2] = { 0 };
  unsigned int l_m_inc = 0;
  unsigned int l_use_m_masking = ( i_m_blocking % l_m_per_reg == 0 ) ? 0 : i_m_blocking % l_m_per_reg;
  unsigned int l_use_n_masking = ( i_n_blocking % l_n_per_reg == 0 ) ? 0 : i_n_blocking % l_n_per_reg;
  /* trans */
  unsigned int l_a_trans = ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) != 0);
  unsigned int l_b_trans = ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_B) == 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) != 0);
  /* start register of accumulator */
  unsigned int l_a_start = 0;
  unsigned int l_a_mult = (l_a_trans != 0) ? 4 : 1;
  unsigned int l_b_start = ( (l_n_blocking > 2) && (l_m_blocking <= 2) ) ? 8 : 16;
  /* k packing factor for VNNI */
  unsigned int l_k_pack_factor = libxsmm_cpuid_dot_pack_factor( (libxsmm_datatype)((libxsmm_x86_is_mixed_fp8_gemm( i_xgemm_desc ) != 0) ? LIBXSMM_GEMM_GETENUM_A_PREC_RAW( i_xgemm_desc->datatype) : LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype)) );

  /* compute m sub blockings */
  if ( l_a_trans != 0 ) {
    if ( l_m_blocking <= 2 ) {
      l_m_sub_blocking[0] = LIBXSMM_MIN(2, l_m_blocking);
      l_m_sub_blocking[1] = LIBXSMM_MAX(0, LIBXSMM_MIN(2, l_m_blocking-2));
    } else {
      l_m_sub_blocking[0] = 1;
      l_m_sub_blocking[1] = 1;
    }
  } else {
    l_m_sub_blocking[0] = l_m_blocking;
    l_m_sub_blocking[1] = 0;
  }

  l_m_inc = l_m_sub_blocking[0];
  for ( l_m = 0; l_m < l_m_blocking; l_m+=l_m_inc ) {
    /* NORM / VNNI x NORM case */
    if ( (l_a_trans == 0) && (l_b_trans == 0) ) {
      if ( l_m == 0 ) {
        libxsmm_generator_gemm_avx512_microkernel_load_B_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                                l_n_blocking, 0, l_n_blocking, l_b_start, 24, l_use_n_masking );
      }

      for ( l_k = 0; l_k < l_k_pack_factor*4; l_k+=l_k_pack_factor ) {
        for ( l_n = 0; l_n < l_n_blocking; l_n++ ) {
          unsigned int l_a_reg = (l_a_trans != 0) ? l_a_start + l_k/l_k_pack_factor : l_a_start + (l_m_blocking*l_k/l_k_pack_factor);
          unsigned int l_b_reg = (l_b_trans != 0) ? l_b_start + 2*(l_k/l_k_pack_factor) : (l_b_start-l_n) + l_k/l_k_pack_factor + l_n*4;
          if ( l_n == 0 ) {
            libxsmm_generator_gemm_avx512_microkernel_load_A_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                                    l_m_blocking, l_m, l_m+l_m_inc, l_a_start + (l_m_blocking*l_k/l_k_pack_factor), 24, l_use_m_masking );

          }

          libxsmm_generator_gemm_avx512_microkernel_compute_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                                   l_m_blocking, l_m, l_m+l_m_inc, l_n_blocking, l_n, l_n+1, l_a_reg, l_b_reg, l_a_mult );
        }
      }
    /* TRANS x NORM case */
    } else if ( (l_a_trans != 0) && (l_b_trans == 0) ) {
      libxsmm_generator_gemm_avx512_microkernel_load_A_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                            l_m_blocking, l_m, l_m+l_m_inc, l_a_start, 24, l_use_m_masking );

      if ( l_m == 0 ) {
        for ( l_n = 0; l_n < l_n_blocking; l_n++ ) {
          libxsmm_generator_gemm_avx512_microkernel_load_B_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                                  l_n_blocking, l_n, l_n+1, l_b_start, 24, l_use_n_masking );
          for ( l_k = 0; l_k < l_k_pack_factor*4; l_k+=l_k_pack_factor ) {
            unsigned int l_a_reg = (l_a_trans != 0) ? l_a_start + l_k/l_k_pack_factor : l_a_start + (l_m_blocking*l_k/l_k_pack_factor);
            unsigned int l_b_reg = (l_b_trans != 0) ? l_b_start + 2*(l_k/l_k_pack_factor) : (l_b_start-l_n) + l_k/l_k_pack_factor + l_n*4;

            libxsmm_generator_gemm_avx512_microkernel_compute_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                                     l_m_blocking, l_m, l_m+l_m_inc, l_n_blocking, l_n, l_n+1, l_a_reg, l_b_reg, l_a_mult );
          }
        }
      } else {
        for ( l_k = 0; l_k < l_k_pack_factor*4; l_k+=l_k_pack_factor ) {
          for ( l_n = 0; l_n < l_n_blocking; l_n++ ) {
            unsigned int l_a_reg = (l_a_trans != 0) ? l_a_start + l_k/l_k_pack_factor : l_a_start + (l_m_blocking*l_k/l_k_pack_factor);
            unsigned int l_b_reg = (l_b_trans != 0) ? l_b_start + 2*(l_k/l_k_pack_factor) : (l_b_start-l_n) + l_k/l_k_pack_factor + l_n*4;

            libxsmm_generator_gemm_avx512_microkernel_compute_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                                     l_m_blocking, l_m, l_m+l_m_inc, l_n_blocking, l_n, l_n+1, l_a_reg, l_b_reg, l_a_mult );
          }
        }
      }
    /* NORM x TRANS case */
    } else if ( (l_a_trans == 0) && (l_b_trans != 0) ) {
      for ( l_k = 0; l_k < l_k_pack_factor*4; l_k+=l_k_pack_factor ) {
        if ( l_m == 0 ) {
          libxsmm_generator_gemm_avx512_microkernel_load_B_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                                  l_n_blocking, 0, l_n_blocking, l_b_start + 2*(l_k/l_k_pack_factor), 24, l_use_n_masking );
        }
        for ( l_n = 0; l_n < l_n_blocking; l_n++ ) {
          unsigned int l_a_reg = (l_a_trans != 0) ? l_a_start + l_k/l_k_pack_factor : l_a_start + (l_m_blocking*l_k/l_k_pack_factor);
          unsigned int l_b_reg = (l_b_trans != 0) ? l_b_start + 2*(l_k/l_k_pack_factor) : (l_b_start-l_n) + l_k/l_k_pack_factor + l_n*4;
          /* load A */
          if ( l_n == 0 ) {
            libxsmm_generator_gemm_avx512_microkernel_load_A_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                                    l_m_blocking, l_m, l_m+l_m_inc, l_a_start + (l_m_blocking*l_k/l_k_pack_factor), 24, l_use_m_masking );
          }

          libxsmm_generator_gemm_avx512_microkernel_compute_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                                   l_m_blocking, l_m, l_m+l_m_inc, l_n_blocking, l_n, l_n+1, l_a_reg, l_b_reg, l_a_mult );
        }
      }
    /* TRANS x TRANS case */
    } else if ( (l_a_trans != 0) && (l_b_trans != 0) ) {
      libxsmm_generator_gemm_avx512_microkernel_load_A_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                              l_m_blocking, l_m, l_m+l_m_inc, l_a_start, 24, l_use_m_masking );

      for ( l_k = 0; l_k < l_k_pack_factor*4; l_k+=l_k_pack_factor ) {
        if ( l_m == 0 ) {
          libxsmm_generator_gemm_avx512_microkernel_load_B_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                                  l_n_blocking, 0, l_n_blocking, l_b_start + 2*(l_k/l_k_pack_factor), 24, l_use_n_masking );
        }
        for ( l_n = 0; l_n < l_n_blocking; l_n++ ) {
          unsigned int l_a_reg = (l_a_trans != 0) ? l_a_start + l_k/l_k_pack_factor : l_a_start + (l_m_blocking*l_k/l_k_pack_factor);
          unsigned int l_b_reg = (l_b_trans != 0) ? l_b_start + 2*(l_k/l_k_pack_factor) : (l_b_start-l_n) + l_k/l_k_pack_factor + l_n*4;

          libxsmm_generator_gemm_avx512_microkernel_compute_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                                   l_m_blocking, l_m, l_m+l_m_inc, l_n_blocking, l_n, l_n+1, l_a_reg, l_b_reg, l_a_mult );
        }
      }
    }

    if ( l_m != 0 ) {
      l_m_inc = l_m_sub_blocking[1];
    }
  }
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_ace_unrollk8_inline_trans( libxsmm_generated_code*            io_generated_code,
                                                                                               const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                               const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                               const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                               const unsigned int                 i_m_blocking,
                                                                                               const unsigned int                 i_n_blocking )
{
  unsigned int l_n;
  unsigned int l_k;
  /* m per reg */
  unsigned int l_m_per_reg = 16;
  /* n per reg */
  unsigned int l_n_per_reg = 16;
  /* deriving register blocking from kernel config */
  unsigned int l_m_blocking = ( i_m_blocking % l_m_per_reg == 0 ) ? i_m_blocking/l_m_per_reg : (i_m_blocking/l_m_per_reg)+1;
  unsigned int l_n_blocking = ( i_n_blocking % l_n_per_reg == 0 ) ? i_n_blocking/l_n_per_reg : (i_n_blocking/l_n_per_reg)+1;
  /* start register of accumulator */
  unsigned int l_a_start = 0;
  unsigned int l_a_mult = 1;
  unsigned int l_b_start = 16;
  /* k packing factor for VNNI */
  unsigned int l_k_pack_factor = libxsmm_cpuid_dot_pack_factor( (libxsmm_datatype)((libxsmm_x86_is_mixed_fp8_gemm( i_xgemm_desc ) != 0) ? LIBXSMM_GEMM_GETENUM_A_PREC_RAW( i_xgemm_desc->datatype) : LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype)) );

  {
    /* load B and compute in groups of 2 and 4 */
    for ( l_n = 0; l_n < l_n_blocking; l_n++ ) {
      libxsmm_generator_gemm_avx512_microkernel_load_B_k16_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                                  l_n_blocking, l_n, l_n+1, l_b_start );
    }

    for ( l_k = 0; l_k < l_k_pack_factor*8; l_k+=l_k_pack_factor ) {
      for ( l_n = 0; l_n < l_n_blocking; l_n++ ) {
        l_a_start =  ( io_generated_code->arch < LIBXSMM_X86_AVX512_ACE2 ) ? (l_m_blocking*l_k/l_k_pack_factor)%8 : (l_m_blocking*l_k/l_k_pack_factor)%12;
        /* load A */
        if ( l_n == 0 ) {
          libxsmm_generator_gemm_avx512_microkernel_load_A_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                                  l_m_blocking, 0, l_m_blocking, l_a_start, ( io_generated_code->arch < LIBXSMM_X86_AVX512_ACE2 ) ? 8 : 12, 0 );
        }

        libxsmm_generator_gemm_avx512_microkernel_compute_ace( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc,
                                                                 l_m_blocking, 0, l_m_blocking, l_n_blocking, l_n, l_n+1, l_a_start, (l_b_start-l_n) + (l_n*4) + ((l_k/(l_k_pack_factor*4))*4) + l_k/l_k_pack_factor, l_a_mult );
      }
    }
  }
}
