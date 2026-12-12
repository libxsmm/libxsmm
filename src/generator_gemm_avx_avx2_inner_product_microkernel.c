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
#include "generator_gemm_avx_avx2_inner_product_microkernel.h"
#include "generator_common_x86.h"
#include "generator_x86_instructions.h"

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx_avx2_inner_product_setup( libxsmm_generated_code*       io_generated_code,
                                                                             const libxsmm_gemm_ip_config* i_cfg ) {
  if ( i_cfg->nconst != 0 ) {
    const unsigned int l_const = libxsmm_generator_gemm_ip_reg_const( i_cfg );
    if ( i_cfg->scale_exp != 0 ) {
      /* 0xbfff per word: clears bit 14 of the sign-extended HF8 shifted into F16 */
      libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_MOVQ, LIBXSMM_GEMM_IP_GP_TMP, 0xbfffbfffLL );
      libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VMOVD_LD, 'x', LIBXSMM_GEMM_IP_GP_TMP, l_const );
      libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VPBROADCASTD, i_cfg->vname, l_const, l_const );
    } else {
      /* 0xffff0000 per dword: selects the odd BF16 element as F32 */
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPCMPEQD, i_cfg->vname, l_const, l_const, l_const );
      libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSLLD_I, i_cfg->vname, l_const, l_const, 16 );
    }
  }
}

/* a single 8- or 16-bit element, zero-extended through a general purpose register (VMOVD xmm, r32) */
LIBXSMM_API_INLINE void libxsmm_generator_gemm_avx_avx2_ip_load_gpr( libxsmm_generated_code* io_generated_code, unsigned int i_instr,
                                                                     unsigned int i_gp_base, int i_disp, unsigned int i_reg ) {
  libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_MOVQ, LIBXSMM_GEMM_IP_GP_TMP, 0 );
  libxsmm_x86_instruction_alu_mem( io_generated_code, i_instr, i_gp_base, LIBXSMM_X86_GP_REG_UNDEF, 0, i_disp, LIBXSMM_GEMM_IP_GP_TMP, 0 );
  libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VMOVD_LD, 'x', LIBXSMM_GEMM_IP_GP_TMP, i_reg );
}

/* full vector, or a chunk of i_kind bytes into the low bits of the otherwise zeroed register */
LIBXSMM_API_INLINE void libxsmm_generator_gemm_avx_avx2_ip_load( libxsmm_generated_code* io_generated_code, const libxsmm_gemm_ip_config* i_cfg,
                                                                 unsigned int i_kind, unsigned int i_gp_base, int i_disp, unsigned int i_reg ) {
  if ( (i_kind == 1) || (i_kind == 2) ) {
    libxsmm_generator_gemm_avx_avx2_ip_load_gpr( io_generated_code, (i_kind == 1) ? LIBXSMM_X86_INSTR_MOVB : LIBXSMM_X86_INSTR_MOVW,
                                                 i_gp_base, i_disp, i_reg );
  } else if ( i_kind == LIBXSMM_GEMM_IP_LOAD_FULL ) {
    libxsmm_x86_instruction_vec_move( io_generated_code, i_cfg->arch, i_cfg->i_vmov, i_gp_base, LIBXSMM_X86_GP_REG_UNDEF, 0, i_disp,
                                      i_cfg->vname, i_reg, 0, 0, 0 );
  } else {
    const unsigned int l_instr = (i_kind == 16) ? i_cfg->i_mov16 : ((i_kind == 8) ? i_cfg->i_mov8 : i_cfg->i_mov4);
    libxsmm_x86_instruction_vec_move( io_generated_code, i_cfg->arch, l_instr, i_gp_base, LIBXSMM_X86_GP_REG_UNDEF, 0, i_disp,
                                      'x', i_reg, 0, 0, 0 );
  }
}

/* AVX-NE-CONVERT loads exist for 16 and 32 bytes only */
LIBXSMM_API_INLINE unsigned int libxsmm_generator_gemm_avx_avx2_ip_use_ne( const libxsmm_gemm_ip_config* i_cfg, unsigned int i_kind ) {
  return ( (i_cfg->comp == LIBXSMM_GEMM_IP_COMP_BF16_NE) && ((i_kind == LIBXSMM_GEMM_IP_LOAD_FULL) || (i_kind == 16)) ) ? 1 : 0;
}

/* loads A^T row or B column into its parts: as is, F16 or FP8 up-converted, or as even (part 0) and odd (part 1)
 * BF16 elements in F32 */
LIBXSMM_API_INLINE void libxsmm_generator_gemm_avx_avx2_ip_load_parts( libxsmm_generated_code* io_generated_code, const libxsmm_gemm_ip_config* i_cfg,
                                                                       unsigned int i_kind, unsigned int i_gp_base, int i_disp, unsigned int i_fp8,
                                                                       unsigned int i_reg_even, unsigned int i_reg_odd ) {
  if ( i_fp8 != LIBXSMM_GEMM_IP_FP8_NONE ) {
    /* vlen FP8 elements into F16 words, then F32 */
    const unsigned int l_ext = (i_fp8 == LIBXSMM_GEMM_IP_FP8_BF8) ? LIBXSMM_X86_INSTR_VPMOVZXBW : LIBXSMM_X86_INSTR_VPMOVSXBW;
    if ( (i_kind == LIBXSMM_GEMM_IP_LOAD_FULL) || (i_kind == 8) ) {
      libxsmm_x86_instruction_vec_compute_mem_1reg_mask( io_generated_code, l_ext, 'x', i_gp_base, LIBXSMM_X86_GP_REG_UNDEF, 0, i_disp,
                                                         0, i_reg_even, 0, 0 );
    } else {
      libxsmm_generator_gemm_avx_avx2_ip_load( io_generated_code, i_cfg, i_kind, i_gp_base, i_disp, i_reg_even );
      libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, l_ext, 'x', i_reg_even, i_reg_even );
    }
    if ( i_fp8 == LIBXSMM_GEMM_IP_FP8_BF8 ) {
      libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSLLW_I, 'x', i_reg_even, i_reg_even, 8 );
    } else {
      libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSLLW_I, 'x', i_reg_even, i_reg_even, 7 );
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPANDD, 'x',
                                                libxsmm_generator_gemm_ip_reg_const( i_cfg ), i_reg_even, i_reg_even );
    }
    libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTPH2PS, i_cfg->vname, i_reg_even, i_reg_even );
    return;
  }
  if ( libxsmm_generator_gemm_avx_avx2_ip_use_ne( i_cfg, i_kind ) != 0 ) {
    const char l_vname = (i_kind == LIBXSMM_GEMM_IP_LOAD_FULL) ? i_cfg->vname : 'x';
    libxsmm_x86_instruction_unified_vec_move( io_generated_code, LIBXSMM_X86_INSTR_VCVTNEEBF162PS,
                                              i_gp_base, LIBXSMM_X86_GP_REG_UNDEF, 0, i_disp, l_vname, i_reg_even, 0, 0, 0 );
    libxsmm_x86_instruction_unified_vec_move( io_generated_code, LIBXSMM_X86_INSTR_VCVTNEOBF162PS,
                                              i_gp_base, LIBXSMM_X86_GP_REG_UNDEF, 0, i_disp, l_vname, i_reg_odd, 0, 0, 0 );
    return;
  }
  if ( i_cfg->comp == LIBXSMM_GEMM_IP_COMP_F16_CVT ) {
    /* a full k-step reads vlen F16 elements, an 8-byte chunk converts straight from memory as well */
    if ( (i_kind == LIBXSMM_GEMM_IP_LOAD_FULL) || (i_kind == 8) ) {
      libxsmm_x86_instruction_vec_compute_mem_1reg_mask( io_generated_code, LIBXSMM_X86_INSTR_VCVTPH2PS,
                                                         (i_kind == LIBXSMM_GEMM_IP_LOAD_FULL) ? i_cfg->vname : 'x',
                                                         i_gp_base, LIBXSMM_X86_GP_REG_UNDEF, 0, i_disp, 0, i_reg_even, 0, 0 );
    } else {
      libxsmm_generator_gemm_avx_avx2_ip_load( io_generated_code, i_cfg, i_kind, i_gp_base, i_disp, i_reg_even );
      libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTPH2PS, 'x', i_reg_even, i_reg_even );
    }
    return;
  }
  libxsmm_generator_gemm_avx_avx2_ip_load( io_generated_code, i_cfg, i_kind, i_gp_base, i_disp, i_reg_odd );
  if ( (i_cfg->comp == LIBXSMM_GEMM_IP_COMP_BF16_CVT) || (i_cfg->comp == LIBXSMM_GEMM_IP_COMP_BF16_NE) ) {
    libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSLLD_I, i_cfg->vname, i_reg_odd, i_reg_even, 16 );
    /* a single element has no odd part */
    if ( i_kind != 2 ) {
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPANDD, i_cfg->vname,
                                                libxsmm_generator_gemm_ip_reg_const( i_cfg ), i_reg_odd, i_reg_odd );
    }
  }
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx_avx2_inner_product_kstep( libxsmm_generated_code*        io_generated_code,
                                                                             const libxsmm_gemm_ip_config*  i_cfg,
                                                                             const libxsmm_gemm_descriptor* i_xgemm_desc,
                                                                             unsigned int                   i_mb,
                                                                             unsigned int                   i_nb,
                                                                             unsigned int                   i_acc,
                                                                             int                            i_k_disp,
                                                                             unsigned int                   i_kind ) {
  const unsigned int l_last = i_cfg->parts - 1;
  /* a single BF16 element has no odd part */
  const unsigned int l_parts = (i_kind == 2) ? 1 : i_cfg->parts;
  const unsigned int l_tmp = libxsmm_generator_gemm_ip_reg_tmp( i_cfg, i_mb );
  unsigned int l_m, l_n, l_p;

  for ( l_m = 0; l_m < i_mb; ++l_m ) {
    libxsmm_generator_gemm_avx_avx2_ip_load_parts( io_generated_code, i_cfg, i_kind, LIBXSMM_GEMM_IP_GP_ACUR,
                                                   (int)(l_m * i_xgemm_desc->lda * i_cfg->in_tsize) + i_k_disp, i_cfg->fp8_a,
                                                   libxsmm_generator_gemm_ip_reg_a( i_cfg, i_mb, l_m, 0 ),
                                                   libxsmm_generator_gemm_ip_reg_a( i_cfg, i_mb, l_m, l_last ) );
  }
  for ( l_n = 0; l_n < i_nb; ++l_n ) {
    libxsmm_generator_gemm_avx_avx2_ip_load_parts( io_generated_code, i_cfg, i_kind, LIBXSMM_GEMM_IP_GP_BCUR,
                                                   (int)(l_n * i_xgemm_desc->ldb * i_cfg->in_tsize) + i_k_disp, i_cfg->fp8_b,
                                                   libxsmm_generator_gemm_ip_reg_b( i_cfg, i_mb, 0 ),
                                                   libxsmm_generator_gemm_ip_reg_b( i_cfg, i_mb, l_last ) );
    for ( l_m = 0; l_m < i_mb; ++l_m ) {
      const unsigned int l_acc = i_acc + l_n * i_mb + l_m;
      for ( l_p = 0; l_p < l_parts; ++l_p ) {
        const unsigned int l_a = libxsmm_generator_gemm_ip_reg_a( i_cfg, i_mb, l_m, l_p );
        const unsigned int l_b = libxsmm_generator_gemm_ip_reg_b( i_cfg, i_mb, l_p );
        if ( i_cfg->has_fma != 0 ) {
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, i_cfg->i_fma, i_cfg->vname, l_a, l_b, l_acc );
        } else {
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, i_cfg->i_mul, i_cfg->vname, l_a, l_b, l_tmp );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, i_cfg->i_add, i_cfg->vname, l_tmp, l_acc, l_acc );
        }
      }
    }
  }
}
