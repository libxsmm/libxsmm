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
#include "generator_gemm_avx512_inner_product_microkernel.h"
#include "generator_x86_instructions.h"

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_inner_product_setup( libxsmm_generated_code*       io_generated_code,
                                                                           const libxsmm_gemm_ip_config* i_cfg ) {
  if ( i_cfg->comp == LIBXSMM_GEMM_IP_COMP_BF16_CVT ) {
    /* 0xffff0000 per dword: selects the odd BF16 element as F32 */
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_MOVQ, LIBXSMM_GEMM_IP_GP_TMP, 0xffff0000LL );
    libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VPBROADCASTD_GPR, i_cfg->vname,
                                              LIBXSMM_GEMM_IP_GP_TMP, libxsmm_generator_gemm_ip_reg_const( i_cfg ) );
  } else if ( i_cfg->scale_exp != 0 ) {
    /* 0xbfff per word: clears bit 14 of the sign-extended HF8 shifted into F16 */
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_MOVQ, LIBXSMM_GEMM_IP_GP_TMP, 0xbfffbfffLL );
    libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VPBROADCASTD_GPR, i_cfg->vname,
                                              LIBXSMM_GEMM_IP_GP_TMP, libxsmm_generator_gemm_ip_reg_const( i_cfg ) );
  }
}

LIBXSMM_API_INLINE char libxsmm_generator_gemm_avx512_ip_half_vname( char i_vname ) {
  return (i_vname == 'z') ? 'y' : 'x';
}

/* kvlen FP8 elements (zero-masked K remainder) into F16 words, then as F16 pairs (VDPPHPS), as BF16 pairs
 * through F32 (VDPBF16PS) or as F32 (FMA) */
LIBXSMM_API_INLINE void libxsmm_generator_gemm_avx512_ip_load_fp8( libxsmm_generated_code* io_generated_code, const libxsmm_gemm_ip_config* i_cfg,
                                                                   unsigned int i_kind, unsigned int i_gp_base, int i_disp,
                                                                   unsigned int i_fp8, unsigned int i_reg, unsigned int i_tmp ) {
  const char l_wv = (i_cfg->comp == LIBXSMM_GEMM_IP_COMP_F16_CVT) ? libxsmm_generator_gemm_avx512_ip_half_vname( i_cfg->vname ) : i_cfg->vname;
  const char l_bv = (i_cfg->kvlen == 32) ? 'y' : 'x';
  const unsigned int l_ext = (i_fp8 == LIBXSMM_GEMM_IP_FP8_BF8) ? LIBXSMM_X86_INSTR_VPMOVZXBW : LIBXSMM_X86_INSTR_VPMOVSXBW;

  if ( (i_kind == LIBXSMM_GEMM_IP_LOAD_FULL) && (i_fp8 != LIBXSMM_GEMM_IP_FP8_HF8) && (i_cfg->kvlen >= 8) ) {
    libxsmm_x86_instruction_vec_compute_mem_1reg_mask( io_generated_code, l_ext, l_wv, i_gp_base, LIBXSMM_X86_GP_REG_UNDEF, 0, i_disp,
                                                       0, i_reg, 0, 0 );
  } else {
    if ( i_kind == LIBXSMM_GEMM_IP_LOAD_MASK ) {
      libxsmm_x86_instruction_vec_move( io_generated_code, i_cfg->arch, LIBXSMM_X86_INSTR_VMOVDQU8, i_gp_base, LIBXSMM_X86_GP_REG_UNDEF, 0, i_disp,
                                        l_bv, i_reg, LIBXSMM_GEMM_IP_MASK_K, 1, 0 );
    } else if ( i_cfg->kvlen >= 16 ) {
      libxsmm_x86_instruction_vec_move( io_generated_code, i_cfg->arch, LIBXSMM_X86_INSTR_VMOVDQU8, i_gp_base, LIBXSMM_X86_GP_REG_UNDEF, 0, i_disp,
                                        l_bv, i_reg, 0, 0, 0 );
    } else {
      /* four elements (128-bit F32) */
      libxsmm_x86_instruction_vec_move( io_generated_code, i_cfg->arch, i_cfg->i_mov4, i_gp_base, LIBXSMM_X86_GP_REG_UNDEF, 0, i_disp,
                                        'x', i_reg, 0, 0, 0 );
    }
    libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, (i_fp8 == LIBXSMM_GEMM_IP_FP8_HF8) ? LIBXSMM_X86_INSTR_VCVTNEHF82PH : l_ext,
                                              l_wv, i_reg, i_reg );
  }
  if ( i_fp8 == LIBXSMM_GEMM_IP_FP8_BF8 ) {
    libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSLLW_I, l_wv, i_reg, i_reg, 8 );
  } else if ( i_fp8 == LIBXSMM_GEMM_IP_FP8_HF8EMU ) {
    libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSLLW_I, l_wv, i_reg, i_reg, 7 );
    libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPANDD, l_wv,
                                              libxsmm_generator_gemm_ip_reg_const( i_cfg ), i_reg, i_reg );
  }

  if ( i_cfg->comp == LIBXSMM_GEMM_IP_COMP_F16_CVT ) {
    libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTPH2PS, i_cfg->vname, i_reg, i_reg );
  } else if ( i_cfg->comp == LIBXSMM_GEMM_IP_COMP_BF16_DOT ) {
    /* exact: FP8 values fit BF16; the upper half lands in the upper half of the BF16 vector */
    libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code,
      (i_cfg->vname == 'z') ? LIBXSMM_X86_INSTR_VEXTRACTI64X4 : LIBXSMM_X86_INSTR_VEXTRACTI32X4, i_cfg->vname, i_reg, i_tmp, 0x1 );
    libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTPH2PS, i_cfg->vname, i_reg, i_reg );
    libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTPH2PS, i_cfg->vname, i_tmp, i_tmp );
    libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTNE2PS2BF16, i_cfg->vname, i_reg, i_tmp, i_reg );
  }
}

/* loads A^T row or B column into its parts: as is, F16 up-converted, or as even (part 0) and odd (part 1)
 * BF16 elements in F32; the K remainder is a zero-masked load */
LIBXSMM_API_INLINE void libxsmm_generator_gemm_avx512_ip_load_parts( libxsmm_generated_code* io_generated_code, const libxsmm_gemm_ip_config* i_cfg,
                                                                     unsigned int i_kind, unsigned int i_gp_base, int i_disp, unsigned int i_fp8,
                                                                     unsigned int i_reg_even, unsigned int i_reg_odd, unsigned int i_tmp ) {
  const unsigned int l_mask = (i_kind == LIBXSMM_GEMM_IP_LOAD_MASK) ? LIBXSMM_GEMM_IP_MASK_K : 0;
  const unsigned int l_zero = (i_kind == LIBXSMM_GEMM_IP_LOAD_MASK) ? 1 : 0;

  if ( i_fp8 != LIBXSMM_GEMM_IP_FP8_NONE ) {
    libxsmm_generator_gemm_avx512_ip_load_fp8( io_generated_code, i_cfg, i_kind, i_gp_base, i_disp, i_fp8, i_reg_odd, i_tmp );
    return;
  }
  if ( i_cfg->comp == LIBXSMM_GEMM_IP_COMP_F16_CVT ) {
    if ( i_kind == LIBXSMM_GEMM_IP_LOAD_FULL ) {
      libxsmm_x86_instruction_vec_compute_mem_1reg_mask( io_generated_code, LIBXSMM_X86_INSTR_VCVTPH2PS, i_cfg->vname,
                                                         i_gp_base, LIBXSMM_X86_GP_REG_UNDEF, 0, i_disp, 0, i_reg_odd, 0, 0 );
    } else {
      /* vlen F16 elements fill half of the register */
      libxsmm_x86_instruction_vec_move( io_generated_code, i_cfg->arch, LIBXSMM_X86_INSTR_VMOVDQU16, i_gp_base, LIBXSMM_X86_GP_REG_UNDEF, 0, i_disp,
                                        (i_cfg->vname == 'z') ? 'y' : 'x', i_reg_odd, l_mask, l_zero, 0 );
      libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTPH2PS, i_cfg->vname, i_reg_odd, i_reg_odd );
    }
    return;
  }
  /* the mask of 16-bit elements needs word granularity */
  libxsmm_x86_instruction_vec_move( io_generated_code, i_cfg->arch,
                                    ((l_mask != 0) && (i_cfg->in_tsize == 2)) ? LIBXSMM_X86_INSTR_VMOVDQU16 : i_cfg->i_vmov,
                                    i_gp_base, LIBXSMM_X86_GP_REG_UNDEF, 0, i_disp, i_cfg->vname, i_reg_odd, l_mask, l_zero, 0 );
  if ( i_cfg->comp == LIBXSMM_GEMM_IP_COMP_BF16_CVT ) {
    libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSLLD_I, i_cfg->vname, i_reg_odd, i_reg_even, 16 );
    libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPANDD, i_cfg->vname,
                                              libxsmm_generator_gemm_ip_reg_const( i_cfg ), i_reg_odd, i_reg_odd );
  }
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_inner_product_kstep( libxsmm_generated_code*        io_generated_code,
                                                                           const libxsmm_gemm_ip_config*  i_cfg,
                                                                           const libxsmm_gemm_descriptor* i_xgemm_desc,
                                                                           unsigned int                   i_mb,
                                                                           unsigned int                   i_nb,
                                                                           unsigned int                   i_acc,
                                                                           int                            i_k_disp,
                                                                           unsigned int                   i_kind ) {
  const unsigned int l_last = i_cfg->parts - 1;
  const unsigned int l_tmp = libxsmm_generator_gemm_ip_reg_tmp( i_cfg, i_mb );
  unsigned int l_m, l_n, l_p;

  for ( l_m = 0; l_m < i_mb; ++l_m ) {
    libxsmm_generator_gemm_avx512_ip_load_parts( io_generated_code, i_cfg, i_kind, LIBXSMM_GEMM_IP_GP_ACUR,
                                                 (int)(l_m * i_xgemm_desc->lda * i_cfg->in_tsize) + i_k_disp, i_cfg->fp8_a,
                                                 libxsmm_generator_gemm_ip_reg_a( i_cfg, i_mb, l_m, 0 ),
                                                 libxsmm_generator_gemm_ip_reg_a( i_cfg, i_mb, l_m, l_last ), l_tmp );
  }
  for ( l_n = 0; l_n < i_nb; ++l_n ) {
    libxsmm_generator_gemm_avx512_ip_load_parts( io_generated_code, i_cfg, i_kind, LIBXSMM_GEMM_IP_GP_BCUR,
                                                 (int)(l_n * i_xgemm_desc->ldb * i_cfg->in_tsize) + i_k_disp, i_cfg->fp8_b,
                                                 libxsmm_generator_gemm_ip_reg_b( i_cfg, i_mb, 0 ),
                                                 libxsmm_generator_gemm_ip_reg_b( i_cfg, i_mb, l_last ), l_tmp );
    for ( l_m = 0; l_m < i_mb; ++l_m ) {
      for ( l_p = 0; l_p < i_cfg->parts; ++l_p ) {
        /* FMA, VDPBF16PS or VDPPHPS */
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, i_cfg->i_fma, i_cfg->vname,
                                                  libxsmm_generator_gemm_ip_reg_a( i_cfg, i_mb, l_m, l_p ),
                                                  libxsmm_generator_gemm_ip_reg_b( i_cfg, i_mb, l_p ),
                                                  i_acc + l_n * i_mb + l_m );
      }
    }
  }
}
