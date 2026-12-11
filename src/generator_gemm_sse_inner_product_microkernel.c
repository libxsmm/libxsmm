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
#include "generator_gemm_sse_inner_product_microkernel.h"
#include "generator_x86_instructions.h"

LIBXSMM_API_INTERN void libxsmm_generator_gemm_sse_inner_product_setup( libxsmm_generated_code*       io_generated_code,
                                                                        const libxsmm_gemm_ip_config* i_cfg ) {
  if ( i_cfg->comp == LIBXSMM_GEMM_IP_COMP_BF16_CVT ) {
    /* 0xffff0000 per dword: selects the odd BF16 element as F32 */
    const unsigned int l_const = libxsmm_generator_gemm_ip_reg_const( i_cfg );
    libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_PCMPEQD, 'x', l_const, l_const );
    libxsmm_x86_instruction_vec_compute_1reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_PSLLD_I, 'x', l_const, 16 );
  }
}

/* full vector, or a chunk of i_kind bytes into the low bits of the otherwise zeroed register */
LIBXSMM_API_INLINE void libxsmm_generator_gemm_sse_ip_load( libxsmm_generated_code* io_generated_code, const libxsmm_gemm_ip_config* i_cfg,
                                                            unsigned int i_kind, unsigned int i_gp_base, int i_disp, unsigned int i_reg ) {
  if ( i_kind == 2 ) {
    libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_PXOR, 'x', i_reg, i_reg );
    libxsmm_x86_instruction_alu_mem( io_generated_code, LIBXSMM_X86_INSTR_MOVW, i_gp_base, LIBXSMM_X86_GP_REG_UNDEF, 0, i_disp,
                                     LIBXSMM_GEMM_IP_GP_TMP, 0 );
    libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_PINSRW, 'x', LIBXSMM_GEMM_IP_GP_TMP, i_reg, 0 );
  } else {
    const unsigned int l_instr = (i_kind == LIBXSMM_GEMM_IP_LOAD_FULL) ? i_cfg->i_vmov
                               : ((i_kind == 16) ? i_cfg->i_mov16 : ((i_kind == 8) ? i_cfg->i_mov8 : i_cfg->i_mov4));
    libxsmm_x86_instruction_vec_move( io_generated_code, i_cfg->arch, l_instr, i_gp_base, LIBXSMM_X86_GP_REG_UNDEF, 0, i_disp,
                                      'x', i_reg, 0, 0, 0 );
  }
}

/* loads A^T row or B column into its parts: as is, or as even (part 0) and odd (part 1) BF16 elements in F32 */
LIBXSMM_API_INLINE void libxsmm_generator_gemm_sse_ip_load_parts( libxsmm_generated_code* io_generated_code, const libxsmm_gemm_ip_config* i_cfg,
                                                                  unsigned int i_kind, unsigned int i_gp_base, int i_disp,
                                                                  unsigned int i_reg_even, unsigned int i_reg_odd ) {
  libxsmm_generator_gemm_sse_ip_load( io_generated_code, i_cfg, i_kind, i_gp_base, i_disp, i_reg_odd );
  if ( i_cfg->comp == LIBXSMM_GEMM_IP_COMP_BF16_CVT ) {
    libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_MOVAPS, 'x', i_reg_odd, i_reg_even );
    libxsmm_x86_instruction_vec_compute_1reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_PSLLD_I, 'x', i_reg_even, 16 );
    /* a single element has no odd part */
    if ( i_kind != 2 ) {
      libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_PAND, 'x', libxsmm_generator_gemm_ip_reg_const( i_cfg ), i_reg_odd );
    }
  }
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_sse_inner_product_kstep( libxsmm_generated_code*        io_generated_code,
                                                                        const libxsmm_gemm_ip_config*  i_cfg,
                                                                        const libxsmm_gemm_descriptor* i_xgemm_desc,
                                                                        unsigned int                   i_mb,
                                                                        unsigned int                   i_nb,
                                                                        unsigned int                   i_acc,
                                                                        int                            i_k_disp,
                                                                        unsigned int                   i_kind ) {
  const unsigned int l_last = i_cfg->parts - 1;
  const unsigned int l_parts = (i_kind == 2) ? 1 : i_cfg->parts;
  const unsigned int l_tmp = libxsmm_generator_gemm_ip_reg_tmp( i_cfg, i_mb );
  unsigned int l_m, l_n, l_p;

  for ( l_m = 0; l_m < i_mb; ++l_m ) {
    libxsmm_generator_gemm_sse_ip_load_parts( io_generated_code, i_cfg, i_kind, LIBXSMM_GEMM_IP_GP_ACUR,
                                              (int)(l_m * i_xgemm_desc->lda * i_cfg->in_tsize) + i_k_disp,
                                              libxsmm_generator_gemm_ip_reg_a( i_cfg, i_mb, l_m, 0 ),
                                              libxsmm_generator_gemm_ip_reg_a( i_cfg, i_mb, l_m, l_last ) );
  }
  for ( l_n = 0; l_n < i_nb; ++l_n ) {
    libxsmm_generator_gemm_sse_ip_load_parts( io_generated_code, i_cfg, i_kind, LIBXSMM_GEMM_IP_GP_BCUR,
                                              (int)(l_n * i_xgemm_desc->ldb * i_cfg->in_tsize) + i_k_disp,
                                              libxsmm_generator_gemm_ip_reg_b( i_cfg, i_mb, 0 ),
                                              libxsmm_generator_gemm_ip_reg_b( i_cfg, i_mb, l_last ) );
    for ( l_m = 0; l_m < i_mb; ++l_m ) {
      const unsigned int l_acc = i_acc + l_n * i_mb + l_m;
      for ( l_p = 0; l_p < l_parts; ++l_p ) {
        const unsigned int l_b = libxsmm_generator_gemm_ip_reg_b( i_cfg, i_mb, l_p );
        /* two-operand multiply: the last use of a B part may be overwritten, otherwise copy */
        const unsigned int l_prod = (l_m == i_mb - 1) ? l_b : l_tmp;
        if ( l_prod != l_b ) {
          libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_MOVAPS, 'x', l_b, l_prod );
        }
        libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, i_cfg->i_mul, 'x', libxsmm_generator_gemm_ip_reg_a( i_cfg, i_mb, l_m, l_p ), l_prod );
        libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, i_cfg->i_add, 'x', l_prod, l_acc );
      }
    }
  }
}
