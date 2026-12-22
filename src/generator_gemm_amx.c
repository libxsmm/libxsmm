/******************************************************************************
* Copyright (c) Intel Corporation - All rights reserved.                      *
* This file is part of the LIBXSMM library.                                   *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/libxsmm/libxsmm/                    *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
/* Evangelos Georganas, Alexander Heinecke (Intel Corp.)
***************************************************`***************************/
#include "generator_gemm_common.h"
#include "generator_x86_instructions.h"
#include "generator_common.h"
#include "generator_gemm_amx.h"
#include "generator_common_x86.h"
#include "generator_gemm_amx_microkernel.h"
#include "generator_mateltwise_sse_avx_avx512.h"
#include "generator_mateltwise_unary_binary_avx_avx512.h"
#include "generator_mateltwise_transform_common.h"
#include "generator_mateltwise_transform_avx512.h"
#include "generator_mateltwise_transform_common_x86.h"

/* vector name and load instruction matching the width of the fused colbias operand */
LIBXSMM_API_INTERN
void libxsmm_generator_gemm_amx_colbias_load_props( const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                    char*                              o_vname,
                                                    unsigned int*                      o_ld_instr ) {
  switch ( i_micro_kernel_config->colbias_dtype ) {
    case LIBXSMM_DATATYPE_F32:
      *o_vname = 'z'; *o_ld_instr = LIBXSMM_X86_INSTR_VMOVUPS;   break;
    case LIBXSMM_DATATYPE_BF16:
    case LIBXSMM_DATATYPE_F16:
      *o_vname = 'y'; *o_ld_instr = LIBXSMM_X86_INSTR_VMOVDQU16; break;
    default: /* BF8, HF8 */
      *o_vname = 'x'; *o_ld_instr = LIBXSMM_X86_INSTR_VMOVDQU8;  break;
  }
}

LIBXSMM_API_INTERN
void libxsmm_generator_brgemm_amx_set_gp_reg_scf( libxsmm_generated_code*             io_generated_code,
    const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
    libxsmm_micro_kernel_config*       i_micro_kernel_config,
    const libxsmm_gemm_descriptor*     i_xgemm_desc,
    unsigned int                       i_tmp_reg,
    unsigned int                       i_unrolled_index ) {
  const unsigned int l_scf_shift = libxsmm_x86_Ablkscl_scale_shift( i_xgemm_desc );
  if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) > 0) {
    /* Move base pointer of scf to tmp  */
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_MXSCALE_PTR, i_tmp_reg );
    libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_reduce_loop, i_gp_reg_mapping->gp_reg_scf);
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_scf, (i_xgemm_desc->c1 >> l_scf_shift));
    libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_tmp_reg, i_gp_reg_mapping->gp_reg_scf);
    if (i_unrolled_index > 0) {
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_scf, (long long)i_unrolled_index*(i_xgemm_desc->c1 >> l_scf_shift));
    }
  } else if (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS) {
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_MXSCALE_PTR, i_tmp_reg );
    libxsmm_x86_instruction_alu_mem( io_generated_code,
        i_micro_kernel_config->alu_mov_instruction,
        i_tmp_reg,
        i_gp_reg_mapping->gp_reg_reduce_loop, 8,
        i_unrolled_index*8,
        i_gp_reg_mapping->gp_reg_scf,
        0 );
  } else if (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_OFFSET) {
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_MXSCALE_PTR, i_tmp_reg );
    libxsmm_x86_instruction_alu_mem( io_generated_code,
        i_micro_kernel_config->alu_mov_instruction,
        i_gp_reg_mapping->gp_reg_a_offset,
        i_gp_reg_mapping->gp_reg_reduce_loop, 8,
        i_unrolled_index*8,
        i_gp_reg_mapping->gp_reg_scf,
        0 );
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_SARQ, i_gp_reg_mapping->gp_reg_scf, l_scf_shift);
    libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_tmp_reg, i_gp_reg_mapping->gp_reg_scf);
  } else {
    /* Should not happen */
  }
}

LIBXSMM_API_INTERN
void libxsmm_generator_brgemm_amx_set_gp_reg_zpt( libxsmm_generated_code*             io_generated_code,
    const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
    libxsmm_micro_kernel_config*       i_micro_kernel_config,
    const libxsmm_gemm_descriptor*     i_xgemm_desc,
    unsigned int                       i_tmp_reg,
    unsigned int                       i_unrolled_index ) {
  if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) > 0) {
    libxsmm_x86_instruction_push_reg( io_generated_code, LIBXSMM_X86_GP_REG_RDX );
    libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_reduce_loop, LIBXSMM_X86_GP_REG_RDX);
    if (i_unrolled_index > 0) {
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, LIBXSMM_X86_GP_REG_RDX, i_unrolled_index);
    }
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, LIBXSMM_X86_GP_REG_RDX, i_xgemm_desc->lda);
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ZPT_PTR, i_tmp_reg );
    libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, LIBXSMM_X86_GP_REG_RDX, i_tmp_reg);
    libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ZPT_BRGEMM_PTR, i_tmp_reg );
    libxsmm_x86_instruction_pop_reg( io_generated_code, LIBXSMM_X86_GP_REG_RDX );
  } else if (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS) {
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ZPT_PTR, i_tmp_reg );
    libxsmm_x86_instruction_alu_mem( io_generated_code,
        i_micro_kernel_config->alu_mov_instruction,
        i_tmp_reg,
        i_gp_reg_mapping->gp_reg_reduce_loop, 8,
        i_unrolled_index*8,
        i_tmp_reg,
        0 );
    libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ZPT_BRGEMM_PTR, i_tmp_reg );
  } else if (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_OFFSET) {
    libxsmm_x86_instruction_push_reg( io_generated_code, LIBXSMM_X86_GP_REG_RDX );
    libxsmm_x86_instruction_push_reg( io_generated_code, LIBXSMM_X86_GP_REG_RAX );
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_mov_instruction, LIBXSMM_X86_GP_REG_RDX, 0);
    libxsmm_x86_instruction_alu_mem( io_generated_code,
         i_micro_kernel_config->alu_mov_instruction,
        i_gp_reg_mapping->gp_reg_a_offset,
        i_gp_reg_mapping->gp_reg_reduce_loop, 8,
        i_unrolled_index*8,
        LIBXSMM_X86_GP_REG_RAX,
        0 );
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_tmp_reg, i_xgemm_desc->k);
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_SARQ, i_tmp_reg, 1);
    libxsmm_x86_instruction_alu_reg( io_generated_code, LIBXSMM_X86_INSTR_IDIVQ, LIBXSMM_X86_GP_REG_UNDEF, i_tmp_reg);
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ZPT_PTR, i_tmp_reg );
    libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, LIBXSMM_X86_GP_REG_RAX, i_tmp_reg);
    libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ZPT_BRGEMM_PTR, i_tmp_reg );
    libxsmm_x86_instruction_pop_reg( io_generated_code, LIBXSMM_X86_GP_REG_RAX );
    libxsmm_x86_instruction_pop_reg( io_generated_code, LIBXSMM_X86_GP_REG_RDX );
  } else {
    /* Should not happen */
  }
}

LIBXSMM_API_INTERN
void libxsmm_generator_brgemm_amx_set_gp_reg_a( libxsmm_generated_code*             io_generated_code,
    const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
    libxsmm_micro_kernel_config*       i_micro_kernel_config,
    const libxsmm_gemm_descriptor*     i_xgemm_desc,
    unsigned int                       i_unrolled_index ) {
  if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) > 0) {
    libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_reduce_loop, i_gp_reg_mapping->gp_reg_a);
    if ( libxsmm_is_runtime_set_lda_gemm( i_xgemm_desc ) != 0 ) {
      libxsmm_x86_instruction_alu_mem( io_generated_code, LIBXSMM_X86_INSTR_IMULQ, LIBXSMM_X86_GP_REG_RBP, LIBXSMM_X86_GP_REG_UNDEF, 0,
          libxsmm_generator_gemm_get_rbp_relative_offset(LIBXSMM_GEMM_STACK_VAR_STRIDE_A_VAL), i_gp_reg_mapping->gp_reg_a, 0);
    } else {
      libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_a, i_xgemm_desc->c1);
    }
    libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_a_base, i_gp_reg_mapping->gp_reg_a);
    if (i_unrolled_index > 0) {
      if ( libxsmm_is_runtime_set_lda_gemm( i_xgemm_desc ) != 0 ) {
        libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_STRIDE_A_VAL, i_gp_reg_mapping->gp_reg_help_0);
        libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_help_0, i_unrolled_index);
        libxsmm_x86_instruction_alu_reg( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, i_gp_reg_mapping->gp_reg_help_0, i_gp_reg_mapping->gp_reg_a );
        libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
      } else {
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_a, (long long)i_unrolled_index*i_xgemm_desc->c1);
      }
    }
    i_micro_kernel_config->br_loop_index = i_unrolled_index;
  } else if (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS) {
    libxsmm_x86_instruction_alu_mem( io_generated_code,
        i_micro_kernel_config->alu_mov_instruction,
        i_gp_reg_mapping->gp_reg_a_ptrs,
        i_gp_reg_mapping->gp_reg_reduce_loop, 8,
        i_unrolled_index*8,
        i_gp_reg_mapping->gp_reg_a,
        0 );
  } else if (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_OFFSET) {
    libxsmm_x86_instruction_alu_mem( io_generated_code,
        i_micro_kernel_config->alu_mov_instruction,
        i_gp_reg_mapping->gp_reg_a_offset,
        i_gp_reg_mapping->gp_reg_reduce_loop, 8,
        i_unrolled_index*8,
        i_gp_reg_mapping->gp_reg_a,
        0 );
    libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_a_base, i_gp_reg_mapping->gp_reg_a);
    i_micro_kernel_config->br_loop_index = i_unrolled_index;
  } else {
    /* Should not happen */
  }
}

LIBXSMM_API_INTERN
void libxsmm_generator_brgemm_amx_set_gp_reg_b( libxsmm_generated_code*             io_generated_code,
    const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
    libxsmm_micro_kernel_config*       i_micro_kernel_config,
    const libxsmm_gemm_descriptor*     i_xgemm_desc,
    unsigned int                       i_unrolled_index ) {
  if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) > 0) {
    libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_reduce_loop, i_gp_reg_mapping->gp_reg_b);
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_b, i_xgemm_desc->c2);
    libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_b_base, i_gp_reg_mapping->gp_reg_b);
    if (i_unrolled_index > 0) {
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_b, (long long)i_unrolled_index*i_xgemm_desc->c2);
    }
    i_micro_kernel_config->br_loop_index = i_unrolled_index;
  } else if (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS) {
    libxsmm_x86_instruction_alu_mem( io_generated_code,
        i_micro_kernel_config->alu_mov_instruction,
        i_gp_reg_mapping->gp_reg_b_ptrs,
        i_gp_reg_mapping->gp_reg_reduce_loop, 8,
        i_unrolled_index*8,
        i_gp_reg_mapping->gp_reg_b,
        0 );
  } else if (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_OFFSET) {
    libxsmm_x86_instruction_alu_mem( io_generated_code,
        i_micro_kernel_config->alu_mov_instruction,
        i_gp_reg_mapping->gp_reg_b_offset,
        i_gp_reg_mapping->gp_reg_reduce_loop, 8,
        i_unrolled_index*8,
        i_gp_reg_mapping->gp_reg_b,
        0 );
    libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_b_base, i_gp_reg_mapping->gp_reg_b);
    i_micro_kernel_config->br_loop_index = i_unrolled_index;
  } else {
    /* Should not happen */
  }
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_header_dequant_loop_amx( libxsmm_generated_code*             io_generated_code,
    libxsmm_loop_label_tracker*        io_loop_label_tracker,
    const libxsmm_micro_kernel_config* i_micro_kernel_config,
    unsigned int                       cnt_reg ) {
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_mov_instruction, cnt_reg, 0);
  libxsmm_x86_instruction_register_jump_back_label( io_generated_code, io_loop_label_tracker );
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_footer_dequant_loop_amx( libxsmm_generated_code*             io_generated_code,
    libxsmm_loop_label_tracker*        io_loop_label_tracker,
    const libxsmm_micro_kernel_config* i_micro_kernel_config,
    unsigned int                       cnt_reg,
    unsigned int                       n_iters) {
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, cnt_reg, 1);
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_cmp_instruction, cnt_reg, n_iters );
  libxsmm_x86_instruction_jump_back_to_label( io_generated_code, i_micro_kernel_config->alu_jmp_instruction, io_loop_label_tracker );
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_decompress_i4_vreg ( libxsmm_generated_code*            io_generated_code,
                                                                    const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                    const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                    unsigned int                       i_zpt_vreg,
                                                                    unsigned int                       io_vreg0,
                                                                    unsigned int                       o_vreg1 ) {
  unsigned int l_subtract_zpt = 0;
  unsigned int tmp_lo_vreg = io_vreg0;
  unsigned int tmp_hi_vreg = o_vreg1;
  unsigned int l_vreg_mask_0f = i_micro_kernel_config->mask_lo_i4;
  unsigned int l_vreg_mask_f0 = i_micro_kernel_config->mask_hi_i4;
  if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_USE_COL_VEC_ZPT) > 0 || (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_USE_MxK_ZPT) > 0 ) {
    l_subtract_zpt = 1;
  }
  /* Mask higher 4 bits*/
  libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,  LIBXSMM_X86_INSTR_VPANDD, i_micro_kernel_config->vector_name, tmp_lo_vreg, l_vreg_mask_f0, tmp_hi_vreg);
  /* Shift and Subtract zero pts */
  libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSRLD_I, i_micro_kernel_config->vector_name, tmp_hi_vreg, tmp_hi_vreg, 4);
  if (l_subtract_zpt > 0) {
    libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPSUBB, i_micro_kernel_config->vector_name, i_zpt_vreg, tmp_hi_vreg, tmp_hi_vreg);
  }
  /* Mask lower 4 bits*/
  libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,  LIBXSMM_X86_INSTR_VPANDD, i_micro_kernel_config->vector_name, tmp_lo_vreg, l_vreg_mask_0f, tmp_lo_vreg);
  /* Subtract zero pts */
  if (l_subtract_zpt > 0) {
    libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPSUBB, i_micro_kernel_config->vector_name, i_zpt_vreg, tmp_lo_vreg, tmp_lo_vreg);
  }
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_convert_KxM_bf8_to_f16_vnni2( libxsmm_generated_code*            io_generated_code,
                                                                         libxsmm_loop_label_tracker*        io_loop_label_tracker,
                                                                         const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                         const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                         unsigned int                       i_m,
                                                                         unsigned int                       i_K,
                                                                         unsigned int                       i_ldi,
                                                                         unsigned int                       i_ldo,
                                                                         unsigned int                       i_gp_reg,
                                                                         unsigned int                       o_gp_reg ) {
  unsigned int im = 0, l_vlen = 32;
  unsigned int i_m_blocks = (i_m+l_vlen-1)/l_vlen;
  unsigned int l_vreg_start = i_micro_kernel_config->reserved_zmms;
  unsigned int cnt_reg = LIBXSMM_X86_GP_REG_R11;
  libxsmm_x86_instruction_push_reg( io_generated_code, cnt_reg );
  libxsmm_generator_gemm_header_dequant_loop_amx( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, cnt_reg );
  for (im = 0; im < i_m_blocks; im++) {
    unsigned int l_vreg_lo = l_vreg_start + (im+0) % (32-l_vreg_start);
    unsigned int l_vreg_hi = l_vreg_start + (im+1) % (32-l_vreg_start);
    unsigned int l_process_even_half = ((im < i_m_blocks-1) || ((im == i_m_blocks-1) && ((i_m - im*l_vlen) > (l_vlen/2)))) ? 1 : 0;

    libxsmm_x86_instruction_unified_vec_move( io_generated_code,
        LIBXSMM_X86_INSTR_VMOVDQU8,
        i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
        im * l_vlen,
        'y',
        l_vreg_lo, (im == i_m_blocks-1) ? i_micro_kernel_config->mask_m_lp_cvt : 0, i_micro_kernel_config->mask_m_lp_cvt, 0 );

    if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) > 0 && (im % 2 == 0)) {
      libxsmm_x86_instruction_prefetch(io_generated_code,
          LIBXSMM_X86_INSTR_PREFETCHT0,
          i_gp_reg,
          LIBXSMM_X86_GP_REG_UNDEF, 0,
          (int)((long long)im * l_vlen + (long long)i_xgemm_desc->c1) );
    }

    libxsmm_x86_instruction_unified_vec_move( io_generated_code,
        LIBXSMM_X86_INSTR_VMOVDQU8,
        i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
        im * l_vlen + i_ldi,
        'y',
        l_vreg_hi, (im == i_m_blocks-1) ? i_micro_kernel_config->mask_m_lp_cvt : 0, i_micro_kernel_config->mask_m_lp_cvt, 0 );

    if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) > 0 && (im % 2 == 0)) {
      libxsmm_x86_instruction_prefetch(io_generated_code,
          LIBXSMM_X86_INSTR_PREFETCHT0,
          i_gp_reg,
          LIBXSMM_X86_GP_REG_UNDEF, 0,
          (int)((long long)im * l_vlen + i_ldi +  (long long)i_xgemm_desc->c1) );
    }

    /* Vnni permute here to form a full cache line in vnni_lo*/
    libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2B, i_micro_kernel_config->vector_name,
                                                            l_vreg_hi, i_micro_kernel_config->perm_table_vnni_lo, l_vreg_lo, 0, 0, 0, LIBXSMM_X86_IMM_UNDEF );

    /* Extract high part to i_vreg_hi */
    if (l_process_even_half) {
      libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8 ( io_generated_code, LIBXSMM_X86_INSTR_VEXTRACTI32X8, i_micro_kernel_config->vector_name, l_vreg_lo, LIBXSMM_X86_VEC_REG_UNDEF, l_vreg_hi, 0, 0, 0, 1 );
    }
    if (LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype)) {
      libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VPMOVZXBW, i_micro_kernel_config->vector_name, l_vreg_lo, l_vreg_lo);
      libxsmm_x86_instruction_vec_compute_2reg_imm8(io_generated_code, LIBXSMM_X86_INSTR_VPSLLW_I, i_micro_kernel_config->vector_name, l_vreg_lo, l_vreg_lo, 8);
      if (l_process_even_half) {
        libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VPMOVZXBW, i_micro_kernel_config->vector_name, l_vreg_hi, l_vreg_hi);
        libxsmm_x86_instruction_vec_compute_2reg_imm8(io_generated_code, LIBXSMM_X86_INSTR_VPSLLW_I, i_micro_kernel_config->vector_name, l_vreg_hi, l_vreg_hi, 8);
      }
    } else {
      libxsmm_generator_cvt_8bit_to_16bit_lut_prepped_regs_avx512( io_generated_code, i_micro_kernel_config->vector_name,
          l_vreg_lo, l_vreg_lo,
          i_micro_kernel_config->luth_reg0,
          i_micro_kernel_config->luth_reg1,
          i_micro_kernel_config->lutl_reg0,
          i_micro_kernel_config->lutl_reg1,
          i_micro_kernel_config->sign_reg,
          i_micro_kernel_config->blend_reg,
          i_micro_kernel_config->tmp_reg0,
          i_micro_kernel_config->tmp_reg1 );
      if (l_process_even_half) {
        libxsmm_generator_cvt_8bit_to_16bit_lut_prepped_regs_avx512( io_generated_code, i_micro_kernel_config->vector_name,
            l_vreg_hi, l_vreg_hi,
            i_micro_kernel_config->luth_reg0,
            i_micro_kernel_config->luth_reg1,
            i_micro_kernel_config->lutl_reg0,
            i_micro_kernel_config->lutl_reg1,
            i_micro_kernel_config->sign_reg,
            i_micro_kernel_config->blend_reg,
            i_micro_kernel_config->tmp_reg0,
            i_micro_kernel_config->tmp_reg1 );
      }
    }
    libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
        LIBXSMM_X86_INSTR_VMOVUPS,
        o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
        im * l_vlen * 4,
        i_micro_kernel_config->vector_name,
        l_vreg_lo, ((im == i_m_blocks-1) && (l_process_even_half == 0)) ? i_micro_kernel_config->mask_m_lp_cvt_st : 0, 0, 1 );

    if (l_process_even_half) {
      libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
          LIBXSMM_X86_INSTR_VMOVUPS,
          o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
          im * l_vlen * 4 + 64,
          i_micro_kernel_config->vector_name,
          l_vreg_hi, (im == i_m_blocks-1) ? i_micro_kernel_config->mask_m_lp_cvt_st : 0, 0, 1 );
    }
  }

  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg, (long long)i_ldi * 2);
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, o_gp_reg, (long long)i_ldo * 4);
  libxsmm_generator_gemm_footer_dequant_loop_amx( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, cnt_reg, i_K/2);
  libxsmm_x86_instruction_pop_reg( io_generated_code, cnt_reg );
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, i_gp_reg, (long long)i_ldi * i_K );
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, o_gp_reg, (long long)i_ldo * 2 * i_K );
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_convert_KxM_bf8_to_f16_flat( libxsmm_generated_code*         io_generated_code,
                                                                         libxsmm_loop_label_tracker*        io_loop_label_tracker,
                                                                         const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                         const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                         unsigned int                       i_m,
                                                                         unsigned int                       i_K,
                                                                         unsigned int                       i_ldi,
                                                                         unsigned int                       i_ldo,
                                                                         unsigned int                       i_gp_reg,
                                                                         unsigned int                       o_gp_reg ) {
  unsigned int im = 0, l_vlen = 64;
  unsigned int i_m_blocks = (i_m+l_vlen-1)/l_vlen;
  unsigned int l_vreg_start = i_micro_kernel_config->reserved_zmms;
  unsigned int cnt_reg = LIBXSMM_X86_GP_REG_R11;
  libxsmm_x86_instruction_push_reg( io_generated_code, cnt_reg );
  libxsmm_generator_gemm_header_dequant_loop_amx( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, cnt_reg );
  for (im = 0; im < i_m_blocks; im++) {
    unsigned int l_vreg_lo = l_vreg_start + (im+0) % (32-l_vreg_start);
    unsigned int l_vreg_hi = l_vreg_start + (im+1) % (32-l_vreg_start);
    unsigned int l_process_even_half = ((im < i_m_blocks-1) || ((im == i_m_blocks-1) && ((i_m - im*l_vlen) > (l_vlen/2)))) ? 1 : 0;

    libxsmm_x86_instruction_unified_vec_move( io_generated_code,
        LIBXSMM_X86_INSTR_VMOVDQU16,
        i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
        im * l_vlen,
        i_micro_kernel_config->vector_name,
        l_vreg_lo, (im == i_m_blocks-1) ? i_micro_kernel_config->mask_k_lp_cvt : 0, i_micro_kernel_config->mask_k_lp_cvt, 0 );

    if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) > 0) {
      libxsmm_x86_instruction_prefetch(io_generated_code,
          LIBXSMM_X86_INSTR_PREFETCHT0,
          i_gp_reg,
          LIBXSMM_X86_GP_REG_UNDEF, 0,
          (int)((long long)im * l_vlen + (long long)i_xgemm_desc->c1) );
    }
    /* Extract high part to i_vreg_hi */
    if (l_process_even_half) {
      libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8 ( io_generated_code, LIBXSMM_X86_INSTR_VEXTRACTI32X8, i_micro_kernel_config->vector_name, l_vreg_lo, LIBXSMM_X86_VEC_REG_UNDEF, l_vreg_hi, 0, 0, 0, 1 );
    }
    if (LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype)) {
      libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VPMOVZXBW, i_micro_kernel_config->vector_name, l_vreg_lo, l_vreg_lo);
      libxsmm_x86_instruction_vec_compute_2reg_imm8(io_generated_code, LIBXSMM_X86_INSTR_VPSLLW_I, i_micro_kernel_config->vector_name, l_vreg_lo, l_vreg_lo, 8);
      if (l_process_even_half) {
        libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VPMOVZXBW, i_micro_kernel_config->vector_name, l_vreg_hi, l_vreg_hi);
        libxsmm_x86_instruction_vec_compute_2reg_imm8(io_generated_code, LIBXSMM_X86_INSTR_VPSLLW_I, i_micro_kernel_config->vector_name, l_vreg_hi, l_vreg_hi, 8);
      }
    } else {
      libxsmm_generator_cvt_8bit_to_16bit_lut_prepped_regs_avx512( io_generated_code, i_micro_kernel_config->vector_name,
          l_vreg_lo, l_vreg_lo,
          i_micro_kernel_config->luth_reg0,
          i_micro_kernel_config->luth_reg1,
          i_micro_kernel_config->lutl_reg0,
          i_micro_kernel_config->lutl_reg1,
          i_micro_kernel_config->sign_reg,
          i_micro_kernel_config->blend_reg,
          i_micro_kernel_config->tmp_reg0,
          i_micro_kernel_config->tmp_reg1 );
      if (l_process_even_half) {
        libxsmm_generator_cvt_8bit_to_16bit_lut_prepped_regs_avx512( io_generated_code, i_micro_kernel_config->vector_name,
            l_vreg_hi, l_vreg_hi,
            i_micro_kernel_config->luth_reg0,
            i_micro_kernel_config->luth_reg1,
            i_micro_kernel_config->lutl_reg0,
            i_micro_kernel_config->lutl_reg1,
            i_micro_kernel_config->sign_reg,
            i_micro_kernel_config->blend_reg,
            i_micro_kernel_config->tmp_reg0,
            i_micro_kernel_config->tmp_reg1 );
      }
    }
    libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
        LIBXSMM_X86_INSTR_VMOVUPS,
        o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
        im * l_vlen * 2,
        i_micro_kernel_config->vector_name,
        l_vreg_lo, ((im == i_m_blocks-1) && (l_process_even_half == 0)) ? i_micro_kernel_config->mask_k_lp_cvt_st : 0, 0, 1 );

    if (l_process_even_half) {
      libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
          LIBXSMM_X86_INSTR_VMOVUPS,
          o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
          im * l_vlen * 2 + 64,
          i_micro_kernel_config->vector_name,
          l_vreg_hi, (im == i_m_blocks-1) ? i_micro_kernel_config->mask_k_lp_cvt_st : 0, 0, 1 );
    }
  }

  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg, (long long)i_ldi );
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, o_gp_reg, (long long)i_ldo * 2);
  libxsmm_generator_gemm_footer_dequant_loop_amx( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, cnt_reg, i_K);
  libxsmm_x86_instruction_pop_reg( io_generated_code, cnt_reg );
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, i_gp_reg, (long long)i_ldi * i_K );
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, o_gp_reg, (long long)i_ldo * 2 * i_K );
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_cvt_bf8_to_f16(  libxsmm_generated_code*    io_generated_code,
                                                                libxsmm_loop_label_tracker*    io_loop_label_tracker,
                                                                libxsmm_micro_kernel_config*   i_micro_kernel_config,
                                                                libxsmm_gemm_descriptor*       i_xgemm_desc,
                                                                unsigned int                   i_gp_reg_in,
                                                                unsigned int                   i_tmp_reg,
                                                                unsigned int                   i_loop_reg,
                                                                unsigned int                   i_bound_reg,
                                                                unsigned                       i_tmp_reg2,
                                                                libxsmm_blasint                i_m,
                                                                libxsmm_blasint                i_n,
                                                                libxsmm_blasint                i_ldi,
                                                                libxsmm_blasint                i_ldo,
                                                                libxsmm_blasint                i_tensor_stride,
                                                                libxsmm_gemm_stack_var         i_stack_var_offs_ptr,
                                                                libxsmm_gemm_stack_var         i_stack_var_dst_ptr,
                                                                unsigned int                   i_cvt_to_vnni) {

  int is_stride_brgemm        = ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) > 0) ? 1 : 0;
  int is_offset_brgemm        = ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_OFFSET) > 0) ? 1 : 0;
  int is_address_brgemm       = ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS) > 0) ? 1 : 0;
  int is_brgemm               = ((is_stride_brgemm == 1) || (is_offset_brgemm == 1) || (is_address_brgemm == 1)) ? 1 : 0;
  unsigned int i_tmp_reg3 = LIBXSMM_X86_GP_REG_R15;
  libxsmm_x86_instruction_push_reg( io_generated_code, i_tmp_reg3 );

  /* Loop over all batch-reduce iterations to cover all tensor blocks */
  if (is_brgemm > 0) {
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_BRCOUNT, i_bound_reg );
    libxsmm_generator_generic_loop_header_no_idx_inc( io_generated_code, io_loop_label_tracker, i_loop_reg, 0);
  }
  /* Setup input pointer of input in eltwise struct */
  if (is_offset_brgemm > 0) {
    libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_in, i_tmp_reg2);
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, i_stack_var_offs_ptr, i_tmp_reg );
    libxsmm_x86_instruction_alu_mem( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_tmp_reg, i_loop_reg, 8, 0, i_tmp_reg, 0 );
    libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_tmp_reg, i_gp_reg_in);
  }
  if (is_address_brgemm > 0) {
    libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_in, i_tmp_reg2);
    libxsmm_x86_instruction_alu_mem( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_in, i_loop_reg, 8, 0, i_gp_reg_in, 0 );
  }

  libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_in, i_tmp_reg3);

  if ((is_offset_brgemm > 0) || (is_address_brgemm > 0)) {
    libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_tmp_reg2, i_gp_reg_in);
  }

  libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, i_stack_var_dst_ptr, i_tmp_reg );
  if (is_brgemm > 0) {
    libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_loop_reg, i_tmp_reg2);
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_tmp_reg2, (long long)2 * i_m * i_n);
    libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_tmp_reg2, i_tmp_reg);
  }

  /* Here is the microkernel with in ptr in tmp_reg_3 and out in tmp_reg */
  if (i_cvt_to_vnni > 0) {
    libxsmm_generator_gemm_convert_KxM_bf8_to_f16_vnni2( io_generated_code, io_loop_label_tracker, i_micro_kernel_config,
        i_xgemm_desc, i_m, i_n, i_ldi, i_m, i_tmp_reg3, i_tmp_reg );
  } else {
    libxsmm_generator_gemm_convert_KxM_bf8_to_f16_flat( io_generated_code, io_loop_label_tracker, i_micro_kernel_config,
        i_xgemm_desc, i_m, i_n, i_ldi, i_m, i_tmp_reg3, i_tmp_reg );
  }

  if (is_brgemm > 0) {
    if (is_stride_brgemm > 0) {
      libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, i_gp_reg_in, i_tensor_stride);
    }
    libxsmm_generator_generic_loop_footer_with_idx_inc_reg_bound( io_generated_code, io_loop_label_tracker, i_loop_reg, 1, i_bound_reg);
  }

  libxsmm_x86_instruction_pop_reg( io_generated_code, i_tmp_reg3 );
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_convert_KxM_bf8_to_f16( libxsmm_generated_code*            io_generated_code,
                                                                         libxsmm_loop_label_tracker*        io_loop_label_tracker,
                                                                         const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                         const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                         unsigned int                       i_m_tiles,
                                                                         unsigned int                       i_K,
                                                                         unsigned int                       i_ldi,
                                                                         unsigned int                       i_ldo,
                                                                         unsigned int                       i_gp_reg,
                                                                         unsigned int                       o_gp_reg ) {
  unsigned int im = 0, l_vlen = 32;
  unsigned int l_vreg_start = i_micro_kernel_config->reserved_zmms;
  unsigned int cnt_reg = LIBXSMM_X86_GP_REG_R11;
  libxsmm_x86_instruction_push_reg( io_generated_code, cnt_reg );
  libxsmm_generator_gemm_header_dequant_loop_amx( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, cnt_reg );
  for (im = 0; im < i_m_tiles; im += 2) {
    unsigned int l_vreg_lo = l_vreg_start + (im+0) % (32-l_vreg_start);
    unsigned int l_vreg_hi = l_vreg_start + (im+1) % (32-l_vreg_start);
    unsigned int l_process_even_half = ((im + 2 < i_m_tiles) || i_m_tiles == 2 || ((im + 2 >= i_m_tiles-1) && (i_m_tiles > 3))) ? 1 : 0;

    libxsmm_x86_instruction_unified_vec_move( io_generated_code,
        LIBXSMM_X86_INSTR_VMOVDQU16,
        i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
        (im/2) * l_vlen * 2,
        i_micro_kernel_config->vector_name,
        l_vreg_lo, (im + 2 >= i_m_tiles) ? i_micro_kernel_config->mask_m_lp_cvt : 0, i_micro_kernel_config->mask_m_lp_cvt, 0 );

    if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) > 0) {
      libxsmm_x86_instruction_prefetch(io_generated_code,
          LIBXSMM_X86_INSTR_PREFETCHT0,
          i_gp_reg,
          LIBXSMM_X86_GP_REG_UNDEF, 0,
          (int)((long long)im * l_vlen * 2 + (long long)i_xgemm_desc->c1) );
    }
    /* Extract high part to i_vreg_hi */
    if (l_process_even_half) {
      libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8 ( io_generated_code, LIBXSMM_X86_INSTR_VEXTRACTI32X8, i_micro_kernel_config->vector_name, l_vreg_lo, LIBXSMM_X86_VEC_REG_UNDEF, l_vreg_hi, 0, 0, 0, 1 );
    }
    libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VPMOVZXBW, i_micro_kernel_config->vector_name, l_vreg_lo, l_vreg_lo);
    libxsmm_x86_instruction_vec_compute_2reg_imm8(io_generated_code, LIBXSMM_X86_INSTR_VPSLLW_I, i_micro_kernel_config->vector_name, l_vreg_lo, l_vreg_lo, 8);
    if (l_process_even_half) {
      libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VPMOVZXBW, i_micro_kernel_config->vector_name, l_vreg_hi, l_vreg_hi);
      libxsmm_x86_instruction_vec_compute_2reg_imm8(io_generated_code, LIBXSMM_X86_INSTR_VPSLLW_I, i_micro_kernel_config->vector_name, l_vreg_hi, l_vreg_hi, 8);
    }
    libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
        LIBXSMM_X86_INSTR_VMOVUPS,
        o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
        im * l_vlen * 2,
        i_micro_kernel_config->vector_name,
        l_vreg_lo, ((im + 2 >= i_m_tiles) && (l_process_even_half == 0)) ? i_micro_kernel_config->mask_m_fp32 : 0, 0, 1 );

    if (l_process_even_half) {
      libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
          LIBXSMM_X86_INSTR_VMOVUPS,
          o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
          im * l_vlen * 2 + 64,
          i_micro_kernel_config->vector_name,
          l_vreg_hi, (im + 2 >= i_m_tiles) ? i_micro_kernel_config->mask_m_fp32 : 0, 0, 1 );
    }
  }

  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg, (long long)i_ldi * 2 );
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, o_gp_reg, (long long)i_ldo * 4 );
  libxsmm_generator_gemm_footer_dequant_loop_amx( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, cnt_reg, i_K/2);
  libxsmm_x86_instruction_pop_reg( io_generated_code, cnt_reg );
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, i_gp_reg, (long long)i_ldi * i_K );
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, o_gp_reg, (long long)i_ldo * 2 * i_K );
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_convert_KxM_fp8_to_bf16( libxsmm_generated_code*            io_generated_code,
                                                                         libxsmm_loop_label_tracker*        io_loop_label_tracker,
                                                                         const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                         const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                         unsigned int                       i_m_tiles,
                                                                         unsigned int                       i_K,
                                                                         unsigned int                       i_ldi,
                                                                         unsigned int                       i_ldo,
                                                                         unsigned int                       i_gp_reg,
                                                                         unsigned int                       o_gp_reg ) {
  unsigned int im = 0, l_vlen = 32;
  unsigned int l_vreg_start = i_micro_kernel_config->reserved_zmms;
  unsigned int cnt_reg = LIBXSMM_X86_GP_REG_R11;
  libxsmm_x86_instruction_push_reg( io_generated_code, cnt_reg );
  libxsmm_generator_gemm_header_dequant_loop_amx( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, cnt_reg );
  for (im = 0; im < i_m_tiles; im += 2) {
    unsigned int l_vreg_lo = l_vreg_start + (im+0) % (32-l_vreg_start);
    unsigned int l_vreg_hi = l_vreg_start + (im+1) % (32-l_vreg_start);
    unsigned int l_process_even_half = ((im + 2 < i_m_tiles) || i_m_tiles == 2 || ((im + 2 >= i_m_tiles-1) && (i_m_tiles > 3))) ? 1 : 0;

    libxsmm_x86_instruction_unified_vec_move( io_generated_code,
        LIBXSMM_X86_INSTR_VMOVDQU16,
        i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
        (im/2) * l_vlen * 2,
        i_micro_kernel_config->vector_name,
        l_vreg_lo, (im + 2 >= i_m_tiles) ? i_micro_kernel_config->mask_m_lp_cvt : 0, i_micro_kernel_config->mask_m_lp_cvt, 0 );

    if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) > 0) {
      libxsmm_x86_instruction_prefetch(io_generated_code,
          LIBXSMM_X86_INSTR_PREFETCHT0,
          i_gp_reg,
          LIBXSMM_X86_GP_REG_UNDEF, 0,
          (int)((long long)im * l_vlen * 2 + (long long)i_xgemm_desc->c1) );
    }

    /* Extract high part to i_vreg_hi */
    if (l_process_even_half) {
      libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8 ( io_generated_code, LIBXSMM_X86_INSTR_VEXTRACTI32X8, i_micro_kernel_config->vector_name, l_vreg_lo, LIBXSMM_X86_VEC_REG_UNDEF, l_vreg_hi, 0, 0, 0, 1 );
    }
#if 1
    libxsmm_generator_cvt_8bit_to_16bit_lut_prepped_regs_avx512( io_generated_code, i_micro_kernel_config->vector_name,
        l_vreg_lo, l_vreg_lo,
        i_micro_kernel_config->luth_reg0,
        i_micro_kernel_config->luth_reg1,
        i_micro_kernel_config->lutl_reg0,
        i_micro_kernel_config->lutl_reg1,
        i_micro_kernel_config->sign_reg,
        i_micro_kernel_config->blend_reg,
        i_micro_kernel_config->tmp_reg0,
        i_micro_kernel_config->tmp_reg1 );

    if (l_process_even_half) {
      libxsmm_generator_cvt_8bit_to_16bit_lut_prepped_regs_avx512( io_generated_code, i_micro_kernel_config->vector_name,
          l_vreg_hi, l_vreg_hi,
          i_micro_kernel_config->luth_reg0,
          i_micro_kernel_config->luth_reg1,
          i_micro_kernel_config->lutl_reg0,
          i_micro_kernel_config->lutl_reg1,
          i_micro_kernel_config->sign_reg,
          i_micro_kernel_config->blend_reg,
          i_micro_kernel_config->tmp_reg0,
          i_micro_kernel_config->tmp_reg1 );
    }
#else
    libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VEXTRACTI128, 'y',
                                                   l_vreg_lo, i_micro_kernel_config->tmp_reg0, 0x1 );
    libxsmm_generator_cvtbf8bf16_avx512( io_generated_code, i_micro_kernel_config->vector_name, l_vreg_lo, l_vreg_lo );
    libxsmm_generator_cvtbf8bf16_avx512( io_generated_code, i_micro_kernel_config->vector_name, i_micro_kernel_config->tmp_reg0, i_micro_kernel_config->tmp_reg0 );
    libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VINSERTI64X4, 'z', i_micro_kernel_config->tmp_reg0, l_vreg_lo, l_vreg_lo, 0, 0, 0, 1 );

    libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VEXTRACTI128, 'y',
                                                   l_vreg_hi, i_micro_kernel_config->tmp_reg0, 0x1 );
    libxsmm_generator_cvtbf8bf16_avx512( io_generated_code, i_micro_kernel_config->vector_name, l_vreg_hi, l_vreg_hi );
    libxsmm_generator_cvtbf8bf16_avx512( io_generated_code, i_micro_kernel_config->vector_name, i_micro_kernel_config->tmp_reg0, i_micro_kernel_config->tmp_reg0 );
    libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VINSERTI64X4, 'z', i_micro_kernel_config->tmp_reg0, l_vreg_hi, l_vreg_hi, 0, 0, 0, 1 );
#endif

    libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
        LIBXSMM_X86_INSTR_VMOVUPS,
        o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
        im * l_vlen * 2,
        i_micro_kernel_config->vector_name,
        l_vreg_lo, ((im + 2 >= i_m_tiles) && (l_process_even_half == 0)) ? i_micro_kernel_config->mask_m_fp32 : 0, 0, 1 );

    if (l_process_even_half) {
      libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
          LIBXSMM_X86_INSTR_VMOVUPS,
          o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
          im * l_vlen * 2 + 64,
          i_micro_kernel_config->vector_name,
          l_vreg_hi, (im + 2 >= i_m_tiles) ? i_micro_kernel_config->mask_m_fp32 : 0, 0, 1 );
    }
  }

  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg, (long long)i_ldi * 2 );
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, o_gp_reg, (long long)i_ldo * 4 );
  libxsmm_generator_gemm_footer_dequant_loop_amx( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, cnt_reg, i_K/2);
  libxsmm_x86_instruction_pop_reg( io_generated_code, cnt_reg );
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, i_gp_reg, (long long)i_ldi * i_K );
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, o_gp_reg, (long long)i_ldo * 2 * i_K );
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_convert_trans_MxK_f32_to_bf16_vnni2(libxsmm_generated_code* io_generated_code,
  libxsmm_loop_label_tracker* io_loop_label_tracker, const libxsmm_micro_kernel_config* i_micro_kernel_config,
  const libxsmm_gemm_descriptor* i_xgemm_desc, unsigned int i_M, unsigned int i_K, unsigned int i_ldi, unsigned int i_ldo,
  unsigned int i_gp_reg, unsigned int o_gp_reg) {
  /* F32 TRANS_A (TN) variant scalar slow path. */
  unsigned int l_k_pad = (i_micro_kernel_config->fp32_via_bf16_k_pad > 0) ? 1u : 0u;
  unsigned int l_k_pairs = i_K / 2;
  unsigned int l_k_full_pairs = (l_k_pairs > l_k_pad) ? (l_k_pairs - l_k_pad) : 0u;
  unsigned int l_M = i_M;

  unsigned int l_gp_t1 = LIBXSMM_X86_GP_REG_R11;
  unsigned int l_gp_t2 = LIBXSMM_X86_GP_REG_R10;
  unsigned int l_gp_mit_loop = LIBXSMM_X86_GP_REG_R12;
  unsigned int l_gp_mt_loop = LIBXSMM_X86_GP_REG_R13;
  unsigned int l_gp_kp_loop = LIBXSMM_X86_GP_REG_R14;
  unsigned int l_gp_in = i_gp_reg;
  unsigned int l_gp_out = o_gp_reg;
  /* Scratch vector reg + 2-lane BF16 store mask for the AVX512 F32->BF16 convert
   * (VCVTNEPS2BF16). A VNNI K-pair = 2 contiguous F32 -> 2 contiguous BF16, so
   * one convert handles both lanes. High vreg (never reserved) + mask 7. */
  unsigned int l_vreg_cvt = 31;
  unsigned int l_mask_st2 = 7;

  LIBXSMM_UNUSED(i_xgemm_desc);
  LIBXSMM_UNUSED(l_gp_t2);

  libxsmm_x86_instruction_push_reg(io_generated_code, l_gp_kp_loop);
  libxsmm_x86_instruction_push_reg(io_generated_code, l_gp_mt_loop);
  libxsmm_x86_instruction_push_reg(io_generated_code, l_gp_mit_loop);
  libxsmm_x86_instruction_push_reg(io_generated_code, l_gp_t1);
  libxsmm_x86_instruction_push_reg(io_generated_code, l_gp_t2);

  /* Build a 2-lane BF16 store mask (k7 = 0x3) to write one VNNI K-pair. */
  libxsmm_generator_initialize_avx512_mask(io_generated_code, l_gp_t1, l_mask_st2, 30, LIBXSMM_DATATYPE_BF16);

  if (l_k_full_pairs > 0) {
    /* kp loop header */
    libxsmm_x86_instruction_alu_imm(io_generated_code, i_micro_kernel_config->alu_mov_instruction, l_gp_kp_loop, 0);
    libxsmm_x86_instruction_register_jump_back_label(io_generated_code, io_loop_label_tracker);
    libxsmm_x86_instruction_alu_imm(io_generated_code, LIBXSMM_X86_INSTR_ADDQ, l_gp_kp_loop, 1);

    /* m loop header (i_M iters, arbitrary M) */
    libxsmm_x86_instruction_alu_imm(io_generated_code, i_micro_kernel_config->alu_mov_instruction, l_gp_mt_loop, 0);
    libxsmm_x86_instruction_register_jump_back_label(io_generated_code, io_loop_label_tracker);
    libxsmm_x86_instruction_alu_imm(io_generated_code, LIBXSMM_X86_INSTR_ADDQ, l_gp_mt_loop, 1);

    /* VNNI K-pair: load 2 contiguous F32 [in+0],[in+4] into lanes 0,1, convert
     * both with AVX512 VCVTNEPS2BF16, masked-store the 2 BF16 (VNNI2 layout:
     * lane0 -> [out+0], lane1 -> [out+2]). */
    libxsmm_x86_instruction_vec_move(io_generated_code, i_micro_kernel_config->instruction_set,
      LIBXSMM_X86_INSTR_VMOVSD, l_gp_in, LIBXSMM_X86_GP_REG_UNDEF, 0, 0, 'x', l_vreg_cvt, 0, 0, 0);
    libxsmm_x86_instruction_vec_compute_2reg(io_generated_code, LIBXSMM_X86_INSTR_VCVTNEPS2BF16,
      'x', l_vreg_cvt, l_vreg_cvt);
    libxsmm_x86_instruction_vec_move(io_generated_code, i_micro_kernel_config->instruction_set,
      LIBXSMM_X86_INSTR_VMOVDQU16, l_gp_out, LIBXSMM_X86_GP_REG_UNDEF, 0, 0, 'x', l_vreg_cvt, l_mask_st2, 0, 1);

    /* Advance pointers by one M step:
     *   in  += i_ldi*4 bytes  (next M lane in K-major source)
     *   out += 4 bytes        (next M element within this K-pair block)
     */
    libxsmm_x86_instruction_alu_imm(io_generated_code, LIBXSMM_X86_INSTR_ADDQ, l_gp_in, (long long)i_ldi * 4);
    libxsmm_x86_instruction_alu_imm(io_generated_code, LIBXSMM_X86_INSTR_ADDQ, l_gp_out, 4);

    /* close m loop */
    libxsmm_x86_instruction_alu_imm(io_generated_code, LIBXSMM_X86_INSTR_CMPQ, l_gp_mt_loop, i_M);
    libxsmm_x86_instruction_jump_back_to_label(io_generated_code, LIBXSMM_X86_INSTR_JL, io_loop_label_tracker);

    /* Advance output to next K-pair base (skip ldo padding beyond M elements). */
    if (i_ldo > i_M) {
      libxsmm_x86_instruction_alu_imm(io_generated_code, LIBXSMM_X86_INSTR_ADDQ, l_gp_out, ((long long)i_ldo - i_M) * 4);
    }

    /* Restore input pointer to next-kp start: in -= M*i_ldi*4 - 8 (= rewind all M lanes, then step by 1 K-pair = 2 F32). */
    libxsmm_x86_instruction_alu_imm(io_generated_code, LIBXSMM_X86_INSTR_SUBQ, l_gp_in, ((long long)l_M * i_ldi * 4) - 8);

    /* close kp loop */
    libxsmm_x86_instruction_alu_imm(io_generated_code, LIBXSMM_X86_INSTR_CMPQ, l_gp_kp_loop, l_k_full_pairs);
    libxsmm_x86_instruction_jump_back_to_label(io_generated_code, LIBXSMM_X86_INSTR_JL, io_loop_label_tracker);
  }

  if (l_k_pad > 0) {
    /* Peeled final K-pair: VNNI lane 0 reads real F32 element; VNNI lane 1 writes 0. */
    libxsmm_x86_instruction_alu_imm(io_generated_code, i_micro_kernel_config->alu_mov_instruction, l_gp_mt_loop, 0);
    libxsmm_x86_instruction_register_jump_back_label(io_generated_code, io_loop_label_tracker);
    libxsmm_x86_instruction_alu_imm(io_generated_code, LIBXSMM_X86_INSTR_ADDQ, l_gp_mt_loop, 1);

    /* VNNI lane 0: real F32 -> BF16 via AVX512 VCVTNEPS2BF16; lane 1 is the
     * odd-K zero pad (VMOVSS zeroes the upper lanes, so it converts to BF16 0). */
    libxsmm_x86_instruction_vec_move(io_generated_code, i_micro_kernel_config->instruction_set,
      LIBXSMM_X86_INSTR_VMOVSS, l_gp_in, LIBXSMM_X86_GP_REG_UNDEF, 0, 0, 'x', l_vreg_cvt, 0, 0, 0);
    libxsmm_x86_instruction_vec_compute_2reg(io_generated_code, LIBXSMM_X86_INSTR_VCVTNEPS2BF16,
      'x', l_vreg_cvt, l_vreg_cvt);
    libxsmm_x86_instruction_vec_move(io_generated_code, i_micro_kernel_config->instruction_set,
      LIBXSMM_X86_INSTR_VMOVDQU16, l_gp_out, LIBXSMM_X86_GP_REG_UNDEF, 0, 0, 'x', l_vreg_cvt, l_mask_st2, 0, 1);

    /* Advance pointers */
    libxsmm_x86_instruction_alu_imm(io_generated_code, LIBXSMM_X86_INSTR_ADDQ, l_gp_in, (long long)i_ldi * 4);
    libxsmm_x86_instruction_alu_imm(io_generated_code, LIBXSMM_X86_INSTR_ADDQ, l_gp_out, 4);

    libxsmm_x86_instruction_alu_imm(io_generated_code, LIBXSMM_X86_INSTR_CMPQ, l_gp_mt_loop, i_M);
    libxsmm_x86_instruction_jump_back_to_label(io_generated_code, LIBXSMM_X86_INSTR_JL, io_loop_label_tracker);

    if (i_ldo > i_M) {
      libxsmm_x86_instruction_alu_imm(io_generated_code, LIBXSMM_X86_INSTR_ADDQ, l_gp_out, ((long long)i_ldo - i_M) * 4);
    }
  }

  /* Restore pointers */
  libxsmm_x86_instruction_alu_imm(
    io_generated_code, LIBXSMM_X86_INSTR_SUBQ, l_gp_in, ((long long)l_k_full_pairs * 8) + ((long long)l_k_pad * l_M * i_ldi * 4));
  libxsmm_x86_instruction_alu_imm(io_generated_code, LIBXSMM_X86_INSTR_SUBQ, l_gp_out, (long long)i_K * i_ldo * 2);

  libxsmm_x86_instruction_pop_reg(io_generated_code, l_gp_t2);
  libxsmm_x86_instruction_pop_reg(io_generated_code, l_gp_t1);
  libxsmm_x86_instruction_pop_reg(io_generated_code, l_gp_mit_loop);
  libxsmm_x86_instruction_pop_reg(io_generated_code, l_gp_mt_loop);
  libxsmm_x86_instruction_pop_reg(io_generated_code, l_gp_kp_loop);
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_trans_MxK_32bit( libxsmm_generated_code*           io_generated_code,
                                                               libxsmm_loop_label_tracker*        io_loop_label_tracker,
                                                               const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                               const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                               unsigned int                       i_M,
                                                               unsigned int                       i_K,
                                                               unsigned int                       i_ldi,
                                                               unsigned int                       i_ldo,
                                                               unsigned int                       i_gp_reg,
                                                               unsigned int                       o_gp_reg,
                                                               unsigned int                       i_fuse_f32_to_bf16 ) {
  unsigned int dtype_size = i_micro_kernel_config->datatype_size_in;
  unsigned int l_in_dsize = (i_fuse_f32_to_bf16 > 0) ? 4u : dtype_size;
  unsigned int l_use_vectorized_trans = (i_fuse_f32_to_bf16 > 0) ? (i_M == 32 && i_K == 32)
                                                                 : (i_M == 32 && (i_K * dtype_size) == 64);

  /* Fused F32->BF16 A^T for shapes the vectorized 32x16 SIMD transpose cannot handle */
  if ((i_fuse_f32_to_bf16 > 0) && (l_use_vectorized_trans == 0)) {
    libxsmm_generator_gemm_convert_trans_MxK_f32_to_bf16_vnni2( io_generated_code, io_loop_label_tracker,
        i_micro_kernel_config, i_xgemm_desc, i_M, i_K, i_ldi, i_ldo, i_gp_reg, o_gp_reg );
    return;
  }

  if (l_use_vectorized_trans) {
    int l_offset = 0;
    unsigned int l_n_i = 0;
    unsigned int l_n = 0;
    unsigned int l_gp_temp = LIBXSMM_X86_GP_REG_R11;
    unsigned int i_gp_reg_m_loop = LIBXSMM_X86_GP_REG_R12;
    unsigned int i_gp_reg_n_loop = LIBXSMM_X86_GP_REG_R13;
    unsigned int l_vreg_start = (i_micro_kernel_config->reserved_zmms % 4 == 0) ? i_micro_kernel_config->reserved_zmms : i_micro_kernel_config->reserved_zmms + (4 - (i_micro_kernel_config->reserved_zmms %4));
    unsigned int i_b_start = 8 + l_vreg_start;

    libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_m_loop );
    libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_n_loop );
    libxsmm_x86_instruction_push_reg( io_generated_code, l_gp_temp );

    libxsmm_x86_instruction_alu_imm_i64( io_generated_code, LIBXSMM_X86_INSTR_MOVQ, l_gp_temp, 0xff00 );
    libxsmm_x86_instruction_mask_move( io_generated_code, LIBXSMM_X86_INSTR_KMOVD_GPR_LD, l_gp_temp, 7 );

    /* m loop header */
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_m_loop, 0);
    libxsmm_x86_instruction_register_jump_back_label( io_generated_code, io_loop_label_tracker );
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, i_gp_reg_m_loop, 1 );

    /* n loop header */
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_n_loop, 0);
    libxsmm_x86_instruction_register_jump_back_label( io_generated_code, io_loop_label_tracker );
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, i_gp_reg_n_loop, 1 );

    for ( l_n_i = 0; l_n_i < 8; l_n_i+=2 ) {
      if (i_fuse_f32_to_bf16 > 0) {
        unsigned int l_tmp_lo = i_b_start;
        unsigned int l_tmp_hi = i_b_start + 1;
        /* vreg (l_vreg_start+l_n_i): lower=row(l_n_i/2), upper=row(l_n_i/2+4) */
        l_offset = i_ldi * (l_n_i/2)     * 4;
        libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
            LIBXSMM_X86_INSTR_VMOVUPS, i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0, l_offset, 'z', l_tmp_lo, 0, 0, 0 );
        l_offset = i_ldi * (l_n_i/2 + 4) * 4;
        libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
            LIBXSMM_X86_INSTR_VMOVUPS, i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0, l_offset, 'z', l_tmp_hi, 0, 0, 0 );
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTNE2PS2BF16,
            i_micro_kernel_config->vector_name, l_tmp_lo, l_tmp_hi, l_vreg_start + l_n_i );
        /* vreg (l_vreg_start+l_n_i+1): lower=row(l_n_i/2+8), upper=row(l_n_i/2+12) */
        l_offset = i_ldi * (l_n_i/2 + 8)  * 4;
        libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
            LIBXSMM_X86_INSTR_VMOVUPS, i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0, l_offset, 'z', l_tmp_lo, 0, 0, 0 );
        l_offset = i_ldi * (l_n_i/2 + 12) * 4;
        libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
            LIBXSMM_X86_INSTR_VMOVUPS, i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0, l_offset, 'z', l_tmp_hi, 0, 0, 0 );
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTNE2PS2BF16,
            i_micro_kernel_config->vector_name, l_tmp_lo, l_tmp_hi, l_vreg_start + l_n_i + 1 );
      } else {
        l_offset = i_ldi * l_n_i/2 * i_micro_kernel_config->datatype_size_in;
        libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
                                        LIBXSMM_X86_INSTR_VBROADCASTI32X8,
                                        i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
                                        l_offset, 'z',
                                        l_vreg_start + l_n_i, 0, 0, 0 );
        l_offset = i_ldi * (l_n_i/2 + 4) * i_micro_kernel_config->datatype_size_in;
        libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
                                        LIBXSMM_X86_INSTR_VBROADCASTI32X8,
                                        i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
                                        l_offset, 'z',
                                        l_vreg_start + l_n_i, 7, 0, 0 );
        l_offset = i_ldi * (l_n_i/2 + 8) * i_micro_kernel_config->datatype_size_in;
        libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
                                        LIBXSMM_X86_INSTR_VBROADCASTI32X8,
                                        i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
                                        l_offset, 'z',
                                        l_vreg_start + l_n_i+1, 0, 0, 0 );
        l_offset = i_ldi * (l_n_i/2 + 12) * i_micro_kernel_config->datatype_size_in;
        libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
                                        LIBXSMM_X86_INSTR_VBROADCASTI32X8,
                                        i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
                                        l_offset, 'z',
                                        l_vreg_start + l_n_i+1, 7, 0, 0 );
      }
    }
    /* perform 128bit shuffle */
    for ( l_n_i = 0; l_n_i < 8; l_n_i+=2 ) {
      libxsmm_x86_instruction_vec_compute_3reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VSHUFI64X2,
          i_micro_kernel_config->vector_name, l_vreg_start + l_n_i + 1, l_vreg_start + l_n_i , i_b_start + 4*l_n + l_n_i/2, 0x88 );

      libxsmm_x86_instruction_vec_compute_3reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VSHUFI64X2,
          i_micro_kernel_config->vector_name, l_vreg_start + l_n_i + 1, l_vreg_start + l_n_i, i_b_start + 4*l_n + l_n_i/2 +4, 0xdd );
    }
    /* transpose four 4x4 blocks */
    libxsmm_generator_transform_four_4x4_32bit_norm_to_normt_avx512( io_generated_code, i_micro_kernel_config->vector_name, i_b_start + 4*l_n, l_vreg_start );
    /* transpose four 4x4 blocks */
    libxsmm_generator_transform_four_4x4_32bit_norm_to_normt_avx512( io_generated_code, i_micro_kernel_config->vector_name, i_b_start + 4*l_n + 4, l_vreg_start );

    for ( l_n_i = 0; l_n_i < 8; l_n_i++ ) {
      l_offset = i_ldo * l_n_i * 4;
      libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
          LIBXSMM_X86_INSTR_VMOVDQU64,
          o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
          l_offset,
          'z',
          i_b_start + l_n_i, 0, 0, 1 );
    }

    /* advance output pointer */
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, o_gp_reg, (long long)4 * 16 );
    /* advance input pointer */
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, i_gp_reg, (long long)i_ldi * 16 * l_in_dsize);

    /* close n loop */
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_CMPQ, i_gp_reg_n_loop, 2 );
    libxsmm_x86_instruction_jump_back_to_label( io_generated_code, LIBXSMM_X86_INSTR_JL, io_loop_label_tracker );

    /* advance output pointer */
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_SUBQ, o_gp_reg, 2LL * 4 * 16 - 2LL * 16 * i_ldo);
    /* advance input pointer */
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_SUBQ, i_gp_reg, (long long)2 * i_ldi * 16 * l_in_dsize - (long long)i_K * l_in_dsize / 2);

    /* close m loop */
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_CMPQ, i_gp_reg_m_loop, 2 );
    libxsmm_x86_instruction_jump_back_to_label( io_generated_code, LIBXSMM_X86_INSTR_JL, io_loop_label_tracker );

    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_SUBQ,  i_gp_reg, ((long long)i_K * l_in_dsize));
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_SUBQ,  o_gp_reg, ((long long)4 * 16 * i_ldo) );

    libxsmm_x86_instruction_pop_reg( io_generated_code, l_gp_temp );
    libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_n_loop );
    libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_m_loop );
  } else {
    unsigned int l_load_instr  = LIBXSMM_X86_INSTR_MOVD;
    unsigned int l_store_instr = LIBXSMM_X86_INSTR_MOVD;
    unsigned int l_gp_temp = LIBXSMM_X86_GP_REG_R11;
    unsigned int i_gp_reg_m_loop = LIBXSMM_X86_GP_REG_R12;
    unsigned int i_gp_reg_n_loop = LIBXSMM_X86_GP_REG_R13;
    unsigned int i_gp_reg_in = i_gp_reg;
    unsigned int i_gp_reg_out = o_gp_reg;

    /* save l_gp_temp to stack */
    libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_m_loop );
    libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_n_loop );
    libxsmm_x86_instruction_push_reg( io_generated_code, l_gp_temp );

    /* m loop header */
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_m_loop, 0);
    libxsmm_x86_instruction_register_jump_back_label( io_generated_code, io_loop_label_tracker );
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ,
                                     i_gp_reg_m_loop, 1 );

    /* n loop header */
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_n_loop, 0);
    libxsmm_x86_instruction_register_jump_back_label( io_generated_code, io_loop_label_tracker );
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ,
                                     i_gp_reg_n_loop, 1 );

    /* actual transpose */
    libxsmm_x86_instruction_alu_mem( io_generated_code, l_load_instr,
                                     i_gp_reg_in, LIBXSMM_X86_GP_REG_UNDEF, 0, 0,
                                     l_gp_temp, 0 );

    libxsmm_x86_instruction_alu_mem( io_generated_code, l_store_instr,
                                     i_gp_reg_out, LIBXSMM_X86_GP_REG_UNDEF, 0, 0,
                                     l_gp_temp, 1 );

    /* advance input pointer */
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ,
                                     i_gp_reg_in, (long long)i_ldi * i_micro_kernel_config->datatype_size_in);

    /* advance output pointer */
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ,
                                     i_gp_reg_out, 4);

    /* close n loop */
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_CMPQ, i_gp_reg_n_loop, i_M );
    libxsmm_x86_instruction_jump_back_to_label( io_generated_code, LIBXSMM_X86_INSTR_JL, io_loop_label_tracker );

    /* advance output pointer */
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ,
                                     i_gp_reg_out, ((long long)i_ldo * 4) - ((long long)i_M*4) );

    /* advance input pointer */
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_SUBQ,
                                     i_gp_reg_in, ((long long)i_ldi * i_micro_kernel_config->datatype_size_in * i_M) - ((long long)4) );

    /* close m loop */
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_CMPQ, i_gp_reg_m_loop, i_K/(4/i_micro_kernel_config->datatype_size_in) );
    libxsmm_x86_instruction_jump_back_to_label( io_generated_code, LIBXSMM_X86_INSTR_JL, io_loop_label_tracker );

    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_SUBQ,  i_gp_reg_in, ((long long)i_K * i_micro_kernel_config->datatype_size_in ));
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_SUBQ,  i_gp_reg_out, ((long long)i_ldo * i_K * i_micro_kernel_config->datatype_size_in) );

    /* restore l_gp_temp */
    libxsmm_x86_instruction_pop_reg( io_generated_code, l_gp_temp );
    libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_n_loop );
    libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_m_loop );
  }
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_trans_KxN_16bit( libxsmm_generated_code*           io_generated_code,
                                                               libxsmm_loop_label_tracker*        io_loop_label_tracker,
                                                               const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                               const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                               unsigned int                       i_N,
                                                               unsigned int                       i_K,
                                                               unsigned int                       i_ldi,
                                                               unsigned int                       i_ldo,
                                                               unsigned int                       i_gp_reg,
                                                               unsigned int                       o_gp_reg ) {
  if (i_K == 32 && (i_N % 8 == 0)) {
    unsigned int l_gp_temp = LIBXSMM_X86_GP_REG_R11;
    unsigned int gp_reg_gemm_scratch = LIBXSMM_X86_GP_REG_R12;
    unsigned int i_gp_reg_n_loop = LIBXSMM_X86_GP_REG_R13;
    unsigned long long l_mask;
    unsigned int i = 0;
    unsigned int i_mask_reg_0 = 7;
    unsigned int i_mask_reg_1 = 6;
    unsigned int i_mask_reg_2 = 5;
    unsigned int l_mask_regs[4] = { 0 };
    unsigned int l_n_trips = i_N/8;

    /* use full 128-bit loads */
    l_mask_regs[0] = 0;            l_mask_regs[1] = i_mask_reg_0;
    l_mask_regs[2] = i_mask_reg_1; l_mask_regs[3] = i_mask_reg_2;

    libxsmm_x86_instruction_push_reg( io_generated_code, gp_reg_gemm_scratch );
    libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_n_loop );
    libxsmm_x86_instruction_push_reg( io_generated_code, l_gp_temp );

    /* Store reserved zmms  */
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_GEMM_SCRATCH_PTR, gp_reg_gemm_scratch );
    for (i = 0; i < i_micro_kernel_config->reserved_zmms; i++) {
      libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
          LIBXSMM_X86_INSTR_VMOVDQU64, gp_reg_gemm_scratch, LIBXSMM_X86_GP_REG_UNDEF, 0, i*64, 'z', i, 0, 0, 1 );
    }
    /* Store reserved masks */
    for (i = 0; i < 3; i++) {
      /* Mask move store to memory location gp_reg_gemm_scratch + i_micro_kernel_config->reserved_zmms * 64 */
      libxsmm_x86_instruction_mask_move_mem(io_generated_code, LIBXSMM_X86_INSTR_KMOVD_ST, gp_reg_gemm_scratch,
        LIBXSMM_X86_GP_REG_UNDEF, 0, i_micro_kernel_config->reserved_zmms * 64 + i * 4, l_mask_regs[i + 1]);
    }

    /* set the masks for the load+blend stage */
    l_mask = 0x00f0;
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_MOVQ, l_gp_temp, l_mask );
    libxsmm_x86_instruction_mask_move( io_generated_code, LIBXSMM_X86_INSTR_KMOVD_GPR_LD, l_gp_temp, i_mask_reg_0 );
    l_mask = 0x0f00;
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_MOVQ, l_gp_temp, l_mask );
    libxsmm_x86_instruction_mask_move( io_generated_code, LIBXSMM_X86_INSTR_KMOVD_GPR_LD, l_gp_temp, i_mask_reg_1 );
    l_mask = 0xf000;
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_MOVQ, l_gp_temp, l_mask );
    libxsmm_x86_instruction_mask_move( io_generated_code, LIBXSMM_X86_INSTR_KMOVD_GPR_LD, l_gp_temp, i_mask_reg_2 );

    /* open n loop */
    if (l_n_trips > 1) {
      libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_MOVQ, i_gp_reg_n_loop, 0);
      libxsmm_x86_instruction_register_jump_back_label( io_generated_code, io_loop_label_tracker );
      libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, i_gp_reg_n_loop, 1 );
    }

    /* load 8 registers with four quarter rows */
    libxsmm_generator_transform_Xway_quarter_load_blend_avx512( io_generated_code, i_micro_kernel_config->vector_name,
                                                                i_gp_reg, 0, i_ldi * i_micro_kernel_config->datatype_size_in,
                                                                LIBXSMM_X86_INSTR_VBROADCASTI32X4, 8, l_mask_regs, 32, 0 );

    if (l_n_trips > 1) {
      /* advance input pointer */
      libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ,  i_gp_reg, (long long)i_micro_kernel_config->datatype_size_in * 8 );
    }

    /* 3-stage shuffle */
    libxsmm_generator_transform_four_8x8_16bit_norm_to_normt_avx512( io_generated_code, i_micro_kernel_config->vector_name, 0, 8);

    /* storing 8 registers */
    libxsmm_generator_transform_Xway_full_store_avx_avx512( io_generated_code, i_micro_kernel_config->vector_name,
                                                            o_gp_reg, 8, i_ldo * i_micro_kernel_config->datatype_size_in,
                                                            LIBXSMM_X86_INSTR_VMOVDQU64, 0, 0, 8 );

    if (l_n_trips > 1) {
      /* advance output pointer */
      libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, o_gp_reg, (long long)8 * i_ldo * i_micro_kernel_config->datatype_size_in );

      /* close n loop */
      libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_CMPQ, i_gp_reg_n_loop, l_n_trips );
      libxsmm_x86_instruction_jump_back_to_label( io_generated_code, LIBXSMM_X86_INSTR_JL, io_loop_label_tracker );

      /* advance input pointer */
      libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_SUBQ, i_gp_reg, (long long)l_n_trips * i_micro_kernel_config->datatype_size_in * 8);
      /* advance output pointer */
      libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_SUBQ, o_gp_reg, (long long)l_n_trips * 8 * i_ldo * i_micro_kernel_config->datatype_size_in );
    }

    /* Restore reserved zmms  */
    for (i = 0; i < i_micro_kernel_config->reserved_zmms; i++) {
      libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
          LIBXSMM_X86_INSTR_VMOVDQU64, gp_reg_gemm_scratch, LIBXSMM_X86_GP_REG_UNDEF, 0, i*64, 'z', i, 0, 0, 0 );
    }
    for (i = 0; i < 3; i++) {
      /* Mask move load to memory location gp_reg_gemm_scratch + i_micro_kernel_config->reserved_zmms * 64 */
      libxsmm_x86_instruction_mask_move_mem(io_generated_code, LIBXSMM_X86_INSTR_KMOVD_LD, gp_reg_gemm_scratch,
        LIBXSMM_X86_GP_REG_UNDEF, 0, i_micro_kernel_config->reserved_zmms * 64 + i * 4, l_mask_regs[i + 1]);
    }

    libxsmm_x86_instruction_pop_reg( io_generated_code, l_gp_temp );
    libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_n_loop );
    libxsmm_x86_instruction_pop_reg( io_generated_code, gp_reg_gemm_scratch );
  } else {
    unsigned int l_load_instr  = LIBXSMM_X86_INSTR_MOVW;
    unsigned int l_store_instr = LIBXSMM_X86_INSTR_MOVW;
    unsigned int l_gp_temp = LIBXSMM_X86_GP_REG_R11;
    unsigned int i_gp_reg_m_loop = LIBXSMM_X86_GP_REG_R12;
    unsigned int i_gp_reg_n_loop = LIBXSMM_X86_GP_REG_R13;
    unsigned int i_gp_reg_in = i_gp_reg;
    unsigned int i_gp_reg_out = o_gp_reg;

    /* save l_gp_temp to stack */
    libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_m_loop );
    libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_n_loop );
    libxsmm_x86_instruction_push_reg( io_generated_code, l_gp_temp );

    /* m loop header */
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_m_loop, 0);
    libxsmm_x86_instruction_register_jump_back_label( io_generated_code, io_loop_label_tracker );
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ,
                                     i_gp_reg_m_loop, 1 );

    /* n loop header */
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_n_loop, 0);
    libxsmm_x86_instruction_register_jump_back_label( io_generated_code, io_loop_label_tracker );
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ,
                                     i_gp_reg_n_loop, 1 );

    /* actual transpose */
    libxsmm_x86_instruction_alu_mem( io_generated_code, l_load_instr,
                                     i_gp_reg_in, LIBXSMM_X86_GP_REG_UNDEF, 0, 0,
                                     l_gp_temp, 0 );

    libxsmm_x86_instruction_alu_mem( io_generated_code, l_store_instr,
                                     i_gp_reg_out, LIBXSMM_X86_GP_REG_UNDEF, 0, 0,
                                     l_gp_temp, 1 );

    /* advance input pointer */
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ,
                                     i_gp_reg_in, (long long)i_ldi * 2);

    /* advance output pointer */
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ,
                                     i_gp_reg_out, 2);

    /* close n loop */
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_CMPQ, i_gp_reg_n_loop, i_K );
    libxsmm_x86_instruction_jump_back_to_label( io_generated_code, LIBXSMM_X86_INSTR_JL, io_loop_label_tracker );

    /* advance output pointer */
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ,
                                     i_gp_reg_out, ((long long)i_ldo * 2) - ((long long)2 * i_K) );

    /* advance input pointer */
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_SUBQ,
                                     i_gp_reg_in, ((long long)i_ldi * 2 * i_K) - ((long long)2) );

    /* close m loop */
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_CMPQ, i_gp_reg_m_loop, i_N );
    libxsmm_x86_instruction_jump_back_to_label( io_generated_code, LIBXSMM_X86_INSTR_JL, io_loop_label_tracker );

    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_SUBQ,  i_gp_reg_in, ((long long)2 * i_N));
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_SUBQ,  i_gp_reg_out, ((long long)i_ldo * 2 * i_N) );

    /* restore l_gp_temp */
    libxsmm_x86_instruction_pop_reg( io_generated_code, l_gp_temp );
    libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_n_loop );
    libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_m_loop );
  }
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_trans_KxN_8bit( libxsmm_generated_code*            io_generated_code,
                                                               libxsmm_loop_label_tracker*        io_loop_label_tracker,
                                                               const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                               const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                               unsigned int                       i_N,
                                                               unsigned int                       i_K,
                                                               unsigned int                       i_ldi,
                                                               unsigned int                       i_ldo,
                                                               unsigned int                       i_gp_reg,
                                                               unsigned int                       o_gp_reg ) {
  if (i_K == 64 && (i_N == 32 || i_N == 16)) {
    unsigned int l_gp_temp = LIBXSMM_X86_GP_REG_R11;
    unsigned int gp_reg_gemm_scratch = LIBXSMM_X86_GP_REG_R12;
    unsigned int i_gp_reg_n_loop = LIBXSMM_X86_GP_REG_R13;
    unsigned long long l_mask;
    unsigned int i = 0;
    unsigned int i_mask_reg_0 = 7;
    unsigned int i_mask_reg_1 = 6;
    unsigned int i_mask_reg_2 = 5;
    unsigned int l_mask_regs[4] = { 0 };

    /* use full 128-bit loads */
    l_mask_regs[0] = 0;            l_mask_regs[1] = i_mask_reg_0;
    l_mask_regs[2] = i_mask_reg_1; l_mask_regs[3] = i_mask_reg_2;

    libxsmm_x86_instruction_push_reg( io_generated_code, gp_reg_gemm_scratch );
    libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_n_loop );
    libxsmm_x86_instruction_push_reg( io_generated_code, l_gp_temp );

    /* Store reserved zmms  */
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_GEMM_SCRATCH_PTR, gp_reg_gemm_scratch );
    for (i = 0; i < i_micro_kernel_config->reserved_zmms; i++) {
      libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
          LIBXSMM_X86_INSTR_VMOVDQU64, gp_reg_gemm_scratch, LIBXSMM_X86_GP_REG_UNDEF, 0, i*64, 'z', i, 0, 0, 1 );
    }
    /* Store reserved masks (use 64-bit KMOVQ + 8-byte stride: reserved masks may be
       64-bit wide, e.g. mask_m_lp_cvt for BF8, and a 32-bit KMOVD would truncate them) */
    for (i = 0; i < 3; i++) {
      /* Mask move store to memory location gp_reg_gemm_scratch + i_micro_kernel_config->reserved_zmms * 64 */
      libxsmm_x86_instruction_mask_move_mem(io_generated_code, LIBXSMM_X86_INSTR_KMOVQ_ST, gp_reg_gemm_scratch,
        LIBXSMM_X86_GP_REG_UNDEF, 0, i_micro_kernel_config->reserved_zmms * 64 + i * 8, l_mask_regs[i + 1]);
    }

    /* set the masks for the load+blend stage */
    l_mask = 0x00f0;
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_MOVQ, l_gp_temp, l_mask );
    libxsmm_x86_instruction_mask_move( io_generated_code, LIBXSMM_X86_INSTR_KMOVD_GPR_LD, l_gp_temp, i_mask_reg_0 );
    l_mask = 0x0f00;
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_MOVQ, l_gp_temp, l_mask );
    libxsmm_x86_instruction_mask_move( io_generated_code, LIBXSMM_X86_INSTR_KMOVD_GPR_LD, l_gp_temp, i_mask_reg_1 );
    l_mask = 0xf000;
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_MOVQ, l_gp_temp, l_mask );
    libxsmm_x86_instruction_mask_move( io_generated_code, LIBXSMM_X86_INSTR_KMOVD_GPR_LD, l_gp_temp, i_mask_reg_2 );

    /* open n loop */
    if (i_N == 32) {
      libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_MOVQ, i_gp_reg_n_loop, 0);
      libxsmm_x86_instruction_register_jump_back_label( io_generated_code, io_loop_label_tracker );
      libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, i_gp_reg_n_loop, 1 );
    }

    /* load 16 registers with four quarter rows */
    libxsmm_generator_transform_Xway_quarter_load_blend_avx512( io_generated_code, i_micro_kernel_config->vector_name,
                                                                i_gp_reg, 0, i_ldi * i_micro_kernel_config->datatype_size_in,
                                                                LIBXSMM_X86_INSTR_VBROADCASTI32X4, 16, l_mask_regs, 64, 0 );

    if (i_N == 32) {
      /* advance input pointer */
      libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ,  i_gp_reg, (long long)i_micro_kernel_config->datatype_size_in * 16 );
    }

    /* 4-stage shuffle */
    libxsmm_generator_transform_four_16x16_08bit_norm_to_normt_avx512( io_generated_code, i_micro_kernel_config->vector_name, 0, 16 );

    /* storing 16 registers */
    libxsmm_generator_transform_Xway_full_store_avx_avx512( io_generated_code, i_micro_kernel_config->vector_name,
                                                            o_gp_reg, 0, i_ldo * i_micro_kernel_config->datatype_size_in,
                                                            LIBXSMM_X86_INSTR_VMOVDQU64, 0, 0, 16 );

    if (i_N == 32) {
      /* advance output pointer */
      libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, o_gp_reg, (long long)16 * i_ldo * i_micro_kernel_config->datatype_size_in );

      /* close n loop */
      libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_CMPQ, i_gp_reg_n_loop, 2 );
      libxsmm_x86_instruction_jump_back_to_label( io_generated_code, LIBXSMM_X86_INSTR_JL, io_loop_label_tracker );

      /* advance input pointer */
      libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_SUBQ, i_gp_reg, (long long)i_micro_kernel_config->datatype_size_in * 32 );
      /* advance output pointer */
      libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_SUBQ, o_gp_reg, (long long)32 * i_ldo * i_micro_kernel_config->datatype_size_in );
    }

    /* Restore reserved zmms  */
    for (i = 0; i < i_micro_kernel_config->reserved_zmms; i++) {
      libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
          LIBXSMM_X86_INSTR_VMOVDQU64, gp_reg_gemm_scratch, LIBXSMM_X86_GP_REG_UNDEF, 0, i*64, 'z', i, 0, 0, 0 );
    }
    /* Restore reserved masks (64-bit KMOVQ + 8-byte stride to match the store above) */
    for (i = 0; i < 3; i++) {
      /* Mask move load to memory location gp_reg_gemm_scratch + i_micro_kernel_config->reserved_zmms * 64 */
      libxsmm_x86_instruction_mask_move_mem(io_generated_code, LIBXSMM_X86_INSTR_KMOVQ_LD, gp_reg_gemm_scratch,
        LIBXSMM_X86_GP_REG_UNDEF, 0, i_micro_kernel_config->reserved_zmms * 64 + i * 8, l_mask_regs[i + 1]);
    }

    libxsmm_x86_instruction_pop_reg( io_generated_code, l_gp_temp );
    libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_n_loop );
    libxsmm_x86_instruction_pop_reg( io_generated_code, gp_reg_gemm_scratch );
  } else {
    unsigned int l_load_instr  = LIBXSMM_X86_INSTR_MOVB;
    unsigned int l_store_instr = LIBXSMM_X86_INSTR_MOVB;
    unsigned int l_gp_temp = LIBXSMM_X86_GP_REG_R11;
    unsigned int i_gp_reg_m_loop = LIBXSMM_X86_GP_REG_R12;
    unsigned int i_gp_reg_n_loop = LIBXSMM_X86_GP_REG_R13;
    unsigned int i_gp_reg_in = i_gp_reg;
    unsigned int i_gp_reg_out = o_gp_reg;

    /* save l_gp_temp to stack */
    libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_m_loop );
    libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_n_loop );
    libxsmm_x86_instruction_push_reg( io_generated_code, l_gp_temp );

    /* m loop header */
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_m_loop, 0);
    libxsmm_x86_instruction_register_jump_back_label( io_generated_code, io_loop_label_tracker );
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ,
                                     i_gp_reg_m_loop, 1 );

    /* n loop header */
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_n_loop, 0);
    libxsmm_x86_instruction_register_jump_back_label( io_generated_code, io_loop_label_tracker );
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ,
                                     i_gp_reg_n_loop, 1 );

    /* actual transpose */
    libxsmm_x86_instruction_alu_mem( io_generated_code, l_load_instr,
                                     i_gp_reg_in, LIBXSMM_X86_GP_REG_UNDEF, 0, 0,
                                     l_gp_temp, 0 );

    libxsmm_x86_instruction_alu_mem( io_generated_code, l_store_instr,
                                     i_gp_reg_out, LIBXSMM_X86_GP_REG_UNDEF, 0, 0,
                                     l_gp_temp, 1 );

    /* advance input pointer */
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ,
                                     i_gp_reg_in, (long long)i_ldi * 1);

    /* advance output pointer */
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ,
                                     i_gp_reg_out, 1);

    /* close n loop */
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_CMPQ, i_gp_reg_n_loop, i_K );
    libxsmm_x86_instruction_jump_back_to_label( io_generated_code, LIBXSMM_X86_INSTR_JL, io_loop_label_tracker );

    /* advance output pointer */
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ,
                                     i_gp_reg_out, ((long long)i_ldo * 1) - ((long long)1 * i_K) );

    /* advance input pointer */
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_SUBQ,
                                     i_gp_reg_in, ((long long)i_ldi * 1 * i_K) - ((long long)1) );

    /* close m loop */
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_CMPQ, i_gp_reg_m_loop, i_N );
    libxsmm_x86_instruction_jump_back_to_label( io_generated_code, LIBXSMM_X86_INSTR_JL, io_loop_label_tracker );

    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_SUBQ,  i_gp_reg_in, ((long long)1 * i_N));
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_SUBQ,  i_gp_reg_out, ((long long)i_ldo * i_N) );

    /* restore l_gp_temp */
    libxsmm_x86_instruction_pop_reg( io_generated_code, l_gp_temp );
    libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_n_loop );
    libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_m_loop );
  }
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_convert_KxM_bf8_to_vnni4( libxsmm_generated_code*           io_generated_code,
                                                                         libxsmm_loop_label_tracker*        io_loop_label_tracker,
                                                                         const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                         const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                         unsigned int                       i_m_tiles,
                                                                         unsigned int                       i_K,
                                                                         unsigned int                       i_ldi,
                                                                         unsigned int                       i_ldo,
                                                                         unsigned int                       i_gp_reg,
                                                                         unsigned int                       o_gp_reg ) {
  unsigned int ik = 0, uk = 0, im = 0;
  unsigned int l_vreg_start = i_micro_kernel_config->reserved_zmms;
  unsigned int cnt_reg = LIBXSMM_X86_GP_REG_R11;
  char l_vname_ld = (i_m_tiles <= 2) ? ((i_m_tiles == 1) ? 'x' :  'y') : 'z';
  char l_vname_st = 'z';
  unsigned int l_vlen = 64;
  unsigned int l_vreg_k0 = l_vreg_start + 0;
  unsigned int l_vreg_k1 = l_vreg_start + 1;
  unsigned int l_vreg_k2 = l_vreg_start + 2;
  unsigned int l_vreg_k3 = l_vreg_start + 3;
  unsigned int l_vreg_cpy = i_micro_kernel_config->tmp_reg0;
  unsigned int k_unroll = 4;

  /* Restrict unrolling in case of sigmoid fusion */
  if (i_micro_kernel_config->fused_sigmoid > 0) {
    k_unroll = 1;
  }

  while (i_K % (4 * k_unroll) != 0 && k_unroll > 1) {
    k_unroll--;
  }

  for (im = 0; im < i_m_tiles; im += 4) {
    libxsmm_x86_instruction_push_reg( io_generated_code, cnt_reg );
    libxsmm_generator_gemm_header_dequant_loop_amx( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, cnt_reg );
    for (uk = 0; uk < k_unroll; uk++) {
      l_vreg_k0 = l_vreg_start + 0 + uk * 4;
      l_vreg_k1 = l_vreg_start + 1 + uk * 4;
      l_vreg_k2 = l_vreg_start + 2 + uk * 4;
      l_vreg_k3 = l_vreg_start + 3 + uk * 4;
      for (ik = 0; ik < 4; ik++) {
        libxsmm_x86_instruction_unified_vec_move( io_generated_code,
            LIBXSMM_X86_INSTR_VMOVDQU8,
            i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
            ik * i_ldi + i_ldi * 4 * uk + (im/4) * 64,
            l_vname_ld,
            l_vreg_start + ik + uk * 4, (im + 4 >= i_m_tiles) ? i_micro_kernel_config->mask_m_lp_cvt : 0, i_micro_kernel_config->mask_m_lp_cvt, 0 );
        if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) > 0) {
          libxsmm_x86_instruction_prefetch(io_generated_code,
              LIBXSMM_X86_INSTR_PREFETCHT0,
              i_gp_reg,
              LIBXSMM_X86_GP_REG_UNDEF, 0,
              (int)((long long)ik * i_ldi + (long long)i_ldi * 4 * uk + (im/4) * 64 + (long long)i_xgemm_desc->c1) );
        }
      }
    }
    for (uk = 0; uk < k_unroll; uk++) {
      unsigned int l_vnni_blend_lo = (i_m_tiles <= 2) ? i_micro_kernel_config->perm_table_vnni_lo : i_micro_kernel_config->perm_table_vnni_lo_fullblend;
      unsigned int l_vnni_blend_hi = (i_m_tiles <= 2) ? i_micro_kernel_config->perm_table_vnni_hi : i_micro_kernel_config->perm_table_vnni_hi_fullblend;
      l_vreg_k0 = l_vreg_start + 0 + uk * 4;
      l_vreg_k1 = l_vreg_start + 1 + uk * 4;
      l_vreg_k2 = l_vreg_start + 2 + uk * 4;
      l_vreg_k3 = l_vreg_start + 3 + uk * 4;
      libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VMOVDQU64_LD, i_micro_kernel_config->vector_name,
          l_vreg_k0, LIBXSMM_X86_VEC_REG_UNDEF, l_vreg_cpy, 0, 0, 0, LIBXSMM_X86_IMM_UNDEF );
      libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2B, i_micro_kernel_config->vector_name,
          l_vreg_k1, l_vnni_blend_lo, l_vreg_k0, 0, 0, 0, LIBXSMM_X86_IMM_UNDEF );
      libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2B, i_micro_kernel_config->vector_name,
          l_vreg_cpy, l_vnni_blend_hi, l_vreg_k1, 0, 0, 0, LIBXSMM_X86_IMM_UNDEF );

      libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VMOVDQU64_LD, i_micro_kernel_config->vector_name,
          l_vreg_k2, LIBXSMM_X86_VEC_REG_UNDEF, l_vreg_cpy, 0, 0, 0, LIBXSMM_X86_IMM_UNDEF );
      libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2B, i_micro_kernel_config->vector_name,
          l_vreg_k3, l_vnni_blend_lo, l_vreg_k2, 0, 0, 0, LIBXSMM_X86_IMM_UNDEF );
      libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2B, i_micro_kernel_config->vector_name,
          l_vreg_cpy, l_vnni_blend_hi, l_vreg_k3, 0, 0, 0, LIBXSMM_X86_IMM_UNDEF );


      if (i_m_tiles >= 3) {
        libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VMOVDQU64_LD, i_micro_kernel_config->vector_name,
            l_vreg_k0, LIBXSMM_X86_VEC_REG_UNDEF, l_vreg_cpy, 0, 0, 0, LIBXSMM_X86_IMM_UNDEF );
        libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name,
                                                                l_vreg_k2, i_micro_kernel_config->vnni_perm_reg2, l_vreg_k0, 0, 0, 0, LIBXSMM_X86_IMM_UNDEF );
        libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name,
                                                                l_vreg_cpy, i_micro_kernel_config->vnni_perm_reg3, l_vreg_k2, 0, 0, 0, LIBXSMM_X86_IMM_UNDEF );
        if (i_m_tiles == 3) {
          libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name,
                                                                l_vreg_k3, i_micro_kernel_config->vnni_perm_reg2, l_vreg_k1, 0, 0, 0, LIBXSMM_X86_IMM_UNDEF );
        } else {
          libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VMOVDQU64_LD, i_micro_kernel_config->vector_name,
              l_vreg_k1, LIBXSMM_X86_VEC_REG_UNDEF, l_vreg_cpy, 0, 0, 0, LIBXSMM_X86_IMM_UNDEF );
          libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name,
                                                                l_vreg_k3, i_micro_kernel_config->vnni_perm_reg2, l_vreg_k1, 0, 0, 0, LIBXSMM_X86_IMM_UNDEF );
          libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name,
                                                                 l_vreg_cpy, i_micro_kernel_config->vnni_perm_reg3, l_vreg_k3, 0, 0, 0, LIBXSMM_X86_IMM_UNDEF );
        }
      } else {
        libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name,
                                                                l_vreg_k2, i_micro_kernel_config->vnni_perm_reg2, l_vreg_k0, 0, 0, 0, LIBXSMM_X86_IMM_UNDEF );
        if (i_m_tiles > 1) {
          libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name,
                                                                  l_vreg_k3, i_micro_kernel_config->vnni_perm_reg2, l_vreg_k1, 0, 0, 0, LIBXSMM_X86_IMM_UNDEF );
        }
      }
    }
    for (uk = 0; uk < k_unroll; uk++) {
      l_vreg_k0 = l_vreg_start + 0 + uk * 4;
      l_vreg_k1 = l_vreg_start + 1 + uk * 4;
      l_vreg_k2 = l_vreg_start + 2 + uk * 4;
      l_vreg_k3 = l_vreg_start + 3 + uk * 4;

      if (i_m_tiles >= 3) {
        libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
            LIBXSMM_X86_INSTR_VMOVUPS,
            o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
            0 + i_ldo * 4 * uk + (im/4)*256,
            l_vname_st,
            l_vreg_k0, 0, 0, 1 );

        libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
            LIBXSMM_X86_INSTR_VMOVUPS,
            o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
            l_vlen + i_ldo * 4 * uk + (im/4)*256,
            l_vname_st,
            l_vreg_k2, 0, 0, 1 );

        libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
            LIBXSMM_X86_INSTR_VMOVUPS,
            o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
            2*l_vlen + i_ldo * 4 * uk + (im/4)*256,
            l_vname_st,
            l_vreg_k1, (i_m_tiles == 3) ? i_micro_kernel_config->mask_m_fp32 : 0, 0, 1 );

        if (i_m_tiles > 3) {
          libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
              LIBXSMM_X86_INSTR_VMOVUPS,
              o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
              3*l_vlen + i_ldo * 4 * uk + (im/4)*256,
              l_vname_st,
              l_vreg_k3, (i_m_tiles == 4) ? i_micro_kernel_config->mask_m_fp32 : 0, 0, 1 );
        }
      } else {
        libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
            LIBXSMM_X86_INSTR_VMOVUPS,
            o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
            0 + i_ldo * 4 * uk,
            l_vname_st,
            l_vreg_k0, (i_m_tiles == 1) ? i_micro_kernel_config->mask_m_fp32 : 0, 0, 1 );

        if (i_m_tiles > 1) {
          libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
              LIBXSMM_X86_INSTR_VMOVUPS,
              o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
              l_vlen + i_ldo * 4 * uk,
              l_vname_st,
              l_vreg_k1, i_micro_kernel_config->mask_m_fp32, 0, 1 );
        }
      }
    }

    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg, (long long)i_ldi * 4 * k_unroll );
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, o_gp_reg, (long long)i_ldo * 4 * k_unroll );
    libxsmm_generator_gemm_footer_dequant_loop_amx( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, cnt_reg, i_K/(4*k_unroll));
    libxsmm_x86_instruction_pop_reg( io_generated_code, cnt_reg );
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, i_gp_reg, (long long)i_ldi * i_K);
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, o_gp_reg, (long long)i_ldo * i_K);
  }
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_convert_KxM_bf16_to_vnni2( libxsmm_generated_code*           io_generated_code,
                                                                         libxsmm_loop_label_tracker*        io_loop_label_tracker,
                                                                         const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                         const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                         unsigned int                       i_m_tiles,
                                                                         unsigned int                       i_K,
                                                                         unsigned int                       i_ldi,
                                                                         unsigned int                       i_ldo,
                                                                         unsigned int                       i_gp_reg,
                                                                         unsigned int                       o_gp_reg ) {
  unsigned int im = 0, l_vlen = 32;
  unsigned int l_vreg_start = i_micro_kernel_config->reserved_zmms;
  unsigned int cnt_reg = LIBXSMM_X86_GP_REG_R11;
  unsigned int aux_reg = LIBXSMM_X86_GP_REG_R10;
  unsigned int aux_reg2 = LIBXSMM_X86_GP_REG_RCX;
  unsigned int aux_reg3 = LIBXSMM_X86_GP_REG_RBX;
  unsigned int l_gp_reg_idx = LIBXSMM_X86_GP_REG_UNDEF;
  unsigned int l_scale = 0;
  unsigned int l_ld_coeff = 1;
  unsigned int l_pf_reg = i_gp_reg;

  if ( libxsmm_is_runtime_set_lda_gemm( i_xgemm_desc ) != 0 ) {
    l_gp_reg_idx = aux_reg;
    l_scale = 2;
    l_ld_coeff = 0;
    libxsmm_x86_instruction_push_reg( io_generated_code, aux_reg );
    libxsmm_x86_instruction_push_reg( io_generated_code, aux_reg2 );
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_LDA_VAL, aux_reg);
    libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, aux_reg, aux_reg2);
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, aux_reg2, 4);
    if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) > 0) {
      l_pf_reg = aux_reg3;
      libxsmm_x86_instruction_push_reg( io_generated_code, aux_reg3 );
      libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg, aux_reg3);
      libxsmm_x86_instruction_alu_mem( io_generated_code, LIBXSMM_X86_INSTR_ADDQ_R_RM, LIBXSMM_X86_GP_REG_RBP, LIBXSMM_X86_GP_REG_UNDEF, 0,
                    libxsmm_generator_gemm_get_rbp_relative_offset(LIBXSMM_GEMM_STACK_VAR_STRIDE_A_VAL), aux_reg3, 0);
    }
  }
  libxsmm_x86_instruction_push_reg( io_generated_code, cnt_reg );
  libxsmm_generator_gemm_header_dequant_loop_amx( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, cnt_reg );
  for (im = 0; im < i_m_tiles; im += 2) {
    unsigned int l_vreg_lo = l_vreg_start + (im+0) % (32-l_vreg_start);
    unsigned int l_vreg_hi = l_vreg_start + (im+1) % (32-l_vreg_start);
    unsigned int l_vreg_hi_cpy = i_micro_kernel_config->tmp_reg0;
    unsigned int l_process_even_half = ((im + 2 < i_m_tiles) || i_m_tiles == 2 || ((im + 2 >= i_m_tiles-1) && (i_m_tiles > 3))) ? 1 : 0;

    libxsmm_x86_instruction_unified_vec_move( io_generated_code,
        LIBXSMM_X86_INSTR_VMOVDQU16,
        i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
        (im/2) * l_vlen * 2,
        i_micro_kernel_config->vector_name,
        l_vreg_lo, (im + 2 >= i_m_tiles) ? i_micro_kernel_config->mask_m_lp_cvt : 0, i_micro_kernel_config->mask_m_lp_cvt, 0 );

    if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) > 0) {
      libxsmm_x86_instruction_prefetch(io_generated_code,
          LIBXSMM_X86_INSTR_PREFETCHT0,
          l_pf_reg,
          LIBXSMM_X86_GP_REG_UNDEF, 0,
          (int)((long long)(im/2) * l_vlen * 2 + (long long)i_xgemm_desc->c1 * l_ld_coeff) );
    }

    libxsmm_x86_instruction_unified_vec_move( io_generated_code,
        LIBXSMM_X86_INSTR_VMOVDQU16,
        i_gp_reg, l_gp_reg_idx, l_scale,
        (im/2) * l_vlen * 2 + l_ld_coeff * i_ldi * 2,
        i_micro_kernel_config->vector_name,
        l_vreg_hi, (im + 2 >= i_m_tiles) ? i_micro_kernel_config->mask_m_lp_cvt : 0, i_micro_kernel_config->mask_m_lp_cvt, 0 );

    if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) > 0) {
      libxsmm_x86_instruction_prefetch(io_generated_code,
          LIBXSMM_X86_INSTR_PREFETCHT0,
          l_pf_reg,
          l_gp_reg_idx, l_scale,
          (int)((long long)(im/2) * l_vlen * 2 + (long long)l_ld_coeff * i_ldi * 2 + (long long)i_xgemm_desc->c1 * l_ld_coeff) );
    }

    if ( l_process_even_half ) {
      libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VMOVDQU64_LD, i_micro_kernel_config->vector_name,
                                                              l_vreg_hi, LIBXSMM_X86_VEC_REG_UNDEF, l_vreg_hi_cpy, 0, 0, 0, LIBXSMM_X86_IMM_UNDEF );
    }
    libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name,
                                                            l_vreg_lo, i_micro_kernel_config->perm_table_vnni_lo, l_vreg_hi, 0, 0, 0, LIBXSMM_X86_IMM_UNDEF );
    if ( l_process_even_half) {
      libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name,
                                                              l_vreg_lo, i_micro_kernel_config->perm_table_vnni_hi, l_vreg_hi_cpy, 0, 0, 0, LIBXSMM_X86_IMM_UNDEF );
    }

    libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
        LIBXSMM_X86_INSTR_VMOVUPS,
        o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
        im * l_vlen * 2,
        i_micro_kernel_config->vector_name,
        l_vreg_hi, ((im + 2 >= i_m_tiles) && (l_process_even_half == 0)) ? i_micro_kernel_config->mask_m_fp32 : 0, 0, 1 );

    if (l_process_even_half) {
      libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
          LIBXSMM_X86_INSTR_VMOVUPS,
          o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
          im * l_vlen * 2 + 64,
          i_micro_kernel_config->vector_name,
          l_vreg_hi_cpy, (im + 2 >= i_m_tiles) ? i_micro_kernel_config->mask_m_fp32 : 0, 0, 1 );
    }
  }

  if ( libxsmm_is_runtime_set_lda_gemm( i_xgemm_desc ) != 0 ) {
    libxsmm_x86_instruction_alu_reg( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, aux_reg2, i_gp_reg );
    if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) > 0) {
      libxsmm_x86_instruction_alu_reg( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, aux_reg2, l_pf_reg );
    }
  } else {
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg, (long long)i_ldi * 4 );
  }
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, o_gp_reg, (long long)i_ldo * 4 );
  libxsmm_generator_gemm_footer_dequant_loop_amx( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, cnt_reg, i_K/2);
  libxsmm_x86_instruction_pop_reg( io_generated_code, cnt_reg );
  if ( libxsmm_is_runtime_set_lda_gemm( i_xgemm_desc ) != 0 ) {
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, l_gp_reg_idx, (long long)i_K * 2);
    libxsmm_x86_instruction_alu_reg( io_generated_code, LIBXSMM_X86_INSTR_SUBQ, i_gp_reg, l_gp_reg_idx );
    if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) > 0) {
      libxsmm_x86_instruction_pop_reg( io_generated_code, aux_reg3 );
    }
    libxsmm_x86_instruction_pop_reg( io_generated_code, aux_reg2 );
    libxsmm_x86_instruction_pop_reg( io_generated_code, aux_reg );
  } else {
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, i_gp_reg, (long long)i_ldi * i_K * 2 );
  }
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, o_gp_reg, (long long)i_ldo * i_K * 2 );
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_convert_KxM_f32_to_bf16_vnni2( libxsmm_generated_code*           io_generated_code,
                                                                              libxsmm_loop_label_tracker*        io_loop_label_tracker,
                                                                              const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                              const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                              unsigned int                       i_m_tiles,
                                                                              unsigned int                       i_K,
                                                                              unsigned int                       i_ldi,
                                                                              unsigned int                       i_ldo,
                                                                              unsigned int                       i_gp_reg,
                                                                              unsigned int                       o_gp_reg ) {
  unsigned int im = 0, l_vlen = 32;
  unsigned int l_vreg_start  = i_micro_kernel_config->reserved_zmms;
  unsigned int l_cvt_tmp_reg = i_micro_kernel_config->fp32_cvt_tmp_reg;
  unsigned int cnt_reg = LIBXSMM_X86_GP_REG_R11;
  unsigned int l_kpad = (i_micro_kernel_config->fp32_via_bf16_k_pad > 0) ? 1u : 0u;
  unsigned int l_hw_iters = (i_K/2) - l_kpad;
  unsigned int l_pass = 0;
  unsigned int l_npasses = l_kpad + ((l_hw_iters > 0) ? 1u : 0u);
  libxsmm_x86_instruction_push_reg( io_generated_code, cnt_reg );
  for (l_pass = 0; l_pass < l_npasses; l_pass++) {
    unsigned int l_emit_loop = (l_pass == 0 && l_hw_iters > 0) ? 1u : 0u;
    unsigned int l_zero_hi   = (l_pass == l_npasses - 1 && l_kpad > 0) ? 1u : 0u;
    if (l_emit_loop) {
      libxsmm_generator_gemm_header_dequant_loop_amx( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, cnt_reg );
    }
  for (im = 0; im < i_m_tiles; im += 2) {
    unsigned int l_vreg_lo = l_vreg_start + (im+0) % (32-l_vreg_start);
    unsigned int l_vreg_hi = l_vreg_start + (im+1) % (32-l_vreg_start);
    unsigned int l_vreg_hi_cpy = i_micro_kernel_config->tmp_reg0;
    unsigned int l_process_even_half = ((im + 2 < i_m_tiles) || i_m_tiles == 2 || ((im + 2 >= i_m_tiles-1) && (i_m_tiles > 3))) ? 1 : 0;

    /* --- Load + downconvert F32 row k into BF16 l_vreg_lo --- */
    libxsmm_x86_instruction_unified_vec_move( io_generated_code,
        LIBXSMM_X86_INSTR_VMOVUPS,
        i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
        (im/2) * l_vlen * 4,
        i_micro_kernel_config->vector_name,
        l_vreg_lo, 0, 0, 0 );
    if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) > 0) {
      libxsmm_x86_instruction_prefetch(io_generated_code,
          LIBXSMM_X86_INSTR_PREFETCHT0,
          i_gp_reg,
          LIBXSMM_X86_GP_REG_UNDEF, 0,
          (int)((long long)(im/2) * l_vlen * 4 + (long long)i_xgemm_desc->c1) );
    }
    if (l_process_even_half) {
      /* Upper 16 m positions of row k */
      libxsmm_x86_instruction_unified_vec_move( io_generated_code,
          LIBXSMM_X86_INSTR_VMOVUPS,
          i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
          (im/2) * l_vlen * 4 + 64,
          i_micro_kernel_config->vector_name,
          l_cvt_tmp_reg, (im + 2 >= i_m_tiles) ? i_micro_kernel_config->mask_m_fp32 : 0, i_micro_kernel_config->mask_m_fp32, 0 );
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTNE2PS2BF16,
          i_micro_kernel_config->vector_name, l_vreg_lo, l_cvt_tmp_reg, l_vreg_lo );
    } else {
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPXORD,
          i_micro_kernel_config->vector_name, l_cvt_tmp_reg, l_cvt_tmp_reg, l_cvt_tmp_reg );
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTNE2PS2BF16,
          i_micro_kernel_config->vector_name, l_vreg_lo, l_cvt_tmp_reg, l_vreg_lo );
    }

    /* --- Load + downconvert F32 row k+1 into BF16 l_vreg_hi --- */
    if (l_zero_hi) {
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPXORD,
          i_micro_kernel_config->vector_name, l_vreg_hi, l_vreg_hi, l_vreg_hi );
    } else {
      libxsmm_x86_instruction_unified_vec_move( io_generated_code,
          LIBXSMM_X86_INSTR_VMOVUPS,
          i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
          (im/2) * l_vlen * 4 + i_ldi * 4,
          i_micro_kernel_config->vector_name,
          l_vreg_hi, 0, 0, 0 );
      if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) > 0) {
        libxsmm_x86_instruction_prefetch(io_generated_code,
            LIBXSMM_X86_INSTR_PREFETCHT0,
            i_gp_reg,
            LIBXSMM_X86_GP_REG_UNDEF, 0,
            (int)((long long)(im/2) * l_vlen * 4 + i_ldi * 4 + (long long)i_xgemm_desc->c1) );
      }
      if (l_process_even_half) {
        libxsmm_x86_instruction_unified_vec_move( io_generated_code,
            LIBXSMM_X86_INSTR_VMOVUPS,
            i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
            (im/2) * l_vlen * 4 + i_ldi * 4 + 64,
            i_micro_kernel_config->vector_name,
            l_cvt_tmp_reg, (im + 2 >= i_m_tiles) ? i_micro_kernel_config->mask_m_fp32 : 0, i_micro_kernel_config->mask_m_fp32, 0 );
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTNE2PS2BF16,
            i_micro_kernel_config->vector_name, l_vreg_hi, l_cvt_tmp_reg, l_vreg_hi );
      } else {
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPXORD,
            i_micro_kernel_config->vector_name, l_cvt_tmp_reg, l_cvt_tmp_reg, l_cvt_tmp_reg );
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTNE2PS2BF16,
            i_micro_kernel_config->vector_name, l_vreg_hi, l_cvt_tmp_reg, l_vreg_hi );
      }
    }
    if ( l_process_even_half ) {
      libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VMOVDQU64_LD, i_micro_kernel_config->vector_name,
                                                              l_vreg_hi, LIBXSMM_X86_VEC_REG_UNDEF, l_vreg_hi_cpy, 0, 0, 0, LIBXSMM_X86_IMM_UNDEF );
    }
    libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name,
                                                            l_vreg_lo, i_micro_kernel_config->perm_table_vnni_lo, l_vreg_hi, 0, 0, 0, LIBXSMM_X86_IMM_UNDEF );
    if ( l_process_even_half) {
      libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name,
                                                              l_vreg_lo, i_micro_kernel_config->perm_table_vnni_hi, l_vreg_hi_cpy, 0, 0, 0, LIBXSMM_X86_IMM_UNDEF );
    }

    libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
        LIBXSMM_X86_INSTR_VMOVUPS,
        o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
        im * l_vlen * 2,
        i_micro_kernel_config->vector_name,
        l_vreg_hi, ((im + 2 >= i_m_tiles) && (l_process_even_half == 0)) ? i_micro_kernel_config->mask_m_fp32 : 0, 0, 1 );

    if (l_process_even_half) {
      libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
          LIBXSMM_X86_INSTR_VMOVUPS,
          o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
          im * l_vlen * 2 + 64,
          i_micro_kernel_config->vector_name,
          l_vreg_hi_cpy, (im + 2 >= i_m_tiles) ? i_micro_kernel_config->mask_m_fp32 : 0, 0, 1 );
    }
  }

  /* Input pointer advance  */
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg, (long long)i_ldi * 8 );
  /* Output (BF16 VNNI2) advance */
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, o_gp_reg, (long long)i_ldo * 4 );
    if (l_emit_loop) {
      libxsmm_generator_gemm_footer_dequant_loop_amx( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, cnt_reg, l_hw_iters);
    }
  }
  libxsmm_x86_instruction_pop_reg( io_generated_code, cnt_reg );
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, i_gp_reg, (long long)i_ldi * i_K * 4 );
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, o_gp_reg, (long long)i_ldo * i_K * 2 );
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_convert_KxN_f32_to_bf16( libxsmm_generated_code*           io_generated_code,
                                                                        libxsmm_loop_label_tracker*        io_loop_label_tracker,
                                                                        const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                        const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                        unsigned int                       i_N,
                                                                        unsigned int                       i_K,
                                                                        unsigned int                       i_ldi,
                                                                        unsigned int                       i_ldo,
                                                                        unsigned int                       i_gp_reg,
                                                                        unsigned int                       o_gp_reg ) {
  unsigned int l_k_pad   = (i_micro_kernel_config->fp32_via_bf16_k_pad > 0) ? 1u : 0u;
  unsigned int l_k_chunks = i_K / 32;
  unsigned int l_k_tail   = i_K % 32;
  unsigned int l_vreg_lo  = i_micro_kernel_config->reserved_zmms;
  unsigned int l_vreg_hi  = i_micro_kernel_config->reserved_zmms + 1;
  unsigned int l_vreg_out = i_micro_kernel_config->reserved_zmms + 2;
  unsigned int cnt_reg    = LIBXSMM_X86_GP_REG_R11;
  unsigned int kc;
  unsigned int l_mask_lo = 7;
  unsigned int l_mask_hi = 6;
  unsigned int l_mask_st = 5;
  unsigned int l_k_tail_valid = 0;
  LIBXSMM_UNUSED( i_xgemm_desc );

  if (l_k_pad > 0 && l_k_tail == 0 && l_k_chunks > 0) {
    l_k_chunks -= 1;
    l_k_tail = 32;
  }
  l_k_tail_valid = (l_k_tail > l_k_pad) ? (l_k_tail - l_k_pad) : 0u;

  libxsmm_x86_instruction_push_reg( io_generated_code, cnt_reg );
  if (l_k_tail > 0) {
    unsigned int l_lo_lanes = LIBXSMM_MIN(l_k_tail_valid, 16u);
    unsigned int l_hi_lanes = (l_k_tail_valid > 16u) ? (l_k_tail_valid - 16u) : 0u;
    unsigned int l_gp_tmp = LIBXSMM_X86_GP_REG_R10;
    libxsmm_x86_instruction_push_reg( io_generated_code, l_gp_tmp );
    if (l_lo_lanes > 0) {
      libxsmm_generator_initialize_avx512_mask( io_generated_code, l_gp_tmp, l_mask_lo, 16 - l_lo_lanes, LIBXSMM_DATATYPE_F32 );
    }
    if (l_hi_lanes > 0) {
      libxsmm_generator_initialize_avx512_mask( io_generated_code, l_gp_tmp, l_mask_hi, 16 - l_hi_lanes, LIBXSMM_DATATYPE_F32 );
    }
    libxsmm_generator_initialize_avx512_mask( io_generated_code, l_gp_tmp, l_mask_st, 32 - l_k_tail, LIBXSMM_DATATYPE_BF16 );
    libxsmm_x86_instruction_pop_reg( io_generated_code, l_gp_tmp );
  }
  libxsmm_generator_gemm_header_dequant_loop_amx( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, cnt_reg );

  for (kc = 0; kc < l_k_chunks; kc++) {
    /* Lower 16 F32 (k = kc*32 .. kc*32+15) */
    libxsmm_x86_instruction_unified_vec_move( io_generated_code,
        LIBXSMM_X86_INSTR_VMOVUPS,
        i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
        kc * 128,
        i_micro_kernel_config->vector_name,
        l_vreg_lo, 0, 0, 0 );
    /* Upper 16 F32 (k = kc*32+16 .. kc*32+31) */
    libxsmm_x86_instruction_unified_vec_move( io_generated_code,
        LIBXSMM_X86_INSTR_VMOVUPS,
        i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
        kc * 128 + 64,
        i_micro_kernel_config->vector_name,
        l_vreg_hi, 0, 0, 0 );
    libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTNE2PS2BF16,
        i_micro_kernel_config->vector_name, l_vreg_lo, l_vreg_hi, l_vreg_out );
    libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
        LIBXSMM_X86_INSTR_VMOVUPS,
        o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
        kc * 64,
        i_micro_kernel_config->vector_name,
        l_vreg_out, 0, 0, 1 );
  }
  if (l_k_tail > 0) {
    unsigned int l_lo_lanes = LIBXSMM_MIN(l_k_tail_valid, 16u);
    unsigned int l_hi_lanes = (l_k_tail_valid > 16u) ? (l_k_tail_valid - 16u) : 0u;

    /* Zero lo/hi so unused BF16 lanes after conversion become 0 */
    libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPXORD,
        i_micro_kernel_config->vector_name, l_vreg_lo, l_vreg_lo, l_vreg_lo );
    libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPXORD,
        i_micro_kernel_config->vector_name, l_vreg_hi, l_vreg_hi, l_vreg_hi );

    /* Masked load lower F32 lanes (zero-masked) */
    if (l_lo_lanes > 0) {
      libxsmm_x86_instruction_unified_vec_move( io_generated_code,
          LIBXSMM_X86_INSTR_VMOVUPS,
          i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
          l_k_chunks * 128,
          i_micro_kernel_config->vector_name,
          l_vreg_lo, l_mask_lo, l_mask_lo, 0 );
    }
    if (l_hi_lanes > 0) {
      libxsmm_x86_instruction_unified_vec_move( io_generated_code,
          LIBXSMM_X86_INSTR_VMOVUPS,
          i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
          l_k_chunks * 128 + 64,
          i_micro_kernel_config->vector_name,
          l_vreg_hi, l_mask_hi, l_mask_hi, 0 );
    }
    /* Downconvert to BF16 (lo lanes 0..15 = lo F32, hi lanes 16..31 = hi F32) */
    libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTNE2PS2BF16,
        i_micro_kernel_config->vector_name, l_vreg_lo, l_vreg_hi, l_vreg_out );
    /* Masked store l_k_tail BF16 lanes at offset l_k_chunks*64 */
    libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
        LIBXSMM_X86_INSTR_VMOVDQU16,
        o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
        l_k_chunks * 64,
        i_micro_kernel_config->vector_name,
        l_vreg_out, l_mask_st, 0, 1 );
  }

  /* Advance one N column */
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg, (long long)i_ldi * 4 );
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, o_gp_reg, (long long)i_ldo * 2 );
  libxsmm_generator_gemm_footer_dequant_loop_amx( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, cnt_reg, i_N );
  libxsmm_x86_instruction_pop_reg( io_generated_code, cnt_reg );
  /* Restore base pointers */
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, i_gp_reg, (long long)i_ldi * i_N * 4 );
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, o_gp_reg, (long long)i_ldo * i_N * 2 );
}

/* LUT-upconvert 64 FP8 bytes (i_in_reg, clobbered); the byte-blend tables pick which 32 inputs land in which
 * BF16 word, so the relayout (VNNI4->VNNI2, row interleave, ...) is fused into the conversion.
 * blend0 -> o_reg0, blend1 (optional) -> io_lb_reg; without blend1 pass o_reg0 == io_lb_reg. */
LIBXSMM_API_INTERN void libxsmm_generator_gemm_amx_cvt_fp8_lut_blend( libxsmm_generated_code* io_generated_code,
                                                                     const char              i_vname,
                                                                     unsigned int            i_in_reg,
                                                                     unsigned int            i_luth0,
                                                                     unsigned int            i_luth1,
                                                                     unsigned int            i_lutl0,
                                                                     unsigned int            i_lutl1,
                                                                     unsigned int            i_sign,
                                                                     unsigned int            i_blend0,
                                                                     unsigned int            i_blend1,
                                                                     unsigned int            io_hb_reg,
                                                                     unsigned int            io_lb_reg,
                                                                     unsigned int            o_reg0 ) {
  libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VMOVDQU64, i_vname, i_luth0, io_hb_reg );
  libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VMOVDQU64, i_vname, i_lutl0, io_lb_reg );
  libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2B, i_vname, i_luth1, i_in_reg, io_hb_reg );
  libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2B, i_vname, i_lutl1, i_in_reg, io_lb_reg );
  libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPANDD, i_vname, i_in_reg, i_sign, i_in_reg );
  libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPXORD, i_vname, io_hb_reg, i_in_reg, io_hb_reg );
  if (o_reg0 != io_lb_reg) {
    libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VMOVDQU64, i_vname, io_lb_reg, o_reg0 );
  }
  libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2B, i_vname, io_hb_reg, i_blend0, o_reg0 );
  if (i_blend1 != LIBXSMM_X86_VEC_REG_UNDEF) {
    libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2B, i_vname, io_hb_reg, i_blend1, io_lb_reg );
  }
}

/* BF8 (E5M2) -> F16 is exact as F16 = BF8 << 8: VPERMT2B on (zero, input) with tables picking 0 / src(w) per word.
 * blend0 -> o_reg0, blend1 (optional) -> io_lb_reg; i_in_reg is preserved. */
LIBXSMM_API_INTERN void libxsmm_generator_gemm_amx_cvt_bf8_to_f16_zext_blend( libxsmm_generated_code* io_generated_code,
                                                                           const char              i_vname,
                                                                           unsigned int            i_in_reg,
                                                                           unsigned int            i_blend0,
                                                                           unsigned int            i_blend1,
                                                                           unsigned int            io_lb_reg,
                                                                           unsigned int            o_reg0 ) {
  libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPXORD, i_vname, o_reg0, o_reg0, o_reg0 );
  libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2B, i_vname, i_in_reg, i_blend0, o_reg0 );
  if (i_blend1 != LIBXSMM_X86_VEC_REG_UNDEF) {
    libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPXORD, i_vname, io_lb_reg, io_lb_reg, io_lb_reg );
    libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2B, i_vname, i_in_reg, i_blend1, io_lb_reg );
  }
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_amx_set_kmask64( libxsmm_generated_code* io_generated_code,
                                                               unsigned int            i_mask_reg,
                                                               unsigned long long      i_mask ) {
  libxsmm_x86_instruction_push_reg( io_generated_code, LIBXSMM_X86_GP_REG_R10 );
  libxsmm_x86_instruction_alu_imm_i64( io_generated_code, LIBXSMM_X86_INSTR_MOVQ, LIBXSMM_X86_GP_REG_R10, (long long)i_mask );
  libxsmm_x86_instruction_mask_move( io_generated_code, LIBXSMM_X86_INSTR_KMOVQ_GPR_LD, LIBXSMM_X86_GP_REG_R10, i_mask_reg );
  libxsmm_x86_instruction_pop_reg( io_generated_code, LIBXSMM_X86_GP_REG_R10 );
}

/* FP8 (BF8/HF8) A, either VNNI4 or flat, -> BF16 VNNI2 scratch; each 16-column tile is one 64-byte VNNI2 row */
LIBXSMM_API_INTERN void libxsmm_generator_gemm_convert_KxM_fp8_to_bf16_vnni2( libxsmm_generated_code*           io_generated_code,
                                                                              libxsmm_loop_label_tracker*        io_loop_label_tracker,
                                                                              const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                              const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                              unsigned int                       i_m_tiles,
                                                                              unsigned int                       i_K,
                                                                              unsigned int                       i_ldi,
                                                                              unsigned int                       i_ldo,
                                                                              unsigned int                       i_gp_reg,
                                                                              unsigned int                       o_gp_reg ) {
  const char l_vname = i_micro_kernel_config->vector_name;
  const unsigned int l_vreg_start = i_micro_kernel_config->reserved_zmms;
  const unsigned int l_is_stride_br = ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) > 0) ? 1 : 0;
  const unsigned int l_is_vnni4 = i_micro_kernel_config->fp8_via_bf16_a_vnni4;
  const unsigned int l_m_rem = i_micro_kernel_config->m_remainder;
  const unsigned int l_m_total = (l_m_rem > 0) ? ((i_m_tiles - 1) * 16 + l_m_rem) : (i_m_tiles * 16);
  /* flat A: k7 = upper-half merge mask of a full 32-column group, k6/k5 = lower/upper masks of the last short group */
  const unsigned int l_mask_hi_full = 7, l_mask_lo_tail = 6, l_mask_hi_tail = 5;
  const unsigned int cnt_reg = LIBXSMM_X86_GP_REG_R11;
  unsigned int im = 0, l_grp = 0;

  if (l_is_vnni4 == 0) {
    const unsigned int l_m_tail = l_m_total % 32;
    if (l_m_total >= 32) {
      libxsmm_generator_gemm_amx_set_kmask64( io_generated_code, l_mask_hi_full, 0xffffffff00000000ULL );
    }
    if (l_m_tail > 0) {
      const unsigned long long l_bits = (1ULL << l_m_tail) - 1;
      libxsmm_generator_gemm_amx_set_kmask64( io_generated_code, l_mask_lo_tail, l_bits );
      libxsmm_generator_gemm_amx_set_kmask64( io_generated_code, l_mask_hi_tail, l_bits << 32 );
    }
  }

  libxsmm_x86_instruction_push_reg( io_generated_code, cnt_reg );
  libxsmm_generator_gemm_header_dequant_loop_amx( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, cnt_reg );
  while (im < i_m_tiles) {
    const unsigned int l_vreg_in = l_vreg_start + 4 * (l_grp % 2);
    const unsigned int l_vreg_hb = l_vreg_in + 1;
    const unsigned int l_vreg_lb = l_vreg_in + 2;
    const unsigned int l_vreg_o0 = l_vreg_in + 3;

    if (l_is_vnni4 > 0) {
      /* 16 columns x 4 K (one dword per column); even/odd k-pairs become VNNI2 rows 2j/2j+1 */
      const unsigned int l_mask = ((im + 1 == i_m_tiles) && (l_m_rem > 0)) ? i_micro_kernel_config->mask_m_fp32 : 0;
      libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, LIBXSMM_X86_INSTR_VMOVDQU32,
          i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0, im * 64, l_vname, l_vreg_in, l_mask, (l_mask != 0) ? 1 : 0, 0 );
      if (l_is_stride_br > 0) {
        libxsmm_x86_instruction_prefetch( io_generated_code, LIBXSMM_X86_INSTR_PREFETCHT0, i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
            (int)((long long)im * 64 + (long long)i_xgemm_desc->c1) );
      }
      if (i_micro_kernel_config->fp8_via_f16 > 0) {
        libxsmm_generator_gemm_amx_cvt_bf8_to_f16_zext_blend( io_generated_code, l_vname, l_vreg_in,
            i_micro_kernel_config->perm_table_vnni_lo, i_micro_kernel_config->perm_table_vnni_hi, l_vreg_lb, l_vreg_o0 );
      } else {
        libxsmm_generator_gemm_amx_cvt_fp8_lut_blend( io_generated_code, l_vname, l_vreg_in,
            i_micro_kernel_config->luth_reg0, i_micro_kernel_config->luth_reg1, i_micro_kernel_config->lutl_reg0, i_micro_kernel_config->lutl_reg1,
            i_micro_kernel_config->sign_reg, i_micro_kernel_config->perm_table_vnni_lo, i_micro_kernel_config->perm_table_vnni_hi,
            l_vreg_hb, l_vreg_lb, l_vreg_o0 );
      }
      libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, LIBXSMM_X86_INSTR_VMOVUPS,
          o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0, im * 64, l_vname, l_vreg_o0, l_mask, 0, 1 );
      libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, LIBXSMM_X86_INSTR_VMOVUPS,
          o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0, (int)i_ldo * 4 + im * 64, l_vname, l_vreg_lb, l_mask, 0, 1 );
      im += 1;
    } else {
      /* up to 32 columns: row k -> bytes 0-31, row k+1 -> bytes 32-63, blended into VNNI2 (k,k+1) word pairs */
      const unsigned int l_cols = LIBXSMM_MIN(32, l_m_total - im * 16);
      const unsigned int l_two_out = (l_cols > 16) ? 1 : 0;
      const unsigned int l_out = (l_two_out > 0) ? l_vreg_o0 : l_vreg_lb;
      libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, LIBXSMM_X86_INSTR_VMOVDQU8,
          i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0, im * 16, 'y', l_vreg_in, (l_cols < 32) ? l_mask_lo_tail : 0, (l_cols < 32) ? 1 : 0, 0 );
      libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, LIBXSMM_X86_INSTR_VMOVDQU8,
          i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0, (int)i_ldi + im * 16 - 32, l_vname, l_vreg_in, (l_cols < 32) ? l_mask_hi_tail : l_mask_hi_full, 0, 0 );
      if (l_is_stride_br > 0) {
        libxsmm_x86_instruction_prefetch( io_generated_code, LIBXSMM_X86_INSTR_PREFETCHT0, i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
            (int)((long long)im * 16 + (long long)i_xgemm_desc->c1) );
        libxsmm_x86_instruction_prefetch( io_generated_code, LIBXSMM_X86_INSTR_PREFETCHT0, i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
            (int)((long long)i_ldi + (long long)im * 16 + (long long)i_xgemm_desc->c1) );
      }
      if (i_micro_kernel_config->fp8_via_f16 > 0) {
        libxsmm_generator_gemm_amx_cvt_bf8_to_f16_zext_blend( io_generated_code, l_vname, l_vreg_in, i_micro_kernel_config->perm_table_vnni_lo,
            (l_two_out > 0) ? i_micro_kernel_config->perm_table_vnni_hi : LIBXSMM_X86_VEC_REG_UNDEF, l_vreg_lb, l_out );
      } else {
        libxsmm_generator_gemm_amx_cvt_fp8_lut_blend( io_generated_code, l_vname, l_vreg_in,
            i_micro_kernel_config->luth_reg0, i_micro_kernel_config->luth_reg1, i_micro_kernel_config->lutl_reg0, i_micro_kernel_config->lutl_reg1,
            i_micro_kernel_config->sign_reg, i_micro_kernel_config->perm_table_vnni_lo,
            (l_two_out > 0) ? i_micro_kernel_config->perm_table_vnni_hi : LIBXSMM_X86_VEC_REG_UNDEF,
            l_vreg_hb, l_vreg_lb, l_out );
      }
      libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, LIBXSMM_X86_INSTR_VMOVUPS,
          o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0, im * 64, l_vname, l_out, (l_cols < 16) ? i_micro_kernel_config->mask_m_fp32 : 0, 0, 1 );
      if (l_two_out > 0) {
        libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, LIBXSMM_X86_INSTR_VMOVUPS,
            o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0, im * 64 + 64, l_vname, l_vreg_lb, (l_cols < 32) ? i_micro_kernel_config->mask_m_fp32 : 0, 0, 1 );
      }
      im += 2;
    }
    l_grp++;
  }

  if (l_is_vnni4 > 0) {
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg, (long long)i_ldi * 4 );
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, o_gp_reg, (long long)i_ldo * 8 );
    libxsmm_generator_gemm_footer_dequant_loop_amx( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, cnt_reg, i_K/4 );
  } else {
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg, (long long)i_ldi * 2 );
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, o_gp_reg, (long long)i_ldo * 4 );
    libxsmm_generator_gemm_footer_dequant_loop_amx( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, cnt_reg, i_K/2 );
  }
  libxsmm_x86_instruction_pop_reg( io_generated_code, cnt_reg );
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, i_gp_reg, (long long)i_ldi * i_K );
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, o_gp_reg, (long long)i_ldo * i_K * 2 );
}

/* FP8 (BF8/HF8) B (K x N, column-major) -> BF16 scratch with ld = K, 64 K per LUT pass */
LIBXSMM_API_INTERN void libxsmm_generator_gemm_convert_KxN_fp8_to_bf16( libxsmm_generated_code*           io_generated_code,
                                                                        libxsmm_loop_label_tracker*        io_loop_label_tracker,
                                                                        const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                        const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                        unsigned int                       i_N,
                                                                        unsigned int                       i_K,
                                                                        unsigned int                       i_ldi,
                                                                        unsigned int                       i_ldo,
                                                                        unsigned int                       i_gp_reg,
                                                                        unsigned int                       o_gp_reg ) {
  const char l_vname = i_micro_kernel_config->vector_name;
  const unsigned int l_own_lut = (i_micro_kernel_config->fp8_via_bf16_b_dtype != i_micro_kernel_config->fp8_via_bf16_a_dtype) ? 1 : 0;
  const unsigned int l_lut = i_micro_kernel_config->fp8_via_bf16_b_lut_reg;
  const unsigned int l_luth0 = (l_own_lut > 0) ? l_lut + 0 : i_micro_kernel_config->luth_reg0;
  const unsigned int l_luth1 = (l_own_lut > 0) ? l_lut + 1 : i_micro_kernel_config->luth_reg1;
  const unsigned int l_lutl0 = (l_own_lut > 0) ? l_lut + 2 : i_micro_kernel_config->lutl_reg0;
  const unsigned int l_lutl1 = (l_own_lut > 0) ? l_lut + 3 : i_micro_kernel_config->lutl_reg1;
  const unsigned int l_sign  = (l_own_lut > 0) ? l_lut + 4 : i_micro_kernel_config->sign_reg;
  const unsigned int l_blend_lo = i_micro_kernel_config->blend_reg;
  const unsigned int l_blend_hi = i_micro_kernel_config->fp8_via_bf16_b_blend_hi_reg;
  const unsigned int l_k_chunks = i_K / 64;
  const unsigned int l_k_tail = i_K % 64;
  const unsigned int l_mask_ld = 7, l_mask_st = 6;
  const unsigned int cnt_reg = LIBXSMM_X86_GP_REG_R11;
  unsigned int kc;
  LIBXSMM_UNUSED( i_xgemm_desc );

  if (l_k_tail > 0) {
    libxsmm_generator_gemm_amx_set_kmask64( io_generated_code, l_mask_ld, (1ULL << l_k_tail) - 1 );
    libxsmm_generator_gemm_amx_set_kmask64( io_generated_code, l_mask_st, (1ULL << ((l_k_tail > 32) ? (l_k_tail - 32) : l_k_tail)) - 1 );
  }
  libxsmm_x86_instruction_push_reg( io_generated_code, cnt_reg );
  libxsmm_generator_gemm_header_dequant_loop_amx( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, cnt_reg );
  for (kc = 0; kc < l_k_chunks + ((l_k_tail > 0) ? 1 : 0); kc++) {
    const unsigned int l_vreg_in = i_micro_kernel_config->reserved_zmms + 4 * (kc % 2);
    const unsigned int l_vreg_hb = l_vreg_in + 1;
    const unsigned int l_vreg_lb = l_vreg_in + 2;
    const unsigned int l_vreg_o0 = l_vreg_in + 3;
    const unsigned int l_is_tail = (kc == l_k_chunks) ? 1 : 0;
    const unsigned int l_two_out = ((l_is_tail == 0) || (l_k_tail > 32)) ? 1 : 0;
    const unsigned int l_out = (l_two_out > 0) ? l_vreg_o0 : l_vreg_lb;
    libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, LIBXSMM_X86_INSTR_VMOVDQU8,
        i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0, kc * 64, l_vname, l_vreg_in, (l_is_tail > 0) ? l_mask_ld : 0, (l_is_tail > 0) ? 1 : 0, 0 );
    if (i_micro_kernel_config->fp8_via_f16 > 0) {
      libxsmm_generator_gemm_amx_cvt_bf8_to_f16_zext_blend( io_generated_code, l_vname, l_vreg_in,
          l_blend_lo, (l_two_out > 0) ? l_blend_hi : LIBXSMM_X86_VEC_REG_UNDEF, l_vreg_lb, l_out );
    } else {
      libxsmm_generator_gemm_amx_cvt_fp8_lut_blend( io_generated_code, l_vname, l_vreg_in, l_luth0, l_luth1, l_lutl0, l_lutl1, l_sign,
          l_blend_lo, (l_two_out > 0) ? l_blend_hi : LIBXSMM_X86_VEC_REG_UNDEF, l_vreg_hb, l_vreg_lb, l_out );
    }
    libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, LIBXSMM_X86_INSTR_VMOVDQU16,
        o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0, kc * 128, l_vname, l_out, ((l_is_tail > 0) && (l_two_out == 0)) ? l_mask_st : 0, 0, 1 );
    if (l_two_out > 0) {
      libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, LIBXSMM_X86_INSTR_VMOVDQU16,
          o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0, kc * 128 + 64, l_vname, l_vreg_lb, (l_is_tail > 0) ? l_mask_st : 0, 0, 1 );
    }
  }
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg, (long long)i_ldi );
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, o_gp_reg, (long long)i_ldo * 2 );
  libxsmm_generator_gemm_footer_dequant_loop_amx( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, cnt_reg, i_N );
  libxsmm_x86_instruction_pop_reg( io_generated_code, cnt_reg );
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, i_gp_reg, (long long)i_ldi * i_N );
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, o_gp_reg, (long long)i_ldo * i_N * 2 );
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_convert_trans_KxN_f32_to_bf16( libxsmm_generated_code*           io_generated_code,
                                                                              libxsmm_loop_label_tracker*        io_loop_label_tracker,
                                                                              const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                              const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                              unsigned int                       i_N,
                                                                              unsigned int                       i_K,
                                                                              unsigned int                       i_ldi,
                                                                              unsigned int                       i_ldo,
                                                                              unsigned int                       i_gp_reg,
                                                                              unsigned int                       o_gp_reg ) {
  unsigned int l_k_pad = (i_micro_kernel_config->fp32_via_bf16_k_pad > 0) ? 1u : 0u;
  unsigned int l_k_real = (i_K > l_k_pad) ? (i_K - l_k_pad) : 0u;
  unsigned int l_gp_temp1 = LIBXSMM_X86_GP_REG_R11;
  unsigned int l_gp_temp2 = LIBXSMM_X86_GP_REG_R8;
  unsigned int i_gp_reg_m_loop = LIBXSMM_X86_GP_REG_R12;
  unsigned int i_gp_reg_n_loop = LIBXSMM_X86_GP_REG_R13;
  unsigned int i_gp_reg_in = i_gp_reg;
  unsigned int i_gp_reg_out = o_gp_reg;
  unsigned int l_vreg_cvt = 31;
  unsigned int l_mask_st  = 7;
  LIBXSMM_UNUSED(i_xgemm_desc);
  LIBXSMM_UNUSED(l_gp_temp2);

  if ( l_k_pad == 0 && i_K == 32 && (i_N % 8) == 0 ) {
    unsigned int l_gp_temp_fast = LIBXSMM_X86_GP_REG_R11;
    unsigned int l_gp_reg_gemm_scratch = LIBXSMM_X86_GP_REG_R12;
    unsigned int l_gp_reg_n_loop = LIBXSMM_X86_GP_REG_R13;
    unsigned int l_n_trips = i_N / 8;
    unsigned int l_w = 0;
    unsigned int l_i = 0;
    unsigned int l_vreg_lo = 16;
    unsigned int l_vreg_hi = 17;
    unsigned int l_vreg_a  = 18;
    unsigned int l_vreg_b  = 19;
    LIBXSMM_UNUSED( i_xgemm_desc );

    libxsmm_x86_instruction_push_reg( io_generated_code, l_gp_reg_gemm_scratch );
    libxsmm_x86_instruction_push_reg( io_generated_code, l_gp_reg_n_loop );
    libxsmm_x86_instruction_push_reg( io_generated_code, l_gp_temp_fast );

    if (i_micro_kernel_config->reserved_zmms > 0) {
      libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config,
          LIBXSMM_GEMM_STACK_VAR_GEMM_SCRATCH_PTR, l_gp_reg_gemm_scratch );
      for (l_i = 0; l_i < i_micro_kernel_config->reserved_zmms; l_i++) {
        libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
            LIBXSMM_X86_INSTR_VMOVDQU64, l_gp_reg_gemm_scratch, LIBXSMM_X86_GP_REG_UNDEF, 0, l_i*64, 'z', l_i, 0, 0, 1 );
      }
    }

    /* N-loop (8 N-cols per trip) */
    if (l_n_trips > 1) {
      libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_MOVQ, l_gp_reg_n_loop, 0);
      libxsmm_x86_instruction_register_jump_back_label( io_generated_code, io_loop_label_tracker );
      libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, l_gp_reg_n_loop, 1 );
    }

    /* Load 8 F32 ways and pack to 8 BF16 zmms (vregs 0..7). */
    for (l_w = 0; l_w < 8; l_w++) {
      /* zmm_lo: lower 256 = K=w, N=0..7; upper 256 = K=w+8, N=0..7 */
      libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
          LIBXSMM_X86_INSTR_VMOVUPS,
          i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
          (int)(l_w * i_ldi * 4),
          'y', l_vreg_a, 0, 0, 0 );
      libxsmm_x86_instruction_vec_compute_mem_2reg_mask_imm8( io_generated_code,
          LIBXSMM_X86_INSTR_VINSERTF32X8, 'z',
          i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
          (int)((l_w + 8) * i_ldi * 4), 0,
          l_vreg_a, l_vreg_lo, 0, 0, 0x1 );
      /* zmm_hi: lower 256 = K=w+16, N=0..7; upper 256 = K=w+24, N=0..7 */
      libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
          LIBXSMM_X86_INSTR_VMOVUPS,
          i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
          (int)((l_w + 16) * i_ldi * 4),
          'y', l_vreg_b, 0, 0, 0 );
      libxsmm_x86_instruction_vec_compute_mem_2reg_mask_imm8( io_generated_code,
          LIBXSMM_X86_INSTR_VINSERTF32X8, 'z',
          i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
          (int)((l_w + 24) * i_ldi * 4), 0,
          l_vreg_b, l_vreg_hi, 0, 0, 0x1 );
      /* Pack into BF16 zmm[w]: dst[0..15]=bf16(lo F32), dst[16..31]=bf16(hi F32) */
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTNE2PS2BF16,
          'z', l_vreg_lo, l_vreg_hi, l_w );
    }

    /* 8x8 BF16 transpose using vregs 0..7 input, 8..15 as tmp. */
    libxsmm_generator_transform_four_8x8_16bit_norm_to_normt_avx512( io_generated_code, 'z', 0, 8);

    libxsmm_generator_transform_Xway_full_store_avx_avx512( io_generated_code, 'z',
        o_gp_reg, 8, i_ldo * 2,
        LIBXSMM_X86_INSTR_VMOVDQU64, 0, 0, 8 );

    if (l_n_trips > 1) {
      /* Advance input */
      libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, i_gp_reg, (long long)8 * 4 );
      /* Advance output */
      libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, o_gp_reg, (long long)8 * i_ldo * 2 );
      /* Close n loop */
      libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_CMPQ, l_gp_reg_n_loop, l_n_trips );
      libxsmm_x86_instruction_jump_back_to_label( io_generated_code, LIBXSMM_X86_INSTR_JL, io_loop_label_tracker );
      /* Restore base pointers */
      libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_SUBQ, i_gp_reg, (long long)l_n_trips * 8 * 4 );
      libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_SUBQ, o_gp_reg, (long long)l_n_trips * 8 * i_ldo * 2 );
    }

    /* Restore reserved zmms */
    if (i_micro_kernel_config->reserved_zmms > 0) {
      for (l_i = 0; l_i < i_micro_kernel_config->reserved_zmms; l_i++) {
        libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
            LIBXSMM_X86_INSTR_VMOVDQU64, l_gp_reg_gemm_scratch, LIBXSMM_X86_GP_REG_UNDEF, 0, l_i*64, 'z', l_i, 0, 0, 0 );
      }
    }

    libxsmm_x86_instruction_pop_reg( io_generated_code, l_gp_temp_fast );
    libxsmm_x86_instruction_pop_reg( io_generated_code, l_gp_reg_n_loop );
    libxsmm_x86_instruction_pop_reg( io_generated_code, l_gp_reg_gemm_scratch );
    return;
  }
  /* ---------- Scalar slow path (general K/N) ---------- */

  libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_m_loop );
  libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_n_loop );
  libxsmm_x86_instruction_push_reg( io_generated_code, l_gp_temp1 );
  libxsmm_x86_instruction_push_reg( io_generated_code, l_gp_temp2 );

  libxsmm_generator_initialize_avx512_mask( io_generated_code, l_gp_temp1, l_mask_st, 31, LIBXSMM_DATATYPE_BF16 );

  /* m loop header: iterate over N (output rows = B^T cols) */
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_m_loop, 0);
  libxsmm_x86_instruction_register_jump_back_label( io_generated_code, io_loop_label_tracker );
  libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, i_gp_reg_m_loop, 1 );

  if (l_k_real > 0) {
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_n_loop, 0);
    libxsmm_x86_instruction_register_jump_back_label( io_generated_code, io_loop_label_tracker );
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, i_gp_reg_n_loop, 1 );

    libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
                                      LIBXSMM_X86_INSTR_VMOVSS,
                                      i_gp_reg_in, LIBXSMM_X86_GP_REG_UNDEF, 0, 0,
                                      'x', l_vreg_cvt, 0, 0, 0 );
    libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTNEPS2BF16,
                                              'x', l_vreg_cvt, l_vreg_cvt );
    libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
                                      LIBXSMM_X86_INSTR_VMOVDQU16,
                                      i_gp_reg_out, LIBXSMM_X86_GP_REG_UNDEF, 0, 0,
                                      'x', l_vreg_cvt, l_mask_st, 0, 1 );

    /* advance input pointer */
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, i_gp_reg_in, (long long)i_ldi * 4 );
    /* advance output pointer */
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, i_gp_reg_out, 2 );

    /* close n loop */
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_CMPQ, i_gp_reg_n_loop, l_k_real );
    libxsmm_x86_instruction_jump_back_to_label( io_generated_code, LIBXSMM_X86_INSTR_JL, io_loop_label_tracker );
  }

  if (l_k_pad > 0) {
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_mov_instruction, l_gp_temp1, 0 );
    libxsmm_x86_instruction_alu_mem( io_generated_code, LIBXSMM_X86_INSTR_MOVW,
                                     i_gp_reg_out, LIBXSMM_X86_GP_REG_UNDEF, 0, 0,
                                     l_gp_temp1, 1 );
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, i_gp_reg_out, 2 );
  }

  /* advance output pointer */
  libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ,
                                   i_gp_reg_out, ((long long)i_ldo * 2) - ((long long)2 * i_K) );
  /* advance input pointer */
  libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_SUBQ,
                                   i_gp_reg_in, ((long long)i_ldi * 4 * l_k_real) - ((long long)4) );

  /* close m loop */
  libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_CMPQ, i_gp_reg_m_loop, i_N );
  libxsmm_x86_instruction_jump_back_to_label( io_generated_code, LIBXSMM_X86_INSTR_JL, io_loop_label_tracker );

  /* restore base pointers */
  libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_SUBQ, i_gp_reg_in, ((long long)4 * i_N) );
  libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_SUBQ, i_gp_reg_out, ((long long)i_ldo * 2 * i_N) );

  libxsmm_x86_instruction_pop_reg( io_generated_code, l_gp_temp2 );
  libxsmm_x86_instruction_pop_reg( io_generated_code, l_gp_temp1 );
  libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_n_loop );
  libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_m_loop );
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_decompress_KxM_i2_tensor( libxsmm_generated_code*            io_generated_code,
                                                                         libxsmm_loop_label_tracker*        io_loop_label_tracker,
                                                                         const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                         const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                         unsigned int                       i_m_tiles,
                                                                         unsigned int                       i_K,
                                                                         unsigned int                       i_ldi,
                                                                         unsigned int                       i_ldo,
                                                                         unsigned int                       i_gp_reg,
                                                                         unsigned int                       o_gp_reg ) {

  unsigned int im = 0;
  unsigned int l_vreg_start = i_micro_kernel_config->reserved_zmms;
  unsigned int cnt_reg = LIBXSMM_X86_GP_REG_R11;
  char l_vname = 'z';
  unsigned int k_unroll = 4, u_ik = 0;

  while ( i_K % (4 * k_unroll) != 0) {
    k_unroll--;
  }

  libxsmm_x86_instruction_push_reg( io_generated_code, cnt_reg );
  libxsmm_generator_gemm_header_dequant_loop_amx( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, cnt_reg );
  for (u_ik = 0; u_ik < k_unroll; u_ik++) {
    for (im = 0; im < i_m_tiles * 16; im+=32) {
      unsigned int l_vreg_0 = l_vreg_start + (im+0+u_ik*2) % (32-l_vreg_start);
      unsigned int l_vreg_1 = l_vreg_start + (im+1+u_ik*2) % (32-l_vreg_start);

      libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
          LIBXSMM_X86_INSTR_VBROADCASTI32X8,
          i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
          im * 32 + u_ik * i_ldi,
          l_vname,
          l_vreg_0, 0, 1, 0 );

      if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) > 0) {
        libxsmm_x86_instruction_prefetch(io_generated_code,
            LIBXSMM_X86_INSTR_PREFETCHT0,
            i_gp_reg,
            LIBXSMM_X86_GP_REG_UNDEF, 0,
            (int)((long long)im * 32 + (long long)u_ik * i_ldi + (long long)i_xgemm_desc->c1) );
      }

      libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSRLD_I, l_vname, l_vreg_0, l_vreg_1, 4 );
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPANDD, l_vname, l_vreg_0, i_micro_kernel_config->mask_hi_i4, l_vreg_0 );
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPANDD, l_vname, l_vreg_1, i_micro_kernel_config->mask_hi_i4, l_vreg_1 );
      libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSHUFB, l_vname, l_vreg_0, i_micro_kernel_config->lutl_reg0, l_vreg_0, 0, 0, 0, 0 );
      libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSHUFB, l_vname, l_vreg_1, i_micro_kernel_config->lutl_reg0, l_vreg_1, 0, 0, 0, 0 );

      libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
          LIBXSMM_X86_INSTR_VMOVUPS,
          o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
          0 * 64 + u_ik * 4 * i_ldo,
          l_vname,
          l_vreg_0, 0, 0, 1 );

      libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
          LIBXSMM_X86_INSTR_VMOVUPS,
          o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
          1 * 64 + u_ik * 4 * i_ldo,
          l_vname,
          l_vreg_1, 0, 0, 1 );

    }
  }

  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg, (long long)i_ldi * 1 * k_unroll );
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, o_gp_reg, (long long)i_ldo * 4 * k_unroll );
  libxsmm_generator_gemm_footer_dequant_loop_amx( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, cnt_reg, i_K/(4 * k_unroll));
  libxsmm_x86_instruction_pop_reg( io_generated_code, cnt_reg );
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, i_gp_reg, (long long)i_ldi * 1 * (i_K/4));
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, o_gp_reg, (long long)i_ldo * 4 * (i_K/4));
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_decompress_KxM_i4_tensor( libxsmm_generated_code*            io_generated_code,
                                                                         libxsmm_loop_label_tracker*        io_loop_label_tracker,
                                                                         const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                         const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                         unsigned int                       i_m_tiles,
                                                                         unsigned int                       i_K,
                                                                         unsigned int                       i_ldi,
                                                                         unsigned int                       i_ldo,
                                                                         unsigned int                       i_gp_reg,
                                                                         unsigned int                       o_gp_reg ) {
  unsigned int im = 0, l_vlen = 16;
  unsigned int l_vreg_start = i_micro_kernel_config->reserved_zmms;
#if 0
  unsigned int ik = 0;
  /* Int4 matrix is in vnni8 interleaved format */
  for (ik = 0; ik < i_K; ik += 8) {
    for (im = 0; im < i_m_tiles; im++) {
      unsigned int l_vreg_lo = l_vreg_start + (im+0) % (32-l_vreg_start);
      unsigned int l_vreg_hi = l_vreg_start + (im+1) % (32-l_vreg_start);
      unsigned int l_zpt_vreg = 3 + im;

      libxsmm_x86_instruction_unified_vec_move( io_generated_code,
          LIBXSMM_X86_INSTR_VMOVUPS,
          i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
          im * l_vlen * 4 * i_micro_kernel_config->datatype_size_in + (ik/8) * i_ldi * 4 * i_micro_kernel_config->datatype_size_in,
          i_micro_kernel_config->vector_name,
          l_vreg_lo, (im == i_m_tiles-1) ? i_micro_kernel_config->mask_m_fp32 : 0, i_micro_kernel_config->mask_m_fp32, 0 );

      libxsmm_generator_gemm_decompress_i4_vreg ( io_generated_code, i_micro_kernel_config, i_xgemm_desc, l_zpt_vreg, l_vreg_lo, l_vreg_hi );

      libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
          LIBXSMM_X86_INSTR_VMOVUPS,
          o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
          im * l_vlen * 4 * i_micro_kernel_config->datatype_size_in + (ik/4+0) * i_ldo * 4 * i_micro_kernel_config->datatype_size_in,
          i_micro_kernel_config->vector_name,
          l_vreg_lo, (im == i_m_tiles-1) ? i_micro_kernel_config->mask_m_fp32 : 0, 0, 1 );

      libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
          LIBXSMM_X86_INSTR_VMOVUPS,
          o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
          im * l_vlen * 4 * i_micro_kernel_config->datatype_size_in + (ik/4+1) * i_ldo * 4 * i_micro_kernel_config->datatype_size_in,
          i_micro_kernel_config->vector_name,
          l_vreg_hi, (im == i_m_tiles-1) ? i_micro_kernel_config->mask_m_fp32 : 0, 0, 1 );
    }
  }
#else
  unsigned int cnt_reg = LIBXSMM_X86_GP_REG_R11;
  unsigned int gp_reg_zpt = cnt_reg;
  libxsmm_x86_instruction_push_reg( io_generated_code, cnt_reg );
  /* Load m_tiles ZPT registers */
  if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_USE_MxK_ZPT) > 0 ) {
    libxsmm_blocking_info_t  m_blocking_info[2];
    unsigned int i_m_offset = 0;
    m_blocking_info[0] = i_micro_kernel_config->m_blocking_info[0];
    m_blocking_info[1] = i_micro_kernel_config->m_blocking_info[1];
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ZPT_BRGEMM_PTR, gp_reg_zpt );
    for ( im = 0; im < i_m_tiles; im++ ) {
      unsigned int l_vreg = 3 + im;
      libxsmm_x86_instruction_unified_vec_move( io_generated_code, LIBXSMM_X86_INSTR_VMOVDQU8,
          gp_reg_zpt, LIBXSMM_X86_GP_REG_UNDEF, 0,
          i_m_offset * i_micro_kernel_config->datatype_size_in,
          'x',
          l_vreg, (im == i_m_tiles-1) ? i_micro_kernel_config->mask_m_fp32 : 0, i_micro_kernel_config->mask_m_fp32, 0 );
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMB, i_micro_kernel_config->vector_name, l_vreg, i_micro_kernel_config->perm_table_zpt_bcast, l_vreg);
      i_m_offset += m_blocking_info->sizes[im];
    }
  }
  libxsmm_generator_gemm_header_dequant_loop_amx( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, cnt_reg );
  for (im = 0; im < i_m_tiles; im++) {
    unsigned int l_vreg_lo = l_vreg_start + (im+0) % (32-l_vreg_start);
    unsigned int l_vreg_hi = l_vreg_start + (im+1) % (32-l_vreg_start);
    unsigned int l_zpt_vreg = 3 + im;

    libxsmm_x86_instruction_unified_vec_move( io_generated_code,
        LIBXSMM_X86_INSTR_VMOVUPS,
        i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
        im * l_vlen * 4 * i_micro_kernel_config->datatype_size_in,
        i_micro_kernel_config->vector_name,
        l_vreg_lo, (im == i_m_tiles-1) ? i_micro_kernel_config->mask_m_fp32 : 0, i_micro_kernel_config->mask_m_fp32, 0 );

    if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) > 0) {
      libxsmm_x86_instruction_prefetch(io_generated_code,
          LIBXSMM_X86_INSTR_PREFETCHT0,
          i_gp_reg,
          LIBXSMM_X86_GP_REG_UNDEF, 0,
          (int)((long long)im * l_vlen * 4 * i_micro_kernel_config->datatype_size_in + (long long)i_xgemm_desc->c1) );
    }

    libxsmm_generator_gemm_decompress_i4_vreg ( io_generated_code, i_micro_kernel_config, i_xgemm_desc, l_zpt_vreg, l_vreg_lo, l_vreg_hi );

    libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
        LIBXSMM_X86_INSTR_VMOVUPS,
        o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
        im * l_vlen * 4 * i_micro_kernel_config->datatype_size_in,
        i_micro_kernel_config->vector_name,
        l_vreg_lo, (im == i_m_tiles-1) ? i_micro_kernel_config->mask_m_fp32 : 0, 0, 1 );

    libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
        LIBXSMM_X86_INSTR_VMOVUPS,
        o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
        im * l_vlen * 4 * i_micro_kernel_config->datatype_size_in + i_ldo * 4 * i_micro_kernel_config->datatype_size_in,
        i_micro_kernel_config->vector_name,
        l_vreg_hi, (im == i_m_tiles-1) ? i_micro_kernel_config->mask_m_fp32 : 0, 0, 1 );
  }
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg, (long long)i_ldi * 4 * i_micro_kernel_config->datatype_size_in );
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, o_gp_reg, (long long)i_ldo * 8 * i_micro_kernel_config->datatype_size_in );
  libxsmm_generator_gemm_footer_dequant_loop_amx( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, cnt_reg, i_K/8);
  libxsmm_x86_instruction_pop_reg( io_generated_code, cnt_reg );
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, i_gp_reg, (long long)i_ldi * 4 * (i_K/8) * i_micro_kernel_config->datatype_size_in );
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, o_gp_reg, (long long)i_ldo * 8 * (i_K/8) * i_micro_kernel_config->datatype_size_in );
#endif
}

/* NVFP4 (E2M1 pairs along K in one byte, E4M3 scale per 16 K) or MXHF8 (E4M3 in VNNI2, E8M0 scale per 32 K) A
 * into BF16 VNNI2 scratch. E4M3 is read as F16 (value * 2^-8; S.1111.111 becomes an F16 NaN via the carry
 * of adding one mantissa ulp), the NVFP4 E2M1 LUT holds value * 2^8 and the MXHF8 scale is applied as
 * VSCALEFPS by e - 119 (no overflowing intermediate, e = 255 is NaN). */
LIBXSMM_API_INTERN void libxsmm_generator_gemm_decompress_KxM_nvfp4_mxhf8_tensor( libxsmm_generated_code*         io_generated_code,
                                                                               libxsmm_loop_label_tracker*        io_loop_label_tracker,
                                                                               const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                               const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                               unsigned int                       i_m_tiles,
                                                                               unsigned int                       i_K,
                                                                               unsigned int                       i_ldi,
                                                                               unsigned int                       i_ldo,
                                                                               unsigned int                       i_gp_reg,
                                                                               unsigned int                       i_gp_scf,
                                                                               unsigned int                       o_gp_reg ) {
  const unsigned int l_is_nvfp4 = libxsmm_x86_is_Anvfp4_Bbf16_gemm( i_xgemm_desc );
  const unsigned int l_k_block = (l_is_nvfp4 > 0) ? 16 : 32;
  const unsigned int l_a_row_bytes = (l_is_nvfp4 > 0) ? i_ldi : 2 * i_ldi;
  const unsigned int l_a_tile_bytes = (l_is_nvfp4 > 0) ? 16 : 32;
  const unsigned int l_scf_per_tile = (l_is_nvfp4 > 0) ? 1 : 2;
  const unsigned int l_k_unroll = 2;
  const unsigned int l_max_group = 4;
  const unsigned int l_is_stride_br = ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) > 0) ? 1 : 0;
  const long long l_scf_pf_dist = (long long)(i_xgemm_desc->c1 >> libxsmm_x86_Ablkscl_scale_shift( i_xgemm_desc ));
  /* the A source may be passed in R15, so the counters are R11/R12 (both saved) */
  const unsigned int cnt_kb = LIBXSMM_X86_GP_REG_R11;
  const unsigned int cnt_kp = LIBXSMM_X86_GP_REG_R12;
  const unsigned int l_scf_start = i_micro_kernel_config->reserved_zmms;
  const unsigned int l_tmp_start = l_scf_start + l_scf_per_tile * l_max_group;
  const unsigned int l_n_tmp_pairs = (l_tmp_start < 30) ? (32 - l_tmp_start) / 2 : 0;
  const unsigned int l_kmask = i_micro_kernel_config->reserved_mask_regs;
  /* E4M3 -> F16 bits: bit 14 (copy of the sign after <<7) becomes the carry of adding 0x80, i.e. 1 only for NaN */
  const unsigned int l_e4m3_nan_imm = 0x78;
  unsigned int l_group = 0;

  /* the runtime loops below test their count at the bottom: K=0 must not emit them (no A scratch) */
  if ( i_K == 0 ) {
    return;
  }
  if ( (l_n_tmp_pairs == 0) || (l_kmask > 7) ) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_GENERAL );
    return;
  }

  libxsmm_x86_instruction_push_reg( io_generated_code, cnt_kb );
  libxsmm_x86_instruction_push_reg( io_generated_code, cnt_kp );
  for ( l_group = 0; l_group < i_m_tiles; l_group += l_max_group ) {
    const unsigned int l_group_end = LIBXSMM_MIN( l_group + l_max_group, i_m_tiles );
    unsigned int im = 0, u = 0;

    libxsmm_generator_gemm_header_dequant_loop_amx( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, cnt_kb );
    if ( l_is_nvfp4 == 0 ) {
      /* 255 as dword for detecting the reserved (NaN) E8M0 scale */
      libxsmm_x86_instruction_vec_compute_3reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPTERNLOGD, 'z', l_tmp_start, l_tmp_start, l_tmp_start, 0xff );
      libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSRLD_I, 'z', l_tmp_start, l_tmp_start, 24 );
    }
    /* block scales of this K block as F32 (NVFP4: one vector per tile) resp. as VSCALEFPS exponents (MXHF8: two) */
    for ( im = l_group; im < l_group_end; im++ ) {
      const unsigned int l_mask = (im + 1 == i_m_tiles) ? i_micro_kernel_config->mask_m_fp32 : 0;
      const unsigned int l_s0 = l_scf_start + l_scf_per_tile * (im - l_group);
      const unsigned int l_s1 = l_s0 + 1;
      libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, LIBXSMM_X86_INSTR_VMOVDQU8,
          i_gp_scf, LIBXSMM_X86_GP_REG_UNDEF, 0, im * 16, 'x', l_s0, l_mask, 1, 0 );
      if ( (l_is_stride_br > 0) && ((im * 16) % 64 == 0) ) {
        libxsmm_x86_instruction_prefetch( io_generated_code, LIBXSMM_X86_INSTR_PREFETCHT0, i_gp_scf, LIBXSMM_X86_GP_REG_UNDEF, 0,
            (int)((long long)im * 16 + l_scf_pf_dist) );
      }
      if ( l_is_nvfp4 > 0 ) {
        libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VPMOVSXBW, 'y', l_s0, l_s0 );
        libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSLLW_I, 'y', l_s0, l_s0, 7 );
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPADDW, 'y', i_micro_kernel_config->lutl_reg1, l_s0, l_tmp_start );
        libxsmm_x86_instruction_vec_compute_3reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPTERNLOGD, 'y', i_micro_kernel_config->lutl_reg0, l_tmp_start, l_s0, l_e4m3_nan_imm );
        libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTPH2PS, 'z', l_s0, l_s0 );
      } else {
        unsigned int l_s = 0;
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKHBW, 'x', l_s0, l_s0, l_s1 );
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPUNPCKLBW, 'x', l_s0, l_s0, l_s0 );
        for ( l_s = l_s0; l_s <= l_s1; l_s++ ) {
          libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VPMOVZXBD, 'z', l_s, l_s );
          libxsmm_x86_instruction_vec_compute_3reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPCMPD, 'z', l_tmp_start, l_s, l_kmask, 0 );
          libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTDQ2PS, 'z', l_s, l_s );
          /* the E4M3 weight as F16 carries 2^-8: 2^(e-127) * 2^8 = 2^(e-119) */
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VSUBPS, 'z', i_micro_kernel_config->luth_reg0, l_s, l_s );
          libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPTERNLOGD, 'z', l_s, l_s, l_s, l_kmask, 0, 0, 0xff );
        }
      }
    }

    libxsmm_generator_gemm_header_dequant_loop_amx( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, cnt_kp );
    for ( u = 0; u < l_k_unroll; u++ ) {
      for ( im = l_group; im < l_group_end; im++ ) {
        const unsigned int l_mask = (im + 1 == i_m_tiles) ? i_micro_kernel_config->mask_m_fp32 : 0;
        const unsigned int l_s0 = l_scf_start + l_scf_per_tile * (im - l_group);
        const unsigned int l_lo = l_tmp_start + 2 * ((u * l_max_group + (im - l_group)) % l_n_tmp_pairs);
        const unsigned int l_hi = l_lo + 1;
        const unsigned int l_a_offs = u * l_a_row_bytes + im * l_a_tile_bytes;
        if ( l_is_nvfp4 > 0 ) {
          libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, LIBXSMM_X86_INSTR_VMOVDQU8,
              i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0, l_a_offs, 'x', l_lo, l_mask, 1, 0 );
        } else {
          libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, LIBXSMM_X86_INSTR_VMOVDQU16,
              i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0, l_a_offs, 'y', l_lo, l_mask, 1, 0 );
        }
        if ( (l_is_stride_br > 0) && (l_a_offs % 64 == 0) ) {
          libxsmm_x86_instruction_prefetch( io_generated_code, LIBXSMM_X86_INSTR_PREFETCHT0, i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
              (int)((long long)l_a_offs + (long long)i_xgemm_desc->c1) );
        }
        if ( l_is_nvfp4 > 0 ) {
          /* even k in the low, odd k in the high nibble; VPERMD only looks at the low 4 index bits */
          libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VPMOVZXBD, 'z', l_lo, l_lo );
          libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSRLD_I, 'z', l_lo, l_hi, 4 );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMD, 'z', i_micro_kernel_config->luth_reg0, l_lo, l_lo );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMD, 'z', i_micro_kernel_config->luth_reg0, l_hi, l_hi );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VMULPS, 'z', l_s0, l_lo, l_lo );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VMULPS, 'z', l_s0, l_hi, l_hi );
          /* interleave the upper (BF16) halves of the even/odd k F32 products */
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, 'z', l_hi, i_micro_kernel_config->perm_table_vnni_lo, l_lo );
        } else {
          const int l_o_offs = (int)((u * i_ldo + im * 16) * 4);
          libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VPMOVSXBW, 'z', l_lo, l_lo );
          libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSLLW_I, 'z', l_lo, l_lo, 7 );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPADDW, 'z', i_micro_kernel_config->lutl_reg1, l_lo, l_hi );
          libxsmm_x86_instruction_vec_compute_3reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPTERNLOGD, 'z', i_micro_kernel_config->lutl_reg0, l_hi, l_lo, l_e4m3_nan_imm );
          /* stage the F16 in the output slot: VCVTPH2PS from memory saves the extract and the register-form shuffle uops */
          libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, LIBXSMM_X86_INSTR_VMOVUPS,
              o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0, l_o_offs, 'z', l_lo, l_mask, 0, 1 );
          libxsmm_x86_instruction_vec_compute_mem_1reg_mask( io_generated_code, LIBXSMM_X86_INSTR_VCVTPH2PS, 'z',
              o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0, l_o_offs, 0, l_lo, 0, 0 );
          libxsmm_x86_instruction_vec_compute_mem_1reg_mask( io_generated_code, LIBXSMM_X86_INSTR_VCVTPH2PS, 'z',
              o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0, l_o_offs + 32, 0, l_hi, 0, 0 );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VSCALEFPS, 'z', l_s0, l_lo, l_lo );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VSCALEFPS, 'z', l_s0 + 1, l_hi, l_hi );
          /* E4M3 * 2^k is exact in BF16, so the upper F32 halves are the BF16 values (incl. NaN/Inf) */
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, 'z', l_hi, i_micro_kernel_config->perm_table_vnni_lo, l_lo );
        }
        libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, LIBXSMM_X86_INSTR_VMOVUPS,
            o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0, (u * i_ldo + im * 16) * 4, 'z', l_lo, l_mask, 0, 1 );
      }
    }
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg, (long long)l_k_unroll * l_a_row_bytes );
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, o_gp_reg, (long long)l_k_unroll * i_ldo * 4 );
    libxsmm_generator_gemm_footer_dequant_loop_amx( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, cnt_kp, (l_k_block / 2) / l_k_unroll );

    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_scf, (long long)i_ldi );
    libxsmm_generator_gemm_footer_dequant_loop_amx( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, cnt_kb, i_K / l_k_block );

    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, i_gp_reg, (long long)(i_K / 2) * l_a_row_bytes );
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, o_gp_reg, (long long)(i_K / 2) * i_ldo * 4 );
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, i_gp_scf, (long long)(i_K / l_k_block) * i_ldi );
  }
  libxsmm_x86_instruction_pop_reg( io_generated_code, cnt_kp );
  libxsmm_x86_instruction_pop_reg( io_generated_code, cnt_kb );
}

LIBXSMM_API_INTERN void libxsmm_generator_gemm_decompress_KxM_mxfp4_tensor( libxsmm_generated_code*         io_generated_code,
                                                                         libxsmm_loop_label_tracker*        io_loop_label_tracker,
                                                                         const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                         const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                         unsigned int                       i_m_tiles,
                                                                         unsigned int                       i_K,
                                                                         unsigned int                       i_ldi,
                                                                         unsigned int                       i_ldo,
                                                                         unsigned int                       i_gp_reg,
                                                                         unsigned int                       i_gp_scf,
                                                                         unsigned int                       o_gp_reg ) {
  unsigned int im = 0, ik = 0, l_vlen = 16;
  unsigned int l_vreg_start = i_micro_kernel_config->reserved_zmms;
  unsigned int l_mask_expon = i_micro_kernel_config->reserved_mask_regs;
  unsigned int l_mask_start = i_micro_kernel_config->reserved_mask_regs+(i_m_tiles+1)/2;
  unsigned int cnt_reg = LIBXSMM_X86_GP_REG_R11;
  unsigned int u_ik = 0, k_unroll = 2;

  if ( (libxsmm_x86_is_Anvfp4_Bbf16_gemm( i_xgemm_desc ) > 0) || (libxsmm_x86_is_Amxhf8_Bbf16_gemm( i_xgemm_desc ) > 0) ) {
    libxsmm_generator_gemm_decompress_KxM_nvfp4_mxhf8_tensor( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
        i_m_tiles, i_K, i_ldi, i_ldo, i_gp_reg, i_gp_scf, o_gp_reg );
    return;
  }

  for (ik = 0; ik < (i_K/32); ik++) {
    /* Here we load the scaling factors for the upcoming 32-K values */
    for (im = 0; im < i_m_tiles; im += 2) {
      unsigned int l_scf_vreg = i_micro_kernel_config->reserved_zmms + im/2;
      l_mask_expon = i_micro_kernel_config->reserved_mask_regs + im/2;
      libxsmm_x86_instruction_unified_vec_move( io_generated_code,
          LIBXSMM_X86_INSTR_VMOVDQU8,
          i_gp_scf, LIBXSMM_X86_GP_REG_UNDEF, 0,
          (im * l_vlen + ik * i_ldi) * i_micro_kernel_config->datatype_size_in,
          'y',
          l_scf_vreg, (im + 2 >= i_m_tiles) ? i_micro_kernel_config->mask_m_lp_cvt : 0, i_micro_kernel_config->mask_m_lp_cvt, 0 );
      if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) > 0 && (((im * l_vlen + ik * i_ldi) * i_micro_kernel_config->datatype_size_in) % 64 == 0)) {
        libxsmm_x86_instruction_prefetch(io_generated_code,
            LIBXSMM_X86_INSTR_PREFETCHT0,
            i_gp_scf,
            LIBXSMM_X86_GP_REG_UNDEF, 0,
            (int)(((long long)(im * l_vlen + ik * i_ldi)) * i_micro_kernel_config->datatype_size_in + (long long)(i_xgemm_desc->c1/16)) );
      }
      libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VPMOVZXBW, i_micro_kernel_config->vector_name, l_scf_vreg, l_scf_vreg);
      libxsmm_x86_instruction_vec_compute_3reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPCMPW, i_micro_kernel_config->vector_name, i_micro_kernel_config->zero_reg, l_scf_vreg, l_mask_expon, 0 );
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPSUBW, i_micro_kernel_config->vector_name, i_micro_kernel_config->vec_ones, l_scf_vreg, l_scf_vreg);
      libxsmm_x86_instruction_vec_compute_2reg_imm8(io_generated_code, LIBXSMM_X86_INSTR_VPSLLW_I, i_micro_kernel_config->vector_name, l_scf_vreg, l_scf_vreg, 7);
    }
    l_vreg_start = i_micro_kernel_config->reserved_zmms + (i_m_tiles+1)/2;
    libxsmm_x86_instruction_push_reg( io_generated_code, cnt_reg );
    libxsmm_generator_gemm_header_dequant_loop_amx( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, cnt_reg );
    for (u_ik = 0; u_ik < k_unroll; u_ik++) {
      for (im = 0; im < i_m_tiles; im += 2) {
        unsigned int l_process_hi_half = ((im + 2 < i_m_tiles) || i_m_tiles == 2 || ((im + 2 >= i_m_tiles-1) && (i_m_tiles > 3))) ? 1 : 0;
        unsigned int l_vreg_lo = l_vreg_start + (u_ik*i_m_tiles*3+im*3+0) % (32-l_vreg_start);
        unsigned int l_vreg_hi = l_vreg_start + (u_ik*i_m_tiles*3+im*3+1) % (32-l_vreg_start);
        unsigned int l_vreg_cpy_lo = l_vreg_start + (u_ik*i_m_tiles*3+im*3+2) % (32-l_vreg_start);
        unsigned int l_scf_vreg = i_micro_kernel_config->reserved_zmms + im/2;
        unsigned int l_mask_reg_even = l_mask_start + (2*u_ik+0) % (7-l_mask_start+1);
        unsigned int l_mask_reg_odd  = l_mask_start + (2*u_ik+1) % (7-l_mask_start+1);
        l_mask_expon = i_micro_kernel_config->reserved_mask_regs + im/2;
        libxsmm_x86_instruction_unified_vec_move( io_generated_code,
            LIBXSMM_X86_INSTR_VMOVDQU8,
            i_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
            (im * l_vlen + ik * 16 * i_ldi + u_ik * i_ldi) * i_micro_kernel_config->datatype_size_in,
            'y',
            l_vreg_lo, (im + 2 >= i_m_tiles) ? i_micro_kernel_config->mask_m_lp_cvt : 0, i_micro_kernel_config->mask_m_lp_cvt, 0 );
        if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) > 0 && (((im * l_vlen + ik * 16 * i_ldi + u_ik * i_ldi) * i_micro_kernel_config->datatype_size_in) % 64 == 0)) {
          libxsmm_x86_instruction_prefetch(io_generated_code,
              LIBXSMM_X86_INSTR_PREFETCHT0,
              i_gp_reg,
              LIBXSMM_X86_GP_REG_UNDEF, 0,
              (int)((long long)(im * l_vlen + ik * 16 * i_ldi + u_ik * i_ldi) * i_micro_kernel_config->datatype_size_in + (long long)(i_xgemm_desc->c1)) );
        }
        libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VPMOVZXBW, i_micro_kernel_config->vector_name, l_vreg_lo, l_vreg_lo);
        libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSRLD_I, i_micro_kernel_config->vector_name, l_vreg_lo, l_vreg_hi, 4);
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMW, i_micro_kernel_config->vector_name, i_micro_kernel_config->luth_reg0, l_vreg_lo, l_vreg_lo);
        libxsmm_x86_instruction_vec_compute_3reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPCMPW, i_micro_kernel_config->vector_name, i_micro_kernel_config->vec_ones, l_vreg_lo, l_mask_reg_even, 0 );
        libxsmm_x86_instruction_mask_compute_reg( io_generated_code, LIBXSMM_X86_INSTR_KORD, l_mask_reg_even, l_mask_expon, l_mask_reg_even, 0);
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPADDW, i_micro_kernel_config->vector_name, l_scf_vreg, l_vreg_lo, l_vreg_lo);
        libxsmm_x86_instruction_vec_compute_3reg_mask( io_generated_code, LIBXSMM_X86_INSTR_VPBLENDMW, i_micro_kernel_config->vector_name, i_micro_kernel_config->zero_reg, l_vreg_lo, l_vreg_lo, l_mask_reg_even, 0 );
        if (l_process_hi_half > 0) {
          libxsmm_x86_instruction_vec_compute_2reg(io_generated_code, LIBXSMM_X86_INSTR_VMOVDQU64, i_micro_kernel_config->vector_name, l_vreg_lo, l_vreg_cpy_lo);
        }
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMW, i_micro_kernel_config->vector_name, i_micro_kernel_config->luth_reg0, l_vreg_hi, l_vreg_hi);
        libxsmm_x86_instruction_vec_compute_3reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPCMPW, i_micro_kernel_config->vector_name, i_micro_kernel_config->vec_ones, l_vreg_hi, l_mask_reg_odd, 0 );
        libxsmm_x86_instruction_mask_compute_reg( io_generated_code, LIBXSMM_X86_INSTR_KORD, l_mask_reg_odd, l_mask_expon, l_mask_reg_odd, 0);
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPADDW, i_micro_kernel_config->vector_name, l_scf_vreg, l_vreg_hi, l_vreg_hi);
        libxsmm_x86_instruction_vec_compute_3reg_mask( io_generated_code, LIBXSMM_X86_INSTR_VPBLENDMW, i_micro_kernel_config->vector_name, i_micro_kernel_config->zero_reg, l_vreg_hi, l_vreg_hi, l_mask_reg_odd, 0 );
        libxsmm_x86_instruction_vec_compute_3reg(io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name, l_vreg_hi, i_micro_kernel_config->perm_table_vnni_lo, l_vreg_lo);
        if (l_process_hi_half > 0) {
          libxsmm_x86_instruction_vec_compute_3reg(io_generated_code, LIBXSMM_X86_INSTR_VPERMT2W, i_micro_kernel_config->vector_name, l_vreg_hi, i_micro_kernel_config->perm_table_vnni_hi, l_vreg_cpy_lo);
        }
      }
    }

    for (u_ik = 0; u_ik < k_unroll; u_ik++) {
      for (im = 0; im < i_m_tiles; im += 2) {
        unsigned int l_process_hi_half = ((im + 2 < i_m_tiles) || i_m_tiles == 2 || ((im + 2 >= i_m_tiles-1) && (i_m_tiles > 3))) ? 1 : 0;
        unsigned int l_vreg_lo = l_vreg_start + (u_ik*i_m_tiles*3+im*3+0) % (32-l_vreg_start);
        unsigned int l_vreg_cpy_lo = l_vreg_start + (u_ik*i_m_tiles*3+im*3+2) % (32-l_vreg_start);
        libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
            LIBXSMM_X86_INSTR_VMOVUPS,
            o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
            (im * l_vlen + ik * 16 * i_ldo + u_ik * i_ldo) * 4 * i_micro_kernel_config->datatype_size_in,
            i_micro_kernel_config->vector_name,
            l_vreg_lo, ((im + 2 >= i_m_tiles) && (l_process_hi_half == 0)) ? i_micro_kernel_config->mask_m_fp32 : 0, 0, 1 );
        if (l_process_hi_half > 0) {
          libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set,
              LIBXSMM_X86_INSTR_VMOVUPS,
              o_gp_reg, LIBXSMM_X86_GP_REG_UNDEF, 0,
              ((im+1) * l_vlen + ik * 16 * i_ldo + u_ik * i_ldo) * 4 * i_micro_kernel_config->datatype_size_in,
              i_micro_kernel_config->vector_name,
              l_vreg_cpy_lo, (im + 2 >= i_m_tiles) ? i_micro_kernel_config->mask_m_fp32 : 0, 0, 1 );
        }
      }
    }


    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg, (long long)i_ldi * k_unroll *  i_micro_kernel_config->datatype_size_in );
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, o_gp_reg, (long long)i_ldo * k_unroll * 4 * i_micro_kernel_config->datatype_size_in );
    libxsmm_generator_gemm_footer_dequant_loop_amx( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, cnt_reg, 16/k_unroll);
    libxsmm_x86_instruction_pop_reg( io_generated_code, cnt_reg );
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, i_gp_reg, (long long)i_ldi * 16 * i_micro_kernel_config->datatype_size_in );
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, o_gp_reg, (long long)i_ldo * 64 * i_micro_kernel_config->datatype_size_in );
  }
}

LIBXSMM_API_INTERN
void libxsmm_get_tileinfo( unsigned int tile_id, unsigned int *n_rows, unsigned int *n_cols, libxsmm_tile_config *tc) {
  *n_rows = 0;
  *n_cols = 0;
  switch (tile_id) {
    case 0:
      (*n_rows) = (int) tc->tile0rowsb/4;
      (*n_cols) = (int) tc->tile0cols;
      break;
    case 1:
      (*n_rows) = (int) tc->tile1rowsb/4;
      (*n_cols) = (int) tc->tile1cols;
      break;
    case 2:
      (*n_rows) = (int) tc->tile2rowsb/4;
      (*n_cols) = (int) tc->tile2cols;
      break;
    case 3:
      (*n_rows) = (int) tc->tile3rowsb/4;
      (*n_cols) = (int) tc->tile3cols;
      break;
    case 4:
      (*n_rows) = (int) tc->tile4rowsb/4;
      (*n_cols) = (int) tc->tile4cols;
      break;
    case 5:
      (*n_rows) = (int) tc->tile5rowsb/4;
      (*n_cols) = (int) tc->tile5cols;
      break;
    case 6:
      (*n_rows) = (int) tc->tile6rowsb/4;
      (*n_cols) = (int) tc->tile6cols;
      break;
    case 7:
      (*n_rows) = (int) tc->tile7rowsb/4;
      (*n_cols) = (int) tc->tile7cols;
      break;
    default:
      LIBXSMM_ASSERT_MSG(0, "valid tile id");
  }
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_header_reduceloop_amx( libxsmm_generated_code*             io_generated_code,
    libxsmm_loop_label_tracker*        io_loop_label_tracker,
    const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
    const libxsmm_micro_kernel_config* i_micro_kernel_config ) {
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_reduce_loop, 0);
  libxsmm_x86_instruction_register_jump_back_label( io_generated_code, io_loop_label_tracker );
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_header_partially_unrolled_reduceloop_amx( libxsmm_generated_code*             io_generated_code,
    libxsmm_loop_label_tracker*        io_loop_label_tracker,
    const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
    const libxsmm_micro_kernel_config* i_micro_kernel_config ) {
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_reduce_loop, 0);
  libxsmm_x86_instruction_register_jump_back_label( io_generated_code, io_loop_label_tracker );
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_header_nloop_amx( libxsmm_generated_code*             io_generated_code,
    libxsmm_loop_label_tracker*        io_loop_label_tracker,
    const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
    const libxsmm_micro_kernel_config* i_micro_kernel_config,
    const unsigned int                 i_n_blocking) {
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_nloop, 0);
  libxsmm_x86_instruction_register_jump_back_label( io_generated_code, io_loop_label_tracker );
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_nloop, i_n_blocking );
}


LIBXSMM_API_INTERN
void libxsmm_generator_gemm_header_mloop_amx( libxsmm_generated_code*             io_generated_code,
    libxsmm_loop_label_tracker*        io_loop_label_tracker,
    const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
    const libxsmm_micro_kernel_config* i_micro_kernel_config,
    const unsigned int                 i_m_blocking ) {
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_mloop, 0);
  libxsmm_x86_instruction_register_jump_back_label( io_generated_code, io_loop_label_tracker );
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_mloop, i_m_blocking );
}


LIBXSMM_API_INTERN
void libxsmm_generator_gemm_footer_reduceloop_amx( libxsmm_generated_code*             io_generated_code,
    libxsmm_loop_label_tracker*        io_loop_label_tracker,
    const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
    const libxsmm_micro_kernel_config* i_micro_kernel_config,
    const libxsmm_gemm_descriptor*     i_xgemm_desc) {
  LIBXSMM_UNUSED(i_xgemm_desc);
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_reduce_loop, 1);
  libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_cmp_instruction, i_gp_reg_mapping->gp_reg_reduce_count, i_gp_reg_mapping->gp_reg_reduce_loop);
  libxsmm_x86_instruction_jump_back_to_label( io_generated_code, i_micro_kernel_config->alu_jmp_instruction, io_loop_label_tracker );
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_footer_partially_unrolled_reduceloop_amx( libxsmm_generated_code*             io_generated_code,
    libxsmm_loop_label_tracker*        io_loop_label_tracker,
    const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
    const libxsmm_micro_kernel_config* i_micro_kernel_config,
    const libxsmm_gemm_descriptor*     i_xgemm_desc,
    unsigned int                       unroll_factor,
    unsigned int                       n_iters) {
  LIBXSMM_UNUSED(i_xgemm_desc);
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_reduce_loop, unroll_factor);
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_cmp_instruction, i_gp_reg_mapping->gp_reg_reduce_loop, n_iters );
  libxsmm_x86_instruction_jump_back_to_label( io_generated_code, i_micro_kernel_config->alu_jmp_instruction, io_loop_label_tracker );
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_footer_partially_unrolled_reduceloop_dynamic_amx( libxsmm_generated_code*             io_generated_code,
    libxsmm_loop_label_tracker*        io_loop_label_tracker,
    const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
    const libxsmm_micro_kernel_config* i_micro_kernel_config,
    const libxsmm_gemm_descriptor*     i_xgemm_desc,
    unsigned int                       unroll_factor,
    unsigned int                       loop_bound) {
  LIBXSMM_UNUSED(i_xgemm_desc);
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_reduce_loop, unroll_factor);
  libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_cmp_instruction, loop_bound, i_gp_reg_mapping->gp_reg_reduce_loop);
  libxsmm_x86_instruction_jump_back_to_label( io_generated_code, i_micro_kernel_config->alu_jmp_instruction, io_loop_label_tracker );
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_footer_nloop_amx( libxsmm_generated_code*             io_generated_code,
    libxsmm_loop_label_tracker*        io_loop_label_tracker,
    const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
    const libxsmm_micro_kernel_config* i_micro_kernel_config,
    const libxsmm_gemm_descriptor*     i_xgemm_desc,
    const unsigned int                 i_n_blocking,
    const unsigned int                 i_n_done,
    const unsigned int                 i_m_loop_exists) {
  int a_vnni_adjustment = ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) > 0) ? 1 : ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) > 0) ? 4/i_micro_kernel_config->datatype_size_in : i_micro_kernel_config->datatype_size_in;
  unsigned int l_is_Ai4_Bi8_gemm = libxsmm_x86_is_Ai4_Bi8_gemm(i_xgemm_desc);
  unsigned int l_is_Ai2_Bi8_gemm = libxsmm_x86_is_Ai2_Bi8_gemm(i_xgemm_desc);
  unsigned int l_is_Amxfp4_Bbf16_gemm = libxsmm_x86_is_Ablkscl_Bbf16_gemm(i_xgemm_desc);
  unsigned int l_is_Abf8_Bbf16_gemm = libxsmm_x86_is_Abf8_Bbf16_gemm(i_xgemm_desc);
  unsigned int l_is_Abf8_Bf16_gemm = libxsmm_x86_is_Abf8_Bf16_gemm(i_xgemm_desc);
  unsigned int l_is_Ahf8_Bbf16_gemm = libxsmm_x86_is_Ahf8_Bbf16_gemm(i_xgemm_desc);
  unsigned int l_a_packed_bytes = (l_is_Abf8_Bbf16_gemm > 0 || l_is_Abf8_Bf16_gemm > 0 || l_is_Ahf8_Bbf16_gemm > 0 || libxsmm_x86_is_Amxhf8_Bbf16_gemm(i_xgemm_desc) > 0) ? 2 : ((l_is_Amxfp4_Bbf16_gemm > 0 || l_is_Ai2_Bi8_gemm > 0) ? 1 : 4);
  int l_c_dtype_size = 1;
  unsigned int vnni_c_adjustment = 1;

  if (i_micro_kernel_config->avnni_gemm_sw_pipeline > 0) {
    l_a_packed_bytes = i_micro_kernel_config->datatype_size_in;
  }
  if (i_micro_kernel_config->atrans_gemm_sw_pipeline > 0) {
    l_a_packed_bytes = 4/i_micro_kernel_config->datatype_size_in;
    a_vnni_adjustment = 4/i_micro_kernel_config->datatype_size_in;
  }
  /* F32->BF16 SW pipeline: original A pointer points at F32 data. */
  if (i_micro_kernel_config->fp32_via_bf16_sw_pipeline > 0) {
    l_a_packed_bytes = 4;
    a_vnni_adjustment = 1;
  }
  if (i_micro_kernel_config->fp8_via_bf16_sw_pipeline > 0) {
    l_a_packed_bytes = (i_micro_kernel_config->fp8_via_bf16_a_vnni4 > 0) ? 4 : 1;
    a_vnni_adjustment = 1;
  }

  if ( LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype ) || LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype )) {
    l_c_dtype_size = 2;
  } else if ( LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype ) || LIBXSMM_DATATYPE_HF8 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype ) || LIBXSMM_DATATYPE_BF8 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype )) {
    l_c_dtype_size = 1;
  } else {
    l_c_dtype_size = 4;
  }
  vnni_c_adjustment = (i_micro_kernel_config->vnni_format_C > 0) ?  ((l_c_dtype_size == 1) ? 4 : 2) : 1;
  if ( libxsmm_is_runtime_set_ldc_gemm( i_xgemm_desc ) != 0 ) {
    libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_LDC_VAL, i_gp_reg_mapping->gp_reg_help_0 );
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_n_blocking*l_c_dtype_size) );
    libxsmm_x86_instruction_alu_mem( io_generated_code, LIBXSMM_X86_INSTR_LEAQ, i_gp_reg_mapping->gp_reg_c, i_gp_reg_mapping->gp_reg_help_0, 1,
                                     (-1)*(i_xgemm_desc->m * i_m_loop_exists * l_c_dtype_size * vnni_c_adjustment), i_gp_reg_mapping->gp_reg_c, 0 );
    libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
  } else {
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_c,
      ((long long)i_n_blocking*i_xgemm_desc->ldc*l_c_dtype_size) - ((long long)i_xgemm_desc->m * i_m_loop_exists * l_c_dtype_size * vnni_c_adjustment) );
  }

  /* Also adjust eltwise pointers */
  if ((i_micro_kernel_config->fused_relu == 1) || (i_micro_kernel_config->vnni_cvt_output_ext_buf == 1) || (i_micro_kernel_config->fused_relu_bwd == 1) || (i_micro_kernel_config->fused_colbias == 1) || (i_micro_kernel_config->overwrite_C == 0)) {
    libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
  }

  if (l_is_Ai4_Bi8_gemm > 0 && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_USE_COL_VEC_ZPT) > 0) && i_m_loop_exists > 0) {
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ZPT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, i_gp_reg_mapping->gp_reg_help_0, (long long)(i_xgemm_desc->m)*(i_micro_kernel_config->datatype_size_in) );
    libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ZPT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
  }

  if ((i_micro_kernel_config->fused_relu == 1) && (i_micro_kernel_config->overwrite_C == 1) ) {
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_OUTPUT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_n_blocking*i_xgemm_desc->ldcp)/8 - ((long long)i_m_loop_exists * LIBXSMM_UPDIV(i_xgemm_desc->m,8)) );
    libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_OUTPUT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
  }

  if (i_micro_kernel_config->vnni_cvt_output_ext_buf == 1) {
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_OUTPUT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_n_blocking*i_xgemm_desc->ldc*2/*(i_micro_kernel_config->datatype_size/2)*/) - ((long long)i_xgemm_desc->m * i_m_loop_exists * 2 * 2 /*(i_micro_kernel_config->datatype_size/2)*/)  );
    libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_OUTPUT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
  }

  if (i_micro_kernel_config->fused_relu_bwd == 1) {
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_RELU_BITMASK_PTR, i_gp_reg_mapping->gp_reg_help_0 );
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_n_blocking*i_xgemm_desc->ldcp)/8 - ((long long)i_m_loop_exists * LIBXSMM_UPDIV(i_xgemm_desc->m, 8)));
    libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_RELU_BITMASK_PTR, i_gp_reg_mapping->gp_reg_help_0 );
  }

  /* In this case also advance the output ptr */
  if (i_micro_kernel_config->overwrite_C == 0) {
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_OUTPUT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_n_blocking*i_xgemm_desc->ldc*2/*(i_micro_kernel_config->datatype_size/2)*/) - ((long long)i_xgemm_desc->m * i_m_loop_exists * 2 /*(i_micro_kernel_config->datatype_size/2)*/) );
    libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_OUTPUT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
  }

  if (i_micro_kernel_config->fused_colbias == 1) {
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BIAS_PTR, i_gp_reg_mapping->gp_reg_help_0 );
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_xgemm_desc->m * i_m_loop_exists * LIBXSMM_TYPESIZE(i_micro_kernel_config->colbias_dtype)) );
    libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BIAS_PTR, i_gp_reg_mapping->gp_reg_help_0 );
  }

  if ((i_micro_kernel_config->fused_relu == 1) || (i_micro_kernel_config->vnni_cvt_output_ext_buf == 1) || (i_micro_kernel_config->fused_relu_bwd == 1) || (i_micro_kernel_config->fused_colbias == 1) || (i_micro_kernel_config->overwrite_C == 0)) {
    libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
  }

  if (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS) {
    /* handle trans B */
    int l_b_offset = 0;
    /* F32->BF16 SW pipeline: original B is F32 (4 bytes), not BF16. */
    int l_b_src_bytes = (i_micro_kernel_config->fp32_to_bf16_b_sw_pipeline > 0) ? 4 : ((i_micro_kernel_config->fp8_via_bf16_sw_pipeline > 0) ? 1 : i_micro_kernel_config->datatype_size_in2);
    if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 || (i_micro_kernel_config->btrans_gemm_sw_pipeline > 0)) {
      l_b_offset = i_n_blocking * l_b_src_bytes ;
    } else {
      l_b_offset = i_n_blocking * i_xgemm_desc->ldb * l_b_src_bytes;
    }
    libxsmm_generator_gemm_header_reduceloop_amx( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config );
    if (i_m_loop_exists) {
      libxsmm_x86_instruction_alu_mem( io_generated_code,
          i_micro_kernel_config->alu_mov_instruction,
          i_gp_reg_mapping->gp_reg_a_ptrs,
          i_gp_reg_mapping->gp_reg_reduce_loop, 8,
          0,
          i_gp_reg_mapping->gp_reg_a,
          0 );

      if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) > 0 || i_micro_kernel_config->atrans_gemm_sw_pipeline > 0) {
        if ( libxsmm_is_runtime_set_lda_gemm( i_xgemm_desc ) != 0 ) {
          libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );

          libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config,
                                                   LIBXSMM_GEMM_STACK_VAR_LDA_VAL, i_gp_reg_mapping->gp_reg_help_0 );

          libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_help_0,
                                           ((long long)(i_xgemm_desc->m)*(4/a_vnni_adjustment)) );

          libxsmm_x86_instruction_alu_reg( io_generated_code, LIBXSMM_X86_INSTR_SUBQ, i_gp_reg_mapping->gp_reg_help_0,
                                           i_gp_reg_mapping->gp_reg_a );

          libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
        } else {
          libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction,
              i_gp_reg_mapping->gp_reg_a, ((i_micro_kernel_config->fp32_via_bf16_sw_pipeline > 0) ? ((long long)i_micro_kernel_config->fp32_via_bf16_original_lda * i_xgemm_desc->m * 4u) : (((long long)i_xgemm_desc->lda*i_xgemm_desc->m)*(4/a_vnni_adjustment))) );
        }
      } else {
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction,
            i_gp_reg_mapping->gp_reg_a, ((long long)i_xgemm_desc->m*l_a_packed_bytes/a_vnni_adjustment)/i_micro_kernel_config->sparsity_factor_A );
      }

      libxsmm_x86_instruction_alu_mem( io_generated_code,
          i_micro_kernel_config->alu_mov_instruction,
          i_gp_reg_mapping->gp_reg_a_ptrs,
          i_gp_reg_mapping->gp_reg_reduce_loop, 8,
          0,
          i_gp_reg_mapping->gp_reg_a,
          1 );
      if (l_is_Amxfp4_Bbf16_gemm > 0) {
        libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
        libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_scf );
        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_MXSCALE_PTR, i_gp_reg_mapping->gp_reg_help_0 );
        libxsmm_x86_instruction_alu_mem( io_generated_code,
            i_micro_kernel_config->alu_mov_instruction,
            i_gp_reg_mapping->gp_reg_help_0,
            i_gp_reg_mapping->gp_reg_reduce_loop, 8,
            0,
            i_gp_reg_mapping->gp_reg_scf,
            0 );
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction,
            i_gp_reg_mapping->gp_reg_scf, ((long long)i_xgemm_desc->m) );
        libxsmm_x86_instruction_alu_mem( io_generated_code,
            i_micro_kernel_config->alu_mov_instruction,
            i_gp_reg_mapping->gp_reg_help_0,
            i_gp_reg_mapping->gp_reg_reduce_loop, 8,
            0,
            i_gp_reg_mapping->gp_reg_scf,
            1 );
        libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_scf );
        libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
      }
      if (l_is_Ai4_Bi8_gemm > 0 && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_USE_MxK_ZPT) > 0)) {
        /* gp_reg_zpt is not assigned in the AMX register mapping */
        const unsigned int l_gp_reg_zpt = i_gp_reg_mapping->gp_reg_help_1;
        libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
        libxsmm_x86_instruction_push_reg( io_generated_code, l_gp_reg_zpt );
        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ZPT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
        libxsmm_x86_instruction_alu_mem( io_generated_code,
            i_micro_kernel_config->alu_mov_instruction,
            i_gp_reg_mapping->gp_reg_help_0,
            i_gp_reg_mapping->gp_reg_reduce_loop, 8,
            0,
            l_gp_reg_zpt,
            0 );
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction,
            l_gp_reg_zpt, ((long long)i_xgemm_desc->m) );
        libxsmm_x86_instruction_alu_mem( io_generated_code,
            i_micro_kernel_config->alu_mov_instruction,
            i_gp_reg_mapping->gp_reg_help_0,
            i_gp_reg_mapping->gp_reg_reduce_loop, 8,
            0,
            l_gp_reg_zpt,
            1 );
        libxsmm_x86_instruction_pop_reg( io_generated_code, l_gp_reg_zpt );
        libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
      }
    }

    libxsmm_x86_instruction_alu_mem( io_generated_code,
        i_micro_kernel_config->alu_mov_instruction,
        i_gp_reg_mapping->gp_reg_b_ptrs,
        i_gp_reg_mapping->gp_reg_reduce_loop, 8,
        0,
        i_gp_reg_mapping->gp_reg_b,
        0 );

    if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 || (i_micro_kernel_config->btrans_gemm_sw_pipeline > 0)) {
      l_b_offset = i_n_blocking * l_b_src_bytes;
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction,
          i_gp_reg_mapping->gp_reg_b, l_b_offset );
    } else {
      if ( libxsmm_is_runtime_set_ldb_gemm( i_xgemm_desc ) != 0 ) {
        libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_2 );

        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config,
                                                 LIBXSMM_GEMM_STACK_VAR_LDB_VAL, i_gp_reg_mapping->gp_reg_help_2 );

        libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_help_2,
                                         (long long)i_n_blocking * l_b_src_bytes);

        libxsmm_x86_instruction_alu_reg( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, i_gp_reg_mapping->gp_reg_help_2,
                                         i_gp_reg_mapping->gp_reg_b );

        libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_2 );
      } else {
        l_b_offset = i_n_blocking * i_xgemm_desc->ldb * l_b_src_bytes;
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction,
            i_gp_reg_mapping->gp_reg_b, l_b_offset );
      }
    }

    libxsmm_x86_instruction_alu_mem( io_generated_code,
        i_micro_kernel_config->alu_mov_instruction,
        i_gp_reg_mapping->gp_reg_b_ptrs,
        i_gp_reg_mapping->gp_reg_reduce_loop, 8,
        0,
        i_gp_reg_mapping->gp_reg_b,
        1 );
    libxsmm_generator_gemm_footer_reduceloop_amx( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc);
  } else if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_OFFSET) || (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE)) {
    /* handle trans B */
    int l_b_offset = 0;
    int l_b_src_bytes = (i_micro_kernel_config->fp32_to_bf16_b_sw_pipeline > 0) ? 4 : ((i_micro_kernel_config->fp8_via_bf16_sw_pipeline > 0) ? 1 : i_micro_kernel_config->datatype_size_in2);

    if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 || (i_micro_kernel_config->btrans_gemm_sw_pipeline > 0)) {
      l_b_offset = i_n_blocking * l_b_src_bytes;
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction,
          i_gp_reg_mapping->gp_reg_b_base, l_b_offset );
    } else {
      if ( libxsmm_is_runtime_set_ldb_gemm( i_xgemm_desc ) != 0 ) {
        libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_2 );

        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config,
                                                 LIBXSMM_GEMM_STACK_VAR_LDB_VAL, i_gp_reg_mapping->gp_reg_help_2 );

        libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_help_2,
                                         (long long)i_n_blocking * l_b_src_bytes);

        libxsmm_x86_instruction_alu_reg( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, i_gp_reg_mapping->gp_reg_help_2,
                                         i_gp_reg_mapping->gp_reg_b_base );

        libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_2 );
      } else {
        l_b_offset = i_n_blocking * i_xgemm_desc->ldb * l_b_src_bytes;
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction,
            i_gp_reg_mapping->gp_reg_b_base, l_b_offset );
      }
    }

    if (i_micro_kernel_config->norm_to_normT_B_ext_buf == 1) {
      libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
      libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_TRANS_EXT_BUF_B, i_gp_reg_mapping->gp_reg_help_0 );
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, (long long)i_n_blocking * 2 /*(i_micro_kernel_config->datatype_size/2)*/ );
      libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_TRANS_EXT_BUF_B, i_gp_reg_mapping->gp_reg_help_0 );
      libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
    }

    if (i_m_loop_exists) {
      if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) > 0 || i_micro_kernel_config->atrans_gemm_sw_pipeline > 0) {
        if ( libxsmm_is_runtime_set_lda_gemm( i_xgemm_desc ) != 0 ) {
          libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );

          libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config,
                                                   LIBXSMM_GEMM_STACK_VAR_LDA_VAL, i_gp_reg_mapping->gp_reg_help_0 );

          libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_help_0,
                                           ((long long)(i_xgemm_desc->m)*(4/a_vnni_adjustment)) );

          libxsmm_x86_instruction_alu_reg( io_generated_code, LIBXSMM_X86_INSTR_SUBQ, i_gp_reg_mapping->gp_reg_help_0,
                                           i_gp_reg_mapping->gp_reg_a_base );

          libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
        } else {
          libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction,
              i_gp_reg_mapping->gp_reg_a_base, ((i_micro_kernel_config->fp32_via_bf16_sw_pipeline > 0) ? ((long long)i_micro_kernel_config->fp32_via_bf16_original_lda * i_xgemm_desc->m * 4u) : (((long long)i_xgemm_desc->lda * i_xgemm_desc->m)*(4/a_vnni_adjustment))) );
        }
      } else {
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction,
            i_gp_reg_mapping->gp_reg_a_base, ((long long)i_xgemm_desc->m*l_a_packed_bytes/a_vnni_adjustment)/i_micro_kernel_config->sparsity_factor_A );
        if (l_is_Amxfp4_Bbf16_gemm > 0) {
          libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
          libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_MXSCALE_PTR, i_gp_reg_mapping->gp_reg_help_0 );
          libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_xgemm_desc->m));
          libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_MXSCALE_PTR, i_gp_reg_mapping->gp_reg_help_0 );
          libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
        }
        if (l_is_Ai4_Bi8_gemm > 0 && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_USE_MxK_ZPT) > 0)) {
          libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
          libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ZPT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
          libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_xgemm_desc->m));
          libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ZPT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
          libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
        }
        if (i_micro_kernel_config->decompress_A == 1) {
          libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
          libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BITMAP_PTR, i_gp_reg_mapping->gp_reg_help_0 );
          libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_xgemm_desc->m*4/*(i_micro_kernel_config->datatype_size)*/)/16 );
          libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BITMAP_PTR, i_gp_reg_mapping->gp_reg_help_0 );
          libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_DECOMPRESS_BUF, i_gp_reg_mapping->gp_reg_help_0 );
          libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_xgemm_desc->m*4/*(i_micro_kernel_config->datatype_size)*/) );
          libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_DECOMPRESS_BUF, i_gp_reg_mapping->gp_reg_help_0 );
          libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
        }
      }
    }
  } else {
    /* handle trans B */
    int l_b_offset = 0;
    int l_b_src_bytes = (i_micro_kernel_config->fp32_to_bf16_b_sw_pipeline > 0) ? 4 : ((i_micro_kernel_config->fp8_via_bf16_sw_pipeline > 0) ? 1 : i_micro_kernel_config->datatype_size_in2);

    if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 || (i_micro_kernel_config->btrans_gemm_sw_pipeline > 0)) {
      l_b_offset = i_n_blocking * l_b_src_bytes;
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction,
          i_gp_reg_mapping->gp_reg_b, l_b_offset );
    } else {
      if ( libxsmm_is_runtime_set_ldb_gemm( i_xgemm_desc ) != 0 ) {
        libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_2 );

        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config,
                                                 LIBXSMM_GEMM_STACK_VAR_LDB_VAL, i_gp_reg_mapping->gp_reg_help_2 );

        libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_help_2,
                                         (long long)i_n_blocking * l_b_src_bytes);

        libxsmm_x86_instruction_alu_reg( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, i_gp_reg_mapping->gp_reg_help_2,
                                         i_gp_reg_mapping->gp_reg_b );

        libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_2 );
      } else {
        l_b_offset = i_n_blocking * i_xgemm_desc->ldb * l_b_src_bytes;
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction,
            i_gp_reg_mapping->gp_reg_b, l_b_offset );
      }
    }

    if (i_micro_kernel_config->norm_to_normT_B_ext_buf == 1) {
      libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
      libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_TRANS_EXT_BUF_B, i_gp_reg_mapping->gp_reg_help_0 );
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, (long long)i_n_blocking * 2 /*(i_micro_kernel_config->datatype_size/2)*/ );
      libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_TRANS_EXT_BUF_B, i_gp_reg_mapping->gp_reg_help_0 );
      libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
    }

    if (i_m_loop_exists) {
      if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) > 0 || i_micro_kernel_config->atrans_gemm_sw_pipeline > 0) {
        if ( libxsmm_is_runtime_set_lda_gemm( i_xgemm_desc ) != 0 ) {
          libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );

          libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config,
                                                   LIBXSMM_GEMM_STACK_VAR_LDA_VAL, i_gp_reg_mapping->gp_reg_help_0 );

          libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_help_0,
                                           ((long long)(i_xgemm_desc->m)*(4/a_vnni_adjustment)) );

          libxsmm_x86_instruction_alu_reg( io_generated_code, LIBXSMM_X86_INSTR_SUBQ, i_gp_reg_mapping->gp_reg_help_0,
                                           i_gp_reg_mapping->gp_reg_a );

          libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
        } else {
          libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction,
            i_gp_reg_mapping->gp_reg_a, ((i_micro_kernel_config->fp32_via_bf16_sw_pipeline > 0) ? ((long long)i_micro_kernel_config->fp32_via_bf16_original_lda * i_xgemm_desc->m * 4u) : (((long long)i_xgemm_desc->lda * i_xgemm_desc->m)*(4/a_vnni_adjustment))) );
        }
      } else {
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction,
            i_gp_reg_mapping->gp_reg_a, ((long long)i_xgemm_desc->m*l_a_packed_bytes/a_vnni_adjustment)/i_micro_kernel_config->sparsity_factor_A );
        if (l_is_Amxfp4_Bbf16_gemm > 0) {
          libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
          libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_MXSCALE_PTR, i_gp_reg_mapping->gp_reg_help_0 );
          libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_xgemm_desc->m));
          libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_MXSCALE_PTR, i_gp_reg_mapping->gp_reg_help_0 );
          libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
        }

        if (i_micro_kernel_config->decompress_A == 1) {
          libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
          libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BITMAP_PTR, i_gp_reg_mapping->gp_reg_help_0 );
          libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_xgemm_desc->m*4/*(i_micro_kernel_config->datatype_size)*/)/16 );
          libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BITMAP_PTR, i_gp_reg_mapping->gp_reg_help_0 );
          libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_DECOMPRESS_BUF, i_gp_reg_mapping->gp_reg_help_0 );
          libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_xgemm_desc->m*4/*(i_micro_kernel_config->datatype_size)*/) );
          libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_DECOMPRESS_BUF, i_gp_reg_mapping->gp_reg_help_0 );
          libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
        }
      }
    }
  }
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_cmp_instruction, i_gp_reg_mapping->gp_reg_nloop, i_n_done );
  libxsmm_x86_instruction_jump_back_to_label( io_generated_code, i_micro_kernel_config->alu_jmp_instruction, io_loop_label_tracker );
}


LIBXSMM_API_INTERN
void libxsmm_generator_gemm_footer_mloop_amx( libxsmm_generated_code*             io_generated_code,
    libxsmm_loop_label_tracker*        io_loop_label_tracker,
    const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
    const libxsmm_micro_kernel_config* i_micro_kernel_config,
    const libxsmm_gemm_descriptor*     i_xgemm_desc,
    const unsigned int                 i_m_blocking,
    const unsigned int                 i_m_done,
    const unsigned int                 i_k_unrolled ) {
  int a_vnni_adjustment = ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) > 0) ? 1 : ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) > 0) ? 4/i_micro_kernel_config->datatype_size_in : i_micro_kernel_config->datatype_size_in;
  unsigned int l_is_Ai4_Bi8_gemm = libxsmm_x86_is_Ai4_Bi8_gemm(i_xgemm_desc);
  unsigned int l_is_Ai2_Bi8_gemm = libxsmm_x86_is_Ai2_Bi8_gemm(i_xgemm_desc);
  unsigned int l_is_Amxfp4_Bbf16_gemm = libxsmm_x86_is_Ablkscl_Bbf16_gemm(i_xgemm_desc);
  unsigned int l_is_Abf8_Bbf16_gemm = libxsmm_x86_is_Abf8_Bbf16_gemm(i_xgemm_desc);
  unsigned int l_is_Abf8_Bf16_gemm = libxsmm_x86_is_Abf8_Bf16_gemm(i_xgemm_desc);
  unsigned int l_is_Ahf8_Bbf16_gemm = libxsmm_x86_is_Ahf8_Bbf16_gemm(i_xgemm_desc);
  unsigned int l_a_packed_bytes = (l_is_Abf8_Bbf16_gemm > 0 || l_is_Abf8_Bf16_gemm > 0 || l_is_Ahf8_Bbf16_gemm > 0 || libxsmm_x86_is_Amxhf8_Bbf16_gemm(i_xgemm_desc) > 0) ? 2 : ((l_is_Amxfp4_Bbf16_gemm > 0 || l_is_Ai2_Bi8_gemm > 0) ? 1 : 4);

  if (i_micro_kernel_config->avnni_gemm_sw_pipeline > 0) {
    l_a_packed_bytes = i_micro_kernel_config->datatype_size_in;
  }
  if (i_micro_kernel_config->atrans_gemm_sw_pipeline > 0) {
    l_a_packed_bytes = 4/i_micro_kernel_config->datatype_size_in;
    a_vnni_adjustment = 4/i_micro_kernel_config->datatype_size_in;
  }
  /* F32->BF16 SW pipeline: original A pointer is F32. */
  if (i_micro_kernel_config->fp32_via_bf16_sw_pipeline > 0) {
    l_a_packed_bytes = 4;
    a_vnni_adjustment = 1;
  }
  if (i_micro_kernel_config->fp8_via_bf16_sw_pipeline > 0) {
    l_a_packed_bytes = (i_micro_kernel_config->fp8_via_bf16_a_vnni4 > 0) ? 4 : 1;
    a_vnni_adjustment = 1;
  }

  /* advance C pointer */
  if ( LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype ) ||  LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype )  ) {
    if (i_micro_kernel_config->vnni_format_C == 0) {
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction,
        i_gp_reg_mapping->gp_reg_c, (long long)i_m_blocking*2/*(i_micro_kernel_config->datatype_size/2)*/ );
    } else {
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction,
        i_gp_reg_mapping->gp_reg_c, (long long)i_m_blocking*2*2/*(i_micro_kernel_config->datatype_size/2)*/ );
    }
  } else if ( LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype ) || LIBXSMM_DATATYPE_HF8 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype ) || LIBXSMM_DATATYPE_BF8 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype )  ) {
    unsigned int vnni_c_adjustment = (i_micro_kernel_config->vnni_format_C > 0) ? 4 : 1;
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction,
        i_gp_reg_mapping->gp_reg_c, (long long)i_m_blocking * vnni_c_adjustment/**(i_micro_kernel_config->datatype_size/4)*/ );
  } else {
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction,
        i_gp_reg_mapping->gp_reg_c, (long long)i_m_blocking*4/*(i_micro_kernel_config->datatype_size)*/ );
  }

  /* Also adjust eltwise pointers */
  if (l_is_Ai4_Bi8_gemm > 0 && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_USE_COL_VEC_ZPT) > 0)) {
    libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ZPT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, (long long)i_m_blocking*i_micro_kernel_config->datatype_size_in);
    libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ZPT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
    libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
  }

  if ((i_micro_kernel_config->fused_relu == 1) || (i_micro_kernel_config->vnni_cvt_output_ext_buf == 1) || (i_micro_kernel_config->fused_relu_bwd == 1) || (i_micro_kernel_config->fused_colbias == 1) || (i_micro_kernel_config->overwrite_C == 0)) {
    libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
  }

  if ((i_micro_kernel_config->fused_relu == 1) && (i_micro_kernel_config->overwrite_C == 1) ) {
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_OUTPUT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, LIBXSMM_UPDIV((long long)i_m_blocking,8) );
    libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_OUTPUT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
  }

  if (i_micro_kernel_config->vnni_cvt_output_ext_buf == 1) {
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_OUTPUT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, (long long)i_m_blocking*2*2/*(i_micro_kernel_config->datatype_size/2)*/ );
    libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_OUTPUT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
  }

  if (i_micro_kernel_config->fused_relu_bwd == 1) {
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_RELU_BITMASK_PTR, i_gp_reg_mapping->gp_reg_help_0 );
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, LIBXSMM_UPDIV((long long)i_m_blocking,8) );
    libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_RELU_BITMASK_PTR, i_gp_reg_mapping->gp_reg_help_0 );
  }

  if (i_micro_kernel_config->overwrite_C == 0) {
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_OUTPUT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, (long long)i_m_blocking*2/*(i_micro_kernel_config->datatype_size/2)*/ );
    libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_OUTPUT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
  }

  if (i_micro_kernel_config->fused_colbias == 1) {
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BIAS_PTR, i_gp_reg_mapping->gp_reg_help_0 );
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, (long long)i_m_blocking * LIBXSMM_TYPESIZE(i_micro_kernel_config->colbias_dtype) );
    libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BIAS_PTR, i_gp_reg_mapping->gp_reg_help_0 );
  }

  if ((i_micro_kernel_config->fused_relu == 1) || (i_micro_kernel_config->vnni_cvt_output_ext_buf == 1) || (i_micro_kernel_config->fused_relu_bwd == 1) || (i_micro_kernel_config->fused_colbias == 1) || (i_micro_kernel_config->overwrite_C == 0)) {
    libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
  }

  if (i_k_unrolled == 0) {
    /* advance A pointer */
    if (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS) {
      libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
      libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_reduce_loop );
      libxsmm_generator_gemm_header_reduceloop_amx( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config );
      libxsmm_x86_instruction_alu_mem( io_generated_code,
          i_micro_kernel_config->alu_mov_instruction,
          i_gp_reg_mapping->gp_reg_a,
          i_gp_reg_mapping->gp_reg_reduce_loop, 8,
          0,
          i_gp_reg_mapping->gp_reg_help_0,
          0 );
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, i_gp_reg_mapping->gp_reg_help_0,
          ((long long)i_xgemm_desc->k * i_micro_kernel_config->datatype_size_in * i_xgemm_desc->lda ) - ((long long)i_m_blocking * l_a_packed_bytes/a_vnni_adjustment) );
      libxsmm_x86_instruction_alu_mem( io_generated_code,
          i_micro_kernel_config->alu_mov_instruction,
          i_gp_reg_mapping->gp_reg_a,
          i_gp_reg_mapping->gp_reg_reduce_loop, 8,
          0,
          i_gp_reg_mapping->gp_reg_help_0,
          1 );
      libxsmm_generator_gemm_footer_reduceloop_amx( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc);
      libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_reduce_loop );
      libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
    } else if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_OFFSET) || (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE)) {
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, i_gp_reg_mapping->gp_reg_a_base,
          0LL - ((long long)i_m_blocking * l_a_packed_bytes /a_vnni_adjustment) );
    } else {
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, i_gp_reg_mapping->gp_reg_a,
          ((long long)i_xgemm_desc->k * i_micro_kernel_config->datatype_size_in * i_xgemm_desc->lda ) - ((long long)i_m_blocking * l_a_packed_bytes/a_vnni_adjustment) );
    }
  } else {
  if (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS) {
    libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
    libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_reduce_loop );
    libxsmm_generator_gemm_header_reduceloop_amx( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config );
    libxsmm_x86_instruction_alu_mem( io_generated_code,
        i_micro_kernel_config->alu_mov_instruction,
        i_gp_reg_mapping->gp_reg_a_ptrs,
        i_gp_reg_mapping->gp_reg_reduce_loop, 8,
        0,
        i_gp_reg_mapping->gp_reg_a,
        0 );
    if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) > 0 || i_micro_kernel_config->atrans_gemm_sw_pipeline > 0) {
      if ( libxsmm_is_runtime_set_lda_gemm( i_xgemm_desc ) != 0 ) {
        libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );

        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config,
                                                 LIBXSMM_GEMM_STACK_VAR_LDA_VAL, i_gp_reg_mapping->gp_reg_help_0 );

        libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_help_0,
                                         (i_m_blocking * (l_a_packed_bytes/a_vnni_adjustment)) );

        libxsmm_x86_instruction_alu_reg( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, i_gp_reg_mapping->gp_reg_help_0,
                                         i_gp_reg_mapping->gp_reg_a );

        libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
      } else {
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_a,
            ((long long)i_m_blocking * ((i_micro_kernel_config->fp32_via_bf16_sw_pipeline > 0) ? (i_micro_kernel_config->fp32_via_bf16_original_lda * 4u) : (i_xgemm_desc->lda * i_micro_kernel_config->datatype_size_in))) );
      }
    } else {
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_a,
          ((long long)i_m_blocking * (l_a_packed_bytes/a_vnni_adjustment)) );
    }
    libxsmm_x86_instruction_alu_mem( io_generated_code,
        i_micro_kernel_config->alu_mov_instruction,
        i_gp_reg_mapping->gp_reg_a_ptrs,
        i_gp_reg_mapping->gp_reg_reduce_loop, 8,
        0,
        i_gp_reg_mapping->gp_reg_a,
        1 );
    libxsmm_generator_gemm_footer_reduceloop_amx( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc);
    libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_reduce_loop );
    libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );

    if (l_is_Amxfp4_Bbf16_gemm > 0) {
      libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_1 );
      libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
      libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_reduce_loop );
      libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_MXSCALE_PTR, i_gp_reg_mapping->gp_reg_help_1 );
      libxsmm_generator_gemm_header_reduceloop_amx( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config );
      libxsmm_x86_instruction_alu_mem( io_generated_code,
          i_micro_kernel_config->alu_mov_instruction,
          i_gp_reg_mapping->gp_reg_help_1,
          i_gp_reg_mapping->gp_reg_reduce_loop, 8,
          0,
          i_gp_reg_mapping->gp_reg_help_0,
          0 );
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_m_blocking) );
      libxsmm_x86_instruction_alu_mem( io_generated_code,
          i_micro_kernel_config->alu_mov_instruction,
          i_gp_reg_mapping->gp_reg_help_1,
          i_gp_reg_mapping->gp_reg_reduce_loop, 8,
          0,
          i_gp_reg_mapping->gp_reg_help_0,
          1 );
      libxsmm_generator_gemm_footer_reduceloop_amx( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc);
      libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_reduce_loop );
      libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
      libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_1 );
    }
    if (l_is_Ai4_Bi8_gemm > 0 && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_USE_MxK_ZPT) > 0)) {
      libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_1 );
      libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
      libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_reduce_loop );
      libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ZPT_PTR, i_gp_reg_mapping->gp_reg_help_1 );
      libxsmm_generator_gemm_header_reduceloop_amx( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config );
      libxsmm_x86_instruction_alu_mem( io_generated_code,
          i_micro_kernel_config->alu_mov_instruction,
          i_gp_reg_mapping->gp_reg_help_1,
          i_gp_reg_mapping->gp_reg_reduce_loop, 8,
          0,
          i_gp_reg_mapping->gp_reg_help_0,
          0 );
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_m_blocking) );
      libxsmm_x86_instruction_alu_mem( io_generated_code,
          i_micro_kernel_config->alu_mov_instruction,
          i_gp_reg_mapping->gp_reg_help_1,
          i_gp_reg_mapping->gp_reg_reduce_loop, 8,
          0,
          i_gp_reg_mapping->gp_reg_help_0,
          1 );
      libxsmm_generator_gemm_footer_reduceloop_amx( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc);
      libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_reduce_loop );
      libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
      libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_1 );
    }
  } else if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_OFFSET) || (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE)) {
    /* advance A pointer */
    if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) > 0 || i_micro_kernel_config->atrans_gemm_sw_pipeline > 0) {
      if ( libxsmm_is_runtime_set_lda_gemm( i_xgemm_desc ) != 0 ) {
        libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );

        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config,
                                                 LIBXSMM_GEMM_STACK_VAR_LDA_VAL, i_gp_reg_mapping->gp_reg_help_0 );

        libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_help_0,
                                         (i_m_blocking * (l_a_packed_bytes/a_vnni_adjustment)) );

        libxsmm_x86_instruction_alu_reg( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, i_gp_reg_mapping->gp_reg_help_0,
                                         i_gp_reg_mapping->gp_reg_a_base );

        libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
      } else {
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_a_base,
            ((long long)i_m_blocking * ((i_micro_kernel_config->fp32_via_bf16_sw_pipeline > 0) ? (i_micro_kernel_config->fp32_via_bf16_original_lda * 4u) : (i_xgemm_desc->lda * i_micro_kernel_config->datatype_size_in))) );
      }
    } else {
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_a_base,
          ((long long)i_m_blocking * l_a_packed_bytes/a_vnni_adjustment)/i_micro_kernel_config->sparsity_factor_A );
      if (l_is_Amxfp4_Bbf16_gemm > 0) {
        libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_MXSCALE_PTR, i_gp_reg_mapping->gp_reg_help_0 );
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_m_blocking));
        libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_MXSCALE_PTR, i_gp_reg_mapping->gp_reg_help_0 );
        libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
      }
      if (l_is_Ai4_Bi8_gemm > 0 && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_USE_MxK_ZPT) > 0)) {
        libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ZPT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_m_blocking));
        libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ZPT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
        libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
      }
      if (i_micro_kernel_config->decompress_A == 1) {
        libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BITMAP_PTR, i_gp_reg_mapping->gp_reg_help_0 );
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_m_blocking * 4/*(i_micro_kernel_config->datatype_size)*/)/16 );
        libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BITMAP_PTR, i_gp_reg_mapping->gp_reg_help_0 );
        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_DECOMPRESS_BUF, i_gp_reg_mapping->gp_reg_help_0 );
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_m_blocking * 4/*(i_micro_kernel_config->datatype_size)*/) );
        libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_DECOMPRESS_BUF, i_gp_reg_mapping->gp_reg_help_0 );
        libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
      }
    }
  } else {
    /* advance A pointer */
    if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) > 0 || i_micro_kernel_config->atrans_gemm_sw_pipeline > 0) {
      if ( libxsmm_is_runtime_set_lda_gemm( i_xgemm_desc ) != 0 ) {
        libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );

        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config,
                                                 LIBXSMM_GEMM_STACK_VAR_LDA_VAL, i_gp_reg_mapping->gp_reg_help_0 );

        libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_help_0,
                                         (i_m_blocking * (l_a_packed_bytes/a_vnni_adjustment)) );

        libxsmm_x86_instruction_alu_reg( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, i_gp_reg_mapping->gp_reg_help_0,
                                         i_gp_reg_mapping->gp_reg_a );

        libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
      } else {
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_a,
          ((long long)i_m_blocking * ((i_micro_kernel_config->fp32_via_bf16_sw_pipeline > 0) ? (i_micro_kernel_config->fp32_via_bf16_original_lda * 4u) : (i_xgemm_desc->lda * i_micro_kernel_config->datatype_size_in))));
      }
    } else {
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_a,
          ((long long)i_m_blocking * l_a_packed_bytes/a_vnni_adjustment)/i_micro_kernel_config->sparsity_factor_A );
      if (l_is_Amxfp4_Bbf16_gemm > 0) {
        libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_MXSCALE_PTR, i_gp_reg_mapping->gp_reg_help_0 );
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_m_blocking));
        libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_MXSCALE_PTR, i_gp_reg_mapping->gp_reg_help_0 );
        libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
      }
      if (i_micro_kernel_config->decompress_A == 1) {
        libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BITMAP_PTR, i_gp_reg_mapping->gp_reg_help_0 );
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_m_blocking * 4/*(i_micro_kernel_config->datatype_size)*/)/16 );
        libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BITMAP_PTR, i_gp_reg_mapping->gp_reg_help_0 );
        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_DECOMPRESS_BUF, i_gp_reg_mapping->gp_reg_help_0 );
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_m_blocking * 4/*(i_micro_kernel_config->datatype_size)*/) );
        libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_DECOMPRESS_BUF, i_gp_reg_mapping->gp_reg_help_0 );
        libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
      }
    }
  }
  }

  /* loop handling */
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_cmp_instruction, i_gp_reg_mapping->gp_reg_mloop, i_m_done );
  libxsmm_x86_instruction_jump_back_to_label( io_generated_code, i_micro_kernel_config->alu_jmp_instruction, io_loop_label_tracker );
}

LIBXSMM_API_INLINE
void libxsmm_generator_gemm_load_C_amx_early( libxsmm_generated_code*            io_generated_code,
    libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
    const libxsmm_micro_kernel_config* i_micro_kernel_config,
    const libxsmm_gemm_descriptor*     i_xgemm_desc,
    libxsmm_blocking_info_t*           n_blocking_info,
    libxsmm_blocking_info_t*           m_blocking_info ) {
  int im, in, acc_id = 0, i_n_offset, i_m_offset, i_m_offset_bias = 0, zmm_reg = 0;
  int vbias_reg = 31;
  int m_tiles = m_blocking_info->tiles;
  int n_tiles = n_blocking_info->tiles;
  unsigned int l_enforce_Mx1_amx_tile_blocking = i_micro_kernel_config->enforce_Mx1_amx_tile_blocking;
  unsigned int col = 0;
  unsigned int gp_reg_bias = (i_micro_kernel_config->m_loop_exists == 0) ? i_gp_reg_mapping->gp_reg_help_0 : i_gp_reg_mapping->gp_reg_help_1;
  unsigned int gp_ldc_aux = i_gp_reg_mapping->gp_reg_ldb;

  if ((0 == (LIBXSMM_GEMM_FLAG_BETA_0 & i_xgemm_desc->flags)) &&
      !((LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) && (LIBXSMM_DATATYPE_F32 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype )) )) { /* Beta=1 */
    /* Check if we have to fuse colbias bcast */
    if (i_micro_kernel_config->fused_colbias == 1) {
      gp_reg_bias = i_gp_reg_mapping->gp_reg_lda;
      libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BIAS_PTR, gp_reg_bias );
    }
    if (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype ) || LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype ) || LIBXSMM_DATATYPE_BF8 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype ) || LIBXSMM_DATATYPE_HF8 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype ) ) {
      unsigned int gp_reg_gemm_scratch = (i_micro_kernel_config->n_loop_exists == 0) ? i_gp_reg_mapping->gp_reg_help_1 : i_gp_reg_mapping->gp_reg_help_0;
      /* Check if we have to save the tmp registers */
      if ( (gp_reg_gemm_scratch == i_gp_reg_mapping->gp_reg_help_0) && (i_micro_kernel_config->m_loop_exists == 1)  ) {
        libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
      }
      libxsmm_x86_instruction_alu_imm(io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_ldc, ((long long)i_micro_kernel_config->gemm_scratch_ld * 4/*l_micro_kernel_config.datatype_size*/)/4);
      libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_GEMM_SCRATCH_PTR, gp_reg_gemm_scratch );
      i_m_offset = 0;
      i_m_offset_bias = 0;
      for (im = 0; im < m_tiles; im++) {
        unsigned int vload_instr = (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype ) || LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype )) ? LIBXSMM_X86_INSTR_VMOVDQU16 : LIBXSMM_X86_INSTR_VMOVDQU8;
        char vload_name = (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype ) || LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype )) ? 'y' : 'x';
        i_n_offset = 0;
        if (i_micro_kernel_config->fused_colbias == 1) {
          char l_vname_ld;
          unsigned int l_ld_instr;
          libxsmm_generator_gemm_amx_colbias_load_props( i_micro_kernel_config, &l_vname_ld, &l_ld_instr );
          libxsmm_x86_instruction_vec_move( io_generated_code,
              i_micro_kernel_config->instruction_set,
              l_ld_instr,
              gp_reg_bias,
              LIBXSMM_X86_GP_REG_UNDEF, 0,
              i_m_offset_bias * LIBXSMM_TYPESIZE(i_micro_kernel_config->colbias_dtype),
              l_vname_ld,
              vbias_reg, (im == m_tiles-1) ? i_micro_kernel_config->mask_m_fp32 : 0, 1, 0 );
          libxsmm_generator_cvt_to_ps_avx512( io_generated_code, i_micro_kernel_config->vector_name, i_micro_kernel_config->colbias_dtype, vbias_reg, vbias_reg);
          i_m_offset_bias += m_blocking_info->sizes[im];
        }

        if ( libxsmm_is_runtime_set_ldc_gemm( i_xgemm_desc ) != 0 ) {
          libxsmm_x86_instruction_push_reg( io_generated_code, gp_ldc_aux);
        }

        for (in = 0; in < n_tiles; in++) {
          /* Now for all the columns in the tile, upconvert them to F32 from BF16 */
          for (col = 0; col < n_blocking_info->sizes[in]; col++) {
            int l_displacement = ( libxsmm_is_runtime_set_ldc_gemm( i_xgemm_desc ) != 0 ) ?  i_m_offset * i_micro_kernel_config->datatype_size_out : ( ((i_n_offset+col) * i_xgemm_desc->ldc) + i_m_offset) * i_micro_kernel_config->datatype_size_out;
            int l_idx_register = ( libxsmm_is_runtime_set_ldc_gemm( i_xgemm_desc ) != 0 ) ? gp_ldc_aux : LIBXSMM_X86_GP_REG_UNDEF;
            int l_scale = ( libxsmm_is_runtime_set_ldc_gemm( i_xgemm_desc ) != 0 ) ? i_micro_kernel_config->datatype_size_out : 0;

            zmm_reg = (col % 4) + i_micro_kernel_config->reserved_zmms;  /* we do mod 4 as are otherwise running out ymms */

            if ( libxsmm_is_runtime_set_ldc_gemm( i_xgemm_desc ) != 0 ) {
              libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_LDC_VAL, gp_ldc_aux );
              libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, gp_ldc_aux, (i_n_offset+col));
            }

            /* load 16 bit values into ymm portion of the register */
            libxsmm_x86_instruction_vec_move( io_generated_code,
                i_micro_kernel_config->instruction_set,
                vload_instr,
                i_gp_reg_mapping->gp_reg_c,
                l_idx_register, l_scale,
                l_displacement,
                vload_name,
                zmm_reg, (im == m_tiles-1) ? i_micro_kernel_config->mask_m_fp32 : 0, 1, 0 );

            libxsmm_generator_cvt_to_ps_avx512( io_generated_code, i_micro_kernel_config->vector_name, (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype ), zmm_reg, zmm_reg);
            if (i_micro_kernel_config->fused_colbias == 1) {
              libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VADDPS, 'z', zmm_reg, vbias_reg, zmm_reg );
            }
            /* Store upconverted column to GEMM scratch */
            libxsmm_x86_instruction_vec_move( io_generated_code,
                i_micro_kernel_config->instruction_set,
                LIBXSMM_X86_INSTR_VMOVUPS,
                gp_reg_gemm_scratch,
                LIBXSMM_X86_GP_REG_UNDEF, 0,
                ((i_n_offset+col) * i_micro_kernel_config->gemm_scratch_ld + i_m_offset) * 4,
                i_micro_kernel_config->vector_name,
                zmm_reg, (im == m_tiles-1) ? i_micro_kernel_config->mask_m_fp32 : 0, 0, 1 );
          }
          /* Move zmm registers stored in GEMM scratch to the proper tile */

          libxsmm_x86_instruction_tile_move( io_generated_code,
              i_micro_kernel_config->instruction_set,
              LIBXSMM_X86_INSTR_TILELOADD,
              gp_reg_gemm_scratch,
              i_gp_reg_mapping->gp_reg_ldc,
              4,
              (i_n_offset * i_micro_kernel_config->gemm_scratch_ld + i_m_offset) * 4,
              acc_id);
          acc_id++;
          if ((n_tiles == 1) && (l_enforce_Mx1_amx_tile_blocking == 0)) {
            acc_id++;
          }
          i_n_offset += n_blocking_info->sizes[in];
        }
        if ( libxsmm_is_runtime_set_ldc_gemm( i_xgemm_desc ) != 0 ) {
          libxsmm_x86_instruction_pop_reg( io_generated_code, gp_ldc_aux);
        }
        i_m_offset += m_blocking_info->sizes[im];
      }
      /* Check if we have to restore the tmp registers */
      if ( libxsmm_is_runtime_set_ldc_gemm( i_xgemm_desc ) != 0 ) {
        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_LDC_VAL, i_gp_reg_mapping->gp_reg_ldc );
      } else {
        libxsmm_x86_instruction_alu_imm(io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_ldc, ((long long)i_xgemm_desc->ldc * 4/*l_micro_kernel_config.datatype_size*/)/4);
      }
      if ( (gp_reg_gemm_scratch == i_gp_reg_mapping->gp_reg_help_0) && (i_micro_kernel_config->m_loop_exists == 1)  ) {
        libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
      }
    } else {
      i_m_offset = 0;
      i_m_offset_bias = 0;
      for (im = 0; im < m_tiles; im++) {
        i_n_offset = 0;
        if (i_micro_kernel_config->fused_colbias == 1) {
          char l_vname_ld;
          unsigned int l_ld_instr;
          libxsmm_generator_gemm_amx_colbias_load_props( i_micro_kernel_config, &l_vname_ld, &l_ld_instr );

          libxsmm_x86_instruction_vec_move( io_generated_code,
              i_micro_kernel_config->instruction_set,
              l_ld_instr,
              gp_reg_bias,
              LIBXSMM_X86_GP_REG_UNDEF, 0,
              i_m_offset_bias * LIBXSMM_TYPESIZE(i_micro_kernel_config->colbias_dtype),
              l_vname_ld,
              vbias_reg, (im == m_tiles-1) ? i_micro_kernel_config->mask_m_fp32 : 0, 1, 0 );
          libxsmm_generator_cvt_to_ps_avx512( io_generated_code, i_micro_kernel_config->vector_name, i_micro_kernel_config->colbias_dtype, vbias_reg, vbias_reg);
          i_m_offset_bias += m_blocking_info->sizes[im];
        }

        if ( libxsmm_is_runtime_set_ldc_gemm( i_xgemm_desc ) != 0 ) {
          libxsmm_x86_instruction_push_reg( io_generated_code, gp_ldc_aux);
        }

        for (in = 0; in < n_tiles; in++) {
          long long l_tile_base_reg = ( libxsmm_is_runtime_set_ldc_gemm( i_xgemm_desc ) != 0 ) ? gp_ldc_aux : i_gp_reg_mapping->gp_reg_c;
          long long l_tile_disp = ( libxsmm_is_runtime_set_ldc_gemm( i_xgemm_desc ) != 0 ) ? (long long)i_m_offset * 4 : ((long long)i_n_offset * i_xgemm_desc->ldc + i_m_offset) * 4;
          if (i_micro_kernel_config->fused_colbias == 1) {
            for (col = 0; col < n_blocking_info->sizes[in]; col++) {
              long long  l_displacement = ( libxsmm_is_runtime_set_ldc_gemm( i_xgemm_desc ) != 0 ) ? (long long)i_m_offset * 4 : ((long long)(i_n_offset+col) * i_xgemm_desc->ldc + i_m_offset) * 4;
              int l_idx_register = ( libxsmm_is_runtime_set_ldc_gemm( i_xgemm_desc ) != 0 ) ? gp_ldc_aux : LIBXSMM_X86_GP_REG_UNDEF;
              int l_scale = ( libxsmm_is_runtime_set_ldc_gemm( i_xgemm_desc ) != 0 ) ? 4 : 0;
              if ( libxsmm_is_runtime_set_ldc_gemm( i_xgemm_desc ) != 0 ) {
                libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_LDC_VAL, gp_ldc_aux );
                libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, gp_ldc_aux, (i_n_offset+col));
              }
              zmm_reg = (col % (30-i_micro_kernel_config->reserved_zmms)) + i_micro_kernel_config->reserved_zmms;
              libxsmm_x86_instruction_vec_move( io_generated_code,
                  i_micro_kernel_config->instruction_set,
                  LIBXSMM_X86_INSTR_VMOVUPS,
                  i_gp_reg_mapping->gp_reg_c,
                  l_idx_register, l_scale,
                  l_displacement,
                  'z',
                  zmm_reg, (im == m_tiles-1) ? i_micro_kernel_config->mask_m_fp32 : 0, 1, 0 );
              libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VADDPS, 'z', zmm_reg, vbias_reg, zmm_reg );
              libxsmm_x86_instruction_vec_move( io_generated_code,
                  i_micro_kernel_config->instruction_set,
                  LIBXSMM_X86_INSTR_VMOVUPS,
                  i_gp_reg_mapping->gp_reg_c,
                  l_idx_register, l_scale,
                  l_displacement,
                  'z',
                  zmm_reg, (im == m_tiles-1) ? i_micro_kernel_config->mask_m_fp32 : 0, 0, 1 );
            }
          }
          if ( libxsmm_is_runtime_set_ldc_gemm( i_xgemm_desc ) != 0 ) {
            libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_LDC_VAL, gp_ldc_aux );
            libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, gp_ldc_aux, (long long)i_n_offset*4);
            libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_c, gp_ldc_aux);
          }
          libxsmm_x86_instruction_tile_move( io_generated_code,
              i_micro_kernel_config->instruction_set,
              LIBXSMM_X86_INSTR_TILELOADD,
              l_tile_base_reg,
              i_gp_reg_mapping->gp_reg_ldc,
              4,
              l_tile_disp,
              acc_id);

          acc_id++;
          if ((n_tiles == 1) && (l_enforce_Mx1_amx_tile_blocking == 0)) {
            acc_id++;
          }
          i_n_offset += n_blocking_info->sizes[in];
        }
        if ( libxsmm_is_runtime_set_ldc_gemm( i_xgemm_desc ) != 0 ) {
          libxsmm_x86_instruction_pop_reg( io_generated_code, gp_ldc_aux);
        }
        i_m_offset += m_blocking_info->sizes[im];
      }
    }
    if (i_micro_kernel_config->fused_colbias == 1) {
      if ( libxsmm_is_runtime_set_lda_gemm( i_xgemm_desc ) != 0 ) {
        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_LDA_VAL, i_gp_reg_mapping->gp_reg_lda );
      } else {
        libxsmm_x86_instruction_alu_imm(io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_lda, ((long long)i_xgemm_desc->lda * 4/*l_micro_kernel_config.datatype_size*/)/4);
      }
    }
  } else { /* Beta=0 */
    /* Check if we have to fuse colbias bcast */
    if ((i_micro_kernel_config->fused_colbias == 1) &&
        !((LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) && (LIBXSMM_DATATYPE_F32 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype )) )) {

      if (LIBXSMM_GEMM_FUSED_COLBIAS(i_micro_kernel_config, LIBXSMM_DATATYPE_F32)) {
        if ( (gp_reg_bias == i_gp_reg_mapping->gp_reg_help_1) && (i_micro_kernel_config->n_loop_exists == 1)  ) {
          libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_1 );
        }
        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BIAS_PTR, gp_reg_bias );
        /* Set gp_reg_ldc to 0 in order to broadcast the bias */
        libxsmm_x86_instruction_alu_imm(io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_ldc, 0);
        i_m_offset = 0;
        for (im = 0; im < m_tiles; im++) {
          i_n_offset = 0;
          for (in = 0; in < n_tiles; in++) {
            libxsmm_x86_instruction_tile_move( io_generated_code,
                i_micro_kernel_config->instruction_set,
                LIBXSMM_X86_INSTR_TILELOADD,
                gp_reg_bias,
                i_gp_reg_mapping->gp_reg_ldc,
                4,
                i_m_offset * 4,
                acc_id);

            acc_id++;
            if ((n_tiles == 1) && (l_enforce_Mx1_amx_tile_blocking == 0)) {
              acc_id++;
            }
            i_n_offset += n_blocking_info->sizes[in];
          }
          i_m_offset += m_blocking_info->sizes[im];
        }

        if ( (gp_reg_bias == i_gp_reg_mapping->gp_reg_help_1) && (i_micro_kernel_config->n_loop_exists == 1)  ) {
          libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_1 );
        }
        /* Restore gp_reg_ldc to proper value */
        if ( libxsmm_is_runtime_set_ldc_gemm( i_xgemm_desc ) != 0 ) {
          libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_LDC_VAL, i_gp_reg_mapping->gp_reg_ldc );
        } else {
          libxsmm_x86_instruction_alu_imm(io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_ldc, ((long long)i_xgemm_desc->ldc * 4)/4);
        }
      } else if (i_micro_kernel_config->fused_colbias == 1) {

        unsigned int gp_reg_gemm_scratch = (i_micro_kernel_config->m_loop_exists == 0) ? i_gp_reg_mapping->gp_reg_help_1 : i_gp_reg_mapping->gp_reg_help_0;

        if ( (gp_reg_bias == i_gp_reg_mapping->gp_reg_help_1) && (i_micro_kernel_config->n_loop_exists == 1)  ) {
          libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_1 );
        }
        if ( (gp_reg_bias == i_gp_reg_mapping->gp_reg_help_0) && (i_micro_kernel_config->m_loop_exists == 1)  ) {
          libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
        }
        if ( (gp_reg_gemm_scratch == i_gp_reg_mapping->gp_reg_help_1) && (i_micro_kernel_config->n_loop_exists == 1)  ) {
          libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_1 );
        }
        if ( (gp_reg_gemm_scratch == i_gp_reg_mapping->gp_reg_help_0) && (i_micro_kernel_config->m_loop_exists == 1)  ) {
          libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
        }

        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BIAS_PTR, gp_reg_bias );
        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_GEMM_SCRATCH_PTR, gp_reg_gemm_scratch );

        /* Upconvert bf16 bias to GEMM scratch */
        i_m_offset = 0;
        for (im = 0; im < m_tiles; im++) {
          char l_vname_ld;
          unsigned int l_ld_instr;
          libxsmm_generator_gemm_amx_colbias_load_props( i_micro_kernel_config, &l_vname_ld, &l_ld_instr );
          zmm_reg = (im % (30-i_micro_kernel_config->reserved_zmms)) + i_micro_kernel_config->reserved_zmms;
          /* load 16 bit values into ymm portion of the register */
          libxsmm_x86_instruction_vec_move( io_generated_code,
              i_micro_kernel_config->instruction_set,
              l_ld_instr,
              gp_reg_bias,
              LIBXSMM_X86_GP_REG_UNDEF, 0,
              i_m_offset * LIBXSMM_TYPESIZE(i_micro_kernel_config->colbias_dtype),
              l_vname_ld,
              zmm_reg, (im == m_tiles-1) ? i_micro_kernel_config->mask_m_fp32 : 0, 1, 0 );
          libxsmm_generator_cvt_to_ps_avx512( io_generated_code, i_micro_kernel_config->vector_name, i_micro_kernel_config->colbias_dtype, zmm_reg, zmm_reg);
          /* Store upconverted column to GEMM scratch */
          libxsmm_x86_instruction_vec_move( io_generated_code,
              i_micro_kernel_config->instruction_set,
              LIBXSMM_X86_INSTR_VMOVUPS,
              gp_reg_gemm_scratch,
              LIBXSMM_X86_GP_REG_UNDEF, 0,
              i_m_offset * 4,
              i_micro_kernel_config->vector_name,
              zmm_reg, (im == m_tiles-1) ? i_micro_kernel_config->mask_m_fp32 : 0, 0, 1 );
          i_m_offset += m_blocking_info->sizes[im];
        }

        /* Set gp_reg_ldc to 0 in order to broadcast the bias */
        libxsmm_x86_instruction_alu_imm(io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_ldc, 0);
        i_m_offset = 0;
        for (im = 0; im < m_tiles; im++) {
          i_n_offset = 0;
          for (in = 0; in < n_tiles; in++) {
            libxsmm_x86_instruction_tile_move( io_generated_code,
                i_micro_kernel_config->instruction_set,
                LIBXSMM_X86_INSTR_TILELOADD,
                gp_reg_gemm_scratch,
                i_gp_reg_mapping->gp_reg_ldc,
                4,
                i_m_offset * 4,
                acc_id);

            acc_id++;
            if ((n_tiles == 1) && (l_enforce_Mx1_amx_tile_blocking == 0)) {
              acc_id++;
            }
            i_n_offset += n_blocking_info->sizes[in];
          }
          i_m_offset += m_blocking_info->sizes[im];
        }

        if ( (gp_reg_gemm_scratch == i_gp_reg_mapping->gp_reg_help_1) && (i_micro_kernel_config->n_loop_exists == 1)  ) {
          libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_1 );
        }
        if ( (gp_reg_gemm_scratch == i_gp_reg_mapping->gp_reg_help_0) && (i_micro_kernel_config->m_loop_exists == 1)  ) {
          libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
        }
        if ( (gp_reg_bias == i_gp_reg_mapping->gp_reg_help_1) && (i_micro_kernel_config->n_loop_exists == 1)  ) {
          libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_1 );
        }
        if ( (gp_reg_bias == i_gp_reg_mapping->gp_reg_help_0) && (i_micro_kernel_config->m_loop_exists == 1)  ) {
          libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
        }

        /* Restore gp_reg_ldc to proper value */
        if ( libxsmm_is_runtime_set_ldc_gemm( i_xgemm_desc ) != 0 ) {
          libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_LDC_VAL, i_gp_reg_mapping->gp_reg_ldc );
        } else {
          libxsmm_x86_instruction_alu_imm(io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_ldc, ((long long)i_xgemm_desc->ldc * 4/*l_micro_kernel_config.datatype_size*/)/4);
        }
      }
    } else {
      for (im = 0; im < m_tiles; im++) {
        for (in = 0; in < n_tiles; in++) {
          libxsmm_x86_instruction_tile_move( io_generated_code,
              i_micro_kernel_config->instruction_set,
              LIBXSMM_X86_INSTR_TILEZERO,
              LIBXSMM_X86_GP_REG_UNDEF,
              LIBXSMM_X86_GP_REG_UNDEF,
              0,
              0,
              acc_id);
          acc_id++;
          if ((n_tiles == 1) && (l_enforce_Mx1_amx_tile_blocking == 0)) {
            acc_id++;
          }
        }
      }
    }
  }
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_load_C_amx( libxsmm_generated_code*            io_generated_code,
    libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
    libxsmm_micro_kernel_config* i_micro_kernel_config,
    const libxsmm_gemm_descriptor*     i_xgemm_desc,
    libxsmm_blocking_info_t*           n_blocking_info,
    libxsmm_blocking_info_t*           m_blocking_info ) {

  int im, in, acc_id = 0, i_m_offset;
  unsigned int l_dual;
  int m_tiles = m_blocking_info->tiles;
  int n_tiles = n_blocking_info->tiles;
  unsigned int l_enforce_Mx1_amx_tile_blocking = i_micro_kernel_config->enforce_Mx1_amx_tile_blocking;
  unsigned int l_is_Ai4_Bi8_gemm = libxsmm_x86_is_Ai4_Bi8_gemm(i_xgemm_desc);
  unsigned int gp_reg_zpt = (i_micro_kernel_config->m_loop_exists == 0) ? i_gp_reg_mapping->gp_reg_help_0 : i_gp_reg_mapping->gp_reg_help_1;

  if (l_is_Ai4_Bi8_gemm > 0 && (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_USE_COL_VEC_ZPT) > 0) {
    libxsmm_x86_instruction_push_reg( io_generated_code, gp_reg_zpt );
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ZPT_PTR, gp_reg_zpt );
    i_m_offset = 0;
    for ( im = 0; im < m_tiles; im++ ) {
      unsigned int l_vreg = i_micro_kernel_config->perm_table_zpt_bcast + 1 + im;
      libxsmm_x86_instruction_unified_vec_move( io_generated_code, LIBXSMM_X86_INSTR_VMOVDQU8,
          gp_reg_zpt, LIBXSMM_X86_GP_REG_UNDEF, 0,
          i_m_offset * i_micro_kernel_config->datatype_size_in,
          'x',
          l_vreg, (im == m_tiles-1) ? i_micro_kernel_config->mask_m_fp32 : 0, i_micro_kernel_config->mask_m_fp32, 0 );
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMB, i_micro_kernel_config->vector_name, l_vreg, i_micro_kernel_config->perm_table_zpt_bcast, l_vreg);
      i_m_offset += m_blocking_info->sizes[im];
    }
    libxsmm_x86_instruction_pop_reg( io_generated_code, gp_reg_zpt );
  }

  l_dual = libxsmm_generator_gemm_amx_late_C_dispatch_begin( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config );
  if (0 != i_micro_kernel_config->amx_late_C_cur) {
    /* C late: the tiles start at zero, C (beta=1) and the column bias are added by the tile stores */
    for (im = 0; im < m_tiles; im++) {
      for (in = 0; in < n_tiles; in++) {
        libxsmm_x86_instruction_tile_move( io_generated_code,
            i_micro_kernel_config->instruction_set,
            LIBXSMM_X86_INSTR_TILEZERO,
            LIBXSMM_X86_GP_REG_UNDEF,
            LIBXSMM_X86_GP_REG_UNDEF,
            0,
            0,
            acc_id);
        acc_id++;
        if ((n_tiles == 1) && (l_enforce_Mx1_amx_tile_blocking == 0)) {
          acc_id++;
        }
      }
    }
  } else {
    libxsmm_generator_gemm_load_C_amx_early( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, n_blocking_info, m_blocking_info );
  }
  if (0 != l_dual) {
    libxsmm_generator_gemm_amx_late_C_dispatch_else( io_generated_code, i_micro_kernel_config );
    libxsmm_generator_gemm_load_C_amx_early( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, n_blocking_info, m_blocking_info );
    libxsmm_generator_gemm_amx_late_C_dispatch_end( io_generated_code, i_micro_kernel_config );
  }
}

LIBXSMM_API_INLINE
void libxsmm_generator_gemm_store_C_amx_tiles( libxsmm_generated_code*            io_generated_code,
    libxsmm_gp_reg_mapping*            i_gp_reg_mapping,
    libxsmm_micro_kernel_config*       i_micro_kernel_config,
    const libxsmm_gemm_descriptor*     i_xgemm_desc,
    libxsmm_blocking_info_t*           n_blocking_info,
    libxsmm_blocking_info_t*           m_blocking_info ) {
  int m_tiles = m_blocking_info->tiles;
  int n_tiles = n_blocking_info->tiles;
  int _C_tile_done[4] = { 0 };
  int i, im, in;

  for (i = 0; i < m_tiles*n_tiles; i++) {
    im = i_micro_kernel_config->_im[i];
    in = i_micro_kernel_config->_in[i];
    _C_tile_done[i_micro_kernel_config->_C_tile_id[i]] = 1;
    if (i_micro_kernel_config->use_paired_tilestores == 1) {
      /* If mate C tile is also ready, then two paired tilestore */
      if (_C_tile_done[i_micro_kernel_config->_C_tile_mate_id[i_micro_kernel_config->_C_tile_id[i]]] == 1) {
        int min_mate_C_id = (i_micro_kernel_config->_C_tile_id[i] < i_micro_kernel_config->_C_tile_mate_id[i_micro_kernel_config->_C_tile_id[i]]) ? i_micro_kernel_config->_C_tile_id[i] : i_micro_kernel_config->_C_tile_mate_id[i_micro_kernel_config->_C_tile_id[i]];
        int im_store = min_mate_C_id / n_tiles;
        int in_store = min_mate_C_id % n_tiles;
        libxsmm_generator_gemm_amx_paired_tilestore( io_generated_code,
            i_gp_reg_mapping,
            i_micro_kernel_config,
            i_xgemm_desc,
            min_mate_C_id,
            i_micro_kernel_config->_C_tile_mate_id[min_mate_C_id],
            i_micro_kernel_config->_im_offset_prefix_sums[im_store],
            i_micro_kernel_config->_in_offset_prefix_sums[in_store],
            n_blocking_info->sizes[in_store]);
      }
    } else {
      libxsmm_generator_gemm_amx_single_tilestore( io_generated_code,
          i_gp_reg_mapping,
          i_micro_kernel_config,
          i_xgemm_desc,
          i_micro_kernel_config->_C_tile_id[i],
          i_micro_kernel_config->_im_offset_prefix_sums[im],
          i_micro_kernel_config->_in_offset_prefix_sums[in],
          n_blocking_info->sizes[in]);
    }
  }
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_store_C_amx( libxsmm_generated_code*            io_generated_code,
    libxsmm_gp_reg_mapping*            i_gp_reg_mapping,
    libxsmm_micro_kernel_config*       i_micro_kernel_config,
    const libxsmm_gemm_descriptor*     i_xgemm_desc,
    libxsmm_blocking_info_t*           n_blocking_info,
    libxsmm_blocking_info_t*           m_blocking_info ) {
  unsigned int l_dual = libxsmm_generator_gemm_amx_late_C_dispatch_begin( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config );
  libxsmm_generator_gemm_store_C_amx_tiles( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, n_blocking_info, m_blocking_info );
  if (0 != l_dual) {
    libxsmm_generator_gemm_amx_late_C_dispatch_else( io_generated_code, i_micro_kernel_config );
    libxsmm_generator_gemm_store_C_amx_tiles( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, n_blocking_info, m_blocking_info );
    libxsmm_generator_gemm_amx_late_C_dispatch_end( io_generated_code, i_micro_kernel_config );
  }
}

LIBXSMM_API_INTERN
void libxsmm_setup_tile( unsigned int tile_id, unsigned int n_rows, unsigned int n_cols, libxsmm_tile_config *tc) {
  switch (tile_id) {
    case 0:
      tc->tile0rowsb = (unsigned short)(n_rows * 4);
      tc->tile0cols  = (unsigned char)n_cols;
      break;
    case 1:
      tc->tile1rowsb = (unsigned short)(n_rows * 4);
      tc->tile1cols  = (unsigned char)n_cols;
      break;
    case 2:
      tc->tile2rowsb = (unsigned short)(n_rows * 4);
      tc->tile2cols  = (unsigned char)n_cols;
      break;
    case 3:
      tc->tile3rowsb = (unsigned short)(n_rows * 4);
      tc->tile3cols  = (unsigned char)n_cols;
      break;
    case 4:
      tc->tile4rowsb = (unsigned short)(n_rows * 4);
      tc->tile4cols  = (unsigned char)n_cols;
      break;
    case 5:
      tc->tile5rowsb = (unsigned short)(n_rows * 4);
      tc->tile5cols  = (unsigned char)n_cols;
      break;
    case 6:
      tc->tile6rowsb = (unsigned short)(n_rows * 4);
      tc->tile6cols  = (unsigned char)n_cols;
      break;
    case 7:
      tc->tile7rowsb = (unsigned short)(n_rows * 4);
      tc->tile7cols  = (unsigned char)n_cols;
      break;
    default:
      LIBXSMM_ASSERT_MSG(0, "valid tile id");
  }
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_amx_setup_masking_infra( libxsmm_generated_code* io_generated_code, libxsmm_micro_kernel_config*  i_micro_kernel_config ) {

  unsigned int reserved_mask_regs = i_micro_kernel_config->reserved_mask_regs;
  unsigned int temp_reg = LIBXSMM_X86_GP_REG_R10;
  i_micro_kernel_config->mask_m_fp32        = 0;
  i_micro_kernel_config->mask_m_bf16        = 0;

  if (i_micro_kernel_config->m_remainder > 0) {
    reserved_mask_regs  += 2;
    i_micro_kernel_config->mask_m_fp32  = reserved_mask_regs - 1;
    i_micro_kernel_config->mask_m_bf16  = reserved_mask_regs - 2;
    libxsmm_generator_initialize_avx512_mask( io_generated_code, temp_reg, i_micro_kernel_config->mask_m_fp32, 16 - i_micro_kernel_config->m_remainder, LIBXSMM_DATATYPE_F32);
    libxsmm_generator_initialize_avx512_mask( io_generated_code, temp_reg, i_micro_kernel_config->mask_m_bf16, 16 - i_micro_kernel_config->m_remainder, LIBXSMM_DATATYPE_BF16);
  }
  i_micro_kernel_config->reserved_mask_regs = reserved_mask_regs;
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_amx_setup_masking_infra_lp_cvt( libxsmm_generated_code* io_generated_code, libxsmm_micro_kernel_config*  i_micro_kernel_config, unsigned int i_m_blocking, libxsmm_datatype i_datatype ) {
  unsigned int reserved_mask_regs = i_micro_kernel_config->reserved_mask_regs;
  unsigned int temp_reg = LIBXSMM_X86_GP_REG_R10;
  unsigned int l_chunk_size = (i_datatype == LIBXSMM_DATATYPE_BF8 || i_datatype == LIBXSMM_DATATYPE_HF8) ? 64 : 32;
  i_micro_kernel_config->mask_m_lp_cvt = 0;

  if (i_m_blocking % l_chunk_size > 0) {
    reserved_mask_regs  += 1;
    i_micro_kernel_config->mask_m_lp_cvt  = reserved_mask_regs - 1;
    libxsmm_generator_initialize_avx512_mask( io_generated_code, temp_reg, i_micro_kernel_config->mask_m_lp_cvt, l_chunk_size - (i_m_blocking % l_chunk_size), i_datatype);
  }
  i_micro_kernel_config->reserved_mask_regs = reserved_mask_regs;
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_amx_setup_fusion_infra( libxsmm_generated_code*            io_generated_code,
                                                    const libxsmm_gemm_descriptor*      i_xgemm_desc,
                                                    const libxsmm_gp_reg_mapping*       i_gp_reg_mapping,
                                                    libxsmm_micro_kernel_config*  i_micro_kernel_config ) {
  unsigned int l_is_Ai4_Bi8_gemm = libxsmm_x86_is_Ai4_Bi8_gemm(i_xgemm_desc);
  unsigned int l_is_Ai2_Bi8_gemm = libxsmm_x86_is_Ai2_Bi8_gemm(i_xgemm_desc);
  unsigned int l_is_Amxfp4_Bbf16_gemm = libxsmm_x86_is_Amxfp4_Bbf16_gemm(i_xgemm_desc);
  unsigned int l_is_Abf8_Bbf16_gemm = libxsmm_x86_is_Abf8_Bbf16_gemm(i_xgemm_desc);
  unsigned int l_is_Ahf8_Bbf16_gemm = libxsmm_x86_is_Ahf8_Bbf16_gemm(i_xgemm_desc);
  unsigned int temp_reg = LIBXSMM_X86_GP_REG_R10;
  unsigned int reserved_zmms      = 0;
  unsigned int reserved_mask_regs = 1;
  int has_scf                     = ((LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) &&
                                     (LIBXSMM_DATATYPE_F32 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype ))) ? 1 : 0;
  LIBXSMM_UNUSED(i_gp_reg_mapping);
  LIBXSMM_UNUSED(i_xgemm_desc);

  if (i_micro_kernel_config->vnni_cvt_output_ext_buf == 1) {
    if (i_micro_kernel_config->vnni_format_C == 1) {
      /* For now we support C norm->vnni external only when C is norm */
      fprintf(stderr, "For now we support C norm->vnni to external buffer only when C output is in normal format...\n");
      LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_GENERAL );
      return;
    }
  }

  if (has_scf > 0) {
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_INT8_SCF, temp_reg );
    i_micro_kernel_config->scf_vreg = reserved_zmms;
    if ( (((LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG & i_xgemm_desc->flags) == 0) && ((LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG & i_xgemm_desc->flags) == 0)) ||
        (((LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG & i_xgemm_desc->flags) != 0) && ((LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG & i_xgemm_desc->flags) != 0))     ) {
      libxsmm_x86_instruction_vec_move( io_generated_code,
          i_micro_kernel_config->instruction_set,
          LIBXSMM_X86_INSTR_VBROADCASTSS,
          temp_reg,
          LIBXSMM_X86_GP_REG_UNDEF, 0, 0,
          i_micro_kernel_config->vector_name,
          i_micro_kernel_config->scf_vreg, 0, 1, 0 );
    }
    reserved_zmms++;
    if ((0 == (LIBXSMM_GEMM_FLAG_BETA_0 & i_xgemm_desc->flags)) || (1 == i_micro_kernel_config->fused_colbias)) {
      i_micro_kernel_config->aux_vreg = reserved_zmms;
      reserved_zmms++;
    }
  }

  /* Setup zmms to be reused throughout the kernel */
  if ((i_micro_kernel_config->fused_relu == 1) || (i_micro_kernel_config->fused_relu_nobitmask == 1) || (i_micro_kernel_config->fused_relu_bwd == 1) ) {
    i_micro_kernel_config->zero_reg = reserved_zmms;
    libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                             LIBXSMM_X86_INSTR_VPXORD,
                                             i_micro_kernel_config->vector_name,
                                             i_micro_kernel_config->zero_reg, i_micro_kernel_config->zero_reg, i_micro_kernel_config->zero_reg );
    reserved_zmms++;
  }

  if (l_is_Ai4_Bi8_gemm > 0) {
    if ( (((LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG & i_xgemm_desc->flags) == 0) && ((LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG & i_xgemm_desc->flags) == 0)) ||
        (((LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG & i_xgemm_desc->flags) != 0) && ((LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG & i_xgemm_desc->flags) != 0))     ) {
      unsigned char perm_rpt_zpt[64] = {0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7,
                                        8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15};
      /* Set to 0 lo mask and to 1 hi mask */
      unsigned int mask_lo_i4[16] = { 0x0f0f0f0f, 0x0f0f0f0f, 0x0f0f0f0f, 0x0f0f0f0f, 0x0f0f0f0f, 0x0f0f0f0f, 0x0f0f0f0f, 0x0f0f0f0f,
                                      0x0f0f0f0f, 0x0f0f0f0f, 0x0f0f0f0f, 0x0f0f0f0f, 0x0f0f0f0f, 0x0f0f0f0f, 0x0f0f0f0f, 0x0f0f0f0f};
      unsigned int mask_hi_i4[16] = { 0xf0f0f0f0, 0xf0f0f0f0, 0xf0f0f0f0, 0xf0f0f0f0, 0xf0f0f0f0, 0xf0f0f0f0, 0xf0f0f0f0, 0xf0f0f0f0,
                                      0xf0f0f0f0, 0xf0f0f0f0, 0xf0f0f0f0, 0xf0f0f0f0, 0xf0f0f0f0, 0xf0f0f0f0, 0xf0f0f0f0, 0xf0f0f0f0};
      i_micro_kernel_config->mask_lo_i4 = reserved_zmms;
      libxsmm_x86_instruction_full_vec_load_of_constants ( io_generated_code,
                                                           (const unsigned char *) mask_lo_i4 ,
                                                           "my_i4_lo",
                                                           'z',
                                                           i_micro_kernel_config->mask_lo_i4 );
      reserved_zmms++;
      i_micro_kernel_config->mask_hi_i4 = reserved_zmms;
      libxsmm_x86_instruction_full_vec_load_of_constants ( io_generated_code,
                                                           (const unsigned char *) mask_hi_i4 ,
                                                           "my_i4_hi",
                                                           'z',
                                                           i_micro_kernel_config->mask_hi_i4 );
      reserved_zmms++;
      i_micro_kernel_config->perm_table_zpt_bcast = reserved_zmms;
      libxsmm_x86_instruction_full_vec_load_of_constants ( io_generated_code,  (const unsigned char *) perm_rpt_zpt, "my_vperm_i4", 'z', i_micro_kernel_config->perm_table_zpt_bcast );
      reserved_zmms++;
      /* Up to 4 m tiles in our microkernels  */
      reserved_zmms += 4;
    }
  }


  if ( (libxsmm_x86_is_Anvfp4_Bbf16_gemm( i_xgemm_desc ) > 0) || (libxsmm_x86_is_Amxhf8_Bbf16_gemm( i_xgemm_desc ) > 0) ) {
    if ( (((LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG & i_xgemm_desc->flags) == 0) && ((LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG & i_xgemm_desc->flags) == 0)) ||
        (((LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG & i_xgemm_desc->flags) != 0) && ((LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG & i_xgemm_desc->flags) != 0))     ) {
      /* E2M1 values scaled by 2^8 to undo the 2^-8 of reading the E4M3 block scale as F16 */
      float l_e2m1_x256_lut[16] = { 0.0f, 128.0f, 256.0f, 384.0f, 512.0f, 768.0f, 1024.0f, 1536.0f,
                                    -0.0f, -128.0f, -256.0f, -384.0f, -512.0f, -768.0f, -1024.0f, -1536.0f };
      unsigned short l_e4m3_f16_bit14[32];
      unsigned short l_e4m3_f16_ulp[32];
      unsigned short l_perm_hi16[32];
      float l_e8m0_exp_bias[16];
      unsigned int luti = 0;
      for (luti = 0; luti < 32; luti++) {
        l_e4m3_f16_bit14[luti] = 0x4000;
        l_e4m3_f16_ulp[luti] = 0x0080;
        /* upper 16 bits of F32 as BF16: NVFP4 interleaves even/odd k registers, MXHF8 is already k-paired (lo, hi m-halves) */
        l_perm_hi16[luti] = (unsigned short)( (libxsmm_x86_is_Anvfp4_Bbf16_gemm( i_xgemm_desc ) > 0)
          ? (((luti % 2) * 32) + (luti / 2) * 2 + 1) : (((luti / 16) * 32) + (luti % 16) * 2 + 1) );
      }
      for (luti = 0; luti < 16; luti++) {
        l_e8m0_exp_bias[luti] = 119.0f;
      }
      i_micro_kernel_config->lutl_reg0 = reserved_zmms;
      libxsmm_x86_instruction_full_vec_load_of_constants ( io_generated_code, (const unsigned char *) l_e4m3_f16_bit14, "e4m3_f16_bit14_", i_micro_kernel_config->vector_name, i_micro_kernel_config->lutl_reg0);
      reserved_zmms++;
      i_micro_kernel_config->lutl_reg1 = reserved_zmms;
      libxsmm_x86_instruction_full_vec_load_of_constants ( io_generated_code, (const unsigned char *) l_e4m3_f16_ulp, "e4m3_f16_ulp_", i_micro_kernel_config->vector_name, i_micro_kernel_config->lutl_reg1);
      reserved_zmms++;
      i_micro_kernel_config->luth_reg0 = reserved_zmms;
      if ( libxsmm_x86_is_Anvfp4_Bbf16_gemm( i_xgemm_desc ) > 0 ) {
        libxsmm_x86_instruction_full_vec_load_of_constants ( io_generated_code, (const unsigned char *) l_e2m1_x256_lut, "e2m1_x256_lut_", i_micro_kernel_config->vector_name, i_micro_kernel_config->luth_reg0);
      } else {
        libxsmm_x86_instruction_full_vec_load_of_constants ( io_generated_code, (const unsigned char *) l_e8m0_exp_bias, "e8m0_exp_bias_", i_micro_kernel_config->vector_name, i_micro_kernel_config->luth_reg0);
      }
      reserved_zmms++;
      i_micro_kernel_config->perm_table_vnni_lo = reserved_zmms;
      libxsmm_x86_instruction_full_vec_load_of_constants ( io_generated_code, (const unsigned char *) l_perm_hi16, "perm_hi16_", i_micro_kernel_config->vector_name, i_micro_kernel_config->perm_table_vnni_lo);
      reserved_zmms++;
    }
  }

  if (l_is_Amxfp4_Bbf16_gemm > 0) {
    if ( (((LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG & i_xgemm_desc->flags) == 0) && ((LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG & i_xgemm_desc->flags) == 0)) ||
        (((LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG & i_xgemm_desc->flags) != 0) && ((LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG & i_xgemm_desc->flags) != 0))     ) {
      unsigned int luti = 0;
      unsigned short perm_table_vnni_lo[32] = {0, 32, 1, 33, 2, 34, 3, 35, 4, 36, 5, 37, 6, 38, 7, 39, 8, 40, 9, 41, 10, 42, 11, 43, 12, 44, 13, 45, 14, 46, 15, 47};
      float fp4_e2m1_lut[16] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0};
      unsigned short perm_table_vnni_hi[32];
      unsigned short array_ones[32];
      unsigned short fp4_e2m1_bf16_lut[32];
#ifdef __INTEL_LLVM_COMPILER
#pragma novector
#endif
      for (luti = 0; luti < 32; luti++) {
        libxsmm_float_uint uint_elem;
        float fval = fp4_e2m1_lut[luti%16];
        unsigned short new_bf16_val = 0;
        unsigned short unbiased_exp = 0;
        uint_elem.f = fval;
        uint_elem.u = ((uint_elem.u & 0x7fffffff) >> 23) - 126;
        unbiased_exp = (unsigned short)(uint_elem.u << 7);
        unbiased_exp = (unsigned short)(unbiased_exp & 0x7f80);
        uint_elem.f = fval;
        uint_elem.u = (uint_elem.u >> 16) & 0x0000ffff;
        new_bf16_val = (unsigned short)uint_elem.u;
        new_bf16_val = new_bf16_val & 0x807f;
        new_bf16_val = new_bf16_val | unbiased_exp;
        if ( fval == 0.0f || fval == -0.0f) {
          new_bf16_val = 0x0001;
        }
        fp4_e2m1_bf16_lut[luti] = new_bf16_val;
        perm_table_vnni_hi[luti] = perm_table_vnni_lo[luti] + 16;
        array_ones[luti] = (unsigned short)1;
      }
      /* Prepare LUT table for fast fp4 --> f32 converts */
      i_micro_kernel_config->luth_reg0 = reserved_zmms;
      libxsmm_x86_instruction_full_vec_load_of_constants ( io_generated_code, (const unsigned char *) fp4_e2m1_bf16_lut, "lut_array_", i_micro_kernel_config->vector_name, i_micro_kernel_config->luth_reg0);
      reserved_zmms++;
      i_micro_kernel_config->vec_ones = reserved_zmms;
      libxsmm_x86_instruction_full_vec_load_of_constants ( io_generated_code, (const unsigned char *) array_ones, "array_ones_", i_micro_kernel_config->vector_name, i_micro_kernel_config->vec_ones);
      reserved_zmms++;
      /* Prepare permute table to vnni format the bf16 outputs */
      i_micro_kernel_config->perm_table_vnni_lo = reserved_zmms;
      libxsmm_x86_instruction_full_vec_load_of_constants ( io_generated_code, (const unsigned char *) perm_table_vnni_lo, "vnni_perm_array_lo_", i_micro_kernel_config->vector_name, i_micro_kernel_config->perm_table_vnni_lo);
      reserved_zmms++;
      i_micro_kernel_config->perm_table_vnni_hi = reserved_zmms;
      libxsmm_x86_instruction_full_vec_load_of_constants ( io_generated_code, (const unsigned char *) perm_table_vnni_hi, "vnni_perm_array_hi_", i_micro_kernel_config->vector_name, i_micro_kernel_config->perm_table_vnni_hi);
      reserved_zmms++;
      i_micro_kernel_config->zero_reg = reserved_zmms;
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPXORD, i_micro_kernel_config->vector_name, i_micro_kernel_config->zero_reg, i_micro_kernel_config->zero_reg, i_micro_kernel_config->zero_reg );
      reserved_zmms++;
    }
  }

  if (l_is_Ai2_Bi8_gemm > 0) {
    /* Prepare LUTs */
    char perm_bits_01[64];
    char perm_bits_23[32];
    char mask_bits[64];
    unsigned int __i;

    i_micro_kernel_config->lutl_reg0 = reserved_zmms;
    reserved_zmms++;

    i_micro_kernel_config->mask_hi_i4 = reserved_zmms;
    reserved_zmms++;

    for (__i = 0; __i < 32; __i++) {
      if ((__i & 0x3) == 0) {
        perm_bits_01[__i] = 0;
      }
      if ((__i & 0x3) == 1) {
        perm_bits_01[__i] = 1;
      }
      if ((__i & 0x3) == 2) {
        perm_bits_01[__i] = -1;
      }
      if ((__i & 0x3) == 3) {
        perm_bits_01[__i] = 0;
      }
      if ((__i & 0xc) == 0) {
        perm_bits_23[__i] = 0;
      }
      if ((__i & 0xc) == 4) {
        perm_bits_23[__i] = 1;
      }
      if ((__i & 0xc) == 8) {
        perm_bits_23[__i] = -1;
      }
      if ((__i & 0xc) == 12) {
        perm_bits_23[__i] = 0;
      }
      perm_bits_01[__i+32] = perm_bits_23[__i];
      mask_bits[__i] = 15;
      mask_bits[__i+32] = 15;
    }

    libxsmm_x86_instruction_full_vec_load_of_constants ( io_generated_code,
                                                         (const unsigned char *) perm_bits_01 ,
                                                         "my_perm_01",
                                                         'z',
                                                         i_micro_kernel_config->lutl_reg0 );


    libxsmm_x86_instruction_full_vec_load_of_constants ( io_generated_code,
                                                         (const unsigned char *) mask_bits ,
                                                         "my_mask_bits",
                                                         'z',
                                                         i_micro_kernel_config->mask_hi_i4 );
  }

  if (l_is_Abf8_Bbf16_gemm > 0 || l_is_Ahf8_Bbf16_gemm > 0) {
    /* Prepare LUT tables for fast bf8 --> bf16 conerts */
    i_micro_kernel_config->luth_reg0 = reserved_zmms;
    reserved_zmms++;
    i_micro_kernel_config->luth_reg1 = reserved_zmms;
    reserved_zmms++;
    i_micro_kernel_config->lutl_reg0 = reserved_zmms;
    reserved_zmms++;
    i_micro_kernel_config->lutl_reg1 = reserved_zmms;
    reserved_zmms++;
    i_micro_kernel_config->sign_reg = reserved_zmms;
    reserved_zmms++;
    i_micro_kernel_config->blend_reg = reserved_zmms;
    reserved_zmms++;
    i_micro_kernel_config->tmp_reg0 = reserved_zmms;
    reserved_zmms++;
    i_micro_kernel_config->tmp_reg1 = reserved_zmms;
    reserved_zmms++;
    if (l_is_Abf8_Bbf16_gemm > 0) {
      libxsmm_generator_cvt_bf8_to_bf16_lut_prep_regs_avx512( io_generated_code, i_micro_kernel_config->vector_name,
          i_micro_kernel_config->luth_reg0,
          i_micro_kernel_config->luth_reg1,
          i_micro_kernel_config->lutl_reg0,
          i_micro_kernel_config->lutl_reg1,
          i_micro_kernel_config->sign_reg,
          i_micro_kernel_config->blend_reg );
    } else if (l_is_Ahf8_Bbf16_gemm > 0) {
      libxsmm_generator_cvt_hf8_to_bf16_lut_prep_regs_avx512( io_generated_code, i_micro_kernel_config->vector_name,
          i_micro_kernel_config->luth_reg0,
          i_micro_kernel_config->luth_reg1,
          i_micro_kernel_config->lutl_reg0,
          i_micro_kernel_config->lutl_reg1,
          i_micro_kernel_config->sign_reg,
          i_micro_kernel_config->blend_reg );
    } else {
      /* Do nothing  */
    }
  }

  if (i_micro_kernel_config->fp8_via_bf16_sw_pipeline > 0) {
    unsigned int l_lut_idx = 0;
    /* LUTs for A (and for B if B carries the other FP8 flavor), each 6 consecutive zmms; none for the F16 zero-extension */
    for (l_lut_idx = 0; (l_lut_idx < 2) && (i_micro_kernel_config->fp8_via_f16 == 0); l_lut_idx++) {
      const unsigned int l_dtype = (l_lut_idx == 0) ? i_micro_kernel_config->fp8_via_bf16_a_dtype : i_micro_kernel_config->fp8_via_bf16_b_dtype;
      const unsigned int l_lut_reg = reserved_zmms;
      if ((l_lut_idx == 1) && (i_micro_kernel_config->fp8_via_bf16_b_dtype == i_micro_kernel_config->fp8_via_bf16_a_dtype)) {
        break;
      }
      if (l_dtype == LIBXSMM_DATATYPE_HF8) {
        libxsmm_generator_cvt_hf8_to_bf16_lut_prep_regs_avx512( io_generated_code, i_micro_kernel_config->vector_name,
            l_lut_reg, l_lut_reg + 1, l_lut_reg + 2, l_lut_reg + 3, l_lut_reg + 4, l_lut_reg + 5 );
      } else {
        libxsmm_generator_cvt_bf8_to_bf16_lut_prep_regs_avx512( io_generated_code, i_micro_kernel_config->vector_name,
            l_lut_reg, l_lut_reg + 1, l_lut_reg + 2, l_lut_reg + 3, l_lut_reg + 4, l_lut_reg + 5 );
      }
      if (l_lut_idx == 0) {
        i_micro_kernel_config->luth_reg0 = l_lut_reg;
        i_micro_kernel_config->luth_reg1 = l_lut_reg + 1;
        i_micro_kernel_config->lutl_reg0 = l_lut_reg + 2;
        i_micro_kernel_config->lutl_reg1 = l_lut_reg + 3;
        i_micro_kernel_config->sign_reg  = l_lut_reg + 4;
        i_micro_kernel_config->blend_reg = l_lut_reg + 5;
      } else {
        i_micro_kernel_config->fp8_via_bf16_b_lut_reg = l_lut_reg;
      }
      reserved_zmms += 6;
    }
    {
      /* byte-blend tables for the final VPERMT2B of the LUT convert: idx 2w/2w+1 = low/high byte of input byte src(w) */
      unsigned char l_blend_a_lo[64], l_blend_a_hi[64], l_blend_b_lo[64], l_blend_b_hi[64];
      unsigned int __w;
      for (__w = 0; __w < 32; __w++) {
        /* VNNI4 A: rows 2j/2j+1 take k-pairs (k0,k1)/(k2,k3) of each column; flat A: interleave row k (bytes 0-31) and k+1 (bytes 32-63) */
        const unsigned int l_src_a_lo = (i_micro_kernel_config->fp8_via_bf16_a_vnni4 > 0) ? (4 * (__w / 2) + (__w % 2))     : (32 * (__w % 2) + (__w / 2));
        const unsigned int l_src_a_hi = (i_micro_kernel_config->fp8_via_bf16_a_vnni4 > 0) ? (4 * (__w / 2) + 2 + (__w % 2)) : (32 * (__w % 2) + 16 + (__w / 2));
        if (i_micro_kernel_config->fp8_via_f16 > 0) {
          /* low byte from the zero table (idx 0), high byte = input byte src(w) */
          l_blend_a_lo[2*__w] = 0;  l_blend_a_lo[2*__w+1] = (unsigned char)(64 + l_src_a_lo);
          l_blend_a_hi[2*__w] = 0;  l_blend_a_hi[2*__w+1] = (unsigned char)(64 + l_src_a_hi);
          l_blend_b_lo[2*__w] = 0;  l_blend_b_lo[2*__w+1] = (unsigned char)(64 + __w);
          l_blend_b_hi[2*__w] = 0;  l_blend_b_hi[2*__w+1] = (unsigned char)(96 + __w);
        } else {
          l_blend_a_lo[2*__w] = (unsigned char)l_src_a_lo;  l_blend_a_lo[2*__w+1] = (unsigned char)(64 + l_src_a_lo);
          l_blend_a_hi[2*__w] = (unsigned char)l_src_a_hi;  l_blend_a_hi[2*__w+1] = (unsigned char)(64 + l_src_a_hi);
          l_blend_b_lo[2*__w] = (unsigned char)__w;         l_blend_b_lo[2*__w+1] = (unsigned char)(64 + __w);
          l_blend_b_hi[2*__w] = (unsigned char)(32 + __w);  l_blend_b_hi[2*__w+1] = (unsigned char)(96 + __w);
        }
      }
      i_micro_kernel_config->perm_table_vnni_lo = reserved_zmms;
      libxsmm_x86_instruction_full_vec_load_of_constants ( io_generated_code, l_blend_a_lo, "blend_fp8_a_lo_", i_micro_kernel_config->vector_name, i_micro_kernel_config->perm_table_vnni_lo);
      reserved_zmms++;
      i_micro_kernel_config->perm_table_vnni_hi = reserved_zmms;
      libxsmm_x86_instruction_full_vec_load_of_constants ( io_generated_code, l_blend_a_hi, "blend_fp8_a_hi_", i_micro_kernel_config->vector_name, i_micro_kernel_config->perm_table_vnni_hi);
      reserved_zmms++;
      /* with LUTs, the LUT prep already loaded the identity blend (B words 0-31) into blend_reg */
      if (i_micro_kernel_config->fp8_via_f16 > 0) {
        i_micro_kernel_config->blend_reg = reserved_zmms;
        libxsmm_x86_instruction_full_vec_load_of_constants ( io_generated_code, l_blend_b_lo, "blend_fp8_b_lo_", i_micro_kernel_config->vector_name, i_micro_kernel_config->blend_reg);
        reserved_zmms++;
      }
      i_micro_kernel_config->fp8_via_bf16_b_blend_hi_reg = reserved_zmms;
      libxsmm_x86_instruction_full_vec_load_of_constants ( io_generated_code, l_blend_b_hi, "blend_fp8_b_hi_", i_micro_kernel_config->vector_name, i_micro_kernel_config->fp8_via_bf16_b_blend_hi_reg);
      reserved_zmms++;
    }
  }

  if ((i_micro_kernel_config->avnni_gemm_sw_pipeline > 0) && (i_micro_kernel_config->fp8_via_bf16_sw_pipeline == 0)) {
    if ((libxsmm_x86_is_fp8_gemm( i_xgemm_desc ) != 0)) {
      unsigned int __i =0;
      char perm_table_vnni_lo_8bit[64];
      char perm_table_vnni_hi_8bit[64];
      char perm_table_vnni_lo_8bit_fullblend[64];
      char perm_table_vnni_hi_8bit_fullblend[64];
      short perm_table_vnni_zip[32];
      short perm_table_vnni_zip2[32];
      for (__i = 0; __i < 64; __i += 2) {
        perm_table_vnni_lo_8bit[__i] = __i/2;
        perm_table_vnni_lo_8bit[__i+1] = __i/2 + 64;
        perm_table_vnni_hi_8bit[__i+1] = (__i/2 + 16);
        perm_table_vnni_hi_8bit[__i] = (__i/2 + 16) + 64;
        perm_table_vnni_lo_8bit_fullblend[__i] = __i/2;
        perm_table_vnni_lo_8bit_fullblend[__i+1] = __i/2 + 64;
        perm_table_vnni_hi_8bit_fullblend[__i] = (__i/2 + 32) + 64;
        perm_table_vnni_hi_8bit_fullblend[__i+1] = (__i/2 + 32);
      }
      for (__i = 0; __i < 32; __i+=2) {
        perm_table_vnni_zip[__i] = __i/2 + 0;
        perm_table_vnni_zip[__i+1] = __i/2 + 32;
        perm_table_vnni_zip2[__i] = __i/2 + 16 + 32;
        perm_table_vnni_zip2[__i+1] = __i/2 + 16;
      }
      i_micro_kernel_config->perm_table_vnni_lo = reserved_zmms;
      libxsmm_x86_instruction_full_vec_load_of_constants ( io_generated_code, (const unsigned char *) perm_table_vnni_lo_8bit, "perm_table_vnni_lo_", i_micro_kernel_config->vector_name, i_micro_kernel_config->perm_table_vnni_lo);
      reserved_zmms++;
      i_micro_kernel_config->perm_table_vnni_hi = reserved_zmms;
      libxsmm_x86_instruction_full_vec_load_of_constants ( io_generated_code, (const unsigned char *) perm_table_vnni_hi_8bit, "perm_table_vnni_hi_", i_micro_kernel_config->vector_name, i_micro_kernel_config->perm_table_vnni_hi);
      reserved_zmms++;
      i_micro_kernel_config->perm_table_vnni_lo_fullblend = reserved_zmms;
      libxsmm_x86_instruction_full_vec_load_of_constants ( io_generated_code, (const unsigned char *) perm_table_vnni_lo_8bit_fullblend, "perm_table_vnni_lo_fullblend_", i_micro_kernel_config->vector_name, i_micro_kernel_config->perm_table_vnni_lo_fullblend);
      reserved_zmms++;
      i_micro_kernel_config->perm_table_vnni_hi_fullblend = reserved_zmms;
      libxsmm_x86_instruction_full_vec_load_of_constants ( io_generated_code, (const unsigned char *) perm_table_vnni_hi_8bit_fullblend, "perm_table_vnni_hi_fullblend_", i_micro_kernel_config->vector_name, i_micro_kernel_config->perm_table_vnni_hi_fullblend);
      reserved_zmms++;
      i_micro_kernel_config->vnni_perm_reg2 = reserved_zmms;
      libxsmm_x86_instruction_full_vec_load_of_constants ( io_generated_code, (const unsigned char *) perm_table_vnni_zip, "vnni_perm_array2_", i_micro_kernel_config->vector_name, i_micro_kernel_config->vnni_perm_reg2);
      reserved_zmms++;
      i_micro_kernel_config->vnni_perm_reg3 = reserved_zmms;
      libxsmm_x86_instruction_full_vec_load_of_constants ( io_generated_code, (const unsigned char *) perm_table_vnni_zip2, "vnni_perm_array3_", i_micro_kernel_config->vector_name, i_micro_kernel_config->vnni_perm_reg3);
      reserved_zmms++;
      i_micro_kernel_config->tmp_reg0 = reserved_zmms;
      reserved_zmms++;
    } else {
      short perm_table_vnni_lo[32] = {32, 0, 33, 1, 34, 2, 35, 3, 36, 4, 37, 5, 38, 6, 39, 7, 40, 8, 41, 9, 42, 10, 43, 11, 44, 12, 45, 13, 46, 14, 47, 15};
      short perm_table_vnni_hi[32] = {48, 16, 49, 17, 50, 18, 51, 19, 52, 20, 53, 21, 54, 22, 55, 23, 56, 24, 57, 25, 58, 26, 59, 27, 60, 28, 61, 29, 62, 30, 63, 31};
      i_micro_kernel_config->perm_table_vnni_lo = reserved_zmms;
      libxsmm_x86_instruction_full_vec_load_of_constants ( io_generated_code, (const unsigned char *) perm_table_vnni_lo, "perm_table_vnni_lo_", i_micro_kernel_config->vector_name, i_micro_kernel_config->perm_table_vnni_lo);
      reserved_zmms++;
      i_micro_kernel_config->perm_table_vnni_hi = reserved_zmms;
      libxsmm_x86_instruction_full_vec_load_of_constants ( io_generated_code, (const unsigned char *) perm_table_vnni_hi, "perm_table_vnni_hi_", i_micro_kernel_config->vector_name, i_micro_kernel_config->perm_table_vnni_hi);
      reserved_zmms++;
      i_micro_kernel_config->tmp_reg0 = reserved_zmms;
      reserved_zmms++;
      if (i_micro_kernel_config->fp32_via_bf16_sw_pipeline > 0) {
        i_micro_kernel_config->fp32_cvt_tmp_reg = reserved_zmms;
        reserved_zmms++;
      }
    }
  }

  if (i_micro_kernel_config->vnni_format_C == 1) {
    if (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype ) || LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype )) {
      short vnni_perm_array[32] = {0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23, 8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31};
      short vnni_perm_array_f16[32] = { 32, 0, 33, 1, 34, 2, 35, 3, 36, 4, 37, 5, 38, 6, 39, 7, 40, 8, 41, 9, 42, 10, 43, 11, 44, 12, 45, 13, 46, 14, 47, 15};
      short *vnni_array_use = ((LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype ))) ? vnni_perm_array : vnni_perm_array_f16;
      i_micro_kernel_config->vnni_perm_reg = reserved_zmms;
      libxsmm_x86_instruction_full_vec_load_of_constants ( io_generated_code, (const unsigned char *) vnni_array_use, "vnni_perm_array_", i_micro_kernel_config->vector_name, i_micro_kernel_config->vnni_perm_reg);
      reserved_zmms++;
    } else {
      char vnni_perm_array_1[64] = { 64, 0, 65, 1, 66, 2, 67, 3, 68, 4, 69, 5, 70, 6, 71, 7, 72, 8, 73, 9, 74, 10, 75, 11, 76, 12, 77, 13, 78, 14, 79, 15,
                                     0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

      short vnni_perm_array_2[32] = { 0, 32, 1, 33, 2, 34, 3, 35, 4, 36, 5, 37, 6, 38, 7, 39, 8, 40, 9, 41, 10, 42, 11, 43, 12, 44, 13, 45, 14, 46, 15, 47};
      i_micro_kernel_config->vnni_perm_reg = reserved_zmms;
      libxsmm_x86_instruction_full_vec_load_of_constants ( io_generated_code, (const unsigned char *) vnni_perm_array_1, "vnni_perm_array_", i_micro_kernel_config->vector_name, i_micro_kernel_config->vnni_perm_reg);
      reserved_zmms++;
      i_micro_kernel_config->vnni_perm_reg2 = reserved_zmms;
      libxsmm_x86_instruction_full_vec_load_of_constants ( io_generated_code, (const unsigned char *) vnni_perm_array_2, "vnni_perm_array2_", i_micro_kernel_config->vector_name, i_micro_kernel_config->vnni_perm_reg2);
      reserved_zmms++;
    }
  }

  if (i_micro_kernel_config->vnni_cvt_output_ext_buf == 1) {
    short perm_table_vnni_lo[32] = { 0, 32, 1, 33, 2, 34, 3, 35, 4, 36, 5, 37, 6, 38, 7, 39, 8, 40, 9, 41, 10, 42, 11, 43, 12, 44, 13, 45, 14, 46, 15, 47};
    short perm_table_vnni_hi[32] = {16, 48, 17, 49, 18, 50, 19, 51, 20, 52, 21, 53, 22, 54, 23, 55, 24, 56, 25, 57, 26, 58, 27, 59, 28, 60, 29, 61, 30, 62, 31, 63};

    i_micro_kernel_config->perm_table_vnni_lo = reserved_zmms;
    libxsmm_x86_instruction_full_vec_load_of_constants ( io_generated_code, (const unsigned char *) perm_table_vnni_lo, "perm_table_vnni_lo_", i_micro_kernel_config->vector_name, i_micro_kernel_config->perm_table_vnni_lo);
    reserved_zmms++;
    i_micro_kernel_config->perm_table_vnni_hi = reserved_zmms;
    libxsmm_x86_instruction_full_vec_load_of_constants ( io_generated_code, (const unsigned char *) perm_table_vnni_hi, "perm_table_vnni_hi_", i_micro_kernel_config->vector_name, i_micro_kernel_config->perm_table_vnni_hi);
    reserved_zmms++;
  }

  if (i_micro_kernel_config->norm_to_normT_B_ext_buf == 1) {
    reserved_mask_regs  += 2;
    i_micro_kernel_config->norm_to_normT_mask_reg_0  = reserved_mask_regs - 1;
    i_micro_kernel_config->norm_to_normT_mask_reg_1  = reserved_mask_regs - 2;
  }

  if (i_micro_kernel_config->fused_sigmoid == 1) {
    reserved_zmms       += 15;
    reserved_mask_regs  += 2;
    libxsmm_generator_gemm_prepare_coeffs_sigmoid_ps_rational_78_sse_avx_avx512( io_generated_code, i_micro_kernel_config, reserved_zmms, reserved_mask_regs, temp_reg );
  }

  i_micro_kernel_config->reserved_zmms      = reserved_zmms;
  i_micro_kernel_config->reserved_mask_regs = reserved_mask_regs;
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_init_micro_kernel_config_tileblocking(libxsmm_gemm_descriptor*      i_xgemm_desc,
    libxsmm_micro_kernel_config*  i_micro_kernel_config,
    libxsmm_blocking_info_t*      m_blocking_info,
    libxsmm_blocking_info_t*      n_blocking_info,
    libxsmm_tile_config*          tile_config ) {
  unsigned int im = 0, in = 0, m_blocking = 0, n_blocking = 0, k_blocking = 0, ii = 0, m_tiles = 0, n_tiles = 0, l_k_pack_factor = 2;
  unsigned int has_fused_relu_bitmask = ((i_xgemm_desc->eltw_cp_flags & LIBXSMM_MELTW_FLAG_UNARY_BITMASK_2BYTEMULT) > 0) ? 1 : 0;
  unsigned int l_enforce_Mx1_amx_tile_blocking = i_micro_kernel_config->enforce_Mx1_amx_tile_blocking;
  unsigned int l_is_Abf8_Bbf16_gemm = libxsmm_x86_is_Abf8_Bbf16_gemm(i_xgemm_desc);
  unsigned int l_is_Abf8_Bf16_gemm = libxsmm_x86_is_Abf8_Bf16_gemm(i_xgemm_desc);
  unsigned int l_is_Ahf8_Bbf16_gemm = libxsmm_x86_is_Ahf8_Bbf16_gemm(i_xgemm_desc);
  unsigned int l_is_Amxfp4_Bbf16_gemm = libxsmm_x86_is_Ablkscl_Bbf16_gemm(i_xgemm_desc);
  unsigned int l_is_Abyte_Bi8_gemm = libxsmm_x86_is_Abyte_Bi8_gemm(i_xgemm_desc);
  /* Mixed A/B FP8 (native DMR TDPBHF8PS/TDPHBF8PS): AB_COMMON_PREC is UNSUPPORTED, so derive the
   * VNNI/pack factor and K-blocking from the (identically-sized) A flavor to match pure FP8. */
  unsigned int l_is_mixed_fp8 = libxsmm_x86_is_mixed_fp8_gemm(i_xgemm_desc);
  unsigned int l_vnni_factor = (l_is_Abyte_Bi8_gemm > 0) ? libxsmm_cpuid_dot_pack_factor( LIBXSMM_DATATYPE_I8 ) : libxsmm_cpuid_dot_pack_factor( (libxsmm_datatype)((l_is_mixed_fp8 > 0) ? LIBXSMM_GEMM_GETENUM_A_PREC_RAW( i_xgemm_desc->datatype) : LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype)) );
  i_micro_kernel_config->config_trans_a_tile = 0;

  tile_config->palette_id = 1;

  /* Find K blocking */
  l_k_pack_factor = (l_is_Abf8_Bbf16_gemm > 0 || l_is_Abf8_Bf16_gemm > 0 || l_is_Ahf8_Bbf16_gemm > 0 || l_is_Amxfp4_Bbf16_gemm > 0) ? 2 : ((l_is_Abyte_Bi8_gemm > 0) ? libxsmm_cpuid_dot_pack_factor( LIBXSMM_DATATYPE_I8 ) : libxsmm_cpuid_dot_pack_factor( (libxsmm_datatype)((l_is_mixed_fp8 > 0) ? LIBXSMM_GEMM_GETENUM_A_PREC_RAW( i_xgemm_desc->datatype) : LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype)) ));
  if (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) || LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) || l_is_Abf8_Bbf16_gemm > 0 || l_is_Abf8_Bf16_gemm > 0 || l_is_Ahf8_Bbf16_gemm > 0 || l_is_Amxfp4_Bbf16_gemm > 0) {
    k_blocking = 32;
  } else if (LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) || LIBXSMM_DATATYPE_HF8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) || LIBXSMM_DATATYPE_BF8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) || l_is_Abyte_Bi8_gemm > 0 || l_is_mixed_fp8 > 0 ) {
    k_blocking = 64;
  } else {
    /* should not happen */
    k_blocking = 1; /* surpress div by zero in following while loop */
  }
  while (i_xgemm_desc->k % k_blocking != 0) {
    k_blocking -= l_k_pack_factor;
  }

  if (l_enforce_Mx1_amx_tile_blocking > 0) {
    i_micro_kernel_config->m_remainder  = 0;
    m_blocking = 64;
    while (i_xgemm_desc->m % m_blocking != 0) {
      m_blocking--;
    }
    if ((i_xgemm_desc->m > 64) && (has_fused_relu_bitmask > 0) && (m_blocking % 16 != 0)) {
      m_blocking = 64;
      while ((i_xgemm_desc->m % m_blocking != 0) || (m_blocking % 16 != 0)) {
        m_blocking--;
      }
    }
    if (m_blocking <= 16) {
      m_blocking_info[0].blocking = m_blocking;
      m_blocking_info[0].block_size = i_xgemm_desc->m;
      m_blocking_info[0].tiles = 1;
      m_blocking_info[0].sizes[0] = m_blocking;
      i_micro_kernel_config->m_remainder  = m_blocking_info[0].sizes[0] % 16;
    } else if (m_blocking <= 32) {
      m_blocking_info[0].blocking = m_blocking;
      m_blocking_info[0].block_size = i_xgemm_desc->m;
      m_blocking_info[0].tiles = 2;
      m_blocking_info[0].sizes[0] = 16;
      m_blocking_info[0].sizes[1] = m_blocking - m_blocking_info[0].sizes[0];
      i_micro_kernel_config->m_remainder  = m_blocking_info[0].sizes[1] % 16;
    } else if (m_blocking <= 48) {
      m_blocking_info[0].blocking = m_blocking;
      m_blocking_info[0].block_size = i_xgemm_desc->m;
      m_blocking_info[0].tiles = 3;
      m_blocking_info[0].sizes[0] = 16;
      m_blocking_info[0].sizes[1] = 16;
      m_blocking_info[0].sizes[2] = m_blocking - 2 * 16;
      i_micro_kernel_config->m_remainder  = m_blocking_info[0].sizes[2] % 16;
    } else {
      m_blocking_info[0].blocking = m_blocking;
      m_blocking_info[0].block_size = i_xgemm_desc->m;
      m_blocking_info[0].tiles = 4;
      m_blocking_info[0].sizes[0] = 16;
      m_blocking_info[0].sizes[1] = 16;
      m_blocking_info[0].sizes[2] = 16;
      m_blocking_info[0].sizes[3] = m_blocking - 3 * 16;
      i_micro_kernel_config->m_remainder  = m_blocking_info[0].sizes[3] % 16;
    }

    /* If A^T and the A tiles are not square, then fallback to 1xN tile blocking*/
    if ( ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) > 0) && (libxsmm_target_archid >= LIBXSMM_X86_AVX512_DMR) ) {
      i_micro_kernel_config->m_remainder  = 0;
      m_blocking = 16;
      while (i_xgemm_desc->m % m_blocking != 0) {
        m_blocking--;
      }
      m_blocking_info[0].blocking = m_blocking;
      m_blocking_info[0].block_size = i_xgemm_desc->m;
      m_blocking_info[0].tiles = 1;
      m_blocking_info[0].sizes[0] = m_blocking;
      i_micro_kernel_config->m_remainder  = m_blocking_info[0].sizes[0] % 16;
      i_micro_kernel_config->config_trans_a_tile = 5;
    }

    n_blocking = 16;
    if (i_micro_kernel_config->vnni_format_C == 0 && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) == 0)) {
      while (i_xgemm_desc->n % n_blocking != 0) {
        n_blocking--;
      }
    } else {
      if (i_micro_kernel_config->vnni_format_C > 0) {
        while ((i_xgemm_desc->n % n_blocking != 0) || (n_blocking % l_vnni_factor != 0)) {
          n_blocking--;
        }
      } else {
        while ((i_xgemm_desc->n % n_blocking != 0) || (n_blocking % 2 != 0)) {
          n_blocking--;
        }
      }
    }
    n_blocking_info[0].blocking = n_blocking;
    n_blocking_info[0].block_size = i_xgemm_desc->n;
    n_blocking_info[0].tiles = 1;
    n_blocking_info[0].sizes[0] = n_blocking;
  } else {
    i_micro_kernel_config->m_remainder  = 0;
    m_blocking = 32;
    while (i_xgemm_desc->m % m_blocking != 0) {
      m_blocking--;
    }
    if ((i_xgemm_desc->m > 32) && (has_fused_relu_bitmask > 0) && (m_blocking % 16 != 0)) {
      m_blocking = 32;
      while ((i_xgemm_desc->m % m_blocking != 0) || (m_blocking % 16 != 0)) {
        m_blocking--;
      }
    }

    if (m_blocking <= 16) {
      m_blocking_info[0].blocking = m_blocking;
      m_blocking_info[0].block_size = i_xgemm_desc->m;
      m_blocking_info[0].tiles = 1;
      m_blocking_info[0].sizes[0] = m_blocking;
      i_micro_kernel_config->m_remainder  = m_blocking_info[0].sizes[0] % 16;
    } else {
      m_blocking_info[0].blocking = m_blocking;
      m_blocking_info[0].block_size = i_xgemm_desc->m;
      m_blocking_info[0].tiles = 2;
      m_blocking_info[0].sizes[0] = 16 /*(m_blocking+1)/2*/;
      m_blocking_info[0].sizes[1] = m_blocking - m_blocking_info[0].sizes[0];
      i_micro_kernel_config->m_remainder  = m_blocking_info[0].sizes[1] % 16;
    }

    /* If A^T and the A tiles are not square, then fallback to 1xN tile blocking*/
    if ( ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) > 0) && (libxsmm_target_archid >= LIBXSMM_X86_AVX512_DMR) ) {
      if ((i_xgemm_desc->m % 32 == 0) && ((k_blocking == 32 && (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) || LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) )) ||
                                          (k_blocking == 64 && (LIBXSMM_DATATYPE_BF8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) )))) {
        /* All good */
        /* In this case we can allow 2x2 tileblocking */
      } else {
        i_micro_kernel_config->m_remainder  = 0;
        m_blocking = 16;
        while (i_xgemm_desc->m % m_blocking != 0) {
          m_blocking--;
        }
        m_blocking_info[0].blocking = m_blocking;
        m_blocking_info[0].block_size = i_xgemm_desc->m;
        m_blocking_info[0].tiles = 1;
        m_blocking_info[0].sizes[0] = m_blocking;
        i_micro_kernel_config->m_remainder  = m_blocking_info[0].sizes[0] % 16;
        i_micro_kernel_config->config_trans_a_tile = 5;
      }
    }

    n_blocking = 32;
    if (i_micro_kernel_config->vnni_format_C == 0 && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) == 0)) {
      while (i_xgemm_desc->n % n_blocking != 0) {
        n_blocking--;
      }
    } else {
      if (i_micro_kernel_config->vnni_format_C > 0) {
        while ((i_xgemm_desc->n % n_blocking != 0) || (n_blocking % l_vnni_factor != 0)) {
          n_blocking--;
        }
      } else {
        while ((i_xgemm_desc->n % n_blocking != 0) || (n_blocking % 2 != 0)) {
          n_blocking--;
        }
      }
    }
    if (n_blocking <= 16) {
      n_blocking_info[0].blocking = n_blocking;
      n_blocking_info[0].block_size = i_xgemm_desc->n;
      n_blocking_info[0].tiles = 1;
      n_blocking_info[0].sizes[0] = n_blocking;
    } else {
      n_blocking_info[0].blocking = n_blocking;
      n_blocking_info[0].block_size = i_xgemm_desc->n;
      n_blocking_info[0].tiles = 2;
      if (i_micro_kernel_config->vnni_format_C == 0 && !(((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0) && (libxsmm_target_archid >= LIBXSMM_X86_AVX512_DMR))) {
        n_blocking_info[0].sizes[0] = (n_blocking+1)/2;
        n_blocking_info[0].sizes[1] = n_blocking - n_blocking_info[0].sizes[0];
      } else {
        n_blocking_info[0].sizes[0] = 16;
        n_blocking_info[0].sizes[1] = n_blocking - 16;
      }
    }

#if 0
    if (i_xgemm_desc->n == 64 && i_xgemm_desc->m == 16) {
     m_blocking = 16;
      while (i_xgemm_desc->m % m_blocking != 0) {
        m_blocking--;
      }
      m_blocking_info[0].blocking = m_blocking;
      m_blocking_info[0].block_size = i_xgemm_desc->m;
      m_blocking_info[0].tiles = 1;
      m_blocking_info[0].sizes[0] = m_blocking;
      i_micro_kernel_config->m_remainder  = m_blocking_info[0].sizes[0] % 16;
      if (i_xgemm_desc->n == 64) {
        n_blocking_info[0].blocking = 64;
        n_blocking_info[0].block_size = 64;
        n_blocking_info[0].tiles = 4;
        /* I.e. N = 64 = 4 * 16 */
        n_blocking_info[0].sizes[0] = 16;
        n_blocking_info[0].sizes[1] = 16;
        n_blocking_info[0].sizes[2] = 16;
        n_blocking_info[0].sizes[3] = 16;
      }
    }
#endif

#if 0
    /* Special case when N = 49 or N = 61 -- we do 1x4 blocking */
    if ((i_xgemm_desc->n == 49 || i_xgemm_desc->n == 61 || (i_xgemm_desc->n == 64 && i_xgemm_desc->m == 16)) && (has_fused_relu_bitmask == 0)) {
      m_blocking = 16;
      while (i_xgemm_desc->m % m_blocking != 0) {
        m_blocking--;
      }
      m_blocking_info[0].blocking = m_blocking;
      m_blocking_info[0].block_size = i_xgemm_desc->m;
      m_blocking_info[0].tiles = 1;
      m_blocking_info[0].sizes[0] = m_blocking;
      i_micro_kernel_config->m_remainder  = m_blocking_info[0].sizes[0] % 16;
      if (i_xgemm_desc->n == 49) {
        n_blocking_info[0].blocking = 49;
        n_blocking_info[0].block_size = 49;
        n_blocking_info[0].tiles = 4;
        /* I.e. N = 49 = 3 * 13 + 10 */
        n_blocking_info[0].sizes[0] = 13;
        n_blocking_info[0].sizes[1] = 13;
        n_blocking_info[0].sizes[2] = 13;
        n_blocking_info[0].sizes[3] = 10;
      }
      if (i_xgemm_desc->n == 61) {
        n_blocking_info[0].blocking = 61;
        n_blocking_info[0].block_size = 61;
        n_blocking_info[0].tiles = 4;
        /* I.e. N = 61 = 3 * 16 + 13 */
        n_blocking_info[0].sizes[0] = 16;
        n_blocking_info[0].sizes[1] = 16;
        n_blocking_info[0].sizes[2] = 16;
        n_blocking_info[0].sizes[3] = 13;
      }
      if (i_xgemm_desc->n == 64) {
        n_blocking_info[0].blocking = 64;
        n_blocking_info[0].block_size = 64;
        n_blocking_info[0].tiles = 4;
        /* I.e. N = 64 = 4 * 16 */
        n_blocking_info[0].sizes[0] = 16;
        n_blocking_info[0].sizes[1] = 16;
        n_blocking_info[0].sizes[2] = 16;
        n_blocking_info[0].sizes[3] = 16;
      }

    }
#endif
  }

  /* First init all tiles with default value 16 */
  for (im = 0; im < 8; im++) {
    libxsmm_setup_tile(im, 16, 16, tile_config);
  }

  /* First configure the accumulator tiles 0-4 */
  m_tiles = m_blocking_info[0].tiles;
  n_tiles = n_blocking_info[0].tiles;
  ii = 0;
  for (im = 0; im < m_tiles; im++) {
    for (in = 0; in < n_tiles; in++) {
      libxsmm_setup_tile(ii, m_blocking_info[0].sizes[im], n_blocking_info[0].sizes[in], tile_config);
      ii++;
      if ((n_tiles == 1) && (l_enforce_Mx1_amx_tile_blocking == 0)) {
        ii++;
      }
    }
  }
  /* Configure tiles for A */
  libxsmm_setup_tile(4, m_blocking_info[0].sizes[0], k_blocking/l_k_pack_factor, tile_config);
  if (m_tiles == 2 || m_tiles == 3 || m_tiles == 4) {
    libxsmm_setup_tile(5, m_blocking_info[0].sizes[m_tiles-1], k_blocking/l_k_pack_factor, tile_config);
  }
  if (m_tiles == 1 && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0)) {
    libxsmm_setup_tile(5, 0, 0, tile_config);
  }
  if (m_tiles == 1 && i_micro_kernel_config->config_trans_a_tile > 0) {
    libxsmm_setup_tile(i_micro_kernel_config->config_trans_a_tile, k_blocking/l_k_pack_factor, m_blocking_info[0].sizes[m_tiles-1], tile_config);
  }

  /* Configure tiles for B */
  if (((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0) && (libxsmm_target_archid >= LIBXSMM_X86_AVX512_DMR)) {
    libxsmm_setup_tile(6, n_blocking_info[0].sizes[0], k_blocking/l_k_pack_factor, tile_config);
    if (n_tiles == 2) {
      libxsmm_setup_tile(7, n_blocking_info[0].sizes[1], k_blocking/l_k_pack_factor, tile_config);
    } else {
      libxsmm_setup_tile(7, 0, 0, tile_config);
    }
  } else {
    libxsmm_setup_tile(6, k_blocking/l_k_pack_factor, n_blocking_info[0].sizes[0], tile_config);
    if (n_tiles == 2) {
      libxsmm_setup_tile(7, k_blocking/l_k_pack_factor, n_blocking_info[0].sizes[1], tile_config);
    }
    if (n_tiles == 4) {
      libxsmm_setup_tile(7, k_blocking/l_k_pack_factor, n_blocking_info[0].sizes[3], tile_config);
    }
  }
  i_micro_kernel_config->tile_config = *tile_config;
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_amx_adjust_m_advancement( libxsmm_generated_code* io_generated_code,
    libxsmm_loop_label_tracker*         io_loop_label_tracker,
    const libxsmm_gemm_descriptor*      i_xgemm_desc,
    const libxsmm_gp_reg_mapping*       i_gp_reg_mapping,
    const libxsmm_micro_kernel_config*  i_micro_kernel_config,
    libxsmm_blasint                     i_m_adjustment ) {
  int a_vnni_adjustment = ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) > 0) ? 1 : 2;
  /* Adjust C pointer */
  unsigned int l_is_Ai4_Bi8_gemm = libxsmm_x86_is_Ai4_Bi8_gemm(i_xgemm_desc);
  unsigned int l_is_Ai2_Bi8_gemm = libxsmm_x86_is_Ai2_Bi8_gemm(i_xgemm_desc);
  unsigned int l_is_Amxfp4_Bbf16_gemm = libxsmm_x86_is_Ablkscl_Bbf16_gemm(i_xgemm_desc);
  unsigned int l_is_Abf8_Bbf16_gemm = libxsmm_x86_is_Abf8_Bbf16_gemm(i_xgemm_desc);
  unsigned int l_is_Abf8_Bf16_gemm = libxsmm_x86_is_Abf8_Bf16_gemm(i_xgemm_desc);
  unsigned int l_is_Ahf8_Bbf16_gemm = libxsmm_x86_is_Ahf8_Bbf16_gemm(i_xgemm_desc);
  unsigned int l_a_packed_bytes = (l_is_Abf8_Bbf16_gemm > 0 || l_is_Abf8_Bf16_gemm > 0 || l_is_Ahf8_Bbf16_gemm > 0 || libxsmm_x86_is_Amxhf8_Bbf16_gemm(i_xgemm_desc) > 0) ? 2 : ((l_is_Amxfp4_Bbf16_gemm > 0 || l_is_Ai2_Bi8_gemm > 0) ? 1 : 4);

  if (i_micro_kernel_config->avnni_gemm_sw_pipeline > 0) {
    l_a_packed_bytes = i_micro_kernel_config->datatype_size_in;
  }
  if (i_micro_kernel_config->atrans_gemm_sw_pipeline > 0) {
    l_a_packed_bytes = i_micro_kernel_config->datatype_size_in;
    a_vnni_adjustment = 1;
  }
  /* F32->BF16 SW pipeline: original A pointer is F32. */
  if (i_micro_kernel_config->fp32_via_bf16_sw_pipeline > 0) {
    l_a_packed_bytes = 4;
    a_vnni_adjustment = 1;
  }
  if (i_micro_kernel_config->fp8_via_bf16_sw_pipeline > 0) {
    l_a_packed_bytes = (i_micro_kernel_config->fp8_via_bf16_a_vnni4 > 0) ? 4 : 1;
    a_vnni_adjustment = 1;
  }

  if ( LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype ) || LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype )) {
    if (i_micro_kernel_config->vnni_format_C == 0) {
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction,
        i_gp_reg_mapping->gp_reg_c, (long long)i_m_adjustment*2);
    } else {
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction,
        i_gp_reg_mapping->gp_reg_c, (long long)i_m_adjustment*2*2 );
    }
  } else if ( LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype ) || LIBXSMM_DATATYPE_HF8 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype ) || LIBXSMM_DATATYPE_BF8 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype )  ) {
    unsigned int vnni_c_adjustment = (i_micro_kernel_config->vnni_format_C > 0) ? 4 : 1;
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction,
        i_gp_reg_mapping->gp_reg_c, (long long)i_m_adjustment * vnni_c_adjustment);
  } else {
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction,
        i_gp_reg_mapping->gp_reg_c, (long long)i_m_adjustment*4);
  }

  /* Also adjust eltwise pointers */
  if (l_is_Ai4_Bi8_gemm > 0 && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_USE_COL_VEC_ZPT) > 0)) {
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ZPT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, (long long)i_m_adjustment * i_micro_kernel_config->datatype_size_in );
    libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ZPT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
  }

  if ((i_micro_kernel_config->fused_relu == 1) || (i_micro_kernel_config->vnni_cvt_output_ext_buf == 1) || (i_micro_kernel_config->fused_relu_bwd == 1) || (i_micro_kernel_config->fused_colbias == 1) || (i_micro_kernel_config->overwrite_C == 0)) {
    libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
  }

  if ((i_micro_kernel_config->fused_relu == 1) && (i_micro_kernel_config->overwrite_C == 1) ) {
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_OUTPUT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, LIBXSMM_UPDIV((long long)i_m_adjustment,8) );
    libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_OUTPUT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
  }

  if (i_micro_kernel_config->vnni_cvt_output_ext_buf == 1) {
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_OUTPUT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, (long long)i_m_adjustment*2*2 );
    libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_OUTPUT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
  }

  if (i_micro_kernel_config->fused_relu_bwd == 1) {
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_RELU_BITMASK_PTR, i_gp_reg_mapping->gp_reg_help_0 );
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, LIBXSMM_UPDIV((long long)i_m_adjustment,8) );
    libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_RELU_BITMASK_PTR, i_gp_reg_mapping->gp_reg_help_0 );
  }

  if (i_micro_kernel_config->overwrite_C == 0) {
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_OUTPUT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, (long long)i_m_adjustment*2 );
    libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_OUTPUT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
  }

  if (i_micro_kernel_config->fused_colbias == 1) {
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BIAS_PTR, i_gp_reg_mapping->gp_reg_help_0 );
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, (long long)i_m_adjustment * LIBXSMM_TYPESIZE(i_micro_kernel_config->colbias_dtype) );
    libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BIAS_PTR, i_gp_reg_mapping->gp_reg_help_0 );
  }

  if ((i_micro_kernel_config->fused_relu == 1) || (i_micro_kernel_config->vnni_cvt_output_ext_buf == 1) || (i_micro_kernel_config->fused_relu_bwd == 1) || (i_micro_kernel_config->fused_colbias == 1) || (i_micro_kernel_config->overwrite_C == 0)) {
    libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
  }

  /* Adjust A pointers */
  if (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS) {
    libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
    libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_reduce_loop );
    libxsmm_generator_gemm_header_reduceloop_amx( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config );
    libxsmm_x86_instruction_alu_mem( io_generated_code,
        i_micro_kernel_config->alu_mov_instruction,
        i_gp_reg_mapping->gp_reg_a_ptrs,
        i_gp_reg_mapping->gp_reg_reduce_loop, 8,
        0,
        i_gp_reg_mapping->gp_reg_a,
        0 );
    if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) > 0 || i_micro_kernel_config->atrans_gemm_sw_pipeline > 0) {
      if ( libxsmm_is_runtime_set_lda_gemm( i_xgemm_desc ) != 0 ) {
        libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );

        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config,
                                                 LIBXSMM_GEMM_STACK_VAR_LDA_VAL, i_gp_reg_mapping->gp_reg_help_0 );

        libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_help_0,
                                         ((long long)(i_m_adjustment)*(l_a_packed_bytes/a_vnni_adjustment)) );

        libxsmm_x86_instruction_alu_reg( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, i_gp_reg_mapping->gp_reg_help_0,
                                         i_gp_reg_mapping->gp_reg_a );

        libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
      } else {
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_a,
            ((i_micro_kernel_config->fp32_via_bf16_sw_pipeline > 0) ? ((long long)i_m_adjustment * i_micro_kernel_config->fp32_via_bf16_original_lda * 4u) : ((long long)i_m_adjustment*i_xgemm_desc->lda*l_a_packed_bytes/a_vnni_adjustment)) );
      }
    } else {
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_a,
          ((long long)i_m_adjustment * l_a_packed_bytes/a_vnni_adjustment) );
    }
    libxsmm_x86_instruction_alu_mem( io_generated_code,
        i_micro_kernel_config->alu_mov_instruction,
        i_gp_reg_mapping->gp_reg_a_ptrs,
        i_gp_reg_mapping->gp_reg_reduce_loop, 8,
        0,
        i_gp_reg_mapping->gp_reg_a,
        1 );
    libxsmm_generator_gemm_footer_reduceloop_amx( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc);
    libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_reduce_loop );
    libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
    if (l_is_Amxfp4_Bbf16_gemm > 0) {
      libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_1 );
      libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
      libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_reduce_loop );
      libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_MXSCALE_PTR, i_gp_reg_mapping->gp_reg_help_1 );
      libxsmm_generator_gemm_header_reduceloop_amx( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config );
      libxsmm_x86_instruction_alu_mem( io_generated_code,
          i_micro_kernel_config->alu_mov_instruction,
          i_gp_reg_mapping->gp_reg_help_1,
          i_gp_reg_mapping->gp_reg_reduce_loop, 8,
          0,
          i_gp_reg_mapping->gp_reg_help_0,
          0 );
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_m_adjustment) );
      libxsmm_x86_instruction_alu_mem( io_generated_code,
          i_micro_kernel_config->alu_mov_instruction,
          i_gp_reg_mapping->gp_reg_help_1,
          i_gp_reg_mapping->gp_reg_reduce_loop, 8,
          0,
          i_gp_reg_mapping->gp_reg_help_0,
          1 );
      libxsmm_generator_gemm_footer_reduceloop_amx( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc);
      libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_reduce_loop );
      libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
      libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_1 );
    }
    if (l_is_Ai4_Bi8_gemm > 0 && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_USE_MxK_ZPT) > 0)) {
      libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_1 );
      libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
      libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_reduce_loop );
      libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ZPT_PTR, i_gp_reg_mapping->gp_reg_help_1 );
      libxsmm_generator_gemm_header_reduceloop_amx( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config );
      libxsmm_x86_instruction_alu_mem( io_generated_code,
          i_micro_kernel_config->alu_mov_instruction,
          i_gp_reg_mapping->gp_reg_help_1,
          i_gp_reg_mapping->gp_reg_reduce_loop, 8,
          0,
          i_gp_reg_mapping->gp_reg_help_0,
          0 );
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_m_adjustment) );
      libxsmm_x86_instruction_alu_mem( io_generated_code,
          i_micro_kernel_config->alu_mov_instruction,
          i_gp_reg_mapping->gp_reg_help_1,
          i_gp_reg_mapping->gp_reg_reduce_loop, 8,
          0,
          i_gp_reg_mapping->gp_reg_help_0,
          1 );
      libxsmm_generator_gemm_footer_reduceloop_amx( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc);
      libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_reduce_loop );
      libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
      libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_1 );
    }
  } else if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_OFFSET) || (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE)) {
    /* advance A pointer */
    if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) > 0 || i_micro_kernel_config->atrans_gemm_sw_pipeline > 0) {
      if ( libxsmm_is_runtime_set_lda_gemm( i_xgemm_desc ) != 0 ) {
        libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );

        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config,
                                                 LIBXSMM_GEMM_STACK_VAR_LDA_VAL, i_gp_reg_mapping->gp_reg_help_0 );

        libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_help_0,
                                         ((long long)(i_m_adjustment)* l_a_packed_bytes/a_vnni_adjustment)/i_micro_kernel_config->sparsity_factor_A  );

        libxsmm_x86_instruction_alu_reg( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, i_gp_reg_mapping->gp_reg_help_0,
                                         i_gp_reg_mapping->gp_reg_a_base );

        libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
      } else {
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_a_base,
            ((i_micro_kernel_config->fp32_via_bf16_sw_pipeline > 0) ? ((long long)i_m_adjustment * i_micro_kernel_config->fp32_via_bf16_original_lda * 4u) : (((long long)i_m_adjustment*i_xgemm_desc->lda* l_a_packed_bytes/a_vnni_adjustment)/i_micro_kernel_config->sparsity_factor_A)) );
      }
    } else {
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_a_base,
          ((long long)i_m_adjustment * l_a_packed_bytes/a_vnni_adjustment)/i_micro_kernel_config->sparsity_factor_A );
      if (l_is_Amxfp4_Bbf16_gemm > 0) {
        libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_MXSCALE_PTR, i_gp_reg_mapping->gp_reg_help_0 );
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_m_adjustment));
        libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_MXSCALE_PTR, i_gp_reg_mapping->gp_reg_help_0 );
        libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
      }
    }
    if (l_is_Ai4_Bi8_gemm > 0 && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_USE_MxK_ZPT) > 0)) {
      libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
      libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ZPT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_m_adjustment));
      libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ZPT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
      libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
    }
    if (i_micro_kernel_config->decompress_A == 1) {
      libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
      libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BITMAP_PTR, i_gp_reg_mapping->gp_reg_help_0 );
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_m_adjustment * 4)/16 );
      libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BITMAP_PTR, i_gp_reg_mapping->gp_reg_help_0 );
      libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_DECOMPRESS_BUF, i_gp_reg_mapping->gp_reg_help_0 );
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_m_adjustment * 4) );
      libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_DECOMPRESS_BUF, i_gp_reg_mapping->gp_reg_help_0 );
      libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
    }
  } else {
    /* advance A pointer */
    if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) > 0 || i_micro_kernel_config->atrans_gemm_sw_pipeline > 0) {
      if ( libxsmm_is_runtime_set_lda_gemm( i_xgemm_desc ) != 0 ) {
        libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );

        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config,
                                                 LIBXSMM_GEMM_STACK_VAR_LDA_VAL, i_gp_reg_mapping->gp_reg_help_0 );

        libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_help_0,
                                         ((long long)(i_m_adjustment)* l_a_packed_bytes/a_vnni_adjustment)/i_micro_kernel_config->sparsity_factor_A  );

        libxsmm_x86_instruction_alu_reg( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, i_gp_reg_mapping->gp_reg_help_0,
                                         i_gp_reg_mapping->gp_reg_a );

        libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
      } else {
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_a,
            ((i_micro_kernel_config->fp32_via_bf16_sw_pipeline > 0) ? ((long long)i_m_adjustment * i_micro_kernel_config->fp32_via_bf16_original_lda * 4u) : (((long long)i_m_adjustment*i_xgemm_desc->lda* l_a_packed_bytes/a_vnni_adjustment)/i_micro_kernel_config->sparsity_factor_A)) );
      }
    } else {
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_a,
          ((long long)i_m_adjustment * l_a_packed_bytes/a_vnni_adjustment)/i_micro_kernel_config->sparsity_factor_A );
      if (l_is_Amxfp4_Bbf16_gemm > 0) {
        libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_MXSCALE_PTR, i_gp_reg_mapping->gp_reg_help_0 );
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_m_adjustment));
        libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_MXSCALE_PTR, i_gp_reg_mapping->gp_reg_help_0 );
        libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
      }
    }
    if (i_micro_kernel_config->decompress_A == 1) {
      libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
      libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BITMAP_PTR, i_gp_reg_mapping->gp_reg_help_0 );
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_m_adjustment * 4)/16 );
      libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BITMAP_PTR, i_gp_reg_mapping->gp_reg_help_0 );
      libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_DECOMPRESS_BUF, i_gp_reg_mapping->gp_reg_help_0 );
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_m_adjustment * 4) );
      libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_DECOMPRESS_BUF, i_gp_reg_mapping->gp_reg_help_0 );
      libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
    }
  }
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_amx_adjust_n_advancement( libxsmm_generated_code* io_generated_code,
    libxsmm_loop_label_tracker*         io_loop_label_tracker,
    const libxsmm_gemm_descriptor*      i_xgemm_desc,
    const libxsmm_gp_reg_mapping*       i_gp_reg_mapping,
    const libxsmm_micro_kernel_config*  i_micro_kernel_config,
    libxsmm_blasint                     i_n_adjustment ) {
  /* Adjust C pointer */
  int l_c_dtype_size = 1;
  if ( LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype ) || LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype )) {
    l_c_dtype_size = 2;
  } else if ( LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype ) || LIBXSMM_DATATYPE_HF8 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype ) || LIBXSMM_DATATYPE_BF8 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype )) {
    l_c_dtype_size = 1;
  } else {
    l_c_dtype_size = 4;
  }
  if ( libxsmm_is_runtime_set_ldc_gemm( i_xgemm_desc ) != 0 ) {
    libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_LDC_VAL, i_gp_reg_mapping->gp_reg_help_0 );
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_n_adjustment*l_c_dtype_size) );
    libxsmm_x86_instruction_alu_reg( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, i_gp_reg_mapping->gp_reg_help_0, i_gp_reg_mapping->gp_reg_c );
    libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
  } else {
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_c,
      (long long)i_n_adjustment*i_xgemm_desc->ldc*l_c_dtype_size );
  }

  /* Also adjust eltwise pointers */
  if ((i_micro_kernel_config->fused_relu == 1) || (i_micro_kernel_config->vnni_cvt_output_ext_buf == 1) || (i_micro_kernel_config->fused_relu_bwd == 1) || (i_micro_kernel_config->overwrite_C == 0)) {
    libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
  }

  if ((i_micro_kernel_config->fused_relu == 1) && (i_micro_kernel_config->overwrite_C == 1) ) {
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_OUTPUT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_n_adjustment*i_xgemm_desc->ldcp)/8 );
    libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_OUTPUT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
  }

  if (i_micro_kernel_config->vnni_cvt_output_ext_buf == 1) {
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_OUTPUT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_n_adjustment*i_xgemm_desc->ldc*2) );
    libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_OUTPUT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
  }

  if (i_micro_kernel_config->fused_relu_bwd == 1) {
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_RELU_BITMASK_PTR, i_gp_reg_mapping->gp_reg_help_0 );
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_n_adjustment*i_xgemm_desc->ldcp)/8 );
    libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_RELU_BITMASK_PTR, i_gp_reg_mapping->gp_reg_help_0 );
  }

  /* In this case also advance the output ptr */
  if (i_micro_kernel_config->overwrite_C == 0) {
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_OUTPUT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_n_adjustment*i_xgemm_desc->ldc*2) );
    libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_OUTPUT_PTR, i_gp_reg_mapping->gp_reg_help_0 );
  }

  if ((i_micro_kernel_config->fused_relu == 1) || (i_micro_kernel_config->vnni_cvt_output_ext_buf == 1) || (i_micro_kernel_config->fused_relu_bwd == 1) || (i_micro_kernel_config->overwrite_C == 0)) {
    libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
  }

  /* Adjust B pointers */
  if (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS) {
    /* handle trans B */
    int l_b_offset = 0;
    int l_b_src_bytes = (i_micro_kernel_config->fp32_to_bf16_b_sw_pipeline > 0) ? 4 : ((i_micro_kernel_config->fp8_via_bf16_sw_pipeline > 0) ? 1 : i_micro_kernel_config->datatype_size_in2);
    if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 || (i_micro_kernel_config->btrans_gemm_sw_pipeline > 0)) {
      l_b_offset = i_n_adjustment * l_b_src_bytes ;
    } else {
      l_b_offset = i_n_adjustment * i_xgemm_desc->ldb * l_b_src_bytes;
    }
    libxsmm_generator_gemm_header_reduceloop_amx( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config );

    libxsmm_x86_instruction_alu_mem( io_generated_code,
        i_micro_kernel_config->alu_mov_instruction,
        i_gp_reg_mapping->gp_reg_b_ptrs,
        i_gp_reg_mapping->gp_reg_reduce_loop, 8,
        0,
        i_gp_reg_mapping->gp_reg_b,
        0 );

    if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 || (i_micro_kernel_config->btrans_gemm_sw_pipeline > 0)) {
      l_b_offset = i_n_adjustment * l_b_src_bytes;
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction,
          i_gp_reg_mapping->gp_reg_b, l_b_offset );
    } else {
      if ( libxsmm_is_runtime_set_ldb_gemm( i_xgemm_desc ) != 0 ) {
        libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_2 );

        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config,
                                                 LIBXSMM_GEMM_STACK_VAR_LDB_VAL, i_gp_reg_mapping->gp_reg_help_2 );

        libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_help_2,
                                         (long long)i_n_adjustment * l_b_src_bytes);

        libxsmm_x86_instruction_alu_reg( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, i_gp_reg_mapping->gp_reg_help_2,
                                         i_gp_reg_mapping->gp_reg_b );

        libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_2 );
      } else {
        l_b_offset = i_n_adjustment * i_xgemm_desc->ldb * l_b_src_bytes;
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction,
            i_gp_reg_mapping->gp_reg_b, l_b_offset );
      }
    }

    libxsmm_x86_instruction_alu_mem( io_generated_code,
        i_micro_kernel_config->alu_mov_instruction,
        i_gp_reg_mapping->gp_reg_b_ptrs,
        i_gp_reg_mapping->gp_reg_reduce_loop, 8,
        0,
        i_gp_reg_mapping->gp_reg_b,
        1 );
    libxsmm_generator_gemm_footer_reduceloop_amx( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc);
  } else if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_OFFSET) || (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE)) {
    /* handle trans B */
    int l_b_offset = 0;
    int l_b_src_bytes = (i_micro_kernel_config->fp32_to_bf16_b_sw_pipeline > 0) ? 4 : ((i_micro_kernel_config->fp8_via_bf16_sw_pipeline > 0) ? 1 : i_micro_kernel_config->datatype_size_in2);

    if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 || (i_micro_kernel_config->btrans_gemm_sw_pipeline > 0)) {
      l_b_offset = i_n_adjustment * l_b_src_bytes;
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction,
          i_gp_reg_mapping->gp_reg_b_base, l_b_offset );
    } else {
      if ( libxsmm_is_runtime_set_ldb_gemm( i_xgemm_desc ) != 0 ) {
        libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_2 );

        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config,
                                                 LIBXSMM_GEMM_STACK_VAR_LDB_VAL, i_gp_reg_mapping->gp_reg_help_2 );

        libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_help_2,
                                         (long long)i_n_adjustment * l_b_src_bytes);

        libxsmm_x86_instruction_alu_reg( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, i_gp_reg_mapping->gp_reg_help_2,
                                         i_gp_reg_mapping->gp_reg_b_base );

        libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_2 );
      } else {
        l_b_offset = i_n_adjustment * i_xgemm_desc->ldb * l_b_src_bytes;
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction,
            i_gp_reg_mapping->gp_reg_b_base, l_b_offset );
      }
    }

    if (i_micro_kernel_config->norm_to_normT_B_ext_buf == 1) {
      libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
      libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_TRANS_EXT_BUF_B, i_gp_reg_mapping->gp_reg_help_0 );
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, (long long)i_n_adjustment * 2 );
      libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_TRANS_EXT_BUF_B, i_gp_reg_mapping->gp_reg_help_0 );
      libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
    }
  } else {
    /* handle trans B */
    int l_b_offset = 0;
    /* F32->BF16 SW pipeline: original B is F32 (4 bytes), not BF16. */
    int l_b_src_bytes = (i_micro_kernel_config->fp32_to_bf16_b_sw_pipeline > 0) ? 4 : ((i_micro_kernel_config->fp8_via_bf16_sw_pipeline > 0) ? 1 : i_micro_kernel_config->datatype_size_in2);

    if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 || (i_micro_kernel_config->btrans_gemm_sw_pipeline > 0)) {
      l_b_offset = i_n_adjustment * l_b_src_bytes;
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction,
          i_gp_reg_mapping->gp_reg_b, l_b_offset );
    } else {
      if ( libxsmm_is_runtime_set_ldb_gemm( i_xgemm_desc ) != 0 ) {
        libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_2 );

        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config,
                                                 LIBXSMM_GEMM_STACK_VAR_LDB_VAL, i_gp_reg_mapping->gp_reg_help_2 );

        libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_help_2,
                                         (long long)i_n_adjustment * l_b_src_bytes);

        libxsmm_x86_instruction_alu_reg( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, i_gp_reg_mapping->gp_reg_help_2,
                                         i_gp_reg_mapping->gp_reg_b );

        libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_2 );
      } else {
        l_b_offset = i_n_adjustment * i_xgemm_desc->ldb * l_b_src_bytes;
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction,
            i_gp_reg_mapping->gp_reg_b, l_b_offset );
      }
    }

    if (i_micro_kernel_config->norm_to_normT_B_ext_buf == 1) {
      libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
      libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_TRANS_EXT_BUF_B, i_gp_reg_mapping->gp_reg_help_0 );
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, (long long)i_n_adjustment * 2);
      libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_TRANS_EXT_BUF_B, i_gp_reg_mapping->gp_reg_help_0 );
      libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
    }
  }
}


LIBXSMM_API_INLINE
void internal_generator_gemm_amx_kernel_wrapper( libxsmm_generated_code* io_generated_code, const libxsmm_gemm_descriptor* i_xgemm_desc_const ) {
  libxsmm_loop_label_tracker l_loop_label_tracker;
  libxsmm_gp_reg_mapping l_gp_reg_mapping;
  unsigned int l_is_Amxfp4_Bbf16_gemm = libxsmm_x86_is_Ablkscl_Bbf16_gemm(i_xgemm_desc_const);

  /* define gp register mapping */
  libxsmm_reset_x86_gp_reg_mapping( &l_gp_reg_mapping );
#if defined(_WIN32) || defined(__CYGWIN__)
  l_gp_reg_mapping.gp_reg_param_struct = LIBXSMM_X86_GP_REG_RCX;
#else /* match calling convention on Linux */
  l_gp_reg_mapping.gp_reg_param_struct = LIBXSMM_X86_GP_REG_RDI;
#endif
  l_gp_reg_mapping.gp_reg_a = l_gp_reg_mapping.gp_reg_param_struct;
  l_gp_reg_mapping.gp_reg_b = LIBXSMM_X86_GP_REG_RSI;
  l_gp_reg_mapping.gp_reg_c = LIBXSMM_X86_GP_REG_RDX;
  l_gp_reg_mapping.gp_reg_a_prefetch = LIBXSMM_X86_GP_REG_RCX;
  l_gp_reg_mapping.gp_reg_b_prefetch = LIBXSMM_X86_GP_REG_R8;
  if ( (LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc_const->datatype )) && (LIBXSMM_DATATYPE_F32 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc_const->datatype )) ) {
    l_gp_reg_mapping.gp_reg_scf = LIBXSMM_X86_GP_REG_RCX;
    l_gp_reg_mapping.gp_reg_a_prefetch = LIBXSMM_X86_GP_REG_R8;
    l_gp_reg_mapping.gp_reg_b_prefetch = LIBXSMM_X86_GP_REG_R9;
  } else {
    if (l_is_Amxfp4_Bbf16_gemm > 0) {
      l_gp_reg_mapping.gp_reg_scf = LIBXSMM_X86_GP_REG_RCX;
    } else {
      l_gp_reg_mapping.gp_reg_scf = LIBXSMM_X86_GP_REG_UNDEF;
    }
  }
  /* If we are generating the batchreduce kernel, then we rename the registers */
  if (i_xgemm_desc_const->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS) {
    l_gp_reg_mapping.gp_reg_a = LIBXSMM_X86_GP_REG_RAX;
    l_gp_reg_mapping.gp_reg_a_ptrs = LIBXSMM_X86_GP_REG_RDI;
    l_gp_reg_mapping.gp_reg_b = LIBXSMM_X86_GP_REG_RBX;
    l_gp_reg_mapping.gp_reg_b_ptrs = LIBXSMM_X86_GP_REG_RSI;
    l_gp_reg_mapping.gp_reg_c = LIBXSMM_X86_GP_REG_RDX;
    l_gp_reg_mapping.gp_reg_reduce_count = LIBXSMM_X86_GP_REG_RCX;
    if ( (LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc_const->datatype )) && (LIBXSMM_DATATYPE_F32 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc_const->datatype )) ) {
      l_gp_reg_mapping.gp_reg_scf = LIBXSMM_X86_GP_REG_R8;
      l_gp_reg_mapping.gp_reg_a_prefetch = LIBXSMM_X86_GP_REG_R9;
      l_gp_reg_mapping.gp_reg_b_prefetch = LIBXSMM_X86_GP_REG_UNDEF;
    } else {
      if (l_is_Amxfp4_Bbf16_gemm > 0) {
        l_gp_reg_mapping.gp_reg_scf = LIBXSMM_X86_GP_REG_R14;
      } else {
        l_gp_reg_mapping.gp_reg_scf = LIBXSMM_X86_GP_REG_UNDEF;
      }
      l_gp_reg_mapping.gp_reg_a_prefetch = LIBXSMM_X86_GP_REG_R8;
      l_gp_reg_mapping.gp_reg_b_prefetch = LIBXSMM_X86_GP_REG_R9;
    }
    l_gp_reg_mapping.gp_reg_reduce_loop = LIBXSMM_X86_GP_REG_R10;
    /* setting base register for strd br fall back in case of stack copy */
    l_gp_reg_mapping.gp_reg_a_base = LIBXSMM_X86_GP_REG_RDI;
    l_gp_reg_mapping.gp_reg_b_base = LIBXSMM_X86_GP_REG_RSI;
  } else if (i_xgemm_desc_const->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_OFFSET) {
    l_gp_reg_mapping.gp_reg_a_base = LIBXSMM_X86_GP_REG_RDI;
    l_gp_reg_mapping.gp_reg_a_offset = LIBXSMM_X86_GP_REG_R8;
    l_gp_reg_mapping.gp_reg_a = LIBXSMM_X86_GP_REG_RAX;
    l_gp_reg_mapping.gp_reg_b_base = LIBXSMM_X86_GP_REG_RSI;
    l_gp_reg_mapping.gp_reg_b_offset = LIBXSMM_X86_GP_REG_R9;
    if ( (LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc_const->datatype )) && (LIBXSMM_DATATYPE_F32 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc_const->datatype )) ) {
      l_gp_reg_mapping.gp_reg_scf = LIBXSMM_X86_GP_REG_RAX;
    } else {
      if (l_is_Amxfp4_Bbf16_gemm > 0) {
        l_gp_reg_mapping.gp_reg_scf = LIBXSMM_X86_GP_REG_R14;
      } else {
        l_gp_reg_mapping.gp_reg_scf = LIBXSMM_X86_GP_REG_UNDEF;
      }
    }
    l_gp_reg_mapping.gp_reg_b = LIBXSMM_X86_GP_REG_RBX;
    l_gp_reg_mapping.gp_reg_c = LIBXSMM_X86_GP_REG_RDX;
    l_gp_reg_mapping.gp_reg_reduce_count = LIBXSMM_X86_GP_REG_RCX;
    l_gp_reg_mapping.gp_reg_reduce_loop = LIBXSMM_X86_GP_REG_R10;
  } else if (i_xgemm_desc_const->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) {
    l_gp_reg_mapping.gp_reg_a_base = LIBXSMM_X86_GP_REG_RDI;
    l_gp_reg_mapping.gp_reg_a = LIBXSMM_X86_GP_REG_R8;
    l_gp_reg_mapping.gp_reg_b_base = LIBXSMM_X86_GP_REG_RSI;
    l_gp_reg_mapping.gp_reg_b = LIBXSMM_X86_GP_REG_RBX;
    l_gp_reg_mapping.gp_reg_c = LIBXSMM_X86_GP_REG_RDX;
    l_gp_reg_mapping.gp_reg_reduce_count = LIBXSMM_X86_GP_REG_RCX;
    if ( (LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc_const->datatype )) && (LIBXSMM_DATATYPE_F32 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc_const->datatype )) ) {
      l_gp_reg_mapping.gp_reg_scf = LIBXSMM_X86_GP_REG_R8;
    } else {
      if (l_is_Amxfp4_Bbf16_gemm > 0) {
        l_gp_reg_mapping.gp_reg_scf = LIBXSMM_X86_GP_REG_R14;
      } else {
        l_gp_reg_mapping.gp_reg_scf = LIBXSMM_X86_GP_REG_UNDEF;
      }
    }
    l_gp_reg_mapping.gp_reg_reduce_loop = LIBXSMM_X86_GP_REG_R10;
  }
  l_gp_reg_mapping.gp_reg_decompressed_a = LIBXSMM_X86_GP_REG_RCX;
  l_gp_reg_mapping.gp_reg_bitmap_a = LIBXSMM_X86_GP_REG_RBX;
  l_gp_reg_mapping.gp_reg_mloop = LIBXSMM_X86_GP_REG_R12;
  l_gp_reg_mapping.gp_reg_nloop = LIBXSMM_X86_GP_REG_R13;
  l_gp_reg_mapping.gp_reg_help_0 = LIBXSMM_X86_GP_REG_R12;
  l_gp_reg_mapping.gp_reg_help_1 = LIBXSMM_X86_GP_REG_R13;
  l_gp_reg_mapping.gp_reg_kloop = LIBXSMM_X86_GP_REG_R14;
  l_gp_reg_mapping.gp_reg_lda = LIBXSMM_X86_GP_REG_R11;
  l_gp_reg_mapping.gp_reg_ldb = LIBXSMM_X86_GP_REG_R15;
  l_gp_reg_mapping.gp_reg_ldc = LIBXSMM_X86_GP_REG_R14;

  /* define loop_label_tracker */
  libxsmm_reset_loop_label_tracker( &l_loop_label_tracker );

  /* open asm */
  libxsmm_x86_instruction_open_stream_alt( io_generated_code, 0, 0 );

  /* saving current tileconfig to the stack */
  if ( (((LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG & i_xgemm_desc_const->flags) == 0) && ((LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG & i_xgemm_desc_const->flags) == 0)) ) {
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_SUBQ, LIBXSMM_X86_GP_REG_RSP, 64 );
    libxsmm_x86_instruction_tile_control( io_generated_code, 1000, io_generated_code->arch, LIBXSMM_X86_INSTR_STTILECFG, LIBXSMM_X86_GP_REG_RSP, 0, NULL );
  } else if ( (((LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG & i_xgemm_desc_const->flags) != 0) && ((LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG & i_xgemm_desc_const->flags) == 0)) ) {
    libxsmm_jump_label_tracker* l_jump_label_tracker = (libxsmm_jump_label_tracker*)malloc(sizeof(libxsmm_jump_label_tracker));
    libxsmm_reset_jump_label_tracker(l_jump_label_tracker);
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_CMPQ, l_gp_reg_mapping.gp_reg_param_struct, 0 );
    libxsmm_x86_instruction_jump_to_label( io_generated_code, LIBXSMM_X86_INSTR_JE, 0, l_jump_label_tracker );
    libxsmm_x86_instruction_tile_control( io_generated_code, 1000, io_generated_code->arch, LIBXSMM_X86_INSTR_STTILECFG, l_gp_reg_mapping.gp_reg_param_struct, 0, NULL );
    libxsmm_x86_instruction_register_jump_label( io_generated_code, 0, l_jump_label_tracker );
    free(l_jump_label_tracker);
  }

  if ( (((LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG & i_xgemm_desc_const->flags) == 0) && ((LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG & i_xgemm_desc_const->flags) != 0)) ) {
    libxsmm_jump_label_tracker* l_jump_label_tracker = (libxsmm_jump_label_tracker*)malloc(sizeof(libxsmm_jump_label_tracker));
    libxsmm_reset_jump_label_tracker(l_jump_label_tracker);
    libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_CMPQ, l_gp_reg_mapping.gp_reg_param_struct, 0 );
    libxsmm_x86_instruction_jump_to_label( io_generated_code, LIBXSMM_X86_INSTR_JE, 0, l_jump_label_tracker );
    libxsmm_x86_instruction_tile_control( io_generated_code, 1001, io_generated_code->arch, LIBXSMM_X86_INSTR_LDTILECFG, l_gp_reg_mapping.gp_reg_param_struct, 0, NULL );
    libxsmm_x86_instruction_jump_to_label( io_generated_code, LIBXSMM_X86_INSTR_JMP, 1, l_jump_label_tracker );
    libxsmm_x86_instruction_register_jump_label( io_generated_code, 0, l_jump_label_tracker );
    libxsmm_x86_instruction_tile_control( io_generated_code, 1002, io_generated_code->arch, LIBXSMM_X86_INSTR_TILERELEASE, LIBXSMM_X86_GP_REG_UNDEF, 0, NULL );
    libxsmm_x86_instruction_register_jump_label( io_generated_code, 1, l_jump_label_tracker );
    free(l_jump_label_tracker);
  } else {
    /* call Intel AMX kernel */
    libxsmm_generator_gemm_amx_kernel( io_generated_code, &l_loop_label_tracker, &l_gp_reg_mapping, i_xgemm_desc_const );

    /* restoring current tileconfig to the stack */
    if ( (((LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG & i_xgemm_desc_const->flags) == 0) && ((LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG & i_xgemm_desc_const->flags) == 0)) ) {
      libxsmm_x86_instruction_tile_control( io_generated_code, 1001, io_generated_code->arch, LIBXSMM_X86_INSTR_LDTILECFG, LIBXSMM_X86_GP_REG_RSP, 0, NULL );
      libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, LIBXSMM_X86_GP_REG_RSP, 64 );
    }
  }

  /* close asm */
  libxsmm_x86_instruction_close_stream_alt( io_generated_code, 0 );
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_amx_kernel_wrapper( libxsmm_generated_code* io_generated_code, const libxsmm_gemm_descriptor* i_xgemm_desc_const ) {
  const unsigned int l_c_hints = LIBXSMM_GEMM_FLAG_UPFRONTLOAD_C_HINT_BETANONZERO | LIBXSMM_GEMM_FLAG_LATELOAD_C_HINT_BETANONZERO;
  /* generators may write past a full buffer: C late (or both variants of the BR-count dispatch) is generated into a
   * larger scratch buffer, and if it does not fit the kernel is regenerated with C loaded upfront */
  const unsigned int l_scratch_size = LIBXSMM_MAX(4 * io_generated_code->buffer_size, 1U << 20);
  /* zeroed: the x86 encoders OR bits into the buffer; binary code only (string appends reallocate generated_code) */
  char *const l_scratch = (1 < io_generated_code->code_type && 0 == (l_c_hints & i_xgemm_desc_const->flags) && NULL != io_generated_code->generated_code)
    ? (char*)calloc(l_scratch_size, 1) : NULL;
  if ( NULL == l_scratch ) {
    internal_generator_gemm_amx_kernel_wrapper( io_generated_code, i_xgemm_desc_const );
  } else {
    libxsmm_generated_code l_generated_code = *io_generated_code;
    l_generated_code.generated_code = l_scratch;
    l_generated_code.buffer_size = l_scratch_size;
    memcpy( l_scratch, io_generated_code->generated_code, io_generated_code->code_size );
    internal_generator_gemm_amx_kernel_wrapper( &l_generated_code, i_xgemm_desc_const );
    if ( l_generated_code.code_size + l_generated_code.data_size <= io_generated_code->buffer_size ) {
      memcpy( io_generated_code->generated_code, l_scratch, l_generated_code.code_size + l_generated_code.data_size );
      io_generated_code->code_size = l_generated_code.code_size;
      io_generated_code->data_size = l_generated_code.data_size;
      io_generated_code->last_error = l_generated_code.last_error;
    } else {
      libxsmm_gemm_descriptor l_xgemm_desc_upfront = *i_xgemm_desc_const;
      l_xgemm_desc_upfront.flags |= LIBXSMM_GEMM_FLAG_UPFRONTLOAD_C_HINT_BETANONZERO;
      internal_generator_gemm_amx_kernel_wrapper( io_generated_code, &l_xgemm_desc_upfront );
    }
    free( l_scratch );
  }
}

/* Setup A (in vnni4 or flat) and B bf8 tensors as bf16 tensors in stack for execution on amx (A in vnni2)*/
LIBXSMM_API_INTERN void libxsmm_generator_gemm_setup_f8_ABC_tensors_to_stack_for_amx(  libxsmm_generated_code*        io_generated_code,
                                                                                        libxsmm_loop_label_tracker*    io_loop_label_tracker,
                                                                                        libxsmm_gp_reg_mapping*        i_gp_reg_mapping,
                                                                                        libxsmm_micro_kernel_config*   i_micro_kernel_config,
                                                                                        libxsmm_gemm_descriptor*       i_xgemm_desc,
                                                                                        const libxsmm_gemm_descriptor* i_xgemm_desc_orig,
                                                                                        libxsmm_datatype               i_in_dtype ) {
  libxsmm_descriptor_blob           l_meltw_blob;
  libxsmm_mateltwise_kernel_config  l_mateltwise_kernel_config;
  libxsmm_mateltwise_gp_reg_mapping l_mateltwise_gp_reg_mapping;
  const libxsmm_meltw_descriptor *  l_mateltwise_desc;
  int is_stride_brgemm  = ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) > 0) ? 1 : 0;
  int is_offset_brgemm  = ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_OFFSET) > 0) ? 1 : 0;
  int is_address_brgemm = ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS) > 0) ? 1 : 0;
  int is_brgemm         = ((is_stride_brgemm == 1) || (is_offset_brgemm == 1) || (is_address_brgemm == 1)) ? 1 : 0;
  unsigned int a_in_vnni        = ((i_xgemm_desc_orig->flags & LIBXSMM_GEMM_FLAG_VNNI_A) > 0) ? 1 : 0;
  unsigned int a_is_trans       = ((i_xgemm_desc_orig->flags & LIBXSMM_GEMM_FLAG_TRANS_A) > 0) ? 1 : 0;
  unsigned int b_is_trans       = ((i_xgemm_desc_orig->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0) ? 1 : 0;
  unsigned int bf8_output_gemm  = (LIBXSMM_DATATYPE_BF8 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc_orig->datatype ) ) ? 1 : 0;
  unsigned int hf8_output_gemm  = (LIBXSMM_DATATYPE_HF8 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc_orig->datatype ) ) ? 1 : 0;
  unsigned int struct_gp_reg    = LIBXSMM_X86_GP_REG_R15;
  unsigned int tmp_reg          = LIBXSMM_X86_GP_REG_R14;
  unsigned int loop_reg         = LIBXSMM_X86_GP_REG_R13;
  unsigned int bound_reg        = LIBXSMM_X86_GP_REG_R12;
  unsigned int tmp_reg2         = LIBXSMM_X86_GP_REG_RDX;
  unsigned int gp_reg_a         = LIBXSMM_X86_GP_REG_RDI;
  unsigned int gp_reg_b         = LIBXSMM_X86_GP_REG_RSI;
  unsigned short gp_save_bitmask = 0x2 | 0x4 | 0x100 | 0x200 | 0x400 | 0x800 | 0x1000 | 0x2000 | 0x4000 | 0x8000;
  unsigned int l_enforce_Mx1_amx_tile_blocking = i_micro_kernel_config->enforce_Mx1_amx_tile_blocking;
  int l_offset_ptr_a = (int)sizeof(libxsmm_matrix_op_arg);
  int l_offset_ptr_b = (int)(sizeof(libxsmm_matrix_op_arg) + sizeof(libxsmm_matrix_arg));
  /* Per-operand FP8 input flavor (BF8=E5M2, HF8=E4M3). For mixed A/B FP8 the two differ;
   * for pure FP8 both equal i_in_dtype. Non-FP8 inputs fall back to the common i_in_dtype. */
  libxsmm_datatype l_in_dtype_a = (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_A_PREC_RAW( i_xgemm_desc_orig->datatype );
  libxsmm_datatype l_in_dtype_b = (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_B_PREC_RAW( i_xgemm_desc_orig->datatype );
  if ((l_in_dtype_a != LIBXSMM_DATATYPE_BF8) && (l_in_dtype_a != LIBXSMM_DATATYPE_HF8)) {
    l_in_dtype_a = i_in_dtype;
  }
  if ((l_in_dtype_b != LIBXSMM_DATATYPE_BF8) && (l_in_dtype_b != LIBXSMM_DATATYPE_HF8)) {
    l_in_dtype_b = i_in_dtype;
  }

  libxsmm_generator_x86_save_gpr_regs( io_generated_code, gp_save_bitmask);

  l_mateltwise_gp_reg_mapping.gp_reg_param_struct = struct_gp_reg;
  libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_MELTW_STRUCT_PTR, struct_gp_reg );
  libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_C_OUTPUT_PTR, i_gp_reg_mapping->gp_reg_c );

  /* In case of pure BF8 kernel, we use scratch for C (the amx gemm that is performed is BF16F32) */
  if ((bf8_output_gemm > 0) || (hf8_output_gemm > 0)) {
    if (0 == (LIBXSMM_GEMM_FLAG_BETA_0 & i_xgemm_desc->flags)) {
      /* First convert BF8 to F32 output if beta is 1 */
      libxsmm_x86_instruction_alu_mem( io_generated_code,
              LIBXSMM_X86_INSTR_MOVQ,
              struct_gp_reg,
              LIBXSMM_X86_GP_REG_UNDEF, 0,
              l_offset_ptr_a,
              i_gp_reg_mapping->gp_reg_c,
              1 );
      libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_C_SCRATCH_PTR, tmp_reg );
      libxsmm_x86_instruction_alu_mem( io_generated_code,
              LIBXSMM_X86_INSTR_MOVQ,
              struct_gp_reg,
              LIBXSMM_X86_GP_REG_UNDEF, 0,
              l_offset_ptr_b,
              tmp_reg,
              1 );
      l_mateltwise_desc = libxsmm_meltw_descriptor_init2(&l_meltw_blob, (libxsmm_datatype) LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc_orig->datatype ), LIBXSMM_DATATYPE_UNSUPPORTED, LIBXSMM_DATATYPE_UNSUPPORTED,
        LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, i_xgemm_desc_orig->m, i_xgemm_desc_orig->n, i_xgemm_desc_orig->ldc, i_xgemm_desc->ldc, 0, 0,
        0, LIBXSMM_CAST_USHORT(LIBXSMM_MELTW_TYPE_UNARY_IDENTITY), LIBXSMM_MELTW_OPERATION_UNARY);
      libxsmm_generator_mateltwise_init_micro_kernel_config_fullvector( io_generated_code, &l_mateltwise_kernel_config, l_mateltwise_desc );
      libxsmm_generator_unary_binary_avx512_microkernel( io_generated_code, io_loop_label_tracker, &l_mateltwise_gp_reg_mapping, &l_mateltwise_kernel_config, l_mateltwise_desc );
    }
  }

  if ((i_micro_kernel_config->fused_colbias > 0) && (1 == LIBXSMM_TYPESIZE(i_micro_kernel_config->colbias_dtype))) {
    /* The colbias input carries its own FP8 flavor (from the original C precision /
     * meltw_datatype_aux), which for mixed A/B FP8 differs from the A-operand flavor
     * (i_in_dtype). Use the colbias flavor for its BF8/HF8 -> F32 upconvert, otherwise a
     * BF8 bias would be decoded as HF8 (or vice versa) on mixed FP8 GEMMs. */
    libxsmm_datatype l_colbias_in_dtype = i_micro_kernel_config->colbias_dtype;
    /* Convert BF8/HF8 colbias to F32 for later use */
    i_micro_kernel_config->colbias_dtype = LIBXSMM_DATATYPE_F32;
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BIAS_PTR, tmp_reg );
    libxsmm_x86_instruction_alu_mem( io_generated_code,
            LIBXSMM_X86_INSTR_MOVQ,
            struct_gp_reg,
            LIBXSMM_X86_GP_REG_UNDEF, 0,
            l_offset_ptr_a,
            tmp_reg,
            1 );
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_BIAS_SCRATCH_PTR, tmp_reg );
    libxsmm_x86_instruction_alu_mem( io_generated_code,
            LIBXSMM_X86_INSTR_MOVQ,
            struct_gp_reg,
            LIBXSMM_X86_GP_REG_UNDEF, 0,
            l_offset_ptr_b,
            tmp_reg,
            1 );
    l_mateltwise_desc = libxsmm_meltw_descriptor_init2(&l_meltw_blob, l_colbias_in_dtype, LIBXSMM_DATATYPE_UNSUPPORTED, LIBXSMM_DATATYPE_UNSUPPORTED,
      LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, i_xgemm_desc_orig->m, 1, i_xgemm_desc_orig->m, i_xgemm_desc_orig->m, 0, 0,
      0, LIBXSMM_CAST_USHORT(LIBXSMM_MELTW_TYPE_UNARY_IDENTITY), LIBXSMM_MELTW_OPERATION_UNARY);
    libxsmm_generator_mateltwise_init_micro_kernel_config_fullvector( io_generated_code, &l_mateltwise_kernel_config, l_mateltwise_desc );
    libxsmm_generator_unary_binary_avx512_microkernel( io_generated_code, io_loop_label_tracker, &l_mateltwise_gp_reg_mapping, &l_mateltwise_kernel_config, l_mateltwise_desc );
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_BIAS_SCRATCH_PTR, tmp_reg );
    libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BIAS_PTR, tmp_reg );
  }

  if (i_micro_kernel_config->use_custom_bf8_preproc > 0) {
    unsigned int reserved_zmms = 0;
    unsigned char perm_table_vnni_lo[64];
    unsigned int reserved_mask_regs = 0;
    unsigned int temp_reg = struct_gp_reg;
    unsigned int i_m = i_xgemm_desc->m, i_k = i_xgemm_desc->k;
    int __i = 0;
    for (__i = 0; __i < 64; __i+=2) {
      perm_table_vnni_lo[__i] = __i/2;
      perm_table_vnni_lo[__i+1] = __i/2+64;
    }
    i_micro_kernel_config->perm_table_vnni_lo = reserved_zmms;
    libxsmm_x86_instruction_full_vec_load_of_constants ( io_generated_code, (const unsigned char *) perm_table_vnni_lo, "perm_table_vnni_lo_", i_micro_kernel_config->vector_name, i_micro_kernel_config->perm_table_vnni_lo);
    reserved_zmms++;
    if (io_generated_code->arch < LIBXSMM_X86_AVX512_GNR) {
      /* Prepare LUT tables for fast bf8 --> bf16 converts */
      i_micro_kernel_config->luth_reg0 = reserved_zmms;
      reserved_zmms++;
      i_micro_kernel_config->luth_reg1 = reserved_zmms;
      reserved_zmms++;
      i_micro_kernel_config->lutl_reg0 = reserved_zmms;
      reserved_zmms++;
      i_micro_kernel_config->lutl_reg1 = reserved_zmms;
      reserved_zmms++;
      i_micro_kernel_config->sign_reg = reserved_zmms;
      reserved_zmms++;
      i_micro_kernel_config->blend_reg = reserved_zmms;
      reserved_zmms++;
      i_micro_kernel_config->tmp_reg0 = reserved_zmms;
      reserved_zmms++;
      i_micro_kernel_config->tmp_reg1 = reserved_zmms;
      reserved_zmms++;
      libxsmm_generator_cvt_bf8_to_bf16_lut_prep_regs_avx512( io_generated_code, i_micro_kernel_config->vector_name,
          i_micro_kernel_config->luth_reg0,
          i_micro_kernel_config->luth_reg1,
          i_micro_kernel_config->lutl_reg0,
          i_micro_kernel_config->lutl_reg1,
          i_micro_kernel_config->sign_reg,
          i_micro_kernel_config->blend_reg );
    }
    i_micro_kernel_config->reserved_zmms = reserved_zmms;
    i_micro_kernel_config->mask_m_lp_cvt = 0;
    i_micro_kernel_config->mask_k_lp_cvt = 0;
    i_micro_kernel_config->mask_m_lp_cvt_st = 0;
    i_micro_kernel_config->mask_k_lp_cvt_st = 0;
    if (i_m % 32 > 0) {
      reserved_mask_regs  += 1;
      i_micro_kernel_config->mask_m_lp_cvt  = reserved_mask_regs - 1;
      libxsmm_generator_initialize_avx512_mask( io_generated_code, temp_reg, i_micro_kernel_config->mask_m_lp_cvt, 32 - (i_m % 32), LIBXSMM_DATATYPE_BF16);
      i_micro_kernel_config->reserved_mask_regs = reserved_mask_regs;
    }
    if (i_m % 16 > 0) {
      reserved_mask_regs  += 1;
      i_micro_kernel_config->mask_m_lp_cvt_st  = reserved_mask_regs - 1;
      libxsmm_generator_initialize_avx512_mask( io_generated_code, temp_reg, i_micro_kernel_config->mask_m_lp_cvt_st, 16 - (i_m % 16), LIBXSMM_DATATYPE_F32);
      i_micro_kernel_config->reserved_mask_regs = reserved_mask_regs;
    }
    if ((i_k/2) % 32 > 0) {
      reserved_mask_regs = i_micro_kernel_config->reserved_mask_regs;
      reserved_mask_regs  += 1;
      i_micro_kernel_config->mask_k_lp_cvt  = reserved_mask_regs - 1;
      libxsmm_generator_initialize_avx512_mask( io_generated_code, temp_reg, i_micro_kernel_config->mask_k_lp_cvt, 32 - ((i_k/2) % 32), LIBXSMM_DATATYPE_BF16);
      i_micro_kernel_config->reserved_mask_regs = reserved_mask_regs;
    }
    if ((i_k/2) % 16 > 0) {
      reserved_mask_regs = i_micro_kernel_config->reserved_mask_regs;
      reserved_mask_regs  += 1;
      i_micro_kernel_config->mask_k_lp_cvt_st  = reserved_mask_regs - 1;
      libxsmm_generator_initialize_avx512_mask( io_generated_code, temp_reg, i_micro_kernel_config->mask_k_lp_cvt_st, 16 - ((i_k/2) % 16), LIBXSMM_DATATYPE_F32);
      i_micro_kernel_config->reserved_mask_regs = reserved_mask_regs;
    }
  }

  /* Setup A in stack */
  if (a_in_vnni > 0) {
    /* If A is originally in VNNI4 format: First convert VNNI4 to VNNI2 (8bit)*/
    /* If A is originally in VNNI4 format: Second convert BF8 to BF16 */
    libxsmm_generator_gemm_apply_ops_input_tensor_and_store_to_stack( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
        gp_reg_a, struct_gp_reg, tmp_reg, loop_reg, bound_reg, tmp_reg2,
        LIBXSMM_MELTW_TYPE_UNARY_TRANSFORM_VNNI4_TO_VNNI2, i_xgemm_desc->m, i_xgemm_desc->k, i_xgemm_desc_orig->lda, i_xgemm_desc->lda, LIBXSMM_CAST_BLASINT(i_xgemm_desc_orig->c1),
        l_in_dtype_a, l_in_dtype_a, l_in_dtype_a,
        LIBXSMM_GEMM_STACK_VAR_A_OFFS_BRGEMM_PTR, LIBXSMM_GEMM_STACK_VAR_A_SCRATCH_PTR, LIBXSMM_GEMM_STACK_VAR_A_EMU_PTR,
        LIBXSMM_MELTW_TYPE_UNARY_IDENTITY, i_xgemm_desc->m, i_xgemm_desc->k, i_xgemm_desc->lda, i_xgemm_desc->lda,
        l_in_dtype_a, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_BF16);
  } else if (a_is_trans > 0) {
    /* A is BF8/HF8 stored transposed (K x M) with lda >= K.
     * Step 1: convert BF8/HF8 -> BF16 into the A-scratch buffer as a compact (K x M) BF16 tensor (ldo = K).
     * Step 2: NORM_TO_NORMT on the F32-packed view (K/2 x M) -> (M x K/2) F32 = (M x K) BF16 in VNNI2 layout (ldo = M).
     * The resulting layout matches the standard non-transposed BF16 VNNI2 panel that the AMX gemm consumes. */
    libxsmm_generator_gemm_apply_ops_input_tensor_and_store_to_stack( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
        gp_reg_a, struct_gp_reg, tmp_reg, loop_reg, bound_reg, tmp_reg2,
        LIBXSMM_MELTW_TYPE_UNARY_IDENTITY, i_xgemm_desc->k, i_xgemm_desc->m, i_xgemm_desc_orig->lda, i_xgemm_desc->k, LIBXSMM_CAST_BLASINT(i_xgemm_desc_orig->c1),
        l_in_dtype_a, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_BF16,
        LIBXSMM_GEMM_STACK_VAR_A_OFFS_BRGEMM_PTR, LIBXSMM_GEMM_STACK_VAR_A_SCRATCH_PTR, LIBXSMM_GEMM_STACK_VAR_A_EMU_PTR,
        LIBXSMM_MELTW_TYPE_UNARY_TRANSFORM_NORM_TO_NORMT, i_xgemm_desc->k/2, i_xgemm_desc->m, i_xgemm_desc->k/2, i_xgemm_desc->m,
        LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32);
  } else {
    /* If A is originally in flat format: First convert BF8 to BF16 */
    /* If A is originally in flat format: Second transform NORM to VNNI2 */
    if (i_micro_kernel_config->use_custom_bf8_preproc > 0) {
      libxsmm_generator_gemm_cvt_bf8_to_f16( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
          gp_reg_a, tmp_reg, loop_reg, bound_reg, tmp_reg2, i_xgemm_desc->m, i_xgemm_desc->k, i_xgemm_desc_orig->lda, i_xgemm_desc->lda, LIBXSMM_CAST_BLASINT(i_xgemm_desc_orig->c1),
          LIBXSMM_GEMM_STACK_VAR_A_OFFS_BRGEMM_PTR, LIBXSMM_GEMM_STACK_VAR_A_EMU_PTR, 1);
    } else {
      libxsmm_generator_gemm_apply_ops_input_tensor_and_store_to_stack( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
          gp_reg_a, struct_gp_reg, tmp_reg, loop_reg, bound_reg, tmp_reg2,
          LIBXSMM_MELTW_TYPE_UNARY_IDENTITY, i_xgemm_desc->m, i_xgemm_desc->k, i_xgemm_desc_orig->lda, i_xgemm_desc->lda, LIBXSMM_CAST_BLASINT(i_xgemm_desc_orig->c1),
          l_in_dtype_a, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_BF16,
          LIBXSMM_GEMM_STACK_VAR_A_OFFS_BRGEMM_PTR, LIBXSMM_GEMM_STACK_VAR_A_SCRATCH_PTR, LIBXSMM_GEMM_STACK_VAR_A_EMU_PTR,
          LIBXSMM_MELTW_TYPE_UNARY_TRANSFORM_NORM_TO_VNNI2, i_xgemm_desc->m, i_xgemm_desc->k, i_xgemm_desc->lda, i_xgemm_desc->lda,
          LIBXSMM_DATATYPE_BF16, LIBXSMM_DATATYPE_BF16, LIBXSMM_DATATYPE_BF16);
    }
  }

  /* Setup B in stack */
  if (i_micro_kernel_config->use_custom_bf8_preproc > 0) {
    libxsmm_generator_gemm_cvt_bf8_to_f16( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
        gp_reg_b, tmp_reg, loop_reg, bound_reg, tmp_reg2, i_xgemm_desc->k, i_xgemm_desc->n, i_xgemm_desc_orig->ldb, i_xgemm_desc->k, LIBXSMM_CAST_BLASINT(i_xgemm_desc_orig->c2),
        LIBXSMM_GEMM_STACK_VAR_B_OFFS_BRGEMM_PTR, LIBXSMM_GEMM_STACK_VAR_B_EMU_PTR, 0);
  } else if (b_is_trans > 0) {
    /* B is BF8/HF8 stored transposed (N x K) with ldb >= N.
     * Step 1: convert BF8/HF8 -> BF16 into B-scratch as a compact (N x K) BF16 tensor (ldo = N).
     * Step 2: NORM_TO_NORMT on BF16 -> (K x N) BF16 flat layout (ldo = K) consumed by the AMX gemm. */
    libxsmm_generator_gemm_apply_ops_input_tensor_and_store_to_stack( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
        gp_reg_b, struct_gp_reg, tmp_reg, loop_reg, bound_reg, tmp_reg2,
        LIBXSMM_MELTW_TYPE_UNARY_IDENTITY, i_xgemm_desc->n, i_xgemm_desc->k, i_xgemm_desc_orig->ldb, i_xgemm_desc->n, LIBXSMM_CAST_BLASINT(i_xgemm_desc_orig->c2),
        l_in_dtype_b, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_BF16,
        LIBXSMM_GEMM_STACK_VAR_B_OFFS_BRGEMM_PTR, LIBXSMM_GEMM_STACK_VAR_A_SCRATCH_PTR, LIBXSMM_GEMM_STACK_VAR_B_EMU_PTR,
        LIBXSMM_MELTW_TYPE_UNARY_TRANSFORM_NORM_TO_NORMT, i_xgemm_desc->n, i_xgemm_desc->k, i_xgemm_desc->n, i_xgemm_desc->k,
        LIBXSMM_DATATYPE_BF16, LIBXSMM_DATATYPE_BF16, LIBXSMM_DATATYPE_BF16);
  } else {
    libxsmm_generator_gemm_apply_ops_input_tensor_and_store_to_stack( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
        gp_reg_b, struct_gp_reg, tmp_reg, loop_reg, bound_reg, tmp_reg2,
        LIBXSMM_MELTW_TYPE_UNARY_IDENTITY, i_xgemm_desc->k, i_xgemm_desc->n, i_xgemm_desc_orig->ldb, i_xgemm_desc->k, LIBXSMM_CAST_BLASINT(i_xgemm_desc_orig->c2),
        l_in_dtype_b, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_BF16,
        LIBXSMM_GEMM_STACK_VAR_B_OFFS_BRGEMM_PTR, LIBXSMM_GEMM_STACK_VAR_A_SCRATCH_PTR, LIBXSMM_GEMM_STACK_VAR_B_EMU_PTR,
        LIBXSMM_MELTW_TYPE_UNARY_NONE, 0, 0, 0, 0, (libxsmm_datatype)0, (libxsmm_datatype)0, (libxsmm_datatype)0);
  }

  /* Adjust a/b gp_regs to point to the bf16 tensors in stack */
  libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_A_EMU_PTR, tmp_reg );
  libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, tmp_reg, gp_reg_a);
  libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_B_EMU_PTR, tmp_reg );
  libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, tmp_reg, gp_reg_b);

  /* Adjust descriptor for internal strided BRGEMM */
  if (is_brgemm > 0) {
    if (is_offset_brgemm > 0) {
      i_xgemm_desc->flags = i_xgemm_desc->flags ^ LIBXSMM_GEMM_FLAG_BATCH_REDUCE_OFFSET;
      i_xgemm_desc->flags = i_xgemm_desc->flags | LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE;
    }
    if (is_address_brgemm > 0) {
      i_xgemm_desc->flags = i_xgemm_desc->flags ^ LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS;
      i_xgemm_desc->flags = i_xgemm_desc->flags | LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE;
      i_gp_reg_mapping->gp_reg_a_base = gp_reg_a;
      i_gp_reg_mapping->gp_reg_b_base = gp_reg_b;
    }
    i_xgemm_desc->c1 = 2LL * i_xgemm_desc->m * i_xgemm_desc->k;
    i_xgemm_desc->c2 = 2LL * i_xgemm_desc->n * i_xgemm_desc->k;
  }

  /* Readjusting descriptor for upcoming bf16 gemm */
  if ((i_xgemm_desc_orig->m % 16 == 0) || (i_xgemm_desc_orig->m <= 32) || l_enforce_Mx1_amx_tile_blocking > 0) {
    if ((l_enforce_Mx1_amx_tile_blocking > 0) && (i_xgemm_desc_orig->m > 32)) {
      if ( (i_xgemm_desc_orig->m % 16 == 0) || (i_xgemm_desc_orig->m % 32 == 0) || (i_xgemm_desc_orig->m % 48 == 0) || (i_xgemm_desc_orig->m % 64 == 0) || (i_xgemm_desc_orig->m <= 64) ) {
      } else {
        i_xgemm_desc->m = i_xgemm_desc_orig->m - (i_xgemm_desc_orig->m % 64);
      }
    }
  } else {
    i_xgemm_desc->m = i_xgemm_desc_orig->m - (i_xgemm_desc_orig->m % 32);
  }
  i_xgemm_desc->k = i_xgemm_desc_orig->k;
  i_xgemm_desc->ldb = i_xgemm_desc->k;

  libxsmm_generator_x86_restore_gpr_regs( io_generated_code, gp_save_bitmask);

  /* In case of pure BF8 kernel, we use scratch for C (the amx gemm that is performed is BF16F32) */
  if ((bf8_output_gemm > 0) || (hf8_output_gemm > 0)) {
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_C_SCRATCH_PTR, i_gp_reg_mapping->gp_reg_c );
  }
}

/* Applies elementwise fusion on C-scratch and stores the result to the output tensor */
LIBXSMM_API_INTERN void libxsmm_generator_gemm_emit_f8_eltwise_fusion(   libxsmm_generated_code*        io_generated_code,
                                                                          libxsmm_loop_label_tracker*    io_loop_label_tracker,
                                                                          libxsmm_micro_kernel_config*   i_micro_kernel_config,
                                                                          libxsmm_gemm_descriptor*       i_xgemm_desc,
                                                                          const libxsmm_gemm_descriptor* i_xgemm_desc_orig,
                                                                          unsigned int                   i_defer_c_vnni_format,
                                                                          unsigned int                   i_defer_relu_bitmask_compute,
                                                                          libxsmm_datatype               i_dtype ) {
  libxsmm_descriptor_blob           l_meltw_blob;
  libxsmm_mateltwise_kernel_config  l_mateltwise_kernel_config;
  libxsmm_mateltwise_gp_reg_mapping l_mateltwise_gp_reg_mapping;
  const libxsmm_meltw_descriptor *  l_mateltwise_desc;
  unsigned int bf8_output_gemm  = (LIBXSMM_DATATYPE_BF8 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc_orig->datatype ) ) ? 1 : 0;
  unsigned int hf8_output_gemm  = (LIBXSMM_DATATYPE_HF8 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc_orig->datatype ) ) ? 1 : 0;
  unsigned int struct_gp_reg    = LIBXSMM_X86_GP_REG_R15;
  unsigned int tmp_reg          = LIBXSMM_X86_GP_REG_R14;
  int l_offset_ptr_a = (int)sizeof(libxsmm_matrix_op_arg);
  int l_offset_ptr_b = (int)(sizeof(libxsmm_matrix_op_arg) + sizeof(libxsmm_matrix_arg));

  l_mateltwise_gp_reg_mapping.gp_reg_param_struct = struct_gp_reg;

  /* Apply RELU if requested */
  if ( (i_micro_kernel_config->fused_relu_nobitmask > 0) || (i_defer_relu_bitmask_compute > 0)) {
    unsigned int has_itm_scratch = (((bf8_output_gemm > 0) || (hf8_output_gemm > 0))) ? 1 : 0;
    libxsmm_x86_instruction_push_reg( io_generated_code, LIBXSMM_X86_GP_REG_R14 );
    libxsmm_x86_instruction_push_reg( io_generated_code, LIBXSMM_X86_GP_REG_R15 );
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_MELTW_STRUCT_PTR, struct_gp_reg );
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, (has_itm_scratch) ? LIBXSMM_GEMM_STACK_VAR_C_SCRATCH_PTR : LIBXSMM_GEMM_STACK_VAR_C_OUTPUT_PTR, tmp_reg );
    libxsmm_x86_instruction_alu_mem( io_generated_code,
            LIBXSMM_X86_INSTR_MOVQ,
            struct_gp_reg,
            LIBXSMM_X86_GP_REG_UNDEF, 0,
            l_offset_ptr_a,
            tmp_reg,
            1 );
    libxsmm_x86_instruction_alu_mem( io_generated_code,
            LIBXSMM_X86_INSTR_MOVQ,
            struct_gp_reg,
            LIBXSMM_X86_GP_REG_UNDEF, 0,
            l_offset_ptr_b,
            tmp_reg,
            1 );
    if (i_defer_relu_bitmask_compute > 0) {
      if (has_itm_scratch > 0) {
        /* Add scratch offset for relu bitmask  */
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, tmp_reg, (long long)i_xgemm_desc_orig->n * i_xgemm_desc_orig->m * 4);
      } else {
        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_OUTPUT_PTR, tmp_reg );
      }
      libxsmm_x86_instruction_alu_mem( io_generated_code,
              LIBXSMM_X86_INSTR_MOVQ,
              struct_gp_reg,
              LIBXSMM_X86_GP_REG_UNDEF, 0,
              l_offset_ptr_b + LIBXSMM_MATRIX_ARG_OFFSET(secondary),
              tmp_reg,
              1 );
    }
    l_mateltwise_desc = libxsmm_meltw_descriptor_init2(&l_meltw_blob, (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype ), LIBXSMM_DATATYPE_UNSUPPORTED, LIBXSMM_DATATYPE_UNSUPPORTED,
      LIBXSMM_DATATYPE_F32, (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype ), i_xgemm_desc_orig->m, i_xgemm_desc_orig->n, i_xgemm_desc->ldc, i_xgemm_desc->ldc, 0, 0,
      (i_defer_relu_bitmask_compute > 0) ? LIBXSMM_MELTW_FLAG_UNARY_BITMASK_2BYTEMULT : 0, LIBXSMM_CAST_USHORT(LIBXSMM_MELTW_TYPE_UNARY_RELU), LIBXSMM_MELTW_OPERATION_UNARY);
    libxsmm_generator_mateltwise_init_micro_kernel_config_fullvector( io_generated_code, &l_mateltwise_kernel_config, l_mateltwise_desc );
    libxsmm_generator_unary_binary_avx512_microkernel( io_generated_code, io_loop_label_tracker, &l_mateltwise_gp_reg_mapping, &l_mateltwise_kernel_config, l_mateltwise_desc );

    /* Copy bitmask to actual output  */
    if (i_defer_relu_bitmask_compute > 0) {
      if (has_itm_scratch > 0) {
        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_C_SCRATCH_PTR, tmp_reg );
        /* Add scratch offset for relu bitmask  */
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, tmp_reg, (long long)i_xgemm_desc_orig->n * i_xgemm_desc_orig->m * 4);
        libxsmm_x86_instruction_alu_mem( io_generated_code,
                LIBXSMM_X86_INSTR_MOVQ,
                struct_gp_reg,
                LIBXSMM_X86_GP_REG_UNDEF, 0,
                l_offset_ptr_a,
                tmp_reg,
                1 );
        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_OUTPUT_PTR, tmp_reg );
        libxsmm_x86_instruction_alu_mem( io_generated_code,
                LIBXSMM_X86_INSTR_MOVQ,
                struct_gp_reg,
                LIBXSMM_X86_GP_REG_UNDEF, 0,
                l_offset_ptr_b,
                tmp_reg,
                1 );
        l_mateltwise_desc = libxsmm_meltw_descriptor_init2(&l_meltw_blob, LIBXSMM_DATATYPE_BF8, LIBXSMM_DATATYPE_UNSUPPORTED, LIBXSMM_DATATYPE_UNSUPPORTED,
          LIBXSMM_DATATYPE_BF8, LIBXSMM_DATATYPE_BF8, ((i_xgemm_desc_orig->m+15)/16)*2, i_xgemm_desc_orig->n, ((i_xgemm_desc_orig->m+15)/16)*2, ((i_xgemm_desc_orig->ldc+15)/16)*2, 0, 0,
          0, LIBXSMM_CAST_USHORT(LIBXSMM_MELTW_TYPE_UNARY_IDENTITY), LIBXSMM_MELTW_OPERATION_UNARY);
        libxsmm_generator_mateltwise_init_micro_kernel_config_fullvector( io_generated_code, &l_mateltwise_kernel_config, l_mateltwise_desc );
        libxsmm_generator_unary_binary_avx512_microkernel( io_generated_code, io_loop_label_tracker, &l_mateltwise_gp_reg_mapping, &l_mateltwise_kernel_config, l_mateltwise_desc );
      }
    }

    libxsmm_x86_instruction_pop_reg( io_generated_code, LIBXSMM_X86_GP_REG_R15 );
    libxsmm_x86_instruction_pop_reg( io_generated_code, LIBXSMM_X86_GP_REG_R14 );
  }

  /* Convert output to BF8 */
  if ((bf8_output_gemm > 0) || (hf8_output_gemm > 0)) {
    libxsmm_x86_instruction_push_reg( io_generated_code, LIBXSMM_X86_GP_REG_R14 );
    libxsmm_x86_instruction_push_reg( io_generated_code, LIBXSMM_X86_GP_REG_R15 );
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_MELTW_STRUCT_PTR, struct_gp_reg );
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_C_SCRATCH_PTR, tmp_reg );
    libxsmm_x86_instruction_alu_mem( io_generated_code,
            LIBXSMM_X86_INSTR_MOVQ,
            struct_gp_reg,
            LIBXSMM_X86_GP_REG_UNDEF, 0,
            l_offset_ptr_a,
            tmp_reg,
            1 );
    if (i_defer_c_vnni_format == 0) {
      libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_C_OUTPUT_PTR, tmp_reg );
    }
    libxsmm_x86_instruction_alu_mem( io_generated_code,
            LIBXSMM_X86_INSTR_MOVQ,
            struct_gp_reg,
            LIBXSMM_X86_GP_REG_UNDEF, 0,
            l_offset_ptr_b,
            tmp_reg,
            1 );
    l_mateltwise_desc = libxsmm_meltw_descriptor_init2(&l_meltw_blob, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_UNSUPPORTED, LIBXSMM_DATATYPE_UNSUPPORTED,
      LIBXSMM_DATATYPE_F32, i_dtype, i_xgemm_desc_orig->m, i_xgemm_desc_orig->n, i_xgemm_desc->ldc, (i_defer_c_vnni_format == 0) ? i_xgemm_desc_orig->ldc : i_xgemm_desc->ldc, 0, 0,
      0, LIBXSMM_CAST_USHORT(LIBXSMM_MELTW_TYPE_UNARY_IDENTITY), LIBXSMM_MELTW_OPERATION_UNARY);
    libxsmm_generator_mateltwise_init_micro_kernel_config_fullvector( io_generated_code, &l_mateltwise_kernel_config, l_mateltwise_desc );
    libxsmm_generator_unary_binary_avx512_microkernel( io_generated_code, io_loop_label_tracker, &l_mateltwise_gp_reg_mapping, &l_mateltwise_kernel_config, l_mateltwise_desc );

    /* Apply C-vnni4 formating if requested */
    if (i_defer_c_vnni_format > 0) {
      libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_C_OUTPUT_PTR, tmp_reg );
      libxsmm_x86_instruction_alu_mem( io_generated_code,
              LIBXSMM_X86_INSTR_MOVQ,
              struct_gp_reg,
              LIBXSMM_X86_GP_REG_UNDEF, 0,
              l_offset_ptr_b,
              tmp_reg,
              1 );
      l_mateltwise_desc = libxsmm_meltw_descriptor_init2(&l_meltw_blob, i_dtype, LIBXSMM_DATATYPE_UNSUPPORTED, LIBXSMM_DATATYPE_UNSUPPORTED,
        i_dtype, i_dtype, i_xgemm_desc_orig->m, i_xgemm_desc_orig->n, i_xgemm_desc->ldc, i_xgemm_desc_orig->ldc, 0, 0,
        0, LIBXSMM_CAST_USHORT(LIBXSMM_MELTW_TYPE_UNARY_TRANSFORM_NORM_TO_VNNI4), LIBXSMM_MELTW_OPERATION_UNARY);
      libxsmm_generator_mateltwise_init_micro_kernel_config_fullvector( io_generated_code, &l_mateltwise_kernel_config, l_mateltwise_desc );
      libxsmm_generator_transform_x86_microkernel( io_generated_code, io_loop_label_tracker, &l_mateltwise_gp_reg_mapping, &l_mateltwise_kernel_config, l_mateltwise_desc );
    }
    libxsmm_x86_instruction_pop_reg( io_generated_code, LIBXSMM_X86_GP_REG_R15 );
    libxsmm_x86_instruction_pop_reg( io_generated_code, LIBXSMM_X86_GP_REG_R14 );
  }
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_amx_kernel( libxsmm_generated_code*            io_generated_code,
                                                                           libxsmm_loop_label_tracker*    io_loop_label_tracker,
                                                                           libxsmm_gp_reg_mapping*  i_gp_reg_mapping,
                                                                           const libxsmm_gemm_descriptor* i_xgemm_desc ) {
  libxsmm_micro_kernel_config l_micro_kernel_config;
  /* Allow descriptor to be modified if need be */
  libxsmm_gemm_descriptor l_xgemm_desc_mod = *i_xgemm_desc;
  libxsmm_gemm_descriptor *l_xgemm_desc = &l_xgemm_desc_mod;
  /* BF32 GEMM: A/B are BF32 (stored as F32), C is F32. Detect it, then normalize
     the working descriptor to F32 so all subsequent processing treats it as F32;
     the detection drives the bf16-emulated f32 software pipeline below. */
  unsigned int l_is_bf32_gemm = ((LIBXSMM_DATATYPE_BF32 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( l_xgemm_desc->datatype )) &&
                                 (LIBXSMM_DATATYPE_F32 == LIBXSMM_GEMM_GETENUM_C_PREC( l_xgemm_desc->datatype ))) ? 1 : 0;
  unsigned int m0 = 0, m1 = 0;
  unsigned int l_is_Abf8_Bbf16_gemm = libxsmm_x86_is_Abf8_Bbf16_gemm(i_xgemm_desc);
  unsigned int l_is_Abf8_Bf16_gemm = libxsmm_x86_is_Abf8_Bf16_gemm(i_xgemm_desc);
  unsigned int l_is_Ahf8_Bbf16_gemm = libxsmm_x86_is_Ahf8_Bbf16_gemm(i_xgemm_desc);
  unsigned int l_is_Amxfp4_Bbf16_gemm = libxsmm_x86_is_Ablkscl_Bbf16_gemm(i_xgemm_desc);
  unsigned int l_btrans_gemm_sw_pipeline = 0;
  unsigned int l_atrans_gemm_sw_pipeline = 0;
  unsigned int l_avnni_gemm_sw_pipeline = (((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) == 0) &&
                                                   ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0)  &&
                                                   ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) == 0) &&
                                                   ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_B) == 0)  &&
                                                   (l_xgemm_desc->k % 2 == 0) &&
                                                   ( (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( l_xgemm_desc->datatype )) ||
                                                     (LIBXSMM_DATATYPE_F16  == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( l_xgemm_desc->datatype )) ) &&
                                                   (io_generated_code->arch >= LIBXSMM_X86_AVX)) ;
  unsigned int l_atvnni_gemm_stack_alloc_tensors = (((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) != 0) &&
                                                    ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0)  &&
                                                    ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) == 0) &&
                                                    ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_B) == 0)  &&
                                                    (l_xgemm_desc->k % 2 == 0) &&
                                                    ( (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( l_xgemm_desc->datatype )) ||
                                                      (LIBXSMM_DATATYPE_F16  == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( l_xgemm_desc->datatype )) ) &&
                                                    (io_generated_code->arch >= LIBXSMM_X86_AVX));
  unsigned int l_avnni_btrans_gemm_stack_alloc_tensors = (((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) == 0) &&
                                                          ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0)  &&
                                                          ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) != 0) &&
                                                          ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_B) == 0)  &&
                                                          (l_xgemm_desc->k % 2 == 0) &&
                                                          ( (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( l_xgemm_desc->datatype )) ||
                                                            (LIBXSMM_DATATYPE_F16  == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( l_xgemm_desc->datatype )) ) &&
                                                          (io_generated_code->arch >= LIBXSMM_X86_AVX));
  unsigned int l_atvnni_btrans_gemm_stack_alloc_tensors = (((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) != 0) &&
                                                           ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0)  &&
                                                           ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) != 0) &&
                                                           ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_B) == 0)  &&
                                                           (l_xgemm_desc->k % 2 == 0) &&
                                                           ( (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( l_xgemm_desc->datatype )) ||
                                                             (LIBXSMM_DATATYPE_F16  == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( l_xgemm_desc->datatype )) ) &&
                                                           (io_generated_code->arch >= LIBXSMM_X86_AVX));
  /* DMR-native flat A/B tile-load (T2RPNTLVWZ*) BF16/F16 path removed: SPR fallback is now used on DMR too */
  /* F16 with A in VNNI2 and B in VNNI2-T (no ACE): B is converted to normal layout on the stack */
  unsigned int l_bvnni_btrans_gemm_stack_alloc_tensors = (((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) != 0) &&
                                                          ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) != 0) &&
                                                          ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_B) != 0) &&
                                                          (LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( l_xgemm_desc->datatype ))) ? 1 : 0;
  /* flat F16 on GNR takes the same SW-pipeline transforms as BF16 on SPR */
  unsigned int l_is_16bit_spr_sw_pipeline = ((LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( l_xgemm_desc->datatype )) ||
                                             (libxsmm_x86_is_f16_amx_flat_gemm( io_generated_code, l_xgemm_desc ) != 0)) ? 1 : 0;
  unsigned int kernel_with_avnniloads = 0;
  unsigned int kernel_with_abvnniloads = 0;
  unsigned int l_enforce_Mx1_amx_tile_blocking = (libxsmm_cpuid_x86_amx_gemm_enforce_mx1_tile_blocking() > 0) ? 1 : (i_xgemm_desc->n <= 16 && kernel_with_avnniloads == 0 && kernel_with_abvnniloads == 0) ? 1 : 0;
  int ldb_adjustment = (kernel_with_abvnniloads > 0) ? 2 : 1;

  /* AMX specific blocking info */
  libxsmm_blocking_info_t m_blocking_info[2];
  libxsmm_blocking_info_t n_blocking_info[2];
  unsigned int n_gemm_code_blocks = 0;

  /* Emulating BF8 gemm on AMX */
  int bf8_gemm_via_stack_alloc_tensors = ((LIBXSMM_DATATYPE_BF8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( l_xgemm_desc->datatype )) && (io_generated_code->arch < LIBXSMM_X86_AVX512_DMR || ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0) )) ? 1 : 0;
  int bf8_output_gemm = ((LIBXSMM_DATATYPE_BF8 == LIBXSMM_GEMM_GETENUM_C_PREC( l_xgemm_desc->datatype )) && (io_generated_code->arch < LIBXSMM_X86_AVX512_DMR || ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0))) ? 1 : 0;
  int hf8_gemm_via_stack_alloc_tensors = ((LIBXSMM_DATATYPE_HF8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( l_xgemm_desc->datatype )) && (io_generated_code->arch < LIBXSMM_X86_AVX512_DMR || ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0))) ? 1 : 0;
  int hf8_output_gemm = ((LIBXSMM_DATATYPE_HF8 == LIBXSMM_GEMM_GETENUM_C_PREC( l_xgemm_desc->datatype )) && (io_generated_code->arch < LIBXSMM_X86_AVX512_DMR || ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0) )) ? 1 : 0;
  /* Mixed A/B FP8 (A one flavor, B the other): AB_COMMON_PREC is UNSUPPORTED so the pure
   * BF8/HF8 detectors above miss it. On pre-DMR AMX (SPR/GNR) there is no native FP8 tile
   * op, so route mixed FP8 through the same FP8->BF16 stack-alloc emulation (TDPBF16PS).
   * The stack conversion upconverts A and B with their own flavor (see setup_f8_ABC...). */
  int l_is_mixed_fp8 = ( ((LIBXSMM_GEMM_GETENUM_A_PREC_RAW( l_xgemm_desc->datatype ) == LIBXSMM_DATATYPE_BF8) || (LIBXSMM_GEMM_GETENUM_A_PREC_RAW( l_xgemm_desc->datatype ) == LIBXSMM_DATATYPE_HF8)) &&
                         ((LIBXSMM_GEMM_GETENUM_B_PREC_RAW( l_xgemm_desc->datatype ) == LIBXSMM_DATATYPE_BF8) || (LIBXSMM_GEMM_GETENUM_B_PREC_RAW( l_xgemm_desc->datatype ) == LIBXSMM_DATATYPE_HF8)) &&
                         (LIBXSMM_GEMM_GETENUM_A_PREC_RAW( l_xgemm_desc->datatype ) != LIBXSMM_GEMM_GETENUM_B_PREC_RAW( l_xgemm_desc->datatype )) ) ? 1 : 0;
  int l_defer_relu_bitmask_compute = 0;
  int l_defer_c_vnni_format = 0;
  int l_save_m = 0, l_save_k = 0, l_save_n = 0;
  unsigned int l_use_custom_bf8_preproc = 0;
  /* Emulating F32 GEMM on AMX via BF16 instructions (SW pipeline converts F32 -> BF16).
   * Supports NN, NT (TRANS_B), TN (TRANS_A), and TT (TRANS_A | TRANS_B). */
  unsigned int l_fp32_via_bf16_sw_pipeline = ((l_is_bf32_gemm > 0) &&
                                              (io_generated_code->arch >= LIBXSMM_X86_AVX512_SPR) &&
                                              (io_generated_code->arch < LIBXSMM_X86_ALLFEAT) &&
                                              ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0) &&
                                              ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_B) == 0)) ? 1 : 0;
  unsigned int l_fp32_to_bf16_b_sw_pipeline = 0;
  unsigned int l_fp32_via_bf16_k_pad = 0;
  unsigned int l_fp8_via_bf16_sw_pipeline = 0;
  unsigned int l_fp8_via_f16 = 0;
  libxsmm_tile_config tile_config;
  LIBXSMM_MEMZERO127(&tile_config);
  LIBXSMM_MEMZERO127(&m_blocking_info);
  LIBXSMM_MEMZERO127(&n_blocking_info);

  if ( l_is_mixed_fp8 > 0 ) {
    /* DMR has native mixed-flavor FP8 tile compute (TDPBHF8PS/TDPHBF8PS); use it natively. For
     * VNNI-formatted A the tile op applies directly; otherwise mirror the pure BF8/HF8 DMR
     * SW-pipeline transforms (A->VNNI for nn, A-trans for tn, B-trans for nt, A-trans+B-trans for
     * tt) so the native tile op still applies. Only pre-DMR AMX (SPR/GNR), which has no native FP8
     * tile op, falls back to the FP8->BF16 stack conversion (TDPBF16PS). */
    if (io_generated_code->arch < LIBXSMM_X86_AVX512_DMR) {
      bf8_gemm_via_stack_alloc_tensors = 1;
    } else {
      bf8_gemm_via_stack_alloc_tensors = 0;
      if ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0) {
        if ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) == 0) {
          l_avnni_gemm_sw_pipeline = 1;
        } else {
          l_atrans_gemm_sw_pipeline = 1;
        }
        if (((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_B) == 0) && ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) != 0)) {
          l_btrans_gemm_sw_pipeline = 1;
        }
      }
    }
  }

  /* SW piepline A transform to vnni */
  if ((LIBXSMM_DATATYPE_BF8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( l_xgemm_desc->datatype )) && (io_generated_code->arch >= LIBXSMM_X86_AVX512_DMR && ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0 && (l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) == 0) )) {
    bf8_gemm_via_stack_alloc_tensors = 0;
    l_avnni_gemm_sw_pipeline = 1;
  }

  /* SW piepline A transform to vnni */
  if ((LIBXSMM_DATATYPE_BF8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( l_xgemm_desc->datatype )) && (io_generated_code->arch >= LIBXSMM_X86_AVX512_DMR && ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0 && (l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) != 0) )) {
    bf8_gemm_via_stack_alloc_tensors = 0;
    l_atrans_gemm_sw_pipeline = 1;
  }

  if ((l_is_16bit_spr_sw_pipeline != 0) && (io_generated_code->arch >= LIBXSMM_X86_AVX512_SPR && ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0 && (l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) != 0) )) {
    l_atvnni_gemm_stack_alloc_tensors = 0;
    l_atrans_gemm_sw_pipeline = 1;
  }

  /* SW piepline B transform to vnni */
  if ((LIBXSMM_DATATYPE_BF8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( l_xgemm_desc->datatype )) && (io_generated_code->arch >= LIBXSMM_X86_AVX512_DMR && (l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0 && (l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) == 0 && (l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_B) == 0 && (l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) != 0)) {
    bf8_gemm_via_stack_alloc_tensors = 0;
    l_btrans_gemm_sw_pipeline = 1;
  }

  /* SW pipeline A-trans + B-trans for BF8 tt on DMR (mirrors the BF16 SPR tt block below) */
  if ((LIBXSMM_DATATYPE_BF8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( l_xgemm_desc->datatype )) && (io_generated_code->arch >= LIBXSMM_X86_AVX512_DMR && (l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0 && (l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) != 0 && (l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_B) == 0 && (l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) != 0)) {
    bf8_gemm_via_stack_alloc_tensors = 0;
    l_atrans_gemm_sw_pipeline = 1;
    l_btrans_gemm_sw_pipeline = 1;
  }

  /* SW pipeline HF8 on DMR: A-VNNI for nn (mirrors BF8 nn block above) */
  if ((LIBXSMM_DATATYPE_HF8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( l_xgemm_desc->datatype )) && (io_generated_code->arch >= LIBXSMM_X86_AVX512_DMR && ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0 && (l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) == 0) )) {
    hf8_gemm_via_stack_alloc_tensors = 0;
    l_avnni_gemm_sw_pipeline = 1;
  }

  /* SW pipeline HF8 on DMR: A-trans for tn */
  if ((LIBXSMM_DATATYPE_HF8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( l_xgemm_desc->datatype )) && (io_generated_code->arch >= LIBXSMM_X86_AVX512_DMR && ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0 && (l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) != 0) )) {
    hf8_gemm_via_stack_alloc_tensors = 0;
    l_atrans_gemm_sw_pipeline = 1;
  }

  /* SW pipeline HF8 on DMR: B-trans for nt */
  if ((LIBXSMM_DATATYPE_HF8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( l_xgemm_desc->datatype )) && (io_generated_code->arch >= LIBXSMM_X86_AVX512_DMR && (l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0 && (l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) == 0 && (l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_B) == 0 && (l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) != 0)) {
    hf8_gemm_via_stack_alloc_tensors = 0;
    l_btrans_gemm_sw_pipeline = 1;
  }

  /* SW pipeline HF8 on DMR: A-trans + B-trans for tt */
  if ((LIBXSMM_DATATYPE_HF8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( l_xgemm_desc->datatype )) && (io_generated_code->arch >= LIBXSMM_X86_AVX512_DMR && (l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0 && (l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) != 0 && (l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_B) == 0 && (l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) != 0)) {
    hf8_gemm_via_stack_alloc_tensors = 0;
    l_atrans_gemm_sw_pipeline = 1;
    l_btrans_gemm_sw_pipeline = 1;
  }

  if ((l_is_16bit_spr_sw_pipeline != 0) && (io_generated_code->arch >= LIBXSMM_X86_AVX512_SPR && (l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0 && (l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) == 0 && (l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_B) == 0 && (l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) != 0)) {
    l_avnni_btrans_gemm_stack_alloc_tensors = 0;
    l_avnni_gemm_sw_pipeline = 1;
    l_btrans_gemm_sw_pipeline = 1;
  }

  if ((l_is_16bit_spr_sw_pipeline != 0) && (io_generated_code->arch >= LIBXSMM_X86_AVX512_SPR && (l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0 && (l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) != 0 && (l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_B) == 0 && (l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) != 0)) {
    l_atvnni_btrans_gemm_stack_alloc_tensors = 0;
    l_atrans_gemm_sw_pipeline = 1;
    l_btrans_gemm_sw_pipeline = 1;
  }

  if (l_fp32_via_bf16_sw_pipeline != 0) {
    if (((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) == 0) && ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) == 0)) {
      l_avnni_gemm_sw_pipeline = 1;
      l_fp32_to_bf16_b_sw_pipeline = 1;
    } else if (((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) != 0) && ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) == 0)) {
      l_atrans_gemm_sw_pipeline = 1;
      l_fp32_to_bf16_b_sw_pipeline = 1;
    } else if (((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) == 0) && ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) != 0)) {
      l_avnni_gemm_sw_pipeline = 1;
      l_btrans_gemm_sw_pipeline = 1;
      l_fp32_to_bf16_b_sw_pipeline = 1;
    } else {
      l_atrans_gemm_sw_pipeline = 1;
      l_btrans_gemm_sw_pipeline = 1;
      l_fp32_to_bf16_b_sw_pipeline = 1;
    }
    /* The SW pipeline preproc step converts F32 inputs to BF16 in the ping-pong scratch.
     * Re-tag the descriptor as BF16/BF16/F32/F32 so the AMX inner kernel (tile compute
     * instruction selection, datatype_size_in, K-blocking, mask widths, ...) uses the
     * BF16 codepaths uniformly. The converter dispatch sites still distinguish the
     * F32->BF16 path via i_micro_kernel_config->fp32_via_bf16_sw_pipeline. */
    LIBXSMM_GEMM_SET_DESC_DATATYPE(LIBXSMM_DATATYPE_BF16, LIBXSMM_DATATYPE_BF16, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, l_xgemm_desc->datatype);
    /* AMX BF16 path requires K%2==0. For odd K, pad descriptor K by 1; converters
     * will read only the real K-1 source rows of the last K-pair and zero-fill the
     * extra padded BF16 row so the tdpbf16ps result is unchanged. */
    if ( (l_xgemm_desc->k % 2) != 0 ) {
      l_fp32_via_bf16_k_pad = 1;
      l_xgemm_desc->k += 1;
    }
  }

  /* Pre-DMR AMX has no FP8 tile op: instead of staging BF16 copies of A/B on the stack, upconvert
   * FP8 -> BF16 per BR block in the SW pipeline (A like the Abf8_Bbf16 path, B like the B-transform
   * path) and run a plain BF16 (GNR BF8xBF8: F16) AMX GEMM on the scratch tiles. */
  if ( ((bf8_gemm_via_stack_alloc_tensors > 0) || (hf8_gemm_via_stack_alloc_tensors > 0)) &&
       (io_generated_code->arch >= LIBXSMM_X86_AVX512_SPR) && (io_generated_code->arch < LIBXSMM_X86_AVX512_DMR) &&
       (LIBXSMM_DATATYPE_F32 == LIBXSMM_GEMM_GETENUM_C_PREC( l_xgemm_desc->datatype )) &&
       ((l_xgemm_desc->flags & (LIBXSMM_GEMM_FLAG_TRANS_A | LIBXSMM_GEMM_FLAG_TRANS_B | LIBXSMM_GEMM_FLAG_VNNI_B | LIBXSMM_GEMM_FLAG_VNNI_C | LIBXSMM_GEMM_FLAG_DECOMPRESS_A_VIA_BITMASK)) == 0) &&
       ((l_xgemm_desc->k % (((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) != 0) ? 4 : 2)) == 0) &&
       (libxsmm_is_runtime_set_lda_gemm( l_xgemm_desc ) == 0) && (libxsmm_is_runtime_set_ldb_gemm( l_xgemm_desc ) == 0) &&
       (libxsmm_is_runtime_set_ldc_gemm( l_xgemm_desc ) == 0) &&
       (l_xgemm_desc->eltw_ap_op == LIBXSMM_MELTW_OPERATION_NONE) && (l_xgemm_desc->eltw_bp_op == LIBXSMM_MELTW_OPERATION_NONE) &&
       (l_xgemm_desc->eltw_cp_op == LIBXSMM_MELTW_OPERATION_NONE) &&
       (libxsmm_gemm_descriptor_get_meltw_operation( l_xgemm_desc ) == LIBXSMM_MELTW_OPERATION_NONE) ) {
    l_fp8_via_bf16_sw_pipeline = 1;
    bf8_gemm_via_stack_alloc_tensors = 0;
    hf8_gemm_via_stack_alloc_tensors = 0;
    l_avnni_gemm_sw_pipeline = 1;
    /* GNR has AMX-FP16: BF8 (1/5/2) -> F16 (1/5/10) is a plain zero-extension, no LUT needed */
    if ((io_generated_code->arch >= LIBXSMM_X86_AVX512_GNR) &&
        (LIBXSMM_DATATYPE_BF8 == LIBXSMM_GEMM_GETENUM_A_PREC_RAW( l_xgemm_desc->datatype )) &&
        (LIBXSMM_DATATYPE_BF8 == LIBXSMM_GEMM_GETENUM_B_PREC_RAW( l_xgemm_desc->datatype ))) {
      l_fp8_via_f16 = 1;
      LIBXSMM_GEMM_SET_DESC_DATATYPE(LIBXSMM_DATATYPE_F16, LIBXSMM_DATATYPE_F16, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, l_xgemm_desc->datatype);
    } else {
      LIBXSMM_GEMM_SET_DESC_DATATYPE(LIBXSMM_DATATYPE_BF16, LIBXSMM_DATATYPE_BF16, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, l_xgemm_desc->datatype);
    }
  }

  /* Adjust descriptor to perform GEMM with BF16 inputs and F32 output */
  if ((bf8_gemm_via_stack_alloc_tensors > 0) || (hf8_gemm_via_stack_alloc_tensors > 0) ) {
    if (!( (((LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG & l_xgemm_desc->flags) == 0) && ((LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG & l_xgemm_desc->flags) == 0)) ||
        (((LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG & l_xgemm_desc->flags) != 0) && ((LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG & l_xgemm_desc->flags) != 0))     )){
      return;
    }
    /* 8-bit AMX path: when TRANS_A or TRANS_B is requested we always emit BF16 intermediates on stack,
     * so disable the GNR F16 fast-path (which would not match the BF16 stack tensors). */
    if ((io_generated_code->arch >= LIBXSMM_X86_AVX512_GNR) && (bf8_gemm_via_stack_alloc_tensors > 0) && (l_is_mixed_fp8 == 0) && ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0)
        && ((l_xgemm_desc->flags & (LIBXSMM_GEMM_FLAG_TRANS_A | LIBXSMM_GEMM_FLAG_TRANS_B)) == 0)) {
      LIBXSMM_GEMM_SET_DESC_DATATYPE(LIBXSMM_DATATYPE_F16, LIBXSMM_DATATYPE_F16, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, l_xgemm_desc->datatype);
    } else {
      LIBXSMM_GEMM_SET_DESC_DATATYPE(LIBXSMM_DATATYPE_BF16, LIBXSMM_DATATYPE_BF16, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, l_xgemm_desc->datatype);
    }
    l_xgemm_desc->lda = l_xgemm_desc->m;
    l_xgemm_desc->k = i_xgemm_desc->k;
    l_xgemm_desc->ldb = l_xgemm_desc->k;
    if ((bf8_output_gemm > 0) || (hf8_output_gemm > 0)) {
      l_xgemm_desc->ldc = l_xgemm_desc->m;
    }
    /* The custom BF8->F16 preproc only knows about flat A/B layouts; do not use it for TRANS_A / TRANS_B.
     * It also hardcodes the BF8 (E5M2) LUT, so it must not be used for mixed A/B FP8. */
    if ((bf8_gemm_via_stack_alloc_tensors > 0) && (l_is_mixed_fp8 == 0) && ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0)
        && ((l_xgemm_desc->flags & (LIBXSMM_GEMM_FLAG_TRANS_A | LIBXSMM_GEMM_FLAG_TRANS_B)) == 0)) {
      l_use_custom_bf8_preproc = 1;
    } else {
      l_use_custom_bf8_preproc = 0;
    }
    l_xgemm_desc->flags |= LIBXSMM_GEMM_FLAG_VNNI_A;
  }

  /* @TODO check if we can make this smarter and don't need two times the same if */
  if ( (l_avnni_gemm_sw_pipeline != 0) || (l_atvnni_gemm_stack_alloc_tensors != 0) || (l_avnni_btrans_gemm_stack_alloc_tensors != 0) || (l_atvnni_btrans_gemm_stack_alloc_tensors != 0) || (l_atrans_gemm_sw_pipeline != 0) ) {
    l_xgemm_desc->flags |= LIBXSMM_GEMM_FLAG_VNNI_A;
  }
  if ( (l_atvnni_gemm_stack_alloc_tensors != 0) || (l_atvnni_btrans_gemm_stack_alloc_tensors != 0) || (l_atrans_gemm_sw_pipeline != 0)
       || (((bf8_gemm_via_stack_alloc_tensors != 0) || (hf8_gemm_via_stack_alloc_tensors != 0)) && ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) != 0)) ) {
    l_xgemm_desc->flags = (unsigned int)((unsigned int)(l_xgemm_desc->flags) & (~LIBXSMM_GEMM_FLAG_TRANS_A));
  }
  if ( (l_avnni_btrans_gemm_stack_alloc_tensors != 0) || (l_atvnni_btrans_gemm_stack_alloc_tensors != 0) || (l_btrans_gemm_sw_pipeline != 0)
       || (((bf8_gemm_via_stack_alloc_tensors != 0) || (hf8_gemm_via_stack_alloc_tensors != 0)) && ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) != 0)) ) {
    l_xgemm_desc->flags = (unsigned int)((unsigned int)(l_xgemm_desc->flags) & (~LIBXSMM_GEMM_FLAG_TRANS_B));
  }
  if ( l_bvnni_btrans_gemm_stack_alloc_tensors != 0 ) {
    l_xgemm_desc->flags = (unsigned int)((unsigned int)(l_xgemm_desc->flags) & (~(LIBXSMM_GEMM_FLAG_TRANS_B | LIBXSMM_GEMM_FLAG_VNNI_B)));
  }

  /* define the micro kernel code gen properties */
  libxsmm_generator_gemm_init_micro_kernel_config( &l_micro_kernel_config, io_generated_code->arch, l_xgemm_desc, 0 );
  l_micro_kernel_config.enforce_Mx1_amx_tile_blocking = l_enforce_Mx1_amx_tile_blocking;
  l_micro_kernel_config.use_custom_bf8_preproc = l_use_custom_bf8_preproc;

  /* handle A VNNI on stack */
  if ( l_avnni_gemm_sw_pipeline != 0 ) {
    l_micro_kernel_config.avnni_gemm_sw_pipeline = 1;
  }
  if ( l_btrans_gemm_sw_pipeline != 0 ) {
    l_micro_kernel_config.btrans_gemm_sw_pipeline = 1;
    ldb_adjustment = 1;
  }
  if ( l_atrans_gemm_sw_pipeline != 0 ) {
    l_micro_kernel_config.atrans_gemm_sw_pipeline = 1;
  }
  if ( l_fp32_via_bf16_sw_pipeline != 0 ) {
    l_micro_kernel_config.fp32_via_bf16_sw_pipeline = 1;
  }
  if ( l_fp32_to_bf16_b_sw_pipeline != 0 ) {
    l_micro_kernel_config.fp32_to_bf16_b_sw_pipeline = 1;
  }
  if ( l_fp32_via_bf16_k_pad != 0 ) {
    l_micro_kernel_config.fp32_via_bf16_k_pad = 1;
  }
  if ( l_fp8_via_bf16_sw_pipeline != 0 ) {
    l_micro_kernel_config.fp8_via_bf16_sw_pipeline = 1;
    l_micro_kernel_config.fp8_via_bf16_a_vnni4 = ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) != 0) ? 1 : 0;
    l_micro_kernel_config.fp8_via_bf16_a_dtype = (unsigned int)LIBXSMM_GEMM_GETENUM_A_PREC_RAW( i_xgemm_desc->datatype );
    l_micro_kernel_config.fp8_via_bf16_b_dtype = (unsigned int)LIBXSMM_GEMM_GETENUM_B_PREC_RAW( i_xgemm_desc->datatype );
    l_micro_kernel_config.fp8_via_f16 = l_fp8_via_f16;
  }
  /* When the F32->BF16 SW pipeline is used with TRANS_A, we override the
   * descriptor's lda to M so the AMX BF16 kernel reads the M-strided VNNI2
   * scratch buffer correctly. Stash the original lda (= K for TN) so the
   * converter can use it. */
  l_micro_kernel_config.fp32_via_bf16_original_lda = i_xgemm_desc->lda;
  if ( (l_atrans_gemm_sw_pipeline != 0) && (l_fp32_via_bf16_sw_pipeline != 0) ) {
    l_xgemm_desc->lda = l_xgemm_desc->m;
  }
  if ( l_atvnni_gemm_stack_alloc_tensors != 0 ) {
    l_xgemm_desc->lda = l_xgemm_desc->m;
    l_micro_kernel_config.atvnni_gemm_stack_alloc_tensors = 1;
  }
  if ( l_avnni_btrans_gemm_stack_alloc_tensors != 0 ) {
    l_xgemm_desc->lda = l_xgemm_desc->m;
    l_xgemm_desc->ldb = l_xgemm_desc->k;
    l_micro_kernel_config.avnni_btrans_gemm_stack_alloc_tensors = 1;
  }
  if ( l_atvnni_btrans_gemm_stack_alloc_tensors != 0 ) {
    l_xgemm_desc->lda = l_xgemm_desc->m;
    l_xgemm_desc->ldb = l_xgemm_desc->k;
    l_micro_kernel_config.atvnni_btrans_gemm_stack_alloc_tensors = 1;
  }
  if ( l_bvnni_btrans_gemm_stack_alloc_tensors != 0 ) {
    l_xgemm_desc->ldb = l_xgemm_desc->k;
    l_micro_kernel_config.bvnni_btrans_gemm_stack_alloc_tensors = 1;
  }

  /* First stamp out a nice GEMM and the if need be take care of remainder handling */
  if ((l_xgemm_desc->m % 16 == 0) || (l_xgemm_desc->m <= 32) || (l_enforce_Mx1_amx_tile_blocking > 0)) {
    if ((l_enforce_Mx1_amx_tile_blocking > 0) && (l_xgemm_desc->m > 32)) {
      if ( (l_xgemm_desc->m % 16 == 0) || (l_xgemm_desc->m % 32 == 0) || (l_xgemm_desc->m % 48 == 0) || (l_xgemm_desc->m % 64 == 0) || (l_xgemm_desc->m <= 64) ) {
        n_gemm_code_blocks = 1;
      } else {
        m0 = l_xgemm_desc->m - (l_xgemm_desc->m % 64);
        m1 = l_xgemm_desc->m - m0;
        l_xgemm_desc->m = m0;
        n_gemm_code_blocks = 2;
      }
    } else {
      n_gemm_code_blocks = 1;
    }
  } else {
    /* Need to stamp out a remainder handling gemm */
    m0 = l_xgemm_desc->m - (l_xgemm_desc->m % 32);
    m1 = l_xgemm_desc->m - m0;
    l_xgemm_desc->m = m0;
    n_gemm_code_blocks = 2;
  }

  /* If A^T and the A tiles are not square, then fallback to 1xN tile blocking*/
  if ( ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) > 0) && (io_generated_code->arch >= LIBXSMM_X86_AVX512_DMR) && (l_atrans_gemm_sw_pipeline == 0) ) {
    /* Find K blocking */
    unsigned int k_blocking = 32;
    unsigned int l_k_pack_factor = libxsmm_cpuid_dot_pack_factor( (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype) );
    if (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) || LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) ) {
      k_blocking = 32;
    } else if (LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) || LIBXSMM_DATATYPE_BF8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) {
      k_blocking = 64;
    } else {
      /* should not happen */
      k_blocking = 1; /* surpress div by zero in following while loop */
    }
    while (i_xgemm_desc->k % k_blocking != 0) {
      k_blocking -= l_k_pack_factor;
    }
    if ((((i_xgemm_desc->m % 32 == 0) && (k_blocking == 32)) || (i_xgemm_desc->m % 16 == 0) || (i_xgemm_desc->m <= 16)) ||
        (i_xgemm_desc->m % 32 == 0 && k_blocking == 64)){
      /* All good */
      /* In this case we can allow 2x2 tileblocking or a 1x2 tileblocking with */
    } else {
      m0 = i_xgemm_desc->m - (i_xgemm_desc->m % 16);
      m1 = i_xgemm_desc->m - m0;
      l_xgemm_desc->m = m0;
      n_gemm_code_blocks = 2;
    }
  }

  /* Here compute the 2D blocking info based on the M and N values */
  libxsmm_generator_gemm_init_micro_kernel_config_tileblocking(l_xgemm_desc, &l_micro_kernel_config, m_blocking_info, n_blocking_info, & tile_config );

  /* Setup stack frame... */
  l_micro_kernel_config.n_gemm_code_blocks = n_gemm_code_blocks;
  l_micro_kernel_config.m_tiles = m_blocking_info[0].tiles;
  l_micro_kernel_config.n_tiles = n_blocking_info[0].tiles;
  l_micro_kernel_config.m_blocking_info[0] = m_blocking_info[0];
  l_micro_kernel_config.m_blocking_info[1] = m_blocking_info[1];

  /* implementing load from struct */
  if ( (((LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG & l_xgemm_desc->flags) == 0) && ((LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG & l_xgemm_desc->flags) == 0)) ||
       (((LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG & l_xgemm_desc->flags) != 0) && ((LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG & l_xgemm_desc->flags) != 0))) {
    if ( ((LIBXSMM_GEMM_FLAG_USE_XGEMM_ABI & l_xgemm_desc->flags) == LIBXSMM_GEMM_FLAG_USE_XGEMM_ABI) ||
         ((LIBXSMM_GEMM_FLAG_USE_XGEMM_EXT_ABI & l_xgemm_desc->flags) == LIBXSMM_GEMM_FLAG_USE_XGEMM_EXT_ABI) ) {
      int l_offset_ptr_a = (int)sizeof(libxsmm_matrix_op_arg);
      int l_offset_ptr_b = (int)(sizeof(libxsmm_matrix_op_arg) + sizeof(libxsmm_matrix_arg));
      int l_offset_ptr_c = (int)(sizeof(libxsmm_matrix_op_arg) + 2*sizeof(libxsmm_matrix_arg));

      /* RDI holds the pointer to the struct, so lets first move this one into R15 */
      libxsmm_x86_instruction_alu_reg( io_generated_code, LIBXSMM_X86_INSTR_MOVQ, i_gp_reg_mapping->gp_reg_param_struct, i_gp_reg_mapping->gp_reg_help_1 );
      /* A pointer */
      libxsmm_x86_instruction_alu_mem( io_generated_code, l_micro_kernel_config.alu_mov_instruction,
                                       i_gp_reg_mapping->gp_reg_help_1, LIBXSMM_X86_GP_REG_UNDEF, 0, l_offset_ptr_a, LIBXSMM_X86_GP_REG_RDI, 0 );
      if (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_DECOMPRESS_A_VIA_BITMASK) {
        libxsmm_x86_instruction_alu_mem( io_generated_code, l_micro_kernel_config.alu_mov_instruction,
                                         i_gp_reg_mapping->gp_reg_help_1, LIBXSMM_X86_GP_REG_UNDEF, 0, l_offset_ptr_a + LIBXSMM_MATRIX_ARG_OFFSET(secondary), i_gp_reg_mapping->gp_reg_bitmap_a, 0 );
      }
      /* B pointer */
      libxsmm_x86_instruction_alu_mem( io_generated_code, l_micro_kernel_config.alu_mov_instruction,
                                       i_gp_reg_mapping->gp_reg_help_1, LIBXSMM_X86_GP_REG_UNDEF, 0, l_offset_ptr_b, LIBXSMM_X86_GP_REG_RSI, 0 );
      /* C pointer */
      libxsmm_x86_instruction_alu_mem( io_generated_code, l_micro_kernel_config.alu_mov_instruction,
                                       i_gp_reg_mapping->gp_reg_help_1, LIBXSMM_X86_GP_REG_UNDEF, 0, l_offset_ptr_c, i_gp_reg_mapping->gp_reg_c, 0 );
      /* batch reduce count & offset arrays*/
      if ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS) || (l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) || (l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_OFFSET)) {
        libxsmm_x86_instruction_alu_mem( io_generated_code, l_micro_kernel_config.alu_mov_instruction,
                                         i_gp_reg_mapping->gp_reg_help_1, LIBXSMM_X86_GP_REG_UNDEF, 0, 16, i_gp_reg_mapping->gp_reg_reduce_count, 0 );
        if ( l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_OFFSET ) {
          libxsmm_x86_instruction_alu_mem( io_generated_code, l_micro_kernel_config.alu_mov_instruction,
              i_gp_reg_mapping->gp_reg_help_1, LIBXSMM_X86_GP_REG_UNDEF, 0, l_offset_ptr_a + LIBXSMM_MATRIX_ARG_OFFSET(secondary), i_gp_reg_mapping->gp_reg_a_offset, 0 );
          libxsmm_x86_instruction_alu_mem( io_generated_code, l_micro_kernel_config.alu_mov_instruction,
              i_gp_reg_mapping->gp_reg_help_1, LIBXSMM_X86_GP_REG_UNDEF, 0, l_offset_ptr_b + LIBXSMM_MATRIX_ARG_OFFSET(secondary), i_gp_reg_mapping->gp_reg_b_offset, 0 );
        }
      }
      if ( (LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( l_xgemm_desc->datatype )) && (LIBXSMM_DATATYPE_F32 == LIBXSMM_GEMM_GETENUM_C_PREC( l_xgemm_desc->datatype )) ) {
        libxsmm_x86_instruction_alu_mem( io_generated_code, l_micro_kernel_config.alu_mov_instruction,
                                         i_gp_reg_mapping->gp_reg_help_1, LIBXSMM_X86_GP_REG_UNDEF, 0, l_offset_ptr_c + LIBXSMM_MATRIX_ARG_OFFSET(tertiary), i_gp_reg_mapping->gp_reg_scf, 0 );
      }
      if (l_is_Amxfp4_Bbf16_gemm > 0) {
        libxsmm_x86_instruction_alu_mem( io_generated_code, l_micro_kernel_config.alu_mov_instruction,
                                         i_gp_reg_mapping->gp_reg_help_1, LIBXSMM_X86_GP_REG_UNDEF, 0, l_offset_ptr_a + LIBXSMM_MATRIX_ARG_OFFSET(tertiary), i_gp_reg_mapping->gp_reg_scf, 0 );
      }
    }
  }

  /* Adjusting descriptor for bf8 emulation */
  if ((bf8_gemm_via_stack_alloc_tensors > 0) || (hf8_gemm_via_stack_alloc_tensors > 0)) {
    l_xgemm_desc->k = i_xgemm_desc->k;
    l_xgemm_desc->ldb = l_xgemm_desc->k;
    l_xgemm_desc->m =  i_xgemm_desc->m;
    l_xgemm_desc->flags |= LIBXSMM_GEMM_FLAG_VNNI_A;
  }

  if ( ((LIBXSMM_GEMM_FLAG_USE_XGEMM_ABI & l_xgemm_desc->flags) == LIBXSMM_GEMM_FLAG_USE_XGEMM_ABI) ||
       ((LIBXSMM_GEMM_FLAG_USE_XGEMM_EXT_ABI & l_xgemm_desc->flags) == LIBXSMM_GEMM_FLAG_USE_XGEMM_EXT_ABI) ) {
    libxsmm_generator_gemm_setup_fusion_microkernel_properties(l_xgemm_desc, &l_micro_kernel_config );
  } else {
    /* AMX kernels are supported only under the new abi */
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_ILLEGAL_ABI );
  }

  l_micro_kernel_config.bf8_gemm_via_stack_alloc_tensors = bf8_gemm_via_stack_alloc_tensors;
  l_micro_kernel_config.hf8_gemm_via_stack_alloc_tensors = hf8_gemm_via_stack_alloc_tensors;

  if ( ( l_atvnni_gemm_stack_alloc_tensors != 0 ) || ( l_avnni_btrans_gemm_stack_alloc_tensors != 0 ) || ( l_atvnni_btrans_gemm_stack_alloc_tensors != 0 ) || ( l_bvnni_btrans_gemm_stack_alloc_tensors != 0 ) ) {
    l_save_m = l_xgemm_desc->m;
    l_save_n = l_xgemm_desc->n;
    l_save_k = l_xgemm_desc->k;
    l_xgemm_desc->m = i_xgemm_desc->m;
    l_xgemm_desc->n = i_xgemm_desc->n;
    l_xgemm_desc->k = i_xgemm_desc->k;
  }

  if ( (((LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG & l_xgemm_desc->flags) == 0) && ((LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG & l_xgemm_desc->flags) == 0)) ||
      (((LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG & l_xgemm_desc->flags) != 0) && ((LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG & l_xgemm_desc->flags) != 0))     ) {
    libxsmm_generator_gemm_amx_setup_late_C( io_generated_code, l_xgemm_desc, &l_micro_kernel_config );
    libxsmm_generator_gemm_setup_stack_frame( io_generated_code, l_xgemm_desc, i_gp_reg_mapping, &l_micro_kernel_config);
  }

  if ( ( l_atvnni_gemm_stack_alloc_tensors != 0 ) || ( l_avnni_btrans_gemm_stack_alloc_tensors != 0 ) || ( l_atvnni_btrans_gemm_stack_alloc_tensors != 0 ) ) {
    if ( (((LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG & l_xgemm_desc->flags) == 0) && ((LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG & l_xgemm_desc->flags) == 0)) ||
        (((LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG & l_xgemm_desc->flags) != 0) && ((LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG & l_xgemm_desc->flags) != 0))     ) {
      libxsmm_generator_gemm_setup_A_vnni_or_trans_B_vnni_or_trans_tensor_to_stack( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, &l_micro_kernel_config, l_xgemm_desc, i_xgemm_desc, (libxsmm_datatype) LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ), 1);
    }
  }

  if ( l_bvnni_btrans_gemm_stack_alloc_tensors != 0 ) {
    if ( (((LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG & l_xgemm_desc->flags) == 0) && ((LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG & l_xgemm_desc->flags) == 0)) ||
        (((LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG & l_xgemm_desc->flags) != 0) && ((LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG & l_xgemm_desc->flags) != 0))     ) {
      libxsmm_generator_gemm_setup_B_vnni2t_to_norm_into_stack( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, &l_micro_kernel_config, l_xgemm_desc, i_xgemm_desc, (libxsmm_datatype) LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ), 1);
    }
  }

  if ( ( l_atvnni_gemm_stack_alloc_tensors != 0 ) || ( l_avnni_btrans_gemm_stack_alloc_tensors != 0 ) || ( l_atvnni_btrans_gemm_stack_alloc_tensors != 0 ) || ( l_bvnni_btrans_gemm_stack_alloc_tensors != 0 ) ) {
    l_xgemm_desc->m = l_save_m;
    l_xgemm_desc->n = l_save_n;
    l_xgemm_desc->k = l_save_k;
  }

  if (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_DECOMPRESS_A_VIA_BITMASK) {
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, &l_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_GEMM_SCRATCH_PTR, i_gp_reg_mapping->gp_reg_decompressed_a );
  }

  /* Copy A/B/C to stack in case of emulating BF8 on amx stack */
  if ((bf8_gemm_via_stack_alloc_tensors > 0) || (hf8_gemm_via_stack_alloc_tensors > 0)) {
    if ( l_micro_kernel_config.fused_relu > 0 ) {
      l_defer_relu_bitmask_compute = 1;
      l_micro_kernel_config.fused_relu = 0;
    }
    if (l_micro_kernel_config.vnni_format_C > 0) {
      l_defer_c_vnni_format = 1;
      l_micro_kernel_config.vnni_format_C = 0;
    }
    libxsmm_generator_gemm_setup_f8_ABC_tensors_to_stack_for_amx(io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, &l_micro_kernel_config, l_xgemm_desc, i_xgemm_desc, (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_A_PREC_RAW( i_xgemm_desc->datatype ) );
  }

  if ( (((LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG & l_xgemm_desc->flags) == 0) && ((LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG & l_xgemm_desc->flags) == 0)) ||
      (((LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG & l_xgemm_desc->flags) != 0) && ((LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG & l_xgemm_desc->flags) != 0))     ) {
    libxsmm_generator_gemm_amx_setup_fusion_infra( io_generated_code, l_xgemm_desc, i_gp_reg_mapping, &l_micro_kernel_config );
    libxsmm_generator_gemm_amx_setup_masking_infra( io_generated_code, &l_micro_kernel_config );
    if (l_is_Abf8_Bbf16_gemm > 0 || l_is_Abf8_Bf16_gemm > 0 || l_is_Ahf8_Bbf16_gemm > 0 || l_is_Amxfp4_Bbf16_gemm > 0 || l_micro_kernel_config.avnni_gemm_sw_pipeline > 0 || l_micro_kernel_config.btrans_gemm_sw_pipeline > 0 ) {
      if (l_micro_kernel_config.avnni_gemm_sw_pipeline > 0 || l_micro_kernel_config.btrans_gemm_sw_pipeline > 0) {
        libxsmm_generator_gemm_amx_setup_masking_infra_lp_cvt( io_generated_code, &l_micro_kernel_config, m_blocking_info[0].blocking, (libxsmm_datatype)((libxsmm_x86_is_mixed_fp8_gemm( l_xgemm_desc ) != 0) ? LIBXSMM_GEMM_GETENUM_A_PREC_RAW( l_xgemm_desc->datatype ) : LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( l_xgemm_desc->datatype )));
      } else {
        libxsmm_generator_gemm_amx_setup_masking_infra_lp_cvt( io_generated_code, &l_micro_kernel_config, m_blocking_info[0].blocking, LIBXSMM_DATATYPE_BF16);
      }
    }
  }

  if ((((LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG & l_xgemm_desc->flags) != 0) && ((LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG & l_xgemm_desc->flags) == 0)) ||
      (((LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG & l_xgemm_desc->flags) == 0) && ((LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG & l_xgemm_desc->flags) == 0)) ||
      (n_gemm_code_blocks > 1) || (bf8_gemm_via_stack_alloc_tensors > 0) || (hf8_gemm_via_stack_alloc_tensors > 0) ) {
    libxsmm_x86_instruction_tile_control( io_generated_code,
        0,
        l_micro_kernel_config.instruction_set,
        LIBXSMM_X86_INSTR_LDTILECFG,
        LIBXSMM_X86_GP_REG_UNDEF,
        0,
        &tile_config );
  }

  if ( (((LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG & l_xgemm_desc->flags) == 0) && ((LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG & l_xgemm_desc->flags) == 0)) ||
      (((LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG & l_xgemm_desc->flags) != 0) && ((LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG & l_xgemm_desc->flags) != 0))     ) {
    /* Set the LD registers for A and B matrices */
    if ( libxsmm_is_runtime_set_lda_gemm( i_xgemm_desc ) != 0 ) {
      libxsmm_generator_gemm_getval_stack_var( io_generated_code, &l_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_LDA_VAL, i_gp_reg_mapping->gp_reg_lda );
    } else {
      libxsmm_x86_instruction_alu_imm(io_generated_code, l_micro_kernel_config.alu_mov_instruction, i_gp_reg_mapping->gp_reg_lda, ((long long)l_xgemm_desc->lda * 4)/4);
    }
    if ( libxsmm_is_runtime_set_ldb_gemm( i_xgemm_desc ) != 0 ) {
      libxsmm_generator_gemm_getval_stack_var( io_generated_code, &l_micro_kernel_config,
                                               LIBXSMM_GEMM_STACK_VAR_LDB_VAL, i_gp_reg_mapping->gp_reg_ldb );
      libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_ldb,
                                       (long long)ldb_adjustment * l_micro_kernel_config.datatype_size_in2);
      libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_SARQ, i_gp_reg_mapping->gp_reg_ldb, 2);
    } else {
      libxsmm_x86_instruction_alu_imm(io_generated_code, l_micro_kernel_config.alu_mov_instruction, i_gp_reg_mapping->gp_reg_ldb, ((long long)(((l_micro_kernel_config.fp32_to_bf16_b_sw_pipeline > 0) || (l_micro_kernel_config.fp8_via_bf16_sw_pipeline > 0)) ? l_xgemm_desc->k : l_xgemm_desc->ldb) * ldb_adjustment * l_micro_kernel_config.datatype_size_in2/*l_micro_kernel_config.datatype_size*/)/4);
    }
    if ( libxsmm_is_runtime_set_ldc_gemm( i_xgemm_desc ) != 0 ) {
      libxsmm_generator_gemm_getval_stack_var( io_generated_code, &l_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_LDC_VAL, i_gp_reg_mapping->gp_reg_ldc );
    } else {
      libxsmm_x86_instruction_alu_imm(io_generated_code, l_micro_kernel_config.alu_mov_instruction, i_gp_reg_mapping->gp_reg_ldc, ((long long)l_xgemm_desc->ldc * 4)/4);
    }

    /* Load the actual batch-reduce trip count */
    if ((l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS) || (l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_OFFSET) || (l_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE)) {
      libxsmm_x86_instruction_alu_mem( io_generated_code,
          l_micro_kernel_config.alu_mov_instruction,
          i_gp_reg_mapping->gp_reg_reduce_count,
          LIBXSMM_X86_GP_REG_UNDEF, 0,
          0,
          i_gp_reg_mapping->gp_reg_reduce_count,
          0 );
    }

    libxsmm_generator_gemm_amx_kernel_nloop(io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, &l_micro_kernel_config, l_xgemm_desc, n_blocking_info, m_blocking_info);
  }

  if (n_gemm_code_blocks > 1) {
    l_xgemm_desc->m = m1;
    l_micro_kernel_config.m_remainder  = 0;

    /* Adjust descriptor in case of emulating BF8 on amx stack */
    if ((bf8_gemm_via_stack_alloc_tensors > 0) || (hf8_gemm_via_stack_alloc_tensors > 0)) {
      l_xgemm_desc->k = i_xgemm_desc->k;
      l_xgemm_desc->ldb = l_xgemm_desc->k;
      l_xgemm_desc->flags |= LIBXSMM_GEMM_FLAG_VNNI_A;
    }

    /* Here compute the 2D blocking info based on the M and N values */
    libxsmm_generator_gemm_init_micro_kernel_config_tileblocking(l_xgemm_desc, &l_micro_kernel_config, m_blocking_info, n_blocking_info, &tile_config );
    l_micro_kernel_config.m_blocking_info[0] = m_blocking_info[0];
    l_micro_kernel_config.m_blocking_info[1] = m_blocking_info[1];
    if ( (((LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG & l_xgemm_desc->flags) == 0) && ((LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG & l_xgemm_desc->flags) == 0)) ||
        (((LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG & l_xgemm_desc->flags) != 0) && ((LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG & l_xgemm_desc->flags) != 0))     ) {
      libxsmm_generator_gemm_amx_setup_masking_infra( io_generated_code, &l_micro_kernel_config );
      if (l_is_Abf8_Bbf16_gemm > 0 || l_is_Abf8_Bf16_gemm > 0 || l_is_Ahf8_Bbf16_gemm > 0 || l_is_Amxfp4_Bbf16_gemm > 0 || l_micro_kernel_config.avnni_gemm_sw_pipeline > 0 || l_micro_kernel_config.btrans_gemm_sw_pipeline > 0) {
        int recycled_masks = 0;
        /* Recycle reserved mask if need be */
        if (l_micro_kernel_config.reserved_mask_regs == 8) {
          l_micro_kernel_config.reserved_mask_regs = LIBXSMM_MAX(0, l_micro_kernel_config.reserved_mask_regs - 3);
          recycled_masks = 1;
        }
        if (l_micro_kernel_config.avnni_gemm_sw_pipeline > 0 || l_micro_kernel_config.btrans_gemm_sw_pipeline > 0) {
          libxsmm_generator_gemm_amx_setup_masking_infra_lp_cvt(io_generated_code, &l_micro_kernel_config, m_blocking_info[0].blocking, (libxsmm_datatype)((libxsmm_x86_is_mixed_fp8_gemm( l_xgemm_desc ) != 0) ? LIBXSMM_GEMM_GETENUM_A_PREC_RAW( l_xgemm_desc->datatype ) : LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( l_xgemm_desc->datatype )));
        } else {
          libxsmm_generator_gemm_amx_setup_masking_infra_lp_cvt( io_generated_code, &l_micro_kernel_config, m_blocking_info[0].blocking, LIBXSMM_DATATYPE_BF16);
        }
        if (recycled_masks == 1) {
          l_micro_kernel_config.reserved_mask_regs = 8;
        }
      }
    }

    libxsmm_x86_instruction_tile_control( io_generated_code,
        0,
        l_micro_kernel_config.instruction_set,
        LIBXSMM_X86_INSTR_LDTILECFG,
        LIBXSMM_X86_GP_REG_UNDEF,
        0,
        &tile_config );

    if ( (((LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG & l_xgemm_desc->flags) == 0) && ((LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG & l_xgemm_desc->flags) == 0)) ||
      (((LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG & l_xgemm_desc->flags) != 0) && ((LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG & l_xgemm_desc->flags) != 0))     ) {

      if (l_micro_kernel_config.n_loop_exists > 0) {
        /* We should adjust n advancements in C/B etc. Also advance by M since all M adjustments have been revoked by the n loop footer */
        libxsmm_generator_gemm_amx_adjust_n_advancement(io_generated_code, io_loop_label_tracker, l_xgemm_desc, i_gp_reg_mapping, &l_micro_kernel_config, (libxsmm_blasint)l_xgemm_desc->n * -1 );
        libxsmm_generator_gemm_amx_adjust_m_advancement(io_generated_code, io_loop_label_tracker, l_xgemm_desc, i_gp_reg_mapping, &l_micro_kernel_config, m0 );
      } else if (l_micro_kernel_config.m_loop_exists == 0) {
        /* We should advance by M since no advancements have been made */
        libxsmm_generator_gemm_amx_adjust_m_advancement(io_generated_code, io_loop_label_tracker, l_xgemm_desc, i_gp_reg_mapping, &l_micro_kernel_config, m0 );
      } else {
        /* Nothing should be done since the M loop exists and has made the proper advancements in the M direction */
      }
      if ( libxsmm_is_runtime_set_lda_gemm( i_xgemm_desc ) != 0 ) {
        libxsmm_generator_gemm_getval_stack_var( io_generated_code, &l_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_LDA_VAL, i_gp_reg_mapping->gp_reg_lda );
      } else {
        libxsmm_x86_instruction_alu_imm(io_generated_code, l_micro_kernel_config.alu_mov_instruction, i_gp_reg_mapping->gp_reg_lda, ((long long)l_xgemm_desc->lda * 4)/4);
      }
      if ( libxsmm_is_runtime_set_ldb_gemm( i_xgemm_desc ) != 0 ) {
        libxsmm_generator_gemm_getval_stack_var( io_generated_code, &l_micro_kernel_config,
                                                 LIBXSMM_GEMM_STACK_VAR_LDB_VAL, i_gp_reg_mapping->gp_reg_ldb );
        libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_ldb,
                                         (long long)ldb_adjustment * l_micro_kernel_config.datatype_size_in2);
        libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_SARQ, i_gp_reg_mapping->gp_reg_ldb, 2);
      } else {
        libxsmm_x86_instruction_alu_imm(io_generated_code, l_micro_kernel_config.alu_mov_instruction, i_gp_reg_mapping->gp_reg_ldb, ((long long)(((l_micro_kernel_config.fp32_to_bf16_b_sw_pipeline > 0) || (l_micro_kernel_config.fp8_via_bf16_sw_pipeline > 0)) ? l_xgemm_desc->k : l_xgemm_desc->ldb) * ldb_adjustment * l_micro_kernel_config.datatype_size_in2/*l_micro_kernel_config.datatype_size*/)/4);
      }
      if ( libxsmm_is_runtime_set_ldc_gemm( i_xgemm_desc ) != 0 ) {
        libxsmm_generator_gemm_getval_stack_var( io_generated_code, &l_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_LDC_VAL, i_gp_reg_mapping->gp_reg_ldc );
      } else {
        libxsmm_x86_instruction_alu_imm(io_generated_code, l_micro_kernel_config.alu_mov_instruction, i_gp_reg_mapping->gp_reg_ldc, ((long long)l_xgemm_desc->ldc * 4)/4);
      }

      libxsmm_generator_gemm_amx_kernel_nloop(io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, &l_micro_kernel_config, l_xgemm_desc, n_blocking_info, m_blocking_info);
    }
  }

  /* Apply eltwise fusion in case of emulating BF8 on amx stack */
  if ((bf8_gemm_via_stack_alloc_tensors > 0) || (hf8_gemm_via_stack_alloc_tensors > 0)) {
    libxsmm_generator_gemm_emit_f8_eltwise_fusion(io_generated_code, io_loop_label_tracker, &l_micro_kernel_config, l_xgemm_desc, i_xgemm_desc, l_defer_c_vnni_format, l_defer_relu_bitmask_compute, (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype ) );
  }

  /* Properly destroy stack frame... */
  if ( (((LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG & l_xgemm_desc->flags) == 0) && ((LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG & l_xgemm_desc->flags) == 0)) ||
      (((LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG & l_xgemm_desc->flags) != 0) && ((LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG & l_xgemm_desc->flags) != 0))     ) {
    libxsmm_generator_gemm_destroy_stack_frame( io_generated_code, l_xgemm_desc, i_gp_reg_mapping, &l_micro_kernel_config );
  }
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_amx_kernel_mloop( libxsmm_generated_code*            io_generated_code,
    libxsmm_loop_label_tracker*        io_loop_label_tracker,
    libxsmm_gp_reg_mapping*            i_gp_reg_mapping,
    libxsmm_micro_kernel_config*       i_micro_kernel_config,
    const libxsmm_gemm_descriptor*     i_xgemm_desc,
    libxsmm_blocking_info_t*           n_blocking_info,
    libxsmm_blocking_info_t*           m_blocking_info ) {

  void (*l_generator_kloop)(libxsmm_generated_code*, libxsmm_loop_label_tracker*, const libxsmm_gp_reg_mapping*, libxsmm_micro_kernel_config*, const libxsmm_gemm_descriptor*,  libxsmm_blocking_info_t*,  libxsmm_blocking_info_t*, long long, long long, unsigned int);
  unsigned int l_m_done = 0;
  unsigned int l_m_count = 0;
  unsigned int l_m_blocking = m_blocking_info[0].blocking;
  unsigned int l_m_block_size = 0;
  unsigned int m_assembly_loop_exists = (l_m_blocking == i_xgemm_desc->m) ? 0 : 1;
  unsigned int n_assembly_loop_exists = (n_blocking_info[0].blocking < (unsigned int)i_xgemm_desc->n) ? 1 : 0;
  unsigned int fully_unroll_k = 1;
  unsigned int DEGENERATE_UNROLLED_BR_LOOP_LABEL_START = 0;
  unsigned int PEELED_2_ITER_LOOP_LABEL_START = 0;
  unsigned int PEELED_UNROLLED_BR_LOOP_LABEL_START = 1;
  unsigned int PEELED_1_ITER_LOOP_LABEL_START = 1;
  unsigned int NON_UNROLLED_BR_LOOP_LABEL_START = 2;
  unsigned int NON_UNROLLED_BR_LOOP_LABEL_END = 3;
  unsigned int LABEL_SKIP_COMPUTE = 4;
  unsigned int i, lm;
  const unsigned int CODE_BLOCK_UNROLLED = 0;
  const unsigned int CODE_BLOCK_DEGENERATE_UNROLLED = 1;
  const unsigned int CODE_BLOCK_PEELED = 2;
  const unsigned int CODE_BLOCK_PEELED_2_ITER = 1;
  const unsigned int CODE_BLOCK_PEELED_1_ITER = 2;
  unsigned int code_block_index = 0;
  long long A_offs = 0, B_offs = 0;
  unsigned int unroll_factor = 1;
  unsigned int peeled_iters = 0;
  int pf_dist = 0;
  unsigned int unroll_hint = i_xgemm_desc->c3;
  const char *const env_pf_dist = getenv("LIBXSMM_X86_AMX_GEMM_PRIMARY_PF_INPUTS_DIST");
  unsigned int l_is_Ai4_Bi8_gemm = libxsmm_x86_is_Ai4_Bi8_gemm(i_xgemm_desc);
  unsigned int l_is_Ai2_Bi8_gemm = libxsmm_x86_is_Ai2_Bi8_gemm(i_xgemm_desc);
  unsigned int l_is_Amxfp4_Bbf16_gemm = libxsmm_x86_is_Ablkscl_Bbf16_gemm(i_xgemm_desc);
  unsigned int l_is_Abf8_Bbf16_gemm = libxsmm_x86_is_Abf8_Bbf16_gemm(i_xgemm_desc);
  unsigned int l_is_Abf8_Bf16_gemm = libxsmm_x86_is_Abf8_Bf16_gemm(i_xgemm_desc);
  unsigned int l_is_Ahf8_Bbf16_gemm = libxsmm_x86_is_Ahf8_Bbf16_gemm(i_xgemm_desc);
  unsigned int l_sw_pipeline_A_preproc = ((l_is_Ai4_Bi8_gemm > 0 || l_is_Ai2_Bi8_gemm > 0 || l_is_Abf8_Bbf16_gemm > 0 || l_is_Abf8_Bf16_gemm > 0 || l_is_Ahf8_Bbf16_gemm > 0 || l_is_Amxfp4_Bbf16_gemm > 0 || i_micro_kernel_config->avnni_gemm_sw_pipeline > 0 || i_micro_kernel_config->atrans_gemm_sw_pipeline > 0) && ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_DECOMPRESS_A_VIA_BITMASK) == 0)) ? 1 : 0;

  libxsmm_jump_label_tracker l_jump_label_tracker;
  unsigned int l_sw_pipeline_B_preproc = ((i_micro_kernel_config->btrans_gemm_sw_pipeline > 0) || (i_micro_kernel_config->fp32_to_bf16_b_sw_pipeline > 0) || (i_micro_kernel_config->fp8_via_bf16_sw_pipeline > 0)) ? 1 : 0;
  unsigned int l_sw_pipeline_panels = (libxsmm_cpuid_x86_amx_gemm_panel_sw_pipeline_granularity() > 0 && i_micro_kernel_config->n_gemm_code_blocks == 1) ? 1 : 0;
  unsigned int l_a_dtype_size_adjusted = (l_is_Abf8_Bbf16_gemm > 0 || l_is_Abf8_Bf16_gemm > 0 || l_is_Ahf8_Bbf16_gemm > 0 || l_is_Amxfp4_Bbf16_gemm > 0) ? 2 : i_micro_kernel_config->datatype_size_in;
  unsigned int l_a_br_scratch_size = i_xgemm_desc->m * i_xgemm_desc->k * l_a_dtype_size_adjusted;
  unsigned int l_b_br_scratch_size = i_xgemm_desc->k*i_micro_kernel_config->n_blocking*i_micro_kernel_config->datatype_size_in2;
  unsigned int l_expand_a_ld_preproc = i_xgemm_desc->m/l_m_blocking;
  unsigned int l_expand_a_m_preproc = libxsmm_cpuid_x86_amx_gemm_panel_sw_pipeline_granularity();

  if (l_sw_pipeline_panels == 0) {
    l_expand_a_m_preproc = 1;
    l_expand_a_ld_preproc = 1;
  }

  if ( 0 == env_pf_dist ) {
  } else {
    pf_dist = atoi(env_pf_dist);
  }
  if (l_sw_pipeline_A_preproc > 0 || l_sw_pipeline_B_preproc > 0) {
    pf_dist = 0;
    unroll_hint = 2;
  }

  libxsmm_reset_jump_label_tracker(&l_jump_label_tracker);
  l_generator_kloop = libxsmm_generator_gemm_amx_kernel_kloop;
  i_micro_kernel_config->B_offs_trans = 0;
  i_micro_kernel_config->loop_label_id = 4;
  i_micro_kernel_config->amx_late_C_label_id = 256;
  i_micro_kernel_config->is_peeled_br_loop = 0;
  i_micro_kernel_config->cur_unroll_factor = unroll_hint;
  i_micro_kernel_config->p_jump_label_tracker = &l_jump_label_tracker;

  /* apply m_blocking */
  while (l_m_done != (unsigned int)i_xgemm_desc->m) {
    l_m_blocking = m_blocking_info[l_m_count].blocking;
    l_m_block_size = m_blocking_info[l_m_count].block_size;
    l_m_done += l_m_block_size;

    if (m_assembly_loop_exists) {
      libxsmm_generator_gemm_header_mloop_amx( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config, l_m_blocking );
    }

    libxsmm_generator_gemm_load_C_amx( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, n_blocking_info, &m_blocking_info[l_m_count] );


    if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS) || (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_OFFSET) || (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE)) {
      if (unroll_hint > 0 && l_sw_pipeline_A_preproc == 0 && l_sw_pipeline_B_preproc == 0) {
        if (i_micro_kernel_config->decompress_A == 1) {
          libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_BRCOUNT, i_gp_reg_mapping->gp_reg_reduce_count );
        }
        /* If c3 > brcount : jump to non-unrolled */
        libxsmm_x86_instruction_alu_imm(io_generated_code, i_micro_kernel_config->alu_cmp_instruction, i_gp_reg_mapping->gp_reg_reduce_count, i_xgemm_desc->c3);
        libxsmm_x86_instruction_jump_to_label(io_generated_code, LIBXSMM_X86_INSTR_JL, NON_UNROLLED_BR_LOOP_LABEL_START, &l_jump_label_tracker);
        /* If pf_dist > brcount : jump to non-unrolled */
        if (pf_dist > 0) {
          libxsmm_x86_instruction_alu_imm(io_generated_code, i_micro_kernel_config->alu_cmp_instruction, i_gp_reg_mapping->gp_reg_reduce_count, pf_dist);
          libxsmm_x86_instruction_jump_to_label(io_generated_code, LIBXSMM_X86_INSTR_JL, NON_UNROLLED_BR_LOOP_LABEL_START, &l_jump_label_tracker);
        }
        peeled_iters = LIBXSMM_MAX( pf_dist, i_xgemm_desc->c3 );
        /* If peeled_iters == brcount : jump to non-unrolled */
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_reduce_loop, 0);
        libxsmm_x86_instruction_alu_imm(io_generated_code, i_micro_kernel_config->alu_cmp_instruction, i_gp_reg_mapping->gp_reg_reduce_count, peeled_iters);
        libxsmm_x86_instruction_jump_to_label(io_generated_code, LIBXSMM_X86_INSTR_JE, PEELED_UNROLLED_BR_LOOP_LABEL_START, &l_jump_label_tracker);

        /* If (brcount - peeled_iter) % c3 != 0 : jump to degenerate unrolled-loop with unroll 1 */
        libxsmm_x86_instruction_push_reg( io_generated_code, LIBXSMM_X86_GP_REG_RDX );
        libxsmm_x86_instruction_push_reg( io_generated_code, LIBXSMM_X86_GP_REG_RAX );
        libxsmm_x86_instruction_push_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_mov_instruction, LIBXSMM_X86_GP_REG_RDX, 0);
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_mov_instruction, LIBXSMM_X86_GP_REG_RSI, i_xgemm_desc->c3);
        libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_reduce_count, LIBXSMM_X86_GP_REG_RAX);
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, LIBXSMM_X86_GP_REG_RAX, peeled_iters);
        libxsmm_x86_instruction_alu_reg( io_generated_code, LIBXSMM_X86_INSTR_IDIVQ, LIBXSMM_X86_GP_REG_UNDEF, LIBXSMM_X86_GP_REG_RSI);
        libxsmm_x86_instruction_alu_imm(io_generated_code, i_micro_kernel_config->alu_cmp_instruction, LIBXSMM_X86_GP_REG_RDX, 0);
        libxsmm_x86_instruction_pop_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
        libxsmm_x86_instruction_pop_reg( io_generated_code, LIBXSMM_X86_GP_REG_RAX );
        libxsmm_x86_instruction_pop_reg( io_generated_code, LIBXSMM_X86_GP_REG_RDX );
        /*  jump to degenerate unrolled-loop with unroll 1*/
        libxsmm_x86_instruction_jump_to_label(io_generated_code, LIBXSMM_X86_INSTR_JNE, DEGENERATE_UNROLLED_BR_LOOP_LABEL_START, &l_jump_label_tracker);

        /* Write the 3 code blocks: 1) UNROLLED by a factor c3 , 2) DEGENERATE_UNROLLED by a factor 1, 3) PEELED_UNROLLED  */
        for (code_block_index = 0; code_block_index < 3; code_block_index++) {
          if (code_block_index == CODE_BLOCK_UNROLLED || code_block_index == CODE_BLOCK_DEGENERATE_UNROLLED) {
            i_micro_kernel_config->is_peeled_br_loop = 0;
            if (code_block_index == CODE_BLOCK_UNROLLED) {
              unroll_factor = i_xgemm_desc->c3;
              i_micro_kernel_config->cur_unroll_factor = unroll_factor;
            }
            if (code_block_index == CODE_BLOCK_DEGENERATE_UNROLLED) {
              libxsmm_x86_instruction_register_jump_label(io_generated_code, DEGENERATE_UNROLLED_BR_LOOP_LABEL_START, &l_jump_label_tracker);
              unroll_factor = 1;
              i_micro_kernel_config->cur_unroll_factor = unroll_factor;
            }
            libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, i_gp_reg_mapping->gp_reg_reduce_count, peeled_iters );
            libxsmm_generator_gemm_header_partially_unrolled_reduceloop_amx( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config );
          }
          if (code_block_index == CODE_BLOCK_PEELED) {
            i_micro_kernel_config->is_peeled_br_loop = 1;
            unroll_factor = peeled_iters;
            i_micro_kernel_config->cur_unroll_factor = unroll_factor;
            libxsmm_x86_instruction_register_jump_label(io_generated_code, PEELED_UNROLLED_BR_LOOP_LABEL_START, &l_jump_label_tracker);
          }
          if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) > 0) {
            libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_reduce_loop, i_gp_reg_mapping->gp_reg_a);
            if ( libxsmm_is_runtime_set_lda_gemm( i_xgemm_desc ) != 0 ) {
              libxsmm_x86_instruction_alu_mem( io_generated_code, LIBXSMM_X86_INSTR_IMULQ, LIBXSMM_X86_GP_REG_RBP, LIBXSMM_X86_GP_REG_UNDEF, 0,
                  libxsmm_generator_gemm_get_rbp_relative_offset(LIBXSMM_GEMM_STACK_VAR_STRIDE_A_VAL), i_gp_reg_mapping->gp_reg_a, 0);
            } else {
              libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_a, i_xgemm_desc->c1);
            }
            libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_a_base, i_gp_reg_mapping->gp_reg_a);
            libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_reduce_loop, i_gp_reg_mapping->gp_reg_b);
            if ( libxsmm_is_runtime_set_ldb_gemm( i_xgemm_desc ) != 0 ) {
              libxsmm_x86_instruction_alu_mem( io_generated_code, LIBXSMM_X86_INSTR_IMULQ, LIBXSMM_X86_GP_REG_RBP, LIBXSMM_X86_GP_REG_UNDEF, 0,
                  libxsmm_generator_gemm_get_rbp_relative_offset(LIBXSMM_GEMM_STACK_VAR_STRIDE_B_VAL), i_gp_reg_mapping->gp_reg_b, 0);
            } else {
              libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_b, i_xgemm_desc->c2);
            }
            libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_b_base, i_gp_reg_mapping->gp_reg_b);
          }

          /* Here is the unrolled loops  */
          for (i = 0; i < unroll_factor; i++) {
            if (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS) {
              /* load to reg_a the proper array based on the reduce loop index */
              libxsmm_x86_instruction_alu_mem( io_generated_code,
                  i_micro_kernel_config->alu_mov_instruction,
                  i_gp_reg_mapping->gp_reg_a_ptrs,
                  i_gp_reg_mapping->gp_reg_reduce_loop, 8,
                  i*8,
                  i_gp_reg_mapping->gp_reg_a,
                  0 );
              /* load to reg_b the proper array based on the reduce loop index */
              libxsmm_x86_instruction_alu_mem( io_generated_code,
                  i_micro_kernel_config->alu_mov_instruction,
                  i_gp_reg_mapping->gp_reg_b_ptrs,
                  i_gp_reg_mapping->gp_reg_reduce_loop, 8,
                  i*8,
                  i_gp_reg_mapping->gp_reg_b,
                  0 );
            } else if (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_OFFSET) {
              /* Calculate to reg_b the proper address based on the reduce loop index */
              libxsmm_x86_instruction_alu_mem( io_generated_code,
                  i_micro_kernel_config->alu_mov_instruction,
                  i_gp_reg_mapping->gp_reg_b_offset,
                  i_gp_reg_mapping->gp_reg_reduce_loop, 8,
                  i*8,
                  i_gp_reg_mapping->gp_reg_b,
                  0 );
              libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_b_base, i_gp_reg_mapping->gp_reg_b);

              /* Calculate to reg_a the proper address based on the reduce loop index */
              libxsmm_x86_instruction_alu_mem( io_generated_code,
                  i_micro_kernel_config->alu_mov_instruction,
                  i_gp_reg_mapping->gp_reg_a_offset,
                  i_gp_reg_mapping->gp_reg_reduce_loop, 8,
                  i*8,
                  i_gp_reg_mapping->gp_reg_a,
                  0 );

              if (i_micro_kernel_config->decompress_A == 1) {
                libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
                libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_a, i_gp_reg_mapping->gp_reg_help_0);
                libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BITMAP_PTR, i_gp_reg_mapping->gp_reg_bitmap_a );
                libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_DECOMPRESS_BUF, i_gp_reg_mapping->gp_reg_decompressed_a);
                libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_help_0, i_micro_kernel_config->sparsity_factor_A);
                libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, i_gp_reg_mapping->gp_reg_decompressed_a);
                libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_SARQ, i_gp_reg_mapping->gp_reg_help_0, 4);
                libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, i_gp_reg_mapping->gp_reg_bitmap_a);
                libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_a_base, i_gp_reg_mapping->gp_reg_a);
                libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
              } else {
                libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_a_base, i_gp_reg_mapping->gp_reg_a);
              }
              i_micro_kernel_config->br_loop_index = i;
            } else if (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) {
              A_offs = i * i_xgemm_desc->c1;
              B_offs = i * i_xgemm_desc->c2;
              if ( libxsmm_is_runtime_set_lda_gemm( i_xgemm_desc ) != 0 ) {
                A_offs = 0;
              }
              if ( libxsmm_is_runtime_set_ldb_gemm( i_xgemm_desc ) != 0 ) {
                B_offs = 0;
              }
              i_micro_kernel_config->B_offs_trans = i * i_micro_kernel_config->stride_b_trans;
              i_micro_kernel_config->br_loop_index = i;
            }
            /* Here is the K loop along with the microkernel */
            l_generator_kloop(io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, n_blocking_info, &m_blocking_info[l_m_count], A_offs, B_offs, 1);
            if (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) {
              if ( libxsmm_is_runtime_set_lda_gemm( i_xgemm_desc ) != 0 ) {
                libxsmm_x86_instruction_alu_mem( io_generated_code, LIBXSMM_X86_INSTR_ADDQ_R_RM, LIBXSMM_X86_GP_REG_RBP, LIBXSMM_X86_GP_REG_UNDEF, 0,
                    libxsmm_generator_gemm_get_rbp_relative_offset(LIBXSMM_GEMM_STACK_VAR_STRIDE_A_VAL), i_gp_reg_mapping->gp_reg_a, 0);
              }
              if ( libxsmm_is_runtime_set_ldb_gemm( i_xgemm_desc ) != 0 ) {
                libxsmm_x86_instruction_alu_mem( io_generated_code, LIBXSMM_X86_INSTR_ADDQ_R_RM, LIBXSMM_X86_GP_REG_RBP, LIBXSMM_X86_GP_REG_UNDEF, 0,
                    libxsmm_generator_gemm_get_rbp_relative_offset(LIBXSMM_GEMM_STACK_VAR_STRIDE_B_VAL), i_gp_reg_mapping->gp_reg_b, 0);
              }
            }
          }

          if ( libxsmm_is_runtime_set_lda_gemm( i_xgemm_desc ) != 0 ) {
            libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
            libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_STRIDE_A_VAL, i_gp_reg_mapping->gp_reg_help_0);
            libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_help_0, unroll_factor);
            libxsmm_x86_instruction_alu_reg( io_generated_code, LIBXSMM_X86_INSTR_SUBQ, i_gp_reg_mapping->gp_reg_a, i_gp_reg_mapping->gp_reg_help_0 );
            libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
          }
          if ( libxsmm_is_runtime_set_ldb_gemm( i_xgemm_desc ) != 0 ) {
            libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
            libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_STRIDE_B_VAL, i_gp_reg_mapping->gp_reg_help_0);
            libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_help_0, unroll_factor);
            libxsmm_x86_instruction_alu_reg( io_generated_code, LIBXSMM_X86_INSTR_SUBQ, i_gp_reg_mapping->gp_reg_b, i_gp_reg_mapping->gp_reg_help_0 );
            libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
          }

          if (code_block_index == CODE_BLOCK_UNROLLED || code_block_index == CODE_BLOCK_DEGENERATE_UNROLLED) {
            /* Close assembly-BRGEMM loop in case we limited unrolling */
            libxsmm_generator_gemm_footer_partially_unrolled_reduceloop_dynamic_amx( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, unroll_factor, i_gp_reg_mapping->gp_reg_reduce_count);
            libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_reduce_count, peeled_iters);
            if (code_block_index == CODE_BLOCK_UNROLLED) {
              libxsmm_x86_instruction_jump_to_label(io_generated_code, LIBXSMM_X86_INSTR_JMP, PEELED_UNROLLED_BR_LOOP_LABEL_START, &l_jump_label_tracker);
            }
          }
          if (code_block_index == CODE_BLOCK_PEELED) {
            if (!((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) > 0 || (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_OFFSET) > 0)) {
              libxsmm_generator_gemm_store_C_amx( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, n_blocking_info, &m_blocking_info[l_m_count] );
            }
            /* Jump after non-unrolled code variant */
            libxsmm_x86_instruction_jump_to_label(io_generated_code, LIBXSMM_X86_INSTR_JMP, NON_UNROLLED_BR_LOOP_LABEL_END, &l_jump_label_tracker);
          }
        }
        i_micro_kernel_config->is_peeled_br_loop = 0;
      } else if (l_sw_pipeline_A_preproc > 0 || l_sw_pipeline_B_preproc > 0) {
        unsigned int l_a_dtype_size = (l_is_Abf8_Bbf16_gemm > 0 || l_is_Abf8_Bf16_gemm > 0 || l_is_Ahf8_Bbf16_gemm > 0 || l_is_Amxfp4_Bbf16_gemm > 0) ? 2 : i_micro_kernel_config->datatype_size_in;
        /* This loop structure enables SW pipelining on AVX512 and AMX instructions (at the BR-iter level) */
        /* If 3 > brcount : jump to non-unrolled */
        libxsmm_x86_instruction_alu_imm(io_generated_code, i_micro_kernel_config->alu_cmp_instruction, i_gp_reg_mapping->gp_reg_reduce_count, unroll_hint + 1);
        libxsmm_x86_instruction_jump_to_label(io_generated_code, LIBXSMM_X86_INSTR_JL, NON_UNROLLED_BR_LOOP_LABEL_START, &l_jump_label_tracker);
        peeled_iters = unroll_hint;
        /* If (brcount - 2) % 2 : save it to stack for future reference */
        libxsmm_x86_instruction_push_reg( io_generated_code, LIBXSMM_X86_GP_REG_RDX );
        libxsmm_x86_instruction_push_reg( io_generated_code, LIBXSMM_X86_GP_REG_RAX );
        libxsmm_x86_instruction_push_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_mov_instruction, LIBXSMM_X86_GP_REG_RDX, 0);
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_mov_instruction, LIBXSMM_X86_GP_REG_RSI, unroll_hint);
        libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_reduce_count, LIBXSMM_X86_GP_REG_RAX);
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, LIBXSMM_X86_GP_REG_RAX, peeled_iters);
        libxsmm_x86_instruction_alu_reg( io_generated_code, LIBXSMM_X86_INSTR_IDIVQ, LIBXSMM_X86_GP_REG_UNDEF, LIBXSMM_X86_GP_REG_RSI);
        libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_AUX_VAR, LIBXSMM_X86_GP_REG_RDX );
        libxsmm_x86_instruction_pop_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
        libxsmm_x86_instruction_pop_reg( io_generated_code, LIBXSMM_X86_GP_REG_RAX );
        libxsmm_x86_instruction_pop_reg( io_generated_code, LIBXSMM_X86_GP_REG_RDX );

        /* Write the 3 code blocks: 1) UNROLLED by a factor of 2, 2) PEELED 2 LAST ITERS 3) PEELED 1 LAST ITER */
        for (code_block_index = 0; code_block_index < 3; code_block_index++) {
          unsigned int l_has_skip_label = 0;
          if (code_block_index == CODE_BLOCK_UNROLLED) {
            unsigned int l_gp_reg_scratch = LIBXSMM_X86_GP_REG_RDX;
            unroll_factor = unroll_hint;
            i_micro_kernel_config->is_peeled_br_loop = 0;
            i_micro_kernel_config->cur_unroll_factor = unroll_factor;

            /* Call decompress to even scratch for first A BR block */
            libxsmm_x86_instruction_push_reg( io_generated_code, l_gp_reg_scratch );
            libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_reduce_loop, 0);

            if (l_sw_pipeline_A_preproc > 0) {
              libxsmm_generator_brgemm_amx_set_gp_reg_a( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, 0 );

              if (l_is_Amxfp4_Bbf16_gemm > 0) {
                libxsmm_x86_instruction_push_reg( io_generated_code, LIBXSMM_X86_GP_REG_RDX );
                libxsmm_generator_brgemm_amx_set_gp_reg_scf( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, LIBXSMM_X86_GP_REG_RDX, 0 );
                libxsmm_x86_instruction_pop_reg( io_generated_code, LIBXSMM_X86_GP_REG_RDX );
              }
              if (l_is_Ai4_Bi8_gemm > 0 && (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_USE_MxK_ZPT) > 0 ) {
                libxsmm_x86_instruction_push_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
                libxsmm_generator_brgemm_amx_set_gp_reg_zpt( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, LIBXSMM_X86_GP_REG_RSI, 0 );
                libxsmm_x86_instruction_pop_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
              }
              libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF1, l_gp_reg_scratch );
              if (l_sw_pipeline_panels > 0) {
                libxsmm_x86_instruction_push_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
                libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF1_OFFSET, LIBXSMM_X86_GP_REG_RSI );
                libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, LIBXSMM_X86_GP_REG_RSI, l_gp_reg_scratch);
                libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, LIBXSMM_X86_GP_REG_RSI, l_a_br_scratch_size);
                libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF1_OFFSET, LIBXSMM_X86_GP_REG_RSI );
                libxsmm_x86_instruction_pop_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
                if (m_assembly_loop_exists > 0 && l_expand_a_m_preproc > 1) {
                  for (lm = 2*l_m_blocking; lm <= i_xgemm_desc->m; lm += l_m_blocking) {
                    if ( (lm-l_m_blocking) % (l_m_blocking * l_expand_a_m_preproc) != 0) {
                      l_has_skip_label = 1;
                      libxsmm_x86_instruction_alu_imm(io_generated_code, i_micro_kernel_config->alu_cmp_instruction, i_gp_reg_mapping->gp_reg_mloop, lm);
                      libxsmm_x86_instruction_jump_to_label(io_generated_code, LIBXSMM_X86_INSTR_JE, LABEL_SKIP_COMPUTE, &l_jump_label_tracker);
                    }
                  }
                }
                if (n_assembly_loop_exists > 0) {
                  l_has_skip_label = 1;
                  libxsmm_x86_instruction_alu_imm(io_generated_code, i_micro_kernel_config->alu_cmp_instruction, i_gp_reg_mapping->gp_reg_nloop, i_micro_kernel_config->n_blocking);
                  libxsmm_x86_instruction_jump_to_label(io_generated_code, LIBXSMM_X86_INSTR_JG, LABEL_SKIP_COMPUTE, &l_jump_label_tracker);
                }
              }

              if (l_is_Ai4_Bi8_gemm > 0) {
                libxsmm_generator_gemm_decompress_KxM_i4_tensor( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                      m_blocking_info[l_m_count].tiles * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc,
                      i_gp_reg_mapping->gp_reg_a,  l_gp_reg_scratch );
              } else if (l_is_Ai2_Bi8_gemm > 0) {
                libxsmm_generator_gemm_decompress_KxM_i2_tensor(io_generated_code, io_loop_label_tracker, i_micro_kernel_config,
                  i_xgemm_desc, m_blocking_info[l_m_count].tiles * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc,
                  i_gp_reg_mapping->gp_reg_a, l_gp_reg_scratch);
              } else if (l_is_Abf8_Bbf16_gemm > 0 || l_is_Ahf8_Bbf16_gemm > 0) {
                libxsmm_generator_gemm_convert_KxM_fp8_to_bf16( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                      m_blocking_info[l_m_count].tiles * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc,
                      i_gp_reg_mapping->gp_reg_a,  l_gp_reg_scratch );
              } else if (l_is_Abf8_Bf16_gemm > 0) {
                libxsmm_generator_gemm_convert_KxM_bf8_to_f16( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                      m_blocking_info[l_m_count].tiles * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc,
                      i_gp_reg_mapping->gp_reg_a,  l_gp_reg_scratch );
              } else if (l_is_Amxfp4_Bbf16_gemm > 0) {
                libxsmm_generator_gemm_decompress_KxM_mxfp4_tensor( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                      m_blocking_info[l_m_count].tiles * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc,
                      i_gp_reg_mapping->gp_reg_a, i_gp_reg_mapping->gp_reg_scf, l_gp_reg_scratch );
              } else if (i_micro_kernel_config->avnni_gemm_sw_pipeline > 0) {
                if (i_micro_kernel_config->fp8_via_bf16_sw_pipeline > 0) {
                  libxsmm_generator_gemm_convert_KxM_fp8_to_bf16_vnni2( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                        m_blocking_info[l_m_count].tiles * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc,
                        i_gp_reg_mapping->gp_reg_a,  l_gp_reg_scratch );
                } else if ((libxsmm_x86_is_fp8_gemm( i_xgemm_desc ) != 0)) {
                  libxsmm_generator_gemm_convert_KxM_bf8_to_vnni4( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                        m_blocking_info[l_m_count].tiles * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc,
                        i_gp_reg_mapping->gp_reg_a,  l_gp_reg_scratch );
                } else if (i_micro_kernel_config->fp32_via_bf16_sw_pipeline > 0) {
                  libxsmm_generator_gemm_convert_KxM_f32_to_bf16_vnni2( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                        m_blocking_info[l_m_count].tiles * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc,
                        i_gp_reg_mapping->gp_reg_a,  l_gp_reg_scratch );
                } else if (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) || LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) {
                  libxsmm_generator_gemm_convert_KxM_bf16_to_vnni2( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                        m_blocking_info[l_m_count].tiles * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc,
                        i_gp_reg_mapping->gp_reg_a,  l_gp_reg_scratch );
                }
              } else if (i_micro_kernel_config->atrans_gemm_sw_pipeline > 0) {
                if (i_micro_kernel_config->fp32_via_bf16_sw_pipeline > 0) {
                  libxsmm_generator_gemm_trans_MxK_32bit( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                        l_m_blocking * l_expand_a_m_preproc, i_xgemm_desc->k, i_micro_kernel_config->fp32_via_bf16_original_lda, l_m_blocking * l_expand_a_ld_preproc,
                        i_gp_reg_mapping->gp_reg_a, l_gp_reg_scratch, 1 );
                } else if (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) || LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) || (libxsmm_x86_is_fp8_gemm( i_xgemm_desc ) != 0)) {
                  libxsmm_generator_gemm_trans_MxK_32bit( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                        l_m_blocking * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc,
                        i_gp_reg_mapping->gp_reg_a, l_gp_reg_scratch, 0 );
                }
              } else {

              }
              if (l_sw_pipeline_panels > 0) {
                if (l_has_skip_label > 0) {
                  libxsmm_x86_instruction_register_jump_label(io_generated_code, LABEL_SKIP_COMPUTE, &l_jump_label_tracker);
                  LABEL_SKIP_COMPUTE++;
                }
              }
            }

            if (l_sw_pipeline_B_preproc > 0) {
              libxsmm_generator_brgemm_amx_set_gp_reg_b( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, 0 );
              libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF2, l_gp_reg_scratch );
              if (l_sw_pipeline_panels > 0) {
                libxsmm_x86_instruction_push_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
                libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF2_OFFSET, LIBXSMM_X86_GP_REG_RSI );
                libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, LIBXSMM_X86_GP_REG_RSI, l_gp_reg_scratch);
                libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, LIBXSMM_X86_GP_REG_RSI, l_b_br_scratch_size);
                libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF2_OFFSET, LIBXSMM_X86_GP_REG_RSI );
                libxsmm_x86_instruction_pop_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );

                if (m_assembly_loop_exists > 0) {
                  libxsmm_x86_instruction_alu_imm(io_generated_code, i_micro_kernel_config->alu_cmp_instruction, i_gp_reg_mapping->gp_reg_mloop, l_m_blocking);
                  libxsmm_x86_instruction_jump_to_label(io_generated_code, LIBXSMM_X86_INSTR_JG, LABEL_SKIP_COMPUTE, &l_jump_label_tracker);
                }
              }
              if (i_micro_kernel_config->btrans_gemm_sw_pipeline > 0) {
                if (i_micro_kernel_config->fp32_via_bf16_sw_pipeline > 0) {
                  libxsmm_generator_gemm_convert_trans_KxN_f32_to_bf16( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                       i_micro_kernel_config->n_blocking, i_xgemm_desc->k, i_xgemm_desc->ldb, i_xgemm_desc->k, i_gp_reg_mapping->gp_reg_b, l_gp_reg_scratch);
                } else {
                  if ((libxsmm_x86_is_fp8_gemm( i_xgemm_desc ) != 0)) {
                    libxsmm_generator_gemm_trans_KxN_8bit( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                         i_micro_kernel_config->n_blocking, i_xgemm_desc->k, i_xgemm_desc->ldb, i_xgemm_desc->k, i_gp_reg_mapping->gp_reg_b, l_gp_reg_scratch);
                  }
                  if (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) || LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) {
                    libxsmm_generator_gemm_trans_KxN_16bit( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                         i_micro_kernel_config->n_blocking, i_xgemm_desc->k, i_xgemm_desc->ldb, i_xgemm_desc->k, i_gp_reg_mapping->gp_reg_b, l_gp_reg_scratch);
                  }
                }
              } else if (i_micro_kernel_config->fp32_to_bf16_b_sw_pipeline > 0) {
                libxsmm_generator_gemm_convert_KxN_f32_to_bf16( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                     i_micro_kernel_config->n_blocking, i_xgemm_desc->k, i_xgemm_desc->ldb, i_xgemm_desc->k, i_gp_reg_mapping->gp_reg_b, l_gp_reg_scratch);
              } else if (i_micro_kernel_config->fp8_via_bf16_sw_pipeline > 0) {
                libxsmm_generator_gemm_convert_KxN_fp8_to_bf16( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                     i_micro_kernel_config->n_blocking, i_xgemm_desc->k, i_xgemm_desc->ldb, i_xgemm_desc->k, i_gp_reg_mapping->gp_reg_b, l_gp_reg_scratch);
              }
              if (l_sw_pipeline_panels > 0) {
                if (m_assembly_loop_exists > 0) {
                  libxsmm_x86_instruction_register_jump_label(io_generated_code, LABEL_SKIP_COMPUTE, &l_jump_label_tracker);
                  LABEL_SKIP_COMPUTE++;
                }
              }
            }

            libxsmm_x86_instruction_pop_reg( io_generated_code, l_gp_reg_scratch );

            libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_sub_instruction, i_gp_reg_mapping->gp_reg_reduce_count, peeled_iters );
            libxsmm_generator_gemm_header_partially_unrolled_reduceloop_amx( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config );
          }
          if (code_block_index == CODE_BLOCK_PEELED_2_ITER) {
            libxsmm_x86_instruction_register_jump_label(io_generated_code, PEELED_2_ITER_LOOP_LABEL_START, &l_jump_label_tracker);
            unroll_factor = 2;
            i_micro_kernel_config->is_peeled_br_loop = 1;
            i_micro_kernel_config->cur_unroll_factor = unroll_factor;
          }
          if (code_block_index == CODE_BLOCK_PEELED_1_ITER) {
              libxsmm_x86_instruction_register_jump_label(io_generated_code, PEELED_1_ITER_LOOP_LABEL_START, &l_jump_label_tracker);
              unroll_factor = 1;
              i_micro_kernel_config->is_peeled_br_loop = 1;
              i_micro_kernel_config->cur_unroll_factor = unroll_factor;
          }
          if ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) > 0) {
            libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_reduce_loop, i_gp_reg_mapping->gp_reg_a);
            if ( libxsmm_is_runtime_set_lda_gemm( i_xgemm_desc ) != 0 ) {
              libxsmm_x86_instruction_alu_mem( io_generated_code, LIBXSMM_X86_INSTR_IMULQ, LIBXSMM_X86_GP_REG_RBP, LIBXSMM_X86_GP_REG_UNDEF, 0,
                  libxsmm_generator_gemm_get_rbp_relative_offset(LIBXSMM_GEMM_STACK_VAR_STRIDE_A_VAL), i_gp_reg_mapping->gp_reg_a, 0);
            } else {
              libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_a, i_xgemm_desc->c1);
            }
            libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_a_base, i_gp_reg_mapping->gp_reg_a);
            libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_reduce_loop, i_gp_reg_mapping->gp_reg_b);
            if ( libxsmm_is_runtime_set_ldb_gemm( i_xgemm_desc ) != 0 ) {
              libxsmm_x86_instruction_alu_mem( io_generated_code, LIBXSMM_X86_INSTR_IMULQ, LIBXSMM_X86_GP_REG_RBP, LIBXSMM_X86_GP_REG_UNDEF, 0,
                  libxsmm_generator_gemm_get_rbp_relative_offset(LIBXSMM_GEMM_STACK_VAR_STRIDE_B_VAL), i_gp_reg_mapping->gp_reg_b, 0);
            } else {
              libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_b, i_xgemm_desc->c2);
            }
            libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_b_base, i_gp_reg_mapping->gp_reg_b);
          }

          /* Here is the unrolled loops  */
          for (i = 0; i < unroll_factor; i++) {
            if (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS) {
              /* load to reg_a the proper array based on the reduce loop index */
              libxsmm_x86_instruction_alu_mem( io_generated_code,
                  i_micro_kernel_config->alu_mov_instruction,
                  i_gp_reg_mapping->gp_reg_a_ptrs,
                  i_gp_reg_mapping->gp_reg_reduce_loop, 8,
                  i*8,
                  i_gp_reg_mapping->gp_reg_a,
                  0 );
              /* load to reg_b the proper array based on the reduce loop index */
              libxsmm_x86_instruction_alu_mem( io_generated_code,
                  i_micro_kernel_config->alu_mov_instruction,
                  i_gp_reg_mapping->gp_reg_b_ptrs,
                  i_gp_reg_mapping->gp_reg_reduce_loop, 8,
                  i*8,
                  i_gp_reg_mapping->gp_reg_b,
                  0 );
            } else if (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_OFFSET) {
              /* Calculate to reg_b the proper address based on the reduce loop index */
              libxsmm_x86_instruction_alu_mem( io_generated_code,
                  i_micro_kernel_config->alu_mov_instruction,
                  i_gp_reg_mapping->gp_reg_b_offset,
                  i_gp_reg_mapping->gp_reg_reduce_loop, 8,
                  i*8,
                  i_gp_reg_mapping->gp_reg_b,
                  0 );
              libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_b_base, i_gp_reg_mapping->gp_reg_b);

              /* Calculate to reg_a the proper address based on the reduce loop index */
              libxsmm_x86_instruction_alu_mem( io_generated_code,
                  i_micro_kernel_config->alu_mov_instruction,
                  i_gp_reg_mapping->gp_reg_a_offset,
                  i_gp_reg_mapping->gp_reg_reduce_loop, 8,
                  i*8,
                  i_gp_reg_mapping->gp_reg_a,
                  0 );

              libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_a_base, i_gp_reg_mapping->gp_reg_a);
              i_micro_kernel_config->br_loop_index = i;
            } else if (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) {
              if (l_sw_pipeline_A_preproc == 0) {
                A_offs = i * i_xgemm_desc->c1;
              }
              if (l_sw_pipeline_B_preproc == 0) {
                B_offs = i * i_xgemm_desc->c2;
              }
              i_micro_kernel_config->br_loop_index = i;
              if ( libxsmm_is_runtime_set_ldb_gemm( i_xgemm_desc ) != 0 ) {
                B_offs = 0;
              }
            }

            if (code_block_index == CODE_BLOCK_UNROLLED || code_block_index == CODE_BLOCK_PEELED_2_ITER) {
              unsigned int l_src_buf_id = (code_block_index == CODE_BLOCK_UNROLLED) ? i+1 : (i == 0 ? i+1 : 0);
              unsigned int l_dst_buf_id = (i+1)%2;
              unsigned int l_use_buf_id = i % 2;
              unsigned int l_gp_reg_scratch = LIBXSMM_X86_GP_REG_RDX;
              libxsmm_x86_instruction_push_reg( io_generated_code, l_gp_reg_scratch );
              /* Call decompress for the proper blocks */
              if (l_src_buf_id > 0) {
                if (l_sw_pipeline_A_preproc > 0) {
                  libxsmm_generator_brgemm_amx_set_gp_reg_a( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, l_src_buf_id );
                  if (l_is_Amxfp4_Bbf16_gemm > 0) {
                    libxsmm_x86_instruction_push_reg( io_generated_code, LIBXSMM_X86_GP_REG_RDX );
                    libxsmm_generator_brgemm_amx_set_gp_reg_scf( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, LIBXSMM_X86_GP_REG_RDX, l_src_buf_id );
                    libxsmm_x86_instruction_pop_reg( io_generated_code, LIBXSMM_X86_GP_REG_RDX );
                  }
                  if (l_is_Ai4_Bi8_gemm > 0 && (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_USE_MxK_ZPT) > 0 ) {
                    libxsmm_x86_instruction_push_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
                    libxsmm_generator_brgemm_amx_set_gp_reg_zpt( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, LIBXSMM_X86_GP_REG_RSI, l_src_buf_id );
                    libxsmm_x86_instruction_pop_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
                  }
                  libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF1, l_gp_reg_scratch );
                  if (l_sw_pipeline_panels > 0) {
                    libxsmm_x86_instruction_push_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
                    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF1_OFFSET, LIBXSMM_X86_GP_REG_RSI );
                    libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, LIBXSMM_X86_GP_REG_RSI, l_gp_reg_scratch);
                    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, LIBXSMM_X86_GP_REG_RSI, l_a_br_scratch_size);
                    libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF1_OFFSET, LIBXSMM_X86_GP_REG_RSI );
                    libxsmm_x86_instruction_pop_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
                    if (m_assembly_loop_exists > 0 && l_expand_a_m_preproc > 1) {
                      for (lm = 2*l_m_blocking; lm <= i_xgemm_desc->m; lm += l_m_blocking) {
                        if ( (lm-l_m_blocking) % (l_m_blocking * l_expand_a_m_preproc) != 0) {
                          l_has_skip_label = 1;
                          libxsmm_x86_instruction_alu_imm(io_generated_code, i_micro_kernel_config->alu_cmp_instruction, i_gp_reg_mapping->gp_reg_mloop, lm);
                          libxsmm_x86_instruction_jump_to_label(io_generated_code, LIBXSMM_X86_INSTR_JE, LABEL_SKIP_COMPUTE, &l_jump_label_tracker);
                        }
                      }
                    }
                    if (n_assembly_loop_exists > 0) {
                      l_has_skip_label = 1;
                      libxsmm_x86_instruction_alu_imm(io_generated_code, i_micro_kernel_config->alu_cmp_instruction, i_gp_reg_mapping->gp_reg_nloop, i_micro_kernel_config->n_blocking);
                      libxsmm_x86_instruction_jump_to_label(io_generated_code, LIBXSMM_X86_INSTR_JG, LABEL_SKIP_COMPUTE, &l_jump_label_tracker);
                    }
                  } else {
                    if (l_dst_buf_id > 0) {
                      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, l_gp_reg_scratch, (long long)l_dst_buf_id*i_xgemm_desc->k*l_m_blocking*l_a_dtype_size );
                    }
                  }
                  if (l_is_Ai4_Bi8_gemm > 0) {
                    libxsmm_generator_gemm_decompress_KxM_i4_tensor( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                          m_blocking_info[l_m_count].tiles * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc,
                          i_gp_reg_mapping->gp_reg_a,  l_gp_reg_scratch );
                  } else if (l_is_Ai2_Bi8_gemm > 0) {
                    libxsmm_generator_gemm_decompress_KxM_i2_tensor(io_generated_code, io_loop_label_tracker, i_micro_kernel_config,
                      i_xgemm_desc, m_blocking_info[l_m_count].tiles * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc,
                      i_gp_reg_mapping->gp_reg_a, l_gp_reg_scratch);
                  } else if (l_is_Abf8_Bbf16_gemm > 0 || l_is_Ahf8_Bbf16_gemm > 0) {
                    libxsmm_generator_gemm_convert_KxM_fp8_to_bf16( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                          m_blocking_info[l_m_count].tiles * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc,
                          i_gp_reg_mapping->gp_reg_a,  l_gp_reg_scratch );
                  } else if (l_is_Abf8_Bf16_gemm > 0) {
                    libxsmm_generator_gemm_convert_KxM_bf8_to_f16( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                          m_blocking_info[l_m_count].tiles * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc,
                          i_gp_reg_mapping->gp_reg_a,  l_gp_reg_scratch );
                  } else if (l_is_Amxfp4_Bbf16_gemm > 0) {
                    libxsmm_generator_gemm_decompress_KxM_mxfp4_tensor( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                          m_blocking_info[l_m_count].tiles * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc,
                          i_gp_reg_mapping->gp_reg_a, i_gp_reg_mapping->gp_reg_scf, l_gp_reg_scratch );
                  } else if (i_micro_kernel_config->avnni_gemm_sw_pipeline > 0 ) {
                    if (i_micro_kernel_config->fp8_via_bf16_sw_pipeline > 0) {
                      libxsmm_generator_gemm_convert_KxM_fp8_to_bf16_vnni2( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                            m_blocking_info[l_m_count].tiles * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc,
                            i_gp_reg_mapping->gp_reg_a,  l_gp_reg_scratch );
                    } else if ((libxsmm_x86_is_fp8_gemm( i_xgemm_desc ) != 0)) {
                      libxsmm_generator_gemm_convert_KxM_bf8_to_vnni4(  io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                            m_blocking_info[l_m_count].tiles * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc,
                            i_gp_reg_mapping->gp_reg_a,  l_gp_reg_scratch );
                    } else if (i_micro_kernel_config->fp32_via_bf16_sw_pipeline > 0) {
                      libxsmm_generator_gemm_convert_KxM_f32_to_bf16_vnni2(  io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                            m_blocking_info[l_m_count].tiles * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc,
                            i_gp_reg_mapping->gp_reg_a,  l_gp_reg_scratch );
                    } else if (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) || LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) {
                      libxsmm_generator_gemm_convert_KxM_bf16_to_vnni2(  io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                            m_blocking_info[l_m_count].tiles * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc,
                            i_gp_reg_mapping->gp_reg_a,  l_gp_reg_scratch );
                    }
                  } else if (i_micro_kernel_config->atrans_gemm_sw_pipeline > 0) {
                    if (i_micro_kernel_config->fp32_via_bf16_sw_pipeline > 0) {
                      libxsmm_generator_gemm_trans_MxK_32bit( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                            l_m_blocking * l_expand_a_m_preproc, i_xgemm_desc->k, i_micro_kernel_config->fp32_via_bf16_original_lda, l_m_blocking * l_expand_a_ld_preproc,
                            i_gp_reg_mapping->gp_reg_a,  l_gp_reg_scratch, 1 );
                    } else if (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) || LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) || (libxsmm_x86_is_fp8_gemm( i_xgemm_desc ) != 0)){
                      libxsmm_generator_gemm_trans_MxK_32bit( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                            l_m_blocking * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc,
                          i_gp_reg_mapping->gp_reg_a,  l_gp_reg_scratch, 0 );
                    }
                  } else {

                  }

                  if (l_sw_pipeline_panels > 0) {
                    if (l_has_skip_label > 0) {
                      libxsmm_x86_instruction_register_jump_label(io_generated_code, LABEL_SKIP_COMPUTE, &l_jump_label_tracker);
                      LABEL_SKIP_COMPUTE++;
                    }
                  }
                }

                if (l_sw_pipeline_B_preproc > 0) {
                  libxsmm_generator_brgemm_amx_set_gp_reg_b( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, l_src_buf_id );
                  libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF2, l_gp_reg_scratch );

                  if (l_sw_pipeline_panels > 0) {
                    libxsmm_x86_instruction_push_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
                    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF2_OFFSET, LIBXSMM_X86_GP_REG_RSI );
                    libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, LIBXSMM_X86_GP_REG_RSI, l_gp_reg_scratch);
                    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, LIBXSMM_X86_GP_REG_RSI, l_b_br_scratch_size);
                    libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF2_OFFSET, LIBXSMM_X86_GP_REG_RSI );
                    libxsmm_x86_instruction_pop_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
                    if (m_assembly_loop_exists > 0) {
                      libxsmm_x86_instruction_alu_imm(io_generated_code, i_micro_kernel_config->alu_cmp_instruction, i_gp_reg_mapping->gp_reg_mloop, l_m_blocking);
                      libxsmm_x86_instruction_jump_to_label(io_generated_code, LIBXSMM_X86_INSTR_JG, LABEL_SKIP_COMPUTE, &l_jump_label_tracker);
                    }
                  } else {
                    if (l_dst_buf_id > 0) {
                      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, l_gp_reg_scratch, (long long)l_dst_buf_id*i_xgemm_desc->k*i_micro_kernel_config->n_blocking*i_micro_kernel_config->datatype_size_in2);
                    }
                  }

                  if (i_micro_kernel_config->btrans_gemm_sw_pipeline > 0) {
                    if (i_micro_kernel_config->fp32_via_bf16_sw_pipeline > 0) {
                      libxsmm_generator_gemm_convert_trans_KxN_f32_to_bf16( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                           i_micro_kernel_config->n_blocking, i_xgemm_desc->k, i_xgemm_desc->ldb, i_xgemm_desc->k, i_gp_reg_mapping->gp_reg_b, l_gp_reg_scratch);
                    } else {
                      if ((libxsmm_x86_is_fp8_gemm( i_xgemm_desc ) != 0)) {
                        libxsmm_generator_gemm_trans_KxN_8bit( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                             i_micro_kernel_config->n_blocking, i_xgemm_desc->k, i_xgemm_desc->ldb, i_xgemm_desc->k, i_gp_reg_mapping->gp_reg_b, l_gp_reg_scratch);
                      }
                      if (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) || LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) {
                        libxsmm_generator_gemm_trans_KxN_16bit( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                             i_micro_kernel_config->n_blocking, i_xgemm_desc->k, i_xgemm_desc->ldb, i_xgemm_desc->k, i_gp_reg_mapping->gp_reg_b, l_gp_reg_scratch);
                      }
                    }
                  } else if (i_micro_kernel_config->fp32_to_bf16_b_sw_pipeline > 0) {
                    libxsmm_generator_gemm_convert_KxN_f32_to_bf16( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                         i_micro_kernel_config->n_blocking, i_xgemm_desc->k, i_xgemm_desc->ldb, i_xgemm_desc->k, i_gp_reg_mapping->gp_reg_b, l_gp_reg_scratch);
                  } else if (i_micro_kernel_config->fp8_via_bf16_sw_pipeline > 0) {
                    libxsmm_generator_gemm_convert_KxN_fp8_to_bf16( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                         i_micro_kernel_config->n_blocking, i_xgemm_desc->k, i_xgemm_desc->ldb, i_xgemm_desc->k, i_gp_reg_mapping->gp_reg_b, l_gp_reg_scratch);
                  }
                  if (l_sw_pipeline_panels > 0) {
                    if (m_assembly_loop_exists > 0) {
                      libxsmm_x86_instruction_register_jump_label(io_generated_code, LABEL_SKIP_COMPUTE, &l_jump_label_tracker);
                      LABEL_SKIP_COMPUTE++;
                    }
                  }
                }

              }

              if (l_sw_pipeline_A_preproc > 0) {
                libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF1, l_gp_reg_scratch );
                if (l_sw_pipeline_panels > 0) {
                  libxsmm_x86_instruction_push_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
                  libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF1_USE_OFFSET, LIBXSMM_X86_GP_REG_RSI );
                  libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, LIBXSMM_X86_GP_REG_RSI, l_gp_reg_scratch);
                  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, LIBXSMM_X86_GP_REG_RSI, l_a_br_scratch_size);
                  libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF1_USE_OFFSET, LIBXSMM_X86_GP_REG_RSI );
                  libxsmm_x86_instruction_pop_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
                } else {
                  if (l_use_buf_id > 0) {
                    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, l_gp_reg_scratch, (long long)l_use_buf_id*i_xgemm_desc->k*l_m_blocking*l_a_dtype_size );
                  }
                }
                libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, l_gp_reg_scratch, i_gp_reg_mapping->gp_reg_a);
                libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_lda, (long long)l_m_blocking * l_expand_a_ld_preproc);
              }

              if (l_sw_pipeline_B_preproc > 0) {
                libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF2, l_gp_reg_scratch );
                if (l_sw_pipeline_panels > 0) {
                  libxsmm_x86_instruction_push_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
                  libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF2_USE_OFFSET, LIBXSMM_X86_GP_REG_RSI );
                  libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, LIBXSMM_X86_GP_REG_RSI, l_gp_reg_scratch);
                  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, LIBXSMM_X86_GP_REG_RSI, l_b_br_scratch_size);
                  libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF2_USE_OFFSET, LIBXSMM_X86_GP_REG_RSI );
                  libxsmm_x86_instruction_pop_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
                } else {
                  if (l_use_buf_id > 0) {
                    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, l_gp_reg_scratch, (long long)l_use_buf_id*i_xgemm_desc->k*i_micro_kernel_config->n_blocking*i_micro_kernel_config->datatype_size_in2);
                  }
                }
                libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, l_gp_reg_scratch, i_gp_reg_mapping->gp_reg_b);
                if (i_micro_kernel_config->btrans_gemm_sw_pipeline > 0) { libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_ldb, ((long long)i_xgemm_desc->k*i_micro_kernel_config->datatype_size_in2)/4); }
              }

              libxsmm_x86_instruction_pop_reg( io_generated_code, l_gp_reg_scratch );
            }

            if (code_block_index == CODE_BLOCK_PEELED_1_ITER) {
              unsigned int l_gp_reg_scratch = LIBXSMM_X86_GP_REG_RDX;
              libxsmm_x86_instruction_push_reg( io_generated_code, l_gp_reg_scratch );
              if (l_sw_pipeline_A_preproc > 0) {
                libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF1, l_gp_reg_scratch );
                if (l_sw_pipeline_panels > 0) {
                  libxsmm_x86_instruction_push_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
                  libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF1_USE_OFFSET, LIBXSMM_X86_GP_REG_RSI );
                  libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, LIBXSMM_X86_GP_REG_RSI, l_gp_reg_scratch);
                  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, LIBXSMM_X86_GP_REG_RSI, l_a_br_scratch_size);
                  libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF1_USE_OFFSET, LIBXSMM_X86_GP_REG_RSI );
                  libxsmm_x86_instruction_pop_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
                }
                libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, l_gp_reg_scratch, i_gp_reg_mapping->gp_reg_a);
                libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_lda, (long long)l_m_blocking * l_expand_a_ld_preproc);
              }
              if (l_sw_pipeline_B_preproc > 0) {
                libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF2, l_gp_reg_scratch );
                if (l_sw_pipeline_panels > 0) {
                  libxsmm_x86_instruction_push_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
                  libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF2_USE_OFFSET, LIBXSMM_X86_GP_REG_RSI );
                  libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, LIBXSMM_X86_GP_REG_RSI, l_gp_reg_scratch);
                  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, LIBXSMM_X86_GP_REG_RSI, l_b_br_scratch_size);
                  libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF2_USE_OFFSET, LIBXSMM_X86_GP_REG_RSI );
                  libxsmm_x86_instruction_pop_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
                }
                libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, l_gp_reg_scratch, i_gp_reg_mapping->gp_reg_b);
                if (i_micro_kernel_config->btrans_gemm_sw_pipeline > 0) { libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_ldb, ((long long)i_xgemm_desc->k*i_micro_kernel_config->datatype_size_in2)/4); }
              }
              libxsmm_x86_instruction_pop_reg( io_generated_code, l_gp_reg_scratch );
            }

            /* preprocessing the next BR block (set_gp_reg_a/b) moved br_loop_index ahead; the tile stores key on it */
            i_micro_kernel_config->br_loop_index = i;
            /* Here is the K loop along with the microkernel */
            if (l_is_Amxfp4_Bbf16_gemm > 0) {
              if ( libxsmm_is_runtime_set_ldc_gemm( i_xgemm_desc ) != 0 ) {
                libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_LDC_VAL, i_gp_reg_mapping->gp_reg_ldc );
              } else {
                libxsmm_x86_instruction_alu_imm(io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_ldc, ((long long)i_xgemm_desc->ldc * 4)/4);
              }
            }
            l_generator_kloop(io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, n_blocking_info, &m_blocking_info[l_m_count], A_offs, B_offs, 1);
            if (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) {
              if ( libxsmm_is_runtime_set_ldb_gemm( i_xgemm_desc ) != 0 ) {
                libxsmm_x86_instruction_alu_mem( io_generated_code, LIBXSMM_X86_INSTR_ADDQ_R_RM, LIBXSMM_X86_GP_REG_RBP, LIBXSMM_X86_GP_REG_UNDEF, 0,
                    libxsmm_generator_gemm_get_rbp_relative_offset(LIBXSMM_GEMM_STACK_VAR_STRIDE_B_VAL), i_gp_reg_mapping->gp_reg_b, 0);
              }
            }
          }
          if (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) {
            if ( libxsmm_is_runtime_set_ldb_gemm( i_xgemm_desc ) != 0 ) {
              libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
              libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_STRIDE_B_VAL, i_gp_reg_mapping->gp_reg_help_0);
              libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_help_0, unroll_factor);
              libxsmm_x86_instruction_alu_reg( io_generated_code, LIBXSMM_X86_INSTR_SUBQ, i_gp_reg_mapping->gp_reg_b, i_gp_reg_mapping->gp_reg_help_0 );
              libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
            }
          }

          if (code_block_index == CODE_BLOCK_UNROLLED) {
            /* Close assembly-BRGEMM loop in case we limited unrolling */
            libxsmm_generator_gemm_footer_partially_unrolled_reduceloop_dynamic_amx( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, unroll_factor, i_gp_reg_mapping->gp_reg_reduce_count);
            libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_reduce_count, peeled_iters);

            libxsmm_x86_instruction_push_reg( io_generated_code, LIBXSMM_X86_GP_REG_RDX );
            libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_AUX_VAR, LIBXSMM_X86_GP_REG_RDX);
            libxsmm_x86_instruction_alu_imm(io_generated_code, i_micro_kernel_config->alu_cmp_instruction, LIBXSMM_X86_GP_REG_RDX, 0);
            libxsmm_x86_instruction_pop_reg( io_generated_code, LIBXSMM_X86_GP_REG_RDX );
            libxsmm_x86_instruction_jump_to_label(io_generated_code, LIBXSMM_X86_INSTR_JNE, PEELED_1_ITER_LOOP_LABEL_START, &l_jump_label_tracker);
          }
          if (code_block_index == CODE_BLOCK_PEELED_2_ITER || code_block_index == CODE_BLOCK_PEELED_1_ITER) {
            if (!((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) > 0 || (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_OFFSET) > 0)) {
              libxsmm_generator_gemm_store_C_amx( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, n_blocking_info, &m_blocking_info[l_m_count] );
            }
            /* Jump after non-unrolled code variant */
            libxsmm_x86_instruction_jump_to_label(io_generated_code, LIBXSMM_X86_INSTR_JMP, NON_UNROLLED_BR_LOOP_LABEL_END, &l_jump_label_tracker);
          }
        }
        i_micro_kernel_config->is_peeled_br_loop = 0;
      } else {

      }
      /* NON_UNROLLED_BR_LOOP_LABEL_START */
      libxsmm_x86_instruction_register_jump_label(io_generated_code, NON_UNROLLED_BR_LOOP_LABEL_START, &l_jump_label_tracker);
      /* This is the reduce loop */
      libxsmm_generator_gemm_header_reduceloop_amx( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config );

      if (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS) {
        /* load to reg_a the proper array based on the reduce loop index */
        libxsmm_x86_instruction_alu_mem( io_generated_code,
            i_micro_kernel_config->alu_mov_instruction,
            i_gp_reg_mapping->gp_reg_a_ptrs,
            i_gp_reg_mapping->gp_reg_reduce_loop, 8,
            0,
            i_gp_reg_mapping->gp_reg_a,
            0 );
        /* load to reg_b the proper array based on the reduce loop index */
        libxsmm_x86_instruction_alu_mem( io_generated_code,
            i_micro_kernel_config->alu_mov_instruction,
            i_gp_reg_mapping->gp_reg_b_ptrs,
            i_gp_reg_mapping->gp_reg_reduce_loop, 8,
            0,
            i_gp_reg_mapping->gp_reg_b,
            0 );
      } else if (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_OFFSET) {
        /* Calculate to reg_b the proper address based on the reduce loop index */
        libxsmm_x86_instruction_alu_mem( io_generated_code,
            i_micro_kernel_config->alu_mov_instruction,
            i_gp_reg_mapping->gp_reg_b_offset,
            i_gp_reg_mapping->gp_reg_reduce_loop, 8,
            0,
            i_gp_reg_mapping->gp_reg_b,
            0 );
        libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_b_base, i_gp_reg_mapping->gp_reg_b);

        /* Calculate to reg_a the proper address based on the reduce loop index */
        libxsmm_x86_instruction_alu_mem( io_generated_code,
            i_micro_kernel_config->alu_mov_instruction,
            i_gp_reg_mapping->gp_reg_a_offset,
            i_gp_reg_mapping->gp_reg_reduce_loop, 8,
            0,
            i_gp_reg_mapping->gp_reg_a,
            0 );
        if (i_micro_kernel_config->decompress_A == 1) {
          libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_reduce_count);
          libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_reduce_loop);
          libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
          libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_a, i_gp_reg_mapping->gp_reg_help_0);
          libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BITMAP_PTR, i_gp_reg_mapping->gp_reg_bitmap_a );
          libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_DECOMPRESS_BUF, i_gp_reg_mapping->gp_reg_decompressed_a);
          libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_help_0, i_micro_kernel_config->sparsity_factor_A);
          libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, i_gp_reg_mapping->gp_reg_decompressed_a);
          libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_SARQ, i_gp_reg_mapping->gp_reg_help_0, 4);
          libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, i_gp_reg_mapping->gp_reg_bitmap_a);
          libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_a_base, i_gp_reg_mapping->gp_reg_a);
          libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
        } else {
          libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_a_base, i_gp_reg_mapping->gp_reg_a);
        }
      } else if (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) {
        libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_reduce_loop, i_gp_reg_mapping->gp_reg_a);
        if ( libxsmm_is_runtime_set_lda_gemm( i_xgemm_desc ) != 0 ) {
          libxsmm_x86_instruction_alu_mem( io_generated_code, LIBXSMM_X86_INSTR_IMULQ, LIBXSMM_X86_GP_REG_RBP, LIBXSMM_X86_GP_REG_UNDEF, 0,
              libxsmm_generator_gemm_get_rbp_relative_offset(LIBXSMM_GEMM_STACK_VAR_STRIDE_A_VAL), i_gp_reg_mapping->gp_reg_a, 0);
        } else {
          libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_a, i_xgemm_desc->c1);
        }
        libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_a_base, i_gp_reg_mapping->gp_reg_a);
        libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_reduce_loop, i_gp_reg_mapping->gp_reg_b);
        if ( libxsmm_is_runtime_set_ldb_gemm( i_xgemm_desc ) != 0 ) {
          libxsmm_x86_instruction_alu_mem( io_generated_code, LIBXSMM_X86_INSTR_IMULQ, LIBXSMM_X86_GP_REG_RBP, LIBXSMM_X86_GP_REG_UNDEF, 0,
              libxsmm_generator_gemm_get_rbp_relative_offset(LIBXSMM_GEMM_STACK_VAR_STRIDE_B_VAL), i_gp_reg_mapping->gp_reg_b, 0);
        } else {
          libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_b, i_xgemm_desc->c2);
        }
        libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_b_base, i_gp_reg_mapping->gp_reg_b);
        if (i_micro_kernel_config->norm_to_normT_B_ext_buf == 1) {
          libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
          libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_1 );
          libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_reduce_loop, i_gp_reg_mapping->gp_reg_help_0);
          libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_TRANS_EXT_BUF_B, i_gp_reg_mapping->gp_reg_help_1 );
          libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_help_0, i_micro_kernel_config->stride_b_trans);
          libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_1, i_gp_reg_mapping->gp_reg_help_0);
          libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_TRANS_EXT_BUF_B, i_gp_reg_mapping->gp_reg_help_0 );
          libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_1 );
          libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
        }
        if (i_micro_kernel_config->decompress_A == 1) {
          libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_reduce_count);
          libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_reduce_loop);
          libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
          libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_1 );
          libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_reduce_loop, i_gp_reg_mapping->gp_reg_help_0);
          libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_reduce_loop, i_gp_reg_mapping->gp_reg_help_1);
          libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BITMAP_PTR, i_gp_reg_mapping->gp_reg_bitmap_a );
          libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_help_0, ((long long)i_xgemm_desc->c1*i_micro_kernel_config->sparsity_factor_A)/16);
          libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_0, i_gp_reg_mapping->gp_reg_bitmap_a);
          libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_DECOMPRESS_BUF, i_gp_reg_mapping->gp_reg_decompressed_a);
          libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_help_1, ((long long)i_xgemm_desc->c1*i_micro_kernel_config->sparsity_factor_A));
          libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_help_1, i_gp_reg_mapping->gp_reg_decompressed_a);
          libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_1 );
          libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
        }
      }

      /* Here is the K loop along with the microkernel */
      if (l_sw_pipeline_A_preproc > 0) {
        unsigned int l_has_skip_label = 0;
        /* Call decompress A block */
        unsigned int l_gp_reg_scratch = LIBXSMM_X86_GP_REG_RDX;
        libxsmm_x86_instruction_push_reg( io_generated_code, l_gp_reg_scratch );
        libxsmm_generator_brgemm_amx_set_gp_reg_a( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, 0 );
        if (l_is_Amxfp4_Bbf16_gemm > 0) {
          libxsmm_x86_instruction_push_reg( io_generated_code, LIBXSMM_X86_GP_REG_RDX );
          libxsmm_generator_brgemm_amx_set_gp_reg_scf( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, LIBXSMM_X86_GP_REG_RDX, 0 );
          libxsmm_x86_instruction_pop_reg( io_generated_code, LIBXSMM_X86_GP_REG_RDX );
        }
        if (l_is_Ai4_Bi8_gemm > 0 && (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_USE_MxK_ZPT) > 0 ) {
          libxsmm_x86_instruction_push_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
          libxsmm_generator_brgemm_amx_set_gp_reg_zpt( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, LIBXSMM_X86_GP_REG_RSI, 0 );
          libxsmm_x86_instruction_pop_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
        }
        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF1, l_gp_reg_scratch );
        if (l_sw_pipeline_panels > 0) {
          libxsmm_x86_instruction_push_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
          libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF1_OFFSET, LIBXSMM_X86_GP_REG_RSI );
          libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, LIBXSMM_X86_GP_REG_RSI, l_gp_reg_scratch);
          libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, LIBXSMM_X86_GP_REG_RSI, l_a_br_scratch_size);
          libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF1_OFFSET, LIBXSMM_X86_GP_REG_RSI );
          libxsmm_x86_instruction_pop_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );

          if (m_assembly_loop_exists > 0 && l_expand_a_m_preproc > 1) {
            for (lm = 2*l_m_blocking; lm <= i_xgemm_desc->m; lm += l_m_blocking) {
              if ( (lm-l_m_blocking) % (l_m_blocking * l_expand_a_m_preproc) != 0) {
                l_has_skip_label = 1;
                libxsmm_x86_instruction_alu_imm(io_generated_code, i_micro_kernel_config->alu_cmp_instruction, i_gp_reg_mapping->gp_reg_mloop, lm);
                libxsmm_x86_instruction_jump_to_label(io_generated_code, LIBXSMM_X86_INSTR_JE, LABEL_SKIP_COMPUTE, &l_jump_label_tracker);
              }
            }
          }
          if (n_assembly_loop_exists > 0) {
            l_has_skip_label = 1;
            libxsmm_x86_instruction_alu_imm(io_generated_code, i_micro_kernel_config->alu_cmp_instruction, i_gp_reg_mapping->gp_reg_nloop, i_micro_kernel_config->n_blocking);
            libxsmm_x86_instruction_jump_to_label(io_generated_code, LIBXSMM_X86_INSTR_JG, LABEL_SKIP_COMPUTE, &l_jump_label_tracker);
          }
        }
        if (l_is_Ai4_Bi8_gemm > 0) {
          libxsmm_generator_gemm_decompress_KxM_i4_tensor( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                m_blocking_info[l_m_count].tiles * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc,
                i_gp_reg_mapping->gp_reg_a,  l_gp_reg_scratch );
        } else if (l_is_Ai2_Bi8_gemm > 0) {
          libxsmm_generator_gemm_decompress_KxM_i2_tensor( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                m_blocking_info[l_m_count].tiles * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc,
                i_gp_reg_mapping->gp_reg_a,  l_gp_reg_scratch );
        } else if (l_is_Abf8_Bbf16_gemm > 0 || l_is_Ahf8_Bbf16_gemm > 0) {
          libxsmm_generator_gemm_convert_KxM_fp8_to_bf16( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                m_blocking_info[l_m_count].tiles * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc,
                i_gp_reg_mapping->gp_reg_a,  l_gp_reg_scratch );
        } else if (l_is_Abf8_Bf16_gemm > 0) {
          libxsmm_generator_gemm_convert_KxM_bf8_to_f16( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                m_blocking_info[l_m_count].tiles * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc,
                i_gp_reg_mapping->gp_reg_a,  l_gp_reg_scratch );
        } else if (l_is_Amxfp4_Bbf16_gemm > 0) {
          libxsmm_generator_gemm_decompress_KxM_mxfp4_tensor( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                m_blocking_info[l_m_count].tiles * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc,
                i_gp_reg_mapping->gp_reg_a, i_gp_reg_mapping->gp_reg_scf,  l_gp_reg_scratch );
        } else if (i_micro_kernel_config->avnni_gemm_sw_pipeline > 0 ) {
          if (i_micro_kernel_config->fp8_via_bf16_sw_pipeline > 0) {
            libxsmm_generator_gemm_convert_KxM_fp8_to_bf16_vnni2( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                  m_blocking_info[l_m_count].tiles * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc,
                  i_gp_reg_mapping->gp_reg_a,  l_gp_reg_scratch );
          } else if ((libxsmm_x86_is_fp8_gemm( i_xgemm_desc ) != 0)) {
            libxsmm_generator_gemm_convert_KxM_bf8_to_vnni4(  io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                  m_blocking_info[l_m_count].tiles * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc,
                  i_gp_reg_mapping->gp_reg_a,  l_gp_reg_scratch  );
          } else if (i_micro_kernel_config->fp32_via_bf16_sw_pipeline > 0) {
            libxsmm_generator_gemm_convert_KxM_f32_to_bf16_vnni2(  io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                  m_blocking_info[l_m_count].tiles * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc,
                  i_gp_reg_mapping->gp_reg_a,  l_gp_reg_scratch  );
          } else if (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) || LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) {
            libxsmm_generator_gemm_convert_KxM_bf16_to_vnni2(  io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                  m_blocking_info[l_m_count].tiles * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc,
                  i_gp_reg_mapping->gp_reg_a,  l_gp_reg_scratch  );
          }
        } else if (i_micro_kernel_config->atrans_gemm_sw_pipeline > 0) {
          if (i_micro_kernel_config->fp32_via_bf16_sw_pipeline > 0) {
            libxsmm_generator_gemm_trans_MxK_32bit( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                          l_m_blocking * l_expand_a_m_preproc, i_xgemm_desc->k, i_micro_kernel_config->fp32_via_bf16_original_lda, l_m_blocking * l_expand_a_ld_preproc,
                          i_gp_reg_mapping->gp_reg_a,  l_gp_reg_scratch, 1 );
          } else if (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) || LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) || (libxsmm_x86_is_fp8_gemm( i_xgemm_desc ) != 0)) {
            libxsmm_generator_gemm_trans_MxK_32bit( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                          l_m_blocking * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc,
                          i_gp_reg_mapping->gp_reg_a,  l_gp_reg_scratch, 0 );
          }
        } else {

        }

        if (l_sw_pipeline_panels > 0) {
          if ( l_has_skip_label > 0) {
            libxsmm_x86_instruction_register_jump_label(io_generated_code, LABEL_SKIP_COMPUTE, &l_jump_label_tracker);
            LABEL_SKIP_COMPUTE++;
          }
          libxsmm_x86_instruction_push_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
          libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF1_USE_OFFSET, LIBXSMM_X86_GP_REG_RSI );
          libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, LIBXSMM_X86_GP_REG_RSI, l_gp_reg_scratch);
          libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, LIBXSMM_X86_GP_REG_RSI, l_a_br_scratch_size);
          libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF1_USE_OFFSET, LIBXSMM_X86_GP_REG_RSI );
          libxsmm_x86_instruction_pop_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
        }

        libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, l_gp_reg_scratch, i_gp_reg_mapping->gp_reg_a);
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_lda, (long long)l_m_blocking * l_expand_a_ld_preproc);
        libxsmm_x86_instruction_pop_reg( io_generated_code, l_gp_reg_scratch );
      }

      if (l_sw_pipeline_B_preproc > 0) {
        unsigned int l_gp_reg_scratch = LIBXSMM_X86_GP_REG_RDX;
        libxsmm_x86_instruction_push_reg( io_generated_code, l_gp_reg_scratch );
        libxsmm_generator_brgemm_amx_set_gp_reg_b( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, 0 );
        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF2, l_gp_reg_scratch );

        if (l_sw_pipeline_panels > 0) {
          libxsmm_x86_instruction_push_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
          libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF2_OFFSET, LIBXSMM_X86_GP_REG_RSI );
          libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, LIBXSMM_X86_GP_REG_RSI, l_gp_reg_scratch);
          libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, LIBXSMM_X86_GP_REG_RSI, l_b_br_scratch_size);
          libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF2_OFFSET, LIBXSMM_X86_GP_REG_RSI );
          libxsmm_x86_instruction_pop_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );

          if (m_assembly_loop_exists > 0) {
            libxsmm_x86_instruction_alu_imm(io_generated_code, i_micro_kernel_config->alu_cmp_instruction, i_gp_reg_mapping->gp_reg_mloop, l_m_blocking);
            libxsmm_x86_instruction_jump_to_label(io_generated_code, LIBXSMM_X86_INSTR_JG, LABEL_SKIP_COMPUTE, &l_jump_label_tracker);
          }
        }
        if (i_micro_kernel_config->btrans_gemm_sw_pipeline > 0 ) {
          if (i_micro_kernel_config->fp32_via_bf16_sw_pipeline > 0) {
            libxsmm_generator_gemm_convert_trans_KxN_f32_to_bf16( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                 i_micro_kernel_config->n_blocking, i_xgemm_desc->k, i_xgemm_desc->ldb, i_xgemm_desc->k, i_gp_reg_mapping->gp_reg_b, l_gp_reg_scratch);
          } else {
            if ((libxsmm_x86_is_fp8_gemm( i_xgemm_desc ) != 0)) {
              libxsmm_generator_gemm_trans_KxN_8bit( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                   i_micro_kernel_config->n_blocking, i_xgemm_desc->k, i_xgemm_desc->ldb, i_xgemm_desc->k, i_gp_reg_mapping->gp_reg_b, l_gp_reg_scratch);
            }
            if (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) || LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) {
              libxsmm_generator_gemm_trans_KxN_16bit( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                   i_micro_kernel_config->n_blocking, i_xgemm_desc->k, i_xgemm_desc->ldb, i_xgemm_desc->k, i_gp_reg_mapping->gp_reg_b, l_gp_reg_scratch);
            }
          }
        } else if (i_micro_kernel_config->fp32_to_bf16_b_sw_pipeline > 0) {
          libxsmm_generator_gemm_convert_KxN_f32_to_bf16( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
               i_micro_kernel_config->n_blocking, i_xgemm_desc->k, i_xgemm_desc->ldb, i_xgemm_desc->k, i_gp_reg_mapping->gp_reg_b, l_gp_reg_scratch);
        } else if (i_micro_kernel_config->fp8_via_bf16_sw_pipeline > 0) {
          libxsmm_generator_gemm_convert_KxN_fp8_to_bf16( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
               i_micro_kernel_config->n_blocking, i_xgemm_desc->k, i_xgemm_desc->ldb, i_xgemm_desc->k, i_gp_reg_mapping->gp_reg_b, l_gp_reg_scratch);
        }
        if (l_sw_pipeline_panels > 0) {
          if (m_assembly_loop_exists > 0) {
            libxsmm_x86_instruction_register_jump_label(io_generated_code, LABEL_SKIP_COMPUTE, &l_jump_label_tracker);
            LABEL_SKIP_COMPUTE++;
          }
          libxsmm_x86_instruction_push_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
          libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF2_USE_OFFSET, LIBXSMM_X86_GP_REG_RSI );
          libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_add_instruction, LIBXSMM_X86_GP_REG_RSI, l_gp_reg_scratch);
          libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, LIBXSMM_X86_GP_REG_RSI, l_b_br_scratch_size);
          libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF2_USE_OFFSET, LIBXSMM_X86_GP_REG_RSI );
          libxsmm_x86_instruction_pop_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
        }

        libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, l_gp_reg_scratch, i_gp_reg_mapping->gp_reg_b);
        if (i_micro_kernel_config->btrans_gemm_sw_pipeline > 0) { libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_ldb, ((long long)i_xgemm_desc->k*i_micro_kernel_config->datatype_size_in2)/4); }
        libxsmm_x86_instruction_pop_reg( io_generated_code, l_gp_reg_scratch );
      }

      if (l_is_Amxfp4_Bbf16_gemm > 0) {
        if ( libxsmm_is_runtime_set_ldc_gemm( i_xgemm_desc ) != 0 ) {
          libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_LDC_VAL, i_gp_reg_mapping->gp_reg_ldc );
        } else {
          libxsmm_x86_instruction_alu_imm(io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_ldc, ((long long)i_xgemm_desc->ldc * 4)/4);
        }
      }
      l_generator_kloop(io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, n_blocking_info, &m_blocking_info[l_m_count], 0, 0, 0);

      if (i_micro_kernel_config->decompress_A == 1) {
        libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_reduce_loop);
        libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_reduce_count);
      }
      libxsmm_generator_gemm_footer_reduceloop_amx( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc);

      libxsmm_generator_gemm_store_C_amx( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, n_blocking_info, &m_blocking_info[l_m_count] );

      /* NON_UNROLLED_BR_LOOP_LABEL_END */
      libxsmm_x86_instruction_register_jump_label(io_generated_code, NON_UNROLLED_BR_LOOP_LABEL_END, &l_jump_label_tracker);
    } else {
      /* Here is the K loop along with the microkernel */
      if (l_sw_pipeline_A_preproc > 0) {
        /* Call decompress */
        unsigned int l_gp_reg_scratch = LIBXSMM_X86_GP_REG_RDX;
        unsigned int l_gp_reg_a = LIBXSMM_X86_GP_REG_R15;
        libxsmm_x86_instruction_push_reg( io_generated_code, l_gp_reg_scratch );
        libxsmm_x86_instruction_push_reg( io_generated_code, l_gp_reg_a );
        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF1, l_gp_reg_scratch );
        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_MXSCALE_PTR, i_gp_reg_mapping->gp_reg_scf );
        libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_a, l_gp_reg_a);
        if (l_is_Ai4_Bi8_gemm > 0) {
          libxsmm_generator_gemm_decompress_KxM_i4_tensor( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                m_blocking_info[l_m_count].tiles * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc, l_gp_reg_a, l_gp_reg_scratch );
        } else if (l_is_Ai2_Bi8_gemm > 0) {
          libxsmm_generator_gemm_decompress_KxM_i2_tensor( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                m_blocking_info[l_m_count].tiles * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc, l_gp_reg_a, l_gp_reg_scratch );
        } else if (l_is_Abf8_Bbf16_gemm > 0 || l_is_Ahf8_Bbf16_gemm > 0) {
          libxsmm_generator_gemm_convert_KxM_fp8_to_bf16( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                m_blocking_info[l_m_count].tiles * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc, l_gp_reg_a, l_gp_reg_scratch );
        } else if (l_is_Abf8_Bf16_gemm > 0) {
          libxsmm_generator_gemm_convert_KxM_bf8_to_f16( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                m_blocking_info[l_m_count].tiles * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc, l_gp_reg_a, l_gp_reg_scratch );
        } else if (l_is_Amxfp4_Bbf16_gemm > 0) {
          libxsmm_generator_gemm_decompress_KxM_mxfp4_tensor( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                m_blocking_info[l_m_count].tiles * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc, l_gp_reg_a, i_gp_reg_mapping->gp_reg_scf, l_gp_reg_scratch );
        } else if (i_micro_kernel_config->avnni_gemm_sw_pipeline > 0 ) {
          if (i_micro_kernel_config->fp8_via_bf16_sw_pipeline > 0) {
            libxsmm_generator_gemm_convert_KxM_fp8_to_bf16_vnni2( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                  m_blocking_info[l_m_count].tiles * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc, l_gp_reg_a, l_gp_reg_scratch );
          } else if ((libxsmm_x86_is_fp8_gemm( i_xgemm_desc ) != 0)) {
            libxsmm_generator_gemm_convert_KxM_bf8_to_vnni4( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                  m_blocking_info[l_m_count].tiles * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc, l_gp_reg_a, l_gp_reg_scratch   );
          } else if (i_micro_kernel_config->fp32_via_bf16_sw_pipeline > 0) {
            libxsmm_generator_gemm_convert_KxM_f32_to_bf16_vnni2( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                  m_blocking_info[l_m_count].tiles * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc, l_gp_reg_a, l_gp_reg_scratch   );
          } else if (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) || LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) {
            libxsmm_generator_gemm_convert_KxM_bf16_to_vnni2( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                  m_blocking_info[l_m_count].tiles * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc, l_gp_reg_a, l_gp_reg_scratch   );
          }
        } else if (i_micro_kernel_config->atrans_gemm_sw_pipeline > 0) {
          if (i_micro_kernel_config->fp32_via_bf16_sw_pipeline > 0) {
            libxsmm_generator_gemm_trans_MxK_32bit( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                          l_m_blocking * l_expand_a_m_preproc, i_xgemm_desc->k, i_micro_kernel_config->fp32_via_bf16_original_lda, l_m_blocking * l_expand_a_ld_preproc,
                          i_gp_reg_mapping->gp_reg_a,  l_gp_reg_scratch, 1 );
          } else if (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) || LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) || (libxsmm_x86_is_fp8_gemm( i_xgemm_desc ) != 0)) {
            libxsmm_generator_gemm_trans_MxK_32bit( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                          l_m_blocking * l_expand_a_m_preproc, i_xgemm_desc->k, i_xgemm_desc->lda, l_m_blocking * l_expand_a_ld_preproc,
                          i_gp_reg_mapping->gp_reg_a,  l_gp_reg_scratch, 0 );
          }
        } else {

        }
        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF1, l_gp_reg_scratch );
        libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_AUX_VAR, i_gp_reg_mapping->gp_reg_a );
        libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, l_gp_reg_scratch, i_gp_reg_mapping->gp_reg_a);
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_lda, (long long)l_m_blocking * l_expand_a_ld_preproc);
        libxsmm_x86_instruction_pop_reg( io_generated_code, l_gp_reg_a );
        libxsmm_x86_instruction_pop_reg( io_generated_code, l_gp_reg_scratch );
      }
      if (l_sw_pipeline_B_preproc > 0) {
       /* Call decompress */
        unsigned int l_gp_reg_scratch = LIBXSMM_X86_GP_REG_RDX;
        unsigned int l_gp_reg_b = LIBXSMM_X86_GP_REG_R10;
        libxsmm_x86_instruction_push_reg( io_generated_code, l_gp_reg_scratch );
        libxsmm_x86_instruction_push_reg( io_generated_code, l_gp_reg_b );
        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF2, l_gp_reg_scratch );
        libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_b, l_gp_reg_b);
        if (i_micro_kernel_config->btrans_gemm_sw_pipeline > 0 ) {
          if (i_micro_kernel_config->fp32_via_bf16_sw_pipeline > 0) {
            libxsmm_generator_gemm_convert_trans_KxN_f32_to_bf16( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                 i_micro_kernel_config->n_blocking, i_xgemm_desc->k, i_xgemm_desc->ldb, i_xgemm_desc->k, l_gp_reg_b, l_gp_reg_scratch);
          } else {
            if ((libxsmm_x86_is_fp8_gemm( i_xgemm_desc ) != 0)) {
              libxsmm_generator_gemm_trans_KxN_8bit( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                   i_micro_kernel_config->n_blocking, i_xgemm_desc->k, i_xgemm_desc->ldb, i_xgemm_desc->k, l_gp_reg_b, l_gp_reg_scratch);
            }
            if (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) || LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) {
              libxsmm_generator_gemm_trans_KxN_16bit( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
                   i_micro_kernel_config->n_blocking, i_xgemm_desc->k, i_xgemm_desc->ldb, i_xgemm_desc->k, l_gp_reg_b, l_gp_reg_scratch);
            }
          }
        } else if (i_micro_kernel_config->fp32_to_bf16_b_sw_pipeline > 0) {
          libxsmm_generator_gemm_convert_KxN_f32_to_bf16( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
               i_micro_kernel_config->n_blocking, i_xgemm_desc->k, i_xgemm_desc->ldb, i_xgemm_desc->k, l_gp_reg_b, l_gp_reg_scratch);
        } else if (i_micro_kernel_config->fp8_via_bf16_sw_pipeline > 0) {
          libxsmm_generator_gemm_convert_KxN_fp8_to_bf16( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_xgemm_desc,
               i_micro_kernel_config->n_blocking, i_xgemm_desc->k, i_xgemm_desc->ldb, i_xgemm_desc->k, l_gp_reg_b, l_gp_reg_scratch);
        }
        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF2, l_gp_reg_scratch );
        libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_AUX_VAR2, i_gp_reg_mapping->gp_reg_b );
        libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, l_gp_reg_scratch, i_gp_reg_mapping->gp_reg_b);
        if (i_micro_kernel_config->btrans_gemm_sw_pipeline > 0) { libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_ldb, ((long long)i_xgemm_desc->k*i_micro_kernel_config->datatype_size_in2)/4); }
        libxsmm_x86_instruction_pop_reg( io_generated_code, l_gp_reg_b );
        libxsmm_x86_instruction_pop_reg( io_generated_code, l_gp_reg_scratch );

      }
      l_generator_kloop(io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, n_blocking_info, &m_blocking_info[l_m_count], 0, 0, 0);
      if (l_sw_pipeline_A_preproc > 0) {
        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_AUX_VAR, i_gp_reg_mapping->gp_reg_a );
      }
      if (l_sw_pipeline_B_preproc > 0) {
        libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_AUX_VAR2, i_gp_reg_mapping->gp_reg_b );
      }
      libxsmm_generator_gemm_store_C_amx( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, n_blocking_info, &m_blocking_info[l_m_count] );
    }

    if (m_assembly_loop_exists) {
      if (l_sw_pipeline_panels > 0) {
        libxsmm_x86_instruction_push_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
        if (l_sw_pipeline_A_preproc > 0) {
          libxsmm_x86_instruction_alu_reg( io_generated_code, i_micro_kernel_config->alu_mov_instruction, i_gp_reg_mapping->gp_reg_mloop, LIBXSMM_X86_GP_REG_RSI);
          libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_IMUL, LIBXSMM_X86_GP_REG_RSI, 4);
          libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF1_USE_OFFSET, LIBXSMM_X86_GP_REG_RSI );
          libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF1_OFFSET, LIBXSMM_X86_GP_REG_RSI );
        }
        if (l_sw_pipeline_B_preproc > 0) {
          libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_mov_instruction, LIBXSMM_X86_GP_REG_RSI, 0);
          libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF2_USE_OFFSET, LIBXSMM_X86_GP_REG_RSI );
        }
        libxsmm_x86_instruction_pop_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
      }
      libxsmm_generator_gemm_footer_mloop_amx( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, l_m_blocking, l_m_done, fully_unroll_k );
    }
    l_m_count++;
  }
  i_micro_kernel_config->p_jump_label_tracker = NULL;
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_amx_kernel_nloop( libxsmm_generated_code*            io_generated_code,
    libxsmm_loop_label_tracker*        io_loop_label_tracker,
    libxsmm_gp_reg_mapping*            i_gp_reg_mapping,
    libxsmm_micro_kernel_config*       i_micro_kernel_config,
    const libxsmm_gemm_descriptor*     i_xgemm_desc,
    libxsmm_blocking_info_t*           n_blocking_info,
    libxsmm_blocking_info_t*           m_blocking_info ) {

  /* initialize n-blocking */
  unsigned int l_n_count = 0;          /* array counter for blocking info  arrays */
  unsigned int l_n_done = 0;           /* progress tracker */
  unsigned int l_n_blocking = 0;
  unsigned int l_n_block_size = 0;
  unsigned int m_assembly_loop_exists = (m_blocking_info[0].blocking < (unsigned int)i_xgemm_desc->m) ? 1 : 0;
  unsigned int n_assembly_loop_exists = (n_blocking_info[0].blocking < (unsigned int)i_xgemm_desc->n) ? 1 : 0;
  unsigned int l_is_Ai4_Bi8_gemm = libxsmm_x86_is_Ai4_Bi8_gemm(i_xgemm_desc);
  unsigned int l_is_Ai2_Bi8_gemm = libxsmm_x86_is_Ai2_Bi8_gemm(i_xgemm_desc);
  unsigned int l_is_Amxfp4_Bbf16_gemm = libxsmm_x86_is_Ablkscl_Bbf16_gemm(i_xgemm_desc);
  unsigned int l_is_Abf8_Bbf16_gemm = libxsmm_x86_is_Abf8_Bbf16_gemm(i_xgemm_desc);
  unsigned int l_is_Abf8_Bf16_gemm = libxsmm_x86_is_Abf8_Bf16_gemm(i_xgemm_desc);
  unsigned int l_is_Ahf8_Bbf16_gemm = libxsmm_x86_is_Ahf8_Bbf16_gemm(i_xgemm_desc);
  unsigned int l_sw_pipeline_A_preproc = ((l_is_Ai4_Bi8_gemm > 0 || l_is_Ai2_Bi8_gemm > 0 || l_is_Abf8_Bbf16_gemm > 0 || l_is_Abf8_Bf16_gemm > 0 || l_is_Ahf8_Bbf16_gemm > 0 || l_is_Amxfp4_Bbf16_gemm > 0 || i_micro_kernel_config->avnni_gemm_sw_pipeline > 0 || i_micro_kernel_config->atrans_gemm_sw_pipeline > 0) && ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_DECOMPRESS_A_VIA_BITMASK) == 0)) ? 1 : 0;
  unsigned int l_sw_pipeline_B_preproc = ((i_micro_kernel_config->btrans_gemm_sw_pipeline > 0) || (i_micro_kernel_config->fp32_to_bf16_b_sw_pipeline > 0) || (i_micro_kernel_config->fp8_via_bf16_sw_pipeline > 0)) ? 1 : 0;
  unsigned int l_sw_pipeline_panels = (libxsmm_cpuid_x86_amx_gemm_panel_sw_pipeline_granularity() > 0 && i_micro_kernel_config->n_gemm_code_blocks == 1) ? 1 : 0;

  i_micro_kernel_config->m_loop_exists = m_assembly_loop_exists;
  i_micro_kernel_config->n_loop_exists = n_assembly_loop_exists;

  if (l_sw_pipeline_panels > 0) {
    libxsmm_x86_instruction_push_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_mov_instruction, LIBXSMM_X86_GP_REG_RSI, 0);
    if (l_sw_pipeline_A_preproc > 0) {
      libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF1_OFFSET, LIBXSMM_X86_GP_REG_RSI );
      libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF1_USE_OFFSET, LIBXSMM_X86_GP_REG_RSI );
    }
    if (l_sw_pipeline_B_preproc > 0) {
      libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF2_OFFSET, LIBXSMM_X86_GP_REG_RSI );
      libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF2_USE_OFFSET, LIBXSMM_X86_GP_REG_RSI );
    }
    libxsmm_x86_instruction_pop_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
  }

  /* apply n_blocking */
  while (l_n_done != (unsigned int)i_xgemm_desc->n) {
    l_n_blocking = n_blocking_info[l_n_count].blocking;
    l_n_block_size = n_blocking_info[l_n_count].block_size;
    /* advance N */
    l_n_done += l_n_block_size;
    i_micro_kernel_config->n_blocking = l_n_blocking;
    if (l_n_blocking < i_xgemm_desc->n) {
      /* Open N loop */
      libxsmm_generator_gemm_header_nloop_amx( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config, l_n_blocking );
    }

    /* Generate M loop */
    libxsmm_generator_gemm_amx_kernel_mloop(io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, &n_blocking_info[l_n_count], m_blocking_info);

    if (l_n_blocking < i_xgemm_desc->n) {
      /* Close N loop */
      if (l_sw_pipeline_panels > 0) {
        libxsmm_x86_instruction_push_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
        libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_mov_instruction, LIBXSMM_X86_GP_REG_RSI, 0);
        if (l_sw_pipeline_A_preproc > 0) {
          libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF1_USE_OFFSET, LIBXSMM_X86_GP_REG_RSI );
        }
        if (l_sw_pipeline_B_preproc > 0) {
          libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF2_OFFSET, LIBXSMM_X86_GP_REG_RSI );
          libxsmm_generator_gemm_setval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_ELT_BUF2_USE_OFFSET, LIBXSMM_X86_GP_REG_RSI );
        }
        libxsmm_x86_instruction_pop_reg( io_generated_code, LIBXSMM_X86_GP_REG_RSI );
      }
      libxsmm_generator_gemm_footer_nloop_amx( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, l_n_blocking, l_n_done, m_assembly_loop_exists );
    }
    l_n_count++;
  }
}
