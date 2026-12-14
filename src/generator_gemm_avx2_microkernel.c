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
#include "generator_gemm_avx2_microkernel.h"
#include "generator_gemm_x86_regblock.h"
#include "generator_common_x86.h"
#include "generator_x86_instructions.h"


/* registers: A vectors 0..m-1, B broadcast m, accumulators 16-n*m..15 (F32/F64, no VNNI) */
LIBXSMM_API_INTERN
void libxsmm_generator_gemm_avx2_microkernel_areg( libxsmm_generated_code*            io_generated_code,
                                                   const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                   const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                   const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                   const unsigned int                 i_m_blocking,
                                                   const unsigned int                 i_n_blocking ) {
  const unsigned int l_m_blocking = LIBXSMM_UPDIV( i_m_blocking, i_micro_kernel_config->vector_length );
  const unsigned int l_vec_reg_acc_start = 16 - (i_n_blocking * l_m_blocking);
  const unsigned int l_b_reg = l_m_blocking;
  const unsigned int l_b_col_runtime_ld = ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0) ? 0 : libxsmm_is_runtime_set_ldb_gemm( i_xgemm_desc );
  unsigned int l_b_idx_reg = LIBXSMM_X86_GP_REG_UNDEF, l_b_scale = 0;
  unsigned int l_m, l_n;
  int l_b_offset = 0;

  if ( (l_m_blocking + 1) > l_vec_reg_acc_start ) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_REG_BLOCK );
    return;
  }

  /* load column vectors of A */
  for ( l_m = 0; l_m < l_m_blocking; l_m++ ) {
    const unsigned int l_mask = ( l_m == (l_m_blocking - 1) ) ? i_micro_kernel_config->use_masking_a_c : 0;
    if ( l_mask != 0 ) {
      libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_AVX2_MASK_PTR, i_gp_reg_mapping->gp_reg_help_2 );
      libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, LIBXSMM_X86_INSTR_VMOVUPS,
                                        i_gp_reg_mapping->gp_reg_help_2, LIBXSMM_X86_GP_REG_UNDEF, 0, 0, 'y', l_m, 0, 0, 0 );
    }
    libxsmm_x86_instruction_unified_vec_move( io_generated_code, i_micro_kernel_config->a_vmove_instruction,
                                              i_gp_reg_mapping->gp_reg_a, LIBXSMM_X86_GP_REG_UNDEF, 0,
                                              (i_micro_kernel_config->datatype_size_in) * (i_micro_kernel_config->vector_length) * l_m + i_micro_kernel_config->rb_a_disp,
                                              i_micro_kernel_config->vector_name, l_m, l_mask, l_m, 0 );
  }
  if ( 0 == i_micro_kernel_config->rb_kdisp ) {
    libxsmm_generator_gemm_x86_advance_ptr_by_ld_reg( io_generated_code, i_micro_kernel_config, libxsmm_is_runtime_set_lda_gemm( i_xgemm_desc ),
                                                      i_gp_reg_mapping->gp_reg_a, i_gp_reg_mapping->gp_reg_help_0, LIBXSMM_X86_GP_REG_UNDEF, 1,
                                                      (long long)i_xgemm_desc->lda*i_micro_kernel_config->datatype_size_in );
  }

  for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
    if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
      l_b_offset = l_n * i_micro_kernel_config->datatype_size_in;
    } else {
      l_b_offset = i_xgemm_desc->ldb * l_n * i_micro_kernel_config->datatype_size_in;
    }
    libxsmm_generator_gemm_x86_b_column_sib( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, l_b_col_runtime_ld,
                                             l_n, i_n_blocking, l_b_offset, 0, &l_b_idx_reg, &l_b_scale, &l_b_offset );
    libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, i_micro_kernel_config->b_vmove_instruction,
                                      i_gp_reg_mapping->gp_reg_b, l_b_idx_reg, l_b_scale, l_b_offset + i_micro_kernel_config->rb_b_disp,
                                      i_micro_kernel_config->vector_name, l_b_reg, 0, 1, 0 );
    if ( (l_n == (i_n_blocking - 1)) && (0 == i_micro_kernel_config->rb_kdisp) ) {
      if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
        l_b_offset = i_xgemm_desc->ldb * i_micro_kernel_config->datatype_size_in;
      } else {
        l_b_offset = i_micro_kernel_config->datatype_size_in;
      }
      libxsmm_generator_gemm_x86_advance_ptr_by_ld_reg( io_generated_code, i_micro_kernel_config,
                                                        ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0) ? libxsmm_is_runtime_set_ldb_gemm( i_xgemm_desc ) : 0,
                                                        i_gp_reg_mapping->gp_reg_b, i_gp_reg_mapping->gp_reg_help_1, i_gp_reg_mapping->gp_reg_help_2,
                                                        i_micro_kernel_config->datatype_size_in2, l_b_offset );
    }
    for ( l_m = 0; l_m < l_m_blocking; l_m++ ) {
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, i_micro_kernel_config->vmul_instruction, i_micro_kernel_config->vector_name,
                                                l_m, l_b_reg, l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
    }
  }
}


LIBXSMM_API_INTERN
void libxsmm_generator_gemm_avx2_kloop_kernel( libxsmm_generated_code*            io_generated_code,
                                               const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                               const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                               const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                               const unsigned int                 i_m_blocking,
                                               const unsigned int                 i_n_blocking,
                                               const unsigned int                 i_k_blocking )
{
  unsigned int l_k = 0;
  unsigned int l_k_pack_factor = 1;
  void (*l_generator_microkernel)(libxsmm_generated_code*, const libxsmm_gp_reg_mapping*, const libxsmm_micro_kernel_config*,
                                  const libxsmm_gemm_descriptor*, const unsigned int, const unsigned int);

  unsigned int l_is_Amxfp4_Bfp32_gemm = libxsmm_x86_is_Amxfp4_Bfp32_gemm(i_xgemm_desc);
  unsigned int l_is_Amxfp4_Bbf16_gemm = libxsmm_x86_is_Amxfp4_Bbf16_gemm(i_xgemm_desc);
  unsigned int l_is_Amxfp4_Bi8_gemm = libxsmm_x86_is_Amxfp4_Bi8_gemm(i_xgemm_desc);
  unsigned int l_is_Ai2_Bi8_gemm = libxsmm_x86_is_Ai2_Bi8_gemm(i_xgemm_desc);
  unsigned int l_is_Ai1_Bi8_gemm = libxsmm_x86_is_Ai1_Bi8_gemm(i_xgemm_desc);
  unsigned int l_is_i8_uu_ss_gemm = (LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) &&
                                    ( ( (LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) == 0) && (LIBXSMM_GEMM_GETENUM_B_UNSIGNED(i_xgemm_desc->datatype) == 0) ) ||
                                      ( (LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) >  0) && (LIBXSMM_GEMM_GETENUM_B_UNSIGNED(i_xgemm_desc->datatype) >  0) ) );

  if ( l_is_Amxfp4_Bfp32_gemm > 0 || l_is_Amxfp4_Bbf16_gemm > 0 || l_is_Amxfp4_Bi8_gemm > 0 ) {
    libxsmm_generator_gemm_avx2_microkernel_Amxfp4(io_generated_code, i_gp_reg_mapping, i_micro_kernel_config,
                                                   i_xgemm_desc, i_m_blocking, i_n_blocking, i_k_blocking);
    return;
  }

  /* select correct micro kernel */
  if ( (l_is_i8_uu_ss_gemm != 0) && (io_generated_code->arch < LIBXSMM_X86_AVX2_SRF) ) {
    l_generator_microkernel = libxsmm_generator_gemm_avx2_microkernel_int8_uu_ss_vnni_emu;
  } else if ( ( (LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) || (LIBXSMM_DATATYPE_I16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) ) &&
       (io_generated_code->arch < LIBXSMM_X86_AVX2_ADL) ) {
    l_generator_microkernel = libxsmm_generator_gemm_avx2_microkernel_int8_int16_vnni_emu;
  } else if ( (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) &&
              ((i_xgemm_desc->flags &  LIBXSMM_GEMM_FLAG_VNNI_A) > 0) &&
              (io_generated_code->arch < LIBXSMM_X86_AVX2_SRF) ) {
    l_generator_microkernel = libxsmm_generator_gemm_avx2_microkernel_bf16_vnni_emu;
  } else if ( (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) &&
              ((i_xgemm_desc->flags &  LIBXSMM_GEMM_FLAG_VNNI_A) == 0) ) {
    l_generator_microkernel = libxsmm_generator_gemm_avx2_microkernel_bf16_flat_emu;
  } else if ( (libxsmm_x86_is_f16_vnni_f32acc_emu_gemm( io_generated_code->arch, i_xgemm_desc ) != 0) &&
              ((i_xgemm_desc->flags &  LIBXSMM_GEMM_FLAG_VNNI_A) > 0) ) {
    l_generator_microkernel = libxsmm_generator_gemm_avx2_microkernel_f16_vnni_f16c;
  } else if ( ( (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) ||
                (libxsmm_x86_is_f16_vnni_f32acc_gemm( io_generated_code->arch, i_xgemm_desc ) != 0) ) &&
              ((i_xgemm_desc->flags &  LIBXSMM_GEMM_FLAG_VNNI_A) > 0) ) {
    l_generator_microkernel = libxsmm_generator_gemm_avx2_microkernel_bf16_vnni_srf;
  } else if (l_is_Ai2_Bi8_gemm > 0 &&  io_generated_code->arch == LIBXSMM_X86_AVX2_SRF) {
    l_generator_microkernel = libxsmm_generator_gemm_avx2_microkernel_int2int8_srf;
  } else if (l_is_Ai1_Bi8_gemm > 0 &&  io_generated_code->arch == LIBXSMM_X86_AVX2_SRF) {
    l_generator_microkernel = libxsmm_generator_gemm_avx2_microkernel_int1int8_srf;
  } else {
    l_generator_microkernel = libxsmm_generator_gemm_avx2_microkernel;
  }

  if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == LIBXSMM_GEMM_FLAG_VNNI_A ) {
    l_k_pack_factor = libxsmm_cpuid_dot_pack_factor( (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype) );
    if (l_is_Ai2_Bi8_gemm > 0 || l_is_Ai1_Bi8_gemm > 0) {
      l_k_pack_factor  = 4;
    }
  }

  if ( (0 != i_micro_kernel_config->rb_kdisp) && (l_generator_microkernel == libxsmm_generator_gemm_avx2_microkernel) && (1 == l_k_pack_factor) ) {
    /* one pointer advance per K block, K steps via displacements */
    libxsmm_micro_kernel_config l_cfg = *i_micro_kernel_config;
    const int l_a_step = (int)(i_xgemm_desc->lda * i_micro_kernel_config->datatype_size_in);
    const int l_b_step = (int)( ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0) ? i_xgemm_desc->ldb * i_micro_kernel_config->datatype_size_in2
                                                                                        : i_micro_kernel_config->datatype_size_in2 );
    for ( l_k = 0; l_k < i_k_blocking; ++l_k ) {
      l_cfg.rb_a_disp = (int)l_k * l_a_step;
      l_cfg.rb_b_disp = (int)l_k * l_b_step;
      l_generator_microkernel(io_generated_code, i_gp_reg_mapping, &l_cfg, i_xgemm_desc, i_m_blocking, i_n_blocking);
    }
    if ( i_k_blocking > 0 ) {
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_a, (long long)i_k_blocking * l_a_step );
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_b, (long long)i_k_blocking * l_b_step );
    }
    return;
  }

  for ( l_k = 0; l_k < i_k_blocking; l_k += l_k_pack_factor) {
    l_generator_microkernel(io_generated_code, i_gp_reg_mapping, i_micro_kernel_config,
                            i_xgemm_desc, i_m_blocking, i_n_blocking);
  }
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_avx2_microkernel_Amxfp4( libxsmm_generated_code*     io_generated_code,
                                              const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                              const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                              const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                              const unsigned int                 i_m_blocking,
                                              const unsigned int                 i_n_blocking,
                                              const int                          i_k )
{
  /* deriving register blocking from kernel config */
  unsigned int l_m_blocking = ( i_m_blocking % i_micro_kernel_config->vector_length == 0 ) ? i_m_blocking/i_micro_kernel_config->vector_length : (i_m_blocking/i_micro_kernel_config->vector_length)+1;
  /* register blocking counter in n */
  unsigned int l_n = 0;
  /* register blocking counter in m */
  unsigned int l_m = 0;
  /* start register of accumulator */
  unsigned int l_vec_reg_acc_start = 16 - (i_n_blocking * l_m_blocking);
  unsigned int l_tmp_reg_acc_start = l_vec_reg_acc_start - (i_n_blocking * l_m_blocking);
  unsigned int l_andmask_vreg = l_tmp_reg_acc_start - 1;
  unsigned int l_lut_mant_vreg = 0;
  unsigned int l_mask_sign_vreg = 1;
  unsigned int l_vreg_m_start = 2;
  unsigned int l_vreg_scf_start = 2;
  unsigned int l_vreg_n_start = l_vreg_m_start + 2 * l_m_blocking + 1;
  unsigned int l_i = 0;
  unsigned int l_k = 0;
  unsigned int l_k_unroll_factor = (i_n_blocking == 1) ? 16 : 4;
  unsigned int l_pf_dist = 16;
  unsigned int l_is_Amxfp4_Bbf16_gemm = libxsmm_x86_is_Amxfp4_Bbf16_gemm(i_xgemm_desc);
  unsigned int l_is_Amxfp4_Bi8_gemm = libxsmm_x86_is_Amxfp4_Bi8_gemm(i_xgemm_desc);
  unsigned int l_k_pack_factor = 2;

  if ( l_is_Amxfp4_Bi8_gemm > 0 ) {
    l_k_pack_factor = 4;
    l_k_unroll_factor = 8;
  }

  /* Load scale value GPR */
  if (((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS) == 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_OFFSET) == 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) == 0)) {
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_MXSCALE_PTR, i_gp_reg_mapping->gp_reg_scf );
  }

  if ((l_is_Amxfp4_Bbf16_gemm > 0) && (io_generated_code->arch < LIBXSMM_X86_AVX2_SRF)) {
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_SSE_AVX2_LP_HELPER_PTR, i_gp_reg_mapping->gp_reg_help_0 );
    libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, LIBXSMM_X86_INSTR_VMOVUPS,
                                      i_gp_reg_mapping->gp_reg_help_0, LIBXSMM_X86_GP_REG_UNDEF, 0, 0, 'y', l_andmask_vreg, 0, 0, 0 );
  }

  if (l_is_Amxfp4_Bi8_gemm > 0) {
    if (((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS) == 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_OFFSET) == 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) == 0)) {
      libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_BSCALE_PTR, i_gp_reg_mapping->gp_reg_zpt );
    } else {
      libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_BSCALE_BRGEMM_PTR, i_gp_reg_mapping->gp_reg_zpt );
    }
    if ( i_micro_kernel_config->use_masking_a_c != 0 ) {
      libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_AVX2_MASK_PTR, i_gp_reg_mapping->gp_reg_help_0 );
      libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, LIBXSMM_X86_INSTR_VMOVUPS,
                                        i_gp_reg_mapping->gp_reg_help_0, LIBXSMM_X86_GP_REG_UNDEF, 0, 0, 'y', l_andmask_vreg, 0, 0, 0 );
    }
  }

  /* Here we handle all K loop */
  /* Start of K loop */
  if (i_k > 32) {
    libxsmm_generator_generic_loop_header_no_idx_inc( io_generated_code, i_micro_kernel_config->io_loop_label_tracker, i_gp_reg_mapping->gp_reg_kloop, 0);
  }

  /* Here we set shallow regiters to zero */
  for (l_i = 0; l_i < i_n_blocking * l_m_blocking; l_i++) {
    libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, i_micro_kernel_config->vxor_instruction, i_micro_kernel_config->vector_name,
        l_tmp_reg_acc_start + l_i, l_tmp_reg_acc_start + l_i, l_tmp_reg_acc_start + l_i );
  }

  if ((32/l_k_pack_factor)/l_k_unroll_factor > 1) {
    libxsmm_generator_generic_loop_header_no_idx_inc( io_generated_code, i_micro_kernel_config->io_loop_label_tracker, i_gp_reg_mapping->gp_reg_help_0, 0);
  }

  for (l_k = 0; l_k < l_k_unroll_factor; l_k++) {
    for ( l_m = 0; l_m < l_m_blocking; l_m++ ) {
      unsigned int l_m_vreg_k0 = l_vreg_m_start + 2 * l_m + 0;
      unsigned int l_m_vreg_k1 = l_vreg_m_start + 2 * l_m + 1;
      unsigned int l_tmp_vreg = l_vreg_m_start + 2 * l_m_blocking;
      unsigned int l_n_vreg_k0 = l_vreg_m_start + 3;
      unsigned int l_n_vreg_k1 = l_vreg_m_start + 4;

      if (i_n_blocking == 1) {
        l_m_vreg_k0 = l_vreg_m_start + 0;
        l_m_vreg_k1 = l_vreg_m_start + 1;
        if (l_is_Amxfp4_Bi8_gemm > 0) {
          l_m_vreg_k1 = l_vreg_m_start + 1 + l_m;
          l_n_vreg_k0 = l_vreg_m_start + 1 + l_m_blocking;
          l_n_vreg_k1 = l_vreg_m_start + 1 + l_m_blocking;
        }
        l_tmp_vreg  = l_vreg_m_start + 2;
      }

      if (l_is_Amxfp4_Bi8_gemm > 0) {
        if (l_k % 2 == 0) {
          if ((i_n_blocking == 1) && (i_micro_kernel_config->use_masking_a_c != 0) && (l_m == (l_m_blocking - 1)) && (l_m_blocking == 4)) {
            l_andmask_vreg = l_m_vreg_k0;
            libxsmm_x86_instruction_push_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
            libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_AVX2_MASK_PTR, i_gp_reg_mapping->gp_reg_help_0 );
            libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, LIBXSMM_X86_INSTR_VMOVUPS,
                i_gp_reg_mapping->gp_reg_help_0, LIBXSMM_X86_GP_REG_UNDEF, 0, 0, 'y', l_andmask_vreg, 0, 0, 0 );
            libxsmm_x86_instruction_pop_reg( io_generated_code, i_gp_reg_mapping->gp_reg_help_0 );
          }
          libxsmm_x86_instruction_unified_vec_move( io_generated_code,
                                        i_micro_kernel_config->a_vmove_instruction,
                                        i_gp_reg_mapping->gp_reg_a,
                                        LIBXSMM_X86_GP_REG_UNDEF, 0,
                                        i_micro_kernel_config->datatype_size_in * i_micro_kernel_config->vector_length * l_m * l_k_pack_factor + (l_k/2) * i_xgemm_desc->lda * i_micro_kernel_config->datatype_size_in * l_k_pack_factor,
                                        i_micro_kernel_config->vector_name,
                                        l_m_vreg_k0, ( l_m == (l_m_blocking - 1) ) ? i_micro_kernel_config->use_masking_a_c : 0, l_andmask_vreg, 0 );
        }
      } else {
        if ( ( l_m == (l_m_blocking - 1) ) && (i_micro_kernel_config->use_masking_a_c != 0) ) {
          libxsmm_generator_maskedload_8bit_avx2( io_generated_code, i_gp_reg_mapping->gp_reg_help_1,
                                                i_gp_reg_mapping->gp_reg_a, LIBXSMM_X86_GP_REG_UNDEF, 0,
                                                i_micro_kernel_config->datatype_size_in * i_micro_kernel_config->vector_length * l_m + l_k * i_xgemm_desc->lda * i_micro_kernel_config->datatype_size_in,
                                                l_m_vreg_k0, i_m_blocking % i_micro_kernel_config->vector_length );
          libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VPMOVZXBD, i_micro_kernel_config->vector_name, l_m_vreg_k0, l_m_vreg_k0);
        } else {
          libxsmm_x86_instruction_vec_move( io_generated_code, io_generated_code->arch, LIBXSMM_X86_INSTR_VPMOVZXBD,
              i_gp_reg_mapping->gp_reg_a, LIBXSMM_X86_GP_REG_UNDEF, 0,
              i_micro_kernel_config->datatype_size_in * i_micro_kernel_config->vector_length * l_m + l_k * i_xgemm_desc->lda * i_micro_kernel_config->datatype_size_in,
              i_micro_kernel_config->vector_name, l_m_vreg_k0, 0, 0, 0 );
        }
      }
      if (l_k % 8 == 0) {
        libxsmm_x86_instruction_prefetch(io_generated_code,
            LIBXSMM_X86_INSTR_PREFETCHT0,
            i_gp_reg_mapping->gp_reg_a,
            LIBXSMM_X86_GP_REG_UNDEF, 0,
            i_micro_kernel_config->datatype_size_in * i_micro_kernel_config->vector_length * l_m + l_k * i_xgemm_desc->lda * i_micro_kernel_config->datatype_size_in + l_pf_dist * 64);
      }

      if (l_is_Amxfp4_Bi8_gemm > 0) {
        if (l_k % 2 == 0) {
          libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSRLD_I,  i_micro_kernel_config->vector_name, l_m_vreg_k0, l_m_vreg_k1, 4 );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPANDD, i_micro_kernel_config->vector_name, l_m_vreg_k0, l_mask_sign_vreg, l_m_vreg_k0 );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPANDD, i_micro_kernel_config->vector_name, l_m_vreg_k1, l_mask_sign_vreg, l_m_vreg_k1 );
          libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSHUFB, 'y', l_m_vreg_k0, l_lut_mant_vreg, l_m_vreg_k0, 0, 0, 0, 0 );
          libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSHUFB, 'y', l_m_vreg_k1, l_lut_mant_vreg, l_m_vreg_k1, 0, 0, 0, 0 );
        }
      } else {
        libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSRLD_I, i_micro_kernel_config->vector_name, l_m_vreg_k0, l_m_vreg_k1, 4);

        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMPS, i_micro_kernel_config->vector_name, l_lut_mant_vreg, l_m_vreg_k0, l_tmp_vreg);
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPANDD, i_micro_kernel_config->vector_name, l_m_vreg_k0, l_mask_sign_vreg, l_m_vreg_k0 );
        libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSLLD_I, i_micro_kernel_config->vector_name, l_m_vreg_k0, l_m_vreg_k0, 28);
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPORD, i_micro_kernel_config->vector_name, l_tmp_vreg, l_m_vreg_k0, l_m_vreg_k0);

        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPERMPS, i_micro_kernel_config->vector_name, l_lut_mant_vreg, l_m_vreg_k1, l_tmp_vreg);
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPANDD, i_micro_kernel_config->vector_name, l_m_vreg_k1, l_mask_sign_vreg, l_m_vreg_k1 );
        libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSLLD_I, i_micro_kernel_config->vector_name, l_m_vreg_k1, l_m_vreg_k1, 28);
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPORD, i_micro_kernel_config->vector_name, l_tmp_vreg, l_m_vreg_k1, l_m_vreg_k1);
      }

      /* Increase A for next K iteration */
      if (l_m == l_m_blocking-1 && l_k == l_k_unroll_factor-1) {
        unsigned int l_pack_adjust = (l_is_Amxfp4_Bi8_gemm > 0) ? 2 : 1;
        libxsmm_x86_instruction_alu_imm( io_generated_code,
                                     i_micro_kernel_config->alu_add_instruction,
                                     i_gp_reg_mapping->gp_reg_a,
                                     (long long)i_xgemm_desc->lda*l_k_unroll_factor*i_micro_kernel_config->datatype_size_in*l_pack_adjust );
      }

      if (i_n_blocking == 1 && l_is_Amxfp4_Bi8_gemm == 0) {
        if (l_m == 0) {
          /* Load even k  */
          libxsmm_x86_instruction_vec_move( io_generated_code,
                                        i_micro_kernel_config->instruction_set,
                                        i_micro_kernel_config->b_vmove_instruction,
                                        i_gp_reg_mapping->gp_reg_b,
                                        LIBXSMM_X86_GP_REG_UNDEF, 0,
                                        i_xgemm_desc->ldb * 0 * i_micro_kernel_config->datatype_size_in2 + 0 + l_k*2*i_micro_kernel_config->datatype_size_in2,
                                        i_micro_kernel_config->vector_name,
                                        l_n_vreg_k0, 0, 1, 0 );

          if ((l_is_Amxfp4_Bbf16_gemm == 0) || (io_generated_code->arch >= LIBXSMM_X86_AVX2_SRF)) {
            /* Load odd k  */
            libxsmm_x86_instruction_vec_move( io_generated_code,
                                          i_micro_kernel_config->instruction_set,
                                          i_micro_kernel_config->b_vmove_instruction,
                                          i_gp_reg_mapping->gp_reg_b,
                                          LIBXSMM_X86_GP_REG_UNDEF, 0,
                                          i_xgemm_desc->ldb * 0 * i_micro_kernel_config->datatype_size_in2 + i_micro_kernel_config->datatype_size_in2  + l_k*2*i_micro_kernel_config->datatype_size_in2 ,
                                          i_micro_kernel_config->vector_name,
                                          l_n_vreg_k1, 0, 1, 0 );
          } else {
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPANDD,
                                                         i_micro_kernel_config->vector_name,
                                                         l_n_vreg_k0, l_andmask_vreg, l_n_vreg_k1 );

            libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSLLD_I,
                                                         i_micro_kernel_config->vector_name,
                                                         l_n_vreg_k0, l_n_vreg_k0, 16 );
          }
        }
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                  i_micro_kernel_config->vmul_instruction,
                                                  i_micro_kernel_config->vector_name,
                                                  l_n_vreg_k0,
                                                  l_m_vreg_k0,
                                                  l_tmp_reg_acc_start + l_m + (l_m_blocking * 0) );
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                  i_micro_kernel_config->vmul_instruction,
                                                  i_micro_kernel_config->vector_name,
                                                  l_n_vreg_k1,
                                                  l_m_vreg_k1,
                                                  l_tmp_reg_acc_start + l_m + (l_m_blocking * 0) );
      }

      if (i_n_blocking == 1 && l_is_Amxfp4_Bi8_gemm > 0) {
        if (l_m == 0) {
          /* Load 4k  */
          libxsmm_x86_instruction_vec_move( io_generated_code,
                                        i_micro_kernel_config->instruction_set,
                                        i_micro_kernel_config->b_vmove_instruction,
                                        i_gp_reg_mapping->gp_reg_b,
                                        LIBXSMM_X86_GP_REG_UNDEF, 0,
                                        i_xgemm_desc->ldb * 0 * i_micro_kernel_config->datatype_size_in2 + 0 + l_k*l_k_pack_factor*i_micro_kernel_config->datatype_size_in2,
                                        i_micro_kernel_config->vector_name,
                                        l_n_vreg_k0, 0, 1, 0 );
        }
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                  i_micro_kernel_config->vmul_instruction,
                                                  i_micro_kernel_config->vector_name,
                                                  l_n_vreg_k0,
                                                  (l_k % 2 == 0) ? l_m_vreg_k0 : l_m_vreg_k1,
                                                  l_tmp_reg_acc_start + l_m + (l_m_blocking * 0) );
      }

    }

    if (i_n_blocking != 1 && l_is_Amxfp4_Bi8_gemm == 0) {
      for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
        unsigned int l_n_vreg_k0 = l_vreg_n_start;
        unsigned int l_n_vreg_k1 = l_vreg_n_start + 1;
        /* Load even k  */
        libxsmm_x86_instruction_vec_move( io_generated_code,
                                      i_micro_kernel_config->instruction_set,
                                      i_micro_kernel_config->b_vmove_instruction,
                                      i_gp_reg_mapping->gp_reg_b,
                                      LIBXSMM_X86_GP_REG_UNDEF, 0,
                                      i_xgemm_desc->ldb * l_n * i_micro_kernel_config->datatype_size_in2 + 0 + l_k*2*i_micro_kernel_config->datatype_size_in2,
                                      i_micro_kernel_config->vector_name,
                                      l_n_vreg_k0, 0, 1, 0 );
        if ((l_is_Amxfp4_Bbf16_gemm == 0) || (io_generated_code->arch >= LIBXSMM_X86_AVX2_SRF)) {
          /* Load odd k  */
          libxsmm_x86_instruction_vec_move( io_generated_code,
                                        i_micro_kernel_config->instruction_set,
                                        i_micro_kernel_config->b_vmove_instruction,
                                        i_gp_reg_mapping->gp_reg_b,
                                        LIBXSMM_X86_GP_REG_UNDEF, 0,
                                        i_xgemm_desc->ldb * l_n * i_micro_kernel_config->datatype_size_in2 + i_micro_kernel_config->datatype_size_in2  + l_k*2*i_micro_kernel_config->datatype_size_in2,
                                        i_micro_kernel_config->vector_name,
                                        l_n_vreg_k1, 0, 1, 0 );
        } else {
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPANDD,
                                                       i_micro_kernel_config->vector_name,
                                                       l_n_vreg_k0, l_andmask_vreg, l_n_vreg_k1 );
          libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSLLD_I,
                                                       i_micro_kernel_config->vector_name,
                                                       l_n_vreg_k0, l_n_vreg_k0, 16 );
        }

        for ( l_m = 0; l_m < l_m_blocking; l_m++ ) {
          unsigned int l_m_vreg_k0 = l_vreg_m_start + 2 * l_m + 0;
          unsigned int l_m_vreg_k1 = l_vreg_m_start + 2 * l_m + 1;
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                    i_micro_kernel_config->vmul_instruction,
                                                    i_micro_kernel_config->vector_name,
                                                    l_n_vreg_k0,
                                                    l_m_vreg_k0,
                                                    l_tmp_reg_acc_start + l_m + (l_m_blocking * l_n) );
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                    i_micro_kernel_config->vmul_instruction,
                                                    i_micro_kernel_config->vector_name,
                                                    l_n_vreg_k1,
                                                    l_m_vreg_k1,
                                                    l_tmp_reg_acc_start + l_m + (l_m_blocking * l_n) );

        }
      }
    }

    if (i_n_blocking != 1 && l_is_Amxfp4_Bi8_gemm > 0) {
      for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
        unsigned int l_n_vreg_k0 = l_vreg_n_start;
        /* Load 4k  */
        libxsmm_x86_instruction_vec_move( io_generated_code,
                                      i_micro_kernel_config->instruction_set,
                                      i_micro_kernel_config->b_vmove_instruction,
                                      i_gp_reg_mapping->gp_reg_b,
                                      LIBXSMM_X86_GP_REG_UNDEF, 0,
                                      i_xgemm_desc->ldb * l_n * i_micro_kernel_config->datatype_size_in2 + 0 + l_k*l_k_pack_factor*i_micro_kernel_config->datatype_size_in2,
                                      i_micro_kernel_config->vector_name,
                                      l_n_vreg_k0, 0, 1, 0 );
        for ( l_m = 0; l_m < l_m_blocking; l_m++ ) {
          unsigned int l_m_vreg_k0 = l_vreg_m_start + 2 * l_m + 0;
          unsigned int l_m_vreg_k1 = l_vreg_m_start + 2 * l_m + 1;
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                    i_micro_kernel_config->vmul_instruction,
                                                    i_micro_kernel_config->vector_name,
                                                    l_n_vreg_k0,
                                                    (l_k % 2 == 0) ? l_m_vreg_k0 : l_m_vreg_k1,
                                                    l_tmp_reg_acc_start + l_m + (l_m_blocking * l_n) );
        }
      }
    }
  }

  /* Increase B for next K iteration */
  libxsmm_x86_instruction_alu_imm( io_generated_code,
                               i_micro_kernel_config->alu_add_instruction,
                               i_gp_reg_mapping->gp_reg_b,
                               (long long)l_k_pack_factor*l_k_unroll_factor*i_micro_kernel_config->datatype_size_in2 );

  if ((32/l_k_pack_factor)/l_k_unroll_factor > 1) {
    libxsmm_generator_generic_loop_footer_with_idx_inc( io_generated_code, i_micro_kernel_config->io_loop_label_tracker, i_gp_reg_mapping->gp_reg_help_0, 1, (32/l_k_pack_factor)/l_k_unroll_factor);
  }

  /* Scale actual F32 accumulators with partial result and scaling factor */
  if (l_is_Amxfp4_Bi8_gemm > 0) {
    for ( l_m = 0; l_m < l_m_blocking; l_m++ ) {
      unsigned int l_scf_vreg = l_vreg_scf_start;
      unsigned int l_scf_b_vreg = l_vreg_scf_start + 1;
      /* Load weight scale factor */
      if ( ( l_m == (l_m_blocking - 1) ) && (i_micro_kernel_config->use_masking_a_c != 0) ) {
        libxsmm_generator_maskedload_8bit_avx2( io_generated_code, i_gp_reg_mapping->gp_reg_help_1,
                                              i_gp_reg_mapping->gp_reg_scf, LIBXSMM_X86_GP_REG_UNDEF, 0,
                                              i_micro_kernel_config->datatype_size_in * i_micro_kernel_config->vector_length * l_m,
                                              l_scf_vreg, i_m_blocking % i_micro_kernel_config->vector_length );
        libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VPMOVZXBD, i_micro_kernel_config->vector_name, l_scf_vreg, l_scf_vreg);
      } else {
        libxsmm_x86_instruction_vec_move( io_generated_code, io_generated_code->arch, LIBXSMM_X86_INSTR_VPMOVZXBD,
            i_gp_reg_mapping->gp_reg_scf, LIBXSMM_X86_GP_REG_UNDEF, 0,
            i_micro_kernel_config->datatype_size_in * i_micro_kernel_config->vector_length * l_m,
            i_micro_kernel_config->vector_name, l_scf_vreg, 0, 0, 0 );

      }
      libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSLLD_I, i_micro_kernel_config->vector_name, l_scf_vreg, l_scf_vreg, 23);

      for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
        /* Convert i32 accumulator to f32  */
        libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTDQ2PS, i_micro_kernel_config->vector_name, l_tmp_reg_acc_start + l_m + (l_m_blocking * l_n), l_tmp_reg_acc_start + l_m + (l_m_blocking * l_n) );
        /* Load B scale factors */
        libxsmm_x86_instruction_vec_move( io_generated_code,
                                      i_micro_kernel_config->instruction_set,
                                      i_micro_kernel_config->b_vmove_instruction,
                                      i_gp_reg_mapping->gp_reg_zpt,
                                      LIBXSMM_X86_GP_REG_UNDEF, 0,
                                      (i_xgemm_desc->ldb/8) * l_n,
                                      i_micro_kernel_config->vector_name,
                                      l_scf_b_vreg, 0, 1, 0 );
        /* Multiply scaling factors  */
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                  LIBXSMM_X86_INSTR_VMULPS,
                                                  i_micro_kernel_config->vector_name,
                                                  l_scf_b_vreg,
                                                  l_scf_vreg,
                                                  l_scf_b_vreg );

        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                  LIBXSMM_X86_INSTR_VFMADD231PS,
                                                  i_micro_kernel_config->vector_name,
                                                  l_tmp_reg_acc_start + l_m + (l_m_blocking * l_n),
                                                  l_scf_b_vreg,
                                                  l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
      }
    }
  } else {
    for ( l_m = 0; l_m < l_m_blocking; l_m++ ) {
      unsigned int l_scf_vreg = l_vreg_scf_start + l_m;

      if ( ( l_m == (l_m_blocking - 1) ) && (i_micro_kernel_config->use_masking_a_c != 0) ) {
        libxsmm_generator_maskedload_8bit_avx2( io_generated_code, i_gp_reg_mapping->gp_reg_help_1,
                                              i_gp_reg_mapping->gp_reg_scf, LIBXSMM_X86_GP_REG_UNDEF, 0,
                                              i_micro_kernel_config->datatype_size_in * i_micro_kernel_config->vector_length * l_m,
                                              l_scf_vreg, i_m_blocking % i_micro_kernel_config->vector_length );
        libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VPMOVZXBD, i_micro_kernel_config->vector_name, l_scf_vreg, l_scf_vreg);
      } else {
        libxsmm_x86_instruction_vec_move( io_generated_code, io_generated_code->arch, LIBXSMM_X86_INSTR_VPMOVZXBD,
            i_gp_reg_mapping->gp_reg_scf, LIBXSMM_X86_GP_REG_UNDEF, 0,
            i_micro_kernel_config->datatype_size_in * i_micro_kernel_config->vector_length * l_m,
            i_micro_kernel_config->vector_name, l_scf_vreg, 0, 0, 0 );

      }
      libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSLLD_I, i_micro_kernel_config->vector_name, l_scf_vreg, l_scf_vreg, 23);

      for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                  i_micro_kernel_config->vmul_instruction,
                                                  i_micro_kernel_config->vector_name,
                                                  l_tmp_reg_acc_start + l_m + (l_m_blocking * l_n),
                                                  l_scf_vreg,
                                                  l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
      }
    }
  }

  if (i_k > 32) {
    /* Adjust scf pointer */
    libxsmm_x86_instruction_alu_imm( io_generated_code,
                                 i_micro_kernel_config->alu_add_instruction,
                                 i_gp_reg_mapping->gp_reg_scf,
                                 (long long)i_xgemm_desc->lda*i_micro_kernel_config->datatype_size_in );
    if (l_is_Amxfp4_Bi8_gemm > 0) {
      libxsmm_x86_instruction_alu_imm( io_generated_code,
                                   i_micro_kernel_config->alu_add_instruction,
                                   i_gp_reg_mapping->gp_reg_zpt,
                                   (long long)4*i_micro_kernel_config->datatype_size_in2 );
    }
    /* End of K loop */
    libxsmm_generator_generic_loop_footer_with_idx_inc( io_generated_code, i_micro_kernel_config->io_loop_label_tracker, i_gp_reg_mapping->gp_reg_kloop, 32, i_k);
  }
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_avx2_microkernel( libxsmm_generated_code*            io_generated_code,
                                              const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                              const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                              const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                              const unsigned int                 i_m_blocking,
                                              const unsigned int                 i_n_blocking )
{
  /* deriving register blocking from kernel config */
  unsigned int l_m_blocking = ( i_m_blocking % i_micro_kernel_config->vector_length == 0 ) ? i_m_blocking/i_micro_kernel_config->vector_length : (i_m_blocking/i_micro_kernel_config->vector_length)+1;
  /* register blocking counter in n */
  unsigned int l_n = 0;
  /* register blocking counter in m */
  unsigned int l_m = 0;
  /* start register of accumulator */
  unsigned int l_vec_reg_acc_start = 16 - (i_n_blocking * l_m_blocking);
  /* temp variable for b-offset to handle no-trans/trans B */
  int l_b_offset = 0;
  unsigned int l_b_idx_reg = LIBXSMM_X86_GP_REG_UNDEF, l_b_scale = 0;
  /* only the non-trans B column addressing depends on ldb */
  const unsigned int l_b_col_runtime_ld = ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0) ? 0 : libxsmm_is_runtime_set_ldb_gemm( i_xgemm_desc );
  /* k packing factor for VNNI */
  unsigned int l_k_pack_factor = 1;

  if ( i_micro_kernel_config->rb_layout == LIBXSMM_X86_RB_LAYOUT_AREG ) {
    libxsmm_generator_gemm_avx2_microkernel_areg( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, i_m_blocking, i_n_blocking );
    return;
  }

  /* for VNNI we are stepping through to pack ks */
  if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == LIBXSMM_GEMM_FLAG_VNNI_A ) {
    l_k_pack_factor = libxsmm_cpuid_dot_pack_factor( (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype) );
  }

  if (l_m_blocking == 1) {
    if ( i_micro_kernel_config->use_masking_a_c != 0 ) {
      libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_AVX2_MASK_PTR, i_gp_reg_mapping->gp_reg_help_2 );
      libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, LIBXSMM_X86_INSTR_VMOVUPS,
                                        i_gp_reg_mapping->gp_reg_help_2, LIBXSMM_X86_GP_REG_UNDEF, 0, 0, 'y', i_n_blocking, 0, 0, 0 );
    }

    /* load column vectors of A */
    libxsmm_x86_instruction_unified_vec_move( io_generated_code,
                                  i_micro_kernel_config->a_vmove_instruction,
                                  i_gp_reg_mapping->gp_reg_a,
                                  LIBXSMM_X86_GP_REG_UNDEF, 0,
                                  i_micro_kernel_config->rb_a_disp,
                                  i_micro_kernel_config->vector_name,
                                  i_n_blocking, i_micro_kernel_config->use_masking_a_c, i_n_blocking, 0 );
    /* loop over columns of B */
    for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
      /* post increment of a pointer early */
      if ( (l_n == 0) && (0 == i_micro_kernel_config->rb_kdisp) ) {
        libxsmm_generator_gemm_x86_advance_ptr_by_ld_reg( io_generated_code, i_micro_kernel_config, libxsmm_is_runtime_set_lda_gemm( i_xgemm_desc ),
                                                          i_gp_reg_mapping->gp_reg_a, i_gp_reg_mapping->gp_reg_help_0, LIBXSMM_X86_GP_REG_UNDEF, 1,
                                                          (long long)i_xgemm_desc->lda*i_micro_kernel_config->datatype_size_in*l_k_pack_factor );
      }

      /* handle trans B */
      if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
        l_b_offset = l_n * i_micro_kernel_config->datatype_size_in * l_k_pack_factor;
      } else {
        l_b_offset = i_xgemm_desc->ldb * l_n * i_micro_kernel_config->datatype_size_in;
      }
      libxsmm_generator_gemm_x86_b_column_sib( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, l_b_col_runtime_ld,
                                               l_n, i_n_blocking, l_b_offset, 0, &l_b_idx_reg, &l_b_scale, &l_b_offset );

      libxsmm_x86_instruction_vec_move( io_generated_code,
                                    i_micro_kernel_config->instruction_set,
                                    i_micro_kernel_config->b_vmove_instruction,
                                    i_gp_reg_mapping->gp_reg_b,
                                    l_b_idx_reg, l_b_scale,
                                    l_b_offset + i_micro_kernel_config->rb_b_disp,
                                    i_micro_kernel_config->vector_name,
                                    l_n, 0, 1, 0 );

      if ( (l_n == (i_n_blocking -1)) && (0 == i_micro_kernel_config->rb_kdisp) ) {
        /* handle trans B */
        if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
          l_b_offset = i_xgemm_desc->ldb * i_micro_kernel_config->datatype_size_in;
        } else {
          l_b_offset = i_micro_kernel_config->datatype_size_in * l_k_pack_factor;
        }

        /* only the trans-B advance depends on ldb */
        libxsmm_generator_gemm_x86_advance_ptr_by_ld_reg( io_generated_code, i_micro_kernel_config,
                                                          ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0) ? libxsmm_is_runtime_set_ldb_gemm( i_xgemm_desc ) : 0,
                                                          i_gp_reg_mapping->gp_reg_b, i_gp_reg_mapping->gp_reg_help_1, i_gp_reg_mapping->gp_reg_help_2,
                                                          i_micro_kernel_config->datatype_size_in2, l_b_offset );
      }

      /* issue fma */
      if ( LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) ) {
        if ( (LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) > 0) && (LIBXSMM_GEMM_GETENUM_B_UNSIGNED(i_xgemm_desc->datatype) == 0) ) {
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                    LIBXSMM_X86_INSTR_VPDPBUSD,
                                                    i_micro_kernel_config->vector_name,
                                                    l_n,
                                                    i_n_blocking,
                                                    l_vec_reg_acc_start + l_n );
        } else if ( (LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) == 0) && (LIBXSMM_GEMM_GETENUM_B_UNSIGNED(i_xgemm_desc->datatype) > 0) ) {
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                    LIBXSMM_X86_INSTR_VPDPBUSD,
                                                    i_micro_kernel_config->vector_name,
                                                    i_n_blocking,
                                                    l_n,
                                                    l_vec_reg_acc_start + l_n );
        } else if ( (LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) == 0) && (LIBXSMM_GEMM_GETENUM_B_UNSIGNED(i_xgemm_desc->datatype) == 0) ) {
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                    LIBXSMM_X86_INSTR_VPDPBSSD,
                                                    i_micro_kernel_config->vector_name,
                                                    i_n_blocking,
                                                    l_n,
                                                    l_vec_reg_acc_start + l_n );
        } else {
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                    LIBXSMM_X86_INSTR_VPDPBUUD,
                                                    i_micro_kernel_config->vector_name,
                                                    i_n_blocking,
                                                    l_n,
                                                    l_vec_reg_acc_start + l_n );
        }
      } else {
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                  i_micro_kernel_config->vmul_instruction,
                                                  i_micro_kernel_config->vector_name,
                                                  i_n_blocking,
                                                  l_n,
                                                  l_vec_reg_acc_start + l_n );
      }
    }
  } else {
    /* broadcast from B -> into vec registers 0 to i_n_blocking */
    for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
      /* handle trans B */
      if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
        l_b_offset = l_n * i_micro_kernel_config->datatype_size_in * l_k_pack_factor;
      } else {
        l_b_offset = i_xgemm_desc->ldb * l_n * i_micro_kernel_config->datatype_size_in;
      }
      libxsmm_generator_gemm_x86_b_column_sib( io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, l_b_col_runtime_ld,
                                               l_n, i_n_blocking, l_b_offset, 0, &l_b_idx_reg, &l_b_scale, &l_b_offset );

      libxsmm_x86_instruction_vec_move( io_generated_code,
                                        i_micro_kernel_config->instruction_set,
                                        i_micro_kernel_config->b_vmove_instruction,
                                        i_gp_reg_mapping->gp_reg_b,
                                        l_b_idx_reg, l_b_scale,
                                        l_b_offset + i_micro_kernel_config->rb_b_disp,
                                        i_micro_kernel_config->vector_name,
                                        l_n, 0, 1, 0 );
    }
    /* handle trans B */
    if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
      l_b_offset = i_xgemm_desc->ldb * i_micro_kernel_config->datatype_size_in;
    } else {
      l_b_offset = i_micro_kernel_config->datatype_size_in * l_k_pack_factor;
    }

    /* only the trans-B advance depends on ldb */
    if ( 0 == i_micro_kernel_config->rb_kdisp ) {
      libxsmm_generator_gemm_x86_advance_ptr_by_ld_reg( io_generated_code, i_micro_kernel_config,
                                                        ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0) ? libxsmm_is_runtime_set_ldb_gemm( i_xgemm_desc ) : 0,
                                                        i_gp_reg_mapping->gp_reg_b, i_gp_reg_mapping->gp_reg_help_1, i_gp_reg_mapping->gp_reg_help_2,
                                                        i_micro_kernel_config->datatype_size_in2, l_b_offset );
    }

    if (l_m_blocking == 4) {
      /* load column vectors of A and multiply with all broadcasted row entries of B */
      for ( l_m = 0; l_m < l_m_blocking; l_m++ ) {
        if ( ( l_m == (l_m_blocking - 1) ) && (i_micro_kernel_config->use_masking_a_c != 0) ) {
          libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_AVX2_MASK_PTR, i_gp_reg_mapping->gp_reg_help_2 );
          libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, LIBXSMM_X86_INSTR_VMOVUPS,
                                            i_gp_reg_mapping->gp_reg_help_2, LIBXSMM_X86_GP_REG_UNDEF, 0, 0, 'y', i_n_blocking, 0, 0, 0 );
        }

        libxsmm_x86_instruction_unified_vec_move( io_generated_code,
                                      i_micro_kernel_config->a_vmove_instruction,
                                      i_gp_reg_mapping->gp_reg_a,
                                      LIBXSMM_X86_GP_REG_UNDEF, 0,
                                      (i_micro_kernel_config->datatype_size_in) * (i_micro_kernel_config->vector_length) * l_m * l_k_pack_factor + i_micro_kernel_config->rb_a_disp,
                                      i_micro_kernel_config->vector_name,
                                      i_n_blocking, ( l_m == (l_m_blocking - 1) ) ? i_micro_kernel_config->use_masking_a_c : 0, i_n_blocking, 0 );

        for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
          /* post increment early */
          if ( (l_m == (l_m_blocking-1)) && (l_n == 0) && (0 == i_micro_kernel_config->rb_kdisp) ) {
            libxsmm_generator_gemm_x86_advance_ptr_by_ld_reg( io_generated_code, i_micro_kernel_config, libxsmm_is_runtime_set_lda_gemm( i_xgemm_desc ),
                                                              i_gp_reg_mapping->gp_reg_a, i_gp_reg_mapping->gp_reg_help_0, LIBXSMM_X86_GP_REG_UNDEF, 1,
                                                              (long long)i_xgemm_desc->lda*i_micro_kernel_config->datatype_size_in * l_k_pack_factor );
          }
          /* issue fma */
          if ( LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) ) {
            if ( (LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) > 0) && (LIBXSMM_GEMM_GETENUM_B_UNSIGNED(i_xgemm_desc->datatype) == 0) ) {
              libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                        LIBXSMM_X86_INSTR_VPDPBUSD,
                                                        i_micro_kernel_config->vector_name,
                                                        l_n,
                                                        i_n_blocking,
                                                        l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
            } else if ( (LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) == 0) && (LIBXSMM_GEMM_GETENUM_B_UNSIGNED(i_xgemm_desc->datatype) > 0) ) {
              libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                        LIBXSMM_X86_INSTR_VPDPBUSD,
                                                        i_micro_kernel_config->vector_name,
                                                        i_n_blocking,
                                                        l_n,
                                                        l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
            } else if ( (LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) == 0) && (LIBXSMM_GEMM_GETENUM_B_UNSIGNED(i_xgemm_desc->datatype) == 0) ) {
              libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                        LIBXSMM_X86_INSTR_VPDPBSSD,
                                                        i_micro_kernel_config->vector_name,
                                                        i_n_blocking,
                                                        l_n,
                                                        l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
            } else {
              libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                        LIBXSMM_X86_INSTR_VPDPBUUD,
                                                        i_micro_kernel_config->vector_name,
                                                        i_n_blocking,
                                                        l_n,
                                                        l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
            }
          } else {
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                      i_micro_kernel_config->vmul_instruction,
                                                      i_micro_kernel_config->vector_name,
                                                      i_n_blocking,
                                                      l_n,
                                                      l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
          }
        }
      }
    } else {
      /* load column vectors of A and multiply with all broadcasted row entries of B */
      for ( l_m = 0; l_m < l_m_blocking; l_m++ ) {
        if ( ( l_m == (l_m_blocking - 1) ) && (i_micro_kernel_config->use_masking_a_c != 0) ) {
          libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_AVX2_MASK_PTR, i_gp_reg_mapping->gp_reg_help_2 );
          libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, LIBXSMM_X86_INSTR_VMOVUPS,
                                            i_gp_reg_mapping->gp_reg_help_2, LIBXSMM_X86_GP_REG_UNDEF, 0, 0, 'y', i_n_blocking+l_m, 0, 0, 0 );
        }

        libxsmm_x86_instruction_unified_vec_move( io_generated_code,
                                      i_micro_kernel_config->a_vmove_instruction,
                                      i_gp_reg_mapping->gp_reg_a,
                                      LIBXSMM_X86_GP_REG_UNDEF, 0,
                                      (i_micro_kernel_config->datatype_size_in) * (i_micro_kernel_config->vector_length) * l_m * l_k_pack_factor + i_micro_kernel_config->rb_a_disp,
                                      i_micro_kernel_config->vector_name,
                                      i_n_blocking+l_m, ( l_m == (l_m_blocking - 1) ) ? i_micro_kernel_config->use_masking_a_c : 0, i_n_blocking+l_m, 0 );
      }
      for ( l_m = 0; l_m < l_m_blocking; l_m++ ) {
        for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
          /* post increment early */
          if ( (l_m == (l_m_blocking-1)) && (l_n == 0) && (0 == i_micro_kernel_config->rb_kdisp) ) {
            libxsmm_generator_gemm_x86_advance_ptr_by_ld_reg( io_generated_code, i_micro_kernel_config, libxsmm_is_runtime_set_lda_gemm( i_xgemm_desc ),
                                                              i_gp_reg_mapping->gp_reg_a, i_gp_reg_mapping->gp_reg_help_0, LIBXSMM_X86_GP_REG_UNDEF, 1,
                                                              (long long)i_xgemm_desc->lda*i_micro_kernel_config->datatype_size_in*l_k_pack_factor );
          }
          /* issue fma */
          if ( LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) ) {
            if ( (LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) > 0) && (LIBXSMM_GEMM_GETENUM_B_UNSIGNED(i_xgemm_desc->datatype) == 0) ) {
              libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                        LIBXSMM_X86_INSTR_VPDPBUSD,
                                                        i_micro_kernel_config->vector_name,
                                                        l_n,
                                                        i_n_blocking + l_m,
                                                        l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
            } else if ( (LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) == 0) && (LIBXSMM_GEMM_GETENUM_B_UNSIGNED(i_xgemm_desc->datatype) > 0) ) {
              libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                        LIBXSMM_X86_INSTR_VPDPBUSD,
                                                        i_micro_kernel_config->vector_name,
                                                        i_n_blocking + l_m,
                                                        l_n,
                                                        l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
            } else if ( (LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) == 0) && (LIBXSMM_GEMM_GETENUM_B_UNSIGNED(i_xgemm_desc->datatype) == 0) ) {
              libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                        LIBXSMM_X86_INSTR_VPDPBSSD,
                                                        i_micro_kernel_config->vector_name,
                                                        i_n_blocking + l_m,
                                                        l_n,
                                                        l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
            } else {
              libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                        LIBXSMM_X86_INSTR_VPDPBUUD,
                                                        i_micro_kernel_config->vector_name,
                                                        i_n_blocking + l_m,
                                                        l_n,
                                                        l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
            }
          } else {
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                      i_micro_kernel_config->vmul_instruction,
                                                      i_micro_kernel_config->vector_name,
                                                      i_n_blocking + l_m,
                                                      l_n,
                                                      l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
          }
        }
      }
    }
  }
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_avx2_microkernel_int8_int16_vnni_emu( libxsmm_generated_code*            io_generated_code,
                                                                  const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                  const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                  const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                  const unsigned int                 i_m_blocking,
                                                                  const unsigned int                 i_n_blocking )
{
  /* deriving register blocking from kernel config */
  unsigned int l_m_blocking = ( i_m_blocking % i_micro_kernel_config->vector_length == 0 ) ? i_m_blocking/i_micro_kernel_config->vector_length : (i_m_blocking/i_micro_kernel_config->vector_length)+1;
  /* register blocking counter in n */
  unsigned int l_n = 0;
  /* register blocking counter in m */
  unsigned int l_m = 0;
  /* start register of accumulator */
  unsigned int l_vec_reg_acc_start = 16 - (i_n_blocking * l_m_blocking);
  /* temp variable for b-offset to handle no-trans/trans B */
  int l_b_offset = 0;
  /* k packing factor for VNNI */
  unsigned int l_k_pack_factor = 1;

  /* check that m_blocking is a multiple of vlen and that n_blocking is valid */
  if ( (i_n_blocking > 3) || (i_n_blocking < 1) ) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_N_BLOCK );
    return;
  }

  /* for VNNI we are stepping through to pack ks */
  if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == LIBXSMM_GEMM_FLAG_VNNI_A ) {
    l_k_pack_factor = libxsmm_cpuid_dot_pack_factor( (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype) );
  }

  if ( i_micro_kernel_config->use_masking_a_c != 0 ) {
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_AVX2_MASK_PTR, i_gp_reg_mapping->gp_reg_help_0 );
  }

  libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_SSE_AVX2_LP_HELPER_PTR, i_gp_reg_mapping->gp_reg_help_1 );

  /* broadcast from B -> into vec registers 0 to i_n_blocking */
  for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
    /* handle trans B */
    if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
      l_b_offset = l_n * i_micro_kernel_config->datatype_size_in * l_k_pack_factor;
    } else {
      l_b_offset = i_xgemm_desc->ldb * l_n * i_micro_kernel_config->datatype_size_in;
    }

    libxsmm_x86_instruction_vec_move( io_generated_code,
                                  i_micro_kernel_config->instruction_set,
                                  i_micro_kernel_config->b_vmove_instruction,
                                  i_gp_reg_mapping->gp_reg_b,
                                  LIBXSMM_X86_GP_REG_UNDEF, 0,
                                  l_b_offset,
                                  i_micro_kernel_config->vector_name,
                                  l_n, 0, 1, 0 );
  }
  /* handle trans B */
  if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
    l_b_offset = i_xgemm_desc->ldb * i_micro_kernel_config->datatype_size_in;
  } else {
    l_b_offset = i_micro_kernel_config->datatype_size_in * l_k_pack_factor;
  }

  libxsmm_x86_instruction_alu_imm( io_generated_code,
                                i_micro_kernel_config->alu_add_instruction,
                                i_gp_reg_mapping->gp_reg_b,
                                l_b_offset );

  /* load column vectors of A and multiply with all broadcasted row entries of B */
  for ( l_m = 0; l_m < l_m_blocking; l_m++ ) {
    for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
      if ( ( l_m == (l_m_blocking - 1) ) && (i_micro_kernel_config->use_masking_a_c != 0) ) {
        libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, LIBXSMM_X86_INSTR_VMOVUPS,
                                          i_gp_reg_mapping->gp_reg_help_0, LIBXSMM_X86_GP_REG_UNDEF, 0, 0, 'y', i_n_blocking, 0, 0, 0 );
      }

      libxsmm_x86_instruction_unified_vec_move( io_generated_code,
                                   i_micro_kernel_config->a_vmove_instruction,
                                   i_gp_reg_mapping->gp_reg_a,
                                   LIBXSMM_X86_GP_REG_UNDEF, 0,
                                   (i_micro_kernel_config->datatype_size_in) * (i_micro_kernel_config->vector_length) * l_m * l_k_pack_factor,
                                   i_micro_kernel_config->vector_name,
                                   i_n_blocking, ( l_m == (l_m_blocking - 1) ) ? i_micro_kernel_config->use_masking_a_c : 0, i_n_blocking, 0 );

      /* post increment early */
      if ( (l_m == (l_m_blocking-1)) && (l_n == (i_n_blocking-1)) ) {
        libxsmm_x86_instruction_alu_imm( io_generated_code,
                                         i_micro_kernel_config->alu_add_instruction,
                                         i_gp_reg_mapping->gp_reg_a,
                                         (long long)i_xgemm_desc->lda*i_micro_kernel_config->datatype_size_in*l_k_pack_factor );
      }

      /* issue fma */
      if ( LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) ) {
        if ( LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) > 0 ) {
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                    LIBXSMM_X86_INSTR_VPMADDUBSW,
                                                    i_micro_kernel_config->vector_name,
                                                    l_n,
                                                    i_n_blocking,
                                                    i_n_blocking );
        } else if ( LIBXSMM_GEMM_GETENUM_B_UNSIGNED(i_xgemm_desc->datatype) > 0 ) {
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                    LIBXSMM_X86_INSTR_VPMADDUBSW,
                                                    i_micro_kernel_config->vector_name,
                                                    i_n_blocking,
                                                    l_n,
                                                    i_n_blocking );
        } else {
          /* should not happen */
        }

        libxsmm_x86_instruction_vec_compute_mem_2reg( io_generated_code,
                                                      LIBXSMM_X86_INSTR_VPMADDWD,
                                                      i_micro_kernel_config->vector_name,
                                                      i_gp_reg_mapping->gp_reg_help_1,
                                                      LIBXSMM_X86_GP_REG_UNDEF, 0, 0, 0,
                                                      i_n_blocking, i_n_blocking );
      } else if ( LIBXSMM_DATATYPE_I16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) ) {
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                  LIBXSMM_X86_INSTR_VPMADDWD,
                                                  i_micro_kernel_config->vector_name,
                                                  i_n_blocking,
                                                  l_n,
                                                  i_n_blocking );
      }
      /* add to accumulator */
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                LIBXSMM_X86_INSTR_VPADDD,
                                                i_micro_kernel_config->vector_name,
                                                i_n_blocking,
                                                l_vec_reg_acc_start + l_m + (l_m_blocking * l_n),
                                                l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
    }
  }
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_avx2_microkernel_int8_uu_ss_vnni_emu( libxsmm_generated_code*            io_generated_code,
                                                                  const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                  const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                  const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                  const unsigned int                 i_m_blocking,
                                                                  const unsigned int                 i_n_blocking )
{
  /* deriving register blocking from kernel config */
  unsigned int l_m_blocking = ( i_m_blocking % i_micro_kernel_config->vector_length == 0 ) ? i_m_blocking/i_micro_kernel_config->vector_length : (i_m_blocking/i_micro_kernel_config->vector_length)+1;
  /* register blocking counter in n */
  unsigned int l_n = 0;
  /* register blocking counter in m */
  unsigned int l_m = 0;
  /* start register of accumulator */
  unsigned int l_vec_reg_acc_start = 16 - (i_n_blocking * l_m_blocking);
  /* temp variable for b-offset to handle no-trans/trans B */
  int l_b_offset = 0;
  /* we process bf16 vnni in two passes and match AVX512 numerics */
  unsigned int l_pass = 0;
  /* k packing factor for VNNI */
  unsigned int l_k_pack_factor = 1;

  /* check that m_blocking is a multiple of vlen and that n_blocking is valid */
  if ( (i_n_blocking > 3) || (i_n_blocking < 1) ) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_N_BLOCK );
    return;
  }

  /* for VNNI we are stepping through to pack ks */
  if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == LIBXSMM_GEMM_FLAG_VNNI_A ) {
    l_k_pack_factor = libxsmm_cpuid_dot_pack_factor( (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype) );
  }

  if ( i_micro_kernel_config->use_masking_a_c != 0 ) {
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_AVX2_MASK_PTR, i_gp_reg_mapping->gp_reg_help_0 );
  }

  /* allocate 32byte scratch for HSW and lower */
  if ( io_generated_code->arch < LIBXSMM_X86_AVX2_ADL ) {
    libxsmm_x86_instruction_alu_imm(io_generated_code, LIBXSMM_X86_INSTR_SUBQ, LIBXSMM_X86_GP_REG_RSP, 32);
  }

  for ( l_pass = 0; l_pass < 2; ++l_pass ) {
    /* broadcast from B -> into vec registers 0 to i_n_blocking */
    for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
      /* handle trans B */
      if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
        l_b_offset = l_n * i_micro_kernel_config->datatype_size_in * l_k_pack_factor;
      } else {
        l_b_offset = i_xgemm_desc->ldb * l_n * i_micro_kernel_config->datatype_size_in;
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
                                    l_n, 0, 1, 0 );
    }

    if ( l_pass == 1 ) {
      /* handle trans B */
      if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
        l_b_offset = i_xgemm_desc->ldb * i_micro_kernel_config->datatype_size_in;
      } else {
        l_b_offset = i_micro_kernel_config->datatype_size_in * l_k_pack_factor;
      }

      libxsmm_x86_instruction_alu_imm( io_generated_code,
                                    i_micro_kernel_config->alu_add_instruction,
                                    i_gp_reg_mapping->gp_reg_b,
                                    l_b_offset );
    }

    for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
      if ( LIBXSMM_GEMM_GETENUM_B_UNSIGNED(i_xgemm_desc->datatype) > 0 ) {
        libxsmm_x86_instruction_vec_compute_2reg(io_generated_code, LIBXSMM_X86_INSTR_VPMOVZXBW,
                                                 i_micro_kernel_config->vector_name, l_n, l_n);
      } else {
        libxsmm_x86_instruction_vec_compute_2reg(io_generated_code, LIBXSMM_X86_INSTR_VPMOVSXBW,
                                                 i_micro_kernel_config->vector_name, l_n, l_n);
      }
    }

    /* load column vectors of A and multiply with all broadcasted row entries of B */
    for ( l_m = 0; l_m < l_m_blocking; l_m++ ) {
      if ( (i_micro_kernel_config->use_masking_a_c == 0) || ((i_micro_kernel_config->use_masking_a_c == 1) && (l_m < (l_m_blocking-1))) ) {
        libxsmm_x86_instruction_unified_vec_move( io_generated_code,
                                     i_micro_kernel_config->a_vmove_instruction,
                                     i_gp_reg_mapping->gp_reg_a,
                                     LIBXSMM_X86_GP_REG_UNDEF, 0,
                                     (i_micro_kernel_config->datatype_size_in) * (i_micro_kernel_config->vector_length) * l_m * l_k_pack_factor,
                                     i_micro_kernel_config->vector_name,
                                     i_n_blocking, 0, 0, 0 );

        /* build the right zero-ed out tuples of int8 values */
        if ( l_pass == 0 ) {
          libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSLLD_I,
                                                         i_micro_kernel_config->vector_name,
                                                         i_n_blocking, i_n_blocking, 16 );
          libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSRLD_I,
                                                         i_micro_kernel_config->vector_name,
                                                         i_n_blocking, i_n_blocking, 16 );
        } else {
          libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSRLD_I,
                                                         i_micro_kernel_config->vector_name,
                                                         i_n_blocking, i_n_blocking, 16 );
        }

        /* convert 32bit int to 16bit int */
        libxsmm_x86_instruction_vec_compute_3reg(io_generated_code, LIBXSMM_X86_INSTR_VPACKUSDW,
                                                 i_micro_kernel_config->vector_name, i_n_blocking, i_n_blocking, i_n_blocking);

        libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPERMQ_I,
                                                       i_micro_kernel_config->vector_name,
                                                       i_n_blocking, i_n_blocking, 0xc8 );

        /* convert 8bit ints to 16bit ints */
        if ( LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) > 0 ) {
          libxsmm_x86_instruction_vec_compute_2reg(io_generated_code, LIBXSMM_X86_INSTR_VPMOVZXBW,
                                                   i_micro_kernel_config->vector_name, i_n_blocking, i_n_blocking);
        } else {
          libxsmm_x86_instruction_vec_compute_2reg(io_generated_code, LIBXSMM_X86_INSTR_VPMOVSXBW,
                                                   i_micro_kernel_config->vector_name, i_n_blocking, i_n_blocking);
        }

        /* post increment early */
        if ( (l_m == (l_m_blocking-1)) && (l_pass == 1) ) {
          libxsmm_x86_instruction_alu_imm( io_generated_code,
                                           i_micro_kernel_config->alu_add_instruction,
                                           i_gp_reg_mapping->gp_reg_a,
                                           (long long)i_xgemm_desc->lda*i_micro_kernel_config->datatype_size_in*l_k_pack_factor );
        }

        if ( io_generated_code->arch < LIBXSMM_X86_AVX2_ADL ) {
          libxsmm_x86_instruction_unified_vec_move( io_generated_code,
                                     i_micro_kernel_config->a_vmove_instruction,
                                     LIBXSMM_X86_GP_REG_RSP,
                                     LIBXSMM_X86_GP_REG_UNDEF, 0,
                                     0,
                                     i_micro_kernel_config->vector_name,
                                     i_n_blocking, 0, 0, 1 );
        }

        for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
          /* issue fma */
          if ( io_generated_code->arch < LIBXSMM_X86_AVX2_ADL ) {
            if ( l_n > 0 ) {
              libxsmm_x86_instruction_unified_vec_move( io_generated_code,
                                         i_micro_kernel_config->a_vmove_instruction,
                                         LIBXSMM_X86_GP_REG_RSP,
                                         LIBXSMM_X86_GP_REG_UNDEF, 0,
                                         0,
                                         i_micro_kernel_config->vector_name,
                                         i_n_blocking, 0, 0, 0 );
            }

            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                      LIBXSMM_X86_INSTR_VPMADDWD,
                                                      i_micro_kernel_config->vector_name,
                                                      i_n_blocking,
                                                      l_n,
                                                      i_n_blocking );
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                      LIBXSMM_X86_INSTR_VPADDD,
                                                      i_micro_kernel_config->vector_name,
                                                      i_n_blocking,
                                                      l_vec_reg_acc_start + l_m + (l_m_blocking * l_n),
                                                      l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
          } else {
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                      LIBXSMM_X86_INSTR_VPDPWSSD,
                                                      i_micro_kernel_config->vector_name,
                                                      i_n_blocking,
                                                      l_n,
                                                      l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
          }
        }
      } else {
        for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
          libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, LIBXSMM_X86_INSTR_VMOVUPS,
                                            i_gp_reg_mapping->gp_reg_help_0, LIBXSMM_X86_GP_REG_UNDEF, 0, 0, 'y', i_n_blocking, 0, 0, 0 );

          libxsmm_x86_instruction_unified_vec_move( io_generated_code,
                                       i_micro_kernel_config->a_vmove_instruction,
                                       i_gp_reg_mapping->gp_reg_a,
                                       LIBXSMM_X86_GP_REG_UNDEF, 0,
                                       (i_micro_kernel_config->datatype_size_in) * (i_micro_kernel_config->vector_length) * l_m * l_k_pack_factor,
                                       i_micro_kernel_config->vector_name,
                                       i_n_blocking, ( l_m == (l_m_blocking - 1) ) ? i_micro_kernel_config->use_masking_a_c : 0, i_n_blocking, 0 );

          /* in the firs pass we conver the higher BF16 values to FP32; in the second the lower Bf16 values */
          if ( l_pass == 0 ) {
            libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSLLD_I,
                                                           i_micro_kernel_config->vector_name,
                                                           i_n_blocking, i_n_blocking, 16 );
            libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSRLD_I,
                                                           i_micro_kernel_config->vector_name,
                                                           i_n_blocking, i_n_blocking, 16 );
          } else {
            libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSRLD_I,
                                                           i_micro_kernel_config->vector_name,
                                                           i_n_blocking, i_n_blocking, 16 );
          }

          /* convert 32bit int to 16bit int */
          libxsmm_x86_instruction_vec_compute_3reg(io_generated_code, LIBXSMM_X86_INSTR_VPACKUSDW,
                                                   i_micro_kernel_config->vector_name, i_n_blocking, i_n_blocking, i_n_blocking);

          libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPERMQ_I,
                                                         i_micro_kernel_config->vector_name,
                                                         i_n_blocking, i_n_blocking, 0xc8 );

          /* convert 8bit ints to 16bit ints */
          if ( LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) > 0 ) {
            libxsmm_x86_instruction_vec_compute_2reg(io_generated_code, LIBXSMM_X86_INSTR_VPMOVZXBW,
                                                     i_micro_kernel_config->vector_name, i_n_blocking, i_n_blocking);
          } else {
            libxsmm_x86_instruction_vec_compute_2reg(io_generated_code, LIBXSMM_X86_INSTR_VPMOVSXBW,
                                                     i_micro_kernel_config->vector_name, i_n_blocking, i_n_blocking);
          }

          /* post increment early */
          if ( (l_m == (l_m_blocking-1)) && (l_n == (i_n_blocking-1)) && (l_pass == 1) ) {
            libxsmm_x86_instruction_alu_imm( io_generated_code,
                                             i_micro_kernel_config->alu_add_instruction,
                                             i_gp_reg_mapping->gp_reg_a,
                                             (long long)i_xgemm_desc->lda*i_micro_kernel_config->datatype_size_in*l_k_pack_factor );
          }

          /* issue fma */
          if ( io_generated_code->arch < LIBXSMM_X86_AVX2_ADL ) {
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                      LIBXSMM_X86_INSTR_VPMADDWD,
                                                      i_micro_kernel_config->vector_name,
                                                      i_n_blocking,
                                                      l_n,
                                                      i_n_blocking );
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                      LIBXSMM_X86_INSTR_VPADDD,
                                                      i_micro_kernel_config->vector_name,
                                                      i_n_blocking,
                                                      l_vec_reg_acc_start + l_m + (l_m_blocking * l_n),
                                                      l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
          } else {
            libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                      LIBXSMM_X86_INSTR_VPDPWSSD,
                                                      i_micro_kernel_config->vector_name,
                                                      i_n_blocking,
                                                      l_n,
                                                      l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
          }
        }
      }
    }
  }
  /* deallocate 32byte scratch for HSW and lower */
  if ( io_generated_code->arch < LIBXSMM_X86_AVX2_ADL ) {
    libxsmm_x86_instruction_alu_imm(io_generated_code, LIBXSMM_X86_INSTR_ADDQ, LIBXSMM_X86_GP_REG_RSP, 32);
  }
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_avx2_microkernel_bf16_vnni_emu( libxsmm_generated_code*            io_generated_code,
                                                            const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                            const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                            const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                            const unsigned int                 i_m_blocking,
                                                            const unsigned int                 i_n_blocking )
{
  /* deriving register blocking from kernel config */
  unsigned int l_m_blocking = ( i_m_blocking % i_micro_kernel_config->vector_length == 0 ) ? i_m_blocking/i_micro_kernel_config->vector_length : (i_m_blocking/i_micro_kernel_config->vector_length)+1;
  /* register blocking counter in n */
  unsigned int l_n = 0;
  /* register blocking counter in m */
  unsigned int l_m = 0;
  /* start register of accumulator */
  unsigned int l_vec_reg_acc_start = 16 - (i_n_blocking * l_m_blocking);
  /* temp variable for b-offset to handle no-trans/trans B */
  int l_b_offset = 0;
  /* we process bf16 vnni in two passes and match AVX512 numerics */
  unsigned int l_pass = 0;
  /* k packing factor for VNNI */
  unsigned int l_k_pack_factor = 1;

  /* check that m_blocking is a multiple of vlen and that n_blocking is valid */
  if ( (i_n_blocking > 3) || (i_n_blocking < 1) ) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_N_BLOCK );
    return;
  }

  /* for VNNI we are stepping through to pack ks */
  if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == LIBXSMM_GEMM_FLAG_VNNI_A ) {
    l_k_pack_factor = libxsmm_cpuid_dot_pack_factor( (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype) );
  }

  if ( i_micro_kernel_config->use_masking_a_c != 0 ) {
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_AVX2_MASK_PTR, i_gp_reg_mapping->gp_reg_help_0 );
  }

  libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_SSE_AVX2_LP_HELPER_PTR, i_gp_reg_mapping->gp_reg_help_1 );

  for ( l_pass = 0; l_pass < 2; ++l_pass ) {
    libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, LIBXSMM_X86_INSTR_VMOVUPS,
                                      i_gp_reg_mapping->gp_reg_help_1, LIBXSMM_X86_GP_REG_UNDEF, 0, 0, 'y', i_n_blocking, 0, 0, 0 );
    /* broadcast from B -> into vec registers 0 to i_n_blocking */
    for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
      /* handle trans B */
      if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
        l_b_offset = l_n * i_micro_kernel_config->datatype_size_in * l_k_pack_factor;
      } else {
        l_b_offset = i_xgemm_desc->ldb * l_n * i_micro_kernel_config->datatype_size_in;
      }

      libxsmm_x86_instruction_vec_move( io_generated_code,
                                    i_micro_kernel_config->instruction_set,
                                    i_micro_kernel_config->b_vmove_instruction,
                                    i_gp_reg_mapping->gp_reg_b,
                                    LIBXSMM_X86_GP_REG_UNDEF, 0,
                                    l_b_offset,
                                    i_micro_kernel_config->vector_name,
                                    l_n, 0, 1, 0 );

      /* in the firs pass we conver the higher BF16 values to FP32; in the second the lower Bf16 values */
      if ( l_pass == 0 ) {
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPANDD,
                                                       i_micro_kernel_config->vector_name,
                                                       l_n, i_n_blocking, l_n );

      } else {
        libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSLLD_I,
                                                       i_micro_kernel_config->vector_name,
                                                       l_n, l_n, 16 );
      }
    }
    if ( l_pass == 1 ) {
      /* handle trans B */
      if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
        l_b_offset = i_xgemm_desc->ldb * i_micro_kernel_config->datatype_size_in;
      } else {
        l_b_offset = i_micro_kernel_config->datatype_size_in * l_k_pack_factor;
      }

      libxsmm_x86_instruction_alu_imm( io_generated_code,
                                    i_micro_kernel_config->alu_add_instruction,
                                    i_gp_reg_mapping->gp_reg_b,
                                    l_b_offset );
    }

    /* load column vectors of A and multiply with all broadcasted row entries of B */
    for ( l_m = 0; l_m < l_m_blocking; l_m++ ) {
      if ( (i_micro_kernel_config->use_masking_a_c == 0) || ((i_micro_kernel_config->use_masking_a_c == 1) && (l_m < (l_m_blocking-1))) ) {
        libxsmm_x86_instruction_unified_vec_move( io_generated_code,
                                     i_micro_kernel_config->a_vmove_instruction,
                                     i_gp_reg_mapping->gp_reg_a,
                                     LIBXSMM_X86_GP_REG_UNDEF, 0,
                                     (i_micro_kernel_config->datatype_size_in) * (i_micro_kernel_config->vector_length) * l_m * l_k_pack_factor,
                                     i_micro_kernel_config->vector_name,
                                     i_n_blocking, 0, 0, 0 );

        if ( l_pass == 0 ) {
          libxsmm_x86_instruction_vec_compute_3reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPBLENDW,
                                                         i_micro_kernel_config->vector_name,
                                                         i_n_blocking, 0, i_n_blocking, 0xaa );
        } else {
          libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSLLD_I,
                                                         i_micro_kernel_config->vector_name,
                                                         i_n_blocking, i_n_blocking, 16 );
        }

        /* post increment early */
        if ( (l_m == (l_m_blocking-1)) && (l_pass == 1) ) {
          libxsmm_x86_instruction_alu_imm( io_generated_code,
                                           i_micro_kernel_config->alu_add_instruction,
                                           i_gp_reg_mapping->gp_reg_a,
                                           (long long)i_xgemm_desc->lda*i_micro_kernel_config->datatype_size_in*l_k_pack_factor );
        }

        for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
          /* issue fma */
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                    i_micro_kernel_config->vmul_instruction,
                                                    i_micro_kernel_config->vector_name,
                                                    i_n_blocking,
                                                    l_n,
                                                    l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
        }
      } else {
        for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
          libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, LIBXSMM_X86_INSTR_VMOVUPS,
                                            i_gp_reg_mapping->gp_reg_help_0, LIBXSMM_X86_GP_REG_UNDEF, 0, 0, 'y', i_n_blocking, 0, 0, 0 );

          libxsmm_x86_instruction_unified_vec_move( io_generated_code,
                                       i_micro_kernel_config->a_vmove_instruction,
                                       i_gp_reg_mapping->gp_reg_a,
                                       LIBXSMM_X86_GP_REG_UNDEF, 0,
                                       (i_micro_kernel_config->datatype_size_in) * (i_micro_kernel_config->vector_length) * l_m * l_k_pack_factor,
                                       i_micro_kernel_config->vector_name,
                                       i_n_blocking, ( l_m == (l_m_blocking - 1) ) ? i_micro_kernel_config->use_masking_a_c : 0, i_n_blocking, 0 );

          /* in the firs pass we conver the higher BF16 values to FP32; in the second the lower Bf16 values */
          if ( l_pass == 0 ) {
            libxsmm_x86_instruction_vec_compute_3reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPBLENDW,
                                                           i_micro_kernel_config->vector_name,
                                                           i_n_blocking, l_n, i_n_blocking, 0xaa );
          } else {
            libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSLLD_I,
                                                           i_micro_kernel_config->vector_name,
                                                           i_n_blocking, i_n_blocking, 16 );
          }

          /* post increment early */
          if ( (l_m == (l_m_blocking-1)) && (l_n == (i_n_blocking-1)) && (l_pass == 1) ) {
            libxsmm_x86_instruction_alu_imm( io_generated_code,
                                             i_micro_kernel_config->alu_add_instruction,
                                             i_gp_reg_mapping->gp_reg_a,
                                             (long long)i_xgemm_desc->lda*i_micro_kernel_config->datatype_size_in*l_k_pack_factor );
          }

          /* issue fma */
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                    i_micro_kernel_config->vmul_instruction,
                                                    i_micro_kernel_config->vector_name,
                                                    i_n_blocking,
                                                    l_n,
                                                    l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
        }
      }
    }
  }
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_avx2_microkernel_bf16_flat_emu( libxsmm_generated_code*            io_generated_code,
                                                            const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                            const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                            const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                            const unsigned int                 i_m_blocking,
                                                            const unsigned int                 i_n_blocking )
{
  /* deriving register blocking from kernel config */
  unsigned int l_m_blocking = ( i_m_blocking % i_micro_kernel_config->vector_length == 0 ) ? i_m_blocking/i_micro_kernel_config->vector_length : (i_m_blocking/i_micro_kernel_config->vector_length)+1;
  /* register blocking counter in n */
  unsigned int l_n = 0;
  /* register blocking counter in m */
  unsigned int l_m = 0;
  /* start register of accumulator */
  unsigned int l_vec_reg_acc_start = 16 - (i_n_blocking * l_m_blocking);
  /* temp variable for b-offset to handle no-trans/trans B */
  int l_b_offset = 0;

  /* check that m_blocking is a multiple of vlen and that n_blocking is valid */
  if ( (i_n_blocking > 3) || (i_n_blocking < 1) ) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_N_BLOCK );
    return;
  }

  /* for VNNI we are stepping through to pack ks */
  if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == LIBXSMM_GEMM_FLAG_VNNI_A ) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_K_BLOCK );
    return;
  }

  /* broadcast from B -> into vec registers 0 to i_n_blocking */
  for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
    /* handle trans B */
    if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
      l_b_offset = l_n * i_micro_kernel_config->datatype_size_in;
    } else {
      l_b_offset = i_xgemm_desc->ldb * l_n * i_micro_kernel_config->datatype_size_in;
    }

    libxsmm_x86_instruction_vec_move( io_generated_code,
                                      i_micro_kernel_config->instruction_set,
                                      i_micro_kernel_config->b_vmove_instruction,
                                      i_gp_reg_mapping->gp_reg_b,
                                      LIBXSMM_X86_GP_REG_UNDEF, 0,
                                      l_b_offset,
                                      i_micro_kernel_config->vector_name,
                                      l_n, 0, 1, 0 );

    libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSLLD_I,
                                                   i_micro_kernel_config->vector_name,
                                                   l_n, l_n, 16 );
  }
  /* handle trans B */
  if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
    l_b_offset = i_xgemm_desc->ldb * i_micro_kernel_config->datatype_size_in;
  } else {
    l_b_offset = i_micro_kernel_config->datatype_size_in;
  }

  libxsmm_x86_instruction_alu_imm( io_generated_code,
                                   i_micro_kernel_config->alu_add_instruction,
                                   i_gp_reg_mapping->gp_reg_b,
                                   l_b_offset );

  /* load column vectors of A and multiply with all broadcasted row entries of B */
  for ( l_m = 0; l_m < l_m_blocking; l_m++ ) {
    if ( (i_micro_kernel_config->use_masking_a_c == 0) || ((i_micro_kernel_config->use_masking_a_c == 1) && (l_m < (l_m_blocking-1))) ) {
      libxsmm_x86_instruction_unified_vec_move( io_generated_code,
                                     i_micro_kernel_config->a_vmove_instruction,
                                     i_gp_reg_mapping->gp_reg_a,
                                     LIBXSMM_X86_GP_REG_UNDEF, 0,
                                     (i_micro_kernel_config->datatype_size_in) * (i_micro_kernel_config->vector_length) * l_m,
                                     'x',
                                     i_n_blocking, 0, 0, 0 );

      libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VPMOVSXWD,
                                                i_micro_kernel_config->vector_name,
                                                i_n_blocking, i_n_blocking );

      libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSLLD_I,
                                                     i_micro_kernel_config->vector_name,
                                                     i_n_blocking, i_n_blocking, 16 );
       /* post increment early */
      if ( l_m == (l_m_blocking-1) ) {
        libxsmm_x86_instruction_alu_imm( io_generated_code,
                                         i_micro_kernel_config->alu_add_instruction,
                                         i_gp_reg_mapping->gp_reg_a,
                                         (long long)i_xgemm_desc->lda*i_micro_kernel_config->datatype_size_in );
      }

      for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
        /* issue fma */
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                  i_micro_kernel_config->vmul_instruction,
                                                  i_micro_kernel_config->vector_name,
                                                  i_n_blocking,
                                                  l_n,
                                                  l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
      }
    } else {
      for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
        libxsmm_generator_maskedload_16bit_avx2( io_generated_code, i_gp_reg_mapping->gp_reg_help_0,
                                                 i_gp_reg_mapping->gp_reg_a, LIBXSMM_X86_GP_REG_UNDEF, 0,
                                                 (i_micro_kernel_config->datatype_size_in) * (i_micro_kernel_config->vector_length) * l_m,
                                                 i_n_blocking, i_m_blocking % i_micro_kernel_config->vector_length );

        libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VPMOVSXWD,
                                                  i_micro_kernel_config->vector_name,
                                                  i_n_blocking, i_n_blocking );

        libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSLLD_I,
                                                       i_micro_kernel_config->vector_name,
                                                       i_n_blocking, i_n_blocking, 16 );

        /* post increment early */
        if ( (l_m == (l_m_blocking-1)) && (l_n == (i_n_blocking-1)) ) {
          libxsmm_x86_instruction_alu_imm( io_generated_code,
                                           i_micro_kernel_config->alu_add_instruction,
                                           i_gp_reg_mapping->gp_reg_a,
                                           (long long)i_xgemm_desc->lda*i_micro_kernel_config->datatype_size_in );
        }

        /* issue fma */
        libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                  i_micro_kernel_config->vmul_instruction,
                                                  i_micro_kernel_config->vector_name,
                                                  i_n_blocking,
                                                  l_n,
                                                  l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
      }
    }
  }
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_avx2_microkernel_bf16_vnni_srf( libxsmm_generated_code*            io_generated_code,
                                                            const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                            const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                            const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                            const unsigned int                 i_m_blocking,
                                                            const unsigned int                 i_n_blocking )
{
  /* deriving register blocking from kernel config */
  unsigned int l_m_blocking = ( i_m_blocking % i_micro_kernel_config->vector_length == 0 ) ? i_m_blocking/i_micro_kernel_config->vector_length : (i_m_blocking/i_micro_kernel_config->vector_length)+1;
  /* register blocking counter in n */
  unsigned int l_n = 0;
  /* register blocking counter in m */
  unsigned int l_m = 0;
  /* start register of accumulator */
  unsigned int l_vec_reg_acc_start = 16 - (i_n_blocking * l_m_blocking);
  /* temp variable for b-offset to handle no-trans/trans B */
  int l_b_offset = 0;
  /* we process bf16 vnni in two passes and match AVX512 numerics */
  unsigned int l_pass = 0;
  /* k packing factor for VNNI */
  unsigned int l_k_pack_factor = 1;
  /* F16 uses the AVX-NE-CONVERT F16 flavors of the same instructions */
  const unsigned int l_is_f16 = (LIBXSMM_DATATYPE_F16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) ? 1 : 0;
  const unsigned int l_bcst_instruction = (l_is_f16 != 0) ? LIBXSMM_X86_INSTR_VBCSTNESH2PS : LIBXSMM_X86_INSTR_VBCSTNEBF162PS;

  /* check that m_blocking is a multiple of vlen and that n_blocking is valid */
  if ( (i_n_blocking > libxsmm_cpuid_x86_srf_gemm_set_n_max_blocking()) || (i_n_blocking < 1) ) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_N_BLOCK );
    return;
  }

  /* we don't handle Btrans for BF16 */
  if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_TRANS_B );
    return;
  }

    /* for VNNI we are stepping through to pack ks */
  if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == LIBXSMM_GEMM_FLAG_VNNI_A ) {
    l_k_pack_factor = libxsmm_cpuid_dot_pack_factor( (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype) );
  }

  if ( i_micro_kernel_config->use_masking_a_c != 0 ) {
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_AVX2_MASK_PTR, i_gp_reg_mapping->gp_reg_help_0 );
  }

  libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_SSE_AVX2_LP_HELPER_PTR, i_gp_reg_mapping->gp_reg_help_1 );

  for ( l_pass = 0; l_pass < 2; ++l_pass ) {
    /* broadcast from B -> into vec registers 0 to i_n_blocking */
    for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
      l_b_offset = i_xgemm_desc->ldb * l_n * i_micro_kernel_config->datatype_size_in;
      l_b_offset += (l_pass == 0) ? 2 : 0; /* we are emulating AVX512 VDPBF16PS */

      libxsmm_x86_instruction_vec_move( io_generated_code,
                                    i_micro_kernel_config->instruction_set,
                                    l_bcst_instruction,
                                    i_gp_reg_mapping->gp_reg_b,
                                    LIBXSMM_X86_GP_REG_UNDEF, 0,
                                    l_b_offset,
                                    i_micro_kernel_config->vector_name,
                                    l_n, 0, 1, 0 );
    }
    if ( l_pass == 1 ) {
      l_b_offset = i_micro_kernel_config->datatype_size_in * l_k_pack_factor;

      libxsmm_x86_instruction_alu_imm( io_generated_code,
                                    i_micro_kernel_config->alu_add_instruction,
                                    i_gp_reg_mapping->gp_reg_b,
                                    l_b_offset );
    }

    /* load column vectors of A and multiply with all broadcasted row entries of B */
    for ( l_m = 0; l_m < l_m_blocking; l_m++ ) {
      if ( (i_micro_kernel_config->use_masking_a_c == 0) || ((i_micro_kernel_config->use_masking_a_c == 1) && (l_m < (l_m_blocking-1))) ) {
        unsigned int l_ld_instruction = (l_pass == 0) ? ((l_is_f16 != 0) ? LIBXSMM_X86_INSTR_VCVTNEOPH2PS : LIBXSMM_X86_INSTR_VCVTNEOBF162PS)
                                                      : ((l_is_f16 != 0) ? LIBXSMM_X86_INSTR_VCVTNEEPH2PS : LIBXSMM_X86_INSTR_VCVTNEEBF162PS);
        libxsmm_x86_instruction_unified_vec_move( io_generated_code,
                                     l_ld_instruction,
                                     i_gp_reg_mapping->gp_reg_a,
                                     LIBXSMM_X86_GP_REG_UNDEF, 0,
                                     (i_micro_kernel_config->datatype_size_in) * (i_micro_kernel_config->vector_length) * l_m * l_k_pack_factor,
                                     i_micro_kernel_config->vector_name,
                                     i_n_blocking, 0, 0, 0 );

        /* post increment early */
        if ( (l_m == (l_m_blocking-1)) && (l_pass == 1) ) {
          libxsmm_x86_instruction_alu_imm( io_generated_code,
                                           i_micro_kernel_config->alu_add_instruction,
                                           i_gp_reg_mapping->gp_reg_a,
                                           (long long)i_xgemm_desc->lda*i_micro_kernel_config->datatype_size_in*l_k_pack_factor );
        }

        for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
          /* issue fma */
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                    i_micro_kernel_config->vmul_instruction,
                                                    i_micro_kernel_config->vector_name,
                                                    i_n_blocking,
                                                    l_n,
                                                    l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
        }
      } else if ( l_is_f16 != 0 ) {
        /* masked pairs are zero-filled into the LP helper buffer as the converts have no masked form */
        unsigned int l_ld_instruction = (l_pass == 0) ? LIBXSMM_X86_INSTR_VCVTNEOPH2PS : LIBXSMM_X86_INSTR_VCVTNEEPH2PS;
        libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, LIBXSMM_X86_INSTR_VMOVUPS,
                                          i_gp_reg_mapping->gp_reg_help_0, LIBXSMM_X86_GP_REG_UNDEF, 0, 0, 'y', i_n_blocking, 0, 0, 0 );
        libxsmm_x86_instruction_unified_vec_move( io_generated_code,
                                     i_micro_kernel_config->a_vmove_instruction,
                                     i_gp_reg_mapping->gp_reg_a,
                                     LIBXSMM_X86_GP_REG_UNDEF, 0,
                                     (i_micro_kernel_config->datatype_size_in) * (i_micro_kernel_config->vector_length) * l_m * l_k_pack_factor,
                                     i_micro_kernel_config->vector_name,
                                     i_n_blocking, i_micro_kernel_config->use_masking_a_c, i_n_blocking, 0 );
        libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, LIBXSMM_X86_INSTR_VMOVUPS,
                                          i_gp_reg_mapping->gp_reg_help_1, LIBXSMM_X86_GP_REG_UNDEF, 0, 0, 'y', i_n_blocking, 0, 0, 1 );
        libxsmm_x86_instruction_unified_vec_move( io_generated_code,
                                     l_ld_instruction,
                                     i_gp_reg_mapping->gp_reg_help_1,
                                     LIBXSMM_X86_GP_REG_UNDEF, 0, 0,
                                     i_micro_kernel_config->vector_name,
                                     i_n_blocking, 0, 0, 0 );

        /* post increment early */
        if ( (l_m == (l_m_blocking-1)) && (l_pass == 1) ) {
          libxsmm_x86_instruction_alu_imm( io_generated_code,
                                           i_micro_kernel_config->alu_add_instruction,
                                           i_gp_reg_mapping->gp_reg_a,
                                           (long long)i_xgemm_desc->lda*i_micro_kernel_config->datatype_size_in*l_k_pack_factor );
        }

        for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                    i_micro_kernel_config->vmul_instruction,
                                                    i_micro_kernel_config->vector_name,
                                                    i_n_blocking,
                                                    l_n,
                                                    l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
        }
      } else {
        for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
          libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, LIBXSMM_X86_INSTR_VMOVUPS,
                                            i_gp_reg_mapping->gp_reg_help_0, LIBXSMM_X86_GP_REG_UNDEF, 0, 0, 'y', i_n_blocking, 0, 0, 0 );

          libxsmm_x86_instruction_unified_vec_move( io_generated_code,
                                       i_micro_kernel_config->a_vmove_instruction,
                                       i_gp_reg_mapping->gp_reg_a,
                                       LIBXSMM_X86_GP_REG_UNDEF, 0,
                                       (i_micro_kernel_config->datatype_size_in) * (i_micro_kernel_config->vector_length) * l_m * l_k_pack_factor,
                                       i_micro_kernel_config->vector_name,
                                       i_n_blocking, ( l_m == (l_m_blocking - 1) ) ? i_micro_kernel_config->use_masking_a_c : 0, i_n_blocking, 0 );

          /* in the firs pass we conver the higher BF16 values to FP32; in the second the lower Bf16 values */
          if ( l_pass == 0 ) {
            libxsmm_x86_instruction_vec_compute_3reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPBLENDW,
                                                           i_micro_kernel_config->vector_name,
                                                           i_n_blocking, l_n, i_n_blocking, 0xaa );
          } else {
            libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSLLD_I,
                                                           i_micro_kernel_config->vector_name,
                                                           i_n_blocking, i_n_blocking, 16 );
          }

          /* post increment early */
          if ( (l_m == (l_m_blocking-1)) && (l_n == (i_n_blocking-1)) && (l_pass == 1) ) {
            libxsmm_x86_instruction_alu_imm( io_generated_code,
                                             i_micro_kernel_config->alu_add_instruction,
                                             i_gp_reg_mapping->gp_reg_a,
                                             (long long)i_xgemm_desc->lda*i_micro_kernel_config->datatype_size_in*l_k_pack_factor );
          }

          /* issue fma */
          libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                    i_micro_kernel_config->vmul_instruction,
                                                    i_micro_kernel_config->vector_name,
                                                    i_n_blocking,
                                                    l_n,
                                                    l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
        }
      }
    }
  }
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_avx2_microkernel_f16_vnni_f16c( libxsmm_generated_code*            io_generated_code,
                                                            const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                            const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                            const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                            const unsigned int                 i_m_blocking,
                                                            const unsigned int                 i_n_blocking )
{
  /* one k-pair per call: B pairs are up-converted into even/odd broadcasts, A pairs into even/odd F32 columns, then 2 FMAs */
  const unsigned int l_m_blocking = ( i_m_blocking % i_micro_kernel_config->vector_length == 0 ) ? i_m_blocking/i_micro_kernel_config->vector_length : (i_m_blocking/i_micro_kernel_config->vector_length)+1;
  const unsigned int l_k_pack_factor = 2;
  const unsigned int l_vreg_a0 = 2*i_n_blocking;
  const unsigned int l_vreg_a1 = l_vreg_a0 + 1;
  const unsigned int l_vreg_ae = l_vreg_a0 + 2;
  const unsigned int l_vec_reg_acc_start = 16 - (i_n_blocking * l_m_blocking);
  unsigned int l_n = 0;
  unsigned int l_m = 0;

  if ( (i_n_blocking < 1) || (l_vreg_ae >= l_vec_reg_acc_start) ) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_N_BLOCK );
    return;
  }
  if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_TRANS_B );
    return;
  }

  if ( i_micro_kernel_config->use_masking_a_c != 0 ) {
    libxsmm_generator_gemm_getval_stack_var( io_generated_code, i_micro_kernel_config, LIBXSMM_GEMM_STACK_VAR_AVX2_MASK_PTR, i_gp_reg_mapping->gp_reg_help_0 );
  }

  /* B: broadcast the pair, convert to [b0,b1,b0,b1,..] and splat each half */
  for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
    libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, LIBXSMM_X86_INSTR_VBROADCASTSS,
                                      i_gp_reg_mapping->gp_reg_b, LIBXSMM_X86_GP_REG_UNDEF, 0,
                                      i_xgemm_desc->ldb * l_n * i_micro_kernel_config->datatype_size_in,
                                      'x', 2*l_n, 0, 1, 0 );
    libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTPH2PS, 'y', 2*l_n, 2*l_n );
    libxsmm_x86_instruction_vec_compute_3reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VSHUFPS, 'y', 2*l_n, 2*l_n, 2*l_n+1, 0x55 );
    libxsmm_x86_instruction_vec_compute_3reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VSHUFPS, 'y', 2*l_n, 2*l_n, 2*l_n, 0x00 );
  }
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_b,
                                   (long long)i_micro_kernel_config->datatype_size_in * l_k_pack_factor );

  for ( l_m = 0; l_m < l_m_blocking; l_m++ ) {
    const unsigned int l_masked = ( (i_micro_kernel_config->use_masking_a_c != 0) && (l_m == (l_m_blocking - 1)) ) ? 1 : 0;
    if ( l_masked != 0 ) {
      libxsmm_x86_instruction_vec_move( io_generated_code, i_micro_kernel_config->instruction_set, LIBXSMM_X86_INSTR_VMOVUPS,
                                        i_gp_reg_mapping->gp_reg_help_0, LIBXSMM_X86_GP_REG_UNDEF, 0, 0, 'y', l_vreg_a1, 0, 0, 0 );
    }
    /* 8 pairs (one dword each), masked pairs are zero */
    libxsmm_x86_instruction_unified_vec_move( io_generated_code, i_micro_kernel_config->a_vmove_instruction,
                                              i_gp_reg_mapping->gp_reg_a, LIBXSMM_X86_GP_REG_UNDEF, 0,
                                              (i_micro_kernel_config->datatype_size_in) * (i_micro_kernel_config->vector_length) * l_m * l_k_pack_factor,
                                              'y', l_vreg_a1, l_masked, l_vreg_a1, 0 );
    libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTPH2PS, 'y', l_vreg_a1, l_vreg_a0 );
    libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VEXTRACTF128, 'y', l_vreg_a1, l_vreg_a1, 0x1 );
    libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTPH2PS, 'y', l_vreg_a1, l_vreg_a1 );
    /* a0 = [m0e,m0o,..,m3e,m3o], a1 = [m4e,..,m7o]: gather even/odd per lane, then fix the qword order */
    libxsmm_x86_instruction_vec_compute_3reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VSHUFPS, 'y', l_vreg_a1, l_vreg_a0, l_vreg_ae, 0x88 );
    libxsmm_x86_instruction_vec_compute_3reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VSHUFPS, 'y', l_vreg_a1, l_vreg_a0, l_vreg_a1, 0xdd );
    libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPERMPD_I, 'y', l_vreg_ae, l_vreg_ae, 0xd8 );
    libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPERMPD_I, 'y', l_vreg_a1, l_vreg_a1, 0xd8 );

    if ( l_m == (l_m_blocking - 1) ) {
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_a,
                                       (long long)i_xgemm_desc->lda*i_micro_kernel_config->datatype_size_in*l_k_pack_factor );
    }

    for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, i_micro_kernel_config->vmul_instruction, 'y',
                                                l_vreg_ae, 2*l_n, l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, i_micro_kernel_config->vmul_instruction, 'y',
                                                l_vreg_a1, 2*l_n+1, l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
    }
  }
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_avx2_microkernel_int2int8_srf( libxsmm_generated_code*            io_generated_code,
                                                            const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                            const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                            const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                            const unsigned int                 i_m_blocking,
                                                            const unsigned int                 i_n_blocking ) {
  /* deriving register blocking from kernel config */
  unsigned int l_m_blocking = ( i_m_blocking % i_micro_kernel_config->vector_length == 0 ) ? i_m_blocking/i_micro_kernel_config->vector_length : (i_m_blocking/i_micro_kernel_config->vector_length)+1;
  /* register blocking counter in n */
  unsigned int l_n = 0;
  /* register blocking counter in m */
  unsigned int l_m = 0;
  /* start register of accumulator */
  unsigned int l_vec_reg_acc_start = 16 - (i_n_blocking * l_m_blocking);
  /* temp variable for b-offset to handle no-trans/trans B */
  int l_b_offset = 0;
  /* k packing factor for VNNI */
  unsigned int l_k_pack_factor = 4;
  unsigned int l_vreg_ab_offset = 3;
  unsigned int l_mask_sign_vreg = 2;
  unsigned int l_lut_01 = 0;
  unsigned int l_lut_23 = 1;

  /* check that m_blocking is a multiple of vlen and that n_blocking is valid */
  if ( (i_n_blocking > libxsmm_cpuid_x86_srf_gemm_set_n_max_blocking()) || (i_n_blocking < 1) ) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_N_BLOCK );
    return;
  }

  /* we don't handle Btrans for BF16 */
  if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_TRANS_B );
    return;
  }

  /* Load A vector upfront and convert from int2 to int8 */
  libxsmm_x86_instruction_unified_vec_move( io_generated_code,
                               LIBXSMM_X86_INSTR_VMOVUPS,
                               i_gp_reg_mapping->gp_reg_a,
                               LIBXSMM_X86_GP_REG_UNDEF, 0,
                               0,
                               i_micro_kernel_config->vector_name,
                               l_vreg_ab_offset, 0, 0, 0 );

  libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSRLD_I,  i_micro_kernel_config->vector_name, l_vreg_ab_offset, l_vreg_ab_offset+2, 4 );
  libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPANDD, i_micro_kernel_config->vector_name, l_vreg_ab_offset, l_mask_sign_vreg, l_vreg_ab_offset );
  libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPANDD, i_micro_kernel_config->vector_name, l_vreg_ab_offset+2, l_mask_sign_vreg, l_vreg_ab_offset+2 );
  libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSHUFB, 'y', l_vreg_ab_offset, l_lut_23, l_vreg_ab_offset+1, 0, 0, 0, 0 );
  libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSHUFB, 'y', l_vreg_ab_offset, l_lut_01, l_vreg_ab_offset  , 0, 0, 0, 0 );
  libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSHUFB, 'y', l_vreg_ab_offset+2, l_lut_23, l_vreg_ab_offset+3, 0, 0, 0, 0 );
  libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSHUFB, 'y', l_vreg_ab_offset+2, l_lut_01, l_vreg_ab_offset+2, 0, 0, 0, 0 );

  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_a, (long long)i_xgemm_desc->lda*i_micro_kernel_config->datatype_size_in*l_k_pack_factor/4 );

  for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
    l_b_offset = i_xgemm_desc->ldb * l_n * i_micro_kernel_config->datatype_size_in;
    libxsmm_x86_instruction_vec_move( io_generated_code,
                                    i_micro_kernel_config->instruction_set,
                                    i_micro_kernel_config->b_vmove_instruction,
                                    i_gp_reg_mapping->gp_reg_b,
                                    LIBXSMM_X86_GP_REG_UNDEF, 0,
                                    l_b_offset,
                                    i_micro_kernel_config->vector_name,
                                    l_vreg_ab_offset+4, 0, 1, 0 );
    if ( l_n == (i_n_blocking -1) ) {
      l_b_offset = i_micro_kernel_config->datatype_size_in * l_k_pack_factor;
      libxsmm_x86_instruction_alu_imm( io_generated_code,
                                   i_micro_kernel_config->alu_add_instruction,
                                   i_gp_reg_mapping->gp_reg_b,
                                   l_b_offset );
    }
    for ( l_m = 0; l_m < l_m_blocking; l_m++ ) {
      /* issue fma */
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                  (LIBXSMM_GEMM_GETENUM_B_UNSIGNED(i_xgemm_desc->datatype) >  0) ? i_micro_kernel_config->vmul_instruction : LIBXSMM_X86_INSTR_VPDPBSSD,
                                                  i_micro_kernel_config->vector_name,
                                                  l_vreg_ab_offset + l_m,
                                                  l_vreg_ab_offset + 4,
                                                  l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
    }
  }
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_avx2_microkernel_int1int8_srf( libxsmm_generated_code*            io_generated_code,
                                                            const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                            const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                            const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                            const unsigned int                 i_m_blocking,
                                                            const unsigned int                 i_n_blocking ) {
  /* deriving register blocking from kernel config */
  unsigned int l_m_blocking = ( i_m_blocking % i_micro_kernel_config->vector_length == 0 ) ? i_m_blocking/i_micro_kernel_config->vector_length : (i_m_blocking/i_micro_kernel_config->vector_length)+1;
  /* register blocking counter in n */
  unsigned int l_n = 0;
  /* register blocking counter in m */
  unsigned int l_m = 0;
  /* start register of accumulator */
  unsigned int l_vec_reg_acc_start = 16 - (i_n_blocking * l_m_blocking);
  /* temp variable for b-offset to handle no-trans/trans B */
  int l_b_offset = 0;
  /* k packing factor for VNNI */
  unsigned int l_k_pack_factor = 4;
  unsigned int l_vreg_ab_offset = 3;
  unsigned int l_lut_expand = 0;
  unsigned int l_mask_bits = 1;
  unsigned int l_vreg_one = 2;

  /* check that m_blocking is a multiple of vlen and that n_blocking is valid */
  if ( (i_n_blocking > libxsmm_cpuid_x86_srf_gemm_set_n_max_blocking()) || (i_n_blocking < 1) ) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_N_BLOCK );
    return;
  }

  /* we don't handle Btrans for BF16 */
  if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_TRANS_B );
    return;
  }

  /* Load A vectors upfront and convert from int1 to int8 */
  for ( l_m = 0; l_m < l_m_blocking; l_m++ ) {
    libxsmm_x86_instruction_vec_move( io_generated_code,
                                  i_micro_kernel_config->instruction_set,
                                  LIBXSMM_X86_INSTR_VPBROADCASTD,
                                  i_gp_reg_mapping->gp_reg_a,
                                  LIBXSMM_X86_GP_REG_UNDEF, 0,
                                  l_m*4,
                                  i_micro_kernel_config->vector_name,
                                  l_vreg_ab_offset+l_m, 0, 1, 0 );
    libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSHUFB, i_micro_kernel_config->vector_name, l_lut_expand, l_vreg_ab_offset+l_m, l_vreg_ab_offset+l_m, 0, 0, 0, 0 );
    libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPANDD, i_micro_kernel_config->vector_name, l_vreg_ab_offset+l_m, l_mask_bits, l_vreg_ab_offset+l_m );
    libxsmm_x86_instruction_vec_compute_3reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPCMPEQB, i_micro_kernel_config->vector_name, l_vreg_ab_offset+l_m, l_mask_bits, l_vreg_ab_offset+l_m, 0);
#if 0
    libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPANDD, i_micro_kernel_config->vector_name, l_vreg_ab_offset+l_m, l_vreg_one, l_vreg_ab_offset+l_m );
#else
    libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPBLENDVB, i_micro_kernel_config->vector_name, l_vreg_ab_offset+l_m, l_vreg_one, l_vreg_ab_offset+l_m,  0, 0, 0, (l_vreg_ab_offset+l_m) << 4);
#endif
  }

  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_a, (long long)(i_xgemm_desc->lda*i_micro_kernel_config->datatype_size_in*l_k_pack_factor)/8 );

  for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
    l_b_offset = i_xgemm_desc->ldb * l_n * i_micro_kernel_config->datatype_size_in;
    libxsmm_x86_instruction_vec_move( io_generated_code,
                                    i_micro_kernel_config->instruction_set,
                                    i_micro_kernel_config->b_vmove_instruction,
                                    i_gp_reg_mapping->gp_reg_b,
                                    LIBXSMM_X86_GP_REG_UNDEF, 0,
                                    l_b_offset,
                                    i_micro_kernel_config->vector_name,
                                    l_vreg_ab_offset+4, 0, 1, 0 );
    if ( l_n == (i_n_blocking -1) ) {
      l_b_offset = i_micro_kernel_config->datatype_size_in * l_k_pack_factor;
      libxsmm_x86_instruction_alu_imm( io_generated_code,
                                   i_micro_kernel_config->alu_add_instruction,
                                   i_gp_reg_mapping->gp_reg_b,
                                   l_b_offset );
    }
    for ( l_m = 0; l_m < l_m_blocking; l_m++ ) {
      /* issue fma */
      libxsmm_x86_instruction_vec_compute_3reg( io_generated_code,
                                                  (LIBXSMM_GEMM_GETENUM_B_UNSIGNED(i_xgemm_desc->datatype) >  0) ? i_micro_kernel_config->vmul_instruction : LIBXSMM_X86_INSTR_VPDPBSSD,
                                                  i_micro_kernel_config->vector_name,
                                                  l_vreg_ab_offset + l_m,
                                                  l_vreg_ab_offset + 4,
                                                  l_vec_reg_acc_start + l_m + (l_m_blocking * l_n) );
    }
  }
}



