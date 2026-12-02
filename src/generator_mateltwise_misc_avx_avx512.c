/******************************************************************************
* Copyright (c) Intel Corporation - All rights reserved.                      *
* This file is part of the LIBXSMM library.                                   *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/libxsmm/libxsmm/                    *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
/* Evangelos Georganas (Intel Corp.)
******************************************************************************/
#include "generator_common_x86.h"
#include "generator_mateltwise_sse_avx_avx512.h"
#include "generator_mateltwise_misc_avx_avx512.h"
#include "generator_x86_instructions.h"
#include "generator_common.h"


LIBXSMM_API_INTERN
void libxsmm_generator_mn_code_block_replicate_col_var_avx_avx512( libxsmm_generated_code*                        io_generated_code,
    libxsmm_loop_label_tracker*                    io_loop_label_tracker,
    libxsmm_mateltwise_gp_reg_mapping*             i_gp_reg_mapping,
    libxsmm_mateltwise_kernel_config*              i_micro_kernel_config,
    const libxsmm_meltw_descriptor*                i_mateltwise_desc,
    unsigned int                                   vlen,
    unsigned int                                   m_trips_loop,
    unsigned int                                   m_unroll_factor,
    unsigned int                                   peeled_m_trips,
    unsigned int                                   i_use_masking,
    unsigned int                                   mask_in,
    unsigned int                                   mask_out) {
  unsigned int im;
  char vname_in   = (io_generated_code->arch < LIBXSMM_X86_AVX512_SKX) ? 'y' : 'z';
  char vname_out  = (io_generated_code->arch < LIBXSMM_X86_AVX512_SKX) ? 'y' : 'z';
  unsigned int upconvert_input_bf16f32 = 0;
  unsigned int upconvert_input_bf8f32 = 0;
  unsigned int upconvert_input_hf8f32 = 0;
  unsigned int upconvert_input_f16f32 = 0;
  unsigned int downconvert_input_f32bf16 = 0;
  unsigned int downconvert_input_f32bf8 = 0;
  unsigned int downconvert_input_f32hf8 = 0;
  unsigned int downconvert_input_f32f16 = 0;

  if (io_generated_code->arch < LIBXSMM_X86_AVX512_SKX) {
    if ((LIBXSMM_DATATYPE_BF16 == libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0)) && (LIBXSMM_DATATYPE_F32 == libxsmm_meltw_getenum_precision( i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT ))) {
      vname_in = 'x';
      upconvert_input_bf16f32 = 1;
    }
    if ((LIBXSMM_DATATYPE_BF8 == libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0)) && (LIBXSMM_DATATYPE_F32 == libxsmm_meltw_getenum_precision( i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT ))) {
      vname_in = 'x';
      upconvert_input_bf8f32 = 1;
    }
    if ((LIBXSMM_DATATYPE_HF8 == libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0)) && (LIBXSMM_DATATYPE_F32 == libxsmm_meltw_getenum_precision( i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT ))) {
      vname_in = 'x';
      upconvert_input_hf8f32 = 1;
    }

    if ((LIBXSMM_DATATYPE_F16 == libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0)) && (LIBXSMM_DATATYPE_F32 == libxsmm_meltw_getenum_precision( i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT ))) {
      vname_in = 'x';
      upconvert_input_f16f32 = 1;
    }

    if ((LIBXSMM_DATATYPE_BF16 == libxsmm_meltw_getenum_precision( i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT )) && (LIBXSMM_DATATYPE_F32 == libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0))) {
      vname_out = 'x';
      downconvert_input_f32bf16 = 1;
    }

    if ((LIBXSMM_DATATYPE_F16 == libxsmm_meltw_getenum_precision( i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT )) && (LIBXSMM_DATATYPE_F32 == libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0))) {
      vname_out = 'x';
      downconvert_input_f32f16 = 1;
    }

    if ((LIBXSMM_DATATYPE_BF8 == libxsmm_meltw_getenum_precision( i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT )) && (LIBXSMM_DATATYPE_F32 == libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0))) {
      vname_out = 'x';
      downconvert_input_f32bf8 = 1;
    }
    if ((LIBXSMM_DATATYPE_HF8 == libxsmm_meltw_getenum_precision( i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT )) && (LIBXSMM_DATATYPE_F32 == libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0))) {
      vname_out = 'x';
      downconvert_input_f32hf8 = 1;
    }
  } else {
    if ((LIBXSMM_DATATYPE_BF16 == libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0)) && (LIBXSMM_DATATYPE_F32 == libxsmm_meltw_getenum_precision( i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT ))) {
      vname_in = 'y';
      upconvert_input_bf16f32 = 1;
    }

    if ((LIBXSMM_DATATYPE_F16 == libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0)) && (LIBXSMM_DATATYPE_F32 == libxsmm_meltw_getenum_precision( i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT ))) {
      vname_in = 'y';
      upconvert_input_f16f32 = 1;
    }

    if ((LIBXSMM_DATATYPE_BF8 == libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0)) && (LIBXSMM_DATATYPE_F32 == libxsmm_meltw_getenum_precision( i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT ))) {
      vname_in = 'x';
      upconvert_input_bf8f32 = 1;
    }

    if ((LIBXSMM_DATATYPE_HF8 == libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0)) && (LIBXSMM_DATATYPE_F32 == libxsmm_meltw_getenum_precision( i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT ))) {
      vname_in = 'x';
      upconvert_input_hf8f32 = 1;
    }

    if ((LIBXSMM_DATATYPE_BF16 == libxsmm_meltw_getenum_precision( i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT )) && (LIBXSMM_DATATYPE_F32 == libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0))) {
      vname_out = 'y';
      downconvert_input_f32bf16 = 1;
    }

    if ((LIBXSMM_DATATYPE_F16 == libxsmm_meltw_getenum_precision( i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT )) && (LIBXSMM_DATATYPE_F32 == libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0))) {
      vname_out = 'y';
      downconvert_input_f32f16 = 1;
    }

    if ((LIBXSMM_DATATYPE_BF8 == libxsmm_meltw_getenum_precision( i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT )) && (LIBXSMM_DATATYPE_F32 == libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0))) {
      vname_out = 'x';
      downconvert_input_f32bf8 = 1;
    }
    if ((LIBXSMM_DATATYPE_HF8 == libxsmm_meltw_getenum_precision( i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT )) && (LIBXSMM_DATATYPE_F32 == libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0))) {
      vname_out = 'x';
      downconvert_input_f32hf8 = 1;
    }
  }
  if (m_trips_loop > 1) {
    libxsmm_generator_mateltwise_header_m_loop( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_gp_reg_mapping->gp_reg_m_loop );
  }

  for (im = 0; im < m_unroll_factor; im++) {
    unsigned int use_masking = ((im == m_unroll_factor - 1) && (i_use_masking == 1)) ? 1 : 0;
    if ((upconvert_input_f16f32 > 0) && (io_generated_code->arch >= LIBXSMM_X86_AVX512_VL256_SKX)) {
      libxsmm_x86_instruction_vec_compute_mem_2reg_mask_imm8(io_generated_code,
                                                         LIBXSMM_X86_INSTR_VCVTPH2PS,
                                                         i_micro_kernel_config->vector_name,
                                                         i_gp_reg_mapping->gp_reg_in,
                                                         LIBXSMM_X86_GP_REG_UNDEF,
                                                         0,
                                                         im * vlen * i_micro_kernel_config->datatype_size_in,
                                                         0,
                                                         LIBXSMM_X86_VEC_REG_UNDEF,
                                                         im,
                                                         (use_masking > 0) ? mask_in : 0,
                                                         0,
                                                         0);
    } else {
      libxsmm_x86_instruction_unified_vec_move( io_generated_code,
        i_micro_kernel_config->vmove_instruction_in,
        i_gp_reg_mapping->gp_reg_in,
        LIBXSMM_X86_GP_REG_UNDEF,
        0,
        im * vlen * i_micro_kernel_config->datatype_size_in,
        vname_in,
        im,
        use_masking,
        mask_in,
        0 );

      if (upconvert_input_bf16f32 > 0) {
        libxsmm_generator_cvtbf16ps_sse_avx2_avx512(io_generated_code, i_micro_kernel_config->vector_name, im, im);
      } else if (upconvert_input_f16f32 > 0) {
        libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTPH2PS, i_micro_kernel_config->vector_name, im, im );
      } else if (upconvert_input_bf8f32 > 0) {
        libxsmm_generator_cvtbf8ps_avx512(io_generated_code, i_micro_kernel_config->vector_name, im, im);
      } else if (upconvert_input_hf8f32 > 0) {
        libxsmm_generator_vcvthf8_to_f32_avx512_preppedstack( io_generated_code, i_micro_kernel_config->vector_name,
            im, im, i_micro_kernel_config->dcvt_zmm_aux0, i_micro_kernel_config->dcvt_zmm_aux1, i_micro_kernel_config->dcvt_mask_aux0, i_micro_kernel_config->dcvt_mask_aux1 );
      }

      if (downconvert_input_f32bf16 > 0) {
        if ((io_generated_code->arch < LIBXSMM_X86_AVX512_CPX) && (io_generated_code->arch != LIBXSMM_X86_AVX512_VL256_CPX) && (io_generated_code->arch != LIBXSMM_X86_AVX512_VL256_NVL) && (io_generated_code->arch != LIBXSMM_X86_AVX2_SRF)) {
          libxsmm_generator_vcvtneps2bf16_avx512_preppedstack( io_generated_code, i_micro_kernel_config->vector_name,
              im, im,
              i_micro_kernel_config->dcvt_zmm_aux0, i_micro_kernel_config->dcvt_zmm_aux1,
              i_micro_kernel_config->dcvt_mask_aux0, i_micro_kernel_config->dcvt_mask_aux1, 0);
        } else {
         libxsmm_x86_instruction_vec_compute_2reg( io_generated_code, LIBXSMM_X86_INSTR_VCVTNEPS2BF16, i_micro_kernel_config->vector_name, im, im );
        }
      } else if (downconvert_input_f32bf8 > 0) {
        unsigned int l_use_stoch = 0;
        if ( (i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_STOCHASTIC_ROUND) > 0 ) {
          l_use_stoch = 1;
          libxsmm_generator_xoshiro128pp_axv2_avx512 ( io_generated_code, i_micro_kernel_config->vector_name,
                                                       i_micro_kernel_config->prng_state0_vreg, i_micro_kernel_config->prng_state1_vreg,
                                                       i_micro_kernel_config->prng_state2_vreg, i_micro_kernel_config->prng_state3_vreg,
                                                       i_micro_kernel_config->prng_vreg_tmp0, i_micro_kernel_config->prng_vreg_tmp1,
                                                       i_micro_kernel_config->prng_vreg_rand);
        }

        libxsmm_generator_vcvtneps2bf8_avx512_preppedstack( io_generated_code, i_micro_kernel_config->vector_name,
            im, im,
            i_micro_kernel_config->dcvt_zmm_aux0, i_micro_kernel_config->dcvt_zmm_aux1,
            i_micro_kernel_config->dcvt_mask_aux0, i_micro_kernel_config->dcvt_mask_aux1,
            l_use_stoch, i_micro_kernel_config->prng_vreg_rand );
      } else if (downconvert_input_f32hf8 > 0) {
        libxsmm_generator_vcvtf32_to_hf8_avx512_preppedstack( io_generated_code, i_micro_kernel_config->vector_name,
            im, im,
            i_micro_kernel_config->dcvt_zmm_aux0, i_micro_kernel_config->dcvt_zmm_aux1, i_micro_kernel_config->dcvt_zmm_aux2, i_micro_kernel_config->dcvt_zmm_aux3,
            i_micro_kernel_config->dcvt_mask_aux0, i_micro_kernel_config->dcvt_mask_aux1, i_micro_kernel_config->dcvt_mask_aux2 );
      }

      if (downconvert_input_f32f16 > 0) {
         libxsmm_x86_instruction_vec_compute_2reg_imm8( io_generated_code, LIBXSMM_X86_INSTR_VCVTPS2PH, i_micro_kernel_config->vector_name, im, im, 0x0 );
      }
    }
  }

  libxsmm_generator_mateltwise_header_n_dyn_loop(io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_gp_reg_mapping->gp_reg_n_loop, 0);

  for (im = 0; im < m_unroll_factor; im++) {
    unsigned int use_masking = ((im == m_unroll_factor - 1) && (i_use_masking == 1)) ? 1 : 0;
    libxsmm_x86_instruction_unified_vec_move( io_generated_code,
        ( ((downconvert_input_f32bf8 > 0) || (downconvert_input_f32hf8 > 0)) && (use_masking == 0) && (io_generated_code->arch < LIBXSMM_X86_AVX512_SKX) ) ? LIBXSMM_X86_INSTR_VMOVSD : i_micro_kernel_config->vmove_instruction_out,
        i_gp_reg_mapping->gp_reg_out,
        LIBXSMM_X86_GP_REG_UNDEF,
        0,
        im * vlen * i_micro_kernel_config->datatype_size_out,
        vname_out,
        im,
        use_masking,
        mask_out,
        1 );
  }

  libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_out, (long long)i_mateltwise_desc->ldo * i_micro_kernel_config->datatype_size_out);
  libxsmm_generator_mateltwise_footer_n_dyn_loop(io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_gp_reg_mapping->gp_reg_n_loop, i_gp_reg_mapping->gp_reg_n);
  libxsmm_x86_instruction_alu_imm(io_generated_code, LIBXSMM_X86_INSTR_IMUL, i_gp_reg_mapping->gp_reg_n_loop, (long long)i_mateltwise_desc->ldo * i_micro_kernel_config->datatype_size_out);
  libxsmm_x86_instruction_alu_reg(io_generated_code, i_micro_kernel_config->alu_sub_instruction, i_gp_reg_mapping->gp_reg_n_loop, i_gp_reg_mapping->gp_reg_out);

  if ((m_trips_loop > 1) || ((m_trips_loop == 1) && (peeled_m_trips > 0))) {
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_in, (long long)m_unroll_factor * vlen * i_micro_kernel_config->datatype_size_in);
    libxsmm_x86_instruction_alu_imm( io_generated_code, i_micro_kernel_config->alu_add_instruction, i_gp_reg_mapping->gp_reg_out, (long long)m_unroll_factor * vlen * i_micro_kernel_config->datatype_size_out);
    if (m_trips_loop > 1) {
      libxsmm_generator_mateltwise_footer_m_loop( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, i_gp_reg_mapping->gp_reg_m_loop, m_trips_loop);
    }
  }
}

LIBXSMM_API_INTERN
void libxsmm_generator_replicate_col_var_avx_avx512_microkernel( libxsmm_generated_code*                        io_generated_code,
    libxsmm_loop_label_tracker*                    io_loop_label_tracker,
    libxsmm_mateltwise_gp_reg_mapping*             i_gp_reg_mapping,
    libxsmm_mateltwise_kernel_config*              i_micro_kernel_config,
    const libxsmm_meltw_descriptor*                i_mateltwise_desc ) {

  unsigned int m, use_m_masking, m_trips, m_unroll_factor, m_trips_loop, peeled_m_trips, vlen, max_m_unrolling;
  unsigned int in_tsize, out_tsize, tsize;
  unsigned int mask_in = 1, mask_out = 1, mask_out_count;
  unsigned int END_LABEL = 1;
  int l_offset_ptr_a = (int)sizeof(libxsmm_matrix_op_arg);
  int l_offset_ptr_b = (int)(sizeof(libxsmm_matrix_op_arg) + sizeof(libxsmm_matrix_arg));
  libxsmm_jump_label_tracker l_jump_label_tracker;
  libxsmm_reset_jump_label_tracker(&l_jump_label_tracker);

  /* Configure the register mapping for this eltwise kernel */
  i_gp_reg_mapping->gp_reg_in        = LIBXSMM_X86_GP_REG_R8;
  i_gp_reg_mapping->gp_reg_out       = LIBXSMM_X86_GP_REG_R9;
  i_gp_reg_mapping->gp_reg_n_loop    = LIBXSMM_X86_GP_REG_R10;
  i_gp_reg_mapping->gp_reg_m_loop    = LIBXSMM_X86_GP_REG_RAX;
  i_gp_reg_mapping->gp_reg_n         = LIBXSMM_X86_GP_REG_R11;
  i_gp_reg_mapping->gp_reg_prngstate = LIBXSMM_X86_GP_REG_RDX;

  /* load the input pointer and output pointer and the variable N */
  libxsmm_x86_instruction_alu_mem( io_generated_code,
    i_micro_kernel_config->alu_mov_instruction,
    i_gp_reg_mapping->gp_reg_param_struct,
    LIBXSMM_X86_GP_REG_UNDEF, 0,
    0,
    i_gp_reg_mapping->gp_reg_n,
    0 );

  libxsmm_x86_instruction_alu_mem( io_generated_code,
    i_micro_kernel_config->alu_mov_instruction,
    i_gp_reg_mapping->gp_reg_n,
    LIBXSMM_X86_GP_REG_UNDEF, 0,
    0,
    i_gp_reg_mapping->gp_reg_n,
    0 );

  /* in case of stochastic round, load pointer to state */
  if ( (i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_STOCHASTIC_ROUND) > 0 ) {
    libxsmm_x86_instruction_alu_mem( io_generated_code,
      i_micro_kernel_config->alu_mov_instruction,
      i_gp_reg_mapping->gp_reg_param_struct,
      LIBXSMM_X86_GP_REG_UNDEF, 0,
      LIBXSMM_MATRIX_OP_ARG_OFFSET(secondary),
      i_gp_reg_mapping->gp_reg_prngstate,
      0 );
  }

  libxsmm_x86_instruction_alu_imm(io_generated_code, i_micro_kernel_config->alu_cmp_instruction, i_gp_reg_mapping->gp_reg_n, 0);
  libxsmm_x86_instruction_jump_to_label(io_generated_code, LIBXSMM_X86_INSTR_JLE, END_LABEL, &l_jump_label_tracker);

  libxsmm_x86_instruction_alu_mem( io_generated_code,
      i_micro_kernel_config->alu_mov_instruction,
      i_gp_reg_mapping->gp_reg_param_struct,
      LIBXSMM_X86_GP_REG_UNDEF, 0,
      l_offset_ptr_a,
      i_gp_reg_mapping->gp_reg_in,
      0 );

  libxsmm_x86_instruction_alu_mem( io_generated_code,
      i_micro_kernel_config->alu_mov_instruction,
      i_gp_reg_mapping->gp_reg_param_struct,
      LIBXSMM_X86_GP_REG_UNDEF, 0,
      l_offset_ptr_b,
      i_gp_reg_mapping->gp_reg_out,
      0 );

  if (LIBXSMM_DATATYPE_BF16 == libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0)) {
    in_tsize = 2;
  } else if (LIBXSMM_DATATYPE_BF8 == libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0)) {
    in_tsize = 1;
  } else if (LIBXSMM_DATATYPE_HF8 == libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0)) {
    in_tsize = 1;
  } else if (LIBXSMM_DATATYPE_F16 == libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0)) {
    in_tsize = 2;
  } else if (LIBXSMM_DATATYPE_F32 == libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0)) {
    in_tsize = 4;
  } else { /* This should not happen */
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_UNSUP_DATATYPE );
    return;
  }

  if (LIBXSMM_DATATYPE_BF16 == libxsmm_meltw_getenum_precision( i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT )) {
    out_tsize = 2;
  } else if (LIBXSMM_DATATYPE_BF8 == libxsmm_meltw_getenum_precision( i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT )) {
    out_tsize = 1;
  } else if (LIBXSMM_DATATYPE_HF8 == libxsmm_meltw_getenum_precision( i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT )) {
    out_tsize = 1;
  } else if (LIBXSMM_DATATYPE_F16 == libxsmm_meltw_getenum_precision( i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT )) {
    out_tsize = 2;
  } else if (LIBXSMM_DATATYPE_F32 == libxsmm_meltw_getenum_precision( i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT )) {
    out_tsize = 4;
  } else { /* This should not happen */
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_UNSUP_DATATYPE );
    return;
  }

  tsize = LIBXSMM_MAX(in_tsize, out_tsize);
  vlen = (io_generated_code->arch < LIBXSMM_X86_AVX512_SKX) ? 32/tsize : 64/tsize;
  max_m_unrolling = (io_generated_code->arch < LIBXSMM_X86_AVX512_SKX) ? 16 : 32;

  m                 = i_mateltwise_desc->m;
  use_m_masking     = (m % vlen == 0) ? 0 : 1;
  m_trips           = (m + vlen - 1) / vlen;
  m_unroll_factor   = m_trips;
  m_trips_loop      = 1;
  peeled_m_trips    = 0;

  /* In this case we have to use CPX replacement sequence for downconverts... */
 if ((io_generated_code->arch < LIBXSMM_X86_AVX512_CPX) && (io_generated_code->arch != LIBXSMM_X86_AVX512_VL256_CPX) && (io_generated_code->arch != LIBXSMM_X86_AVX512_VL256_NVL) && (io_generated_code->arch != LIBXSMM_X86_AVX2_SRF)
      && (LIBXSMM_DATATYPE_F32 == libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0)) && (LIBXSMM_DATATYPE_BF16 == libxsmm_meltw_getenum_precision( i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT )) ) {
    libxsmm_generator_vcvtneps2bf16_avx512_prep_stack( io_generated_code, LIBXSMM_X86_GP_REG_RAX );
    i_micro_kernel_config->dcvt_zmm_aux0 = 31;
    i_micro_kernel_config->dcvt_zmm_aux1 = 30;
    if (io_generated_code->arch < LIBXSMM_X86_AVX512_VL256_SKX) {
      i_micro_kernel_config->dcvt_zmm_aux0 = max_m_unrolling - 1;
      i_micro_kernel_config->dcvt_zmm_aux1 = max_m_unrolling - 2;
    }
    /*i_micro_kernel_config->dcvt_mask_aux0 = 2;*/
    i_micro_kernel_config->dcvt_mask_aux0 = 3;
    max_m_unrolling -= 2;
  } else if ( (LIBXSMM_DATATYPE_F32 == libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0)) && (LIBXSMM_DATATYPE_BF8 == libxsmm_meltw_getenum_precision( i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT )) ) {
    if ( (i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_STOCHASTIC_ROUND) > 0 ) {
      const char l_vname = (io_generated_code->arch < LIBXSMM_X86_AVX512_SKX) ? 'y' : 'z';
      i_micro_kernel_config->prng_state0_vreg = 31;
      i_micro_kernel_config->prng_state1_vreg = 30;
      i_micro_kernel_config->prng_state2_vreg = 29;
      i_micro_kernel_config->prng_state3_vreg = 28;
      i_micro_kernel_config->prng_vreg_tmp0   = 27;
      i_micro_kernel_config->prng_vreg_tmp1   = 26;
      i_micro_kernel_config->prng_vreg_rand   = 25;
      i_micro_kernel_config->dcvt_zmm_aux0    = 24;
      i_micro_kernel_config->dcvt_zmm_aux1    = 23;
      i_micro_kernel_config->dcvt_mask_aux0   = 3;
      i_micro_kernel_config->dcvt_mask_aux1   = 4;

      libxsmm_generator_load_prng_state_avx_avx512( io_generated_code, l_vname, i_gp_reg_mapping->gp_reg_prngstate,
                                                    i_micro_kernel_config->prng_state0_vreg, i_micro_kernel_config->prng_state1_vreg,
                                                    i_micro_kernel_config->prng_state2_vreg, i_micro_kernel_config->prng_state3_vreg );
      libxsmm_generator_vcvtneps2bf8_avx512_prep_stack( io_generated_code, LIBXSMM_X86_GP_REG_RAX );

      max_m_unrolling -= 9;
    } else {
      libxsmm_generator_vcvtneps2bf8_avx512_prep_stack( io_generated_code, LIBXSMM_X86_GP_REG_RAX );
      i_micro_kernel_config->dcvt_zmm_aux0 = 31;
      i_micro_kernel_config->dcvt_zmm_aux1 = 30;
      /*i_micro_kernel_config->dcvt_mask_aux0 = 2;*/
      i_micro_kernel_config->dcvt_mask_aux0 = 3;
      max_m_unrolling -= 2;
    }
  } else if ( (LIBXSMM_DATATYPE_HF8 == libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0)) || (LIBXSMM_DATATYPE_HF8 == libxsmm_meltw_getenum_precision( i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT )) ) {
    libxsmm_generator_vcvt_hf8_tofrom_f32_avx512_prep_stack( io_generated_code, LIBXSMM_X86_GP_REG_RAX );
    i_micro_kernel_config->dcvt_zmm_aux0 = 31;
    i_micro_kernel_config->dcvt_zmm_aux1 = 30;
    i_micro_kernel_config->dcvt_mask_aux0 = 3;
    i_micro_kernel_config->dcvt_mask_aux1 = 4;
    max_m_unrolling -= 2;
    if (LIBXSMM_DATATYPE_HF8 == libxsmm_meltw_getenum_precision( i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT )) {
      i_micro_kernel_config->dcvt_zmm_aux2 = 29;
      i_micro_kernel_config->dcvt_zmm_aux3 = 28;
      i_micro_kernel_config->dcvt_mask_aux2 = 5;
      max_m_unrolling -= 2;
    }
  }

  if (use_m_masking == 1) {
    if (io_generated_code->arch >= LIBXSMM_X86_AVX512_VL256_SKX) {
      const libxsmm_datatype precision = (libxsmm_datatype)(
          (libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0) == libxsmm_meltw_getenum_precision( i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT ) )
        ? libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0) /* treat signed and unsigned types as equal */
        : LIBXSMM_DATATYPE_F32);
      mask_out = 1;
      mask_in = 1;
      mask_out_count = vlen - (m % vlen);
      libxsmm_generator_initialize_avx512_mask(io_generated_code, LIBXSMM_X86_GP_REG_RAX, mask_out, mask_out_count, precision);
    } else {
      if (LIBXSMM_DATATYPE_BF16 == libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0) || LIBXSMM_DATATYPE_F16 == libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0)) {
        mask_in = m % vlen;
        if (LIBXSMM_DATATYPE_BF16 == libxsmm_meltw_getenum_precision( i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT ) || LIBXSMM_DATATYPE_F16 == libxsmm_meltw_getenum_precision( i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT )) {
          mask_out = mask_in;
        } else {
          mask_out = max_m_unrolling - 1;
          libxsmm_generator_initialize_avx_mask(io_generated_code, mask_out, m % vlen, LIBXSMM_DATATYPE_F32);
          max_m_unrolling--;
        }
      } else {
        mask_in = max_m_unrolling - 1;
        libxsmm_generator_initialize_avx_mask(io_generated_code, mask_in, m % vlen, LIBXSMM_DATATYPE_F32);
        max_m_unrolling--;
        if (LIBXSMM_DATATYPE_BF16 == libxsmm_meltw_getenum_precision( i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT ) || LIBXSMM_DATATYPE_F16 == libxsmm_meltw_getenum_precision( i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT )) {
          mask_out = m % vlen;
        } else {
          mask_out = mask_in;
        }
      }
    }
  }

  /* In this case we have to generate a loop for m */
  if (m_unroll_factor > max_m_unrolling) {
    m_unroll_factor = max_m_unrolling;
    m_trips_loop = m_trips/m_unroll_factor;
    peeled_m_trips = m_trips  - m_unroll_factor * m_trips_loop;
    if ((use_m_masking > 0) && (peeled_m_trips == 0)) {
      m_trips_loop--;
      peeled_m_trips = m_trips  - m_unroll_factor * m_trips_loop;
    }
  } else {
    if ((use_m_masking > 0) && (peeled_m_trips == 0)) {
      m_trips_loop--;
      peeled_m_trips = m_trips  - m_unroll_factor * m_trips_loop;
    }
  }

  if (m_trips_loop >= 1) {
    libxsmm_generator_mn_code_block_replicate_col_var_avx_avx512( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config, i_mateltwise_desc,
        vlen, m_trips_loop, m_unroll_factor, peeled_m_trips, 0, mask_in, mask_out );
  }
  if (peeled_m_trips > 0) {
    libxsmm_generator_mn_code_block_replicate_col_var_avx_avx512( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config, i_mateltwise_desc,
        vlen, 0, peeled_m_trips, peeled_m_trips, use_m_masking, mask_in, mask_out );
  }

  /* In this case we have to use CPX replacement sequence for downconverts... */
  if ((io_generated_code->arch < LIBXSMM_X86_AVX512_CPX) && (io_generated_code->arch != LIBXSMM_X86_AVX512_VL256_CPX) && (io_generated_code->arch != LIBXSMM_X86_AVX512_VL256_NVL) && (io_generated_code->arch != LIBXSMM_X86_AVX2_SRF) && (LIBXSMM_DATATYPE_BF16 != libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0)) && (LIBXSMM_DATATYPE_BF16 == libxsmm_meltw_getenum_precision( i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT )) ) {
    libxsmm_generator_vcvtneps2bf16_avx512_clean_stack( io_generated_code, LIBXSMM_X86_GP_REG_RAX );
  } else if ( (LIBXSMM_DATATYPE_BF8 != libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0)) && (LIBXSMM_DATATYPE_BF8 == libxsmm_meltw_getenum_precision( i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT )) ) {
    if ( (i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_STOCHASTIC_ROUND) > 0 ) {
      const char l_vname = (io_generated_code->arch < LIBXSMM_X86_AVX512_SKX) ? 'y' : 'z';
      libxsmm_generator_store_prng_state_avx_avx512( io_generated_code, l_vname, i_gp_reg_mapping->gp_reg_prngstate,
                                                     i_micro_kernel_config->prng_state0_vreg, i_micro_kernel_config->prng_state1_vreg,
                                                     i_micro_kernel_config->prng_state2_vreg, i_micro_kernel_config->prng_state3_vreg );
    }
    libxsmm_generator_vcvtneps2bf8_avx512_clean_stack( io_generated_code, LIBXSMM_X86_GP_REG_RAX );
  } else if ( (LIBXSMM_DATATYPE_HF8 == libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0)) || (LIBXSMM_DATATYPE_HF8 == libxsmm_meltw_getenum_precision( i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT )) ) {
    libxsmm_generator_vcvt_hf8_tofrom_f32_avx512_clean_stack( io_generated_code, LIBXSMM_X86_GP_REG_RAX );
  }
  libxsmm_x86_instruction_register_jump_label(io_generated_code, END_LABEL, &l_jump_label_tracker);
}

#define LIBXSMM_SELECT_BCAST_NONE 0
#define LIBXSMM_SELECT_BCAST_ROW  1
#define LIBXSMM_SELECT_BCAST_COL  2
#define LIBXSMM_SELECT_BCAST_SCA  3

/* bit-exact select: out = (bit == 1) ? in1 : in0 with one selector bit per element */
typedef struct libxsmm_select_bitmask_x86_cfg {
  unsigned int tsize;
  unsigned int vlen;
  char vname;
  unsigned int has_kmask;
  unsigned int bcast[2];
  unsigned int gp_in[2];
  unsigned int gp_mask;
  unsigned int gp_out;
  unsigned int vmove_full;
  unsigned int vmove_tail;
  unsigned int vreg_bcast[2];
  unsigned int vreg_tmp;
  unsigned int vreg_c0;
  unsigned int vreg_c1;
  unsigned int vreg_tail_mask;
  unsigned int tail_cnt;
} libxsmm_select_bitmask_x86_cfg;

LIBXSMM_API_INLINE
void libxsmm_generator_select_bitmask_load_bcast( libxsmm_generated_code*               io_generated_code,
                                                 const libxsmm_select_bitmask_x86_cfg* i_cfg,
                                                 unsigned int                          i_op ) {
  unsigned int l_instr = LIBXSMM_X86_INSTR_VPBROADCASTB;
  if (2 == i_cfg->tsize) {
    l_instr = LIBXSMM_X86_INSTR_VPBROADCASTW;
  } else if (4 == i_cfg->tsize) {
    l_instr = (i_cfg->has_kmask > 0) ? LIBXSMM_X86_INSTR_VPBROADCASTD : LIBXSMM_X86_INSTR_VBROADCASTSS;
  } else if (8 == i_cfg->tsize) {
    l_instr = (i_cfg->has_kmask > 0) ? LIBXSMM_X86_INSTR_VPBROADCASTQ : LIBXSMM_X86_INSTR_VPBROADCASTQ_VEX;
  }
  libxsmm_x86_instruction_unified_vec_move( io_generated_code, l_instr, i_cfg->gp_in[i_op], LIBXSMM_X86_GP_REG_UNDEF, 0, 0,
                                            i_cfg->vname, i_cfg->vreg_bcast[i_op], 0, 0, 0 );
}

LIBXSMM_API_INLINE
void libxsmm_generator_select_bitmask_load_mask_blend( libxsmm_generated_code*               io_generated_code,
                                                       const libxsmm_select_bitmask_x86_cfg* i_cfg,
                                                       unsigned int                          i_elem_off,
                                                       unsigned int                          i_cnt,
                                                       unsigned int                          i_reg_in0,
                                                       unsigned int                          i_reg_in1,
                                                       unsigned int                          i_reg_dst ) {
  const int l_byte = (int)(i_elem_off / 8);
  const unsigned int l_shift = i_elem_off % 8;

  if (i_cfg->has_kmask > 0) {
    const unsigned int l_blend_instr = (1 == i_cfg->tsize) ? LIBXSMM_X86_INSTR_VPBLENDMB : ((2 == i_cfg->tsize) ? LIBXSMM_X86_INSTR_VPBLENDMW :
                                       ((4 == i_cfg->tsize) ? LIBXSMM_X86_INSTR_VPBLENDMD : LIBXSMM_X86_INSTR_VPBLENDMQ));
    /* the mask rows are only padded to 2 bytes: never load past the bits of the last vector */
    const unsigned int l_bits = (i_cnt <= 16) ? 16 : ((i_cnt <= 32) ? 32 : ((i_cnt <= 48) ? 48 : 64));
    const unsigned int l_load_bits = LIBXSMM_MIN(i_cfg->vlen, l_bits);
    if (l_load_bits <= 8) {
      libxsmm_x86_instruction_mask_move_mem( io_generated_code, LIBXSMM_X86_INSTR_KMOVB_LD, i_cfg->gp_mask, LIBXSMM_X86_GP_REG_UNDEF, 0, l_byte, 2 );
      if (l_shift > 0) {
        libxsmm_x86_instruction_mask_compute_reg( io_generated_code, LIBXSMM_X86_INSTR_KSHIFTRB, 2, LIBXSMM_X86_VEC_REG_UNDEF, 2, l_shift );
      }
    } else if (l_load_bits == 16) {
      libxsmm_x86_instruction_mask_move_mem( io_generated_code, LIBXSMM_X86_INSTR_KMOVW_LD, i_cfg->gp_mask, LIBXSMM_X86_GP_REG_UNDEF, 0, l_byte, 2 );
    } else if (l_load_bits == 32) {
      libxsmm_x86_instruction_mask_move_mem( io_generated_code, LIBXSMM_X86_INSTR_KMOVD_LD, i_cfg->gp_mask, LIBXSMM_X86_GP_REG_UNDEF, 0, l_byte, 2 );
    } else if (l_load_bits == 48) {
      libxsmm_x86_instruction_mask_move_mem( io_generated_code, LIBXSMM_X86_INSTR_KMOVD_LD, i_cfg->gp_mask, LIBXSMM_X86_GP_REG_UNDEF, 0, l_byte, 2 );
      libxsmm_x86_instruction_mask_move_mem( io_generated_code, LIBXSMM_X86_INSTR_KMOVW_LD, i_cfg->gp_mask, LIBXSMM_X86_GP_REG_UNDEF, 0, l_byte + 4, 3 );
      libxsmm_x86_instruction_mask_compute_reg( io_generated_code, LIBXSMM_X86_INSTR_KSHIFTLQ, 3, LIBXSMM_X86_VEC_REG_UNDEF, 3, 32 );
      libxsmm_x86_instruction_mask_compute_reg( io_generated_code, LIBXSMM_X86_INSTR_KORQ, 3, 2, 2, 0 );
    } else {
      libxsmm_x86_instruction_mask_move_mem( io_generated_code, LIBXSMM_X86_INSTR_KMOVQ_LD, i_cfg->gp_mask, LIBXSMM_X86_GP_REG_UNDEF, 0, l_byte, 2 );
    }
    libxsmm_x86_instruction_vec_compute_3reg_mask( io_generated_code, l_blend_instr, i_cfg->vname, i_reg_in1, i_reg_in0, i_reg_dst, 2, 0 );
  } else {
    /* AVX2: replicate the selector bits into lanes, isolate one bit per lane and compare to obtain a full-lane blend mask */
    unsigned int l_bcast_instr = LIBXSMM_X86_INSTR_VPBROADCASTB;
    unsigned int l_cmp_instr = LIBXSMM_X86_INSTR_VPCMPEQD;
    unsigned int l_blend_instr = LIBXSMM_X86_INSTR_VBLENDVPS;
    unsigned int l_bits = i_cfg->vreg_c0;
    if (1 == i_cfg->tsize) {
      l_bcast_instr = (i_cnt <= 16) ? LIBXSMM_X86_INSTR_VPBROADCASTW : LIBXSMM_X86_INSTR_VPBROADCASTD;
      l_cmp_instr = LIBXSMM_X86_INSTR_VPCMPEQB;
      l_blend_instr = LIBXSMM_X86_INSTR_VPBLENDVB;
    } else if (2 == i_cfg->tsize) {
      l_bcast_instr = LIBXSMM_X86_INSTR_VPBROADCASTW;
      l_cmp_instr = LIBXSMM_X86_INSTR_VPCMPEQW;
      l_blend_instr = LIBXSMM_X86_INSTR_VPBLENDVB;
    } else if (8 == i_cfg->tsize) {
      l_cmp_instr = LIBXSMM_X86_INSTR_VPCMPEQQ;
      l_blend_instr = LIBXSMM_X86_INSTR_VBLENDVPD;
      l_bits = (l_shift > 0) ? i_cfg->vreg_c1 : i_cfg->vreg_c0;
    }
    libxsmm_x86_instruction_unified_vec_move( io_generated_code, l_bcast_instr, i_cfg->gp_mask, LIBXSMM_X86_GP_REG_UNDEF, 0, l_byte,
                                              'y', i_cfg->vreg_tmp, 0, 0, 0 );
    if (1 == i_cfg->tsize) {
      libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, LIBXSMM_X86_INSTR_VPSHUFB, 'y',
                                                              i_cfg->vreg_c1, i_cfg->vreg_tmp, i_cfg->vreg_tmp, 0, 0, 0, 0 );
    }
    libxsmm_x86_instruction_vec_compute_3reg( io_generated_code, LIBXSMM_X86_INSTR_VPANDD, 'y', i_cfg->vreg_tmp, l_bits, i_cfg->vreg_tmp );
    libxsmm_x86_instruction_vec_compute_3reg_imm8( io_generated_code, l_cmp_instr, 'y', i_cfg->vreg_tmp, l_bits, i_cfg->vreg_tmp, 0 );
    libxsmm_x86_instruction_vec_compute_3reg_mask_sae_imm8( io_generated_code, l_blend_instr, 'y', i_reg_in1, i_reg_in0, i_reg_dst,
                                                            0, 0, 0, (i_cfg->vreg_tmp) << 4 );
  }
}

LIBXSMM_API_INLINE
void libxsmm_generator_select_bitmask_block( libxsmm_generated_code*               io_generated_code,
                                             const libxsmm_select_bitmask_x86_cfg* i_cfg,
                                             unsigned int                          i_elem_off,
                                             unsigned int                          i_nvec,
                                             unsigned int                          i_last_cnt ) {
  unsigned int l_j, l_op;
  for (l_j = 0; l_j < i_nvec; ++l_j) {
    const unsigned int l_masked = ((l_j == i_nvec - 1) && (i_last_cnt > 0)) ? 1 : 0;
    const unsigned int l_cnt = (l_masked > 0) ? i_last_cnt : i_cfg->vlen;
    const unsigned int l_elem = i_elem_off + l_j * i_cfg->vlen;
    const int l_disp = (int)(l_elem * i_cfg->tsize);
    const unsigned int l_vmove = (l_masked > 0) ? i_cfg->vmove_tail : i_cfg->vmove_full;
    const unsigned int l_mask_arg = (i_cfg->has_kmask > 0) ? 1 : ((i_cfg->tsize <= 2) ? l_cnt : i_cfg->vreg_tail_mask);
    unsigned int l_reg_in[2];

    for (l_op = 0; l_op < 2; ++l_op) {
      if ((LIBXSMM_SELECT_BCAST_ROW == i_cfg->bcast[l_op]) || (LIBXSMM_SELECT_BCAST_SCA == i_cfg->bcast[l_op])) {
        l_reg_in[l_op] = i_cfg->vreg_bcast[l_op];
      } else {
        l_reg_in[l_op] = l_j + 4 * l_op;
        libxsmm_x86_instruction_unified_vec_move( io_generated_code, l_vmove, i_cfg->gp_in[l_op], LIBXSMM_X86_GP_REG_UNDEF, 0, l_disp,
                                                  i_cfg->vname, l_reg_in[l_op], l_masked, l_mask_arg, 0 );
      }
    }

    libxsmm_generator_select_bitmask_load_mask_blend( io_generated_code, i_cfg, l_elem, l_cnt, l_reg_in[0], l_reg_in[1], l_j );

    libxsmm_x86_instruction_unified_vec_move( io_generated_code, l_vmove, i_cfg->gp_out, LIBXSMM_X86_GP_REG_UNDEF, 0, l_disp,
                                              i_cfg->vname, l_j, l_masked, l_mask_arg, 1 );
  }
}

LIBXSMM_API_INLINE
void libxsmm_generator_select_bitmask_adjust_m( libxsmm_generated_code*               io_generated_code,
                                                const libxsmm_select_bitmask_x86_cfg* i_cfg,
                                                unsigned int                          i_alu_instr,
                                                unsigned int                          i_elems ) {
  unsigned int l_op;
  for (l_op = 0; l_op < 2; ++l_op) {
    if ((LIBXSMM_SELECT_BCAST_NONE == i_cfg->bcast[l_op]) || (LIBXSMM_SELECT_BCAST_COL == i_cfg->bcast[l_op])) {
      libxsmm_x86_instruction_alu_imm( io_generated_code, i_alu_instr, i_cfg->gp_in[l_op], (long long)i_elems * i_cfg->tsize );
    }
  }
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_alu_instr, i_cfg->gp_out, (long long)i_elems * i_cfg->tsize );
  libxsmm_x86_instruction_alu_imm( io_generated_code, i_alu_instr, i_cfg->gp_mask, (long long)i_elems / 8 );
}

LIBXSMM_API_INTERN
void libxsmm_generator_select_bitmask_avx_avx512_microkernel( libxsmm_generated_code*                        io_generated_code,
    libxsmm_loop_label_tracker*                    io_loop_label_tracker,
    libxsmm_mateltwise_gp_reg_mapping*             i_gp_reg_mapping,
    libxsmm_mateltwise_kernel_config*              i_micro_kernel_config,
    const libxsmm_meltw_descriptor*                i_mateltwise_desc ) {
  const libxsmm_bitfield l_flags = i_mateltwise_desc->flags;
  const unsigned int l_m = i_mateltwise_desc->m;
  const unsigned int l_n = i_mateltwise_desc->n;
  const unsigned int l_ld[2] = { i_mateltwise_desc->ldi, i_mateltwise_desc->ldi2 };
  /* 4 vectors per M-iteration keep the selector pointer byte-aligned, also for 4 lanes per vector */
  const unsigned int l_unroll = 4;
  const unsigned int l_gp_n_loop = LIBXSMM_X86_GP_REG_R10;
  const unsigned int l_gp_m_loop = LIBXSMM_X86_GP_REG_R11;
  const unsigned int l_gp_tmp = LIBXSMM_X86_GP_REG_R13;
  const int l_offset_ptr[4] = { (int)sizeof(libxsmm_matrix_op_arg), (int)(sizeof(libxsmm_matrix_op_arg) + sizeof(libxsmm_matrix_arg)),
                                (int)(sizeof(libxsmm_matrix_op_arg) + 2*sizeof(libxsmm_matrix_arg)), (int)(sizeof(libxsmm_matrix_op_arg) + 3*sizeof(libxsmm_matrix_arg)) };
  libxsmm_select_bitmask_x86_cfg l_cfg;
  unsigned int l_m_block, l_m_iters, l_m_rem, l_op;

  memset(&l_cfg, 0, sizeof(l_cfg));
  l_cfg.tsize = LIBXSMM_TYPESIZE(libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0));
  l_cfg.has_kmask = (io_generated_code->arch >= LIBXSMM_X86_AVX512_VL256_SKX) ? 1 : 0;
  l_cfg.vname = (io_generated_code->arch >= LIBXSMM_X86_AVX512_SKX) ? 'z' : 'y';
  if ( (io_generated_code->arch < LIBXSMM_X86_AVX2) || ((1 != l_cfg.tsize) && (2 != l_cfg.tsize) && (4 != l_cfg.tsize) && (8 != l_cfg.tsize)) ) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_UNSUP_DATATYPE );
    return;
  }
  l_cfg.vlen = ((l_cfg.vname == 'z') ? 64 : 32) / l_cfg.tsize;

  l_cfg.bcast[0] = ((l_flags & LIBXSMM_MELTW_FLAG_TERNARY_BCAST_ROW_IN_0) > 0) ? LIBXSMM_SELECT_BCAST_ROW :
                   (((l_flags & LIBXSMM_MELTW_FLAG_TERNARY_BCAST_COL_IN_0) > 0) ? LIBXSMM_SELECT_BCAST_COL :
                   (((l_flags & LIBXSMM_MELTW_FLAG_TERNARY_BCAST_SCALAR_IN_0) > 0) ? LIBXSMM_SELECT_BCAST_SCA : LIBXSMM_SELECT_BCAST_NONE));
  l_cfg.bcast[1] = ((l_flags & LIBXSMM_MELTW_FLAG_TERNARY_BCAST_ROW_IN_1) > 0) ? LIBXSMM_SELECT_BCAST_ROW :
                   (((l_flags & LIBXSMM_MELTW_FLAG_TERNARY_BCAST_COL_IN_1) > 0) ? LIBXSMM_SELECT_BCAST_COL :
                   (((l_flags & LIBXSMM_MELTW_FLAG_TERNARY_BCAST_SCALAR_IN_1) > 0) ? LIBXSMM_SELECT_BCAST_SCA : LIBXSMM_SELECT_BCAST_NONE));

  /* broadcasting the selector is not supported; operands must hold M elements per column */
  if ( ((l_flags & (LIBXSMM_MELTW_FLAG_TERNARY_BCAST_ROW_IN_2 | LIBXSMM_MELTW_FLAG_TERNARY_BCAST_COL_IN_2 | LIBXSMM_MELTW_FLAG_TERNARY_BCAST_SCALAR_IN_2)) > 0) ||
       ((l_flags & LIBXSMM_MELTW_FLAG_TERNARY_BITMASK_2BYTEMULT) == 0) ||
       (i_mateltwise_desc->ldi3 < l_m) || (i_mateltwise_desc->ldo < l_m) ||
       ((LIBXSMM_SELECT_BCAST_NONE == l_cfg.bcast[0]) && (l_ld[0] < l_m)) ||
       ((LIBXSMM_SELECT_BCAST_NONE == l_cfg.bcast[1]) && (l_ld[1] < l_m)) ) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_LDA );
    return;
  }

  l_cfg.gp_in[0] = LIBXSMM_X86_GP_REG_R8;
  l_cfg.gp_in[1] = LIBXSMM_X86_GP_REG_RAX;
  l_cfg.gp_mask  = LIBXSMM_X86_GP_REG_R12;
  l_cfg.gp_out   = LIBXSMM_X86_GP_REG_R9;
  i_gp_reg_mapping->gp_reg_in  = l_cfg.gp_in[0];
  i_gp_reg_mapping->gp_reg_in2 = l_cfg.gp_in[1];
  i_gp_reg_mapping->gp_reg_in3 = l_cfg.gp_mask;
  i_gp_reg_mapping->gp_reg_out = l_cfg.gp_out;
  i_gp_reg_mapping->gp_reg_n_loop = l_gp_n_loop;
  i_gp_reg_mapping->gp_reg_m_loop = l_gp_m_loop;

  /* vregs 0-3: in0/result, 4-7: in1 */
  l_cfg.vreg_tmp       = 8;
  l_cfg.vreg_c0        = 9;
  l_cfg.vreg_c1        = 10;
  l_cfg.vreg_tail_mask = 11;
  l_cfg.vreg_bcast[0]  = 12;
  l_cfg.vreg_bcast[1]  = 13;

  if (l_cfg.has_kmask > 0) {
    l_cfg.vmove_full = (1 == l_cfg.tsize) ? LIBXSMM_X86_INSTR_VMOVDQU8 : ((2 == l_cfg.tsize) ? LIBXSMM_X86_INSTR_VMOVDQU16 :
                       ((4 == l_cfg.tsize) ? LIBXSMM_X86_INSTR_VMOVUPS : LIBXSMM_X86_INSTR_VMOVUPD));
    l_cfg.vmove_tail = l_cfg.vmove_full;
  } else {
    l_cfg.vmove_full = LIBXSMM_X86_INSTR_VMOVUPS;
    l_cfg.vmove_tail = (1 == l_cfg.tsize) ? LIBXSMM_X86_INSTR_VMOVDQU8 : ((2 == l_cfg.tsize) ? LIBXSMM_X86_INSTR_VMOVDQU16 :
                       ((4 == l_cfg.tsize) ? LIBXSMM_X86_INSTR_VMOVUPS : LIBXSMM_X86_INSTR_VMOVUPD));
  }

  l_m_block = l_unroll * l_cfg.vlen;
  l_m_iters = l_m / l_m_block;
  l_m_rem   = l_m % l_m_block;
  l_cfg.tail_cnt = l_m_rem % l_cfg.vlen;

  /* load the pointers */
  libxsmm_x86_instruction_alu_mem( io_generated_code, LIBXSMM_X86_INSTR_MOVQ, i_gp_reg_mapping->gp_reg_param_struct, LIBXSMM_X86_GP_REG_UNDEF, 0, l_offset_ptr[0], l_cfg.gp_in[0], 0 );
  libxsmm_x86_instruction_alu_mem( io_generated_code, LIBXSMM_X86_INSTR_MOVQ, i_gp_reg_mapping->gp_reg_param_struct, LIBXSMM_X86_GP_REG_UNDEF, 0, l_offset_ptr[1], l_cfg.gp_in[1], 0 );
  libxsmm_x86_instruction_alu_mem( io_generated_code, LIBXSMM_X86_INSTR_MOVQ, i_gp_reg_mapping->gp_reg_param_struct, LIBXSMM_X86_GP_REG_UNDEF, 0, l_offset_ptr[2], l_cfg.gp_mask, 0 );
  libxsmm_x86_instruction_alu_mem( io_generated_code, LIBXSMM_X86_INSTR_MOVQ, i_gp_reg_mapping->gp_reg_param_struct, LIBXSMM_X86_GP_REG_UNDEF, 0, l_offset_ptr[3], l_cfg.gp_out, 0 );

  /* tail masks for loads/stores */
  if (l_cfg.tail_cnt > 0) {
    if (l_cfg.has_kmask > 0) {
      const libxsmm_datatype l_fake_dt = (1 == l_cfg.tsize) ? LIBXSMM_DATATYPE_I8 : ((2 == l_cfg.tsize) ? LIBXSMM_DATATYPE_I16 :
                                         ((4 == l_cfg.tsize) ? LIBXSMM_DATATYPE_I32 : LIBXSMM_DATATYPE_I64));
      libxsmm_generator_initialize_avx512_mask( io_generated_code, l_gp_tmp, 1, l_cfg.vlen - l_cfg.tail_cnt, l_fake_dt );
    } else if (l_cfg.tsize >= 4) {
      libxsmm_generator_initialize_avx_mask( io_generated_code, l_cfg.vreg_tail_mask, l_cfg.tail_cnt, (4 == l_cfg.tsize) ? LIBXSMM_DATATYPE_I32 : LIBXSMM_DATATYPE_I64 );
    }
  }

  /* AVX2 selector-bit constants */
  if (l_cfg.has_kmask == 0) {
    unsigned char l_c0[32], l_c1[32];
    unsigned int l_i;
    memset(l_c0, 0, sizeof(l_c0));
    memset(l_c1, 0, sizeof(l_c1));
    for (l_i = 0; l_i < 32; ++l_i) {
      if (1 == l_cfg.tsize) {
        l_c0[l_i] = (unsigned char)(1u << (l_i % 8));
        l_c1[l_i] = (unsigned char)(l_i / 8); /* VPSHUFB: lane l_i takes selector byte l_i/8 */
      } else if ((2 == l_cfg.tsize) && (0 == (l_i % 2))) {
        l_c0[l_i]     = (unsigned char)((1u << (l_i / 2)) & 0xff);
        l_c0[l_i + 1] = (unsigned char)((1u << (l_i / 2)) >> 8);
      } else if ((4 == l_cfg.tsize) && (0 == (l_i % 4))) {
        l_c0[l_i] = (unsigned char)(1u << (l_i / 4));
      } else if ((8 == l_cfg.tsize) && (0 == (l_i % 8))) {
        l_c0[l_i] = (unsigned char)(1u << (l_i / 8));
        l_c1[l_i] = (unsigned char)(16u << (l_i / 8));
      }
    }
    libxsmm_x86_instruction_full_vec_load_of_constants( io_generated_code, l_c0, "select_bits_c0", 'y', l_cfg.vreg_c0 );
    if ((1 == l_cfg.tsize) || (8 == l_cfg.tsize)) {
      libxsmm_x86_instruction_full_vec_load_of_constants( io_generated_code, l_c1, "select_bits_c1", 'y', l_cfg.vreg_c1 );
    }
  }

  /* scalar broadcasts are loop-invariant */
  for (l_op = 0; l_op < 2; ++l_op) {
    if (LIBXSMM_SELECT_BCAST_SCA == l_cfg.bcast[l_op]) {
      libxsmm_generator_select_bitmask_load_bcast( io_generated_code, &l_cfg, l_op );
    }
  }

  libxsmm_generator_mateltwise_header_n_loop( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, l_gp_n_loop );

  for (l_op = 0; l_op < 2; ++l_op) {
    if (LIBXSMM_SELECT_BCAST_ROW == l_cfg.bcast[l_op]) {
      libxsmm_generator_select_bitmask_load_bcast( io_generated_code, &l_cfg, l_op );
    }
  }

  if (l_m_iters > 1) {
    libxsmm_generator_mateltwise_header_m_loop( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, l_gp_m_loop );
  }
  if (l_m_iters > 0) {
    libxsmm_generator_select_bitmask_block( io_generated_code, &l_cfg, 0, l_unroll, 0 );
  }
  if (l_m_iters > 1) {
    libxsmm_generator_select_bitmask_adjust_m( io_generated_code, &l_cfg, LIBXSMM_X86_INSTR_ADDQ, l_m_block );
    libxsmm_generator_mateltwise_footer_m_loop( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, l_gp_m_loop, l_m_iters );
  }
  if (l_m_rem > 0) {
    libxsmm_generator_select_bitmask_block( io_generated_code, &l_cfg, (1 == l_m_iters) ? l_m_block : 0,
                                            LIBXSMM_UPDIV(l_m_rem, l_cfg.vlen), l_cfg.tail_cnt );
  }
  if (l_m_iters > 1) {
    libxsmm_generator_select_bitmask_adjust_m( io_generated_code, &l_cfg, LIBXSMM_X86_INSTR_SUBQ, l_m_iters * l_m_block );
  }

  /* next column */
  for (l_op = 0; l_op < 2; ++l_op) {
    if ((LIBXSMM_SELECT_BCAST_NONE == l_cfg.bcast[l_op]) || (LIBXSMM_SELECT_BCAST_ROW == l_cfg.bcast[l_op])) {
      libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, l_cfg.gp_in[l_op], (long long)l_ld[l_op] * l_cfg.tsize );
    }
  }
  libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, l_cfg.gp_out, (long long)i_mateltwise_desc->ldo * l_cfg.tsize );
  libxsmm_x86_instruction_alu_imm( io_generated_code, LIBXSMM_X86_INSTR_ADDQ, l_cfg.gp_mask, (long long)LIBXSMM_UPDIV(i_mateltwise_desc->ldi3, 16) * 2 );

  libxsmm_generator_mateltwise_footer_n_loop( io_generated_code, io_loop_label_tracker, i_micro_kernel_config, l_gp_n_loop, l_n );
}
