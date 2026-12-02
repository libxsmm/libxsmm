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
#include "generator_common_aarch64.h"
#include "generator_mateltwise_aarch64.h"
#include "generator_mateltwise_misc_aarch64.h"
#include "generator_aarch64_instructions.h"
#include "generator_common.h"


LIBXSMM_API_INTERN
void libxsmm_generator_mn_code_block_replicate_col_var_aarch64( libxsmm_generated_code*                        io_generated_code,
    libxsmm_loop_label_tracker*                    io_loop_label_tracker,
    libxsmm_mateltwise_gp_reg_mapping*             i_gp_reg_mapping,
    libxsmm_mateltwise_kernel_config*              i_micro_kernel_config,
    const libxsmm_meltw_descriptor*                i_mateltwise_desc,
    unsigned int                                   vlen,
    unsigned int                                   m_trips_loop,
    unsigned int                                   m_unroll_factor,
    unsigned int                                   peeled_m_trips,
    unsigned int                                   i_use_masking,
    unsigned int                                   mask_inout ) {
  unsigned int im;
  int extra_bytes_ldo = 0;
  unsigned char pred_reg_mask_use = 0;
  unsigned int l_masked_elements = 0;
  unsigned int l_is_inp_bf16 = (LIBXSMM_DATATYPE_BF16 == libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0)) ? 1 : 0;
  unsigned int l_is_out_bf16 = (LIBXSMM_DATATYPE_BF16 == libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT)) ? 1 : 0;
  unsigned char pred_reg_all = 0;
  unsigned char pred_reg_mask_f32 = 1;
  unsigned char pred_reg_all_bf16 = 2;
  unsigned char pred_reg_mask_bf16= 3;
  unsigned int upconvert_input_bf16f32 = 0;
  unsigned int downconvert_input_f32bf16 = 0;
  unsigned int mask_count2 = 0;
  unsigned char is_sve = (io_generated_code->arch >= LIBXSMM_AARCH64_SVE128) && (io_generated_code->arch <= LIBXSMM_AARCH64_ALLFEAT);

  if ((LIBXSMM_DATATYPE_BF16 == libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0)) && (LIBXSMM_DATATYPE_F32 == libxsmm_meltw_getenum_precision( i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT ))) {
    upconvert_input_bf16f32 = 1;
  }

  if ((LIBXSMM_DATATYPE_BF16 == libxsmm_meltw_getenum_precision( i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT )) && (LIBXSMM_DATATYPE_F32 == libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0))) {
    downconvert_input_f32bf16 = 1;
  }

  if (m_trips_loop > 1) {
    libxsmm_generator_loop_header_aarch64(io_generated_code, io_loop_label_tracker, i_gp_reg_mapping->gp_reg_m_loop, m_trips_loop);
  }

  for (im = 0; im < m_unroll_factor; im++) {
    unsigned int use_masking = ((im == m_unroll_factor - 1) && (i_use_masking == 1)) ? 1 : 0;
    mask_count2 = (use_masking > 0) ? mask_inout : 0;
    l_masked_elements = (l_is_inp_bf16 == 0) ? mask_count2 : (mask_count2 > 0) ? mask_count2 : vlen;
    pred_reg_mask_use = (l_is_inp_bf16 == 0) ? ((mask_count2 > 0) ? pred_reg_mask_f32 : pred_reg_all) : ((mask_count2 > 0) ? pred_reg_mask_bf16 : pred_reg_all_bf16);

    libxsmm_generator_vloadstore_masked_vreg_aarch64( io_generated_code, i_gp_reg_mapping->gp_reg_in,
        i_gp_reg_mapping->gp_reg_scratch_0, im, i_micro_kernel_config->datatype_size_in,
        l_masked_elements, 1, 0, pred_reg_mask_use, is_sve);
    if (upconvert_input_bf16f32 > 0) {
      libxsmm_generator_vcvt_bf16f32_aarch64( io_generated_code, im, im, 0);
    }
    if (downconvert_input_f32bf16 > 0) {
      /* v30/v31 are kept free by the caller (ASIMD scratch, unused by SVE) */
      libxsmm_generator_vcvt_f32bf16_aarch64( io_generated_code, im, im, 30, 31, 0);
    }
  }

  libxsmm_generator_loop_header_gp_reg_bound_aarch64( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping->gp_reg_n_loop, i_gp_reg_mapping->gp_reg_n );

  for (im = 0; im < m_unroll_factor; im++) {
    unsigned int use_masking = ((im == m_unroll_factor - 1) && (i_use_masking == 1)) ? 1 : 0;

    mask_count2 = (use_masking > 0) ? mask_inout : 0;
    l_masked_elements = (l_is_out_bf16 == 0) ? mask_count2 : (mask_count2 > 0) ? mask_count2 : vlen;
    pred_reg_mask_use = (l_is_out_bf16 == 0) ? ((mask_count2 > 0) ? pred_reg_mask_f32 : pred_reg_all) : ((mask_count2 > 0) ? pred_reg_mask_bf16 : pred_reg_all_bf16);

    libxsmm_generator_vloadstore_masked_vreg_aarch64( io_generated_code, i_gp_reg_mapping->gp_reg_out,
        i_gp_reg_mapping->gp_reg_scratch_0, im, i_micro_kernel_config->datatype_size_out,
        l_masked_elements, 1, 1, pred_reg_mask_use, is_sve);
  }

  extra_bytes_ldo = i_mateltwise_desc->ldo * i_micro_kernel_config->datatype_size_out - (vlen * i_micro_kernel_config->datatype_size_out * m_unroll_factor - i_use_masking * (vlen-mask_inout) * i_micro_kernel_config->datatype_size_out);
  if (extra_bytes_ldo > 0) {
    libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_META_ADD, i_gp_reg_mapping->gp_reg_out, i_gp_reg_mapping->gp_reg_scratch_0, i_gp_reg_mapping->gp_reg_out, extra_bytes_ldo );
  }

  libxsmm_generator_loop_footer_aarch64(io_generated_code, io_loop_label_tracker, i_gp_reg_mapping->gp_reg_n_loop, 1);

  libxsmm_aarch64_instruction_alu_set_imm64( io_generated_code, i_gp_reg_mapping->gp_reg_scratch_0, (long long)i_mateltwise_desc->ldo * i_micro_kernel_config->datatype_size_out );
  libxsmm_aarch64_instruction_alu_compute_shifted_reg( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_MUL, i_gp_reg_mapping->gp_reg_n, i_gp_reg_mapping->gp_reg_scratch_0, i_gp_reg_mapping->gp_reg_scratch_0, 0, LIBXSMM_AARCH64_SHIFTMODE_LSL );
  libxsmm_aarch64_instruction_alu_compute_shifted_reg( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_SUB_SR, i_gp_reg_mapping->gp_reg_out, i_gp_reg_mapping->gp_reg_scratch_0, i_gp_reg_mapping->gp_reg_out, 0, LIBXSMM_AARCH64_SHIFTMODE_LSL );

  if ((m_trips_loop > 1) || ((m_trips_loop == 1) && (peeled_m_trips > 0))) {
    libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_META_ADD, i_gp_reg_mapping->gp_reg_out, i_gp_reg_mapping->gp_reg_scratch_0, i_gp_reg_mapping->gp_reg_out, (long long)m_unroll_factor * i_micro_kernel_config->datatype_size_out * vlen );
    if (m_trips_loop > 1) {
      libxsmm_generator_loop_footer_aarch64(io_generated_code, io_loop_label_tracker, i_gp_reg_mapping->gp_reg_m_loop, 1);
    }
  }
}

LIBXSMM_API_INTERN
void libxsmm_generator_replicate_col_var_aarch64_microkernel( libxsmm_generated_code*                        io_generated_code,
    libxsmm_loop_label_tracker*                    io_loop_label_tracker,
    libxsmm_mateltwise_gp_reg_mapping*             i_gp_reg_mapping,
    libxsmm_mateltwise_kernel_config*              i_micro_kernel_config,
    const libxsmm_meltw_descriptor*                i_mateltwise_desc ) {

  unsigned int m, use_m_masking, m_trips, m_unroll_factor, m_trips_loop, peeled_m_trips, max_m_unrolling;
  unsigned int END_LABEL = 1;
  unsigned int mask_inout = 1;
  unsigned int vlen = libxsmm_cpuid_vlen32(i_micro_kernel_config->instruction_set);
  unsigned char is_sve = (io_generated_code->arch >= LIBXSMM_AARCH64_SVE128) && (io_generated_code->arch <= LIBXSMM_AARCH64_ALLFEAT);
  unsigned char is_sme = (io_generated_code->arch >= LIBXSMM_AARCH64_APPL_M4 ) && (io_generated_code->arch <= LIBXSMM_AARCH64_ALLFEAT);
  unsigned char pred_reg_all = 0;
  unsigned char pred_reg_mask_f32 = 1;
  unsigned char pred_reg_all_bf16 = 2;
  unsigned char pred_reg_mask_bf16= 3;
  unsigned int l_is_inp_bf16 = (LIBXSMM_DATATYPE_BF16 == libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0)) ? 1 : 0;
  unsigned int l_is_out_bf16 = (LIBXSMM_DATATYPE_BF16 == libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT)) ? 1 : 0;
  int l_offset_ptr_a = (int)sizeof(libxsmm_matrix_op_arg);
  int l_offset_ptr_b = (int)(sizeof(libxsmm_matrix_op_arg) + sizeof(libxsmm_matrix_arg));
  libxsmm_jump_label_tracker l_jump_label_tracker;
  libxsmm_reset_jump_label_tracker(&l_jump_label_tracker);

  /* Configure the register mapping for this eltwise kernel */
  i_gp_reg_mapping->gp_reg_in     = LIBXSMM_AARCH64_GP_REG_X9;
  i_gp_reg_mapping->gp_reg_out    = LIBXSMM_AARCH64_GP_REG_X10;
  i_gp_reg_mapping->gp_reg_n_loop = LIBXSMM_AARCH64_GP_REG_X11;
  i_gp_reg_mapping->gp_reg_m_loop = LIBXSMM_AARCH64_GP_REG_X12;
  i_gp_reg_mapping->gp_reg_n      = LIBXSMM_AARCH64_GP_REG_X13;
  i_gp_reg_mapping->gp_reg_scratch_0  = LIBXSMM_AARCH64_GP_REG_X14;

  /* load the input pointer and output pointer and the variable N */
  libxsmm_aarch64_instruction_alu_move( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF, i_gp_reg_mapping->gp_reg_param_struct, LIBXSMM_AARCH64_GP_REG_UNDEF, 0, i_gp_reg_mapping->gp_reg_n );
  libxsmm_aarch64_instruction_alu_move( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF, i_gp_reg_mapping->gp_reg_n, LIBXSMM_AARCH64_GP_REG_UNDEF, 0, i_gp_reg_mapping->gp_reg_n );
  libxsmm_aarch64_instruction_cond_jump_to_label( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_CBZ, i_gp_reg_mapping->gp_reg_n, END_LABEL, &l_jump_label_tracker);

  libxsmm_aarch64_instruction_alu_move( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF, i_gp_reg_mapping->gp_reg_param_struct, LIBXSMM_AARCH64_GP_REG_UNDEF, l_offset_ptr_a, i_gp_reg_mapping->gp_reg_in );
  libxsmm_aarch64_instruction_alu_move( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF, i_gp_reg_mapping->gp_reg_param_struct, LIBXSMM_AARCH64_GP_REG_UNDEF, l_offset_ptr_b, i_gp_reg_mapping->gp_reg_out );

  /* ASIMD F32->BF16 needs two scratch vregs (v30/v31) */
  max_m_unrolling = ((is_sve == 0) && (l_is_out_bf16 > 0) && (l_is_inp_bf16 == 0)) ? 30 : 32;

  m                 = i_mateltwise_desc->m;
  use_m_masking     = (m % vlen == 0) ? 0 : 1;
  m_trips           = (m + vlen - 1) / vlen;
  m_unroll_factor   = m_trips;
  m_trips_loop      = 1;
  peeled_m_trips    = 0;

  if( is_sme ){
    libxsmm_aarch64_instruction_sm( io_generated_code,
                                    LIBXSMM_AARCH64_INSTR_SME_SMSTART);
  }

  /* set pred reg 0 to true for sve */
  if ( is_sve ) {
    libxsmm_generator_set_p_register_aarch64_sve( io_generated_code, pred_reg_all, -1, i_gp_reg_mapping->gp_reg_scratch_0 );
  }

  if (use_m_masking > 0) {
    mask_inout = m % vlen;
    if ((is_sve > 0) && (l_is_inp_bf16 > 0 || l_is_out_bf16 > 0)) {
      libxsmm_generator_set_p_register_aarch64_sve(io_generated_code, pred_reg_mask_bf16, 2 * mask_inout, i_gp_reg_mapping->gp_reg_scratch_0);
    }
    if ((is_sve > 0) && (l_is_inp_bf16 == 0 || l_is_out_bf16 == 0)) {
      libxsmm_generator_set_p_register_aarch64_sve(io_generated_code, pred_reg_mask_f32, 4 * mask_inout, i_gp_reg_mapping->gp_reg_scratch_0);
    }
  }

  if ((is_sve > 0) && (l_is_inp_bf16 > 0 || l_is_out_bf16 > 0)) {
    libxsmm_generator_set_p_register_aarch64_sve( io_generated_code, pred_reg_all_bf16, i_micro_kernel_config->datatype_size_in * vlen, i_gp_reg_mapping->gp_reg_scratch_0 );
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
    libxsmm_generator_mn_code_block_replicate_col_var_aarch64( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config, i_mateltwise_desc,
        vlen, m_trips_loop, m_unroll_factor, peeled_m_trips, 0, mask_inout );
  }
  if (peeled_m_trips > 0) {
    libxsmm_generator_mn_code_block_replicate_col_var_aarch64( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping, i_micro_kernel_config, i_mateltwise_desc,
        vlen, 0, peeled_m_trips, peeled_m_trips, use_m_masking, mask_inout );
  }
  if( is_sme ){
    libxsmm_aarch64_instruction_sm( io_generated_code,
                                    LIBXSMM_AARCH64_INSTR_SME_SMSTOP);
  }

  libxsmm_aarch64_instruction_register_jump_label( io_generated_code, END_LABEL, &l_jump_label_tracker );
}

#define LIBXSMM_SELECT_BCAST_NONE 0
#define LIBXSMM_SELECT_BCAST_ROW  1
#define LIBXSMM_SELECT_BCAST_COL  2
#define LIBXSMM_SELECT_BCAST_SCA  3

typedef struct libxsmm_select_bitmask_aarch64_cfg {
  unsigned int tsize;
  unsigned int vlen;
  unsigned int bcast[2];
  unsigned int gp_in[2];
  unsigned int gp_mask;
  unsigned int gp_out;
  unsigned int gp_addr;
  unsigned int gp_tmp;
  unsigned int vreg_const[4];
  unsigned int vreg_shuf;
  unsigned int vreg_bounce;
  unsigned int vreg_bcast[2];
  libxsmm_aarch64_asimd_tupletype tuple;
} libxsmm_select_bitmask_aarch64_cfg;

LIBXSMM_API_INLINE
void libxsmm_generator_select_bitmask_aarch64_set_const( libxsmm_generated_code* io_generated_code,
                                                         unsigned int            i_gp_tmp,
                                                         unsigned int            i_vreg,
                                                         unsigned long long      i_lo,
                                                         unsigned long long      i_hi ) {
  libxsmm_aarch64_instruction_alu_set_imm64( io_generated_code, i_gp_tmp, i_lo );
  libxsmm_aarch64_instruction_asimd_gpr_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_MOV_G_V, i_gp_tmp, i_vreg, 0, LIBXSMM_AARCH64_ASIMD_WIDTH_D );
  libxsmm_aarch64_instruction_alu_set_imm64( io_generated_code, i_gp_tmp, i_hi );
  libxsmm_aarch64_instruction_asimd_gpr_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_MOV_G_V, i_gp_tmp, i_vreg, 1, LIBXSMM_AARCH64_ASIMD_WIDTH_D );
}

/* partial vector load/store of i_nbytes (< 16) through a 16-byte stack slot at [sp] */
LIBXSMM_API_INLINE
void libxsmm_generator_select_bitmask_aarch64_partial_move( libxsmm_generated_code*                   io_generated_code,
                                                            const libxsmm_select_bitmask_aarch64_cfg* i_cfg,
                                                            unsigned int                              i_gp_base,
                                                            int                                       i_disp,
                                                            unsigned int                              i_vreg,
                                                            unsigned int                              i_nbytes,
                                                            unsigned int                              i_is_store ) {
  const unsigned int l_chunk[4] = { 8, 4, 2, 1 };
  const libxsmm_aarch64_asimd_width l_width[4] = { LIBXSMM_AARCH64_ASIMD_WIDTH_D, LIBXSMM_AARCH64_ASIMD_WIDTH_S, LIBXSMM_AARCH64_ASIMD_WIDTH_H, LIBXSMM_AARCH64_ASIMD_WIDTH_B };
  unsigned int l_c, l_off = 0;
  if (i_is_store > 0) {
    libxsmm_aarch64_instruction_asimd_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_STR_I_OFF, LIBXSMM_AARCH64_GP_REG_XSP, LIBXSMM_AARCH64_GP_REG_UNDEF, 0, i_vreg, LIBXSMM_AARCH64_ASIMD_WIDTH_Q );
  }
  for (l_c = 0; l_c < 4; ++l_c) {
    if (i_nbytes - l_off >= l_chunk[l_c]) {
      const unsigned int l_src = (i_is_store > 0) ? LIBXSMM_AARCH64_GP_REG_XSP : i_gp_base;
      const unsigned int l_dst = (i_is_store > 0) ? i_gp_base : LIBXSMM_AARCH64_GP_REG_XSP;
      const int l_src_off = (i_is_store > 0) ? (int)l_off : i_disp + (int)l_off;
      const int l_dst_off = (i_is_store > 0) ? i_disp + (int)l_off : (int)l_off;
      libxsmm_aarch64_instruction_asimd_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LDR_I_OFF, l_src, LIBXSMM_AARCH64_GP_REG_UNDEF, l_src_off, i_cfg->vreg_bounce, l_width[l_c] );
      libxsmm_aarch64_instruction_asimd_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_STR_I_OFF, l_dst, LIBXSMM_AARCH64_GP_REG_UNDEF, l_dst_off, i_cfg->vreg_bounce, l_width[l_c] );
      l_off += l_chunk[l_c];
    }
  }
  if (i_is_store == 0) {
    libxsmm_aarch64_instruction_asimd_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LDR_I_OFF, LIBXSMM_AARCH64_GP_REG_XSP, LIBXSMM_AARCH64_GP_REG_UNDEF, 0, i_vreg, LIBXSMM_AARCH64_ASIMD_WIDTH_Q );
  }
}

LIBXSMM_API_INLINE
void libxsmm_generator_select_bitmask_aarch64_vec_move( libxsmm_generated_code*                   io_generated_code,
                                                        const libxsmm_select_bitmask_aarch64_cfg* i_cfg,
                                                        unsigned int                              i_gp_base,
                                                        int                                       i_disp,
                                                        unsigned int                              i_vreg,
                                                        unsigned int                              i_cnt,
                                                        unsigned int                              i_is_store ) {
  if (i_cnt == i_cfg->vlen) {
    libxsmm_aarch64_instruction_asimd_move( io_generated_code, (i_is_store > 0) ? LIBXSMM_AARCH64_INSTR_ASIMD_STR_I_OFF : LIBXSMM_AARCH64_INSTR_ASIMD_LDR_I_OFF,
                                            i_gp_base, LIBXSMM_AARCH64_GP_REG_UNDEF, i_disp, i_vreg, LIBXSMM_AARCH64_ASIMD_WIDTH_Q );
  } else {
    libxsmm_generator_select_bitmask_aarch64_partial_move( io_generated_code, i_cfg, i_gp_base, i_disp, i_vreg, i_cnt * i_cfg->tsize, i_is_store );
  }
}

/* expand the selector bits of elements [i_elem, i_elem+vlen) into a full-lane mask and blend */
LIBXSMM_API_INLINE
void libxsmm_generator_select_bitmask_aarch64_blend( libxsmm_generated_code*                   io_generated_code,
                                                     const libxsmm_select_bitmask_aarch64_cfg* i_cfg,
                                                     unsigned int                              i_elem,
                                                     unsigned int                              i_reg_in0,
                                                     unsigned int                              i_reg_in1,
                                                     unsigned int                              i_reg_dst ) {
  const unsigned int l_byte = i_elem / 8;
  unsigned int l_addr = i_cfg->gp_mask;
  unsigned int l_bits = i_cfg->vreg_const[0];
  if (l_byte > 0) {
    l_addr = i_cfg->gp_addr;
    libxsmm_aarch64_instruction_alu_compute_imm12( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_I, i_cfg->gp_mask, l_addr, l_byte, 0 );
  }
  if (4 == i_cfg->tsize) {
    l_bits = i_cfg->vreg_const[(i_elem % 8) / 4];
  } else if (8 == i_cfg->tsize) {
    l_bits = i_cfg->vreg_const[(i_elem % 8) / 2];
  }
  libxsmm_aarch64_instruction_asimd_struct_r_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LD1R, l_addr, LIBXSMM_AARCH64_GP_REG_UNDEF, i_reg_dst,
                                                   (1 == i_cfg->tsize) ? LIBXSMM_AARCH64_ASIMD_TUPLETYPE_8H : LIBXSMM_AARCH64_ASIMD_TUPLETYPE_16B );
  if (1 == i_cfg->tsize) {
    /* lane k takes selector byte k/8 */
    libxsmm_aarch64_instruction_asimd_compute( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_TBL_1, i_reg_dst, i_cfg->vreg_shuf, 0, i_reg_dst, LIBXSMM_AARCH64_ASIMD_TUPLETYPE_16B );
  }
  libxsmm_aarch64_instruction_asimd_compute( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_AND_V, i_reg_dst, l_bits, 0, i_reg_dst, LIBXSMM_AARCH64_ASIMD_TUPLETYPE_16B );
  libxsmm_aarch64_instruction_asimd_compute( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_CMEQ_R_V, i_reg_dst, l_bits, 0, i_reg_dst, i_cfg->tuple );
  libxsmm_aarch64_instruction_asimd_compute( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_BSL_V, i_reg_in1, i_reg_in0, 0, i_reg_dst, LIBXSMM_AARCH64_ASIMD_TUPLETYPE_16B );
}

LIBXSMM_API_INLINE
void libxsmm_generator_select_bitmask_aarch64_block( libxsmm_generated_code*                   io_generated_code,
                                                     const libxsmm_select_bitmask_aarch64_cfg* i_cfg,
                                                     unsigned int                              i_elem_off,
                                                     unsigned int                              i_nvec,
                                                     unsigned int                              i_last_cnt ) {
  unsigned int l_j, l_op;
  for (l_j = 0; l_j < i_nvec; ++l_j) {
    const unsigned int l_cnt = ((l_j == i_nvec - 1) && (i_last_cnt > 0)) ? i_last_cnt : i_cfg->vlen;
    const unsigned int l_elem = i_elem_off + l_j * i_cfg->vlen;
    const int l_disp = (int)(l_elem * i_cfg->tsize);
    unsigned int l_reg_in[2];
    for (l_op = 0; l_op < 2; ++l_op) {
      if ((LIBXSMM_SELECT_BCAST_ROW == i_cfg->bcast[l_op]) || (LIBXSMM_SELECT_BCAST_SCA == i_cfg->bcast[l_op])) {
        l_reg_in[l_op] = i_cfg->vreg_bcast[l_op];
      } else {
        l_reg_in[l_op] = l_j + 4 * l_op;
        libxsmm_generator_select_bitmask_aarch64_vec_move( io_generated_code, i_cfg, i_cfg->gp_in[l_op], l_disp, l_reg_in[l_op], l_cnt, 0 );
      }
    }
    libxsmm_generator_select_bitmask_aarch64_blend( io_generated_code, i_cfg, l_elem, l_reg_in[0], l_reg_in[1], 8 + l_j );
    libxsmm_generator_select_bitmask_aarch64_vec_move( io_generated_code, i_cfg, i_cfg->gp_out, l_disp, 8 + l_j, l_cnt, 1 );
  }
}

LIBXSMM_API_INLINE
void libxsmm_generator_select_bitmask_aarch64_adjust_m( libxsmm_generated_code*                   io_generated_code,
                                                        const libxsmm_select_bitmask_aarch64_cfg* i_cfg,
                                                        unsigned int                              i_alu_instr,
                                                        unsigned int                              i_elems ) {
  unsigned int l_op;
  for (l_op = 0; l_op < 2; ++l_op) {
    if ((LIBXSMM_SELECT_BCAST_NONE == i_cfg->bcast[l_op]) || (LIBXSMM_SELECT_BCAST_COL == i_cfg->bcast[l_op])) {
      libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code, i_alu_instr, i_cfg->gp_in[l_op], i_cfg->gp_tmp, i_cfg->gp_in[l_op], (unsigned long long)i_elems * i_cfg->tsize );
    }
  }
  libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code, i_alu_instr, i_cfg->gp_out, i_cfg->gp_tmp, i_cfg->gp_out, (unsigned long long)i_elems * i_cfg->tsize );
  libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code, i_alu_instr, i_cfg->gp_mask, i_cfg->gp_tmp, i_cfg->gp_mask, (unsigned long long)i_elems / 8 );
}

LIBXSMM_API_INTERN
void libxsmm_generator_select_bitmask_aarch64_microkernel( libxsmm_generated_code*                        io_generated_code,
    libxsmm_loop_label_tracker*                    io_loop_label_tracker,
    libxsmm_mateltwise_gp_reg_mapping*             i_gp_reg_mapping,
    libxsmm_mateltwise_kernel_config*              i_micro_kernel_config,
    const libxsmm_meltw_descriptor*                i_mateltwise_desc ) {
  const libxsmm_bitfield l_flags = i_mateltwise_desc->flags;
  const unsigned int l_m = i_mateltwise_desc->m;
  const unsigned int l_ld[2] = { i_mateltwise_desc->ldi, i_mateltwise_desc->ldi2 };
  /* 4 vectors per M-iteration keep the selector pointer byte-aligned, also for 2 lanes per vector */
  const unsigned int l_unroll = 4;
  const unsigned int l_gp_n_loop = LIBXSMM_AARCH64_GP_REG_X5;
  const unsigned int l_gp_m_loop = LIBXSMM_AARCH64_GP_REG_X6;
  const int l_offset_ptr[4] = { (int)sizeof(libxsmm_matrix_op_arg), (int)(sizeof(libxsmm_matrix_op_arg) + sizeof(libxsmm_matrix_arg)),
                                (int)(sizeof(libxsmm_matrix_op_arg) + 2*sizeof(libxsmm_matrix_arg)), (int)(sizeof(libxsmm_matrix_op_arg) + 3*sizeof(libxsmm_matrix_arg)) };
  libxsmm_select_bitmask_aarch64_cfg l_cfg;
  unsigned int l_m_block, l_m_iters, l_m_rem, l_op;
  LIBXSMM_UNUSED(i_micro_kernel_config);

  memset(&l_cfg, 0, sizeof(l_cfg));
  l_cfg.tsize = LIBXSMM_TYPESIZE(libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0));
  if ((1 != l_cfg.tsize) && (2 != l_cfg.tsize) && (4 != l_cfg.tsize) && (8 != l_cfg.tsize)) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_UNSUP_DATATYPE );
    return;
  }
  l_cfg.vlen = 16 / l_cfg.tsize;
  l_cfg.tuple = (1 == l_cfg.tsize) ? LIBXSMM_AARCH64_ASIMD_TUPLETYPE_16B : ((2 == l_cfg.tsize) ? LIBXSMM_AARCH64_ASIMD_TUPLETYPE_8H :
                ((4 == l_cfg.tsize) ? LIBXSMM_AARCH64_ASIMD_TUPLETYPE_4S : LIBXSMM_AARCH64_ASIMD_TUPLETYPE_2D));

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

  l_cfg.gp_in[0] = LIBXSMM_AARCH64_GP_REG_X1;
  l_cfg.gp_in[1] = LIBXSMM_AARCH64_GP_REG_X2;
  l_cfg.gp_mask  = LIBXSMM_AARCH64_GP_REG_X3;
  l_cfg.gp_out   = LIBXSMM_AARCH64_GP_REG_X4;
  l_cfg.gp_addr  = LIBXSMM_AARCH64_GP_REG_X7;
  l_cfg.gp_tmp   = LIBXSMM_AARCH64_GP_REG_X8;
  i_gp_reg_mapping->gp_reg_in  = l_cfg.gp_in[0];
  i_gp_reg_mapping->gp_reg_in2 = l_cfg.gp_in[1];
  i_gp_reg_mapping->gp_reg_in3 = l_cfg.gp_mask;
  i_gp_reg_mapping->gp_reg_out = l_cfg.gp_out;
  i_gp_reg_mapping->gp_reg_n_loop = l_gp_n_loop;
  i_gp_reg_mapping->gp_reg_m_loop = l_gp_m_loop;

  /* vregs 0-3: in0, 4-7: in1, 8-11: mask/result */
  l_cfg.vreg_const[0] = 16;
  l_cfg.vreg_const[1] = 17;
  l_cfg.vreg_const[2] = 18;
  l_cfg.vreg_const[3] = 19;
  l_cfg.vreg_shuf     = 20;
  l_cfg.vreg_bounce   = 21;
  l_cfg.vreg_bcast[0] = 22;
  l_cfg.vreg_bcast[1] = 23;

  l_m_block = l_unroll * l_cfg.vlen;
  l_m_iters = l_m / l_m_block;
  l_m_rem   = l_m % l_m_block;

  libxsmm_aarch64_instruction_alu_move( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF, i_gp_reg_mapping->gp_reg_param_struct, LIBXSMM_AARCH64_GP_REG_UNDEF, l_offset_ptr[0], l_cfg.gp_in[0] );
  libxsmm_aarch64_instruction_alu_move( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF, i_gp_reg_mapping->gp_reg_param_struct, LIBXSMM_AARCH64_GP_REG_UNDEF, l_offset_ptr[1], l_cfg.gp_in[1] );
  libxsmm_aarch64_instruction_alu_move( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF, i_gp_reg_mapping->gp_reg_param_struct, LIBXSMM_AARCH64_GP_REG_UNDEF, l_offset_ptr[2], l_cfg.gp_mask );
  libxsmm_aarch64_instruction_alu_move( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF, i_gp_reg_mapping->gp_reg_param_struct, LIBXSMM_AARCH64_GP_REG_UNDEF, l_offset_ptr[3], l_cfg.gp_out );

  /* selector-bit constants (and the byte shuffle for 8-bit lanes) */
  if (1 == l_cfg.tsize) {
    libxsmm_generator_select_bitmask_aarch64_set_const( io_generated_code, l_cfg.gp_tmp, l_cfg.vreg_const[0], 0x8040201008040201ULL, 0x8040201008040201ULL );
    libxsmm_generator_select_bitmask_aarch64_set_const( io_generated_code, l_cfg.gp_tmp, l_cfg.vreg_shuf, 0x0ULL, 0x0101010101010101ULL );
  } else if (2 == l_cfg.tsize) {
    libxsmm_generator_select_bitmask_aarch64_set_const( io_generated_code, l_cfg.gp_tmp, l_cfg.vreg_const[0], 0x0008000400020001ULL, 0x0080004000200010ULL );
  } else if (4 == l_cfg.tsize) {
    libxsmm_generator_select_bitmask_aarch64_set_const( io_generated_code, l_cfg.gp_tmp, l_cfg.vreg_const[0], 0x0000000200000001ULL, 0x0000000800000004ULL );
    libxsmm_generator_select_bitmask_aarch64_set_const( io_generated_code, l_cfg.gp_tmp, l_cfg.vreg_const[1], 0x0000002000000010ULL, 0x0000008000000040ULL );
  } else {
    unsigned int l_k;
    for (l_k = 0; l_k < 4; ++l_k) {
      libxsmm_generator_select_bitmask_aarch64_set_const( io_generated_code, l_cfg.gp_tmp, l_cfg.vreg_const[l_k], 1ULL << (2 * l_k), 2ULL << (2 * l_k) );
    }
  }

  /* scalar broadcasts are loop-invariant */
  for (l_op = 0; l_op < 2; ++l_op) {
    if (LIBXSMM_SELECT_BCAST_SCA == l_cfg.bcast[l_op]) {
      libxsmm_aarch64_instruction_asimd_struct_r_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LD1R, l_cfg.gp_in[l_op], LIBXSMM_AARCH64_GP_REG_UNDEF, l_cfg.vreg_bcast[l_op], l_cfg.tuple );
    }
  }

  /* 16-byte bounce slot for partial vectors */
  if ((l_m_rem % l_cfg.vlen) > 0) {
    libxsmm_aarch64_instruction_alu_compute_imm12( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_SUB_I, LIBXSMM_AARCH64_GP_REG_XSP, LIBXSMM_AARCH64_GP_REG_XSP, 16, 0 );
  }

  libxsmm_generator_loop_header_aarch64( io_generated_code, io_loop_label_tracker, l_gp_n_loop, i_mateltwise_desc->n );

  for (l_op = 0; l_op < 2; ++l_op) {
    if (LIBXSMM_SELECT_BCAST_ROW == l_cfg.bcast[l_op]) {
      libxsmm_aarch64_instruction_asimd_struct_r_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LD1R, l_cfg.gp_in[l_op], LIBXSMM_AARCH64_GP_REG_UNDEF, l_cfg.vreg_bcast[l_op], l_cfg.tuple );
    }
  }

  if (l_m_iters > 1) {
    libxsmm_generator_loop_header_aarch64( io_generated_code, io_loop_label_tracker, l_gp_m_loop, l_m_iters );
  }
  if (l_m_iters > 0) {
    libxsmm_generator_select_bitmask_aarch64_block( io_generated_code, &l_cfg, 0, l_unroll, 0 );
  }
  if (l_m_iters > 1) {
    libxsmm_generator_select_bitmask_aarch64_adjust_m( io_generated_code, &l_cfg, LIBXSMM_AARCH64_INSTR_GP_META_ADD, l_m_block );
    libxsmm_generator_loop_footer_aarch64( io_generated_code, io_loop_label_tracker, l_gp_m_loop, 1 );
  }
  if (l_m_rem > 0) {
    libxsmm_generator_select_bitmask_aarch64_block( io_generated_code, &l_cfg, (1 == l_m_iters) ? l_m_block : 0,
                                                    LIBXSMM_UPDIV(l_m_rem, l_cfg.vlen), l_m_rem % l_cfg.vlen );
  }
  if (l_m_iters > 1) {
    libxsmm_generator_select_bitmask_aarch64_adjust_m( io_generated_code, &l_cfg, LIBXSMM_AARCH64_INSTR_GP_META_SUB, l_m_iters * l_m_block );
  }

  /* next column */
  for (l_op = 0; l_op < 2; ++l_op) {
    if ((LIBXSMM_SELECT_BCAST_NONE == l_cfg.bcast[l_op]) || (LIBXSMM_SELECT_BCAST_ROW == l_cfg.bcast[l_op])) {
      libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_META_ADD, l_cfg.gp_in[l_op], l_cfg.gp_tmp, l_cfg.gp_in[l_op], (unsigned long long)l_ld[l_op] * l_cfg.tsize );
    }
  }
  libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_META_ADD, l_cfg.gp_out, l_cfg.gp_tmp, l_cfg.gp_out, (unsigned long long)i_mateltwise_desc->ldo * l_cfg.tsize );
  libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_META_ADD, l_cfg.gp_mask, l_cfg.gp_tmp, l_cfg.gp_mask, (unsigned long long)LIBXSMM_UPDIV(i_mateltwise_desc->ldi3, 16) * 2 );

  libxsmm_generator_loop_footer_aarch64( io_generated_code, io_loop_label_tracker, l_gp_n_loop, 1 );

  if ((l_m_rem % l_cfg.vlen) > 0) {
    libxsmm_aarch64_instruction_alu_compute_imm12( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_I, LIBXSMM_AARCH64_GP_REG_XSP, LIBXSMM_AARCH64_GP_REG_XSP, 16, 0 );
  }
}
