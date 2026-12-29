/******************************************************************************
* Copyright (c) Friedrich Schiller University Jena - All rights reserved.     *
*               Intel Corporation - All rights reserved                       *
* This file is part of the LIBXSMM library.                                   *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/libxsmm/libxsmm/                    *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
/* Alexander Breuer (Univ. Jena), Alexander Heinecke (Intel Corp.)
******************************************************************************/
#include "generator_aarch64_instructions.h"
#include "generator_common_aarch64.h"
#include "generator_gemm_common_aarch64.h"
#include "generator_gemm_aarch64.h"
#include "generator_gemm_aarch64_regblock.h"
#include "generator_mateltwise_aarch64.h"
#include "generator_mateltwise_transform_common.h"
#include "generator_common.h"

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_aarch64_microkernel_neon_b_transpose( libxsmm_generated_code*            io_generated_code,
                                                                  const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                  const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                  const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                  const unsigned int                 i_m_blocking,
                                                                  const unsigned int                 i_n_blocking,
                                                                  const unsigned int                 i_k_index){

  unsigned int l_n = 0;
  unsigned int l_m = 0;

  /* start register of accumulator */
  unsigned int l_vec_reg_acc_start = 0;
  /* VLEN per l_m interations */
  unsigned int l_m_blocks[3] = { 0 };  /* 0: 128bit, 1: 64bit, 2: 32bit */
  unsigned int l_n_blocks[3] = { 0 };  /* 0: 128bit, 1: 64bit, 2: 32bit */

  unsigned int l_a_register = 0;
  unsigned int l_b_register = 0;
  unsigned int l_c_register = 0;

  unsigned int l_m_total_blocks = 0;
  unsigned int l_values_per_vector = 0;
  unsigned int l_load_count = 0;
  unsigned int l_load_size = 0;

  /* deriving register blocking from kernel config */
  l_m_blocks[0] =  i_m_blocking/i_micro_kernel_config->vector_length;                                            /* number of 128 bit stores */
  l_m_blocks[1] = (i_m_blocking%i_micro_kernel_config->vector_length)/(i_micro_kernel_config->vector_length/2);  /* number of  64 bit stores */
  l_m_blocks[2] = (i_m_blocking%i_micro_kernel_config->vector_length)%(i_micro_kernel_config->vector_length/2);  /* number of  32 but stores */
  l_m_total_blocks = ( l_m_blocks[1] > 0 || l_m_blocks[2] > 0) ? l_m_blocks[0] + 1 : l_m_blocks[0];

  l_n_blocks[0] =  i_n_blocking/i_micro_kernel_config->vector_length;                                            /* number of 128 bit stores */
  l_n_blocks[1] = (i_n_blocking%i_micro_kernel_config->vector_length)/(i_micro_kernel_config->vector_length/2);  /* number of  64 bit stores */
  l_n_blocks[2] = (i_n_blocking%i_micro_kernel_config->vector_length)%(i_micro_kernel_config->vector_length/2);  /* number of  32 but stores */

  l_values_per_vector = (i_micro_kernel_config->datatype_size_in == 4) ? 4 : 2;

  /* load A */
  l_load_count = l_m_blocks[0];
  while (l_load_count > 0) {
    l_load_size = (l_load_count >= 4) ? 4 : (l_load_count >= 3) ? 3 : (l_load_count >= 2) ? 2 : 1;
    libxsmm_aarch64_instruction_asimd_struct_r_move(io_generated_code,
                                                    (l_load_size == 4) ? LIBXSMM_AARCH64_INSTR_ASIMD_LD1_4 :
                                                    (l_load_size == 3) ? LIBXSMM_AARCH64_INSTR_ASIMD_LD1_3 :
                                                    (l_load_size == 2) ? LIBXSMM_AARCH64_INSTR_ASIMD_LD1_2 :
                                                    LIBXSMM_AARCH64_INSTR_ASIMD_LD1_1,
                                                    i_gp_reg_mapping->gp_reg_a,
                                                    LIBXSMM_AARCH64_GP_REG_UNDEF,
                                                    l_vec_reg_acc_start,
                                                    LIBXSMM_AARCH64_ASIMD_TUPLETYPE_4S);
    libxsmm_aarch64_instruction_alu_compute_imm64(io_generated_code,
                                                  LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                  i_gp_reg_mapping->gp_reg_a,
                                                  i_gp_reg_mapping->gp_reg_help_2,
                                                  i_gp_reg_mapping->gp_reg_a,
                                                  (unsigned long long)i_micro_kernel_config->datatype_size_in * l_load_size * l_values_per_vector);
    l_vec_reg_acc_start += l_load_size;
    l_load_count -= l_load_size;
  }

  if( l_m_blocks[1] > 0 ) {
    libxsmm_aarch64_instruction_asimd_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LDR_I_POST,
                                            i_gp_reg_mapping->gp_reg_a, LIBXSMM_AARCH64_GP_REG_UNDEF, 8,
                                            l_vec_reg_acc_start, LIBXSMM_AARCH64_ASIMD_WIDTH_D );
    if( l_m_blocks[2] > 0){

      libxsmm_aarch64_instruction_asimd_r_move_index( io_generated_code,
                                                      LIBXSMM_AARCH64_INSTR_ASIMD_LD1_INDEX,
                                                      i_gp_reg_mapping->gp_reg_a,
                                                      l_vec_reg_acc_start,
                                                      2);
      libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code,
                                                     LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                     i_gp_reg_mapping->gp_reg_a,
                                                     i_gp_reg_mapping->gp_reg_help_2,
                                                     i_gp_reg_mapping->gp_reg_a,
                                                     i_micro_kernel_config->datatype_size_in );
    }
    l_vec_reg_acc_start++;
  } else if ( l_m_blocks[2] > 0 ) {
    libxsmm_aarch64_instruction_asimd_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LDR_I_POST,
                                            i_gp_reg_mapping->gp_reg_a, LIBXSMM_AARCH64_GP_REG_UNDEF, 4,
                                            l_vec_reg_acc_start, LIBXSMM_AARCH64_ASIMD_WIDTH_S );
    l_vec_reg_acc_start++;
  } else {
    /* nothing to do here*/
  }

  l_a_register = 0;
  l_b_register = l_vec_reg_acc_start;

  /* load B */
  l_load_count = l_n_blocks[0];
  while (l_load_count > 0) {
    l_load_size = (l_load_count >= 4) ? 4 : (l_load_count >= 2) ? 2 : 1;
    libxsmm_aarch64_instruction_asimd_struct_r_move(io_generated_code,
                                                    (l_load_size == 4) ? LIBXSMM_AARCH64_INSTR_ASIMD_LD1_4 :
                                                    (l_load_size == 2) ? LIBXSMM_AARCH64_INSTR_ASIMD_LD1_2 :
                                                    LIBXSMM_AARCH64_INSTR_ASIMD_LD1_1,
                                                    i_gp_reg_mapping->gp_reg_b,
                                                    LIBXSMM_AARCH64_GP_REG_UNDEF,
                                                    l_vec_reg_acc_start,
                                                    LIBXSMM_AARCH64_ASIMD_TUPLETYPE_4S);
    libxsmm_aarch64_instruction_alu_compute_imm64(io_generated_code,
                                                  LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                  i_gp_reg_mapping->gp_reg_b,
                                                  i_gp_reg_mapping->gp_reg_help_2,
                                                  i_gp_reg_mapping->gp_reg_b,
                                                  (unsigned long long)i_micro_kernel_config->datatype_size_in * l_load_size * l_values_per_vector);
    l_vec_reg_acc_start += l_load_size;
    l_load_count -= l_load_size;
  }

  if( l_n_blocks[1] > 0 ) {
    libxsmm_aarch64_instruction_asimd_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LDR_I_POST,
                                            i_gp_reg_mapping->gp_reg_b, LIBXSMM_AARCH64_GP_REG_UNDEF, 8,
                                            l_vec_reg_acc_start, LIBXSMM_AARCH64_ASIMD_WIDTH_D );
    if( l_n_blocks[2] > 0){
      libxsmm_aarch64_instruction_asimd_r_move_index( io_generated_code,
                                                      LIBXSMM_AARCH64_INSTR_ASIMD_LD1_INDEX,
                                                      i_gp_reg_mapping->gp_reg_b,
                                                      l_vec_reg_acc_start,
                                                      2);
      libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code,
                                                      LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                      i_gp_reg_mapping->gp_reg_b,
                                                      i_gp_reg_mapping->gp_reg_help_2,
                                                      i_gp_reg_mapping->gp_reg_b,
                                                      i_micro_kernel_config->datatype_size_in );
    }
  }
  if( l_n_blocks[2] > 0 && l_n_blocks[1] == 0 ) {
    libxsmm_aarch64_instruction_asimd_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LDR_I_POST,
                                            i_gp_reg_mapping->gp_reg_b, LIBXSMM_AARCH64_GP_REG_UNDEF, 4,
                                            l_vec_reg_acc_start, LIBXSMM_AARCH64_ASIMD_WIDTH_S );
  }
  if( l_n_blocks[1] > 0 || l_n_blocks[2] > 0 ){
    l_vec_reg_acc_start++;
  }

  /* set next A and B col/row */
  if( i_xgemm_desc->lda > i_m_blocking ){
    libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code,
                                                   LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                   i_gp_reg_mapping->gp_reg_a,
                                                   i_gp_reg_mapping->gp_reg_help_2,
                                                   i_gp_reg_mapping->gp_reg_a,
                                                   (unsigned long long)(i_xgemm_desc->lda - i_m_blocking) * i_micro_kernel_config->datatype_size_in );
  }
  if( i_xgemm_desc->ldb > i_n_blocking ){
    libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code,
                                                   LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                   i_gp_reg_mapping->gp_reg_b,
                                                   i_gp_reg_mapping->gp_reg_help_2,
                                                   i_gp_reg_mapping->gp_reg_b,
                                                   (unsigned long long)(i_xgemm_desc->ldb - i_n_blocking) * i_micro_kernel_config->datatype_size_in );
  }

  l_c_register = l_vec_reg_acc_start;

  for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
    for( l_m = 0; l_m < l_m_total_blocks; l_m++ ) {
      libxsmm_aarch64_instruction_asimd_compute( io_generated_code,
                                                 LIBXSMM_AARCH64_INSTR_ASIMD_FMLA_E_V,
                                                 l_m + l_a_register,
                                                 l_b_register + ( l_n / l_values_per_vector),
                                                 (i_micro_kernel_config->datatype_size_in == 4) ? l_n % 4 : l_n % 2,
                                                 l_c_register + l_n * l_m_total_blocks + l_m,
                                                 (i_micro_kernel_config->datatype_size_in == 4) ? LIBXSMM_AARCH64_ASIMD_TUPLETYPE_4S : LIBXSMM_AARCH64_ASIMD_TUPLETYPE_2D  );
    }
  }
}


LIBXSMM_API_INTERN
void libxsmm_generator_gemm_aarch64_microkernel_asimd_neoverse( libxsmm_generated_code*            io_generated_code,
                                                                const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                const unsigned int                 i_m_blocking,
                                                                const unsigned int                 i_n_blocking,
                                                                const unsigned int                 i_k_index ) {
  /* register blocking counter in n */
  unsigned int l_n = 0;
  /* register blocking counter in m */
  unsigned int l_m = 0;
  /* start register of accumulator */
  unsigned int l_vec_reg_acc_start = 0;
  /* temp variable for b-offset to handle no-trans/trans B */
  int l_b_offset = 0;
  /* VLEN per l_m interations */
  unsigned int l_m_blocks[3] = { 0 };  /* 0: 128bit, 1: 64bit, 2: 32bit */
  unsigned int l_m_total_blocks = 0;

  unsigned int l_a_load_start = 0;
  unsigned int l_values_per_vector = 0;
  unsigned int l_load_count = 0;

  /* deriving register blocking from kernel config */
  l_m_blocks[0] =  i_m_blocking/i_micro_kernel_config->vector_length;                                            /* number of 128 bit stores */
  l_m_blocks[1] = (i_m_blocking%i_micro_kernel_config->vector_length)/(i_micro_kernel_config->vector_length/2);  /* number of  64 bit stores */
  l_m_blocks[2] = (i_m_blocking%i_micro_kernel_config->vector_length)%(i_micro_kernel_config->vector_length/2);  /* number of  32 but stores */
  l_m_total_blocks =  ( l_m_blocks[1] > 0 || l_m_blocks[2] > 0) ? l_m_blocks[0] + 1 : l_m_blocks[0];

  /* start register of accumulator */
  l_vec_reg_acc_start = i_micro_kernel_config->vector_reg_count - (i_n_blocking * l_m_total_blocks);

  LIBXSMM_UNUSED(i_k_index);

  l_a_load_start = 1;

  l_values_per_vector = (i_micro_kernel_config->datatype_size_in == 4) ? 4 : 2;

  /* load A */
  l_load_count = l_m_blocks[0];
  while (l_load_count > 0) {
    unsigned int l_load_size = (l_load_count >= 4) ? 4 : (l_load_count >= 3) ? 3 : (l_load_count >= 2) ? 2 : 1;
    libxsmm_aarch64_instruction_asimd_struct_r_move(io_generated_code,
                                                    (l_load_size == 4) ? LIBXSMM_AARCH64_INSTR_ASIMD_LD1_4 :
                                                    (l_load_size == 3) ? LIBXSMM_AARCH64_INSTR_ASIMD_LD1_3 :
                                                    (l_load_size == 2) ? LIBXSMM_AARCH64_INSTR_ASIMD_LD1_2 :
                                                    LIBXSMM_AARCH64_INSTR_ASIMD_LD1_1,
                                                    i_gp_reg_mapping->gp_reg_a,
                                                    LIBXSMM_AARCH64_GP_REG_UNDEF,
                                                    l_a_load_start,
                                                    LIBXSMM_AARCH64_ASIMD_TUPLETYPE_4S);
    libxsmm_aarch64_instruction_alu_compute_imm64(io_generated_code,
                                                  LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                  i_gp_reg_mapping->gp_reg_a,
                                                  i_gp_reg_mapping->gp_reg_help_2,
                                                  i_gp_reg_mapping->gp_reg_a,
                                                  (unsigned long long)i_micro_kernel_config->datatype_size_in * l_load_size * l_values_per_vector);
    l_a_load_start += l_load_size;
    l_load_count -= l_load_size;
  }

  if( l_m_blocks[1] > 0 ) {
    libxsmm_aarch64_instruction_asimd_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LDR_I_POST,
                                            i_gp_reg_mapping->gp_reg_a, LIBXSMM_AARCH64_GP_REG_UNDEF, 8,
                                            l_a_load_start, LIBXSMM_AARCH64_ASIMD_WIDTH_D );
    if( l_m_blocks[2] > 0){

      libxsmm_aarch64_instruction_asimd_r_move_index( io_generated_code,
                                                      LIBXSMM_AARCH64_INSTR_ASIMD_LD1_INDEX,
                                                      i_gp_reg_mapping->gp_reg_a,
                                                      l_a_load_start,
                                                      2);
      libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code,
                                                     LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                     i_gp_reg_mapping->gp_reg_a,
                                                     i_gp_reg_mapping->gp_reg_help_2,
                                                     i_gp_reg_mapping->gp_reg_a,
                                                     i_micro_kernel_config->datatype_size_in );
    }
    l_a_load_start++;
  } else if ( l_m_blocks[2] > 0 ) {
    libxsmm_aarch64_instruction_asimd_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LDR_I_POST,
                                            i_gp_reg_mapping->gp_reg_a, LIBXSMM_AARCH64_GP_REG_UNDEF, 4,
                                            l_a_load_start, LIBXSMM_AARCH64_ASIMD_WIDTH_S );
    l_a_load_start++;
  } else {
    /* nothing to do here*/
  }

  for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
    if ( i_n_blocking > 6 ) {
      /* handle trans B */
      if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
        l_b_offset = l_n * i_micro_kernel_config->datatype_size_in;
      } else {
        l_b_offset = i_xgemm_desc->ldb * l_n * i_micro_kernel_config->datatype_size_in;
      }

      libxsmm_aarch64_instruction_alu_set_imm64( io_generated_code, i_gp_reg_mapping->gp_reg_help_2, l_b_offset );

      libxsmm_aarch64_instruction_asimd_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LDR_R,
                                              i_gp_reg_mapping->gp_reg_b, i_gp_reg_mapping->gp_reg_help_2, 0,
                                              0, (i_micro_kernel_config->datatype_size_in == 4) ?  LIBXSMM_AARCH64_ASIMD_WIDTH_S : LIBXSMM_AARCH64_ASIMD_WIDTH_D );
    } else {
      if ( l_n == 0 ) {
        libxsmm_aarch64_instruction_asimd_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LDR_R,
                                                i_gp_reg_mapping->gp_reg_b, LIBXSMM_AARCH64_GP_REG_XZR, 0,
                                                0, (i_micro_kernel_config->datatype_size_in == 4) ?  LIBXSMM_AARCH64_ASIMD_WIDTH_S : LIBXSMM_AARCH64_ASIMD_WIDTH_D );
      } else {
        libxsmm_aarch64_instruction_asimd_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LDR_R,
                                                i_gp_reg_mapping->gp_reg_b, i_gp_reg_mapping->gp_reg_help_2 + (l_n - 1), 0,
                                                0, (i_micro_kernel_config->datatype_size_in == 4) ?  LIBXSMM_AARCH64_ASIMD_WIDTH_S : LIBXSMM_AARCH64_ASIMD_WIDTH_D );
      }
    }

    if (l_n == i_n_blocking - 1) {
      libxsmm_aarch64_instruction_alu_compute_shifted_reg( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_SR,
                                                           i_gp_reg_mapping->gp_reg_b, i_gp_reg_mapping->gp_reg_help_1, i_gp_reg_mapping->gp_reg_b,
                                                           0, LIBXSMM_AARCH64_SHIFTMODE_LSL );

      libxsmm_aarch64_instruction_alu_compute_shifted_reg( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_SR,
                                                           i_gp_reg_mapping->gp_reg_a, i_gp_reg_mapping->gp_reg_help_0, i_gp_reg_mapping->gp_reg_a,
                                                           0, LIBXSMM_AARCH64_SHIFTMODE_LSL );
    }

    /* issude FMAs */
    for ( l_m = 0; l_m < l_m_total_blocks; l_m++ ) {
      libxsmm_aarch64_instruction_asimd_compute( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_FMLA_E_V,
                                                 1 + l_m, 0, 0, l_vec_reg_acc_start + l_m + (l_m_total_blocks * l_n),
                                                 (i_micro_kernel_config->datatype_size_in == 4) ? LIBXSMM_AARCH64_ASIMD_TUPLETYPE_4S : LIBXSMM_AARCH64_ASIMD_TUPLETYPE_2D );
    }
  }
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_aarch64_microkernel_asimd_neoverse_v2( libxsmm_generated_code*            io_generated_code,
                                                                   const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                   const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                   const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                   const unsigned int                 i_m_blocking,
                                                                   const unsigned int                 i_n_blocking,
                                                                   const unsigned int                 i_k_index ) {
  /* register blocking counter in n */
  unsigned int l_n = 0;
  /* register blocking counter in m */
  unsigned int l_m = 0;
  /* start register of accumulator */
  unsigned int l_vec_reg_acc_start = 0;
  unsigned int l_a_load_start = 0;
  /* temp variable for b-offset to handle no-trans/trans B */
  int l_b_offset = 0;
  /* index for fmla */
  unsigned int l_k_index = i_k_index;

  /* VLEN per l_m interations */
  unsigned int l_m_blocks[3] = { 0 };  /* 0: 128bit, 1: 64bit, 2: 32bit */
  unsigned int l_m_total_blocks = 0;
  unsigned int l_values_per_vector = 0;
  unsigned int l_load_count = 0;

  /* deriving register blocking from kernel config */
  l_m_blocks[0] =  i_m_blocking/i_micro_kernel_config->vector_length;                                            /* number of 128 bit stores */
  l_m_blocks[1] = (i_m_blocking%i_micro_kernel_config->vector_length)/(i_micro_kernel_config->vector_length/2);  /* number of  64 bit stores */
  l_m_blocks[2] = (i_m_blocking%i_micro_kernel_config->vector_length)%(i_micro_kernel_config->vector_length/2);  /* number of  32 but stores */
  l_m_total_blocks = ( l_m_blocks[1] > 0 || l_m_blocks[2] > 0) ? l_m_blocks[0] + 1 : l_m_blocks[0];
  if( i_micro_kernel_config->datatype_size_in == 8){
    l_k_index = l_k_index % 2;
  }

  /* start register of accumulator */
  l_vec_reg_acc_start = i_micro_kernel_config->vector_reg_count - (i_n_blocking * l_m_total_blocks);
  l_a_load_start = i_n_blocking;
  l_values_per_vector = (i_micro_kernel_config->datatype_size_in == 4) ? 4 : 2;

  /* load A */
  l_load_count = l_m_blocks[0];
  while (l_load_count > 0) {
    unsigned int l_load_size = (l_load_count >= 4) ? 4 : (l_load_count >= 3) ? 3 : (l_load_count >= 2) ? 2 : 1;
    libxsmm_aarch64_instruction_asimd_struct_r_move(io_generated_code,
                                                    (l_load_size == 4) ? LIBXSMM_AARCH64_INSTR_ASIMD_LD1_4 :
                                                    (l_load_size == 3) ? LIBXSMM_AARCH64_INSTR_ASIMD_LD1_3 :
                                                    (l_load_size == 2) ? LIBXSMM_AARCH64_INSTR_ASIMD_LD1_2 :
                                                    LIBXSMM_AARCH64_INSTR_ASIMD_LD1_1,
                                                    i_gp_reg_mapping->gp_reg_a,
                                                    LIBXSMM_AARCH64_GP_REG_UNDEF,
                                                    l_a_load_start,
                                                    LIBXSMM_AARCH64_ASIMD_TUPLETYPE_4S);
    libxsmm_aarch64_instruction_alu_compute_imm64(io_generated_code,
                                                  LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                  i_gp_reg_mapping->gp_reg_a,
                                                  i_gp_reg_mapping->gp_reg_help_2,
                                                  i_gp_reg_mapping->gp_reg_a,
                                                  (unsigned long long)i_micro_kernel_config->datatype_size_in * l_load_size * l_values_per_vector);
    l_a_load_start += l_load_size;
    l_load_count -= l_load_size;
  }

  if( l_m_blocks[1] > 0 ) {
    libxsmm_aarch64_instruction_asimd_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LDR_I_POST,
                                            i_gp_reg_mapping->gp_reg_a, LIBXSMM_AARCH64_GP_REG_UNDEF, 8,
                                            l_a_load_start, LIBXSMM_AARCH64_ASIMD_WIDTH_D );
    if( l_m_blocks[2] > 0){

      libxsmm_aarch64_instruction_asimd_r_move_index( io_generated_code,
                                                      LIBXSMM_AARCH64_INSTR_ASIMD_LD1_INDEX,
                                                      i_gp_reg_mapping->gp_reg_a,
                                                      l_a_load_start,
                                                      2);
      libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code,
                                                     LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                     i_gp_reg_mapping->gp_reg_a,
                                                     i_gp_reg_mapping->gp_reg_help_2,
                                                     i_gp_reg_mapping->gp_reg_a,
                                                     i_micro_kernel_config->datatype_size_in );
    }
    l_a_load_start++;
  } else if ( l_m_blocks[2] > 0 ) {
    libxsmm_aarch64_instruction_asimd_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LDR_I_POST,
                                            i_gp_reg_mapping->gp_reg_a, LIBXSMM_AARCH64_GP_REG_UNDEF, 4,
                                            l_a_load_start, LIBXSMM_AARCH64_ASIMD_WIDTH_S );
    l_a_load_start++;
  } else {
    /* nothing to do here*/
  }

  for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
    if( l_k_index == 0 ){
      if ( i_n_blocking > 6 ) {
        l_b_offset = i_xgemm_desc->ldb * l_n * i_micro_kernel_config->datatype_size_in;

        libxsmm_aarch64_instruction_alu_set_imm64( io_generated_code, i_gp_reg_mapping->gp_reg_help_2, l_b_offset );

        libxsmm_aarch64_instruction_asimd_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LDR_R,
                                                i_gp_reg_mapping->gp_reg_b, i_gp_reg_mapping->gp_reg_help_2, 0,
                                                l_n, LIBXSMM_AARCH64_ASIMD_WIDTH_Q );
      } else {
        if ( l_n == 0 ) {
          libxsmm_aarch64_instruction_asimd_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LDR_R,
                                                  i_gp_reg_mapping->gp_reg_b, LIBXSMM_AARCH64_GP_REG_XZR, 0,
                                                  0, LIBXSMM_AARCH64_ASIMD_WIDTH_Q );
        } else {
          libxsmm_aarch64_instruction_asimd_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LDR_R,
                                                  i_gp_reg_mapping->gp_reg_b, i_gp_reg_mapping->gp_reg_help_2 + (l_n - 1), 0,
                                                  l_n, LIBXSMM_AARCH64_ASIMD_WIDTH_Q );
        }
      }
    }
    if (l_n == i_n_blocking - 1) {
      libxsmm_aarch64_instruction_alu_compute_shifted_reg( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_SR,
                                                          i_gp_reg_mapping->gp_reg_b, i_gp_reg_mapping->gp_reg_help_1, i_gp_reg_mapping->gp_reg_b,
                                                          0, LIBXSMM_AARCH64_SHIFTMODE_LSL );

      libxsmm_aarch64_instruction_alu_compute_shifted_reg( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_SR,
                                                          i_gp_reg_mapping->gp_reg_a, i_gp_reg_mapping->gp_reg_help_0, i_gp_reg_mapping->gp_reg_a,
                                                          0, LIBXSMM_AARCH64_SHIFTMODE_LSL );
    }

    /* issude FMAs */
    for ( l_m = 0; l_m < l_m_total_blocks; l_m++ ) {
      libxsmm_aarch64_instruction_asimd_compute( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_FMLA_E_V,
                                                 i_n_blocking + l_m, l_n, l_k_index, l_vec_reg_acc_start + l_m + (l_m_total_blocks * l_n),
                                                 (i_micro_kernel_config->datatype_size_in == 4) ? LIBXSMM_AARCH64_ASIMD_TUPLETYPE_4S : LIBXSMM_AARCH64_ASIMD_TUPLETYPE_2D );
    }

  }
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_aarch64_microkernel_asimd_a64fx( libxsmm_generated_code*            io_generated_code,
                                                             const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                             const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                             const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                             const unsigned int                 i_m_blocking,
                                                             const unsigned int                 i_n_blocking,
                                                             const unsigned int                 i_k_index ) {
  /* register blocking counter in n */
  unsigned int l_n = 0;
  /* register blocking counter in m */
  unsigned int l_m = 0;
  unsigned int l_m_total = 0;
  /* start register of accumulator */
  unsigned int l_vec_reg_acc_start = 0;
  /* VLEN per l_m interations */
  unsigned int l_m_blocks[3] = { 0 };  /* 0: 128bit, 1: 64bit, 2: 32bit */
  unsigned int l_m_total_blocks = 0;
  libxsmm_aarch64_asimd_width l_m_instr_width[32] = { (libxsmm_aarch64_asimd_width)0 };
  unsigned int l_m_instr_offset[32] = { 0 };
  libxsmm_aarch64_asimd_tupletype l_m_instr_tuple[32] = { (libxsmm_aarch64_asimd_tupletype)0 };

  /* deriving register blocking from kernel config */
  l_m_blocks[0] =  i_m_blocking/i_micro_kernel_config->vector_length;                                            /* number of 128 bit stores */
  l_m_blocks[1] = (i_m_blocking%i_micro_kernel_config->vector_length)/(i_micro_kernel_config->vector_length/2);  /* number of  64 bit stores */
  l_m_blocks[2] = (i_m_blocking%i_micro_kernel_config->vector_length)%(i_micro_kernel_config->vector_length/2);  /* number of  32 but stores */
  l_m_total_blocks = l_m_blocks[0] + l_m_blocks[1] + l_m_blocks[2];

  LIBXSMM_UNUSED(i_k_index);

  /* setting up the a load instructions */
  l_m_total = 0;
  for ( l_m = 0; l_m < l_m_blocks[0]; l_m++ ) {
    l_m_instr_width[l_m_total] = LIBXSMM_AARCH64_ASIMD_WIDTH_Q;
    l_m_instr_offset[l_m_total] = 16;
    l_m_instr_tuple[l_m_total] = (i_micro_kernel_config->datatype_size_in == 4) ? LIBXSMM_AARCH64_ASIMD_TUPLETYPE_4S : LIBXSMM_AARCH64_ASIMD_TUPLETYPE_2D;
    l_m_total++;
  }
  for ( l_m = 0; l_m < l_m_blocks[1]; l_m++ ) {
    l_m_instr_width[l_m_total] = LIBXSMM_AARCH64_ASIMD_WIDTH_D;
    l_m_instr_offset[l_m_total] = 8;
    l_m_instr_tuple[l_m_total] = (i_micro_kernel_config->datatype_size_in == 4) ? LIBXSMM_AARCH64_ASIMD_TUPLETYPE_2S : LIBXSMM_AARCH64_ASIMD_TUPLETYPE_2D;
    l_m_total++;
  }
  for ( l_m = 0; l_m < l_m_blocks[2]; l_m++ ) {
    l_m_instr_width[l_m_total] = LIBXSMM_AARCH64_ASIMD_WIDTH_S;
    l_m_instr_offset[l_m_total] = 4;
    l_m_instr_tuple[l_m_total] = LIBXSMM_AARCH64_ASIMD_TUPLETYPE_4S;
    l_m_total++;
  }

  /* start register of accumulator */
  l_vec_reg_acc_start = i_micro_kernel_config->vector_reg_count - (i_n_blocking * l_m_total_blocks);

  if ( (i_n_blocking > l_m_total_blocks) && (i_n_blocking <= 6) && (l_m_total_blocks <= 4) ) {
    unsigned int l_a_reg;
#if 0
    /* load all Bs */
    for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
      if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
        libxsmm_aarch64_instruction_asimd_struct_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LD1R_R_POST,
                                                       i_gp_reg_mapping->gp_reg_b, LIBXSMM_AARCH64_GP_REG_XZR, l_n,
                                                       (i_micro_kernel_config->datatype_size_in == 4) ?  LIBXSMM_AARCH64_ASIMD_TUPLETYPE_4S : LIBXSMM_AARCH64_ASIMD_TUPLETYPE_2D );
      } else {
        libxsmm_aarch64_instruction_asimd_struct_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LD1R_R_POST,
                                                       i_gp_reg_mapping->gp_reg_b, i_gp_reg_mapping->gp_reg_help_2, l_n,
                                                       (i_micro_kernel_config->datatype_size_in == 4) ?  LIBXSMM_AARCH64_ASIMD_TUPLETYPE_4S : LIBXSMM_AARCH64_ASIMD_TUPLETYPE_2D );
      }
    }
    if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
      libxsmm_aarch64_instruction_alu_compute_shifted_reg( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_SR,
                                                           i_gp_reg_mapping->gp_reg_b, i_gp_reg_mapping->gp_reg_help_1, i_gp_reg_mapping->gp_reg_b,
                                                           0, LIBXSMM_AARCH64_SHIFTMODE_LSL );
    } else {
      libxsmm_aarch64_instruction_alu_compute_shifted_reg( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_SUB_SR,
                                                           i_gp_reg_mapping->gp_reg_b, i_gp_reg_mapping->gp_reg_help_1, i_gp_reg_mapping->gp_reg_b,
                                                           0, LIBXSMM_AARCH64_SHIFTMODE_LSL );
    }
#endif
    l_m_total = 0;
    for ( l_m = 0; l_m < l_m_total_blocks; ++l_m ) {
      for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
#if 1
        if ( l_m == 0 ) {
          if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
            libxsmm_aarch64_instruction_asimd_struct_r_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LD1R_R_POST,
                                                             i_gp_reg_mapping->gp_reg_b, LIBXSMM_AARCH64_GP_REG_XZR, l_n,
                                                             (i_micro_kernel_config->datatype_size_in == 4) ?  LIBXSMM_AARCH64_ASIMD_TUPLETYPE_4S : LIBXSMM_AARCH64_ASIMD_TUPLETYPE_2D );
          } else {
            libxsmm_aarch64_instruction_asimd_struct_r_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LD1R_R_POST,
                                                             i_gp_reg_mapping->gp_reg_b, i_gp_reg_mapping->gp_reg_help_2, l_n,
                                                             (i_micro_kernel_config->datatype_size_in == 4) ?  LIBXSMM_AARCH64_ASIMD_TUPLETYPE_4S : LIBXSMM_AARCH64_ASIMD_TUPLETYPE_2D );
          }
          if ( l_n + 1 == i_n_blocking ) {
            if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
              libxsmm_aarch64_instruction_alu_compute_shifted_reg( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_SR,
                                                                   i_gp_reg_mapping->gp_reg_b, i_gp_reg_mapping->gp_reg_help_1, i_gp_reg_mapping->gp_reg_b,
                                                                   0, LIBXSMM_AARCH64_SHIFTMODE_LSL );
            } else {
              libxsmm_aarch64_instruction_alu_compute_shifted_reg( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_SUB_SR,
                                                                   i_gp_reg_mapping->gp_reg_b, i_gp_reg_mapping->gp_reg_help_1, i_gp_reg_mapping->gp_reg_b,
                                                                   0, LIBXSMM_AARCH64_SHIFTMODE_LSL );
            }
          }
        }
#endif
        if ( l_n == 0 ) {
          if ( l_m_total == 0 ) {
#if 0
            l_a_reg = (l_m_total%2 == 0) ? 6 : 7;
#endif
            l_a_reg = 6;
            libxsmm_aarch64_instruction_asimd_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LDR_I_POST,
                                                    i_gp_reg_mapping->gp_reg_a, LIBXSMM_AARCH64_GP_REG_UNDEF, l_m_instr_offset[l_m_total],
                                                    l_a_reg, l_m_instr_width[l_m_total] );
            l_m_total++;
            if ( l_m_total_blocks > 1 ) {
#if 0
              l_a_reg = (l_m_total%2 == 0) ? 6 : 7;
#endif
              l_a_reg = 7;
              libxsmm_aarch64_instruction_asimd_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LDR_I_POST,
                                                      i_gp_reg_mapping->gp_reg_a, LIBXSMM_AARCH64_GP_REG_UNDEF, l_m_instr_offset[l_m_total],
                                                      l_a_reg, l_m_instr_width[l_m_total] );
              l_m_total++;
            }
          } else if ( l_m_total < l_m_total_blocks ) {
            l_a_reg = (l_m_total%2 == 0) ? 6 : 7;
            libxsmm_aarch64_instruction_asimd_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LDR_I_POST,
                                                    i_gp_reg_mapping->gp_reg_a, LIBXSMM_AARCH64_GP_REG_UNDEF, l_m_instr_offset[l_m_total],
                                                    l_a_reg, l_m_instr_width[l_m_total] );
            l_m_total++;
          }
          if ( l_m_total == l_m_total_blocks ) {
            libxsmm_aarch64_instruction_alu_compute_shifted_reg( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_SR,
                                                                 i_gp_reg_mapping->gp_reg_a, i_gp_reg_mapping->gp_reg_help_0, i_gp_reg_mapping->gp_reg_a,
                                                                 0, LIBXSMM_AARCH64_SHIFTMODE_LSL );
            l_m_total++; /* inrease so that we only advance address once */
          }
        }
        /* issue FMA */
        l_a_reg = (l_m%2 == 0) ? 6 : 7;
        libxsmm_aarch64_instruction_asimd_compute( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_FMLA_V,
                                                   l_a_reg, l_n, 0, l_vec_reg_acc_start + l_m + (l_m_total_blocks * l_n),
                                                   l_m_instr_tuple[l_m] );
      }
    }
  } else {
    for ( l_m = 0; l_m < l_m_blocks[0]; l_m++ ) {
      libxsmm_aarch64_instruction_asimd_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LDR_I_POST,
                                              i_gp_reg_mapping->gp_reg_a, LIBXSMM_AARCH64_GP_REG_UNDEF, 16,
                                              1 + l_m, LIBXSMM_AARCH64_ASIMD_WIDTH_Q );
    }
    for ( l_m = 0; l_m < l_m_blocks[1]; l_m++ ) {
      libxsmm_aarch64_instruction_asimd_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LDR_I_POST,
                                              i_gp_reg_mapping->gp_reg_a, LIBXSMM_AARCH64_GP_REG_UNDEF, 8,
                                              1 + l_m + l_m_blocks[0], LIBXSMM_AARCH64_ASIMD_WIDTH_D );
    }
    for ( l_m = 0; l_m < l_m_blocks[2]; l_m++ ) {
      libxsmm_aarch64_instruction_asimd_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LDR_I_POST,
                                              i_gp_reg_mapping->gp_reg_a, LIBXSMM_AARCH64_GP_REG_UNDEF, 4,
                                              1 + l_m + l_m_blocks[0] + l_m_blocks[1], LIBXSMM_AARCH64_ASIMD_WIDTH_S );
    }

    for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
      if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
        libxsmm_aarch64_instruction_asimd_struct_r_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LD1R_R_POST,
                                                         i_gp_reg_mapping->gp_reg_b, LIBXSMM_AARCH64_GP_REG_XZR, 0,
                                                         (i_micro_kernel_config->datatype_size_in == 4) ?  LIBXSMM_AARCH64_ASIMD_TUPLETYPE_4S : LIBXSMM_AARCH64_ASIMD_TUPLETYPE_2D );
      } else {
        libxsmm_aarch64_instruction_asimd_struct_r_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LD1R_R_POST,
                                                         i_gp_reg_mapping->gp_reg_b, i_gp_reg_mapping->gp_reg_help_2, 0,
                                                         (i_micro_kernel_config->datatype_size_in == 4) ?  LIBXSMM_AARCH64_ASIMD_TUPLETYPE_4S : LIBXSMM_AARCH64_ASIMD_TUPLETYPE_2D );
      }

      if (l_n == i_n_blocking - 1) {
        if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
          libxsmm_aarch64_instruction_alu_compute_shifted_reg( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_SR,
                                                               i_gp_reg_mapping->gp_reg_b, i_gp_reg_mapping->gp_reg_help_1, i_gp_reg_mapping->gp_reg_b,
                                                               0, LIBXSMM_AARCH64_SHIFTMODE_LSL );
        } else {
          libxsmm_aarch64_instruction_alu_compute_shifted_reg( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_SUB_SR,
                                                               i_gp_reg_mapping->gp_reg_b, i_gp_reg_mapping->gp_reg_help_1, i_gp_reg_mapping->gp_reg_b,
                                                               0, LIBXSMM_AARCH64_SHIFTMODE_LSL );
        }
        libxsmm_aarch64_instruction_alu_compute_shifted_reg( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_SR,
                                                             i_gp_reg_mapping->gp_reg_a, i_gp_reg_mapping->gp_reg_help_0, i_gp_reg_mapping->gp_reg_a,
                                                             0, LIBXSMM_AARCH64_SHIFTMODE_LSL );
      }

      /* issude FMAs */
      for ( l_m = 0; l_m < l_m_blocks[0]; l_m++ ) {
        libxsmm_aarch64_instruction_asimd_compute( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_FMLA_V,
                                                   1 + l_m, 0, 0, l_vec_reg_acc_start + l_m + (l_m_total_blocks * l_n),
                                                   (i_micro_kernel_config->datatype_size_in == 4) ? LIBXSMM_AARCH64_ASIMD_TUPLETYPE_4S : LIBXSMM_AARCH64_ASIMD_TUPLETYPE_2D );
      }
      for ( l_m = 0; l_m < l_m_blocks[1]; l_m++ ) {
        if ( i_micro_kernel_config->datatype_size_in == 4 ) {
          libxsmm_aarch64_instruction_asimd_compute( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_FMLA_V,
                                                     1 + l_m + l_m_blocks[0], 0, 0, l_vec_reg_acc_start + l_m + l_m_blocks[0] + (l_m_total_blocks * l_n),
                                                     LIBXSMM_AARCH64_ASIMD_TUPLETYPE_2S );
        } else {
          libxsmm_aarch64_instruction_asimd_compute( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_FMLA_V,
                                                     1 + l_m + l_m_blocks[0], 0, 0, l_vec_reg_acc_start + l_m + l_m_blocks[0] + (l_m_total_blocks * l_n),
                                                     LIBXSMM_AARCH64_ASIMD_TUPLETYPE_2D );
        }
      }
      for ( l_m = 0; l_m < l_m_blocks[2]; l_m++ ) {
        libxsmm_aarch64_instruction_asimd_compute( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_FMLA_V,
                                                   1 + l_m + l_m_blocks[0] + l_m_blocks[1], 0, 0, l_vec_reg_acc_start + l_m + l_m_blocks[0] + l_m_blocks[1] + (l_m_total_blocks * l_n),
                                                   LIBXSMM_AARCH64_ASIMD_TUPLETYPE_4S );
      }
    }
  }
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_aarch64_microkernel_asimd_mmla( libxsmm_generated_code*            io_generated_code,
                                                            const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                            const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                            const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                            const unsigned int                 i_m_blocking,
                                                            const unsigned int                 i_n_blocking,
                                                            const unsigned int                 i_k_index ) {
  unsigned int l_m_blocks = 0;
  unsigned int l_n_blocks = 0;
  unsigned int l_k_blocks = 2;
  unsigned int l_n = 0;
  unsigned int l_m = 0;
  unsigned int l_k = 0;

  /* operate on two 2x4 blocks at a time */
  unsigned int l_a_stride = 32;
  unsigned int l_b_stride = i_xgemm_desc->ldb * i_micro_kernel_config->datatype_size_in;

  /* vector registers holding B's values in MMLA form */
  unsigned int l_vr_b[6] = {0, 1, 2, 3, 4, 5};

  /* vector registers used as scratch for zips */
  unsigned int l_vr_zip[2] = {6, 7};

  /* vector registers holding A's values */
  unsigned int l_vr_a[2] = {6, 7};

  /* vector registers holding C's values */
  unsigned int l_vr_c[24] = {8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31};

  /* flips the src registers in the MMLA instructions; require for signed-unsigned / unsigned-signed i8 switch */
  char l_flip_mmla_src = 0;

  /* select instructions */
  unsigned int l_instr_mmla = 0;

  for (l_n = 0; l_n < 6; l_n++) {
    l_vr_b[l_n] = l_n;
  }
  LIBXSMM_UNUSED(i_k_index);

  l_m_blocks = i_m_blocking / 4;
  l_n_blocks = i_n_blocking / 2;

  if ( LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) ) {
    l_instr_mmla = LIBXSMM_AARCH64_INSTR_ASIMD_BFMMLA_V;
  } else if ( LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) ) {
    if ( (LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) > 0) && (LIBXSMM_GEMM_GETENUM_B_UNSIGNED(i_xgemm_desc->datatype) > 0) ) {
      l_instr_mmla = LIBXSMM_AARCH64_INSTR_ASIMD_UMMLA_V;
    } else if ( (LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) == 0) && (LIBXSMM_GEMM_GETENUM_B_UNSIGNED(i_xgemm_desc->datatype) > 0) ) {
      l_instr_mmla = LIBXSMM_AARCH64_INSTR_ASIMD_USMMLA_V;
    } else if ( (LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) > 0) && (LIBXSMM_GEMM_GETENUM_B_UNSIGNED(i_xgemm_desc->datatype) == 0) ) {
      l_instr_mmla = LIBXSMM_AARCH64_INSTR_ASIMD_USMMLA_V;
      l_flip_mmla_src = 1;
    } else {
      l_instr_mmla = LIBXSMM_AARCH64_INSTR_ASIMD_SMMLA_V;
    }
  } else {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_UNSUP_DATATYPE );
    return;
  }

  /* load B */
  for ( l_n = 0; l_n < l_n_blocks; l_n++ ) {
    libxsmm_aarch64_instruction_asimd_move( io_generated_code,
                                            LIBXSMM_AARCH64_INSTR_ASIMD_LDR_I_OFF,
                                            i_gp_reg_mapping->gp_reg_b,
                                            LIBXSMM_AARCH64_GP_REG_UNDEF,
                                            0,
                                            l_vr_zip[0],
                                            LIBXSMM_AARCH64_ASIMD_WIDTH_Q );
    libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code,
                                                   LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                   i_gp_reg_mapping->gp_reg_b,
                                                   i_gp_reg_mapping->gp_reg_help_0,
                                                   i_gp_reg_mapping->gp_reg_b,
                                                   l_b_stride );

    libxsmm_aarch64_instruction_asimd_move( io_generated_code,
                                            LIBXSMM_AARCH64_INSTR_ASIMD_LDR_I_OFF,
                                            i_gp_reg_mapping->gp_reg_b,
                                            LIBXSMM_AARCH64_GP_REG_UNDEF,
                                            0,
                                            l_vr_zip[1],
                                            LIBXSMM_AARCH64_ASIMD_WIDTH_Q );

    if ( l_n+1 != l_n_blocks ) {
      libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code,
                                                     LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                     i_gp_reg_mapping->gp_reg_b,
                                                     i_gp_reg_mapping->gp_reg_help_0,
                                                     i_gp_reg_mapping->gp_reg_b,
                                                     l_b_stride );
    }
    else {
      libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code,
                                                     LIBXSMM_AARCH64_INSTR_GP_META_SUB,
                                                     i_gp_reg_mapping->gp_reg_b,
                                                     i_gp_reg_mapping->gp_reg_help_0,
                                                     i_gp_reg_mapping->gp_reg_b,
                                                     ((long long)l_n_blocks-1)*l_b_stride*2 + l_b_stride - 16 );
    }
    libxsmm_aarch64_instruction_asimd_compute( io_generated_code,
                                               LIBXSMM_AARCH64_INSTR_ASIMD_ZIP1 ,
                                               l_vr_zip[0],
                                               l_vr_zip[1],
                                               0,
                                               l_vr_b[2*l_n + 0],
                                               LIBXSMM_AARCH64_ASIMD_TUPLETYPE_2D );
    libxsmm_aarch64_instruction_asimd_compute( io_generated_code,
                                               LIBXSMM_AARCH64_INSTR_ASIMD_ZIP2 ,
                                               l_vr_zip[0],
                                               l_vr_zip[1],
                                               0,
                                               l_vr_b[2*l_n + 1],
                                               LIBXSMM_AARCH64_ASIMD_TUPLETYPE_2D );
  }

  for ( l_k = 0; l_k < l_k_blocks; l_k++ ) {
    for ( l_m = 0; l_m < l_m_blocks; l_m++ ) {
      /* load A */
      libxsmm_aarch64_instruction_asimd_pair_move( io_generated_code,
                                                   LIBXSMM_AARCH64_INSTR_ASIMD_LDP_I_POST,
                                                   i_gp_reg_mapping->gp_reg_a,
                                                   l_a_stride,
                                                   l_vr_a[0],
                                                   l_vr_a[1],
                                                   LIBXSMM_AARCH64_ASIMD_WIDTH_Q );

      /* MMLA compute */
      for ( l_n = 0; l_n < l_n_blocks; l_n++ ) {
        libxsmm_aarch64_instruction_asimd_compute( io_generated_code,
                                                   l_instr_mmla,
                                                   (l_flip_mmla_src == 0 ) ? l_vr_b[2*l_n+l_k] : l_vr_a[0],
                                                   (l_flip_mmla_src == 0 ) ? l_vr_a[0]         : l_vr_b[2*l_n+l_k],
                                                   0,
                                                   l_vr_c[8*l_n + 2*l_m],
                                                   LIBXSMM_AARCH64_ASIMD_TUPLETYPE_8H );

        libxsmm_aarch64_instruction_asimd_compute( io_generated_code,
                                                   l_instr_mmla,
                                                   (l_flip_mmla_src == 0 ) ? l_vr_b[2*l_n+l_k] : l_vr_a[1],
                                                   (l_flip_mmla_src == 0 ) ? l_vr_a[1]         : l_vr_b[2*l_n+l_k],
                                                   0,
                                                   l_vr_c[8*l_n + 2*l_m + 1],
                                                   LIBXSMM_AARCH64_ASIMD_TUPLETYPE_8H );
      }
    }
    if ( i_m_blocking != i_xgemm_desc->lda ) {
      /* each per-instruction matrix has 16 bytes (*16) and two rows (/2); thus scale by 8 */
      libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code,
                                                     LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                     i_gp_reg_mapping->gp_reg_a,
                                                     i_gp_reg_mapping->gp_reg_help_0,
                                                     i_gp_reg_mapping->gp_reg_a,
                                                     ((long long)i_xgemm_desc->lda - i_m_blocking)*8 );
    }
  }
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_aarch64_microkernel_sve_a64fx( libxsmm_generated_code*            io_generated_code,
                                                           const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                           const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                           const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                           const unsigned int                 i_m_blocking,
                                                           const unsigned int                 i_n_blocking,
                                                           const unsigned int                 i_k_index ) {
  /* register blocking counter in n */
  unsigned int l_n = 0;
  /* register blocking counter in m */
  unsigned int l_m = 0;

  unsigned int l_m_blocks[2] = { 0 }; /* 0: full vector ops, 1: remainder ops */
  unsigned int l_m_total_blocks = 0;
  unsigned int l_vec_reg_acc_start = 0;
  unsigned int l_remainder_size = 0;
  unsigned int l_b_stride = i_xgemm_desc->ldb;
  /* prep of B-ptr for next k-iteration */
  unsigned int l_b_next_k = 0;
  unsigned int l_b_next_k_inst = 0;
  unsigned int l_k_pack_factor = 1;

  /* datatype dependent instructions */
  unsigned int l_a_part_load_instr = LIBXSMM_AARCH64_INSTR_UNDEF;
  unsigned int l_b_load_instr = LIBXSMM_AARCH64_INSTR_UNDEF;
  unsigned int l_compute_instr = LIBXSMM_AARCH64_INSTR_UNDEF;
  unsigned int l_compute_is_pred = 1;
  unsigned int l_flip_dot_src = 0;
  libxsmm_aarch64_sve_type l_compute_type = LIBXSMM_AARCH64_SVE_TYPE_S;
  unsigned int l_is_a_bf16_flat = (((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0) && (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_A_PREC( i_xgemm_desc->datatype ))) ? 1 : 0;
  /* planner variant: A loads with vector offsets, B column addresses from the unchanged B pointer */
  const unsigned int l_iaddr = ( (LIBXSMM_AARCH64_RB_LAYOUT_IADDR == i_micro_kernel_config->rb_layout) && (0 == l_is_a_bf16_flat) &&
                                 ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) == 0) ) ? 1 : 0;

  LIBXSMM_UNUSED(i_k_index);

  l_a_part_load_instr = (i_micro_kernel_config->datatype_size_in == 8) ? LIBXSMM_AARCH64_INSTR_SVE_LD1D_I_OFF : LIBXSMM_AARCH64_INSTR_SVE_LD1W_I_OFF;

  if (l_is_a_bf16_flat > 0) {
    l_a_part_load_instr = LIBXSMM_AARCH64_INSTR_SVE_LD1H_I_OFF;
  }

  l_b_load_instr = (i_micro_kernel_config->datatype_size_in == 8) ? LIBXSMM_AARCH64_INSTR_SVE_LD1RD_I_OFF : LIBXSMM_AARCH64_INSTR_SVE_LD1RW_I_OFF;
  if (l_is_a_bf16_flat > 0 && i_xgemm_desc->k % 2 == 1) {
    l_b_load_instr = LIBXSMM_AARCH64_INSTR_SVE_LD1RH_I_OFF;
  }
  if ( (LIBXSMM_DATATYPE_F32 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) && LIBXSMM_DATATYPE_F32 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype )) ||
       (LIBXSMM_DATATYPE_F64 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) && LIBXSMM_DATATYPE_F64 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype ))    ) {
    l_compute_instr = LIBXSMM_AARCH64_INSTR_SVE_FMLA_V_P;
    l_compute_is_pred = 1;
    l_compute_type = (i_micro_kernel_config->datatype_size_in == 4) ? LIBXSMM_AARCH64_SVE_TYPE_S : LIBXSMM_AARCH64_SVE_TYPE_D;
  } else if ( LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) ) {
    l_compute_instr = LIBXSMM_AARCH64_INSTR_SVE_BFDOT_V;
    l_compute_is_pred = 0;
    l_compute_type = LIBXSMM_AARCH64_SVE_TYPE_H;
    l_k_pack_factor = 2; /* BFDOT works on BF16 tuples */
  } else if ( LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) ) {
    const int l_a_unsigned = (LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) > 0) ? 1 : 0;
    const int l_b_unsigned = (LIBXSMM_GEMM_GETENUM_B_UNSIGNED(i_xgemm_desc->datatype) > 0) ? 1 : 0;
    if ( (l_a_unsigned > 0) && (l_b_unsigned > 0) ) {
      l_compute_instr = LIBXSMM_AARCH64_INSTR_SVE_UDOT_V;
    } else if ( (l_a_unsigned == 0) && (l_b_unsigned == 0) ) {
      l_compute_instr = LIBXSMM_AARCH64_INSTR_SVE_SDOT_V;
    } else {
      /* USDOT takes the unsigned operand in Zn (src0) */
      l_compute_instr = LIBXSMM_AARCH64_INSTR_SVE_USDOT_V;
      l_flip_dot_src = (l_a_unsigned == 0) ? 1 : 0;
    }
    l_compute_is_pred = 0;
    l_compute_type = LIBXSMM_AARCH64_SVE_TYPE_B;
    l_k_pack_factor = 4; /* I8DOT works on I8 4-plets */
  } else {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_UNSUP_DATATYPE );
    return;
  }

  if (l_is_a_bf16_flat > 0 && i_xgemm_desc->k % 2 == 1) {
    l_k_pack_factor = 1;
  }

  l_m_blocks[0] = i_m_blocking / i_micro_kernel_config->vector_length;
  l_remainder_size = i_m_blocking % i_micro_kernel_config->vector_length;
  l_m_blocks[1] = (l_remainder_size > 0);
  l_m_total_blocks = l_m_blocks[0] + l_m_blocks[1];

  if (l_is_a_bf16_flat > 0) {
    l_m_blocks[0] = i_m_blocking / (2*i_micro_kernel_config->vector_length);
    l_remainder_size = i_m_blocking % (2*i_micro_kernel_config->vector_length);
    l_m_blocks[1] = (l_remainder_size > 0);
    l_m_total_blocks = (l_remainder_size <= i_micro_kernel_config->vector_length) ? 2 * l_m_blocks[0] + l_m_blocks[1] : 2 * l_m_blocks[0] + l_m_blocks[1] + 1 ;
  }

  if (i_xgemm_desc->k % 2 == 1 && l_is_a_bf16_flat > 0) {
    libxsmm_aarch64_instruction_sve_compute( io_generated_code, LIBXSMM_AARCH64_INSTR_SVE_EOR_V,
        1+l_m_total_blocks, 1+l_m_total_blocks, 0, 1+l_m_total_blocks, 0, LIBXSMM_AARCH64_SVE_TYPE_S );
  }

  /* stride when accessing B */
  if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
    l_b_stride = 1;
  }
  l_b_stride *= i_micro_kernel_config->datatype_size_in;

  if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) == 0 ) {
    if ( i_n_blocking == 1 ) {
      l_b_next_k = l_k_pack_factor;
      l_b_next_k_inst = LIBXSMM_AARCH64_INSTR_GP_META_ADD;
    }
    else {
      l_b_next_k = ( (i_n_blocking - 1) * i_xgemm_desc->ldb - l_k_pack_factor);
      l_b_next_k_inst = LIBXSMM_AARCH64_INSTR_GP_META_SUB;
    }
  }
  else {
    l_b_next_k = i_xgemm_desc->ldb - (i_n_blocking - 1);
    l_b_next_k_inst = LIBXSMM_AARCH64_INSTR_GP_META_ADD;
  }
  l_b_next_k *= i_micro_kernel_config->datatype_size_in;

  /* start register of accumulator */
  l_vec_reg_acc_start = i_micro_kernel_config->vector_reg_count - (i_n_blocking * l_m_total_blocks);

  /* full vector loads on a */
  if (l_is_a_bf16_flat > 0) {
    for ( l_m = 0; l_m < l_m_blocks[0]; l_m++ ) {
      libxsmm_aarch64_instruction_sve_move( io_generated_code,
                                            LIBXSMM_AARCH64_INSTR_SVE_LDR_Z_I_OFF,
                                            i_gp_reg_mapping->gp_reg_a,
                                            LIBXSMM_AARCH64_GP_REG_UNDEF,
                                            0,
                                            0,
                                            LIBXSMM_AARCH64_SVE_REG_UNDEF );
      if (i_xgemm_desc->k % 2 == 0) {
        libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code,
                                                       LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                       i_gp_reg_mapping->gp_reg_a,
                                                       LIBXSMM_AARCH64_GP_REG_X12,
                                                       i_gp_reg_mapping->gp_reg_a,
                                                       (long long)i_xgemm_desc->lda * i_micro_kernel_config->datatype_size_in);

        libxsmm_aarch64_instruction_sve_move( io_generated_code,
                                              LIBXSMM_AARCH64_INSTR_SVE_LDR_Z_I_OFF,
                                              i_gp_reg_mapping->gp_reg_a,
                                              LIBXSMM_AARCH64_GP_REG_UNDEF,
                                              0,
                                              1+l_m_total_blocks,
                                              LIBXSMM_AARCH64_SVE_REG_UNDEF );
      }

      libxsmm_aarch64_instruction_sve_compute( io_generated_code,
                                               LIBXSMM_AARCH64_INSTR_SVE_ZIP1_V ,
                                               0,
                                               1+l_m_total_blocks,
                                               0,
                                               1 + (2*l_m),
                                               LIBXSMM_AARCH64_SVE_REG_UNDEF,
                                               LIBXSMM_AARCH64_SVE_TYPE_H );

      libxsmm_aarch64_instruction_sve_compute( io_generated_code,
                                               LIBXSMM_AARCH64_INSTR_SVE_ZIP2_V ,
                                               0,
                                               1+l_m_total_blocks,
                                               0,
                                               1 + (2*l_m) + 1,
                                               LIBXSMM_AARCH64_SVE_REG_UNDEF,
                                               LIBXSMM_AARCH64_SVE_TYPE_H );

      if (i_xgemm_desc->k % 2 == 0) {
        libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code,
                                                       LIBXSMM_AARCH64_INSTR_GP_META_SUB,
                                                       i_gp_reg_mapping->gp_reg_a,
                                                       LIBXSMM_AARCH64_GP_REG_X12,
                                                       i_gp_reg_mapping->gp_reg_a,
                                                       (long long)(i_xgemm_desc->lda - 2 * i_micro_kernel_config->vector_length) * i_micro_kernel_config->datatype_size_in );
      } else {
        libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code,
                                                       LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                       i_gp_reg_mapping->gp_reg_a,
                                                       LIBXSMM_AARCH64_GP_REG_X12,
                                                       i_gp_reg_mapping->gp_reg_a,
                                                       (long long)2*i_micro_kernel_config->vector_length * i_micro_kernel_config->datatype_size_in * l_k_pack_factor);
      }
    }
    /* remainder load on a */
    if ( l_m_blocks[1] > 0) {
      libxsmm_aarch64_instruction_sve_move( io_generated_code,
                                            l_a_part_load_instr,
                                            i_gp_reg_mapping->gp_reg_a,
                                            LIBXSMM_AARCH64_GP_REG_UNDEF,
                                            0,
                                            0,
                                            LIBXSMM_AARCH64_SVE_REG_P3 );

      if (i_xgemm_desc->k % 2 == 0) {
        libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code,
                                                       LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                       i_gp_reg_mapping->gp_reg_a,
                                                       LIBXSMM_AARCH64_GP_REG_X12,
                                                       i_gp_reg_mapping->gp_reg_a,
                                                       (long long)i_xgemm_desc->lda * i_micro_kernel_config->datatype_size_in);

        libxsmm_aarch64_instruction_sve_move( io_generated_code,
                                              l_a_part_load_instr,
                                              i_gp_reg_mapping->gp_reg_a,
                                              LIBXSMM_AARCH64_GP_REG_UNDEF,
                                              0,
                                              1+l_m_total_blocks,
                                              LIBXSMM_AARCH64_SVE_REG_P3 );
      }

      libxsmm_aarch64_instruction_sve_compute( io_generated_code,
                                               LIBXSMM_AARCH64_INSTR_SVE_ZIP1_V ,
                                               0,
                                               1+l_m_total_blocks,
                                               0,
                                               1 + (2*l_m_blocks[0]),
                                               LIBXSMM_AARCH64_SVE_REG_UNDEF,
                                               LIBXSMM_AARCH64_SVE_TYPE_H );

      if (l_remainder_size > i_micro_kernel_config->vector_length) {
        libxsmm_aarch64_instruction_sve_compute( io_generated_code,
                                                 LIBXSMM_AARCH64_INSTR_SVE_ZIP2_V ,
                                                 0,
                                                 1+l_m_total_blocks,
                                                 0,
                                                 1 + (2*l_m_blocks[0]) + 1,
                                                 LIBXSMM_AARCH64_SVE_REG_UNDEF,
                                                 LIBXSMM_AARCH64_SVE_TYPE_H );
      }

      if (i_xgemm_desc->k % 2 == 0) {
        libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code,
                                                       LIBXSMM_AARCH64_INSTR_GP_META_SUB,
                                                       i_gp_reg_mapping->gp_reg_a,
                                                       LIBXSMM_AARCH64_GP_REG_X12,
                                                       i_gp_reg_mapping->gp_reg_a,
                                                       (long long) (i_xgemm_desc->lda - l_remainder_size) * i_micro_kernel_config->datatype_size_in );
      } else {
        libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code,
                                                       LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                       i_gp_reg_mapping->gp_reg_a,
                                                       LIBXSMM_AARCH64_GP_REG_X12,
                                                       i_gp_reg_mapping->gp_reg_a,
                                                       (long long) (l_remainder_size) * i_micro_kernel_config->datatype_size_in );
      }
    }
  } else {
    for ( l_m = 0; l_m < l_m_blocks[0]; l_m++ ) {
      libxsmm_aarch64_instruction_sve_move( io_generated_code,
                                            LIBXSMM_AARCH64_INSTR_SVE_LDR_Z_I_OFF,
                                            i_gp_reg_mapping->gp_reg_a,
                                            LIBXSMM_AARCH64_GP_REG_UNDEF,
                                            (0 != l_iaddr) ? (int)l_m : 0,
                                            1 + l_m_total_blocks * l_n + l_m,
                                            LIBXSMM_AARCH64_SVE_REG_UNDEF );
      if ( 0 == l_iaddr ) {
        libxsmm_aarch64_instruction_alu_compute_imm12( io_generated_code,
                                                       LIBXSMM_AARCH64_INSTR_GP_ADD_I,
                                                       i_gp_reg_mapping->gp_reg_a,
                                                       i_gp_reg_mapping->gp_reg_a,
                                                       i_micro_kernel_config->vector_length * i_micro_kernel_config->datatype_size_in * l_k_pack_factor,
                                                       0 );
      }
    }
    /* remainder load on a */
    if ( l_m_blocks[1] > 0) {
      libxsmm_aarch64_instruction_sve_move( io_generated_code,
                                            l_a_part_load_instr,
                                            i_gp_reg_mapping->gp_reg_a,
                                            LIBXSMM_AARCH64_GP_REG_UNDEF,
                                            (0 != l_iaddr) ? (int)l_m_blocks[0] : 0,
                                            1 + l_m_total_blocks * l_n + l_m_blocks[0],
                                            LIBXSMM_AARCH64_SVE_REG_P1 );
      if ( 0 == l_iaddr ) {
        libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code,
                                                       LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                       i_gp_reg_mapping->gp_reg_a,
                                                       i_gp_reg_mapping->gp_reg_help_0,
                                                       i_gp_reg_mapping->gp_reg_a,
                                                       (long long)l_remainder_size * i_micro_kernel_config->datatype_size_in * l_k_pack_factor );
      }
    }
  }

  for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
    if ( 0 != l_iaddr ) {
      /* B column addresses from the unchanged B pointer (immediate offset or one add), no increment chain */
      const long long l_b_off = (long long)l_n * l_b_stride;
      const long long l_b_esize = ( LIBXSMM_AARCH64_INSTR_SVE_LD1RD_I_OFF == l_b_load_instr ) ? 8 : 4;
      if ( (l_b_off <= 63 * l_b_esize) && (0 == (l_b_off % l_b_esize)) ) {
        libxsmm_aarch64_instruction_sve_move( io_generated_code, l_b_load_instr, i_gp_reg_mapping->gp_reg_b, 0, (int)l_b_off, 0, 0 );
      } else {
        libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                       i_gp_reg_mapping->gp_reg_b, LIBXSMM_AARCH64_GP_REG_X12, LIBXSMM_AARCH64_GP_REG_X12, l_b_off );
        libxsmm_aarch64_instruction_sve_move( io_generated_code, l_b_load_instr, LIBXSMM_AARCH64_GP_REG_X12, 0, 0, 0, 0 );
      }
      if ( l_n == i_n_blocking - 1 ) {
        libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                       i_gp_reg_mapping->gp_reg_b, LIBXSMM_AARCH64_GP_REG_X12, i_gp_reg_mapping->gp_reg_b,
                                                       (long long)l_k_pack_factor * i_micro_kernel_config->datatype_size_in );
      }
    } else {
    /* bcasts on b */
    libxsmm_aarch64_instruction_sve_move( io_generated_code,
                                          l_b_load_instr,
                                          i_gp_reg_mapping->gp_reg_b,
                                          0,
                                          0,
                                          0,
                                          0 );
    if ( l_n != i_n_blocking - 1 ) {
      /* move on to next entry of B */
      libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code,
                                                     LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                     i_gp_reg_mapping->gp_reg_b,
                                                     LIBXSMM_AARCH64_GP_REG_X12,
                                                     i_gp_reg_mapping->gp_reg_b,
                                                     l_b_stride );
    }
    else {
      /* prepare for next call of kernel */
      libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code,
                                                     l_b_next_k_inst,
                                                     i_gp_reg_mapping->gp_reg_b,
                                                     LIBXSMM_AARCH64_GP_REG_X12,
                                                     i_gp_reg_mapping->gp_reg_b,
                                                     l_b_next_k );
    }
    }

    /* issue FMAs */
    if (l_is_a_bf16_flat > 0) {
      for ( l_m = 0; l_m < l_m_blocks[0]; l_m++ ) {
        libxsmm_aarch64_instruction_sve_compute( io_generated_code,
                                                 l_compute_instr,
                                                 1 + 2*l_m,
                                                 0,
                                                 (unsigned char)-1,
                                                 l_vec_reg_acc_start + 2 * l_m + (l_m_total_blocks * l_n),
                                                 (l_compute_is_pred > 0 ) ? LIBXSMM_AARCH64_SVE_REG_P0 : 0,
                                                 l_compute_type );
        libxsmm_aarch64_instruction_sve_compute( io_generated_code,
                                                 l_compute_instr,
                                                 1 + 2*l_m+1,
                                                 0,
                                                 (unsigned char)-1,
                                                 l_vec_reg_acc_start + (2 * l_m) + 1 + (l_m_total_blocks * l_n),
                                                 (l_compute_is_pred > 0 ) ? LIBXSMM_AARCH64_SVE_REG_P0 : 0,
                                                 l_compute_type );

      }
      if ( l_m_blocks[1] > 0 ) {
        libxsmm_aarch64_instruction_sve_compute( io_generated_code,
                                                 l_compute_instr,
                                                 1 + 2 * l_m_blocks[0],
                                                 0,
                                                 (unsigned char)-1,
                                                 l_vec_reg_acc_start + (l_m_total_blocks * l_n) + 2 * l_m_blocks[0],
                                                 (l_compute_is_pred > 0 ) ? LIBXSMM_AARCH64_SVE_REG_P3 : 0,
                                                 l_compute_type );

        if (l_remainder_size > i_micro_kernel_config->vector_length) {
          libxsmm_aarch64_instruction_sve_compute( io_generated_code,
                                                   l_compute_instr,
                                                   1 + 2 * l_m_blocks[0] + 1,
                                                   0,
                                                   (unsigned char)-1,
                                                   l_vec_reg_acc_start + (l_m_total_blocks * l_n) + 2 * l_m_blocks[0] + 1,
                                                   (l_compute_is_pred > 0 ) ? LIBXSMM_AARCH64_SVE_REG_P3 : 0,
                                                   l_compute_type );
        }
      }
    } else {
      for ( l_m = 0; l_m < l_m_blocks[0]; l_m++ ) {
        libxsmm_aarch64_instruction_sve_compute( io_generated_code,
                                                 l_compute_instr,
                                                 (l_flip_dot_src > 0) ? 0 : 1 + l_m,
                                                 (l_flip_dot_src > 0) ? 1 + l_m : 0,
                                                 (unsigned char)-1,
                                                 l_vec_reg_acc_start + l_m + (l_m_total_blocks * l_n),
                                                 (l_compute_is_pred > 0 ) ? LIBXSMM_AARCH64_SVE_REG_P0 : 0,
                                                 l_compute_type );
      }
      if ( l_m_blocks[1] > 0 ) {
        libxsmm_aarch64_instruction_sve_compute( io_generated_code,
                                                 l_compute_instr,
                                                 (l_flip_dot_src > 0) ? 0 : 1 + l_m_blocks[0],
                                                 (l_flip_dot_src > 0) ? 1 + l_m_blocks[0] : 0,
                                                 (unsigned char)-1,
                                                 l_vec_reg_acc_start + (l_m_total_blocks * l_n) + l_m_blocks[0],
                                                 (l_compute_is_pred > 0 ) ? LIBXSMM_AARCH64_SVE_REG_P1 : 0,
                                                 l_compute_type );
      }
    }
  }

  libxsmm_aarch64_instruction_alu_compute_shifted_reg( io_generated_code,
                                                       LIBXSMM_AARCH64_INSTR_GP_ADD_SR,
                                                       i_gp_reg_mapping->gp_reg_a,
                                                       i_gp_reg_mapping->gp_reg_help_0,
                                                       i_gp_reg_mapping->gp_reg_a,
                                                       0,
                                                       LIBXSMM_AARCH64_SHIFTMODE_LSL );
  if ( 0 != l_iaddr ) {
    /* the A loads used offsets: advance over the block */
    libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                   i_gp_reg_mapping->gp_reg_a, LIBXSMM_AARCH64_GP_REG_X12, i_gp_reg_mapping->gp_reg_a,
                                                   ((long long)l_m_blocks[0] * i_micro_kernel_config->vector_length + l_remainder_size) *
                                                   i_micro_kernel_config->datatype_size_in * l_k_pack_factor );
  }
}

/* one column of B (8 bytes for LD1RD, 16 bytes for LD1RQD) addressed from the unchanged B pointer */
LIBXSMM_API_INTERN
void libxsmm_generator_gemm_aarch64_mmla_load_b_col( libxsmm_generated_code* io_generated_code,
                                                     unsigned int            i_instr,
                                                     unsigned int            i_gp_reg_b,
                                                     unsigned int            i_gp_reg_tmp,
                                                     long long               i_offset,
                                                     unsigned int            i_vec_reg ) {
  const long long l_max = ( LIBXSMM_AARCH64_INSTR_SVE_LD1RD_I_OFF == i_instr ) ? 63 * 8 : 7 * 16;
  const long long l_align = ( LIBXSMM_AARCH64_INSTR_SVE_LD1RD_I_OFF == i_instr ) ? 8 : 16;
  if ( (i_offset <= l_max) && (0 == (i_offset % l_align)) ) {
    libxsmm_aarch64_instruction_sve_move( io_generated_code, i_instr, i_gp_reg_b, 0, (int)i_offset, i_vec_reg, 0 );
  } else {
    libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                   i_gp_reg_b, i_gp_reg_tmp, i_gp_reg_tmp, i_offset );
    libxsmm_aarch64_instruction_sve_move( io_generated_code, i_instr, i_gp_reg_tmp, 0, 0, i_vec_reg, 0 );
  }
}

/* B of the MMLA kernel without pointer increment chains: column pairs interleaved per 128-bit segment,
   two K blocks from one 16-byte load per column (TRN1/TRN2), then B advances by the K blocks */
LIBXSMM_API_INTERN
void libxsmm_generator_gemm_aarch64_mmla_load_b_iaddr( libxsmm_generated_code*       io_generated_code,
                                                       const libxsmm_gp_reg_mapping* i_gp_reg_mapping,
                                                       unsigned int                  i_n_blocking,
                                                       unsigned int                  i_k_blocks,
                                                       long long                     i_b_stride,
                                                       const unsigned int*           i_vr_b,
                                                       const unsigned int*           i_vr_tmp ) {
  const unsigned int l_instr = ( i_k_blocks > 1 ) ? LIBXSMM_AARCH64_INSTR_SVE_LD1RQD_I_OFF : LIBXSMM_AARCH64_INSTR_SVE_LD1RD_I_OFF;
  const unsigned int l_n_pairs = (i_n_blocking + 1) / 2;
  unsigned int l_n;
  for ( l_n = 0; l_n < l_n_pairs; l_n++ ) {
    libxsmm_generator_gemm_aarch64_mmla_load_b_col( io_generated_code, l_instr, i_gp_reg_mapping->gp_reg_b, LIBXSMM_AARCH64_GP_REG_X12,
                                                    (long long)(2 * l_n) * i_b_stride, i_vr_tmp[0] );
    if ( 2 * l_n + 1 < i_n_blocking ) {
      libxsmm_generator_gemm_aarch64_mmla_load_b_col( io_generated_code, l_instr, i_gp_reg_mapping->gp_reg_b, LIBXSMM_AARCH64_GP_REG_X15,
                                                      (long long)(2 * l_n + 1) * i_b_stride, i_vr_tmp[1] );
    } else {
      libxsmm_aarch64_instruction_sve_compute( io_generated_code, LIBXSMM_AARCH64_INSTR_SVE_EOR_V,
                                               i_vr_tmp[1], i_vr_tmp[1], 0, i_vr_tmp[1], 0, LIBXSMM_AARCH64_SVE_TYPE_S );
    }
    if ( i_k_blocks > 1 ) {
      libxsmm_aarch64_instruction_sve_compute( io_generated_code, LIBXSMM_AARCH64_INSTR_SVE_TRN1_V, i_vr_tmp[0], i_vr_tmp[1], 0,
                                               i_vr_b[2 * l_n], LIBXSMM_AARCH64_SVE_REG_UNDEF, LIBXSMM_AARCH64_SVE_TYPE_D );
      libxsmm_aarch64_instruction_sve_compute( io_generated_code, LIBXSMM_AARCH64_INSTR_SVE_TRN2_V, i_vr_tmp[0], i_vr_tmp[1], 0,
                                               i_vr_b[2 * l_n + 1], LIBXSMM_AARCH64_SVE_REG_UNDEF, LIBXSMM_AARCH64_SVE_TYPE_D );
    } else {
      libxsmm_aarch64_instruction_sve_compute( io_generated_code, LIBXSMM_AARCH64_INSTR_SVE_ZIP1_V, i_vr_tmp[0], i_vr_tmp[1], 0,
                                               i_vr_b[2 * l_n], LIBXSMM_AARCH64_SVE_REG_UNDEF, LIBXSMM_AARCH64_SVE_TYPE_D );
    }
  }
  libxsmm_aarch64_instruction_alu_compute_imm12( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_I,
                                                 i_gp_reg_mapping->gp_reg_b, i_gp_reg_mapping->gp_reg_b, 8 * i_k_blocks, 0 );
}

LIBXSMM_API_INTERN
unsigned int libxsmm_generator_gemm_aarch64_bfmmla_iaddr( unsigned int i_arch ) {
  /* Neoverse V2 erratum 4442141 (BFMMLA consumes corrupted registers unless firmware sets CPUACTLR3_EL1[23]): Grace (r0p0)
     fails in 1 of 8 calls with independent B loads, 1 in 20k-200k with the historic chains; Graviton4 (r0p1) is clean */
  const unsigned int l_midr = libxsmm_cpuid_arm_midr();
  return ( (i_arch == LIBXSMM_AARCH64_SVE256) || (i_arch == LIBXSMM_AARCH64_NEOV1) ||
           (((i_arch == LIBXSMM_AARCH64_SVE128) || (i_arch == LIBXSMM_AARCH64_NEOV2)) && (0 != l_midr) && (0x410FD4F0 != l_midr)) ) ? 1 : 0;
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_aarch64_microkernel_sve_mmla( libxsmm_generated_code*            io_generated_code,
                                                          const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                          const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                          const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                          const unsigned int                 i_m_blocking,
                                                          const unsigned int                 i_n_blocking,
                                                          const unsigned int                 i_k_index ) {
  unsigned int l_m_blocks = 0;
  unsigned int l_m_blocks_remainder = 0;
  unsigned int l_m_remainder = 0;
  unsigned int l_n_blocks = 0;
  unsigned int l_k_blocks = 2;
  unsigned int l_n = 0;
  unsigned int l_m = 0;
  unsigned int l_k = 0;

  /* operate on four 2x4 blocks at a time */
  unsigned int l_a_stride = (io_generated_code->arch == LIBXSMM_AARCH64_SVE256 || io_generated_code->arch == LIBXSMM_AARCH64_NEOV1 ) ? 64 : 32;
  unsigned int l_b_vnnit = ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_B) > 0 &&  (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0) ? 1 : 0;
  unsigned int l_b_stride = (l_b_vnnit == 0) ? i_xgemm_desc->ldb * i_micro_kernel_config->datatype_size_in : 2 * 4 * i_micro_kernel_config->datatype_size_in;

  /* gpr for k+4 (BFMMLA) and k+8 (int8) addresses when loading B */
  unsigned int l_gpr_b_k = LIBXSMM_AARCH64_GP_REG_X12;

  /* predicate register which is true in all relevant bits */
  unsigned int l_pr_all = 0;
  unsigned int l_pr_masked_a = 3;

  /* vector registers holding B's values in MMLA form */
  unsigned int l_vr_b[14] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13};

  /* vector registers used as scratch for zips */
  unsigned int l_vr_zip[2] = {6, 7};

  /* vector registers holding A's values */
  unsigned int l_vr_a[2] = {6, 7};

  /* accumulator of A register pair m and column pair n: l_c_base + l_c_stride * n + 2 * m (historic map: 8, 8) */
  unsigned int l_c_base = 8, l_c_stride = 8;

  unsigned int l_iaddr = 0;
  unsigned int l_gpr_a = 0;
  int l_a_off = 0;

  /* flips the src registers in the MMLA instructions; require for signed-unsigned / unsigned-signed i8 switch */
  char l_flip_mmla_src = 0;

  /* select instructions */
  unsigned int l_instr_mmla = 0;

  unsigned int l_k_blocking = 0;

  LIBXSMM_UNUSED(i_k_index);

  if((io_generated_code->arch == LIBXSMM_AARCH64_SVE256) || (io_generated_code->arch == LIBXSMM_AARCH64_NEOV1) ){
    l_m_blocks = i_m_blocking / 8;
    l_m_blocks_remainder = (i_m_blocking % 8 == 0) ? 0 : 1;
    l_m_remainder = i_m_blocking % 8;
  } else {
    l_m_blocks = i_m_blocking / 4;
    l_m_blocks_remainder = (i_m_blocking % 4 == 0) ? 0 : 1;
    l_m_remainder = i_m_blocking % 4;
  }
  l_n_blocks = (i_n_blocking + 1) / 2;
  libxsmm_generator_mmla_c_regs_aarch64_sve( i_micro_kernel_config, l_m_blocks + l_m_blocks_remainder, l_n_blocks, &l_c_base, &l_c_stride );
  if ( 8 != l_c_base ) {
    /* packed map: B in 0..2*pairs-1, A (zip scratch) right below the accumulators */
    l_vr_a[0] = l_vr_zip[0] = l_c_base - 2;
    l_vr_a[1] = l_vr_zip[1] = l_c_base - 1;
  }
  /* planner's code: A with MUL VL offsets (two vectors per unit, at most 4 units), B from the unchanged pointer */
  if ( (LIBXSMM_AARCH64_RB_LAYOUT_MMLA_PACK == i_micro_kernel_config->rb_layout) && (0 == l_b_vnnit) &&
       (l_m_blocks + l_m_blocks_remainder <= 4) &&
       ((LIBXSMM_DATATYPE_BF16 != LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) ||
        (0 != libxsmm_generator_gemm_aarch64_bfmmla_iaddr( io_generated_code->arch ))) ) {
    l_iaddr = 1;
  }

  if ( LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) ) {
    l_instr_mmla = LIBXSMM_AARCH64_INSTR_SVE_BFMMLA_V;
    if ((i_xgemm_desc->k % 8 == 0) && ((io_generated_code->arch == LIBXSMM_AARCH64_SVE256) || (io_generated_code->arch == LIBXSMM_AARCH64_NEOV1)) ) {
      l_k_blocking = 8;
    } else {
      l_k_blocking = 4;
    }
    l_k_blocks = l_k_blocking / 4;
  } else if ( LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) ) {
    if ( (LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) > 0) && (LIBXSMM_GEMM_GETENUM_B_UNSIGNED(i_xgemm_desc->datatype) > 0) ) {
      l_instr_mmla = LIBXSMM_AARCH64_INSTR_SVE_UMMLA_V;
    } else if ( (LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) == 0) && (LIBXSMM_GEMM_GETENUM_B_UNSIGNED(i_xgemm_desc->datatype) > 0) ) {
      l_instr_mmla = LIBXSMM_AARCH64_INSTR_SVE_USMMLA_V;
    } else if ( (LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) > 0) && (LIBXSMM_GEMM_GETENUM_B_UNSIGNED(i_xgemm_desc->datatype) == 0) ) {
      l_instr_mmla = LIBXSMM_AARCH64_INSTR_SVE_USMMLA_V;
      l_flip_mmla_src = 1;
    } else {
      l_instr_mmla = LIBXSMM_AARCH64_INSTR_SVE_SMMLA_V;
    }
    if ((i_xgemm_desc->k % 16 == 0) && ((io_generated_code->arch == LIBXSMM_AARCH64_SVE256) || (io_generated_code->arch == LIBXSMM_AARCH64_NEOV1))) {
      l_k_blocking = 16;
    } else {
      l_k_blocking = 8;
    }
    l_k_blocks = l_k_blocking / 8;
  } else {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_UNSUP_DATATYPE );
    return;
  }

  if ( 0 != l_iaddr ) {
    libxsmm_generator_gemm_aarch64_mmla_load_b_iaddr( io_generated_code, i_gp_reg_mapping, i_n_blocking, l_k_blocks, l_b_stride, l_vr_b, l_vr_zip );
    if ( l_k_blocks > 1 ) {
      libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_META_ADD, i_gp_reg_mapping->gp_reg_a,
                                                     LIBXSMM_AARCH64_GP_REG_X14, LIBXSMM_AARCH64_GP_REG_X14, (long long)i_xgemm_desc->lda * 8 );
    }
  }

  /* load B */
  if ( (0 == l_iaddr) && (l_k_blocks > 1) ) {
    if (l_b_vnnit > 0) {
      libxsmm_aarch64_instruction_alu_compute_imm12( io_generated_code,
                                                     LIBXSMM_AARCH64_INSTR_GP_ADD_I,
                                                     i_gp_reg_mapping->gp_reg_b,
                                                     l_gpr_b_k,
                                                     i_xgemm_desc->ldb * 8,
                                                     0 );
    } else {
      libxsmm_aarch64_instruction_alu_compute_imm12( io_generated_code,
                                                     LIBXSMM_AARCH64_INSTR_GP_ADD_I,
                                                     i_gp_reg_mapping->gp_reg_b,
                                                     l_gpr_b_k,
                                                     8,
                                                     0 );
    }
  }

  for ( l_n = 0; (0 == l_iaddr) && (l_n < l_n_blocks); l_n++ ) {
    /* load k */
    if (l_b_vnnit > 0) {
      if ((i_n_blocking % 2 == 1) && (l_n == l_n_blocks-1)) {
        libxsmm_aarch64_instruction_sve_move( io_generated_code,
                                              LIBXSMM_AARCH64_INSTR_SVE_LD1RD_I_OFF,
                                              i_gp_reg_mapping->gp_reg_b,
                                              0,
                                              0,
                                              l_vr_zip[0],
                                              l_pr_all );
        libxsmm_aarch64_instruction_sve_compute( io_generated_code, LIBXSMM_AARCH64_INSTR_SVE_EOR_V,
            l_vr_zip[1], l_vr_zip[1], 0, l_vr_zip[1], 0, LIBXSMM_AARCH64_SVE_TYPE_S );
        libxsmm_aarch64_instruction_sve_compute( io_generated_code,
                                                 LIBXSMM_AARCH64_INSTR_SVE_ZIP1_V ,
                                                 l_vr_zip[0],
                                                 l_vr_zip[1],
                                                 0,
                                                 l_vr_b[2*l_n + 0],
                                                 LIBXSMM_AARCH64_SVE_REG_UNDEF,
                                                 LIBXSMM_AARCH64_SVE_TYPE_D );
      } else {
        libxsmm_aarch64_instruction_sve_move( io_generated_code,
                                              LIBXSMM_AARCH64_INSTR_SVE_LD1RQD_I_OFF,
                                              i_gp_reg_mapping->gp_reg_b,
                                              0,
                                              0,
                                              l_vr_b[2*l_n + 0],
                                              l_pr_all );
      }
      if ( l_n+1 != l_n_blocks ) {
        libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code,
                                                       LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                       i_gp_reg_mapping->gp_reg_b,
                                                       i_gp_reg_mapping->gp_reg_help_0,
                                                       i_gp_reg_mapping->gp_reg_b,
                                                       l_b_stride );
      } else {
        libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code,
                                                       LIBXSMM_AARCH64_INSTR_GP_META_SUB,
                                                       i_gp_reg_mapping->gp_reg_b,
                                                       i_gp_reg_mapping->gp_reg_help_0,
                                                       i_gp_reg_mapping->gp_reg_b,
                                                       ((long long)l_n_blocks-1)*l_b_stride - (long long)l_k_blocks * 8 * i_xgemm_desc->ldb );
      }
    } else {
      libxsmm_aarch64_instruction_sve_move( io_generated_code,
                                            LIBXSMM_AARCH64_INSTR_SVE_LD1RD_I_OFF,
                                            i_gp_reg_mapping->gp_reg_b,
                                            0,
                                            0,
                                            l_vr_zip[0],
                                            l_pr_all );
      libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code,
                                                     LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                     i_gp_reg_mapping->gp_reg_b,
                                                     i_gp_reg_mapping->gp_reg_help_0,
                                                     i_gp_reg_mapping->gp_reg_b,
                                                     l_b_stride);
      if ((i_n_blocking % 2 == 1) && (l_n == l_n_blocks-1)) {
        libxsmm_aarch64_instruction_sve_compute( io_generated_code, LIBXSMM_AARCH64_INSTR_SVE_EOR_V,
            l_vr_zip[1], l_vr_zip[1], 0, l_vr_zip[1], 0, LIBXSMM_AARCH64_SVE_TYPE_S );
      } else {
        libxsmm_aarch64_instruction_sve_move( io_generated_code,
                                              LIBXSMM_AARCH64_INSTR_SVE_LD1RD_I_OFF,
                                              i_gp_reg_mapping->gp_reg_b,
                                              0,
                                              0,
                                              l_vr_zip[1],
                                              l_pr_all );
      }
      if ( l_n+1 != l_n_blocks ) {
        libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code,
                                                       LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                       i_gp_reg_mapping->gp_reg_b,
                                                       i_gp_reg_mapping->gp_reg_help_0,
                                                       i_gp_reg_mapping->gp_reg_b,
                                                       l_b_stride );
      } else {
        libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code,
                                                       LIBXSMM_AARCH64_INSTR_GP_META_SUB,
                                                       i_gp_reg_mapping->gp_reg_b,
                                                       i_gp_reg_mapping->gp_reg_help_0,
                                                       i_gp_reg_mapping->gp_reg_b,
                                                       ((long long)l_n_blocks-1)*l_b_stride*2 + l_b_stride - (long long)l_k_blocks * 8 );
      }
      libxsmm_aarch64_instruction_sve_compute( io_generated_code,
                                               LIBXSMM_AARCH64_INSTR_SVE_ZIP1_V ,
                                               l_vr_zip[0],
                                               l_vr_zip[1],
                                               0,
                                               l_vr_b[2*l_n + 0],
                                               LIBXSMM_AARCH64_SVE_REG_UNDEF,
                                               LIBXSMM_AARCH64_SVE_TYPE_D );
    }

    /* load k + 8 bytes */
    if (l_k_blocks > 1) {
      if (l_b_vnnit > 0) {
        if ((i_n_blocking % 2 == 1) && (l_n == l_n_blocks-1)) {
          libxsmm_aarch64_instruction_sve_move( io_generated_code,
                                                LIBXSMM_AARCH64_INSTR_SVE_LD1RD_I_OFF,
                                                l_gpr_b_k,
                                                0,
                                                0,
                                                l_vr_zip[0],
                                                l_pr_all );
          libxsmm_aarch64_instruction_sve_compute( io_generated_code, LIBXSMM_AARCH64_INSTR_SVE_EOR_V,
              l_vr_zip[1], l_vr_zip[1], 0, l_vr_zip[1], 0, LIBXSMM_AARCH64_SVE_TYPE_S );
          libxsmm_aarch64_instruction_sve_compute( io_generated_code,
                                                   LIBXSMM_AARCH64_INSTR_SVE_ZIP1_V ,
                                                   l_vr_zip[0],
                                                   l_vr_zip[1],
                                                   0,
                                                   l_vr_b[2*l_n + 1],
                                                   LIBXSMM_AARCH64_SVE_REG_UNDEF,
                                                   LIBXSMM_AARCH64_SVE_TYPE_D );
        } else {
          libxsmm_aarch64_instruction_sve_move( io_generated_code,
                                                LIBXSMM_AARCH64_INSTR_SVE_LD1RQD_I_OFF,
                                                l_gpr_b_k,
                                                0,
                                                0,
                                                l_vr_b[2*l_n + 1],
                                                l_pr_all );
        }
        if ( l_n+1 != l_n_blocks ) {
          libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code,
                                                         LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                         l_gpr_b_k,
                                                         i_gp_reg_mapping->gp_reg_help_0,
                                                         l_gpr_b_k,
                                                         l_b_stride );
        }
      } else {
        libxsmm_aarch64_instruction_sve_move( io_generated_code,
                                              LIBXSMM_AARCH64_INSTR_SVE_LD1RD_I_OFF,
                                              l_gpr_b_k,
                                              0,
                                              0,
                                              l_vr_zip[0],
                                              l_pr_all );
        libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code,
                                                       LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                       l_gpr_b_k,
                                                       i_gp_reg_mapping->gp_reg_help_0,
                                                       l_gpr_b_k,
                                                       l_b_stride );

        if ((i_n_blocking % 2 == 1) && (l_n == l_n_blocks-1)) {
          libxsmm_aarch64_instruction_sve_compute( io_generated_code, LIBXSMM_AARCH64_INSTR_SVE_EOR_V,
              l_vr_zip[1], l_vr_zip[1], 0, l_vr_zip[1], 0, LIBXSMM_AARCH64_SVE_TYPE_S );
        } else {
          libxsmm_aarch64_instruction_sve_move( io_generated_code,
                                                LIBXSMM_AARCH64_INSTR_SVE_LD1RD_I_OFF,
                                                l_gpr_b_k,
                                                0,
                                                0,
                                                l_vr_zip[1],
                                                l_pr_all );
        }
        if ( l_n+1 != l_n_blocks ) {
          libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code,
                                                         LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                         l_gpr_b_k,
                                                         i_gp_reg_mapping->gp_reg_help_0,
                                                         l_gpr_b_k,
                                                         l_b_stride );
        }
        libxsmm_aarch64_instruction_sve_compute( io_generated_code,
                                                 LIBXSMM_AARCH64_INSTR_SVE_ZIP1_V ,
                                                 l_vr_zip[0],
                                                 l_vr_zip[1],
                                                 0,
                                                 l_vr_b[2*l_n + 1],
                                                 LIBXSMM_AARCH64_SVE_REG_UNDEF,
                                                 LIBXSMM_AARCH64_SVE_TYPE_D );
      }
    }
  }

  for ( l_k = 0; l_k < l_k_blocks; l_k++ ) {
    for ( l_m = 0; l_m < l_m_blocks + l_m_blocks_remainder; l_m++ ) {
      l_gpr_a = ( (0 != l_iaddr) && (l_k > 0) ) ? LIBXSMM_AARCH64_GP_REG_X14 : i_gp_reg_mapping->gp_reg_a;
      l_a_off = ( 0 != l_iaddr ) ? (int)(2 * l_m) : 0;
      /* load A */
      if ((l_m <= l_m_blocks - 1) && (l_m_blocks > 0)) {
        libxsmm_aarch64_instruction_sve_move( io_generated_code,
                                              LIBXSMM_AARCH64_INSTR_SVE_LD1D_I_OFF,
                                              l_gpr_a,
                                              0,
                                              l_a_off, /* TODO (MMLA): defaults to mul vl offset, function encoding? */
                                              l_vr_a[0],
                                              l_pr_all );

        libxsmm_aarch64_instruction_sve_move( io_generated_code,
                                              LIBXSMM_AARCH64_INSTR_SVE_LD1D_I_OFF,
                                              l_gpr_a,
                                              0,
                                              l_a_off + 1, /* TODO (MMLA): defaults to mul vl offset, function encoding? */
                                              l_vr_a[1],
                                              l_pr_all );

        if ( 0 == l_iaddr ) {
          libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code,
                                                         LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                         i_gp_reg_mapping->gp_reg_a,
                                                         i_gp_reg_mapping->gp_reg_help_0,
                                                         i_gp_reg_mapping->gp_reg_a,
                                                         l_a_stride );
        }
      } else {
        if (l_m_remainder >= (((io_generated_code->arch == LIBXSMM_AARCH64_SVE256) || (io_generated_code->arch == LIBXSMM_AARCH64_NEOV1)) ? 4 : 2)) {
          libxsmm_aarch64_instruction_sve_move( io_generated_code,
                                                LIBXSMM_AARCH64_INSTR_SVE_LD1D_I_OFF,
                                                l_gpr_a,
                                                0,
                                                l_a_off, /* TODO (MMLA): defaults to mul vl offset, function encoding? */
                                                l_vr_a[0],
                                                l_pr_all );
          if (l_m_remainder > (((io_generated_code->arch == LIBXSMM_AARCH64_SVE256) || (io_generated_code->arch == LIBXSMM_AARCH64_NEOV1)) ? 4 : 2)) {
            libxsmm_aarch64_instruction_sve_move( io_generated_code,
                                                  LIBXSMM_AARCH64_INSTR_SVE_LD1D_I_OFF,
                                                  l_gpr_a,
                                                  0,
                                                  l_a_off + 1, /* TODO (MMLA): defaults to mul vl offset, function encoding? */
                                                  l_vr_a[1],
                                                  l_pr_masked_a );
          }
        } else {
          libxsmm_aarch64_instruction_sve_move( io_generated_code,
                                                LIBXSMM_AARCH64_INSTR_SVE_LD1D_I_OFF,
                                                l_gpr_a,
                                                0,
                                                l_a_off, /* TODO (MMLA): defaults to mul vl offset, function encoding? */
                                                l_vr_a[0],
                                                l_pr_masked_a );
        }
        if ( 0 == l_iaddr ) {
          libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code,
                                                         LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                         i_gp_reg_mapping->gp_reg_a,
                                                         i_gp_reg_mapping->gp_reg_help_0,
                                                         i_gp_reg_mapping->gp_reg_a,
                                                         (long long)l_m_remainder * 8 );
        }
      }

      /* MMLA compute */
      for ( l_n = 0; l_n < l_n_blocks; l_n++ ) {
        libxsmm_aarch64_instruction_sve_compute( io_generated_code,
                                                 l_instr_mmla ,
                                                 (l_flip_mmla_src == 0 ) ? l_vr_b[2*l_n+l_k] : l_vr_a[0],
                                                 (l_flip_mmla_src == 0 ) ? l_vr_a[0]         : l_vr_b[2*l_n+l_k],
                                                 0,
                                                 l_c_base + l_c_stride*l_n + 2*l_m,
                                                 LIBXSMM_AARCH64_SVE_REG_UNDEF,
                                                 (libxsmm_aarch64_sve_type)0 );
        if (((l_m <= l_m_blocks - 1) && (l_m_blocks > 0))  || (l_m_remainder > (((io_generated_code->arch == LIBXSMM_AARCH64_SVE256) || (io_generated_code->arch == LIBXSMM_AARCH64_NEOV1)) ? 4 : 2))) {
          libxsmm_aarch64_instruction_sve_compute( io_generated_code,
                                                   l_instr_mmla ,
                                                   (l_flip_mmla_src == 0 ) ? l_vr_b[2*l_n+l_k] : l_vr_a[1],
                                                   (l_flip_mmla_src == 0 ) ? l_vr_a[1]         : l_vr_b[2*l_n+l_k],
                                                   0,
                                                   l_c_base + l_c_stride*l_n + 2*l_m + 1,
                                                   LIBXSMM_AARCH64_SVE_REG_UNDEF,
                                                   (libxsmm_aarch64_sve_type)0 );
        }
      }
    }
    if ( (0 == l_iaddr) && (i_m_blocking != i_xgemm_desc->lda) ) {
      /* each per-instruction matrix has 16 bytes (*16) and two rows (/2); thus scale by 8 */
      libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code,
                                                     LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                     i_gp_reg_mapping->gp_reg_a,
                                                     i_gp_reg_mapping->gp_reg_help_0,
                                                     i_gp_reg_mapping->gp_reg_a,
                                                     ((long long)i_xgemm_desc->lda - i_m_blocking)*8 );
    }
  }
  if ( 0 != l_iaddr ) {
    libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_META_ADD, i_gp_reg_mapping->gp_reg_a,
                                                   i_gp_reg_mapping->gp_reg_help_0, i_gp_reg_mapping->gp_reg_a,
                                                   (long long)l_k_blocks * i_xgemm_desc->lda * 8 );
  }
}

LIBXSMM_API_INTERN
unsigned int libxsmm_generator_gemm_aarch64_asimd_i8dot_emu( const unsigned int             i_arch,
                                                             const libxsmm_gemm_descriptor* i_xgemm_desc ) {
  const int l_a_unsigned = (LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) > 0) ? 1 : 0;
  const int l_b_unsigned = (LIBXSMM_GEMM_GETENUM_B_UNSIGNED(i_xgemm_desc->datatype) > 0) ? 1 : 0;
  if ( (l_a_unsigned == l_b_unsigned) || (libxsmm_generator_aarch64_asimd_has_i8mm( i_arch ) > 0) ) {
    return 0;
  }
  return (l_a_unsigned > 0) ? 1 : 2;
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_aarch64_microkernel_asimd_i8dot( libxsmm_generated_code*            io_generated_code,
                                                             const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                             const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                             const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                             const unsigned int                 i_m_blocking,
                                                             const unsigned int                 i_n_blocking,
                                                             const unsigned int                 i_k_index ) {
  const unsigned int l_m_full = i_m_blocking / 4;
  const unsigned int l_m_rem = i_m_blocking % 4;
  const unsigned int l_m_total = l_m_full + ((l_m_rem > 0) ? 1 : 0);
  const unsigned int l_vr_b = 0;
  const unsigned int l_vr_a = 1;
  const unsigned int l_vr_c80 = 1 + l_m_total;
  const unsigned int l_vr_t = 2 + l_m_total;
  const unsigned int l_vec_reg_acc_start = i_micro_kernel_config->vector_reg_count - (i_n_blocking * l_m_total);
  const int l_a_unsigned = (LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) > 0) ? 1 : 0;
  const int l_b_unsigned = (LIBXSMM_GEMM_GETENUM_B_UNSIGNED(i_xgemm_desc->datatype) > 0) ? 1 : 0;
  const unsigned int l_emu = libxsmm_generator_gemm_aarch64_asimd_i8dot_emu( io_generated_code->arch, i_xgemm_desc );
  unsigned int l_instr = LIBXSMM_AARCH64_INSTR_ASIMD_SDOT_V;
  /* USDOT takes the unsigned operand in src0 */
  unsigned int l_b_is_src0 = 0;
  unsigned int l_m = 0;
  unsigned int l_n = 0;

  LIBXSMM_UNUSED(i_k_index);

  if ( l_emu == 0 ) {
    if ( (l_a_unsigned > 0) && (l_b_unsigned > 0) ) {
      l_instr = LIBXSMM_AARCH64_INSTR_ASIMD_UDOT_V;
    } else if ( l_a_unsigned != l_b_unsigned ) {
      l_instr = LIBXSMM_AARCH64_INSTR_ASIMD_USDOT_V;
      l_b_is_src0 = (l_b_unsigned > 0) ? 1 : 0;
    }
  }

  /* load A: one k-quad for i_m_blocking columns, a 3-remainder is packed as D + S[2] */
  for ( l_m = 0; l_m < l_m_full; l_m++ ) {
    libxsmm_aarch64_instruction_asimd_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LDR_I_POST,
                                            i_gp_reg_mapping->gp_reg_a, LIBXSMM_AARCH64_GP_REG_UNDEF, 16,
                                            l_vr_a + l_m, LIBXSMM_AARCH64_ASIMD_WIDTH_Q );
  }
  if ( l_m_rem >= 2 ) {
    libxsmm_aarch64_instruction_asimd_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LDR_I_POST,
                                            i_gp_reg_mapping->gp_reg_a, LIBXSMM_AARCH64_GP_REG_UNDEF, 8,
                                            l_vr_a + l_m_full, LIBXSMM_AARCH64_ASIMD_WIDTH_D );
    if ( l_m_rem == 3 ) {
      libxsmm_aarch64_instruction_asimd_r_move_index( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LD1_INDEX,
                                                      i_gp_reg_mapping->gp_reg_a, l_vr_a + l_m_full, 2 );
      libxsmm_aarch64_instruction_alu_compute_imm12( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_I,
                                                     i_gp_reg_mapping->gp_reg_a, i_gp_reg_mapping->gp_reg_a, 4, 0 );
    }
  } else if ( l_m_rem == 1 ) {
    libxsmm_aarch64_instruction_asimd_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LDR_I_POST,
                                            i_gp_reg_mapping->gp_reg_a, LIBXSMM_AARCH64_GP_REG_UNDEF, 4,
                                            l_vr_a + l_m_full, LIBXSMM_AARCH64_ASIMD_WIDTH_S );
  }
  libxsmm_aarch64_instruction_alu_compute_shifted_reg( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_SR,
                                                       i_gp_reg_mapping->gp_reg_a, i_gp_reg_mapping->gp_reg_help_0, i_gp_reg_mapping->gp_reg_a,
                                                       0, LIBXSMM_AARCH64_SHIFTMODE_LSL );

  /* unsigned A as signed: a = (a ^ 0x80) + 128 */
  if ( l_emu == 1 ) {
    for ( l_m = 0; l_m < l_m_total; l_m++ ) {
      libxsmm_aarch64_instruction_asimd_compute( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_EOR_V,
                                                 l_vr_a + l_m, l_vr_c80, 0, l_vr_a + l_m, LIBXSMM_AARCH64_ASIMD_TUPLETYPE_16B );
    }
  }

  /* walk the B columns (ld in help_2), each k-quad broadcast to all lanes; planner variant: every column address
     from the unchanged B pointer instead of a post-increment chain */
  if ( LIBXSMM_AARCH64_RB_LAYOUT_IADDR != i_micro_kernel_config->rb_layout ) {
    libxsmm_aarch64_instruction_alu_compute_imm12( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_I,
                                                   i_gp_reg_mapping->gp_reg_b, i_gp_reg_mapping->gp_reg_help_1, 0, 0 );
  }
  for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
    if ( LIBXSMM_AARCH64_RB_LAYOUT_IADDR == i_micro_kernel_config->rb_layout ) {
      if ( 0 != l_n ) {
        libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_META_ADD, i_gp_reg_mapping->gp_reg_b,
                                                       i_gp_reg_mapping->gp_reg_help_1, i_gp_reg_mapping->gp_reg_help_1,
                                                       (long long)l_n * i_xgemm_desc->ldb * i_micro_kernel_config->datatype_size_in );
      }
      libxsmm_aarch64_instruction_asimd_struct_r_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LD1R,
                                                       (0 != l_n) ? i_gp_reg_mapping->gp_reg_help_1 : i_gp_reg_mapping->gp_reg_b,
                                                       LIBXSMM_AARCH64_GP_REG_UNDEF, l_vr_b, LIBXSMM_AARCH64_ASIMD_TUPLETYPE_4S );
    } else if ( l_n + 1 < i_n_blocking ) {
      libxsmm_aarch64_instruction_asimd_struct_r_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LD1R_R_POST,
                                                       i_gp_reg_mapping->gp_reg_help_1, i_gp_reg_mapping->gp_reg_help_2, l_vr_b,
                                                       LIBXSMM_AARCH64_ASIMD_TUPLETYPE_4S );
    } else {
      libxsmm_aarch64_instruction_asimd_struct_r_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LD1R,
                                                       i_gp_reg_mapping->gp_reg_help_1, LIBXSMM_AARCH64_GP_REG_UNDEF, l_vr_b,
                                                       LIBXSMM_AARCH64_ASIMD_TUPLETYPE_4S );
    }
    if ( l_emu == 2 ) {
      libxsmm_aarch64_instruction_asimd_compute( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_EOR_V,
                                                 l_vr_b, l_vr_c80, 0, l_vr_b, LIBXSMM_AARCH64_ASIMD_TUPLETYPE_16B );
    }
    for ( l_m = 0; l_m < l_m_total; l_m++ ) {
      libxsmm_aarch64_instruction_asimd_compute( io_generated_code, l_instr,
                                                 (l_b_is_src0 > 0) ? l_vr_b : l_vr_a + l_m,
                                                 (l_b_is_src0 > 0) ? l_vr_a + l_m : l_vr_b, 0,
                                                 l_vec_reg_acc_start + l_m + (l_m_total * l_n), LIBXSMM_AARCH64_ASIMD_TUPLETYPE_16B );
    }
    /* + 128 * sum(b) = - SDOT(0x80, b) */
    if ( l_emu == 1 ) {
      libxsmm_aarch64_instruction_asimd_compute( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_EOR_V,
                                                 l_vr_t, l_vr_t, 0, l_vr_t, LIBXSMM_AARCH64_ASIMD_TUPLETYPE_16B );
      libxsmm_aarch64_instruction_asimd_compute( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_SDOT_V,
                                                 l_vr_c80, l_vr_b, 0, l_vr_t, LIBXSMM_AARCH64_ASIMD_TUPLETYPE_16B );
      for ( l_m = 0; l_m < l_m_total; l_m++ ) {
        libxsmm_aarch64_instruction_asimd_compute( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_SUB_V,
                                                   l_vec_reg_acc_start + l_m + (l_m_total * l_n), l_vr_t, 0,
                                                   l_vec_reg_acc_start + l_m + (l_m_total * l_n), LIBXSMM_AARCH64_ASIMD_TUPLETYPE_4S );
      }
    }
  }
  /* + 128 * sum(a) = - SDOT(a, 0x80) */
  if ( l_emu == 2 ) {
    for ( l_m = 0; l_m < l_m_total; l_m++ ) {
      libxsmm_aarch64_instruction_asimd_compute( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_EOR_V,
                                                 l_vr_t, l_vr_t, 0, l_vr_t, LIBXSMM_AARCH64_ASIMD_TUPLETYPE_16B );
      libxsmm_aarch64_instruction_asimd_compute( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_SDOT_V,
                                                 l_vr_a + l_m, l_vr_c80, 0, l_vr_t, LIBXSMM_AARCH64_ASIMD_TUPLETYPE_16B );
      for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
        libxsmm_aarch64_instruction_asimd_compute( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_SUB_V,
                                                   l_vec_reg_acc_start + l_m + (l_m_total * l_n), l_vr_t, 0,
                                                   l_vec_reg_acc_start + l_m + (l_m_total * l_n), LIBXSMM_AARCH64_ASIMD_TUPLETYPE_4S );
      }
    }
  }
  /* next k-quad of B */
  libxsmm_aarch64_instruction_alu_compute_imm12( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_I,
                                                 i_gp_reg_mapping->gp_reg_b, i_gp_reg_mapping->gp_reg_b, 4, 0 );
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_aarch64_asimd_i32f32_scale_2dregblock( libxsmm_generated_code* io_generated_code,
                                                                   const unsigned int      i_gp_reg_c,
                                                                   const unsigned int      i_gp_reg_ptr,
                                                                   const unsigned int      i_gp_reg_scratch,
                                                                   const unsigned int      i_gp_reg_scf,
                                                                   const unsigned int      i_vec_reg_count,
                                                                   const unsigned int      i_m_blocking,
                                                                   const unsigned int      i_n_blocking,
                                                                   const unsigned int      i_ld,
                                                                   const unsigned int      i_beta_one ) {
  const unsigned int l_m_full = i_m_blocking / 4;
  const unsigned int l_m_rem = i_m_blocking % 4;
  const unsigned int l_m_total = l_m_full + ((l_m_rem > 0) ? 1 : 0);
  const unsigned int l_vec_reg_acc_start = i_vec_reg_count - (i_n_blocking * l_m_total);
  const unsigned int l_vr_scf = 0;
  const unsigned int l_vr_c = 1;
  unsigned int l_m = 0;
  unsigned int l_n = 0;

  libxsmm_aarch64_instruction_asimd_struct_r_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LD1R,
                                                   i_gp_reg_scf, LIBXSMM_AARCH64_GP_REG_UNDEF, l_vr_scf,
                                                   LIBXSMM_AARCH64_ASIMD_TUPLETYPE_4S );
  if ( i_beta_one > 0 ) {
    libxsmm_aarch64_instruction_alu_compute_imm12( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_I,
                                                   i_gp_reg_c, i_gp_reg_ptr, 0, 0 );
  }
  for ( l_n = 0; l_n < i_n_blocking; l_n++ ) {
    for ( l_m = 0; l_m < l_m_total; l_m++ ) {
      const unsigned int l_acc = l_vec_reg_acc_start + l_m + (l_m_total * l_n);
      libxsmm_aarch64_instruction_asimd_compute( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_SCVTF_V,
                                                 l_acc, LIBXSMM_AARCH64_ASIMD_REG_UNDEF, 0, l_acc, LIBXSMM_AARCH64_ASIMD_TUPLETYPE_4S );
      libxsmm_aarch64_instruction_asimd_compute( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_FMUL_V,
                                                 l_acc, l_vr_scf, 0, l_acc, LIBXSMM_AARCH64_ASIMD_TUPLETYPE_4S );
      if ( i_beta_one > 0 ) {
        if ( l_m < l_m_full ) {
          libxsmm_aarch64_instruction_asimd_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LDR_I_POST,
                                                  i_gp_reg_ptr, LIBXSMM_AARCH64_GP_REG_UNDEF, 16, l_vr_c, LIBXSMM_AARCH64_ASIMD_WIDTH_Q );
        } else if ( l_m_rem >= 2 ) {
          libxsmm_aarch64_instruction_asimd_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LDR_I_POST,
                                                  i_gp_reg_ptr, LIBXSMM_AARCH64_GP_REG_UNDEF, 8, l_vr_c, LIBXSMM_AARCH64_ASIMD_WIDTH_D );
          if ( l_m_rem == 3 ) {
            libxsmm_aarch64_instruction_asimd_r_move_index( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LD1_INDEX,
                                                            i_gp_reg_ptr, l_vr_c, 2 );
            libxsmm_aarch64_instruction_alu_compute_imm12( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_I,
                                                           i_gp_reg_ptr, i_gp_reg_ptr, 4, 0 );
          }
        } else {
          libxsmm_aarch64_instruction_asimd_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_LDR_I_POST,
                                                  i_gp_reg_ptr, LIBXSMM_AARCH64_GP_REG_UNDEF, 4, l_vr_c, LIBXSMM_AARCH64_ASIMD_WIDTH_S );
        }
        libxsmm_aarch64_instruction_asimd_compute( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_FADD_V,
                                                   l_acc, l_vr_c, 0, l_acc, LIBXSMM_AARCH64_ASIMD_TUPLETYPE_4S );
      }
    }
    if ( (i_beta_one > 0) && (i_ld > i_m_blocking * 4) ) {
      libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                     i_gp_reg_ptr, i_gp_reg_scratch, i_gp_reg_ptr, (long long)i_ld - i_m_blocking * 4 );
    }
  }
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_aarch64_kloop( libxsmm_generated_code*            io_generated_code,
                                           libxsmm_loop_label_tracker*        io_loop_label_tracker,
                                           const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                           const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                           const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                           const unsigned int                 i_m_blocking,
                                           const unsigned int                 i_n_blocking,
                                           const libxsmm_gemm_descriptor*     i_xgemm_desc_orig ) {
  /* some hard coded parameters for k-blocking */
  unsigned int l_k_blocking = 4;
  unsigned int l_k_threshold = 23;
  unsigned int l_k_stride = 1;
  void (*l_generator_microkernel)( libxsmm_generated_code*, const libxsmm_gp_reg_mapping*, const libxsmm_micro_kernel_config*, const libxsmm_gemm_descriptor*,
                                   const unsigned int, const unsigned int, const unsigned int );
  /* flat BF16 A is only left here for BFDOT (the MMLA path converted A to VNNI4 on the stack) */
  const unsigned int l_use_mmla = ( (libxsmm_generator_gemm_aarch64_use_mmla( io_generated_code->arch, i_xgemm_desc ) != 0) &&
                                    ( (LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) ||
                                      ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) > 0) ) ) ? 1 : 0;

  if ( LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) ) {
    if ( l_use_mmla != 0 ) {
      if ( io_generated_code->arch == LIBXSMM_AARCH64_SVE256 || io_generated_code->arch == LIBXSMM_AARCH64_NEOV1 ) {
        if (i_xgemm_desc->k % 8 == 0) {
          l_k_blocking = 8;
          l_k_stride = 8;
        } else {
          l_k_blocking = 4;
          l_k_stride = 4;
        }
      } else {
        l_k_blocking = 4;
        l_k_stride = 4;
      }
    } else {
      l_k_blocking = 8;
      l_k_stride = 2;
    }
  }
  if ( LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) ) {
    if ( l_use_mmla != 0 ) {
      if ( io_generated_code->arch == LIBXSMM_AARCH64_SVE256 || io_generated_code->arch == LIBXSMM_AARCH64_NEOV1 ) {
        if (i_xgemm_desc->k % 16 == 0) {
          l_k_blocking = 16;
          l_k_stride = 16;
        } else {
          l_k_blocking = 8;
          l_k_stride = 8;
        }
      } else {
        l_k_blocking = 8;
        l_k_stride = 8;
      }
    } else {
      l_k_blocking = 16;
      l_k_stride = 4;
    }
  }

  /* select micro kernel based on aarch64 variant */
  if( io_generated_code->arch == LIBXSMM_AARCH64_V81 || io_generated_code->arch == LIBXSMM_AARCH64_V82 || io_generated_code->arch == LIBXSMM_AARCH64_APPL_M1 || io_generated_code->arch == LIBXSMM_AARCH64_APPL_M4){
    if ( l_use_mmla ) {
      l_generator_microkernel = libxsmm_generator_gemm_aarch64_microkernel_asimd_mmla;
    } else if ( LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) ) {
      l_generator_microkernel = libxsmm_generator_gemm_aarch64_microkernel_asimd_i8dot;
      if ( libxsmm_generator_gemm_aarch64_asimd_i8dot_emu( io_generated_code->arch, i_xgemm_desc ) > 0 ) {
        /* 0x80 bytes in the register right after the A registers */
        const unsigned int l_m_total = (i_m_blocking / 4) + (((i_m_blocking % 4) > 0) ? 1 : 0);
        libxsmm_aarch64_instruction_alu_set_imm64( io_generated_code, i_gp_reg_mapping->gp_reg_help_1, 0x80808080 );
        libxsmm_aarch64_instruction_asimd_gpr_move( io_generated_code, LIBXSMM_AARCH64_INSTR_ASIMD_DUP_FULL,
                                                    i_gp_reg_mapping->gp_reg_help_1, 1 + l_m_total, 0, LIBXSMM_AARCH64_ASIMD_WIDTH_S );
      }
    } else {
      if ( ((i_xgemm_desc_orig->flags & LIBXSMM_GEMM_FLAG_TRANS_AB) == 0) ){
        l_generator_microkernel = libxsmm_generator_gemm_aarch64_microkernel_asimd_neoverse_v2;
      } else if( ((i_xgemm_desc_orig->flags & LIBXSMM_GEMM_FLAG_TRANS_AB) == 2) ) {
        l_generator_microkernel = libxsmm_generator_gemm_aarch64_microkernel_neon_b_transpose;
      } else {
        l_generator_microkernel = libxsmm_generator_gemm_aarch64_microkernel_asimd_neoverse;
      }
    }
  } else if ( io_generated_code->arch == LIBXSMM_AARCH64_SVE256 || io_generated_code->arch == LIBXSMM_AARCH64_NEOV1 || io_generated_code->arch == LIBXSMM_AARCH64_SVE128 || io_generated_code->arch == LIBXSMM_AARCH64_NEOV2 ) {
    /* TODO (MMLA) */
    if ( l_use_mmla ) {
      l_generator_microkernel = libxsmm_generator_gemm_aarch64_microkernel_sve_mmla;
    } else {
      l_generator_microkernel = libxsmm_generator_gemm_aarch64_microkernel_sve_a64fx;
    }
  } else if ( io_generated_code->arch == LIBXSMM_AARCH64_SVE512 || io_generated_code->arch == LIBXSMM_AARCH64_A64FX ) {
    l_generator_microkernel = libxsmm_generator_gemm_aarch64_microkernel_sve_a64fx;
  } else {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_ARCH );
    return;
  }

  /* apply multiple k_blocking strategies */
  /* 1. we are larger the k_threshold and a multiple of a predefined blocking parameter */
  if ((i_xgemm_desc->k % l_k_blocking) == 0 && (l_k_threshold < (unsigned int)i_xgemm_desc->k)) {
    unsigned int l_k;

    libxsmm_generator_gemm_aarch64_setup_k_strides(io_generated_code, i_gp_reg_mapping, i_micro_kernel_config,
                                                   i_xgemm_desc, i_m_blocking, i_n_blocking);

    libxsmm_generator_loop_header_aarch64( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping->gp_reg_kloop, (unsigned int)i_xgemm_desc->k );

    /* TODO (MMLA): strided k loop breaks with original idea */
    for ( l_k = 0; l_k < l_k_blocking; l_k+=l_k_stride ) {
      l_generator_microkernel(io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, i_m_blocking, i_n_blocking, l_k);
    }

    libxsmm_generator_loop_footer_aarch64( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping->gp_reg_kloop, l_k_blocking );
  } else {
    /* 2. we want to fully unroll below the threshold */
    if ((unsigned int)i_xgemm_desc->k <= l_k_threshold) {
      unsigned int l_k;

      libxsmm_generator_gemm_aarch64_setup_k_strides(io_generated_code, i_gp_reg_mapping, i_micro_kernel_config,
                                                   i_xgemm_desc, i_m_blocking, i_n_blocking);

      /* TODO (MMLA): strided k loop breaks with original idea */
      for ( l_k = 0; l_k < (unsigned int)i_xgemm_desc->k; l_k+=l_k_stride ) {
          l_generator_microkernel(io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, i_m_blocking, i_n_blocking, l_k % 4 );
      }
    /* 3. we are larger than the threshold but not a multiple of the blocking factor -> largest possible blocking + remainder handling */
    } else {
      unsigned int l_max_blocked_k = ((i_xgemm_desc->k)/l_k_blocking)*l_k_blocking;
      unsigned int l_k;

      libxsmm_generator_gemm_aarch64_setup_k_strides(io_generated_code, i_gp_reg_mapping, i_micro_kernel_config,
                                                   i_xgemm_desc, i_m_blocking, i_n_blocking);

      /* we can block as k is large enough */
      if ( l_max_blocked_k > 0 ) {
        libxsmm_generator_loop_header_aarch64( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping->gp_reg_kloop, l_max_blocked_k );

        /* TODO (MMLA): strided k loop breaks with original idea */
        for ( l_k = 0; l_k < l_k_blocking; l_k+=l_k_stride ) {
          l_generator_microkernel(io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, i_m_blocking, i_n_blocking, l_k);
        }

        libxsmm_generator_loop_footer_aarch64( io_generated_code, io_loop_label_tracker, i_gp_reg_mapping->gp_reg_kloop, l_k_blocking );
      }

      /* now we handle the remainder handling */
      for ( l_k = l_max_blocked_k; l_k < (unsigned int)i_xgemm_desc->k; l_k+=l_k_stride) {
        l_generator_microkernel(io_generated_code, i_gp_reg_mapping, i_micro_kernel_config, i_xgemm_desc, i_m_blocking, i_n_blocking, l_k - l_max_blocked_k );
      }
    }
  }

  /* reset A pointer */
  libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_META_SUB,
                                                 i_gp_reg_mapping->gp_reg_a, i_gp_reg_mapping->gp_reg_help_0, i_gp_reg_mapping->gp_reg_a,
                                                 (long long)i_xgemm_desc->k * i_xgemm_desc->lda * i_micro_kernel_config->datatype_size_in );

  /* reset B pointer */
  if ( (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 ) {
    libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_META_SUB,
                                                   i_gp_reg_mapping->gp_reg_b, i_gp_reg_mapping->gp_reg_help_1, i_gp_reg_mapping->gp_reg_b,
                                                   (long long)i_xgemm_desc->ldb * i_xgemm_desc->k * i_micro_kernel_config->datatype_size_in );
  } else {
    libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_META_SUB,
                                                   i_gp_reg_mapping->gp_reg_b, i_gp_reg_mapping->gp_reg_help_1, i_gp_reg_mapping->gp_reg_b,
                                                   (long long)i_xgemm_desc->k * i_micro_kernel_config->datatype_size_in );
  }
}

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_aarch64_kernel( libxsmm_generated_code*        io_generated_code,
                                            const libxsmm_gemm_descriptor* i_xgemm_desc ) {
  libxsmm_micro_kernel_config l_micro_kernel_config;
  libxsmm_loop_label_tracker l_loop_label_tracker;
  libxsmm_gp_reg_mapping l_gp_reg_mapping;
  unsigned int l_n_n[2]     = {0,0};       /* blocking sizes for blocks */
  unsigned int l_n_N[2]     = {0,0};       /* size of blocks */
  libxsmm_aarch64_rb_plan l_rb_plan;       /* register blocking: N passes with M segments */
  unsigned int l_rb_err = 0;
  unsigned int l_rb_row = 0, l_rb_col = 0; /* rows/columns A, B and C are advanced by after a pass */
  unsigned int l_pass_idx = 0;
  /* core model of the register blocking planner: arch before the F32/F64 rewrite below */
  const unsigned int l_model_arch = io_generated_code->arch;
  unsigned int a_vnni_factor  = 1;
  unsigned int l_ldc_saved = 0;
  unsigned int l_is_i8f32_gemm  = ( (LIBXSMM_DATATYPE_F32 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype )) && (LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ))) ? 1 : 0;
  unsigned int l_avnni_gemm_stack_alloc_tensors = 0;
  unsigned int l_atvnni_gemm_stack_alloc_tensors = 0;
  unsigned int l_avnni_btrans_gemm_stack_alloc_tensors = 0;
  unsigned int l_atvnni_btrans_gemm_stack_alloc_tensors = 0;

  /* Local variables used for A transpose case */
  libxsmm_gemm_descriptor*          l_xgemm_desc_opa;
  libxsmm_gemm_descriptor           l_new_xgemm_desc_opa;
  unsigned int                      lda_transpose;

  const unsigned int l_use_mmla = libxsmm_generator_gemm_aarch64_use_mmla( io_generated_code->arch, i_xgemm_desc );
  char l_mmla_zip_row_major = 0;

  if( ( (LIBXSMM_DATATYPE_F32 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) ||
      (LIBXSMM_DATATYPE_F64 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ))) &&
      io_generated_code->arch == LIBXSMM_AARCH64_NEOV2 ){
        io_generated_code->arch = LIBXSMM_AARCH64_V81;
  }

  /* enable MMLA settings for supported datatypes */
  if ( LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) ) {
    a_vnni_factor = ( l_use_mmla == 0 ) ? 2 : 4;
    if ((l_use_mmla == 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) == 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0)  && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) == 0) && ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_B) == 0) ) {
      a_vnni_factor = 1;
    }
  }
  if ( LIBXSMM_DATATYPE_I8   == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) ) {
    a_vnni_factor = ( l_use_mmla == 0 ) ? 4 : 8;
  }
  l_avnni_gemm_stack_alloc_tensors = (((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) == 0) &&
                                                  ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0)  &&
                                                  ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) == 0) &&
                                                  ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_B) == 0)  &&
                                                  (i_xgemm_desc->k % a_vnni_factor == 0) &&
                                                  (l_use_mmla != 0) &&
                                                  ( (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) ) );
  l_atvnni_gemm_stack_alloc_tensors = (((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) != 0) &&
                                                   ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0)  &&
                                                   ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) == 0) &&
                                                   ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_B) == 0)  &&
                                                   (i_xgemm_desc->k % a_vnni_factor == 0) &&
                                                   ( (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) ) );
  l_avnni_btrans_gemm_stack_alloc_tensors = (((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) == 0) &&
                                                   ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0)  &&
                                                   ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) != 0) &&
                                                   ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_B) == 0)  &&
                                                   (i_xgemm_desc->k % a_vnni_factor == 0) &&
                                                   ( (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) ) );
  l_atvnni_btrans_gemm_stack_alloc_tensors = (((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) != 0) &&
                                                          ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0)  &&
                                                          ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_B) != 0) &&
                                                          ((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_B) == 0)  &&
                                                          (i_xgemm_desc->k % a_vnni_factor == 0) &&
                                                          ( (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) ) );

  /* define gp register mapping */
  libxsmm_reset_aarch64_gp_reg_mapping( &l_gp_reg_mapping );

  l_gp_reg_mapping.gp_reg_param_struct = LIBXSMM_AARCH64_GP_REG_X0;
  l_gp_reg_mapping.gp_reg_a = LIBXSMM_AARCH64_GP_REG_X0;
  l_gp_reg_mapping.gp_reg_b = LIBXSMM_AARCH64_GP_REG_X1;
  l_gp_reg_mapping.gp_reg_c = LIBXSMM_AARCH64_GP_REG_X2;
  l_gp_reg_mapping.gp_reg_a_prefetch = LIBXSMM_AARCH64_GP_REG_X3;
  l_gp_reg_mapping.gp_reg_b_prefetch = LIBXSMM_AARCH64_GP_REG_X4;
  /*l_gp_reg_mapping.gp_reg_c_prefetch = LIBXSMM_AARCH64_GP_REG_X5;*/
  l_gp_reg_mapping.gp_reg_mloop = LIBXSMM_AARCH64_GP_REG_X6;
  l_gp_reg_mapping.gp_reg_nloop = LIBXSMM_AARCH64_GP_REG_X7;
  l_gp_reg_mapping.gp_reg_kloop = LIBXSMM_AARCH64_GP_REG_X8;
  l_gp_reg_mapping.gp_reg_help_0 = LIBXSMM_AARCH64_GP_REG_X9;
  l_gp_reg_mapping.gp_reg_help_1 = LIBXSMM_AARCH64_GP_REG_X10;
  l_gp_reg_mapping.gp_reg_help_2 = LIBXSMM_AARCH64_GP_REG_X11;
  l_gp_reg_mapping.gp_reg_scf    = LIBXSMM_AARCH64_GP_REG_X13;
  l_gp_reg_mapping.gp_reg_reduce_count = LIBXSMM_AARCH64_GP_REG_X3;
  l_gp_reg_mapping.gp_reg_a_offset = LIBXSMM_AARCH64_GP_REG_X4;
  l_gp_reg_mapping.gp_reg_b_offset = LIBXSMM_AARCH64_GP_REG_X5;
  l_gp_reg_mapping.gp_reg_help_3 = LIBXSMM_AARCH64_GP_REG_X27;      /* storing forward counting BRGEMM interations */
  l_gp_reg_mapping.gp_reg_help_4 = LIBXSMM_AARCH64_GP_REG_X28;      /* for a ptr updates in BRGEMM */
  l_gp_reg_mapping.gp_reg_help_5 = LIBXSMM_AARCH64_GP_REG_X26;      /* for b ptr updates in BRGEMM */
  l_gp_reg_mapping.gp_reg_reduce_loop = LIBXSMM_AARCH64_GP_REG_X30; /* BRGEMM loop */

  /* define loop_label_tracker */
  libxsmm_reset_loop_label_tracker( &l_loop_label_tracker );

  /* the m/n blocking heuristics below read fusion properties, so the config has to be
     valid before the first call, otherwise blocking depends on uninitialized memory */
  libxsmm_generator_gemm_init_micro_kernel_config_aarch64( &l_micro_kernel_config, io_generated_code->arch, i_xgemm_desc );

  /* compute n blocking, based on m blocking */
  libxsmm_generator_gemm_aarch64_setup_n_blocking( io_generated_code, &l_micro_kernel_config, i_xgemm_desc, io_generated_code->arch, l_n_N, l_n_n );

  /* check that l_n_N1 is non-zero */
  if ( l_n_N[0] == 0 ) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_N_BLOCK );
    return;
  }

  /* open asm */
  libxsmm_aarch64_instruction_open_stream( io_generated_code, 0xe0f );

  /* ensuring compatibility with X86 AMX */
  if ( !( (((LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG & i_xgemm_desc->flags) == 0) && ((LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG & i_xgemm_desc->flags) == 0)) ||
          (((LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG & i_xgemm_desc->flags) != 0) && ((LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG & i_xgemm_desc->flags) != 0))    ) ) {
    /* close asm */
    libxsmm_aarch64_instruction_close_stream( io_generated_code, 0xe0f );
    return;
  }

  /* in case when A needs to be transposed, we need to change temporarily the descriptor dimensions for gemm, hence the local descriptor */
  lda_transpose = i_xgemm_desc->m;
  if (i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_A) {
    if ((LIBXSMM_DATATYPE_F32 == (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_ABC_COMMON_PREC(i_xgemm_desc->datatype)) || (LIBXSMM_DATATYPE_F64 == (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_ABC_COMMON_PREC(i_xgemm_desc->datatype))) {
      l_new_xgemm_desc_opa = *i_xgemm_desc;
      l_new_xgemm_desc_opa.lda = lda_transpose;
      l_new_xgemm_desc_opa.flags = (unsigned int)((unsigned int)(i_xgemm_desc->flags) & (~LIBXSMM_GEMM_FLAG_TRANS_A));
      l_xgemm_desc_opa = (libxsmm_gemm_descriptor*) &l_new_xgemm_desc_opa;
    } else if ( (l_atvnni_gemm_stack_alloc_tensors != 0) || (l_atvnni_btrans_gemm_stack_alloc_tensors != 0) ) {
      l_new_xgemm_desc_opa = *i_xgemm_desc;
      l_xgemm_desc_opa = (libxsmm_gemm_descriptor*) &l_new_xgemm_desc_opa;
    } else {
      LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_UNSUP_DATATYPE );
      return;
    }
  } else {
    l_new_xgemm_desc_opa = *i_xgemm_desc;
    l_xgemm_desc_opa = (libxsmm_gemm_descriptor*) &l_new_xgemm_desc_opa;
  }

  /* @TODO check if we can make this smarter and don't need two times the same if */
  if ( (l_avnni_gemm_stack_alloc_tensors != 0) || (l_atvnni_gemm_stack_alloc_tensors != 0) || (l_avnni_btrans_gemm_stack_alloc_tensors != 0) || (l_atvnni_btrans_gemm_stack_alloc_tensors != 0) ) {
    l_xgemm_desc_opa->flags |= LIBXSMM_GEMM_FLAG_VNNI_A;
  }
  if ( (l_atvnni_gemm_stack_alloc_tensors != 0) || (l_atvnni_btrans_gemm_stack_alloc_tensors != 0) ) {
    l_xgemm_desc_opa->flags = (unsigned int)((unsigned int)(l_xgemm_desc_opa->flags) & (~LIBXSMM_GEMM_FLAG_TRANS_A));
    if ( l_xgemm_desc_opa->lda%a_vnni_factor != 0 ) {
      LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_VNNI_A );
      return;
    }
  }
  if ( (l_avnni_btrans_gemm_stack_alloc_tensors != 0) || (l_atvnni_btrans_gemm_stack_alloc_tensors != 0) ) {
    l_xgemm_desc_opa->flags = (unsigned int)((unsigned int)(l_xgemm_desc_opa->flags) & (~LIBXSMM_GEMM_FLAG_TRANS_B));
  }

  /* handle A VNNI on stack */
  if ( l_avnni_gemm_stack_alloc_tensors != 0 ) {
    l_xgemm_desc_opa->lda = i_xgemm_desc->m;
    l_micro_kernel_config.avnni_gemm_stack_alloc_tensors = 1;
  }
  if ( l_atvnni_gemm_stack_alloc_tensors != 0 ) {
    l_xgemm_desc_opa->lda = i_xgemm_desc->m;
    l_micro_kernel_config.atvnni_gemm_stack_alloc_tensors = 1;
  }
  if ( l_avnni_btrans_gemm_stack_alloc_tensors != 0 ) {
    l_xgemm_desc_opa->lda = i_xgemm_desc->m;
    l_xgemm_desc_opa->ldb = i_xgemm_desc->k;
    l_micro_kernel_config.avnni_btrans_gemm_stack_alloc_tensors = 1;
  }
  if ( l_atvnni_btrans_gemm_stack_alloc_tensors != 0 ) {
    l_xgemm_desc_opa->lda = i_xgemm_desc->m;
    l_xgemm_desc_opa->ldb = i_xgemm_desc->k;
    l_micro_kernel_config.atvnni_btrans_gemm_stack_alloc_tensors = 1;
  }

  /* implementing load from struct */
  if ( ((LIBXSMM_GEMM_FLAG_USE_XGEMM_ABI & l_xgemm_desc_opa->flags) == LIBXSMM_GEMM_FLAG_USE_XGEMM_ABI) ||
       ((LIBXSMM_GEMM_FLAG_USE_XGEMM_EXT_ABI & l_xgemm_desc_opa->flags) == LIBXSMM_GEMM_FLAG_USE_XGEMM_EXT_ABI) ) {
    int l_offset_ptr_a = (int)sizeof(libxsmm_matrix_op_arg);
    int l_offset_ptr_b = (int)(sizeof(libxsmm_matrix_op_arg) + sizeof(libxsmm_matrix_arg));
    int l_offset_ptr_c = (int)(sizeof(libxsmm_matrix_op_arg) + 2*sizeof(libxsmm_matrix_arg));

    /* RDI holds the pointer to the struct, so lets first move this one into R15 */
    libxsmm_aarch64_instruction_alu_compute_shifted_reg( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_AND_SR,
                                                         l_gp_reg_mapping.gp_reg_param_struct, l_gp_reg_mapping.gp_reg_param_struct, l_gp_reg_mapping.gp_reg_help_1,
                                                         0, LIBXSMM_AARCH64_SHIFTMODE_LSL );
    /* A pointer */
    libxsmm_aarch64_instruction_alu_move( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF,
                                     l_gp_reg_mapping.gp_reg_help_1, LIBXSMM_AARCH64_GP_REG_UNDEF, l_offset_ptr_a, l_gp_reg_mapping.gp_reg_a );
    /* B pointer */
    libxsmm_aarch64_instruction_alu_move( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF,
                                     l_gp_reg_mapping.gp_reg_help_1, LIBXSMM_AARCH64_GP_REG_UNDEF, l_offset_ptr_b, l_gp_reg_mapping.gp_reg_b );
    /* C pointer */
    libxsmm_aarch64_instruction_alu_move( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF,
                                     l_gp_reg_mapping.gp_reg_help_1, LIBXSMM_AARCH64_GP_REG_UNDEF, l_offset_ptr_c, l_gp_reg_mapping.gp_reg_c );
    /* Load scaling factor gpr if need be */
    if ( l_is_i8f32_gemm > 0 ) {
      libxsmm_aarch64_instruction_alu_move( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF,
                                            l_gp_reg_mapping.gp_reg_help_1, LIBXSMM_AARCH64_GP_REG_UNDEF, l_offset_ptr_c + LIBXSMM_MATRIX_ARG_OFFSET(tertiary), l_gp_reg_mapping.gp_reg_scf);

    }
    if ( l_xgemm_desc_opa->prefetch != LIBXSMM_GEMM_PREFETCH_NONE ) {
      /* A prefetch pointer */
      libxsmm_aarch64_instruction_alu_move( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF,
                                       l_gp_reg_mapping.gp_reg_help_1, LIBXSMM_AARCH64_GP_REG_UNDEF, l_offset_ptr_a + LIBXSMM_MATRIX_ARG_OFFSET_PREFETCH, l_gp_reg_mapping.gp_reg_a_prefetch );
      /* B prefetch pointer */
      libxsmm_aarch64_instruction_alu_move( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF,
                                       l_gp_reg_mapping.gp_reg_help_1, LIBXSMM_AARCH64_GP_REG_UNDEF, l_offset_ptr_b + LIBXSMM_MATRIX_ARG_OFFSET_PREFETCH, l_gp_reg_mapping.gp_reg_b_prefetch );
    }
    /* batch reduce count & offset arrays*/
    if ((l_xgemm_desc_opa->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS) || (l_xgemm_desc_opa->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) || (l_xgemm_desc_opa->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_OFFSET)) {
      libxsmm_aarch64_instruction_alu_move( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF,
                                       l_gp_reg_mapping.gp_reg_help_1, LIBXSMM_AARCH64_GP_REG_UNDEF, 16, l_gp_reg_mapping.gp_reg_reduce_count );

      if ( l_xgemm_desc_opa->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_OFFSET ) {
        libxsmm_aarch64_instruction_alu_move( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF,
                                         l_gp_reg_mapping.gp_reg_help_1, LIBXSMM_AARCH64_GP_REG_UNDEF, l_offset_ptr_a + LIBXSMM_MATRIX_ARG_OFFSET(secondary), l_gp_reg_mapping.gp_reg_a_offset );
        libxsmm_aarch64_instruction_alu_move( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF,
                                         l_gp_reg_mapping.gp_reg_help_1, LIBXSMM_AARCH64_GP_REG_UNDEF, l_offset_ptr_b + LIBXSMM_MATRIX_ARG_OFFSET(secondary), l_gp_reg_mapping.gp_reg_b_offset );
      }
    }
    /* check values for gemm_ext */
#if 0
    if ( ((LIBXSMM_GEMM_FLAG_USE_XGEMM_EXT_ABI & l_xgemm_desc_opa->flags) == LIBXSMM_GEMM_FLAG_USE_XGEMM_EXT_ABI) ) {
      if ( (libxsmm_gemm_descriptor_get_meltw_operation(l_xgemm_desc_opa) != LIBXSMM_MELTW_OPERATION_NONE) || (l_xgemm_desc_opa->eltw_ap_op != LIBXSMM_MELTW_OPERATION_NONE) ||
           (l_xgemm_desc_opa->eltw_bp_op != LIBXSMM_MELTW_OPERATION_NONE) || (l_xgemm_desc_opa->eltw_cp_op != LIBXSMM_MELTW_OPERATION_NONE) ) {
        LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_INVALID_GEMM_CONFIG );
        return;
      }
    }
#endif
  }

  /* setting up the stack frame */
  libxsmm_generator_gemm_setup_stack_frame_aarch64( io_generated_code, i_xgemm_desc, &l_gp_reg_mapping, &l_micro_kernel_config);

  /* In this case we store C to scratch */
  if (l_micro_kernel_config.vnni_format_C > 0) {
    libxsmm_generator_gemm_setval_stack_var_aarch64( io_generated_code, LIBXSMM_GEMM_STACK_VAR_TRANS_EXT_BUF_C, l_gp_reg_mapping.gp_reg_help_2, l_gp_reg_mapping.gp_reg_c);
    libxsmm_generator_gemm_getval_stack_var_aarch64( io_generated_code, LIBXSMM_GEMM_STACK_VAR_GEMM_SCRATCH_PTR, l_gp_reg_mapping.gp_reg_help_1);
    libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_META_ADD, l_gp_reg_mapping.gp_reg_help_1, l_gp_reg_mapping.gp_reg_help_2, l_gp_reg_mapping.gp_reg_c, 32LL * 64LL );
    l_ldc_saved = i_xgemm_desc->ldc;
    l_xgemm_desc_opa->ldc = i_xgemm_desc->m;
  }

  /* Apply potential opA / opB */
  libxsmm_generator_gemm_apply_opA_opB_aarch64( io_generated_code, &l_loop_label_tracker, &l_gp_reg_mapping, &l_micro_kernel_config, l_xgemm_desc_opa, i_xgemm_desc);

  if ( (io_generated_code->arch >= LIBXSMM_AARCH64_SVE128) &&
       (io_generated_code->arch < LIBXSMM_AARCH64_APPL_M4) ) {
    int l_nnz_bits = l_xgemm_desc_opa->m%l_micro_kernel_config.vector_length;
    /* @TODO this is a hack as we need 32bit masks on A when using BFDOT */
    if (((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0) && (l_use_mmla == 0) && (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) ) {
      int l_a_nnz_bits = (l_xgemm_desc_opa->m % (2*l_micro_kernel_config.vector_length))*2;
      libxsmm_generator_set_p_register_aarch64_sve( io_generated_code,
                                                    LIBXSMM_AARCH64_SVE_REG_P3,
                                                    l_a_nnz_bits,
                                                    l_gp_reg_mapping.gp_reg_help_0 );
    }

    if ( (l_use_mmla == 0) && (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype )) ) {
      l_nnz_bits *= 4;
    } else {
      l_nnz_bits *= l_micro_kernel_config.datatype_size_out;
    }
    libxsmm_generator_set_p_register_aarch64_sve( io_generated_code,
                                                  LIBXSMM_AARCH64_SVE_REG_P0,
                                                  -1,
                                                  l_gp_reg_mapping.gp_reg_help_0 );

    libxsmm_generator_set_p_register_aarch64_sve( io_generated_code,
                                                  LIBXSMM_AARCH64_SVE_REG_P1,
                                                  l_nnz_bits,
                                                  l_gp_reg_mapping.gp_reg_help_0 );

    if ( LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype ) ) {
      int l_nnz_bits2 = l_micro_kernel_config.vector_length * l_micro_kernel_config.datatype_size_out;
     libxsmm_generator_set_p_register_aarch64_sve( io_generated_code,
                                                    LIBXSMM_AARCH64_SVE_REG_P2,
                                                    l_nnz_bits2,
                                                    l_gp_reg_mapping.gp_reg_help_0 );
     /* @TODO check if we can/should use only P3/P4 for both bfdot and bfmmla
        as both code path should be disjunct */
     if ( l_use_mmla == 0 ) {
        libxsmm_generator_set_p_register_aarch64_sve( io_generated_code,
                                                      LIBXSMM_AARCH64_SVE_REG_P4,
                                                      l_nnz_bits/2,
                                                      l_gp_reg_mapping.gp_reg_help_0 );
      }
    }

    if ( (l_use_mmla == 1) && ((LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) || (LIBXSMM_DATATYPE_I8 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ))) ) {
      /* For A we load in chunks of 8 bytes since A in VNNI4 */
      l_nnz_bits = (l_xgemm_desc_opa->m%4) * 8;
      if (l_nnz_bits > 0) {
        libxsmm_generator_set_p_register_aarch64_sve( io_generated_code,
                                                      LIBXSMM_AARCH64_SVE_REG_P3,
                                                      l_nnz_bits,
                                                      l_gp_reg_mapping.gp_reg_help_0 );
      }
    }
  }

  libxsmm_reset_loop_label_tracker( &l_loop_label_tracker );

  /* calling gemm kernel with the modified pointer to the first matrix (now trans_a on the stack) should go here */

  /* register blocking plan: N passes, each with M segments (historic blocking or the planner's) */
  if ( l_use_mmla ) {
    if ( (LIBXSMM_GEMM_GETENUM_A_UNSIGNED(i_xgemm_desc->datatype) > 0) && (LIBXSMM_GEMM_GETENUM_B_UNSIGNED(i_xgemm_desc->datatype) == 0) ) {
      l_mmla_zip_row_major = 1;
    }
  }
  l_rb_err = libxsmm_generator_gemm_aarch64_rb_plan_create( io_generated_code, &l_micro_kernel_config, i_xgemm_desc, l_xgemm_desc_opa,
                                                            l_n_N, l_n_n, l_use_mmla, l_model_arch, &l_rb_plan );
  if ( 0 != l_rb_err ) {
    LIBXSMM_HANDLE_ERROR( io_generated_code, l_rb_err );
    return;
  }
  libxsmm_generator_gemm_aarch64_rb_plan_print( &l_rb_plan, i_xgemm_desc, io_generated_code->arch );

  for ( l_pass_idx = 0; l_pass_idx < l_rb_plan.n_pass; ++l_pass_idx ) {
    const libxsmm_aarch64_rb_npass *const l_pass = &(l_rb_plan.pass[l_pass_idx]);
    const unsigned int l_n_blocking = l_pass->n_block;
    const unsigned int l_pass_row = ( 0 < l_pass->n_mseg ) ? l_pass->mseg[0].m_off : 0;
    unsigned int l_pass_m = 0;
    unsigned int l_seg_idx;
    for ( l_seg_idx = 0; l_seg_idx < l_pass->n_mseg; ++l_seg_idx ) {
      l_pass_m += l_pass->mseg[l_seg_idx].m_range;
    }

    /* a pass of the planner starts at its own rows and columns (historic passes start where the previous one ended) */
    libxsmm_generator_gemm_aarch64_rb_move_ptrs( io_generated_code, &l_gp_reg_mapping, &l_micro_kernel_config, l_xgemm_desc_opa, a_vnni_factor,
                                                 (int)l_pass_row - (int)l_rb_row, (int)l_pass->n_off - (int)l_rb_col );

    /* open N loop */
    libxsmm_generator_loop_header_aarch64( io_generated_code, &l_loop_label_tracker,
                                                l_gp_reg_mapping.gp_reg_nloop, l_pass->n_range );

    /* configuration as the historic M blocking (re)initialized it: original descriptor before the first M segment */
    libxsmm_generator_gemm_init_micro_kernel_config_aarch64( &l_micro_kernel_config, io_generated_code->arch, i_xgemm_desc );

    /* apply m_blocking */
    for ( l_seg_idx = 0; l_seg_idx < l_pass->n_mseg; ++l_seg_idx ) {
      const unsigned int l_m_blocking = l_pass->mseg[l_seg_idx].m_block;
      l_micro_kernel_config.rb_layout = l_pass->mseg[l_seg_idx].layout;
      {
        /* open M loop */
        libxsmm_generator_loop_header_aarch64( io_generated_code, &l_loop_label_tracker,
                                               l_gp_reg_mapping.gp_reg_mloop, l_pass->mseg[l_seg_idx].m_range );
        /* load block of C */
        if ( io_generated_code->arch == LIBXSMM_AARCH64_V81 || io_generated_code->arch == LIBXSMM_AARCH64_V82 || io_generated_code->arch == LIBXSMM_AARCH64_APPL_M1 || io_generated_code->arch == LIBXSMM_AARCH64_APPL_M4 ) {
          /* TODO: MMLA */
          if ( l_use_mmla ) {
            libxsmm_generator_load_2dregblock_mmla_aarch64_asimd( io_generated_code, &l_micro_kernel_config, l_xgemm_desc_opa, l_gp_reg_mapping.gp_reg_c, l_gp_reg_mapping.gp_reg_help_0,
                                                                  l_micro_kernel_config.vector_length, l_micro_kernel_config.vector_reg_count, l_m_blocking, l_n_blocking,
                                                                  l_xgemm_desc_opa->ldc * l_micro_kernel_config.datatype_size_out,
                                                                  (LIBXSMM_GEMM_FLAG_BETA_0 & l_xgemm_desc_opa->flags),
                                                                  l_mmla_zip_row_major );
          } else {
            /* @TODO refactoring needed */
            if (LIBXSMM_GEMM_FUSED_COLBIAS(&l_micro_kernel_config, LIBXSMM_DATATYPE_F32) || LIBXSMM_GEMM_FUSED_COLBIAS(&l_micro_kernel_config, LIBXSMM_DATATYPE_BF16)) {
              libxsmm_generator_gemm_load_add_colbias_2dregblock_aarch64( io_generated_code, i_xgemm_desc, l_gp_reg_mapping.gp_reg_c, l_gp_reg_mapping.gp_reg_help_0,
                  l_micro_kernel_config.vector_length, l_micro_kernel_config.vector_reg_count, LIBXSMM_DATATYPE_F32, l_m_blocking, l_n_blocking, l_xgemm_desc_opa->ldc * l_micro_kernel_config.datatype_size_out );
            } else {
              libxsmm_generator_load_2dregblock_aarch64_asimd( io_generated_code, l_gp_reg_mapping.gp_reg_c, l_gp_reg_mapping.gp_reg_help_0,
                                                               l_micro_kernel_config.vector_length, l_micro_kernel_config.vector_reg_count, l_m_blocking, l_n_blocking,
                                                               l_xgemm_desc_opa->ldc * l_micro_kernel_config.datatype_size_out,
                                                               (l_is_i8f32_gemm > 0) ? 1 : (LIBXSMM_GEMM_FLAG_BETA_0 & l_xgemm_desc_opa->flags),
                                                               (((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_AB) == 2) ) ? LIBXSMM_AARCH64_ACC_LAYOUT_B_TRANSPOSE : LIBXSMM_AARCH64_ACC_LAYOUT_DEFAULT );
            }
          }
        } else if ( (io_generated_code->arch >= LIBXSMM_AARCH64_SVE128) &&
                    (io_generated_code->arch < LIBXSMM_AARCH64_APPL_M4) ) {
          /* TODO: MMLA */
          if ( l_use_mmla ) {
            libxsmm_generator_load_2dregblock_mmla_aarch64_sve( io_generated_code, &l_micro_kernel_config, l_xgemm_desc_opa, l_gp_reg_mapping.gp_reg_c, l_gp_reg_mapping.gp_reg_help_0, l_gp_reg_mapping.gp_reg_help_1,
                                                                l_micro_kernel_config.vector_length, l_micro_kernel_config.vector_reg_count, l_m_blocking, l_n_blocking,
                                                                l_xgemm_desc_opa->ldc * l_micro_kernel_config.datatype_size_out,
                                                                l_micro_kernel_config.datatype_size_out,
                                                                (LIBXSMM_GEMM_FLAG_BETA_0 & l_xgemm_desc_opa->flags),
                                                                l_mmla_zip_row_major );
          } else {
            if (LIBXSMM_GEMM_FUSED_COLBIAS(&l_micro_kernel_config, LIBXSMM_DATATYPE_F32) || LIBXSMM_GEMM_FUSED_COLBIAS(&l_micro_kernel_config, LIBXSMM_DATATYPE_BF16)) {
              libxsmm_generator_gemm_load_add_colbias_2dregblock_aarch64( io_generated_code, l_xgemm_desc_opa, l_gp_reg_mapping.gp_reg_c, l_gp_reg_mapping.gp_reg_help_0,
                  l_micro_kernel_config.vector_length, l_micro_kernel_config.vector_reg_count, l_micro_kernel_config.colbias_dtype, l_m_blocking, l_n_blocking, l_xgemm_desc_opa->ldc * l_micro_kernel_config.datatype_size_out );
            } else {
              libxsmm_generator_load_2dregblock_aarch64_sve( io_generated_code, (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype ), l_gp_reg_mapping.gp_reg_c, l_gp_reg_mapping.gp_reg_help_0,
                                                             l_micro_kernel_config.vector_length, l_micro_kernel_config.vector_reg_count, l_m_blocking, l_n_blocking,
                                                             l_xgemm_desc_opa->ldc * l_micro_kernel_config.datatype_size_out,
                                                             (l_is_i8f32_gemm > 0) ? 1 : (LIBXSMM_GEMM_FLAG_BETA_0 & l_xgemm_desc_opa->flags) );
            }
          }
        } else {
          LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_ARCH );
          return;
        }

        /* handle BRGEMM */
        if ( ((l_xgemm_desc_opa->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS) > 0) ||
             ((l_xgemm_desc_opa->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_OFFSET) >  0) ||
             ((l_xgemm_desc_opa->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) >  0)    ) {
          /* we need to load the real address */
          if ( (l_xgemm_desc_opa->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) > 0 ) {
            libxsmm_aarch64_instruction_alu_set_imm64( io_generated_code, l_gp_reg_mapping.gp_reg_help_4, 0 );
            libxsmm_aarch64_instruction_alu_set_imm64( io_generated_code, l_gp_reg_mapping.gp_reg_help_5, 0 );
          } else {
            libxsmm_aarch64_instruction_alu_set_imm64( io_generated_code, l_gp_reg_mapping.gp_reg_help_3, 0 );
            libxsmm_aarch64_instruction_alu_compute_imm12( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_I,
                                                           l_gp_reg_mapping.gp_reg_a, l_gp_reg_mapping.gp_reg_help_4, 0, 0 );
            libxsmm_aarch64_instruction_alu_compute_imm12( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_I,
                                                           l_gp_reg_mapping.gp_reg_b, l_gp_reg_mapping.gp_reg_help_5, 0, 0 );
          }
          /* open BR loop */
          libxsmm_aarch64_instruction_alu_move( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF, l_gp_reg_mapping.gp_reg_reduce_count, LIBXSMM_AARCH64_GP_REG_XZR, 0,
                                                l_gp_reg_mapping.gp_reg_reduce_loop );
          libxsmm_aarch64_instruction_register_jump_back_label( io_generated_code, &l_loop_label_tracker );

          /* we need to load the real address of A and B for this reduce operation */
          if ( (l_xgemm_desc_opa->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS) > 0 ) {
            libxsmm_aarch64_instruction_alu_move( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_LDR_R, l_gp_reg_mapping.gp_reg_help_4, l_gp_reg_mapping.gp_reg_help_3, 0,
                                                  l_gp_reg_mapping.gp_reg_a );
            libxsmm_aarch64_instruction_alu_move( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_LDR_R, l_gp_reg_mapping.gp_reg_help_5, l_gp_reg_mapping.gp_reg_help_3, 0,
                                                  l_gp_reg_mapping.gp_reg_b );
          }
          if ( (l_xgemm_desc_opa->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_OFFSET) > 0 ) {
            libxsmm_aarch64_instruction_alu_move( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_LDR_R, l_gp_reg_mapping.gp_reg_a_offset, l_gp_reg_mapping.gp_reg_help_3, 0,
                                                  l_gp_reg_mapping.gp_reg_help_0 );
            libxsmm_aarch64_instruction_alu_compute_shifted_reg( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_SR, l_gp_reg_mapping.gp_reg_help_4,
                                                                 l_gp_reg_mapping.gp_reg_help_0, l_gp_reg_mapping.gp_reg_a, 0, LIBXSMM_AARCH64_SHIFTMODE_LSL );
            libxsmm_aarch64_instruction_alu_move( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_LDR_R, l_gp_reg_mapping.gp_reg_b_offset, l_gp_reg_mapping.gp_reg_help_3, 0,
                                                  l_gp_reg_mapping.gp_reg_help_1 );
            libxsmm_aarch64_instruction_alu_compute_shifted_reg( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_SR, l_gp_reg_mapping.gp_reg_help_5,
                                                                 l_gp_reg_mapping.gp_reg_help_1, l_gp_reg_mapping.gp_reg_b, 0, LIBXSMM_AARCH64_SHIFTMODE_LSL );
          }
        }

        /* compute outer product */
        libxsmm_generator_gemm_aarch64_kloop( io_generated_code, &l_loop_label_tracker, &l_gp_reg_mapping, &l_micro_kernel_config,
                                              l_xgemm_desc_opa, l_m_blocking, l_n_blocking, i_xgemm_desc );

        if ( ((l_xgemm_desc_opa->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS) > 0) ||
             ((l_xgemm_desc_opa->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_OFFSET) >  0) ||
             ((l_xgemm_desc_opa->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) >  0)    ) {
          /* increment forward counting BRGEMM count */
          if ( (l_xgemm_desc_opa->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) > 0 ) {
            /* nothing to do */
          } else {
            libxsmm_aarch64_instruction_alu_compute_imm12( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_I,
                                                           l_gp_reg_mapping.gp_reg_help_3, l_gp_reg_mapping.gp_reg_help_3, 8, 0 );
          }
          if ( (l_xgemm_desc_opa->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) > 0 ) {
            libxsmm_aarch64_instruction_alu_set_imm64( io_generated_code, l_gp_reg_mapping.gp_reg_help_0, l_xgemm_desc_opa->c1 );
            libxsmm_aarch64_instruction_alu_set_imm64( io_generated_code, l_gp_reg_mapping.gp_reg_help_1, l_xgemm_desc_opa->c2 );
            libxsmm_aarch64_instruction_alu_compute_shifted_reg( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_SR, l_gp_reg_mapping.gp_reg_help_0,
                                                                 l_gp_reg_mapping.gp_reg_a, l_gp_reg_mapping.gp_reg_a, 0, LIBXSMM_AARCH64_SHIFTMODE_LSL );
            libxsmm_aarch64_instruction_alu_compute_shifted_reg( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_SR, l_gp_reg_mapping.gp_reg_help_1,
                                                                 l_gp_reg_mapping.gp_reg_b, l_gp_reg_mapping.gp_reg_b, 0, LIBXSMM_AARCH64_SHIFTMODE_LSL );
            libxsmm_aarch64_instruction_alu_compute_shifted_reg( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_SR, l_gp_reg_mapping.gp_reg_help_0,
                                                                 l_gp_reg_mapping.gp_reg_help_4, l_gp_reg_mapping.gp_reg_help_4, 0, LIBXSMM_AARCH64_SHIFTMODE_LSL );
            libxsmm_aarch64_instruction_alu_compute_shifted_reg( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_SR, l_gp_reg_mapping.gp_reg_help_1,
                                                                 l_gp_reg_mapping.gp_reg_help_5, l_gp_reg_mapping.gp_reg_help_5, 0, LIBXSMM_AARCH64_SHIFTMODE_LSL );
          }

          /* close BRGEMM loop */
          libxsmm_generator_loop_footer_aarch64( io_generated_code, &l_loop_label_tracker, l_gp_reg_mapping.gp_reg_reduce_loop, 1 );

          /* restore A and B register */
          if ( (l_xgemm_desc_opa->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE) > 0 ) {
            libxsmm_aarch64_instruction_alu_compute_shifted_reg( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_SUB_SR, l_gp_reg_mapping.gp_reg_a,
                                                                 l_gp_reg_mapping.gp_reg_help_4, l_gp_reg_mapping.gp_reg_a, 0, LIBXSMM_AARCH64_SHIFTMODE_LSL );
            libxsmm_aarch64_instruction_alu_compute_shifted_reg( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_SUB_SR, l_gp_reg_mapping.gp_reg_b,
                                                                 l_gp_reg_mapping.gp_reg_help_5, l_gp_reg_mapping.gp_reg_b, 0, LIBXSMM_AARCH64_SHIFTMODE_LSL );
          } else {
            libxsmm_aarch64_instruction_alu_compute_imm12( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_I,
                                                           l_gp_reg_mapping.gp_reg_help_4, l_gp_reg_mapping.gp_reg_a, 0, 0 );
            libxsmm_aarch64_instruction_alu_compute_imm12( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_I,
                                                           l_gp_reg_mapping.gp_reg_help_5, l_gp_reg_mapping.gp_reg_b, 0, 0 );
          }
        }

        /* store block of C */
        if ( io_generated_code->arch == LIBXSMM_AARCH64_V81 || io_generated_code->arch == LIBXSMM_AARCH64_V82 || io_generated_code->arch == LIBXSMM_AARCH64_APPL_M1 || io_generated_code->arch == LIBXSMM_AARCH64_APPL_M4 ) {
          /* TODO: MMLA */
          if ( l_use_mmla ) {
            libxsmm_generator_store_2dregblock_mmla_aarch64_asimd( io_generated_code, &l_micro_kernel_config, l_xgemm_desc_opa, l_gp_reg_mapping.gp_reg_c, l_gp_reg_mapping.gp_reg_help_0,
                                                                   l_micro_kernel_config.vector_length, l_micro_kernel_config.vector_reg_count, l_m_blocking, l_n_blocking,
                                                                   l_xgemm_desc_opa->ldc * l_micro_kernel_config.datatype_size_out,
                                                                   l_mmla_zip_row_major );
          } else {
            if ( l_is_i8f32_gemm > 0 ) {
              libxsmm_generator_gemm_aarch64_asimd_i32f32_scale_2dregblock( io_generated_code, l_gp_reg_mapping.gp_reg_c, l_gp_reg_mapping.gp_reg_help_1,
                                                                            l_gp_reg_mapping.gp_reg_help_0, l_gp_reg_mapping.gp_reg_scf,
                                                                            l_micro_kernel_config.vector_reg_count, l_m_blocking, l_n_blocking,
                                                                            l_xgemm_desc_opa->ldc * l_micro_kernel_config.datatype_size_out,
                                                                            ((LIBXSMM_GEMM_FLAG_BETA_0 & l_xgemm_desc_opa->flags) == 0) ? 1 : 0 );
            }
            /* Apply potential fusion to 2dregblock before storing it out */
            libxsmm_generator_gemm_apply_fusion_2dregblock_aarch64( io_generated_code, i_xgemm_desc, &l_micro_kernel_config, l_gp_reg_mapping.gp_reg_help_0, l_gp_reg_mapping.gp_reg_help_1, l_micro_kernel_config.vector_length,
                l_micro_kernel_config.vector_reg_count, l_m_blocking, l_n_blocking );
            libxsmm_generator_store_2dregblock_aarch64_asimd( io_generated_code, l_gp_reg_mapping.gp_reg_c, l_gp_reg_mapping.gp_reg_help_0,
                                                              l_micro_kernel_config.vector_length, l_micro_kernel_config.vector_reg_count, l_m_blocking, l_n_blocking,
                                                              l_xgemm_desc_opa->ldc * l_micro_kernel_config.datatype_size_out,
                                                              (((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_TRANS_AB) == 2) ) ? LIBXSMM_AARCH64_ACC_LAYOUT_B_TRANSPOSE : LIBXSMM_AARCH64_ACC_LAYOUT_DEFAULT );
          }
        } else if ( (io_generated_code->arch >= LIBXSMM_AARCH64_SVE128) &&
                    (io_generated_code->arch < LIBXSMM_AARCH64_APPL_M4) ) {
          if ( l_use_mmla ) {
            /* Apply sigmoid fusion at FP32 registers */
            if (l_micro_kernel_config.fused_sigmoid > 0) {
              libxsmm_generator_gemm_apply_sigmoid_fusion_2dregblock_aarch64_sve( io_generated_code, l_xgemm_desc_opa, &l_micro_kernel_config,
                  l_gp_reg_mapping.gp_reg_help_0, l_gp_reg_mapping.gp_reg_help_0, l_micro_kernel_config.vector_length, l_micro_kernel_config.vector_reg_count, l_m_blocking, l_n_blocking, l_use_mmla );
            }
            libxsmm_generator_store_2dregblock_mmla_aarch64_sve( io_generated_code, &l_micro_kernel_config, l_xgemm_desc_opa, l_gp_reg_mapping.gp_reg_c,
                                                                 l_gp_reg_mapping.gp_reg_help_0, l_gp_reg_mapping.gp_reg_help_1,
                                                                 l_gp_reg_mapping.gp_reg_help_2, ( l_is_i8f32_gemm > 0 ) ? l_gp_reg_mapping.gp_reg_scf : l_gp_reg_mapping.gp_reg_help_3,
                                                                 l_micro_kernel_config.vector_length, l_micro_kernel_config.vector_reg_count, l_m_blocking, l_n_blocking,
                                                                 l_xgemm_desc_opa->ldc * l_micro_kernel_config.datatype_size_out,
                                                                 l_micro_kernel_config.datatype_size_out,
                                                                 (LIBXSMM_GEMM_FLAG_BETA_0 & l_xgemm_desc_opa->flags),
                                                                 l_mmla_zip_row_major );

            /* reset A mask in case of fused relu bitmask since it is drstroyed by the store algo */
            if ((l_micro_kernel_config.fused_relu == 1) && (l_micro_kernel_config.overwrite_C == 1) && (l_xgemm_desc_opa->m % 4 > 0)) {
              if ( LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype ) ) {
                /* For A we load in chunks of 8 bytes since A in VNNI4 */
                int l_nnz_bits = (l_xgemm_desc_opa->m%4) * 8;
                if (l_nnz_bits > 0) {
                  libxsmm_generator_set_p_register_aarch64_sve( io_generated_code,
                                                                LIBXSMM_AARCH64_SVE_REG_P3,
                                                                l_nnz_bits,
                                                                l_gp_reg_mapping.gp_reg_help_0 );
                }
              }
            }
          } else {
            /* Apply potential fusion to 2dregblock before storing it out */
            libxsmm_generator_gemm_apply_fusion_2dregblock_aarch64( io_generated_code, l_xgemm_desc_opa, &l_micro_kernel_config, l_gp_reg_mapping.gp_reg_help_0, l_gp_reg_mapping.gp_reg_help_1, l_micro_kernel_config.vector_length,
                l_micro_kernel_config.vector_reg_count, l_m_blocking, l_n_blocking  );
            libxsmm_generator_store_2dregblock_aarch64_sve( io_generated_code, (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype ), l_gp_reg_mapping.gp_reg_c, l_gp_reg_mapping.gp_reg_help_0,
                                                            l_micro_kernel_config.vector_length, l_micro_kernel_config.vector_reg_count, l_m_blocking, l_n_blocking,
                                                            l_xgemm_desc_opa->ldc * l_micro_kernel_config.datatype_size_out,
                                                            ( l_is_i8f32_gemm > 0 ) ? (libxsmm_datatype)LIBXSMM_DATATYPE_I32 : (libxsmm_datatype)LIBXSMM_GEMM_GETENUM_C_PREC( i_xgemm_desc->datatype ),
                                                            ( l_is_i8f32_gemm > 0 ) ? l_gp_reg_mapping.gp_reg_scf : 0,
                                                            ( l_is_i8f32_gemm > 0 ) ? (LIBXSMM_GEMM_FLAG_BETA_0 & l_xgemm_desc_opa->flags) == 0 ? 1 : 0 : 0 );
            if (l_micro_kernel_config.fused_relu == 1) {
              if (((i_xgemm_desc->flags & LIBXSMM_GEMM_FLAG_VNNI_A) == 0) && (l_use_mmla == 0) && (LIBXSMM_DATATYPE_BF16 == LIBXSMM_GEMM_GETENUM_AB_COMMON_PREC( i_xgemm_desc->datatype )) ) {
                int l_a_nnz_bits = (l_xgemm_desc_opa->m % (2*l_micro_kernel_config.vector_length))*2;
                libxsmm_generator_set_p_register_aarch64_sve( io_generated_code,
                                                              LIBXSMM_AARCH64_SVE_REG_P3,
                                                              l_a_nnz_bits,
                                                              l_gp_reg_mapping.gp_reg_help_0 );
              }
            }
          }
        } else {
          LIBXSMM_HANDLE_ERROR( io_generated_code, LIBXSMM_ERR_ARCH );
          return;
        }

        /* advance C pointer */
        libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                       l_gp_reg_mapping.gp_reg_c, l_gp_reg_mapping.gp_reg_help_2, l_gp_reg_mapping.gp_reg_c,
                                                       (long long)l_m_blocking*l_micro_kernel_config.datatype_size_out );
        /* Adjust relu bitmask pointer */
        if ((l_micro_kernel_config.fused_relu == 1) && (l_micro_kernel_config.overwrite_C == 1) ) {
          libxsmm_generator_gemm_getval_stack_var_aarch64( io_generated_code, LIBXSMM_GEMM_STACK_VAR_ELT_OUTPUT_PTR, l_gp_reg_mapping.gp_reg_help_1);
          libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                         l_gp_reg_mapping.gp_reg_help_1, l_gp_reg_mapping.gp_reg_help_2, l_gp_reg_mapping.gp_reg_help_1,
                                                         ((long long)l_m_blocking+7)/8);
          libxsmm_generator_gemm_setval_stack_var_aarch64( io_generated_code, LIBXSMM_GEMM_STACK_VAR_ELT_OUTPUT_PTR, l_gp_reg_mapping.gp_reg_help_2, l_gp_reg_mapping.gp_reg_help_1);
        }

        /* Adjust colbias ptr */
        if (LIBXSMM_GEMM_FUSED_COLBIAS(&l_micro_kernel_config, LIBXSMM_DATATYPE_F32) || LIBXSMM_GEMM_FUSED_COLBIAS(&l_micro_kernel_config, LIBXSMM_DATATYPE_BF16)) {
          libxsmm_generator_gemm_getval_stack_var_aarch64( io_generated_code, LIBXSMM_GEMM_STACK_VAR_ELT_BIAS_PTR, l_gp_reg_mapping.gp_reg_help_1);
          libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                         l_gp_reg_mapping.gp_reg_help_1, l_gp_reg_mapping.gp_reg_help_2, l_gp_reg_mapping.gp_reg_help_1,
                                                         (long long)l_m_blocking * LIBXSMM_TYPESIZE(l_micro_kernel_config.colbias_dtype) );
          libxsmm_generator_gemm_setval_stack_var_aarch64( io_generated_code, LIBXSMM_GEMM_STACK_VAR_ELT_BIAS_PTR, l_gp_reg_mapping.gp_reg_help_2, l_gp_reg_mapping.gp_reg_help_1);
        }

        /* advance A pointer */
        if ( (l_xgemm_desc_opa->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS) > 0 ) {
          libxsmm_aarch64_instruction_alu_set_imm64( io_generated_code, l_gp_reg_mapping.gp_reg_help_3, 0 );
          libxsmm_aarch64_instruction_alu_compute_imm12( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_I,
                                                         l_gp_reg_mapping.gp_reg_a, l_gp_reg_mapping.gp_reg_help_4, 0, 0 );

          /* open BR loop */
          libxsmm_aarch64_instruction_alu_move( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF, l_gp_reg_mapping.gp_reg_reduce_count, LIBXSMM_AARCH64_GP_REG_XZR, 0,
                                                l_gp_reg_mapping.gp_reg_reduce_loop );
          libxsmm_aarch64_instruction_register_jump_back_label( io_generated_code, &l_loop_label_tracker );

          /* update A pointer */
          libxsmm_aarch64_instruction_alu_move( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_LDR_R, l_gp_reg_mapping.gp_reg_help_4, l_gp_reg_mapping.gp_reg_help_3, 0,
                                                l_gp_reg_mapping.gp_reg_a );

          libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                         l_gp_reg_mapping.gp_reg_a, l_gp_reg_mapping.gp_reg_help_0, l_gp_reg_mapping.gp_reg_a,
                                                         (long long)l_m_blocking*l_micro_kernel_config.datatype_size_in*a_vnni_factor );

          libxsmm_aarch64_instruction_alu_move( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_STR_R, l_gp_reg_mapping.gp_reg_help_4, l_gp_reg_mapping.gp_reg_help_3, 0,
                                                l_gp_reg_mapping.gp_reg_a );

          libxsmm_aarch64_instruction_alu_compute_imm12( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_I,
                                                         l_gp_reg_mapping.gp_reg_help_3, l_gp_reg_mapping.gp_reg_help_3, 8, 0 );
          /* close BRGEMM loop */
          libxsmm_generator_loop_footer_aarch64( io_generated_code, &l_loop_label_tracker, l_gp_reg_mapping.gp_reg_reduce_loop, 1 );

          /* reset A */
          libxsmm_aarch64_instruction_alu_compute_imm12( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_I,
                                                         l_gp_reg_mapping.gp_reg_help_4, l_gp_reg_mapping.gp_reg_a, 0, 0 );
        } else {
          /* TODO (MMLA): do this properly; right now jumps according to A matrix in MMLA format */
          libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                         l_gp_reg_mapping.gp_reg_a, l_gp_reg_mapping.gp_reg_help_0, l_gp_reg_mapping.gp_reg_a,
                                                         (long long)l_m_blocking*l_micro_kernel_config.datatype_size_in*a_vnni_factor );
        }

        /* close M loop */
        libxsmm_generator_loop_footer_aarch64( io_generated_code, &l_loop_label_tracker,
                                               l_gp_reg_mapping.gp_reg_mloop, l_m_blocking );
      }

      /* the historic M blocking re-initialized the configuration (with the op(A) descriptor) after every segment */
      libxsmm_generator_gemm_init_micro_kernel_config_aarch64( &l_micro_kernel_config, io_generated_code->arch, l_xgemm_desc_opa );
    }
    /* reset C pointer */
    libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                   l_gp_reg_mapping.gp_reg_c, l_gp_reg_mapping.gp_reg_help_2, l_gp_reg_mapping.gp_reg_c,
                                                   ((long long)l_n_blocking * l_xgemm_desc_opa->ldc * l_micro_kernel_config.datatype_size_out) -
                                                   ((long long)l_pass_m * l_micro_kernel_config.datatype_size_out) );

    /* Adjust relu bitmask pointer */
    if ((l_micro_kernel_config.fused_relu == 1) && (l_micro_kernel_config.overwrite_C == 1) ) {
      libxsmm_generator_gemm_getval_stack_var_aarch64( io_generated_code, LIBXSMM_GEMM_STACK_VAR_ELT_OUTPUT_PTR, l_gp_reg_mapping.gp_reg_help_1);
      libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                     l_gp_reg_mapping.gp_reg_help_1, l_gp_reg_mapping.gp_reg_help_2, l_gp_reg_mapping.gp_reg_help_1,
                                                     (((long long)l_n_blocking*i_xgemm_desc->ldcp)/8) - (((long long)l_pass_m+7)/8));
      libxsmm_generator_gemm_setval_stack_var_aarch64( io_generated_code, LIBXSMM_GEMM_STACK_VAR_ELT_OUTPUT_PTR, l_gp_reg_mapping.gp_reg_help_2, l_gp_reg_mapping.gp_reg_help_1);
    }

    /* Adjust colbias ptr */
    if (LIBXSMM_GEMM_FUSED_COLBIAS(&l_micro_kernel_config, LIBXSMM_DATATYPE_F32) || LIBXSMM_GEMM_FUSED_COLBIAS(&l_micro_kernel_config, LIBXSMM_DATATYPE_BF16)) {
      libxsmm_generator_gemm_getval_stack_var_aarch64( io_generated_code, LIBXSMM_GEMM_STACK_VAR_ELT_BIAS_PTR, l_gp_reg_mapping.gp_reg_help_1);
      libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_META_SUB,
                                                     l_gp_reg_mapping.gp_reg_help_1, l_gp_reg_mapping.gp_reg_help_2, l_gp_reg_mapping.gp_reg_help_1,
                                                     (long long)l_pass_m * LIBXSMM_TYPESIZE(l_micro_kernel_config.colbias_dtype) );
      libxsmm_generator_gemm_setval_stack_var_aarch64( io_generated_code, LIBXSMM_GEMM_STACK_VAR_ELT_BIAS_PTR, l_gp_reg_mapping.gp_reg_help_2, l_gp_reg_mapping.gp_reg_help_1);
    }

    if ( (l_xgemm_desc_opa->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS) > 0 ) {
      libxsmm_aarch64_instruction_alu_set_imm64( io_generated_code, l_gp_reg_mapping.gp_reg_help_3, 0 );
      libxsmm_aarch64_instruction_alu_compute_imm12( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_I,
                                                    l_gp_reg_mapping.gp_reg_a, l_gp_reg_mapping.gp_reg_help_4, 0, 0 );
      libxsmm_aarch64_instruction_alu_compute_imm12( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_I,
                                                    l_gp_reg_mapping.gp_reg_b, l_gp_reg_mapping.gp_reg_help_5, 0, 0 );

      /* open BR loop */
      libxsmm_aarch64_instruction_alu_move( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_LDR_I_OFF, l_gp_reg_mapping.gp_reg_reduce_count, LIBXSMM_AARCH64_GP_REG_XZR, 0,
                                            l_gp_reg_mapping.gp_reg_reduce_loop );
      libxsmm_aarch64_instruction_register_jump_back_label( io_generated_code, &l_loop_label_tracker );

      /* update A pointer */
      libxsmm_aarch64_instruction_alu_move( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_LDR_R, l_gp_reg_mapping.gp_reg_help_4, l_gp_reg_mapping.gp_reg_help_3, 0,
                                            l_gp_reg_mapping.gp_reg_a );

      /* update B pointer */
      libxsmm_aarch64_instruction_alu_move( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_LDR_R, l_gp_reg_mapping.gp_reg_help_5, l_gp_reg_mapping.gp_reg_help_3, 0,
                                            l_gp_reg_mapping.gp_reg_b );
    }

    /* reset A pointer */
    /* TODO (MMLA): hardcoded MMLA fix */
    libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_META_SUB,
                                                   l_gp_reg_mapping.gp_reg_a, l_gp_reg_mapping.gp_reg_help_0, l_gp_reg_mapping.gp_reg_a,
                                                   (long long)l_pass_m*l_micro_kernel_config.datatype_size_in*a_vnni_factor );

    /* advance B pointer */
    if ( (l_xgemm_desc_opa->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 &&  (l_xgemm_desc_opa->flags & LIBXSMM_GEMM_FLAG_VNNI_B) == 0 ) {
      libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                     l_gp_reg_mapping.gp_reg_b, l_gp_reg_mapping.gp_reg_help_1, l_gp_reg_mapping.gp_reg_b,
                                                     (long long)l_n_blocking * l_micro_kernel_config.datatype_size_in );
    } else if ( (l_xgemm_desc_opa->flags & LIBXSMM_GEMM_FLAG_TRANS_B) > 0 && (l_xgemm_desc_opa->flags & LIBXSMM_GEMM_FLAG_VNNI_B) > 0 ) {
      libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                     l_gp_reg_mapping.gp_reg_b, l_gp_reg_mapping.gp_reg_help_1, l_gp_reg_mapping.gp_reg_b,
                                                     (long long)l_n_blocking * a_vnni_factor * l_micro_kernel_config.datatype_size_in);
    } else {
      libxsmm_aarch64_instruction_alu_compute_imm64( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_META_ADD,
                                                     l_gp_reg_mapping.gp_reg_b, l_gp_reg_mapping.gp_reg_help_1, l_gp_reg_mapping.gp_reg_b,
                                                     (long long)l_n_blocking * l_xgemm_desc_opa->ldb * l_micro_kernel_config.datatype_size_in );
    }

    if ( (l_xgemm_desc_opa->flags & LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS) > 0 ) {
      libxsmm_aarch64_instruction_alu_move( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_STR_R, l_gp_reg_mapping.gp_reg_help_4, l_gp_reg_mapping.gp_reg_help_3, 0,
                                            l_gp_reg_mapping.gp_reg_a );

      libxsmm_aarch64_instruction_alu_move( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_STR_R, l_gp_reg_mapping.gp_reg_help_5, l_gp_reg_mapping.gp_reg_help_3, 0,
                                            l_gp_reg_mapping.gp_reg_b );

      libxsmm_aarch64_instruction_alu_compute_imm12( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_I,
                                                     l_gp_reg_mapping.gp_reg_help_3, l_gp_reg_mapping.gp_reg_help_3, 8, 0 );
      /* close BRGEMM loop */
      libxsmm_generator_loop_footer_aarch64( io_generated_code, &l_loop_label_tracker, l_gp_reg_mapping.gp_reg_reduce_loop, 1 );

      /* reset A and B */
      libxsmm_aarch64_instruction_alu_compute_imm12( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_I,
                                                     l_gp_reg_mapping.gp_reg_help_4, l_gp_reg_mapping.gp_reg_a, 0, 0 );
      libxsmm_aarch64_instruction_alu_compute_imm12( io_generated_code, LIBXSMM_AARCH64_INSTR_GP_ADD_I,
                                                     l_gp_reg_mapping.gp_reg_help_5, l_gp_reg_mapping.gp_reg_b, 0, 0 );
    }

    /* close N loop */
    libxsmm_generator_loop_footer_aarch64( io_generated_code, &l_loop_label_tracker,
                                                l_gp_reg_mapping.gp_reg_nloop, l_n_blocking );
    l_rb_row = l_pass_row;
    l_rb_col = l_pass->n_off + l_pass->n_range;
  }

  /* In this case we vnni-format C from scratch */
  if (l_micro_kernel_config.vnni_format_C > 0) {
    l_xgemm_desc_opa->ldc = l_ldc_saved;
    libxsmm_generator_gemm_vnni_store_C_from_scratch_aarch64( io_generated_code, &l_loop_label_tracker, &l_gp_reg_mapping, &l_micro_kernel_config, l_xgemm_desc_opa);
  }
  libxsmm_generator_gemm_destroy_stack_frame_aarch64( io_generated_code );

  /* close asm */
  libxsmm_aarch64_instruction_close_stream( io_generated_code, 0xe0f );
}

