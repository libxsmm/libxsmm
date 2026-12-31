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
#ifndef GENERATOR_GEMM_COMMON_H
#define GENERATOR_GEMM_COMMON_H

#include "generator_common.h"
LIBXSMM_API_INTERN unsigned int libxsmm_x86_is_Amxfp4_Bbf16_gemm ( const libxsmm_gemm_descriptor* i_xgemm_desc );

LIBXSMM_API_INTERN unsigned int libxsmm_x86_is_Amxfp4_Bi8_gemm ( const libxsmm_gemm_descriptor* i_xgemm_desc );

LIBXSMM_API_INTERN unsigned int libxsmm_x86_is_Amx8_Bmx8_gemm ( const libxsmm_gemm_descriptor* i_xgemm_desc );

LIBXSMM_API_INTERN unsigned int libxsmm_x86_is_mixed_fp8_gemm ( const libxsmm_gemm_descriptor* i_xgemm_desc );

LIBXSMM_API_INTERN unsigned int libxsmm_x86_is_fp8_gemm ( const libxsmm_gemm_descriptor* i_xgemm_desc );

LIBXSMM_API_INTERN unsigned int libxsmm_x86_is_int8_gemm ( const libxsmm_gemm_descriptor* i_xgemm_desc );

LIBXSMM_API_INTERN unsigned int libxsmm_x86_is_mixed_int8_gemm ( const libxsmm_gemm_descriptor* i_xgemm_desc );

LIBXSMM_API_INTERN unsigned int libxsmm_x86_is_int8_ace_gemm ( const libxsmm_gemm_descriptor* i_xgemm_desc );

LIBXSMM_API_INTERN unsigned int libxsmm_x86_is_16bit_ace_gemm ( unsigned int i_arch, const libxsmm_gemm_descriptor* i_xgemm_desc );

LIBXSMM_API_INTERN unsigned int libxsmm_x86_is_ace_hpc_gemm ( unsigned int i_arch, const libxsmm_gemm_descriptor* i_xgemm_desc );

LIBXSMM_API_INTERN unsigned int libxsmm_x86_is_f16_amx_flat_gemm ( const libxsmm_generated_code* i_generated_code, const libxsmm_gemm_descriptor* i_xgemm_desc );

LIBXSMM_API_INTERN unsigned int libxsmm_x86_is_f16_f32acc_desc ( unsigned int i_arch, const libxsmm_gemm_descriptor* i_xgemm_desc );
LIBXSMM_API_INTERN unsigned int libxsmm_x86_is_f16_vnni_f32acc_emu_gemm ( unsigned int i_arch, const libxsmm_gemm_descriptor* i_xgemm_desc );
LIBXSMM_API_INTERN unsigned int libxsmm_x86_is_f16_vnni_f32acc_gemm ( unsigned int i_arch, const libxsmm_gemm_descriptor* i_xgemm_desc );
LIBXSMM_API_INTERN unsigned int libxsmm_x86_has_f16_arith ( unsigned int i_arch, const libxsmm_gemm_descriptor* i_xgemm_desc );
LIBXSMM_API_INTERN unsigned int libxsmm_x86_is_f16_split_store ( unsigned int i_arch, const libxsmm_gemm_descriptor* i_xgemm_desc );

LIBXSMM_API_INTERN unsigned int libxsmm_x86_is_Amxfp4_Bmxfp4_gemm ( const libxsmm_gemm_descriptor* i_xgemm_desc );

LIBXSMM_API_INTERN unsigned int libxsmm_x86_is_Amxint4_Bmxint4_gemm ( const libxsmm_gemm_descriptor* i_xgemm_desc );

LIBXSMM_API_INTERN unsigned int libxsmm_x86_is_Amxint8_Bmxint8_unsigned_gemm ( const libxsmm_gemm_descriptor* i_xgemm_desc );

LIBXSMM_API_INTERN unsigned int libxsmm_x86_is_Amx4_Bmx4_gemm ( const libxsmm_gemm_descriptor* i_xgemm_desc );

LIBXSMM_API_INTERN unsigned int libxsmm_generator_gemm_mx_block_size ( const libxsmm_gemm_descriptor* i_xgemm_desc );

LIBXSMM_API_INTERN unsigned int libxsmm_generator_gemm_use_e5m3_block_scales ( const libxsmm_gemm_descriptor* i_xgemm_desc );

LIBXSMM_API_INTERN unsigned int libxsmm_x86_is_Amxfp6_Bmxfp6_gemm ( const libxsmm_gemm_descriptor* i_xgemm_desc );

LIBXSMM_API_INTERN unsigned int libxsmm_x86_is_Amxfp4_Bfp32_gemm ( const libxsmm_gemm_descriptor* i_xgemm_desc );

LIBXSMM_API_INTERN unsigned int libxsmm_x86_is_Amxfp4_Bbf16_gemm ( const libxsmm_gemm_descriptor* i_xgemm_desc );

LIBXSMM_API_INTERN unsigned int libxsmm_x86_is_Anvfp4_Bbf16_gemm ( const libxsmm_gemm_descriptor* i_xgemm_desc );

LIBXSMM_API_INTERN unsigned int libxsmm_x86_is_Amxhf8_Bbf16_gemm ( const libxsmm_gemm_descriptor* i_xgemm_desc );

/* block-scaled A (MXFP4, NVFP4, MXHF8) x BF16 B: A is up-converted to BF16 VNNI2 in the AMX SW pipeline */
LIBXSMM_API_INTERN unsigned int libxsmm_x86_is_Ablkscl_Bbf16_gemm ( const libxsmm_gemm_descriptor* i_xgemm_desc );

/* log2 of the A bytes covered by one A block-scale byte (MXFP4: 16, NVFP4: 8, MXHF8: 32) */
LIBXSMM_API_INTERN unsigned int libxsmm_x86_Ablkscl_scale_shift ( const libxsmm_gemm_descriptor* i_xgemm_desc );

LIBXSMM_API_INTERN unsigned int libxsmm_x86_is_Ai4_Bi8_gemm ( const libxsmm_gemm_descriptor* i_xgemm_desc );

LIBXSMM_API_INTERN unsigned int libxsmm_x86_is_Ai2_Bi8_gemm ( const libxsmm_gemm_descriptor* i_xgemm_desc );

LIBXSMM_API_INTERN unsigned int libxsmm_x86_is_Ai1_Bi8_gemm ( const libxsmm_gemm_descriptor* i_xgemm_desc );

LIBXSMM_API_INTERN unsigned int libxsmm_x86_is_Abyte_Bi8_gemm ( const libxsmm_gemm_descriptor* i_xgemm_desc );

LIBXSMM_API_INTERN unsigned int libxsmm_x86_is_Abf8_Bbf16_gemm ( const libxsmm_gemm_descriptor* i_xgemm_desc );

LIBXSMM_API_INTERN unsigned int libxsmm_x86_is_Abf8_Bf16_gemm ( const libxsmm_gemm_descriptor* i_xgemm_desc );

LIBXSMM_API_INTERN unsigned int libxsmm_x86_is_Ahf8_Bbf16_gemm ( const libxsmm_gemm_descriptor* i_xgemm_desc );

LIBXSMM_API_INTERN unsigned int libxsmm_x86_is_Ai16_Bi16_flat_gemm ( const libxsmm_gemm_descriptor* i_xgemm_desc );

LIBXSMM_API_INTERN unsigned int libxsmm_x86_is_Ai8_Bi8_flat_gemm ( const libxsmm_gemm_descriptor* i_xgemm_desc );

LIBXSMM_API_INTERN unsigned int libxsmm_x86_is_ABF16_BBF16_flat_cpx_gemm ( libxsmm_generated_code*        io_generated_code,
                                                                           const libxsmm_gemm_descriptor* i_xgemm_desc );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_apply_ops_input_tensor_and_store_to_stack( libxsmm_generated_code*    io_generated_code,
                                                                                      libxsmm_loop_label_tracker*    io_loop_label_tracker,
                                                                                      libxsmm_micro_kernel_config*   i_micro_kernel_config,
                                                                                      libxsmm_gemm_descriptor*       i_xgemm_desc,
                                                                                      unsigned int                   i_gp_reg_in,
                                                                                      unsigned int                   i_struct_gp_reg,
                                                                                      unsigned int                   i_tmp_reg,
                                                                                      unsigned int                   i_loop_reg,
                                                                                      unsigned int                   i_bound_reg,
                                                                                      unsigned                       i_tmp_reg2,
                                                                                      libxsmm_meltw_unary_type       i_op_type,
                                                                                      libxsmm_blasint                i_m,
                                                                                      libxsmm_blasint                i_n,
                                                                                      libxsmm_blasint                i_ldi,
                                                                                      libxsmm_blasint                i_ldo,
                                                                                      libxsmm_blasint                i_tensor_stride,
                                                                                      libxsmm_datatype               i_in_dtype,
                                                                                      libxsmm_datatype               i_comp_dtype,
                                                                                      libxsmm_datatype               i_out_dtype,
                                                                                      libxsmm_gemm_stack_var         i_stack_var_offs_ptr,
                                                                                      libxsmm_gemm_stack_var         i_stack_var_scratch_ptr,
                                                                                      libxsmm_gemm_stack_var         i_stack_var_dst_ptr,
                                                                                      libxsmm_meltw_unary_type       i_op2_type,
                                                                                      libxsmm_blasint                i_m2,
                                                                                      libxsmm_blasint                i_n2,
                                                                                      libxsmm_blasint                i_ldi2,
                                                                                      libxsmm_blasint                i_ldo2,
                                                                                      libxsmm_datatype               i_in2_dtype,
                                                                                      libxsmm_datatype               i_comp2_dtype,
                                                                                      libxsmm_datatype               i_out2_dtype );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_setup_A_vnni_or_trans_B_vnni_or_trans_tensor_to_stack( libxsmm_generated_code*       io_generated_code,
                                                                                                      libxsmm_loop_label_tracker*    io_loop_label_tracker,
                                                                                                      const libxsmm_gp_reg_mapping*  i_gp_reg_mapping,
                                                                                                      libxsmm_micro_kernel_config*   i_micro_kernel_config,
                                                                                                      libxsmm_gemm_descriptor*       i_xgemm_desc,
                                                                                                      const libxsmm_gemm_descriptor* i_xgemm_desc_orig,
                                                                                                      libxsmm_datatype               i_in_dtype,
                                                                                                      unsigned int                   i_is_amx );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_setup_B_vnni2t_to_norm_into_stack(   libxsmm_generated_code*        io_generated_code,
                                                                                    libxsmm_loop_label_tracker*    io_loop_label_tracker,
                                                                                    const libxsmm_gp_reg_mapping*  i_gp_reg_mapping,
                                                                                    libxsmm_micro_kernel_config*   i_micro_kernel_config,
                                                                                    libxsmm_gemm_descriptor*       i_xgemm_desc,
                                                                                    const libxsmm_gemm_descriptor* i_xgemm_desc_orig,
                                                                                    libxsmm_datatype               i_in_dtype,
                                                                                    unsigned int                   i_is_amx );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_setup_f8_AB_tensors_to_stack(  libxsmm_generated_code*       io_generated_code,
                                                                              libxsmm_loop_label_tracker*    io_loop_label_tracker,
                                                                              const libxsmm_gp_reg_mapping*  i_gp_reg_mapping,
                                                                              libxsmm_micro_kernel_config*   i_micro_kernel_config,
                                                                              libxsmm_gemm_descriptor*       i_xgemm_desc,
                                                                              const libxsmm_gemm_descriptor* i_xgemm_desc_orig,
                                                                              libxsmm_datatype               i_in_dtype,
                                                                              libxsmm_datatype               i_target_dtype );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_setup_B_in_vnniT_to_stack( libxsmm_generated_code*       io_generated_code,
                                                                          libxsmm_loop_label_tracker*    io_loop_label_tracker,
                                                                          const libxsmm_gp_reg_mapping*  i_gp_reg_mapping,
                                                                          libxsmm_micro_kernel_config*   i_micro_kernel_config,
                                                                          libxsmm_gemm_descriptor*       i_xgemm_desc,
                                                                          const libxsmm_gemm_descriptor* i_xgemm_desc_orig,
                                                                          libxsmm_datatype               i_in_dtype );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_apply_opA_opB( libxsmm_generated_code*        io_generated_code,
                                                              libxsmm_loop_label_tracker*    io_loop_label_tracker,
                                                              const libxsmm_gp_reg_mapping*  i_gp_reg_mapping,
                                                              libxsmm_micro_kernel_config*   i_micro_kernel_config,
                                                              libxsmm_gemm_descriptor*       i_xgemm_desc,
                                                              const libxsmm_gemm_descriptor* i_xgemm_desc_orig );

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_vnni_store_C_from_scratch( libxsmm_generated_code*            io_generated_code,
    libxsmm_loop_label_tracker*        io_loop_label_tracker,
    const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
    const libxsmm_micro_kernel_config* i_micro_kernel_config,
    const libxsmm_gemm_descriptor*     i_xgemm_desc);

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_apply_relu_to_vreg( libxsmm_generated_code*             io_generated_code,
    const libxsmm_micro_kernel_config* i_micro_kernel_config,
    const unsigned int                 zero_vreg,
    const unsigned int                 inout_vreg,
    const unsigned int                 store_bitmask,
    const unsigned int                 gpr_bitmask,
    const unsigned int                 store_bitmask_offset,
    const unsigned int                 is_32_bit_relu,
    const unsigned int                 sse_scratch_gpr,
    const unsigned int                 aux_gpr,
    const unsigned int                 aux_vreg,
    const unsigned int                 use_masked_cmp,
    const unsigned int                 sse_mask_pos);

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_apply_sigmoid_to_vreg_from_scratch( libxsmm_generated_code*             io_generated_code,
    libxsmm_micro_kernel_config*       i_micro_kernel_config_mod,
    const unsigned int                 scratch_gpr,
    const unsigned int                 in_vreg,
    const unsigned int                 out_vreg );

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_restore_2D_regblock_from_scratch( libxsmm_generated_code*             io_generated_code,
    const libxsmm_micro_kernel_config* i_micro_kernel_config,
    const unsigned int                 scratch_gpr,
    const unsigned int                 i_vec_reg_acc_start,
    const unsigned int                 i_m_blocking,
    const unsigned int                 i_n_blocking);

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_store_2D_regblock_to_scratch( libxsmm_generated_code*             io_generated_code,
    const libxsmm_micro_kernel_config* i_micro_kernel_config,
    const unsigned int                 scratch_gpr,
    const unsigned int                 i_vec_reg_acc_start,
    const unsigned int                 i_m_blocking,
    const unsigned int                 i_n_blocking);

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_dump_2D_block_and_prepare_sigmoid_fusion( libxsmm_generated_code*             io_generated_code,
    libxsmm_micro_kernel_config*       i_micro_kernel_config,
    const unsigned int                 i_vec_reg_acc_start,
    const unsigned int                 i_m_blocking,
    const unsigned int                 i_n_blocking,
    const unsigned int                 scratch_gpr,
    const unsigned int                 aux_gpr);

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_prepare_relu_fusion( libxsmm_generated_code*             io_generated_code,
    const libxsmm_micro_kernel_config* i_micro_kernel_config,
    const unsigned int                 zero_vreg,
    const unsigned int                 store_bitmask,
    const unsigned int                 bitmask_gpr,
    const unsigned int                 sse_scratch_gpr,
    const unsigned int                 aux_gpr);

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_cleanup_relu_fusion( libxsmm_generated_code*             io_generated_code,
    const unsigned int                 store_bitmask,
    const unsigned int                 bitmask_gpr,
    const unsigned int                 sse_scratch_gpr,
    const unsigned int                 aux_gpr);

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_cleanup_sigmoid_fusion( libxsmm_generated_code*             io_generated_code,
    const unsigned int                 scratch_gpr,
    const unsigned int                 aux_gpr );

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_load_colbias_to_2D_block( libxsmm_generated_code*             io_generated_code,
    const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
    const libxsmm_micro_kernel_config* i_micro_kernel_config,
    libxsmm_datatype                   colbias_precision,
    libxsmm_datatype                   accumul_precision,
    const unsigned int                 i_vec_reg_acc_start,
    const unsigned int                 i_m_blocking,
    const unsigned int                 i_n_blocking,
    const unsigned int                 i_m_remain );

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_add_colbias_to_2D_block( libxsmm_generated_code*             io_generated_code,
    const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
    const libxsmm_micro_kernel_config* i_micro_kernel_config,
    libxsmm_datatype                   colbias_precision,
    libxsmm_datatype                   accumul_precision,
    const unsigned int                 i_vec_reg_acc_start,
    const unsigned int                 i_m_blocking,
    const unsigned int                 i_n_blocking,
    const unsigned int                 i_m_remain );

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_prepare_coeffs_sigmoid_ps_rational_78_sse_avx_avx512( libxsmm_generated_code*                        io_generated_code,
    libxsmm_micro_kernel_config*        i_micro_kernel_config,
    unsigned int                        reserved_zmms,
    unsigned int                        reserved_mask_regs,
    unsigned int                        temp_reg );

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_prepare_coeffs_sigmoid_ps_rational_78_sse( libxsmm_generated_code*                        io_generated_code,
    libxsmm_micro_kernel_config*        i_micro_kernel_config,
    unsigned int                        reserved_zmms,
    unsigned int                        reserved_mask_regs,
    unsigned int                        temp_reg );

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_setup_stack_frame_fill_ext_gemm_stack_vars( libxsmm_generated_code*            io_generated_code,
    const libxsmm_gemm_descriptor*      i_xgemm_desc,
    libxsmm_micro_kernel_config*        i_micro_kernel_config,
    const libxsmm_gp_reg_mapping*       i_gp_reg_mapping );

LIBXSMM_API_INTERN
long long libxsmm_generator_gemm_stack_scratch_limit( void );

LIBXSMM_API_INTERN
long long libxsmm_generator_gemm_stack_scratch_size( const libxsmm_generated_code*       io_generated_code,
    const libxsmm_gemm_descriptor*      i_xgemm_desc,
    const libxsmm_micro_kernel_config*  i_micro_kernel_config );

/** Returns non-zero (and raises LIBXSMM_ERR_UNSUP_SIZE) if the stack scratch exceeds the budget. */
LIBXSMM_API_INTERN
int libxsmm_generator_gemm_stack_scratch_exceeded( libxsmm_generated_code*             io_generated_code,
    const libxsmm_gemm_descriptor*      i_xgemm_desc,
    const libxsmm_micro_kernel_config*  i_micro_kernel_config );

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_setup_stack_frame_allocate_scratch( libxsmm_generated_code*            io_generated_code,
    const libxsmm_gemm_descriptor*      i_xgemm_desc,
    libxsmm_micro_kernel_config*        i_micro_kernel_config );

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_setup_stack_frame( libxsmm_generated_code*            io_generated_code,
                                                  const libxsmm_gemm_descriptor*      i_xgemm_desc,
                                                  const libxsmm_gp_reg_mapping*       i_gp_reg_mapping,
                                                  libxsmm_micro_kernel_config*        i_micro_kernel_config );

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_destroy_stack_frame( libxsmm_generated_code*            io_generated_code,
                                                  const libxsmm_gemm_descriptor*      i_xgemm_desc,
                                                  const libxsmm_gp_reg_mapping*       i_gp_reg_mapping,
                                                  const libxsmm_micro_kernel_config*  i_micro_kernel_config );

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_setup_fusion_microkernel_properties(const libxsmm_gemm_descriptor*      i_xgemm_desc,
                                                                libxsmm_micro_kernel_config*        i_micro_kernel_config );

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_init_micro_kernel_config( libxsmm_micro_kernel_config*   io_micro_kernel_config,
                                                      const unsigned int             i_arch,
                                                      const libxsmm_gemm_descriptor* i_xgemm_desc,
                                                      const unsigned int             i_use_masking_a_c );

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_add_flop_counter( libxsmm_generated_code*         io_generated_code,
                                               const libxsmm_gemm_descriptor* i_xgemm_desc );

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_header_kloop( libxsmm_generated_code*             io_generated_code,
                                           libxsmm_loop_label_tracker*        io_loop_label_tracker,
                                           const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                           const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                           const unsigned int                 i_m_blocking,
                                           const unsigned int                 i_k_blocking );

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_footer_kloop( libxsmm_generated_code*             io_generated_code,
                                           libxsmm_loop_label_tracker*        io_loop_label_tracker,
                                           const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                           const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                           const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                           const unsigned int                 i_m_blocking,
                                           const unsigned int                 i_max_blocked_k,
                                           const unsigned int                 i_kloop_complete );

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_header_reduceloop( libxsmm_generated_code*             io_generated_code,
                                           libxsmm_loop_label_tracker*        io_loop_label_tracker,
                                           const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                           const libxsmm_micro_kernel_config* i_micro_kernel_config);

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_footer_reduceloop( libxsmm_generated_code*             io_generated_code,
                                           libxsmm_loop_label_tracker*        io_loop_label_tracker,
                                           const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                           const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                           const libxsmm_gemm_descriptor*     i_xgemm_desc);

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_header_nloop( libxsmm_generated_code*             io_generated_code,
                                           libxsmm_loop_label_tracker*        io_loop_label_tracker,
                                           const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                           const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                           const unsigned int                 i_n_init,
                                           const unsigned int                 i_n_blocking );

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_footer_nloop( libxsmm_generated_code*             io_generated_code,
                                           libxsmm_loop_label_tracker*        io_loop_label_tracker,
                                           const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                           const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                           const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                           const unsigned int                 i_n_blocking,
                                           const unsigned int                 i_n_done );

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_header_mloop( libxsmm_generated_code*             io_generated_code,
                                           libxsmm_loop_label_tracker*        io_loop_label_tracker,
                                           const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                           const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                           const unsigned int                 i_m_init,
                                           const unsigned int                 i_m_blocking );

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_footer_mloop( libxsmm_generated_code*             io_generated_code,
                                           libxsmm_loop_label_tracker*        io_loop_label_tracker,
                                           const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                           const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                           const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                           const unsigned int                 i_m_blocking,
                                           const unsigned int                 i_m_done );

/* moves all row-indexed pointers (A, C, prefetch, scaling factors, batch-reduce A arrays) by i_rows rows of C;
   i_k_rewind != 0: A also goes back by the K the microkernels advanced (end of an M block) */
LIBXSMM_API_INTERN
void libxsmm_generator_gemm_x86_advance_m( libxsmm_generated_code*            io_generated_code,
                                           libxsmm_loop_label_tracker*        io_loop_label_tracker,
                                           const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                           const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                           const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                           const int                          i_rows,
                                           const unsigned int                 i_k_rewind );

/* moves all column-indexed pointers (B, C, scaling factors, batch-reduce B arrays) by i_cols columns of C and
   the row-indexed ones back by i_m_rewind rows (end of an N block) */
LIBXSMM_API_INTERN
void libxsmm_generator_gemm_x86_advance_n( libxsmm_generated_code*            io_generated_code,
                                           libxsmm_loop_label_tracker*        io_loop_label_tracker,
                                           const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                           const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                           const libxsmm_gemm_descriptor*     i_desc,
                                           const int                          i_cols,
                                           const unsigned int                 i_m_rewind );

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_load_C( libxsmm_generated_code*             io_generated_code,
                                     const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                     const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                     const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                     const unsigned int                 i_m_blocking,
                                     const unsigned int                 i_n_blocking );

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_add_C_late( libxsmm_generated_code*             io_generated_code,
                                        const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                        const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                        const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                        const unsigned int                 i_m_blocking,
                                        const unsigned int                 i_n_blocking,
                                        const unsigned int                 i_f16_acc_promoted );

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_store_C_part( libxsmm_generated_code*             io_generated_code,
                                           const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                           const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                           const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                           const unsigned int                 i_m_blocking,
                                           const unsigned int                 i_n_blocking,
                                           const unsigned int                 i_part );

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_store_C( libxsmm_generated_code*             io_generated_code,
                                      const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                      const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                      const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                      const unsigned int                 i_m_blocking,
                                      const unsigned int                 i_n_blocking );

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_load_C_vnni_inline( libxsmm_generated_code*             io_generated_code,
                                                const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                const unsigned int                 i_m_blocking,
                                                const unsigned int                 i_n_blocking );

LIBXSMM_API_INTERN
int libxsmm_generator_gemm_get_rbp_relative_offset( libxsmm_gemm_stack_var stack_var );

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_getval_stack_var( libxsmm_generated_code*             io_generated_code,
                                              const libxsmm_micro_kernel_config*  i_micro_kernel_config,
                                              libxsmm_gemm_stack_var              stack_var,
                                              unsigned int                        i_gp_reg );

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_setval_stack_var( libxsmm_generated_code*             io_generated_code,
                                              const libxsmm_micro_kernel_config*  i_micro_kernel_config,
                                              libxsmm_gemm_stack_var              stack_var,
                                              unsigned int                        i_gp_reg );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_get_blocking_and_mask( unsigned int i_range, unsigned int i_max_block, unsigned int i_nomask_block, unsigned int *io_block, unsigned int *o_use_mask );

/* i_gp_reg_ptr += (LD is runtime-set) ? LD * i_ld_scale + i_const_offset : i_static_offset; all in bytes, signed.
 * i_ld_scale == 0 marks an offset without LD dependence, which is always emitted as immediate. */
LIBXSMM_API_INTERN
void libxsmm_generator_gemm_x86_advance_ptr_by_ld( libxsmm_generated_code*            io_generated_code,
                                                   const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                   const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                   const unsigned int                 i_gp_reg_ptr,
                                                   const libxsmm_gemm_stack_var       i_ld_stack_var,
                                                   const unsigned int                 i_gp_reg_tmp,
                                                   const long long                    i_ld_scale,
                                                   const long long                    i_const_offset,
                                                   const long long                    i_static_offset );

/* same as above, but the runtime LD lives in i_gp_reg_ld (i_gp_reg_tmp is only clobbered if i_ld_scale != 1) */
LIBXSMM_API_INTERN
void libxsmm_generator_gemm_x86_advance_ptr_by_ld_reg( libxsmm_generated_code*            io_generated_code,
                                                       const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                       const unsigned int                 i_is_runtime_ld,
                                                       const unsigned int                 i_gp_reg_ptr,
                                                       const unsigned int                 i_gp_reg_ld,
                                                       const unsigned int                 i_gp_reg_tmp,
                                                       const long long                    i_ld_scale,
                                                       const long long                    i_static_offset );

/* SIB operands (index, scale, displacement) for the i_col-th ldb-strided column of B out of i_num_cols visited in order.
 * Static ldb: displacement only. Runtime ldb: gp_reg_help_2 (= i_col*ldb, from gp_reg_help_1) is used as index and
 * the bookkeeping for it is emitted here. */
LIBXSMM_API_INTERN
void libxsmm_generator_gemm_x86_b_column_sib( libxsmm_generated_code*            io_generated_code,
                                              const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                              const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                              const unsigned int                 i_ldb_is_runtime,
                                              const unsigned int                 i_col,
                                              const unsigned int                 i_num_cols,
                                              const int                          i_static_displacement,
                                              const int                          i_runtime_displacement,
                                              unsigned int*                      o_idx_reg,
                                              unsigned int*                      o_scale,
                                              int*                               o_displacement );

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_prepare_coeffs_sigmoid_ps_rational_78_avx_avx512_new( libxsmm_generated_code*            io_generated_code,
                                                                                  const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                  libxsmm_pade78_reg_mapping*        i_pade78_reg_mapping,
                                                                                  const unsigned int                 i_avail_vreg_start_desc,
                                                                                  const unsigned int                 i_mask_reg_0,
                                                                                  const unsigned int                 i_mask_reg_1,
                                                                                  const unsigned int                 i_aux_reg );

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_setup_mxfp4_dcvt(libxsmm_generated_code* io_generated_code,
  const libxsmm_micro_kernel_config* i_micro_kernel_config, libxsmm_mxfp4_cvt_reg_mapping* i_mxfp4_cvt_reg_mapping,
  const unsigned int i_avail_vreg_start_desc, const unsigned int i_mask_reg_0, const unsigned int i_mask_reg_1, const unsigned int i_mask_reg_2,
  const unsigned int i_aux_reg, unsigned int i_is_mxfp4);

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_apply_sigmoid_to_scratch(libxsmm_generated_code* io_generated_code,
    const libxsmm_micro_kernel_config* i_micro_kernel_config, const libxsmm_pade78_reg_mapping* i_pade78_reg_mapping,
    const unsigned int i_scratch_gpr, const unsigned int i_scratch_offset, const unsigned int i_m_blocking,
    const unsigned int i_n_blocking, const unsigned int i_temp_vreg);

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_load_C_ace( libxsmm_generated_code*             io_generated_code,
    const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
    const libxsmm_micro_kernel_config* i_micro_kernel_config,
    const libxsmm_gemm_descriptor*     i_xgemm_desc,
    const unsigned int                 i_m_blocking,
    const unsigned int                 i_n_blocking );

LIBXSMM_API_INTERN
void libxsmm_generator_gemm_store_C_ace( libxsmm_generated_code*             io_generated_code,
    const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
    const libxsmm_micro_kernel_config* i_micro_kernel_config,
    const libxsmm_gemm_descriptor*     i_xgemm_desc,
    const unsigned int                 i_m_blocking,
    const unsigned int                 i_n_blocking );

LIBXSMM_API_INTERN
unsigned int libxsmm_generator_gemm_avx512_use_ace( libxsmm_generated_code*            io_generated_code,
                                                    const libxsmm_gemm_descriptor*     i_xgemm_desc );

/* Runtime-set LDs: returns 0 if a JIT kernel exists for this arch/precision/layout, else the LIBXSMM_ERR_* code to raise */
LIBXSMM_API_INTERN
unsigned int libxsmm_generator_gemm_dynld_is_supported( libxsmm_generated_code*            io_generated_code,
                                                        const libxsmm_gemm_descriptor*     i_xgemm_desc );

LIBXSMM_API_INTERN
unsigned int libxsmm_generator_gemm_use_inline_transform_ace(
    libxsmm_generated_code*             io_generated_code,
    const libxsmm_gemm_descriptor*     i_xgemm_desc );

LIBXSMM_API_INTERN
unsigned int libxsmm_generator_gemm_use_ace_fp32_via_bf16( const libxsmm_gemm_descriptor*     i_xgemm_desc );

LIBXSMM_API_INTERN
unsigned int libxsmm_generator_gemm_use_nvfp4_e4m3_to_e5m3_cvt( const libxsmm_gemm_descriptor*     i_xgemm_desc );

LIBXSMM_API_INTERN
unsigned int libxsmm_generator_gemm_use_vnnild_unpck_A_bf16( libxsmm_generated_code* io_generated_code, const libxsmm_gemm_descriptor*     i_xgemm_desc );

LIBXSMM_API_INTERN
unsigned int libxsmm_generator_gemm_use_vnnild_unpck_A_fp8( libxsmm_generated_code* io_generated_code, const libxsmm_gemm_descriptor*     i_xgemm_desc );

LIBXSMM_API_INTERN
unsigned int libxsmm_generator_gemm_use_vnnild_unpck_B_bf16( libxsmm_generated_code* io_generated_code, const libxsmm_gemm_descriptor*     i_xgemm_desc );

LIBXSMM_API_INTERN
unsigned int libxsmm_generator_gemm_use_vnnild_unpck_B_fp8( libxsmm_generated_code* io_generated_code, const libxsmm_gemm_descriptor*     i_xgemm_desc );

#endif /* GENERATOR_GEMM_COMMON_H */
