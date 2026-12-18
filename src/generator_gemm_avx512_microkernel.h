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
#ifndef GENERATOR_GEMM_AVX512_MICROKERNEL_H
#define GENERATOR_GEMM_AVX512_MICROKERNEL_H

#include "generator_common.h"
#include "generator_gemm_common.h"

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_kloop_kernel( libxsmm_generated_code*            io_generated_code,
                                                                    const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                    const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                    const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                    const unsigned int                 i_m_blocking,
                                                                    const unsigned int                 i_n_blocking,
                                                                    const unsigned int                 i_k_blocking );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_nofsdbcst( libxsmm_generated_code*            io_generated_code,
                                                                             const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                             const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                             const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                             const unsigned int                 i_m_blocking,
                                                                             const unsigned int                 i_n_blocking );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_m8_nofsdbcst( libxsmm_generated_code*            io_generated_code,
                                                                                      const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                      const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                      const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                      const unsigned int                 i_m_blocking,
                                                                                      const unsigned int                 i_n_blocking );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_i8_ss_uu_emu_nofsdbcst( libxsmm_generated_code*            io_generated_code,
                                                                                          const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                          const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                          const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                          const unsigned int                 i_m_blocking,
                                                                                          const unsigned int                 i_n_blocking );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_m8_i8_ss_uu_emu_nofsdbcst( libxsmm_generated_code*            io_generated_code,
                                                                                             const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                             const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                             const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                             const unsigned int                 i_m_blocking,
                                                                                             const unsigned int                 i_n_blocking );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_bf16_emu_nofsdbcst( libxsmm_generated_code*            io_generated_code,
                                                                                      const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                      const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                      const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                      const unsigned int                 i_m_blocking,
                                                                                      const unsigned int                 i_n_blocking );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_f16_vnni_f16c( libxsmm_generated_code*            io_generated_code,
                                                                                const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                const unsigned int                 i_m_blocking,
                                                                                const unsigned int                 i_n_blocking );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_f16_vnni_f16c_acc_split( libxsmm_generated_code*            io_generated_code,
                                                                               const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                               const unsigned int                 i_m_blocking,
                                                                               const unsigned int                 i_n_blocking );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_f16_vnni_f16c_acc_merge( libxsmm_generated_code*            io_generated_code,
                                                                               const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                               const unsigned int                 i_m_blocking,
                                                                               const unsigned int                 i_n_blocking );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_m8_bf16_emu_nofsdbcst( libxsmm_generated_code*            io_generated_code,
                                                                                         const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                         const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                         const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                         const unsigned int                 i_m_blocking,
                                                                                         const unsigned int                 i_n_blocking );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_fsdbcst( libxsmm_generated_code*            io_generated_code,
                                                                           const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                           const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                           const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                           const unsigned int                 i_n_blocking,
                                                                           const unsigned int                 i_k_blocking );

/* zeroes (i_reduce == 0) or adds into the first set (i_reduce != 0) the extra accumulator sets of the fsdbcst kernel */
LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_fsdbcst_acc_sets( libxsmm_generated_code*            io_generated_code,
                                                                        const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                        const unsigned int                 i_n_blocking,
                                                                        const unsigned int                 i_reduce );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_loadNinterleave_A_pair_k_i8_to_bf16( libxsmm_generated_code*            io_generated_code,
                                                                                                       const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                                       const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                                       const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                                       unsigned int                       io_A_vreg,
                                                                                                       unsigned int                       i_tmp_vreg,
                                                                                                       unsigned int                       i_interleave_vreg,
                                                                                                       unsigned int                       i_m_blocking,
                                                                                                       unsigned int                       i_m  );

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
                                                                                  unsigned int                       io_A_vreg );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_process_vreg_A_for_i4i8 ( libxsmm_generated_code*            io_generated_code,
                                                                                  const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                  const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                  unsigned int                       i_m,
                                                                                  unsigned int                       i_m_blocking,
                                                                                  unsigned int                       io_A_vreg );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_load_A_ace( libxsmm_generated_code*            io_generated_code,
                                                                                const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                const unsigned int                 i_m_blocking,
                                                                                const unsigned int                 i_m_start,
                                                                                const unsigned int                 i_m_end,
                                                                                const unsigned int                 i_a_start,
                                                                                const unsigned int                 i_tmp_start,
                                                                                const unsigned int                 i_use_m_masking );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_load_B_ace( libxsmm_generated_code*            io_generated_code,
                                                                                const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                const unsigned int                 i_n_blocking,
                                                                                const unsigned int                 i_n_start,
                                                                                const unsigned int                 i_n_end,
                                                                                const unsigned int                 i_b_start,
                                                                                const unsigned int                 i_tmp_start,
                                                                                const unsigned int                 i_use_n_masking );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_load_B_k16_ace( libxsmm_generated_code*            io_generated_code,
                                                                                    const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                    const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                    const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                    const unsigned int                 i_n_blocking,
                                                                                    const unsigned int                 i_n_start,
                                                                                    const unsigned int                 i_n_end,
                                                                                    const unsigned int                 i_b_start );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_load_A_ace_fp6( libxsmm_generated_code*            io_generated_code,
                                                                                    const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                    const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                    const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                    const unsigned int                 i_m_blocking,
                                                                                    const unsigned int                 i_m_start,
                                                                                    const unsigned int                 i_m_end,
                                                                                    const unsigned int                 i_a_start,
                                                                                    const unsigned int                 i_tmp_start,
                                                                                    const unsigned int                 i_use_m_masking );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_load_B_ace_fp6( libxsmm_generated_code*            io_generated_code,
                                                                                    const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                    const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                    const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                    const unsigned int                 i_n_blocking,
                                                                                    const unsigned int                 i_n_start,
                                                                                    const unsigned int                 i_n_end,
                                                                                    const unsigned int                 i_b_start,
                                                                                    const unsigned int                 i_tmp_start,
                                                                                    const unsigned int                 i_use_n_masking );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_load_A_ace_fp32( libxsmm_generated_code*            io_generated_code,
                                                                                   const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                   const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                   const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                   const unsigned int                 i_m_blocking,
                                                                                   const unsigned int                 i_m_start,
                                                                                   const unsigned int                 i_m_end,
                                                                                   const unsigned int                 i_a_start,
                                                                                   const unsigned int                 i_tmp_start,
                                                                                   const unsigned int                 i_use_m_masking );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_load_B_ace_fp32( libxsmm_generated_code*            io_generated_code,
                                                                                   const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                   const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                   const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                   const unsigned int                 i_n_blocking,
                                                                                   const unsigned int                 i_n_start,
                                                                                   const unsigned int                 i_n_end,
                                                                                   const unsigned int                 i_b_start,
                                                                                   const unsigned int                 i_tmp_start,
                                                                                   const unsigned int                 i_use_n_masking );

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
                                                                                 const unsigned int                 i_a_mult );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_ace_load_bsr( libxsmm_generated_code*            io_generated_code,
                                                                                  const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                  const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                  const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                  const unsigned int                 i_m_blocking,
                                                                                  const unsigned int                 i_n_blocking );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_ace( libxsmm_generated_code*            io_generated_code,
                                                                         const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                         const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                         const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                         const unsigned int                 i_m_blocking,
                                                                         const unsigned int                 i_n_blocking );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_ace_unrollk4( libxsmm_generated_code*            io_generated_code,
                                                                                  const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                  const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                  const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                  const unsigned int                 i_m_blocking,
                                                                                  const unsigned int                 i_n_blocking );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_ace_mxfp8_mxfp4( libxsmm_generated_code*            io_generated_code,
                                                                                     const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                     const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                     const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                     const unsigned int                 i_m_blocking,
                                                                                     const unsigned int                 i_n_blocking );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_ace_fp32_via_bf16( libxsmm_generated_code*            io_generated_code,
                                                                                       const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                       const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                       const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                       const unsigned int                 i_m_blocking,
                                                                                       const unsigned int                 i_n_blocking );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_ace_hpc_load_trans_32bit( libxsmm_generated_code*            io_generated_code,
                                                                                 const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                 const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                 const unsigned int                 i_gp_reg_base,
                                                                                 const long long                    i_offset,
                                                                                 const long long                    i_ld_bytes,
                                                                                 const unsigned int                 i_valid_rows,
                                                                                 const unsigned int                 i_k_count,
                                                                                 const unsigned int                 i_dst_start );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_ace_hpc_load_trans_64bit( libxsmm_generated_code*            io_generated_code,
                                                                                 const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                 const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                 const unsigned int                 i_gp_reg_base,
                                                                                 const long long                    i_offset,
                                                                                 const long long                    i_ld_bytes,
                                                                                 const unsigned int                 i_valid_rows,
                                                                                 const unsigned int                 i_k_count,
                                                                                 const unsigned int                 i_dst_k0,
                                                                                 const unsigned int                 i_dst_k1 );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_ace_hpc( libxsmm_generated_code*            io_generated_code,
                                                                           const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                           const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                           const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                           const unsigned int                 i_m_blocking,
                                                                           const unsigned int                 i_n_blocking,
                                                                           const unsigned int                 i_k_blocking );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_ace_mxfp4_via_mxfp8( libxsmm_generated_code*            io_generated_code,
                                                                                         const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                         const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                         const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                         const unsigned int                 i_m_blocking,
                                                                                         const unsigned int                 i_n_blocking );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_ace_mxfp6_via_mxfp8( libxsmm_generated_code*            io_generated_code,
                                                                                         const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                         const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                         const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                         const unsigned int                 i_m_blocking,
                                                                                         const unsigned int                 i_n_blocking );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_ace_unrollk4_inline_trans( libxsmm_generated_code*            io_generated_code,
                                                                                               const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                               const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                               const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                               const unsigned int                 i_m_blocking,
                                                                                               const unsigned int                 i_n_blocking );

LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx512_microkernel_ace_unrollk8_inline_trans( libxsmm_generated_code*            io_generated_code,
                                                                                               const libxsmm_gp_reg_mapping*      i_gp_reg_mapping,
                                                                                               const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                                               const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                                               const unsigned int                 i_m_blocking,
                                                                                               const unsigned int                 i_n_blocking );

#endif /* GENERATOR_GEMM_AVX512_MICROKERNEL_H */

