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
#ifndef GENERATOR_GEMM_AVX_AVX2_INNER_PRODUCT_MICROKERNEL_H
#define GENERATOR_GEMM_AVX_AVX2_INNER_PRODUCT_MICROKERNEL_H

#include "generator_gemm_sse_avx_avx2_avx512_inner_product.h"

/* constants of the k-steps, kept in registers for the whole kernel */
LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx_avx2_inner_product_setup( libxsmm_generated_code*       io_generated_code,
                                                                             const libxsmm_gemm_ip_config* i_cfg );

/* one k-step of an i_mb x i_nb block with VEX encodings and without masking (AVX, AVX2):
 * F32/F64, up-converted BF16 and (AVX2) up-converted F16 */
LIBXSMM_API_INTERN void libxsmm_generator_gemm_avx_avx2_inner_product_kstep( libxsmm_generated_code*        io_generated_code,
                                                                             const libxsmm_gemm_ip_config*  i_cfg,
                                                                             const libxsmm_gemm_descriptor* i_xgemm_desc,
                                                                             unsigned int                   i_mb,
                                                                             unsigned int                   i_nb,
                                                                             unsigned int                   i_acc,
                                                                             int                            i_k_disp,
                                                                             unsigned int                   i_kind );

#endif /* GENERATOR_GEMM_AVX_AVX2_INNER_PRODUCT_MICROKERNEL_H */
