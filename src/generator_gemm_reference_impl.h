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
#ifndef GENERATOR_GEMM_REFERENCE_IMPL_H
#define GENERATOR_GEMM_REFERENCE_IMPL_H

LIBXSMM_API_INTERN
void libxsmm_reference_gemm(void *param, const libxsmm_gemm_descriptor *i_xgemm_desc);

LIBXSMM_API_INTERN
void libxsmm_reference_packed_gemm(void *param, const libxsmm_gemm_descriptor *i_xgemm_desc);

/** Non-zero if the reference implementation covers the GEMM configuration. */
LIBXSMM_API_INTERN
unsigned int libxsmm_reference_gemm_supported(const libxsmm_gemm_descriptor *i_xgemm_desc);

#endif /* GENERATOR_GEMM_REFERENCE_IMPL_H */


