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
#include <libxsmm_source.h>

/* Non-batch-reduce extended GEMMs that differ only in their fused ops must not share a cached
 * kernel, independent of the dispatch order (see libxsmm/libxsmm#1145). */

#if !defined(GEMMEXT_EPSILON)
# define GEMMEXT_EPSILON 1E-4
#endif

#define GEMMEXT_NVARIANTS 4


LIBXSMM_INLINE void gemmext_fill(float* data, size_t size, unsigned int seed)
{
  size_t i;
  for (i = 0; i < size; ++i) {
    seed = seed * 1103515245u + 12345u;
    data[i] = ((float)((seed >> 16) & 0xFF) / 255.0f) - 0.5f;
  }
}


/* variant 0: plain, 1: ReLU on C, 2: column-bias add, 3: column-bias add with a different ldd */
LIBXSMM_INLINE libxsmm_gemmfunction_ext gemmext_dispatch(libxsmm_blasint m, libxsmm_blasint n, libxsmm_blasint k, int variant)
{
  const libxsmm_gemm_shape shape = libxsmm_create_gemm_shape(m, n, k, m, k, m,
    LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32);
  libxsmm_gemm_batch_reduce_config brconfig;
  libxsmm_gemm_ext_unary_argops argops;
  libxsmm_gemm_ext_binary_postops postops;
  memset(&brconfig, 0, sizeof(brconfig));
  memset(&argops, 0, sizeof(argops));
  memset(&postops, 0, sizeof(postops));
  brconfig.br_type = LIBXSMM_GEMM_BATCH_REDUCE_NONE;
  if (1 == variant) {
    argops.cp_unary_type = LIBXSMM_MELTW_TYPE_UNARY_RELU;
    argops.ldcp = m;
  }
  else if (2 <= variant) {
    postops.d_in_type = LIBXSMM_DATATYPE_F32;
    postops.d_binary_type = LIBXSMM_MELTW_TYPE_BINARY_ADD;
    postops.d_binary_flags = LIBXSMM_MELTW_FLAG_BINARY_BCAST_COL_IN_0;
    postops.ldd = (2 == variant ? m : (m + 8));
  }
  return libxsmm_dispatch_brgemm_ext(shape, LIBXSMM_GEMM_FLAGS('N', 'N') | LIBXSMM_GEMM_FLAG_BETA_0,
    LIBXSMM_GEMM_PREFETCH_NONE, brconfig, argops, postops);
}


LIBXSMM_INLINE int gemmext_check(libxsmm_gemmfunction_ext kernel, libxsmm_blasint m, libxsmm_blasint n, libxsmm_blasint k, int variant)
{
  float *const a = (float*)malloc(sizeof(float) * m * k);
  float *const b = (float*)malloc(sizeof(float) * k * n);
  float *const c = (float*)malloc(sizeof(float) * m * n);
  float *const d = (float*)malloc(sizeof(float) * m);
  libxsmm_gemm_ext_param param;
  int result = EXIT_SUCCESS;
  libxsmm_blasint i, j, l;

  if (NULL == a || NULL == b || NULL == c || NULL == d) {
    free(a); free(b); free(c); free(d);
    return EXIT_FAILURE;
  }
  gemmext_fill(a, (size_t)m * k, 1u);
  gemmext_fill(b, (size_t)k * n, 2u);
  gemmext_fill(d, (size_t)m, 3u);
  memset(c, 0, sizeof(float) * m * n);

  memset(&param, 0, sizeof(param));
  param.a.primary = a;
  param.b.primary = b;
  param.c.primary = c;
  param.d.primary = d;
  kernel(&param);

  for (j = 0; j < n && EXIT_SUCCESS == result; ++j) {
    for (i = 0; i < m; ++i) {
      double expect = (2 <= variant ? d[i] : 0);
      for (l = 0; l < k; ++l) expect += (double)a[l * m + i] * b[j * k + l];
      if (1 == variant && 0 > expect) expect = 0;
      if (!(LIBXSMM_ABS(expect - c[j * m + i]) <= GEMMEXT_EPSILON)) { /* also rejects NaN */
        fprintf(stderr, "ERROR: variant=%i m=%i n=%i k=%i mismatch at (%i,%i): %f != %f\n",
          variant, (int)m, (int)n, (int)k, (int)i, (int)j, expect, c[j * m + i]);
        result = EXIT_FAILURE;
        break;
      }
    }
  }

  free(a); free(b); free(c); free(d);
  return result;
}


/* dispatch all variants of a shape in the given order, require distinct kernels and correct results */
LIBXSMM_INLINE int gemmext_run(libxsmm_blasint m, libxsmm_blasint n, libxsmm_blasint k, int reverse)
{
  libxsmm_gemmfunction_ext kernels[GEMMEXT_NVARIANTS];
  int result = EXIT_SUCCESS, i, j;

  for (i = 0; i < GEMMEXT_NVARIANTS; ++i) {
    const int variant = (0 == reverse ? i : (GEMMEXT_NVARIANTS - 1 - i));
    kernels[variant] = gemmext_dispatch(m, n, k, variant);
    if (NULL == kernels[variant]) {
      fprintf(stderr, "ERROR: variant=%i m=%i n=%i k=%i could not be dispatched!\n", variant, (int)m, (int)n, (int)k);
      return EXIT_FAILURE;
    }
  }
  for (i = 0; i < GEMMEXT_NVARIANTS; ++i) {
    for (j = i + 1; j < GEMMEXT_NVARIANTS; ++j) {
      if (kernels[i] == kernels[j]) {
        fprintf(stderr, "ERROR: m=%i n=%i k=%i variants %i and %i share a kernel!\n", (int)m, (int)n, (int)k, i, j);
        result = EXIT_FAILURE;
      }
    }
  }
  for (i = 0; i < GEMMEXT_NVARIANTS && EXIT_SUCCESS == result; ++i) {
    result = gemmext_check(kernels[i], m, n, k, i);
  }
  return result;
}


int main(void)
{
  /* distinct shapes such that the reverse order starts with an empty cache for its shape */
  int result = gemmext_run(16, 8, 24, 0/*plain first*/);
  if (EXIT_SUCCESS == result) result = gemmext_run(24, 8, 16, 1/*fused first*/);
  return result;
}
