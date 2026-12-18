/******************************************************************************
* Copyright (c) Intel Corporation - All rights reserved.                      *
* This file is part of the LIBXSMM library.                                   *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/libxsmm/libxsmm/                    *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
/* Cold-C benchmark: one JIT GEMM kernel, hot A/B, C cycled through many buffers (random order) so that C comes from
   L3/memory. Usage: cold_c <shape-file> [F32|F64] [beta 0|1] [C footprint MB] [reps]
   Shape file lines: m n k lda ldb ldc. Prints: m n k lda ldb ldc gflops_hot gflops_cold */
#include <libxsmm.h>
#include <libxsmm_utils.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double run( libxsmm_gemmfunction i_kernel, const void* i_a, const void* i_b, char** i_c, const unsigned int* i_order,
                   unsigned int i_nbuf, unsigned int i_reps, double i_flops ) {
  libxsmm_gemm_param l_param;
  libxsmm_timer_tickint l_start;
  unsigned int l_r, l_i;
  double l_best = 0.0;
  memset( &l_param, 0, sizeof(l_param) );
  l_param.a.primary = (void*)i_a;
  l_param.b.primary = (void*)i_b;
  for ( l_r = 0; l_r < i_reps; ++l_r ) {
    double l_t;
    l_start = libxsmm_timer_tick();
    for ( l_i = 0; l_i < i_nbuf; ++l_i ) {
      l_param.c.primary = i_c[i_order[l_i]];
      i_kernel( &l_param );
    }
    l_t = libxsmm_timer_duration( l_start, libxsmm_timer_tick() );
    if ( l_t > 0.0 && (i_flops * i_nbuf / l_t) > l_best ) l_best = i_flops * i_nbuf / l_t;
  }
  return l_best * 1e-9;
}

int main( int argc, char* argv[] ) {
  FILE* l_file = (argc > 1) ? fopen( argv[1], "r" ) : NULL;
  const int l_dp = (argc > 2) && (0 == strcmp( argv[2], "F64" ));
  const int l_beta = (argc > 3) ? atoi( argv[3] ) : 1;
  const double l_mb = (argc > 4) ? atof( argv[4] ) : 512.0;
  const unsigned int l_reps = (argc > 5) ? (unsigned int)atoi( argv[5] ) : 5;
  const libxsmm_datatype l_dt = l_dp ? LIBXSMM_DATATYPE_F64 : LIBXSMM_DATATYPE_F32;
  const size_t l_ts = l_dp ? 8 : 4;
  int m, n, k, lda, ldb, ldc;
  if ( NULL == l_file ) {
    fprintf( stderr, "usage: %s <shape-file> [F32|F64] [beta] [MB] [reps]\n", argv[0] );
    return 1;
  }
  libxsmm_init();
  while ( 6 == fscanf( l_file, "%d %d %d %d %d %d", &m, &n, &k, &lda, &ldb, &ldc ) ) {
    const libxsmm_gemm_shape l_shape = libxsmm_create_gemm_shape( m, n, k, lda, ldb, ldc, l_dt, l_dt, l_dt, l_dt );
    const libxsmm_gemmfunction l_kernel = libxsmm_dispatch_gemm( l_shape, (0 == l_beta) ? LIBXSMM_GEMM_FLAG_BETA_0 : LIBXSMM_GEMM_FLAG_NONE,
                                                                 LIBXSMM_GEMM_PREFETCH_NONE );
    /* cache-line slots: page-rounded small C tiles would touch only a fraction of the footprint */
    const size_t l_csize = ((size_t)ldc * n * l_ts + 63) / 64 * 64;
    const unsigned int l_nbuf = (unsigned int)LIBXSMM_MAX( 1, (size_t)(l_mb * 1048576.0) / l_csize );
    char* l_a = (char*)libxsmm_aligned_malloc( (size_t)lda * k * l_ts, 64 );
    char* l_b = (char*)libxsmm_aligned_malloc( (size_t)ldb * n * l_ts, 64 );
    char* l_cmem = (char*)libxsmm_aligned_malloc( l_csize * l_nbuf, 4096 );
    char** l_c = (char**)malloc( sizeof(char*) * l_nbuf );
    unsigned int* l_order = (unsigned int*)malloc( sizeof(unsigned int) * l_nbuf );
    unsigned int* l_zero = (unsigned int*)calloc( l_nbuf, sizeof(unsigned int) );
    const double l_flops = 2.0 * m * n * k;
    unsigned int l_i;
    if ( NULL == l_kernel || NULL == l_a || NULL == l_b || NULL == l_cmem || NULL == l_c || NULL == l_order || NULL == l_zero ) {
      printf( "%5d %5d %5d %5d %5d %5d FAILED\n", m, n, k, lda, ldb, ldc );
      continue;
    }
    memset( l_a, 0, (size_t)lda * k * l_ts );
    memset( l_b, 0, (size_t)ldb * n * l_ts );
    memset( l_cmem, 0, l_csize * l_nbuf );
    for ( l_i = 0; l_i < l_nbuf; ++l_i ) {
      l_c[l_i] = l_cmem + l_csize * l_i;
      l_order[l_i] = l_i;
    }
    srand( 1 );
    for ( l_i = l_nbuf - 1; l_i > 0; --l_i ) {
      const unsigned int l_j = (unsigned int)rand() % (l_i + 1), l_t = l_order[l_i];
      l_order[l_i] = l_order[l_j];
      l_order[l_j] = l_t;
    }
    /* hot: the same C l_nbuf times; cold: all buffers once per repetition */
    printf( "%5d %5d %5d %5d %5d %5d %9.2f %9.2f\n", m, n, k, lda, ldb, ldc,
            run( l_kernel, l_a, l_b, l_c, l_zero, l_nbuf, l_reps, l_flops ),
            run( l_kernel, l_a, l_b, l_c, l_order, l_nbuf, l_reps, l_flops ) );
    fflush( stdout );
    libxsmm_free( l_a ); libxsmm_free( l_b ); libxsmm_free( l_cmem );
    free( l_c ); free( l_order ); free( l_zero );
  }
  fclose( l_file );
  libxsmm_finalize();
  return 0;
}
