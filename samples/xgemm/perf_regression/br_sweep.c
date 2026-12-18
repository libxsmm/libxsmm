/******************************************************************************
* Copyright (c) Intel Corporation - All rights reserved.                      *
* This file is part of the LIBXSMM library.                                   *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/libxsmm/libxsmm/                    *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
/* Strided BRGEMM sweep (NN, beta=1, minimal LDs) of two libxsmm builds loaded into one process,
 * measured interleaved on the same core.
 * Build: cc -O2 -DREAL=float|double -I<tree>/include br_sweep.c -ldl (br_sweep.sh, plan_diff.sh)
 * Usage: br_sweep <libxsmm.so base> <libxsmm.so new> <M | -> [NMAX [KMAX]]
 *   M: all N, K up to NMAX, KMAX (default 100); "-": "M N K" lines from stdin.
 * Prints per shape: "M N K count gflops_base gflops_new new/base jit_us_base jit_us_new ok_base ok_new".
 * Inputs are small integers, so every summation order gives the exact result: ok=1 means bit-exact.
 * Env: BRS_TARGET_US (time per measurement, default 200), BRS_ROUNDS (default 3),
 *      BRS_SMALL (M*N*K up to which count=16, otherwise 8; default 100000), BRS_COUNT (fixed count),
 *      BRS_JIT_ONLY=1 (generate the new build's kernels only, e.g., plans with LIBXSMM_X86_GEMM_RB_VERBOSE=1). */
#include <libxsmm.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if !defined(REAL)
# define REAL float
#endif

typedef libxsmm_gemm_shape (*shape_fn)(libxsmm_blasint, libxsmm_blasint, libxsmm_blasint,
  libxsmm_blasint, libxsmm_blasint, libxsmm_blasint,
  libxsmm_datatype, libxsmm_datatype, libxsmm_datatype, libxsmm_datatype);
typedef libxsmm_gemm_batch_reduce_config (*brcfg_fn)(libxsmm_gemm_batch_reduce_type,
  libxsmm_blasint, libxsmm_blasint, unsigned char);
typedef libxsmm_gemmfunction (*dispatch_fn)(libxsmm_gemm_shape, libxsmm_bitfield,
  libxsmm_bitfield, libxsmm_gemm_batch_reduce_config);

typedef struct { shape_fn shape; brcfg_fn brcfg; dispatch_fn dispatch; } lib_t;

static double now_us(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return 1e6 * (double)t.tv_sec + 1e-3 * (double)t.tv_nsec;
}

static int load(const char* path, lib_t* lib) {
  void *const h = dlopen(path, RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND);
  if (NULL == h) { fprintf(stderr, "dlopen %s: %s\n", path, dlerror()); return 0; }
  *(void**)&lib->shape = dlsym(h, "libxsmm_create_gemm_shape");
  *(void**)&lib->brcfg = dlsym(h, "libxsmm_create_gemm_batch_reduce_config");
  *(void**)&lib->dispatch = dlsym(h, "libxsmm_dispatch_brgemm");
  if (NULL == lib->shape || NULL == lib->brcfg || NULL == lib->dispatch) {
    fprintf(stderr, "dlsym %s: %s\n", path, dlerror()); return 0;
  }
  return 1;
}

static double run(libxsmm_gemmfunction kernel, libxsmm_gemm_param* param, int reps) {
  const double t0 = now_us();
  int r;
  for (r = 0; r < reps; ++r) kernel(param);
  return now_us() - t0;
}

int main(int argc, char* argv[]) {
  const libxsmm_datatype dt = (sizeof(REAL) == 4) ? LIBXSMM_DATATYPE_F32 : LIBXSMM_DATATYPE_F64;
  const int list = (3 < argc && 0 == strcmp("-", argv[3]));
  const int mfix = (3 < argc && !list) ? atoi(argv[3]) : 0;
  const int nmax = (4 < argc) ? atoi(argv[4]) : 100, kmax = (5 < argc) ? atoi(argv[5]) : 100;
  const double target = getenv("BRS_TARGET_US") ? atof(getenv("BRS_TARGET_US")) : 200.0;
  const int rounds = getenv("BRS_ROUNDS") ? atoi(getenv("BRS_ROUNDS")) : 3;
  const long small = getenv("BRS_SMALL") ? atol(getenv("BRS_SMALL")) : 100000;
  const int fixed = getenv("BRS_COUNT") ? atoi(getenv("BRS_COUNT")) : 0, cmax = (16 < fixed) ? fixed : 16;
  const int jit_only = getenv("BRS_JIT_ONLY") ? atoi(getenv("BRS_JIT_ONLY")) : 0;
  int *shapes = NULL, nshapes = 0, s, mmax = mfix, n, k, m;
  size_t sa, sb, sc;
  REAL *a, *b, *c0, *cref, *cw;
  lib_t lib[2];
  size_t i;
  if (6 < argc || 4 > argc || (!list && 0 >= mfix) || 0 >= nmax || 0 >= kmax || 0 >= rounds) {
    fprintf(stderr, "Usage: %s <libxsmm.so base> <libxsmm.so new> <M | - (\"M N K\" lines on stdin)> [NMAX [KMAX]]\n", argv[0]);
    return EXIT_FAILURE;
  }
  if (list) {
    int cap = 0, x[3];
    mmax = 0;
    while (3 == scanf("%d %d %d", x, x + 1, x + 2)) {
      if (0 >= x[0] || 0 >= x[1] || 0 >= x[2] || x[1] > nmax || x[2] > kmax) continue;
      if (nshapes == cap) {
        cap = 2 * cap + 64;
        shapes = (int*)realloc(shapes, sizeof(int) * 3 * cap);
        if (NULL == shapes) return EXIT_FAILURE;
      }
      memcpy(shapes + 3 * nshapes++, x, sizeof(x));
      if (mmax < x[0]) mmax = x[0];
    }
  }
  else nshapes = nmax * kmax;
  sa = (size_t)mmax * kmax * cmax; sb = (size_t)kmax * nmax * cmax; sc = (size_t)mmax * nmax;
  if (!load(argv[1], lib + 0) || !load(argv[2], lib + 1)) return EXIT_FAILURE;
  a = (REAL*)malloc(sizeof(REAL) * sa); b = (REAL*)malloc(sizeof(REAL) * sb);
  c0 = (REAL*)malloc(sizeof(REAL) * sc); cref = (REAL*)malloc(sizeof(REAL) * sc);
  cw = (REAL*)malloc(sizeof(REAL) * sc);
  if (NULL == a || NULL == b || NULL == c0 || NULL == cref || NULL == cw) return EXIT_FAILURE;
  /* small integers: every summation order gives the exact result */
  srand(1);
  for (i = 0; i < sa; ++i) a[i] = (REAL)(rand() % 5 - 2);
  for (i = 0; i < sb; ++i) b[i] = (REAL)(rand() % 5 - 2);
  for (i = 0; i < sc; ++i) c0[i] = (REAL)(rand() % 5 - 2);

  for (s = 0; s < nshapes; ++s) {
    if (list) { m = shapes[3 * s]; n = shapes[3 * s + 1]; k = shapes[3 * s + 2]; }
    else { m = mfix; n = 1 + s / kmax; k = 1 + s % kmax; }
    if (jit_only) { /* code generation only (plans: LIBXSMM_X86_GEMM_RB_VERBOSE=1, any LIBXSMM_TARGET) */
      const libxsmm_gemm_shape shape = lib[1].shape(m, n, k, m, k, m, dt, dt, dt, dt);
      const libxsmm_gemm_batch_reduce_config brcfg = lib[1].brcfg(LIBXSMM_GEMM_BATCH_REDUCE_STRIDE,
        (libxsmm_blasint)(sizeof(REAL) * m * k), (libxsmm_blasint)(sizeof(REAL) * k * n), 0);
      if (NULL == lib[1].dispatch(shape, LIBXSMM_GEMM_FLAG_NONE, LIBXSMM_GEMM_PREFETCH_NONE, brcfg)) printf("%d %d %d JIT-ERROR\n", m, n, k);
      continue;
    }
    {
      const int count = (0 < fixed) ? fixed : (((long)m * n * k <= small) ? 16 : 8);
      unsigned long long cnt = (unsigned long long)count;
      libxsmm_gemmfunction kernel[2];
      libxsmm_gemm_param param;
      double jit[2], best[2] = { 0, 0 }, t1;
      int ok[2], l, r, j, p, reps;
      for (i = 0; i < (size_t)m * n; ++i) cref[i] = c0[i];
      for (j = 0; j < count; ++j) {
        const REAL *const aj = a + (size_t)j * m * k, *const bj = b + (size_t)j * k * n;
        for (r = 0; r < n; ++r) for (p = 0; p < k; ++p) {
          const REAL bv = bj[r * k + p];
          for (l = 0; l < m; ++l) cref[r * m + l] += aj[p * m + l] * bv;
        }
      }
      memset(&param, 0, sizeof(param));
      param.a.primary = a; param.b.primary = b; param.c.primary = cw;
      param.op.tertiary = &cnt;
      for (l = 0; l < 2; ++l) {
        const libxsmm_gemm_shape shape = lib[l].shape(m, n, k, m, k, m, dt, dt, dt, dt);
        const libxsmm_gemm_batch_reduce_config brcfg = lib[l].brcfg(LIBXSMM_GEMM_BATCH_REDUCE_STRIDE,
          (libxsmm_blasint)(sizeof(REAL) * m * k), (libxsmm_blasint)(sizeof(REAL) * k * n), 0);
        const double t0 = now_us();
        kernel[l] = lib[l].dispatch(shape, LIBXSMM_GEMM_FLAG_NONE, LIBXSMM_GEMM_PREFETCH_NONE, brcfg);
        jit[l] = now_us() - t0;
        ok[l] = (NULL != kernel[l]);
        if (ok[l]) {
          memcpy(cw, c0, sizeof(REAL) * m * n);
          kernel[l](&param);
          for (i = 0; i < (size_t)m * n; ++i) if (cw[i] != cref[i]) { ok[l] = 0; break; }
        }
      }
      if (!ok[0] || !ok[1]) {
        printf("%d %d %d %d 0 0 0 %.1f %.1f %d %d\n", m, n, k, count, jit[0], jit[1], ok[0], ok[1]);
        continue;
      }
      t1 = run(kernel[0], &param, 1);
      reps = (int)(target / (t1 > 0.01 ? t1 : 0.01));
      if (1 > reps) reps = 1;
      for (r = 0; r < rounds; ++r) {
        for (j = 0; j < 2; ++j) {
          const int x = (r & 1) ^ j; /* alternate which build runs first */
          const double t = run(kernel[x], &param, reps);
          if (0 == best[x] || t < best[x]) best[x] = t;
        }
      }
      {
        const double flops = 2.0 * m * n * k * count * reps * 1e-3; /* GFLOP/s with microseconds */
        printf("%d %d %d %d %.3f %.3f %.4f %.1f %.1f 1 1\n", m, n, k, count, flops / best[0], flops / best[1],
          best[0] / best[1], jit[0], jit[1]);
      }
    }
  }
  printf("DONE\n");
  free(a); free(b); free(c0); free(cref); free(cw); free(shapes);
  return EXIT_SUCCESS;
}
