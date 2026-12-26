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
 * Build: cc -O2 -DREAL=float|double -I<tree>/include br_sweep.c -ldl (br_sweep.sh, plan_diff.sh);
 *   -DBRS_BF16 (A/B BF16 in VNNI layout, C F32) or -DBRS_I8 (A/B I8 in VNNI layout, C I32) instead of REAL:
 *   the VNNI pack factor of the build's target (libxsmm_cpuid_dot_pack_factor), only K that are a multiple of it.
 * Usage: br_sweep <libxsmm base> <libxsmm new> <M | -> [NMAX [KMAX]]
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

#if defined(BRS_BF16)
typedef unsigned short TAB;
typedef float TC;
# define DT_AB LIBXSMM_DATATYPE_BF16
# define DT_C LIBXSMM_DATATYPE_F32
#elif defined(BRS_I8)
typedef signed char TAB;
typedef int TC;
# define DT_AB LIBXSMM_DATATYPE_I8
# define DT_C LIBXSMM_DATATYPE_I32
#else
# if !defined(REAL)
#   define REAL float
# endif
typedef REAL TAB;
typedef REAL TC;
# define DT_AB ((sizeof(REAL) == 4) ? LIBXSMM_DATATYPE_F32 : LIBXSMM_DATATYPE_F64)
# define DT_C DT_AB
#endif
#if defined(BRS_BF16) || defined(BRS_I8)
# define BRS_LP
#endif
#if !defined(RTLD_DEEPBIND)
# define RTLD_DEEPBIND 0
#endif

typedef libxsmm_gemm_shape (*shape_fn)(libxsmm_blasint, libxsmm_blasint, libxsmm_blasint,
  libxsmm_blasint, libxsmm_blasint, libxsmm_blasint,
  libxsmm_datatype, libxsmm_datatype, libxsmm_datatype, libxsmm_datatype);
typedef libxsmm_gemm_batch_reduce_config (*brcfg_fn)(libxsmm_gemm_batch_reduce_type,
  libxsmm_blasint, libxsmm_blasint, unsigned char);
typedef libxsmm_gemmfunction (*dispatch_fn)(libxsmm_gemm_shape, libxsmm_bitfield,
  libxsmm_bitfield, libxsmm_gemm_batch_reduce_config);
typedef void (*init_fn)(void);
typedef int (*pack_fn)(libxsmm_datatype);

typedef struct { shape_fn shape; brcfg_fn brcfg; dispatch_fn dispatch; pack_fn pack; } lib_t;

static double now_us(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return 1e6 * (double)t.tv_sec + 1e-3 * (double)t.tv_nsec;
}

static int load(const char* path, lib_t* lib) {
  void *const h = dlopen(path, RTLD_NOW | RTLD_LOCAL | RTLD_DEEPBIND);
  init_fn init;
  if (NULL == h) { fprintf(stderr, "dlopen %s: %s\n", path, dlerror()); return 0; }
  *(void**)&lib->shape = dlsym(h, "libxsmm_create_gemm_shape");
  *(void**)&lib->brcfg = dlsym(h, "libxsmm_create_gemm_batch_reduce_config");
  *(void**)&lib->dispatch = dlsym(h, "libxsmm_dispatch_brgemm");
  *(void**)&lib->pack = dlsym(h, "libxsmm_cpuid_dot_pack_factor");
  *(void**)&init = dlsym(h, "libxsmm_init");
  if (NULL == lib->shape || NULL == lib->brcfg || NULL == lib->dispatch || NULL == lib->pack || NULL == init) {
    fprintf(stderr, "dlsym %s: %s\n", path, dlerror()); return 0;
  }
  init(); /* target arch (pack factor) */
  return 1;
}

static TAB to_ab(int v) {
#if defined(BRS_BF16)
  const float f = (float)v;
  unsigned int u;
  memcpy(&u, &f, sizeof(u));
  return (TAB)(u >> 16); /* small integers are exact in BF16 */
#else
  return (TAB)v;
#endif
}

static double run(libxsmm_gemmfunction kernel, libxsmm_gemm_param* param, int reps) {
  const double t0 = now_us();
  int r;
  for (r = 0; r < reps; ++r) kernel(param);
  return now_us() - t0;
}

int main(int argc, char* argv[]) {
  const libxsmm_datatype dt = DT_AB, dtc = DT_C;
#if defined(BRS_LP)
  const libxsmm_bitfield flags = LIBXSMM_GEMM_FLAG_VNNI_A;
#else
  const libxsmm_bitfield flags = LIBXSMM_GEMM_FLAG_NONE;
#endif
  const int list = (3 < argc && 0 == strcmp("-", argv[3]));
  const int mfix = (3 < argc && !list) ? atoi(argv[3]) : 0;
  const int nmax = (4 < argc) ? atoi(argv[4]) : 100, kmax = (5 < argc) ? atoi(argv[5]) : 100;
  const double target = getenv("BRS_TARGET_US") ? atof(getenv("BRS_TARGET_US")) : 200.0;
  const int rounds = getenv("BRS_ROUNDS") ? atoi(getenv("BRS_ROUNDS")) : 3;
  const long small = getenv("BRS_SMALL") ? atol(getenv("BRS_SMALL")) : 100000;
  const int fixed = getenv("BRS_COUNT") ? atoi(getenv("BRS_COUNT")) : 0, cmax = (16 < fixed) ? fixed : 16;
  const int jit_only = getenv("BRS_JIT_ONLY") ? atoi(getenv("BRS_JIT_ONLY")) : 0;
  int *shapes = NULL, nshapes = 0, s, mmax = mfix, n, k, m, vnni = 1;
  size_t sa, sb, sc;
  signed char *av, *bv, *cv;
  TAB *ak, *bk;
  TC *cw;
  double *cref;
  lib_t lib[2];
  size_t i;
  if (6 < argc || 4 > argc || (!list && 0 >= mfix) || 0 >= nmax || 0 >= kmax || 0 >= rounds) {
    fprintf(stderr, "Usage: %s <libxsmm base> <libxsmm new> <M | - (\"M N K\" lines on stdin)> [NMAX [KMAX]]\n", argv[0]);
    return EXIT_FAILURE;
  }
  if (!load(argv[1], lib + 0) || !load(argv[2], lib + 1)) return EXIT_FAILURE;
#if defined(BRS_LP)
  vnni = lib[1].pack(dt);
  if (0 >= vnni || vnni != lib[0].pack(dt)) {
    fprintf(stderr, "VNNI pack factors differ or invalid: %d %d\n", lib[0].pack(dt), vnni);
    return EXIT_FAILURE;
  }
#endif
  if (list) {
    int cap = 0, x[3];
    mmax = 0;
    while (3 == scanf("%d %d %d", x, x + 1, x + 2)) {
      if (0 >= x[0] || 0 >= x[1] || 0 >= x[2] || x[1] > nmax || x[2] > kmax || 0 != x[2] % vnni) continue;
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
  av = (signed char*)malloc(sa); bv = (signed char*)malloc(sb); cv = (signed char*)malloc(sc);
  ak = (TAB*)malloc(sizeof(TAB) * sa); bk = (TAB*)malloc(sizeof(TAB) * sb);
  cw = (TC*)malloc(sizeof(TC) * sc); cref = (double*)malloc(sizeof(double) * sc);
  if (NULL == av || NULL == bv || NULL == cv || NULL == ak || NULL == bk || NULL == cw || NULL == cref) return EXIT_FAILURE;
  /* small integers: every summation order gives the exact result */
  srand(1);
  for (i = 0; i < sa; ++i) { av[i] = (signed char)(rand() % 5 - 2); ak[i] = to_ab(av[i]); }
  for (i = 0; i < sb; ++i) { bv[i] = (signed char)(rand() % 5 - 2); bk[i] = to_ab(bv[i]); }
  for (i = 0; i < sc; ++i) cv[i] = (signed char)(rand() % 5 - 2);

  for (s = 0; s < nshapes; ++s) {
    if (list) { m = shapes[3 * s]; n = shapes[3 * s + 1]; k = shapes[3 * s + 2]; }
    else { m = mfix; n = 1 + s / kmax; k = 1 + s % kmax; if (0 != k % vnni) continue; }
    if (jit_only) { /* code generation only (plans: LIBXSMM_*_GEMM_RB_VERBOSE=1, any LIBXSMM_TARGET) */
      const libxsmm_gemm_shape shape = lib[1].shape(m, n, k, m, k, m, dt, dt, dtc, dtc);
      const libxsmm_gemm_batch_reduce_config brcfg = lib[1].brcfg(LIBXSMM_GEMM_BATCH_REDUCE_STRIDE,
        (libxsmm_blasint)(sizeof(TAB) * m * k), (libxsmm_blasint)(sizeof(TAB) * k * n), 0);
      if (NULL == lib[1].dispatch(shape, flags, LIBXSMM_GEMM_PREFETCH_NONE, brcfg)) printf("%d %d %d JIT-ERROR\n", m, n, k);
      continue;
    }
    {
      const int count = (0 < fixed) ? fixed : (((long)m * n * k <= small) ? 16 : 8);
      unsigned long long cnt = (unsigned long long)count;
      libxsmm_gemmfunction kernel[2];
      libxsmm_gemm_param param;
      double jit[2], best[2] = { 0, 0 }, t1;
      int ok[2], l, r, j, p, reps;
      for (i = 0; i < (size_t)m * n; ++i) cref[i] = cv[i];
      for (j = 0; j < count; ++j) {
        const signed char *const aj = av + (size_t)j * m * k, *const bj = bv + (size_t)j * k * n;
        for (r = 0; r < n; ++r) for (p = 0; p < k; ++p) {
          const double b1 = bj[r * k + p];
          for (l = 0; l < m; ++l) cref[r * m + l] += aj[p * m + l] * b1;
        }
      }
      if (1 < vnni) { /* A of every batch in VNNI layout: (k / vnni, m, k % vnni) */
        for (j = 0; j < count; ++j) {
          const signed char *const aj = av + (size_t)j * m * k;
          TAB *const akj = ak + (size_t)j * m * k;
          for (p = 0; p < k; ++p) for (l = 0; l < m; ++l) {
            akj[((size_t)(p / vnni) * m + l) * vnni + p % vnni] = to_ab(aj[p * m + l]);
          }
        }
      }
      memset(&param, 0, sizeof(param));
      param.a.primary = ak; param.b.primary = bk; param.c.primary = cw;
      param.op.tertiary = &cnt;
      for (l = 0; l < 2; ++l) {
        const libxsmm_gemm_shape shape = lib[l].shape(m, n, k, m, k, m, dt, dt, dtc, dtc);
        const libxsmm_gemm_batch_reduce_config brcfg = lib[l].brcfg(LIBXSMM_GEMM_BATCH_REDUCE_STRIDE,
          (libxsmm_blasint)(sizeof(TAB) * m * k), (libxsmm_blasint)(sizeof(TAB) * k * n), 0);
        const double t0 = now_us();
        kernel[l] = lib[l].dispatch(shape, flags, LIBXSMM_GEMM_PREFETCH_NONE, brcfg);
        jit[l] = now_us() - t0;
        ok[l] = (NULL != kernel[l]);
        if (ok[l]) {
          for (i = 0; i < (size_t)m * n; ++i) cw[i] = (TC)cv[i];
          kernel[l](&param);
          for (i = 0; i < (size_t)m * n; ++i) if ((double)cw[i] != cref[i]) { ok[l] = 0; break; }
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
  free(av); free(bv); free(cv); free(ak); free(bk); free(cw); free(cref); free(shapes);
  return EXIT_SUCCESS;
}
