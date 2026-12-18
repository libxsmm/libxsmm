/******************************************************************************
* Copyright (c) Intel Corporation - All rights reserved.                      *
* This file is part of the LIBXSMM library.                                   *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/libxsmm/libxsmm/                    *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
/* Dumps one line per (arch, dtype, flags, shape) with size and hash of the JIT code;
   diffing the output of two builds proves byte-identical code generation (codegen_check.sh). */
#include <libxsmm.h>
#include <libxsmm_generator.h>
#include "libxsmm_main.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BUF_SIZE (4u << 20)

typedef struct { const char* name; int id; } arch_t;
typedef struct { const char* name; libxsmm_datatype a, b, comp, c; int vnni_a; } dtype_t;

static unsigned long long fnv1a(const unsigned char* p, size_t n) {
  unsigned long long h = 1469598103934665603ULL; size_t i;
  for (i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
  return h;
}

int main(int argc, char* argv[]) {
  static const arch_t archs[] = {
    {"sse3", LIBXSMM_X86_SSE3}, {"sse42", LIBXSMM_X86_SSE42}, {"avx", LIBXSMM_X86_AVX},
    {"avx2", LIBXSMM_X86_AVX2}, {"adl", LIBXSMM_X86_AVX2_ADL}, {"srf", LIBXSMM_X86_AVX2_SRF},
    {"skx256", LIBXSMM_X86_AVX512_VL256_SKX}, {"clx256", LIBXSMM_X86_AVX512_VL256_CLX},
    {"cpx256", LIBXSMM_X86_AVX512_VL256_CPX}, {"nvl256", LIBXSMM_X86_AVX512_VL256_NVL},
    {"skx", LIBXSMM_X86_AVX512_SKX}, {"clx", LIBXSMM_X86_AVX512_CLX}, {"cpx", LIBXSMM_X86_AVX512_CPX},
    {"nvl", LIBXSMM_X86_AVX512_NVL}, {"spr", LIBXSMM_X86_AVX512_SPR}, {"gnr", LIBXSMM_X86_AVX512_GNR},
    {"dmr", LIBXSMM_X86_AVX512_DMR}, {"ace1", LIBXSMM_X86_AVX512_ACE1}, {"ace2", LIBXSMM_X86_AVX512_ACE2},
    {"ace2_hpc", LIBXSMM_X86_AVX512_ACE2_HPC} };
  static const dtype_t dtypes[] = {
    {"f32", LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, 0},
    {"f64", LIBXSMM_DATATYPE_F64, LIBXSMM_DATATYPE_F64, LIBXSMM_DATATYPE_F64, LIBXSMM_DATATYPE_F64, 0},
    {"bf16v", LIBXSMM_DATATYPE_BF16, LIBXSMM_DATATYPE_BF16, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, 1},
    {"bf16", LIBXSMM_DATATYPE_BF16, LIBXSMM_DATATYPE_BF16, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_BF16, 0},
    {"i8v", LIBXSMM_DATATYPE_U8, LIBXSMM_DATATYPE_I8, LIBXSMM_DATATYPE_I32, LIBXSMM_DATATYPE_I32, 1} };
  static const int ms[] = { 1, 3, 4, 7, 8, 12, 15, 16, 17, 20, 24, 31, 32, 33, 40, 48, 63, 64, 65, 80, 96, 100 };
  static const int ns[] = { 1, 2, 3, 4, 5, 6, 7, 13, 28, 29, 30 };
  static const int ks[] = { 1, 4, 8, 23, 24, 26, 64 };
  /* 0: NN, 1: TN, 2: NT, 3: NN beta=0, 4: NN BR-stride, 5: NN BR-address, 6: NN BR-offset */
  static const int nvariants = 7;
  const char* filter = (1 < argc) ? argv[1] : NULL;
  unsigned char* buf = (unsigned char*)malloc(BUF_SIZE);
  size_t ia, id, im, in, ik; int iv;

  libxsmm_init();
  for (ia = 0; ia < sizeof(archs)/sizeof(*archs); ++ia) {
    if (NULL != filter && NULL == strstr(filter, archs[ia].name)) continue;
    for (id = 0; id < sizeof(dtypes)/sizeof(*dtypes); ++id) {
      for (iv = 0; iv < nvariants; ++iv) {
        for (im = 0; im < sizeof(ms)/sizeof(*ms); ++im) {
          for (in = 0; in < sizeof(ns)/sizeof(*ns); ++in) {
            for (ik = 0; ik < sizeof(ks)/sizeof(*ks); ++ik) {
              const dtype_t* dt = dtypes + id;
              const int m = ms[im], n = ns[in], k = ks[ik];
              const int ta = (1 == iv), tb = (2 == iv);
              int flags = LIBXSMM_GEMM_FLAGS(ta ? 'T' : 'N', tb ? 'T' : 'N');
              libxsmm_descriptor_blob blob;
              libxsmm_gemm_descriptor* desc;
              libxsmm_generated_code gc;
              if (0 != dt->vnni_a && (0 != ta || 0 != (k % 4))) continue;
              /* 16/8-bit types on SPR+ go to AMX, which is out of scope */
              if (LIBXSMM_X86_AVX512_SPR <= archs[ia].id && 1 < id) continue;
              if (0 != dt->vnni_a) flags |= LIBXSMM_GEMM_FLAG_VNNI_A;
              if (3 == iv) flags |= LIBXSMM_GEMM_FLAG_BETA_0;
              if (4 == iv) flags |= LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE;
              if (5 == iv) flags |= LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS;
              if (6 == iv) flags |= LIBXSMM_GEMM_FLAG_BATCH_REDUCE_OFFSET;
              flags |= LIBXSMM_GEMM_FLAG_USE_XGEMM_ABI;
              desc = libxsmm_gemm_descriptor_init(&blob, dt->a, dt->b, dt->comp, dt->c, m, n, k,
                ta ? k : m, tb ? n : k, m, flags, LIBXSMM_GEMM_PREFETCH_NONE);
              if (NULL == desc) { printf("%s %s v%i %i %i %i desc-fail\n", archs[ia].name, dt->name, iv, m, n, k); continue; }
              if (4 == iv) { desc->c1 = (long long)m * k * 4; desc->c2 = (long long)k * n * 4; }
              memset(&gc, 0, sizeof(gc));
              gc.generated_code = buf; gc.buffer_size = BUF_SIZE; gc.code_type = 2; gc.arch = archs[ia].id;
              libxsmm_generator_gemm_kernel(&gc, desc);
              printf("%s %s v%i %i %i %i err=%u size=%u+%u hash=%016llx\n", archs[ia].name, dt->name, iv, m, n, k,
                gc.last_error, gc.code_size, gc.data_size,
                (0 == gc.last_error) ? fnv1a(buf, (size_t)gc.code_size + gc.data_size) : 0ULL);
            }
          }
        }
      }
    }
  }
  free(buf);
  libxsmm_finalize();
  return EXIT_SUCCESS;
}
