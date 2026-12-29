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
#include <signal.h>
#include <setjmp.h>

#define BUF_SIZE (4u << 20)

/* generator traps (e.g., SIGFPE of a code path out of scope) are recorded as "crash" and the dump continues */
static sigjmp_buf s_trap;
static void on_trap(int sig) { siglongjmp(s_trap, sig); }

typedef struct { const char* name; int id; } arch_t;
typedef struct { const char* name; libxsmm_datatype a, b, comp, c; int vnni_a; } dtype_t;
/* all-precision mode: extra descriptor flags and the K multiple a type needs */
typedef struct { const char* name; libxsmm_datatype a, b, comp, c; int flags; int kmul; } xdtype_t;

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
    {"zen6", LIBXSMM_X86_AVX512_ZEN6}, {"nvl", LIBXSMM_X86_AVX512_NVL}, {"spr", LIBXSMM_X86_AVX512_SPR}, {"gnr", LIBXSMM_X86_AVX512_GNR},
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
  const char* filter = (1 < argc && '\0' != argv[1][0]) ? argv[1] : NULL;
  unsigned char* buf = (unsigned char*)malloc(BUF_SIZE);
  size_t ia, id, im, in, ik; int iv;

  libxsmm_init();
  if (2 < argc && 0 == strcmp(argv[2], "a64")) {
    /* AArch64 archs (any host; BFDOT/I8DOT kernels only on an AArch64 host with LIBXSMM_AARCH64_USE_BFDOT/_I8DOT) */
#   define VA LIBXSMM_GEMM_FLAG_VNNI_A
    static const arch_t a64archs[] = {
      {"arm_v81", LIBXSMM_AARCH64_V81}, {"arm_v82", LIBXSMM_AARCH64_V82}, {"appl_m1", LIBXSMM_AARCH64_APPL_M1},
      {"sve128", LIBXSMM_AARCH64_SVE128}, {"neov2", LIBXSMM_AARCH64_NEOV2}, {"sve256", LIBXSMM_AARCH64_SVE256},
      {"neov1", LIBXSMM_AARCH64_NEOV1}, {"sve512", LIBXSMM_AARCH64_SVE512}, {"a64fx", LIBXSMM_AARCH64_A64FX},
      {"appl_m4", LIBXSMM_AARCH64_APPL_M4} };
    static const xdtype_t a64dtypes[] = {
      {"f32", LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, 0, 1},
      {"f64", LIBXSMM_DATATYPE_F64, LIBXSMM_DATATYPE_F64, LIBXSMM_DATATYPE_F64, LIBXSMM_DATATYPE_F64, 0, 1},
      {"bf16v", LIBXSMM_DATATYPE_BF16, LIBXSMM_DATATYPE_BF16, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, VA, 4},
      {"bf16vb", LIBXSMM_DATATYPE_BF16, LIBXSMM_DATATYPE_BF16, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_BF16, VA, 4},
      {"bf16", LIBXSMM_DATATYPE_BF16, LIBXSMM_DATATYPE_BF16, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, 0, 1},
      {"i8i8v", LIBXSMM_DATATYPE_I8, LIBXSMM_DATATYPE_I8, LIBXSMM_DATATYPE_I32, LIBXSMM_DATATYPE_I32, VA, 8},
      {"u8i8v", LIBXSMM_DATATYPE_U8, LIBXSMM_DATATYPE_I8, LIBXSMM_DATATYPE_I32, LIBXSMM_DATATYPE_I32, VA, 8},
      {"i8i8vf", LIBXSMM_DATATYPE_I8, LIBXSMM_DATATYPE_I8, LIBXSMM_DATATYPE_I32, LIBXSMM_DATATYPE_F32, VA, 8} };
#   undef VA
    static const int ams[] = { 1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 20, 24, 31, 32, 33, 40, 48, 63, 64, 65, 72, 80, 96, 100 };
    static const int ans[] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 15, 16, 28, 30, 31 };
    static const int aks[] = { 1, 2, 3, 4, 8, 16, 23, 24, 26, 32, 64 };
    for (ia = 0; ia < sizeof(a64archs)/sizeof(*a64archs); ++ia) {
      if (NULL != filter && NULL == strstr(filter, a64archs[ia].name)) continue;
      for (id = 0; id < sizeof(a64dtypes)/sizeof(*a64dtypes); ++id) {
        for (iv = 0; iv < nvariants; ++iv) {
          for (im = 0; im < sizeof(ams)/sizeof(*ams); ++im) {
            for (in = 0; in < sizeof(ans)/sizeof(*ans); ++in) {
              for (ik = 0; ik < sizeof(aks)/sizeof(*aks); ++ik) {
                const xdtype_t* dt = a64dtypes + id;
                const int m = ams[im], n = ans[in], k = aks[ik];
                const int ta = (1 == iv), tb = (2 == iv);
                int flags = LIBXSMM_GEMM_FLAGS(ta ? 'T' : 'N', tb ? 'T' : 'N') | dt->flags | LIBXSMM_GEMM_FLAG_USE_XGEMM_ABI;
                libxsmm_descriptor_blob blob;
                libxsmm_gemm_descriptor* desc;
                libxsmm_generated_code gc;
                if (0 != (k % dt->kmul)) continue;
                if (0 != ta && 0 != (dt->flags & LIBXSMM_GEMM_FLAG_VNNI_A)) continue;
                if (3 == iv) flags |= LIBXSMM_GEMM_FLAG_BETA_0;
                if (4 == iv) flags |= LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE;
                if (5 == iv) flags |= LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS;
                if (6 == iv) flags |= LIBXSMM_GEMM_FLAG_BATCH_REDUCE_OFFSET;
                desc = libxsmm_gemm_descriptor_init(&blob, dt->a, dt->b, dt->comp, dt->c, m, n, k,
                  ta ? k : m, tb ? n : k, m, flags, LIBXSMM_GEMM_PREFETCH_NONE);
                if (NULL == desc) { printf("%s %s v%i %i %i %i desc-fail\n", a64archs[ia].name, dt->name, iv, m, n, k); continue; }
                if (4 == iv) { desc->c1 = (long long)m * k * 4; desc->c2 = (long long)k * n * 4; }
                memset(&gc, 0, sizeof(gc));
                gc.generated_code = buf; gc.buffer_size = BUF_SIZE; gc.code_type = 2; gc.arch = a64archs[ia].id;
                signal(SIGFPE, on_trap); signal(SIGSEGV, on_trap);
                if (0 != sigsetjmp(s_trap, 1)) {
                  printf("%s %s v%i %i %i %i crash\n", a64archs[ia].name, dt->name, iv, m, n, k);
                  continue;
                }
                libxsmm_generator_gemm_kernel(&gc, desc);
                printf("%s %s v%i %i %i %i err=%u size=%u+%u hash=%016llx\n", a64archs[ia].name, dt->name, iv, m, n, k,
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
  if (2 < argc && 0 == strcmp(argv[2], "allprec")) {
    /* every A/B/C type tuple of the x86 SIMD kernels (AMX/ACE archs included), fewer shapes */
#   define VA LIBXSMM_GEMM_FLAG_VNNI_A
    static const xdtype_t xdtypes[] = {
      {"f32", LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, 0, 1},
      {"f64", LIBXSMM_DATATYPE_F64, LIBXSMM_DATATYPE_F64, LIBXSMM_DATATYPE_F64, LIBXSMM_DATATYPE_F64, 0, 1},
      {"bf16v", LIBXSMM_DATATYPE_BF16, LIBXSMM_DATATYPE_BF16, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, VA, 2},
      {"bf16vb", LIBXSMM_DATATYPE_BF16, LIBXSMM_DATATYPE_BF16, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_BF16, VA, 2},
      {"bf16", LIBXSMM_DATATYPE_BF16, LIBXSMM_DATATYPE_BF16, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_BF16, 0, 1},
      {"bf16f", LIBXSMM_DATATYPE_BF16, LIBXSMM_DATATYPE_BF16, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, 0, 1},
      {"f16v", LIBXSMM_DATATYPE_F16, LIBXSMM_DATATYPE_F16, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, VA, 2},
      {"f16vh", LIBXSMM_DATATYPE_F16, LIBXSMM_DATATYPE_F16, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F16, VA, 2},
      {"f16", LIBXSMM_DATATYPE_F16, LIBXSMM_DATATYPE_F16, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, 0, 1},
      {"f16h", LIBXSMM_DATATYPE_F16, LIBXSMM_DATATYPE_F16, LIBXSMM_DATATYPE_F16, LIBXSMM_DATATYPE_F16, 0, 1},
      {"f16i", LIBXSMM_DATATYPE_F16, LIBXSMM_DATATYPE_F16, LIBXSMM_DATATYPE_IMPLICIT, LIBXSMM_DATATYPE_F32, 0, 1},
      {"u8i8v", LIBXSMM_DATATYPE_U8, LIBXSMM_DATATYPE_I8, LIBXSMM_DATATYPE_I32, LIBXSMM_DATATYPE_I32, VA, 4},
      {"i8u8v", LIBXSMM_DATATYPE_I8, LIBXSMM_DATATYPE_U8, LIBXSMM_DATATYPE_I32, LIBXSMM_DATATYPE_I32, VA, 4},
      {"i8i8v", LIBXSMM_DATATYPE_I8, LIBXSMM_DATATYPE_I8, LIBXSMM_DATATYPE_I32, LIBXSMM_DATATYPE_I32, VA, 4},
      {"u8u8v", LIBXSMM_DATATYPE_U8, LIBXSMM_DATATYPE_U8, LIBXSMM_DATATYPE_I32, LIBXSMM_DATATYPE_I32, VA, 4},
      {"u8i8vf", LIBXSMM_DATATYPE_U8, LIBXSMM_DATATYPE_I8, LIBXSMM_DATATYPE_I32, LIBXSMM_DATATYPE_F32, VA, 4},
      {"u8i8", LIBXSMM_DATATYPE_U8, LIBXSMM_DATATYPE_I8, LIBXSMM_DATATYPE_I32, LIBXSMM_DATATYPE_I32, 0, 1},
      {"i16v", LIBXSMM_DATATYPE_I16, LIBXSMM_DATATYPE_I16, LIBXSMM_DATATYPE_I32, LIBXSMM_DATATYPE_I32, VA, 2},
      {"bf8", LIBXSMM_DATATYPE_BF8, LIBXSMM_DATATYPE_BF8, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, 0, 1},
      {"bf8c", LIBXSMM_DATATYPE_BF8, LIBXSMM_DATATYPE_BF8, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_BF8, 0, 1},
      {"hf8", LIBXSMM_DATATYPE_HF8, LIBXSMM_DATATYPE_HF8, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, 0, 1},
      {"bf8hf8", LIBXSMM_DATATYPE_BF8, LIBXSMM_DATATYPE_HF8, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, 0, 1},
      {"bf8bf16", LIBXSMM_DATATYPE_BF8, LIBXSMM_DATATYPE_BF16, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, 0, 1},
      {"bf8f16", LIBXSMM_DATATYPE_BF8, LIBXSMM_DATATYPE_F16, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, 0, 1},
      {"i8f16", LIBXSMM_DATATYPE_I8, LIBXSMM_DATATYPE_F16, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, LIBXSMM_GEMM_FLAG_USE_COL_VEC_SCF, 1},
      {"i8f16h", LIBXSMM_DATATYPE_I8, LIBXSMM_DATATYPE_F16, LIBXSMM_DATATYPE_F16, LIBXSMM_DATATYPE_F16, LIBXSMM_GEMM_FLAG_USE_COL_VEC_SCF, 1},
      {"i8bf16", LIBXSMM_DATATYPE_I8, LIBXSMM_DATATYPE_BF16, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, LIBXSMM_GEMM_FLAG_USE_COL_VEC_SCF, 1},
      {"i4f16", LIBXSMM_DATATYPE_I4X2, LIBXSMM_DATATYPE_F16, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, VA | LIBXSMM_GEMM_FLAG_USE_COL_VEC_ZPT, 2},
      {"u4i8", LIBXSMM_DATATYPE_U4X2, LIBXSMM_DATATYPE_I8, LIBXSMM_DATATYPE_I32, LIBXSMM_DATATYPE_I32, VA | LIBXSMM_GEMM_FLAG_INTLV_A_FORMAT | LIBXSMM_GEMM_FLAG_USE_COL_VEC_ZPT, 8},
      {"i2i8", LIBXSMM_DATATYPE_I2X4, LIBXSMM_DATATYPE_I8, LIBXSMM_DATATYPE_I32, LIBXSMM_DATATYPE_I32, VA | LIBXSMM_GEMM_FLAG_INTLV_A_FORMAT, 16},
      {"i1i8", LIBXSMM_DATATYPE_I1X8, LIBXSMM_DATATYPE_I8, LIBXSMM_DATATYPE_I32, LIBXSMM_DATATYPE_I32, VA, 32},
      {"mxfp4f32", LIBXSMM_DATATYPE_MXFP4X2, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, VA, 32},
      {"mxfp4bf16", LIBXSMM_DATATYPE_MXFP4X2, LIBXSMM_DATATYPE_BF16, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, VA, 32},
      {"mxfp4i8", LIBXSMM_DATATYPE_MXFP4X2, LIBXSMM_DATATYPE_I8, LIBXSMM_DATATYPE_I32, LIBXSMM_DATATYPE_F32, VA | LIBXSMM_GEMM_FLAG_INTLV_A_FORMAT, 32},
      {"bf32", LIBXSMM_DATATYPE_BF32, LIBXSMM_DATATYPE_BF32, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, 0, 1} };
#   undef VA
    static const int xms[] = { 1, 4, 7, 8, 15, 16, 17, 24, 31, 32, 33, 48, 63, 64, 65, 100 };
    static const int xns[] = { 1, 2, 3, 4, 5, 7, 13, 28, 30 };
    static const int xks[] = { 1, 2, 4, 8, 24, 32, 64, 96 };
    for (ia = 0; ia < sizeof(archs)/sizeof(*archs); ++ia) {
      if (NULL != filter && NULL == strstr(filter, archs[ia].name)) continue;
      for (id = 0; id < sizeof(xdtypes)/sizeof(*xdtypes); ++id) {
        for (iv = 0; iv < nvariants; ++iv) {
          int crashed = 0;
          for (im = 0; im < sizeof(xms)/sizeof(*xms); ++im) {
            for (in = 0; in < sizeof(xns)/sizeof(*xns); ++in) {
              for (ik = 0; ik < sizeof(xks)/sizeof(*xks); ++ik) {
                const xdtype_t* dt = xdtypes + id;
                const int m = xms[im], n = xns[in], k = xks[ik];
                const int ta = (1 == iv), tb = (2 == iv);
                int flags = LIBXSMM_GEMM_FLAGS(ta ? 'T' : 'N', tb ? 'T' : 'N') | dt->flags | LIBXSMM_GEMM_FLAG_USE_XGEMM_ABI;
                libxsmm_descriptor_blob blob;
                libxsmm_gemm_descriptor* desc;
                libxsmm_generated_code gc;
                if (0 != (k % dt->kmul) || 0 != crashed) continue;
                /* 16/8-bit types use AMX/ACE tiles on SPR and later (out of scope; some of these paths trap or exhaust memory) */
                if (LIBXSMM_X86_AVX512_SPR <= archs[ia].id) {
                  char key[32];
                  snprintf(key, sizeof(key), " %s ", dt->name);
                  if (NULL != strstr(" bf16v bf16vb bf16 bf16f f16v f16vh f16 u8i8v i8u8v i8i8v u8u8v u8i8vf i16v bf8 bf8c hf8 bf8hf8 bf8bf16 bf8f16 bf32 ", key)) continue;
                }
                /* transposed VNNI A is not supported (some AMX paths trap instead of failing) */
                if (0 != ta && 0 != (dt->flags & LIBXSMM_GEMM_FLAG_VNNI_A)) continue;
                if (3 == iv) flags |= LIBXSMM_GEMM_FLAG_BETA_0;
                if (4 == iv) flags |= LIBXSMM_GEMM_FLAG_BATCH_REDUCE_STRIDE;
                if (5 == iv) flags |= LIBXSMM_GEMM_FLAG_BATCH_REDUCE_ADDRESS;
                if (6 == iv) flags |= LIBXSMM_GEMM_FLAG_BATCH_REDUCE_OFFSET;
                desc = libxsmm_gemm_descriptor_init(&blob, dt->a, dt->b, dt->comp, dt->c, m, n, k,
                  ta ? k : m, tb ? n : k, m, flags, LIBXSMM_GEMM_PREFETCH_NONE);
                if (NULL == desc) { printf("%s %s v%i %i %i %i desc-fail\n", archs[ia].name, dt->name, iv, m, n, k); continue; }
                if (4 == iv) { desc->c1 = (long long)m * k * 4; desc->c2 = (long long)k * n * 4; }
                memset(&gc, 0, sizeof(gc));
                gc.generated_code = buf; gc.buffer_size = BUF_SIZE; gc.code_type = 2; gc.arch = archs[ia].id;
                signal(SIGFPE, on_trap); signal(SIGSEGV, on_trap);
                if (0 != sigsetjmp(s_trap, 1)) {
                  printf("%s %s v%i %i %i %i crash\n", archs[ia].name, dt->name, iv, m, n, k);
                  crashed = 1;
                  continue;
                }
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
