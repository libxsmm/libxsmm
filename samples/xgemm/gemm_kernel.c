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

#include <libxsmm_utils.h>
#include <libxsmm.h>
#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#if defined(__APPLE__) && defined(__arm64__)
# include <pthread.h>
#endif

#define OP_NONE         0
#define COLBIAS_ADD     1
#define RELU_NOBITMASK  1
#define RELU_BITMASK    2
#define SIGMOID         3

#define RELU_BITMASK_GUARD 64
#define RELU_BITMASK_GUARD_BYTE 0xA5
#define C_GUARD 64
#define C_GUARD_BYTE 0x5A

#define REFERENCE_TEST_LIMIT 10

int libxsmm_return_success_code(unsigned int i_used_reference_kernel) {
  if (i_used_reference_kernel > 0) {
    return 254;
  } else {
    return EXIT_SUCCESS;
  }
}

unsigned int is_reference_kernel = 0;
unsigned long long tests_executed = 0;
/* performance mode ("perf"): a case without kernel is reported instead of terminating; JIT time of the last dispatch */
int g_perf_mode = 0;
double g_jittime = 0.0;

/* verbatim command line, used to report the offending case when JIT fails */
int g_argc = 0;
char** g_argv = NULL;

typedef struct gemm_def {
  libxsmm_datatype a_type;
  libxsmm_datatype b_type;
  libxsmm_datatype c_type;
  libxsmm_datatype comp_type;
  libxsmm_blasint m;
  libxsmm_blasint n;
  libxsmm_blasint k;
  libxsmm_blasint lda;
  libxsmm_blasint ldb;
  libxsmm_blasint ldc;
  libxsmm_blasint uop_ld;
  libxsmm_blasint bop_ld;
  double alpha;
  double beta;
  int trans_a;
  int trans_b;
  int vnni_a;
  int vnni_b;
  int vnni_c;
  int unsigned_a;
  int unsigned_b;
  int unsigned_c;
  int aligned_a;
  int aligned_c;
  int prefetch;
  int br_type;
  libxsmm_blasint br_count;
  int br_unroll;
  int tc_config;
  float scf;
  float *scf_f32;
  float *zpt_f32;
  libxsmm_float16 *zpt_f16;
  unsigned char *zpt_u8;
  unsigned char *scf_u8;
  float *scf_b_f32;
  unsigned char *scf_b_u8;
  libxsmm_float16 *scf_f16;
  int binary_postop;
  int unary_postop;
  unsigned int is_Ai4Bf16_gemm;
  unsigned int is_Amxfp4Bbf16_gemm;
  unsigned int is_Amxfp4Bfp32_gemm;
  unsigned int is_Amxfp4Bi8_gemm;
  /* NVFP4 (E4M3 scale per 16 K) resp. MXHF8 (E8M0 scale per 32 K) weights in VNNI2 x BF16 */
  unsigned int is_Anvfp4Bbf16_gemm;
  unsigned int is_Amxhf8Bbf16_gemm;
  unsigned int is_Amxbf8Bmxbf8_gemm;
  unsigned int is_Amxhf8Bmxhf8_gemm;
  unsigned int is_Amxint8Bmxint8_gemm;
  unsigned int is_Amxfp4Bmxfp4_gemm;
  unsigned int is_Anvfp4Bnvfp4_gemm;
  /* structurally identical to NVFP4, only the block scales are E5M3 instead of E4M3 */
  unsigned int is_Afmxfp4Bfmxfp4_gemm;
  /* block-scaled int4; A and B signedness is carried by a_type/b_type */
  unsigned int is_Amxint4Bmxint4_gemm;
  unsigned int is_Afmxint4Bfmxint4_gemm;
  unsigned int is_Amxhf6Bmxhf6_gemm;
  unsigned int is_Amxbf6Bmxbf6_gemm;
  unsigned int is_Ai4Bi8_gemm;
  unsigned int is_Ai2Bi8_gemm;
  unsigned int is_Ai1Bi8_gemm;
  unsigned int is_Abf8Bbf16_gemm;
  unsigned int is_Abf8Bf16_gemm;
  unsigned int is_Ahf8Bbf16_gemm;
  unsigned int is_Abf32Bbf32_gemm;
  unsigned int fuse_zpt_sub;
  unsigned int is_dynld;
  unsigned int is_Cmxfp4;
  unsigned int is_Cmxbf8;
  unsigned char *scf_c_u8;
  /* how the kernel accumulates F16 inputs (resolved for the target) */
  libxsmm_gemm_f16_acc f16_acc;
  /* binary post-op D: datatype, and full MxN matrix (ld bop_ld) instead of a column broadcast */
  libxsmm_datatype bias_type;
  unsigned int bias_full;
  /* the activation goes to Cp (C's type and ldc), C keeps the result before the activation */
  unsigned int store_cp;
} gemm_def;

/* one step of the F16-input accumulation (a and b are F16 values for F16 accumulation) */
LIBXSMM_INLINE float gold_f16_acc_step( const gemm_def* i_gemm_def, float i_acc, float i_a, float i_b ) {
  float l_acc;
  libxsmm_float16 l_h;
  if ( LIBXSMM_GEMM_F16_ACC_FMA == i_gemm_def->f16_acc ) {
    return libxsmm_fma_f16( i_a, i_b, i_acc );
  }
  l_acc = i_acc + i_a * i_b;
  if ( LIBXSMM_GEMM_F16_ACC_EMU == i_gemm_def->f16_acc ) {
    libxsmm_rne_convert_fp32_f16( &l_acc, &l_h, 1 );
    libxsmm_convert_f16_f32( &l_h, &l_acc, 1 );
  }
  return l_acc;
}

typedef struct fusion_args {
  char *colbias;
  char *relu_bitmask;
  char *cp;
  char *cp_perf;
} fusion_args;

LIBXSMM_INLINE
void print_offending_cmdline( const gemm_def* i_gemm_def ) {
  int l_i;

  if ( NULL == g_argv || 0 == g_argc ) {
    return;
  }

  fprintf(stderr, "Offending command line:\n  ");
  if ( g_argc < 20 || g_argc > 23 || NULL == i_gemm_def ) {
    /* sizes are already given explicitly on the command line */
    for ( l_i = 0; l_i < g_argc; ++l_i ) {
      fprintf(stderr, "%s%s", (0 < l_i) ? " " : "", g_argv[l_i]);
    }
  } else {
    /* file-input mode: emit the equivalent command line with explicit sizes */
    fprintf(stderr, "%s %s %s %s %s %i %i %i %i %i %i %s %s %s %s %s %s %s %s %s nopf %s %s %s %s",
      g_argv[0], g_argv[1], g_argv[2], g_argv[3], g_argv[4],
      (int)i_gemm_def->m, (int)i_gemm_def->n, (int)i_gemm_def->k,
      (int)i_gemm_def->lda, (int)i_gemm_def->ldb, (int)i_gemm_def->ldc,
      g_argv[6], g_argv[7], g_argv[8], g_argv[9], g_argv[10], g_argv[11],
      g_argv[12], g_argv[13], g_argv[14],
      g_argv[15], g_argv[16], g_argv[17], g_argv[18]);
    /* optional trailing flags: tile config, binary postop, unary postop */
    for ( l_i = 20; l_i < g_argc; ++l_i ) {
      fprintf(stderr, " %s", g_argv[l_i]);
    }
  }
  fprintf(stderr, "\n");
}

LIBXSMM_INLINE
void compress_sparse_A_with_bitmap(const gemm_def*    i_gemm_def,
                                   const void*        i_a,
                                   unsigned short     **io_decompress_bitmap,
                                   char               **io_compressed_weights) {
  unsigned short *l_decompress_bitmap = NULL;
  char *l_compressed_weights = NULL;
  unsigned int l_i, l_c = 0, l_bm = 0;
  unsigned long long l_nnz = 0;
  const libxsmm_bfloat16 *l_a_bf16 = (const libxsmm_bfloat16*) i_a;
  const libxsmm_float16 *l_a_f16 = (const libxsmm_float16*) i_a;

  const float  *l_a_fp32 = (const float*) i_a;
  /* First pass to count number of non-zeros */
  for (l_i = 0; l_i < (unsigned int)i_gemm_def->m * i_gemm_def->k; l_i++) {
    if (i_gemm_def->is_Abf8Bbf16_gemm > 0) {
      libxsmm_bfloat16 l_val = l_a_bf16[l_i];
      if ((l_val != 0) && (l_val != -0)) {
        l_nnz++;
      }
    } else if (i_gemm_def->is_Abf8Bf16_gemm > 0) {
      libxsmm_float16 l_val = l_a_f16[l_i];
      if ((l_val != 0) && (l_val != -0)) {
        l_nnz++;
      }
    } else if (i_gemm_def->is_Ahf8Bbf16_gemm > 0) {
      libxsmm_bfloat16 l_val = l_a_bf16[l_i];
      if ((l_val != 0) && (l_val != -0)) {
        l_nnz++;
      }
    } else if (i_gemm_def->a_type == LIBXSMM_DATATYPE_BF16) {
      libxsmm_bfloat16 l_val = l_a_bf16[l_i];
      if ((l_val != 0) && (l_val != -0)) {
        l_nnz++;
      }
    } else if (i_gemm_def->a_type == LIBXSMM_DATATYPE_F32) {
      float l_val = l_a_fp32[l_i];
      if ((l_val != 0) && (l_val != -0)) {
        l_nnz++;
      }
    }
  }
  printf("Induced sparsity is %.3g %%\n", 100.0-((double)100.0*l_nnz/(1.0*i_gemm_def->m * i_gemm_def->k)));
  l_decompress_bitmap = (unsigned short*)libxsmm_aligned_malloc((size_t)(i_gemm_def->m/8) * (size_t)i_gemm_def->k, 64);
  if (i_gemm_def->is_Abf8Bbf16_gemm > 0 || i_gemm_def->is_Abf8Bf16_gemm > 0 || i_gemm_def->is_Ahf8Bbf16_gemm > 0) {
    l_compressed_weights = (char*)libxsmm_aligned_malloc((size_t)l_nnz*LIBXSMM_TYPESIZE(i_gemm_def->a_type)/2, 64);
  } else {
    l_compressed_weights = (char*)libxsmm_aligned_malloc((size_t)l_nnz*LIBXSMM_TYPESIZE(i_gemm_def->a_type), 64);
  }

  for (l_i = 0; l_i < (unsigned int)i_gemm_def->m * i_gemm_def->k; l_i+=16) {
    libxsmm_bfloat16 *l_compressed_weights_bf16 = (libxsmm_bfloat16*) l_compressed_weights;
    libxsmm_bfloat8 *l_compressed_weights_bf8 = (libxsmm_bfloat8*) l_compressed_weights;
    libxsmm_hfloat8 *l_compressed_weights_hf8 = (libxsmm_hfloat8*) l_compressed_weights;
    float  *l_compressed_weights_fp32 = (float*) l_compressed_weights;
    unsigned short mask = (unsigned short)0;
    unsigned int l_b = 0;
    for (l_b = 0; l_b < 16; l_b++) {
      if (i_gemm_def->is_Abf8Bbf16_gemm > 0) {
        libxsmm_bfloat16 l_val = l_a_bf16[l_i + l_b];
        if ((l_val != 0) && (l_val != -0)) {
            float tmpA;
            libxsmm_convert_bf16_f32( (const libxsmm_bfloat16*)&l_val, (float*)&tmpA, 1 );
            mask |= (unsigned short)((unsigned short)1 << l_b);
            libxsmm_rne_convert_fp32_bf8( (const float*)&tmpA, (libxsmm_bfloat8*)&l_compressed_weights_bf8[l_c], 1 );
            l_c++;
        }
      } else if (i_gemm_def->is_Abf8Bf16_gemm > 0) {
        libxsmm_float16 l_val = l_a_f16[l_i + l_b];
        if ((l_val != 0) && (l_val != -0)) {
            float tmpA;
            libxsmm_convert_f16_f32( (libxsmm_float16*)&l_val, (float*)&tmpA, 1 );
            mask |= (unsigned short)((unsigned short)1 << l_b);
            libxsmm_rne_convert_fp32_bf8( (float*)&tmpA, (libxsmm_bfloat8*)&l_compressed_weights_bf8[l_c], 1 );
            l_c++;
        }
      } else if (i_gemm_def->is_Ahf8Bbf16_gemm > 0) {
        libxsmm_bfloat16 l_val = l_a_bf16[l_i + l_b];
        if ((l_val != 0) && (l_val != -0)) {
            float tmpA;
            libxsmm_convert_bf16_f32( (const libxsmm_bfloat16*)&l_val, (float*)&tmpA, 1 );
            mask |= (unsigned short)((unsigned short)1 << l_b);
            libxsmm_rne_convert_fp32_hf8( (const float*)&tmpA, (libxsmm_hfloat8*)&l_compressed_weights_hf8[l_c], 1 );
            l_c++;
        }
      } else if (i_gemm_def->a_type == LIBXSMM_DATATYPE_BF16) {
        libxsmm_bfloat16 l_val = l_a_bf16[l_i + l_b];
        if ((l_val != 0) && (l_val != -0)) {
            mask |= (unsigned short)((unsigned short)1 << l_b);
            l_compressed_weights_bf16[l_c] = l_val;
            l_c++;
        }
      } else if (i_gemm_def->a_type == LIBXSMM_DATATYPE_F32) {
        float l_val = l_a_fp32[l_i + l_b];
        if ((l_val != 0) && (l_val != -0)) {
            mask |= (unsigned short)((unsigned short)1 << l_b);
            l_compressed_weights_fp32[l_c] = l_val;
            l_c++;
        }
      }
    }
    l_decompress_bitmap[l_bm] = mask;
    l_bm++;
  }
  *io_decompress_bitmap = (unsigned short*)l_decompress_bitmap;
  *io_compressed_weights = (char*)l_compressed_weights;
}

LIBXSMM_INLINE
unsigned char pack_2bit_encoding(signed char m0k0, signed char m1k0, signed char m2k0, signed char m3k0) {
  unsigned char result = 0;
  if (m0k0 == 1) {
    result = result | 0x1;
  }
  if (m0k0 == -1) {
    result = result | 0x2;
  }
  if (m1k0 == 1) {
    result = result | 0x4;
  }
  if (m1k0 == -1) {
    result = result | 0x8;
  }
  if (m2k0 == 1) {
    result = result | 0x10;
  }
  if (m2k0 == -1) {
    result = result | 0x20;
  }
  if (m3k0 == 1) {
    result = result | 0x40;
  }
  if (m3k0 == -1) {
    result = result | 0x80;
  }
  return result;
}

LIBXSMM_INLINE
libxsmm_datatype char_to_libxsmm_datatype( const char* dt ) {
  libxsmm_datatype dtype = LIBXSMM_DATATYPE_UNSUPPORTED;

  if ( (strcmp(dt, "F64") == 0) ) {
    dtype = LIBXSMM_DATATYPE_F64;
  } else if ( (strcmp(dt, "I64") == 0) ) {
    dtype = LIBXSMM_DATATYPE_I64;
  } else if ( (strcmp(dt, "F32") == 0) ) {
    dtype = LIBXSMM_DATATYPE_F32;
  } else if ( (strcmp(dt, "I32") == 0) ) {
    dtype = LIBXSMM_DATATYPE_I32;
  } else if ( (strcmp(dt, "F16") == 0) ) {
    dtype = LIBXSMM_DATATYPE_F16;
  } else if ( (strcmp(dt, "BF16") == 0) ) {
    dtype = LIBXSMM_DATATYPE_BF16;
  } else if ( (strcmp(dt, "I16") == 0) ) {
    dtype = LIBXSMM_DATATYPE_I16;
  } else if ( (strcmp(dt, "BF8") == 0) ) {
    dtype = LIBXSMM_DATATYPE_BF8;
  } else if ( (strcmp(dt, "HF8") == 0) ) {
    dtype = LIBXSMM_DATATYPE_HF8;
  } else if ( (strcmp(dt, "I8") == 0) ) {
    dtype = LIBXSMM_DATATYPE_I8;
  } else if ( (strcmp(dt, "U8") == 0) ) {
    dtype = LIBXSMM_DATATYPE_U8;
  } else if ( (strcmp(dt, "MXBF8") == 0) ) {
    dtype = LIBXSMM_DATATYPE_MXBF8;
  } else if ( (strcmp(dt, "MXHF8") == 0) ) {
    dtype = LIBXSMM_DATATYPE_MXHF8;
  } else if ( (strcmp(dt, "MXINT8") == 0) ) {
    dtype = LIBXSMM_DATATYPE_MXINT8;
  } else if ( (strcmp(dt, "MXUINT8") == 0) ) {
    dtype = LIBXSMM_DATATYPE_MXUINT8;
  } else if ( (strcmp(dt, "MXBF6") == 0) ) {
    dtype = LIBXSMM_DATATYPE_MXBF6;
  } else if ( (strcmp(dt, "MXHF6") == 0) ) {
    dtype = LIBXSMM_DATATYPE_MXHF6;
  } else if ( (strcmp(dt, "MXFP4") == 0) ) {
    dtype = LIBXSMM_DATATYPE_MXFP4X2;
  } else if ( (strcmp(dt, "IMPLICIT") == 0) ) {
    dtype = LIBXSMM_DATATYPE_IMPLICIT;
  } else {
    dtype = LIBXSMM_DATATYPE_UNSUPPORTED;
  }

  return dtype;
}

LIBXSMM_INLINE
float ftanh_rational_78(float x) {
  float x2, nom, denom, result;
  if (x > 4.97f) {
    return 1.0f;
  }
  if (x < -4.97f) {
    return -1.0f;
  }
  x2 = x * x;
  nom = 36.0f * x2 + 6930.0f;
  nom = nom * x2 + 270270.0f;
  nom = nom * x2 + 2027025.0f;
  nom = nom * x;
  denom = x2 + 630.0f;
  denom = denom * x2 + 51975.0f;
  denom = denom * x2 + 945945.0f;
  denom = denom * x2 + 2027025.0f;
  result = nom * (1.0f/denom);
  return result;
}


LIBXSMM_INLINE
float convert_mxfp4_to_float(unsigned char x) {
  float fp4_e2m1_lut[16] = {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0};
  float result = fp4_e2m1_lut[x];
  return result;
}

LIBXSMM_INLINE
char convert_mxfp4_to_char(unsigned char x) {
  char fp4_e2m1_lut[16] = {0, 11, 21, 32, 42, 64, 85, 127, 0, -11, -21, -32, -42, -64, -85, -127};
  char result = fp4_e2m1_lut[x];
  return result;
}

LIBXSMM_INLINE
unsigned char convert_mxfp4_to_bf8(unsigned char x) {
  unsigned char fp4_e2m1_lut[16] = {0, 56, 60, 62, 64, 66, 68, 70, 128, 184, 188, 190, 192, 194, 196, 198};
  unsigned char result = fp4_e2m1_lut[x];
  return result;
}

/* Quantise |x| to a 3-bit unsigned E2M1 code */
LIBXSMM_INLINE
unsigned char encode_e2m1_abs(float absval)
{
  if (absval != absval) return 0x7;       /* NaN  -> saturate              */
  if (absval >  5.0f)   return 0x7;       /* (5.0, inf] -> sat to 6.0      */
  if (absval >= 3.5f)   return 0x6;       /* [3.5, 5.0] -> 4.0  (RNE tie)  */
  if (absval >  2.5f)   return 0x5;       /* (2.5, 3.5) -> 3.0             */
  if (absval >= 1.75f)  return 0x4;       /* [1.75, 2.5] -> 2.0 (RNE tie)  */
  if (absval >  1.25f)  return 0x3;       /* (1.25, 1.75) -> 1.5           */
  if (absval >= 0.75f)  return 0x2;       /* [0.75, 1.25] -> 1.0 (RNE tie) */
  if (absval >  0.25f)  return 0x1;       /* (0.25, 0.75) -> 0.5           */
  return 0x0;                             /* [0.0, 0.25]  -> 0.0 (RNE tie) */
}

/* Convert a block of 32 FP32 values to MXFP4 (E2M1) with shared E8M0 scale.
   out_data[16] = packed nibbles, *out_scale = E8M0 biased exponent byte. */
LIBXSMM_INLINE
void ref_convert_fp32_to_mxfp4_block(const float in[32], unsigned char out_data[16], unsigned char *out_scale)
{
  typedef union { float f; unsigned int u; } ref_f32u;
  ref_f32u mx;
  float amax = 0.0f;
  int shared_exp, scale_mant, i;
  float scale;
  float bf16_in[32];

  /* 0. Convert F32 -> BF16 -> F32 to match JIT precision */
  for (i = 0; i < 32; i++) {
    libxsmm_bfloat16 tmp_bf16;
    libxsmm_bfloat16_f32 tmp_u;
    float tmp_f32 = in[i];
    libxsmm_rne_convert_fp32_bf16(&tmp_f32, &tmp_bf16, 1);
    tmp_u.i[0] = 0; tmp_u.i[1] = tmp_bf16;
    bf16_in[i] = tmp_u.f;
  }

  /* 1. Max absolute value */
  for (i = 0; i < 32; i++) {
    float a = LIBXSMM_ABS(bf16_in[i]);
    if (a > amax || a != a) amax = a;
  }

  /* 2. Shared biased exponent, offset by elem_emax = 2 */
  mx.f = amax;
  shared_exp = (amax == 0.0f) ? 0 : (int)((mx.u >> 23) & 0xFFu);
  shared_exp -= 2;
  if (shared_exp < 0)   shared_exp = 0;
  if (shared_exp > 254) shared_exp = 254;
  *out_scale = (unsigned char)shared_exp;

  /* 3. Construct scale, round to BF16, compute BF16 reciprocal */
  scale_mant = (shared_exp == 0) ? (1 << 22) : 0;
  mx.u = ((unsigned int)shared_exp << 23) | (unsigned int)scale_mant;
  scale = mx.f;

  {
    libxsmm_bfloat16 bf16_scale;
    float scale_f32, rcp_f32;
    libxsmm_bfloat16 bf16_rcp;
    libxsmm_rne_convert_fp32_bf16(&scale, &bf16_scale, 1);
    { libxsmm_bfloat16_f32 ts; ts.i[0] = 0; ts.i[1] = bf16_scale; scale_f32 = ts.f; }
    rcp_f32 = 1.0f / scale_f32;
    libxsmm_rne_convert_fp32_bf16(&rcp_f32, &bf16_rcp, 1);
    { libxsmm_bfloat16_f32 tr; tr.i[0] = 0; tr.i[1] = bf16_rcp; rcp_f32 = tr.f; }

    /* 4. Multiply each element by BF16 reciprocal, round to BF16, encode E2M1 */
    for (i = 0; i < 16; i++) {
      float v0 = bf16_in[2*i]     * rcp_f32;
      float v1 = bf16_in[2*i + 1] * rcp_f32;
      libxsmm_bfloat16 bf16_v0, bf16_v1;
      ref_f32u u0, u1;
      unsigned char s0, s1, lo, hi;
      libxsmm_rne_convert_fp32_bf16(&v0, &bf16_v0, 1);
      libxsmm_rne_convert_fp32_bf16(&v1, &bf16_v1, 1);
      { libxsmm_bfloat16_f32 t0, t1;
        t0.i[0] = 0; t0.i[1] = bf16_v0; v0 = t0.f;
        t1.i[0] = 0; t1.i[1] = bf16_v1; v1 = t1.f;
      }
      u0.f = bf16_in[2*i];     s0 = (u0.u >> 31) ? 0x8u : 0u;
      u1.f = bf16_in[2*i + 1]; s1 = (u1.u >> 31) ? 0x8u : 0u;
      lo = (unsigned char)(s0 | encode_e2m1_abs(LIBXSMM_ABS(v0)));
      hi = (unsigned char)(s1 | encode_e2m1_abs(LIBXSMM_ABS(v1)));
      out_data[i] = (unsigned char)((hi << 4) | lo);
    }
  }
}

/* Convert an F32 matrix (column-major, ldc x n) to MXFP4 in blocks of 32 along M.
   out_data has (ldc/2)*n bytes, out_scales has (ldc/32)*n bytes. */
LIBXSMM_INLINE
void ref_convert_f32_matrix_to_mxfp4(const float *in, unsigned char *out_data, unsigned char *out_scales,
                                     libxsmm_blasint m, libxsmm_blasint n, libxsmm_blasint ld)
{
  libxsmm_blasint j, i;
  for (j = 0; j < n; j++) {
    for (i = 0; i < m; i += 32) {
      ref_convert_fp32_to_mxfp4_block(&in[j * ld + i],
                                      &out_data[j * (ld/2) + i/2],
                                      &out_scales[j * (ld/32) + i/32]);
    }
  }
}

/* Convert a block of 32 FP32 values to mxbf8 (E5M2) with shared E8M0 scale.
   out_data[32] = BF8 (E5M2) bytes, *out_scale = E8M0 biased exponent byte. */
LIBXSMM_INLINE
void ref_convert_fp32_to_mxbf8_block(const float in[32], unsigned char out_data[32], unsigned char *out_scale)
{
  typedef union { float f; unsigned int u; } ref_f32u_mxbf8;
  ref_f32u_mxbf8 mx;
  float amax = 0.0f;
  int shared_exp, scale_mant, i;
  float scale;
  float bf16_in[32];

  /* 0. Convert F32 -> BF16 -> F32 to match JIT precision */
  for (i = 0; i < 32; i++) {
    libxsmm_bfloat16 tmp_bf16;
    libxsmm_bfloat16_f32 tmp_u;
    float tmp_f32 = in[i];
    libxsmm_rne_convert_fp32_bf16(&tmp_f32, &tmp_bf16, 1);
    tmp_u.i[0] = 0; tmp_u.i[1] = tmp_bf16;
    bf16_in[i] = tmp_u.f;
  }

  /* 1. Max absolute value */
  for (i = 0; i < 32; i++) {
    float a = LIBXSMM_ABS(bf16_in[i]);
    if (a > amax || a != a) amax = a;
  }

  /* 2. Shared biased exponent, offset by elem_emax = 15 (for E5M2) */
  mx.f = amax;
  shared_exp = (amax == 0.0f) ? 0 : (int)((mx.u >> 23) & 0xFFu);
  shared_exp -= 15;
  if (shared_exp < 0)   shared_exp = 0;
  if (shared_exp > 254) shared_exp = 254;
  *out_scale = (unsigned char)shared_exp;

  /* 3. Construct scale, round to BF16, compute BF16 reciprocal */
  scale_mant = (shared_exp == 0) ? (1 << 22) : 0;
  mx.u = ((unsigned int)shared_exp << 23) | (unsigned int)scale_mant;
  scale = mx.f;

  {
    libxsmm_bfloat16 bf16_scale;
    float scale_f32, rcp_f32;
    libxsmm_bfloat16 bf16_rcp;
    libxsmm_rne_convert_fp32_bf16(&scale, &bf16_scale, 1);
    { libxsmm_bfloat16_f32 ts; ts.i[0] = 0; ts.i[1] = bf16_scale; scale_f32 = ts.f; }
    rcp_f32 = 1.0f / scale_f32;
    libxsmm_rne_convert_fp32_bf16(&rcp_f32, &bf16_rcp, 1);
    { libxsmm_bfloat16_f32 tr; tr.i[0] = 0; tr.i[1] = bf16_rcp; rcp_f32 = tr.f; }

    /* 4. Multiply each element by BF16 reciprocal, round to BF16, convert to BF8 (E5M2) */
    for (i = 0; i < 32; i++) {
      float v = bf16_in[i] * rcp_f32;
      libxsmm_bfloat16 bf16_v;
      libxsmm_bfloat8 bf8_v;
      libxsmm_rne_convert_fp32_bf16(&v, &bf16_v, 1);
      { libxsmm_bfloat16_f32 tv; tv.i[0] = 0; tv.i[1] = bf16_v; v = tv.f; }
      libxsmm_rne_convert_fp32_bf8(&v, &bf8_v, 1);
      /* Saturate: if the BF8 is inf or NaN, clamp to max normal */
      if ((bf8_v & 0x7C) == 0x7C) {
        bf8_v = (bf8_v & 0x80) | 0x7B;  /* preserve sign, max normal */
      }
      out_data[i] = (unsigned char)bf8_v;
    }
  }
}

/* Convert an F32 matrix (column-major, ld x n) to mxbf8 in blocks of 32 along M.
   out_data has ld*n bytes, out_scales has (ld/32)*n bytes. */
LIBXSMM_INLINE
void ref_convert_f32_matrix_to_mxbf8(const float *in, unsigned char *out_data, unsigned char *out_scales,
                                     libxsmm_blasint m, libxsmm_blasint n, libxsmm_blasint ld)
{
  libxsmm_blasint j, i;
  for (j = 0; j < n; j++) {
    for (i = 0; i < m; i += 32) {
      ref_convert_fp32_to_mxbf8_block(&in[j * ld + i],
                                      &out_data[j * ld + i],
                                      &out_scales[j * (ld/32) + i/32]);
    }
  }
}

LIBXSMM_INLINE
unsigned char convert_fp6_e2m3_to_hf8( unsigned char in ) {
  unsigned char lut_f6_e2m3_to_hf8[64] =
  { 0x00, 0x20, 0x28, 0x2c, 0x30, 0x32, 0x34, 0x36, 0x38, 0x39, 0x3a, 0x3b, 0x3c, 0x3d, 0x3e, 0x3f,
    0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4a, 0x4b, 0x4c, 0x4d, 0x4e, 0x4f,
    0x80, 0xa0, 0xa8, 0xac, 0xb0, 0xb2, 0xb4, 0xb6, 0xb8, 0xb9, 0xba, 0xbb, 0xbc, 0xbd, 0xbe, 0xbf,
    0xc0, 0xc1, 0xc2, 0xc3, 0xc4, 0xc5, 0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xcb, 0xcc, 0xcd, 0xce, 0xcf };

  return lut_f6_e2m3_to_hf8[ (unsigned char)(in & 0x3f) ];
}

LIBXSMM_INLINE
unsigned char convert_f6_e3m2_to_hf8( unsigned char in ) {
  unsigned char lut_f6_e3m2_to_hf8[64] =
  { 0x00, 0x18, 0x20, 0x24, 0x28, 0x2a, 0x2c, 0x2e, 0x30, 0x32, 0x34, 0x36, 0x38, 0x3a, 0x3c, 0x3e,
    0x40, 0x42, 0x44, 0x46, 0x48, 0x4a, 0x4c, 0x4e, 0x50, 0x52, 0x54, 0x56, 0x58, 0x5a, 0x5c, 0x5e,
    0x80, 0x98, 0xa0, 0xa4, 0xa8, 0xaa, 0xac, 0xae, 0xb0, 0xb2, 0xb4, 0xb6, 0xb8, 0xba, 0xbc, 0xbe,
    0xc0, 0xc2, 0xc4, 0xc6, 0xc8, 0xca, 0xcc, 0xce, 0xd0, 0xd2, 0xd4, 0xd6, 0xd8, 0xda, 0xdc, 0xde };

  return lut_f6_e3m2_to_hf8[ (unsigned char)(in & 0x3f) ];
}

LIBXSMM_INLINE
float fsigmoid(float x) {
  if ( libxsmm_get_target_archid() == LIBXSMM_X86_SSE42 ||
       libxsmm_get_target_archid() == LIBXSMM_X86_SSE3  ||
       libxsmm_get_target_archid() == LIBXSMM_X86_AVX   ||
       libxsmm_get_target_archid() == LIBXSMM_X86_AVX2  ||
       libxsmm_get_target_archid() == LIBXSMM_X86_AVX2_ADL ||
       libxsmm_get_target_archid() == LIBXSMM_X86_GENERIC ) {
    return (ftanh_rational_78(x/2.0f) + 1.0f)/2.0f;
  } else {
    libxsmm_meltw_unary_shape unary_shape     = libxsmm_create_meltw_unary_shape( 1, 1, 1, 1, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32, LIBXSMM_DATATYPE_F32 );
    libxsmm_meltwfunction_unary unary_kernel  = libxsmm_dispatch_meltw_unary( LIBXSMM_MELTW_TYPE_UNARY_SIGMOID, unary_shape, LIBXSMM_MELTW_FLAG_UNARY_NONE );
    libxsmm_meltw_unary_param unary_param;
    float in = x, out;
    if( unary_kernel == NULL ) {
      printf("JIT failed, please run with LIBXSMM_VERBOSE=-1 and/or with debug mode LIBXSMM library!\n");
      exit(-1);
    }
    unary_param.in.primary  = &in;
    unary_param.out.primary = &out;
    unary_kernel( &unary_param );
    return out;
  }
}

LIBXSMM_INLINE
void relu_f32_f32_gold(libxsmm_blasint M, libxsmm_blasint N, libxsmm_blasint ldi, libxsmm_blasint ldo, libxsmm_blasint ldo_mask, float *in, float *out, float alpha, unsigned char *out_mask, unsigned char type, libxsmm_blasint use_bitmask) {
  libxsmm_blasint i, j;
  if ( (type != 2) && (use_bitmask > 0)) {
    memset(out_mask, 0, (size_t)ldo_mask*N);
    for ( j = 0; j < N; ++j ) {
      for ( i = 0; i < M; ++i ) {
        out_mask[(j*ldo_mask) + i/8] |= (unsigned char)(( in[(j*ldi) + i] <= 0.0f ) ? 0x0 : (1 << (i%8)) );
      }
    }
  }
  for ( j = 0; j < N; ++j ) {
    for ( i = 0; i < M; ++i ) {
      if ( type == 0 ) {
        out[(j*ldo) + i] = ( in[(j*ldi) + i] <= 0.0f ) ? 0.0f : in[(j*ldi) + i];
      } else if ( type == 1 ) {
        out[(j*ldo) + i] = ( in[(j*ldi) + i] <= 0.0f ) ? alpha*in[(j*ldi) + i] : in[(j*ldi) + i];
      } else if ( type == 2 ) {
        out[(j*ldo) + i] = ( in[(j*ldi) + i] <= 0.0f ) ? alpha * (LIBXSMM_EXPF(in[(j*ldi) + i])-1.0f) : in[(j*ldi) + i];
      }
    }
  }
}

LIBXSMM_INLINE
void relu_bf16_bf16_gold(libxsmm_blasint M, libxsmm_blasint N, libxsmm_blasint ldi, libxsmm_blasint ldo, libxsmm_blasint ldo_mask, libxsmm_bfloat16 *in, libxsmm_bfloat16 *out, float alpha, unsigned char *out_mask, unsigned char type, libxsmm_blasint use_bitmask) {
  libxsmm_blasint i, j;
  if ( (type != 2) && (use_bitmask > 0)) {
    memset(out_mask, 0, (size_t)ldo_mask*N);
    for ( j = 0; j < N; ++j ) {
      for ( i = 0; i < M; ++i ) {
        out_mask[(j*ldo_mask) + i/8] |= (unsigned char)(( (in[(j*ldi) + i] & 0x8000) == 0x8000 ) ? 0x0 : (1 << (i%8)) );
      }
    }
  }
  for ( j = 0; j < N; ++j ) {
    for ( i = 0; i < M; ++i ) {
      if ( type == 0 ) {
        out[(j*ldo) + i] = ( ((in[(j*ldi) + i] & 0x8000) == 0x8000) || (in[(j*ldi) + i] == 0x0) ) ? 0 : in[(j*ldi) + i];
      } else if ( type == 1 ) {
        union libxsmm_bfloat16_f32 bf16_hp;
        union libxsmm_bfloat16_f32 bf16_hp_out;
        bf16_hp.i[0] = 0;
        bf16_hp.i[1] = in[(j*ldi) + i];
        bf16_hp_out.f = ( ((in[(j*ldi) + i] & 0x8000) == 0x8000) || (in[(j*ldi) + i] == 0x0) ) ? alpha*bf16_hp.f : bf16_hp.f;
        out[(j*ldo) + i] = bf16_hp_out.i[1];
      } else if ( type == 2 ) {
        float in_f;
        libxsmm_bfloat16 res;
        union libxsmm_bfloat16_f32 bf16_hp;
        bf16_hp.i[1] = in[(j*ldi) + i];
        bf16_hp.i[0] = 0;
        in_f = bf16_hp.f;
        in_f = alpha * (LIBXSMM_EXPF(in_f)-1.0f);
        libxsmm_rne_convert_fp32_bf16( &in_f, &res, 1 );
        out[(j*ldo) + i] = ( ((in[(j*ldi) + i] & 0x8000) == 0x8000) || (in[(j*ldi) + i] == 0x0) ) ? res : in[(j*ldi) + i];
      }
    }
  }
}

LIBXSMM_INLINE
void relu_bf8_bf8_gold(libxsmm_blasint M, libxsmm_blasint N, libxsmm_blasint ldi, libxsmm_blasint ldo, libxsmm_blasint ldo_mask, libxsmm_bfloat8 *in, libxsmm_bfloat8 *out, float alpha, unsigned char *out_mask, unsigned char type, libxsmm_blasint use_bitmask) {
  libxsmm_blasint i, j;
  if ( (type != 2) && (use_bitmask > 0)) {
    memset(out_mask, 0, ldo_mask*N);
    for ( j = 0; j < N; ++j ) {
      for ( i = 0; i < M; ++i ) {
        out_mask[(j*ldo_mask) + i/8] |= (unsigned char)(( ((in[(j*ldi) + i] & 0x80) == 0x80) || (in[(j*ldi) + i] == 0x00) ) ? 0x0 : (1 << (i%8)) );
      }
    }
  }
  for ( j = 0; j < N; ++j ) {
    for ( i = 0; i < M; ++i ) {
      if ( type == 0 ) {
        out[(j*ldo) + i] = ( ((in[(j*ldi) + i] & 0x80) == 0x80) || (in[(j*ldi) + i] == 0x00) ) ? 0 : in[(j*ldi) + i];
      } else if ( type == 1 ) {
        union libxsmm_bfloat8_f16 bf8_hp;
        float in_f = 0.0f;
        float res = 0.0f;;
        bf8_hp.i[0] = 0;
        bf8_hp.i[1] = in[(j*ldi) + i];
        in_f = libxsmm_convert_f16_to_f32( bf8_hp.hf );
        res = ( ((in[(j*ldi) + i] & 0x80) == 0x80) || (in[(j*ldi) + i] == 0x00) ) ? alpha*in_f : in_f;
        libxsmm_rne_convert_fp32_bf8( &res, &(out[(j*ldo) + i]), 1 );
      } else if ( type == 2 ) {
        union libxsmm_bfloat8_f16 bf8_hp;
        float in_f = 0.0f;
        libxsmm_bfloat8 res = 0;
        bf8_hp.i[1] = in[(j*ldi) + i];
        bf8_hp.i[0] = 0;
        in_f = libxsmm_convert_f16_to_f32( bf8_hp.hf );
        in_f = alpha * (LIBXSMM_EXPF(in_f)-1.0f);
        libxsmm_rne_convert_fp32_bf8( &in_f, &res, 1 );
        out[(j*ldo) + i] = ( ((in[(j*ldi) + i] & 0x80) == 0x80) || (in[(j*ldi) + i] == 0x00) ) ? res : in[(j*ldi) + i];
      }
    }
  }
}

LIBXSMM_INLINE
void apply_relu(const gemm_def *i_gemm_def, void *l_c_gold, void *l_relu_bitmask_gold, libxsmm_blasint use_bitmask) {
  unsigned int ldc = i_gemm_def->ldc;
  unsigned int m = i_gemm_def->m;
  unsigned int n = i_gemm_def->n;
  if (i_gemm_def->c_type == LIBXSMM_DATATYPE_F32) {
    float* f_c_gold = (float*)l_c_gold;
    relu_f32_f32_gold(m, n, ldc, ldc, i_gemm_def->uop_ld, f_c_gold, f_c_gold, 0, (unsigned char *)l_relu_bitmask_gold, 0, use_bitmask);
  } else if (i_gemm_def->c_type == LIBXSMM_DATATYPE_BF16 || i_gemm_def->c_type == LIBXSMM_DATATYPE_F16) {
    libxsmm_bfloat16* h_c_gold = (libxsmm_bfloat16*)l_c_gold;
    relu_bf16_bf16_gold(m, n, ldc, ldc, i_gemm_def->uop_ld, h_c_gold, h_c_gold, 0, (unsigned char *)l_relu_bitmask_gold, 0, use_bitmask);
  } else if (i_gemm_def->c_type == LIBXSMM_DATATYPE_BF8) {
    libxsmm_bfloat8* h_c_gold = (libxsmm_bfloat8*)l_c_gold;
    relu_bf8_bf8_gold(m, n, ldc, ldc, i_gemm_def->uop_ld, h_c_gold, h_c_gold, 0, (unsigned char *)l_relu_bitmask_gold, 0, use_bitmask);
  } else if (i_gemm_def->c_type == LIBXSMM_DATATYPE_HF8) {
    libxsmm_hfloat8* h_c_gold = (libxsmm_hfloat8*)l_c_gold;
    relu_bf8_bf8_gold(m, n, ldc, ldc, i_gemm_def->uop_ld, (libxsmm_bfloat8*)h_c_gold, (libxsmm_bfloat8*)h_c_gold, 0, (unsigned char *)l_relu_bitmask_gold, 0, use_bitmask);
  }
}

LIBXSMM_INLINE
void apply_sigmoid(const gemm_def *i_gemm_def, void *l_c_gold) {
  const libxsmm_blasint ldc = i_gemm_def->ldc;
  const libxsmm_blasint m = i_gemm_def->m;
  const libxsmm_blasint n = i_gemm_def->n;
  libxsmm_blasint i, j;
  if (i_gemm_def->c_type == LIBXSMM_DATATYPE_F32) {
    float* f_c_gold = (float*)l_c_gold;
    for (j = 0; j < n; j++) {
      for (i = 0; i < m; i++) {
        f_c_gold[i + j * ldc] = fsigmoid(f_c_gold[i + j * ldc]);
      }
    }
  } else if (i_gemm_def->c_type == LIBXSMM_DATATYPE_BF16) {
    libxsmm_bfloat16* h_c_gold = (libxsmm_bfloat16*)l_c_gold;
    for (j = 0; j < n; j++) {
      for (i = 0; i < m; i++) {
        union libxsmm_bfloat16_f32 tmp_c;
        float res = 0.0f;
        tmp_c.i[0] = 0;
        tmp_c.i[1] = h_c_gold[i + j * ldc];
        res = fsigmoid(tmp_c.f);
        libxsmm_rne_convert_fp32_bf16( &res, &h_c_gold[i + j * ldc], 1 );
      }
    }
  } else if (i_gemm_def->c_type == LIBXSMM_DATATYPE_F16) {
    libxsmm_float16* h_c_gold = (libxsmm_float16*)l_c_gold;
    for (j = 0; j < n; j++) {
      for (i = 0; i < m; i++) {
        float res = 0.0;
        libxsmm_convert_f16_f32(&h_c_gold[i + j * ldc], &res, 1);
        res = fsigmoid(res);
        libxsmm_rne_convert_fp32_f16( &res, &h_c_gold[i + j * ldc], 1 );
      }
    }
  } else if (i_gemm_def->c_type == LIBXSMM_DATATYPE_BF8) {
    libxsmm_bfloat8* h_c_gold = (libxsmm_bfloat8*)l_c_gold;
    for (j = 0; j < n; j++) {
      for (i = 0; i < m; i++) {
        union libxsmm_bfloat8_f16 tmp_c;
        float res = 0.0f;
        float tmp_c_f = 0.0f;
        tmp_c.i[0] = 0;
        tmp_c.i[1] = h_c_gold[i + j * ldc];
        tmp_c_f = libxsmm_convert_f16_to_f32( tmp_c.hf );
        res = fsigmoid(tmp_c_f);
        libxsmm_rne_convert_fp32_bf8( &res, &h_c_gold[i + j * ldc], 1 );
      }
    }
  } else if (i_gemm_def->c_type == LIBXSMM_DATATYPE_HF8) {
    libxsmm_hfloat8* h_c_gold = (libxsmm_hfloat8*)l_c_gold;
    for (j = 0; j < n; j++) {
      for (i = 0; i < m; i++) {
        float res = 0.0f;
        float tmp_c_f = 0.0f;
        libxsmm_convert_hf8_f32(&h_c_gold[i + j * ldc], &tmp_c_f, 1);
        res = fsigmoid(tmp_c_f);
        libxsmm_rne_convert_fp32_hf8( &res, &h_c_gold[i + j * ldc], 1 );
      }
    }
  }
}

LIBXSMM_INLINE
double get_random_posneg_p5_num(void) {
  /* multiples of 1/8 in [-1/2, 5/8]: exact in all float types, so F32/F64 sums are exact in any order */
  return (double)((int)(libxsmm_rng_f64() * 10.0) - 4) / 8.0;
}

LIBXSMM_INLINE
double get_random_pos_p5_num(void) {
  /* multiples of 1/8 in [1/8, 1] */
  return (double)((int)(libxsmm_rng_f64() * 8.0) + 1) / 8.0;
}

LIBXSMM_INLINE
void negate_random_cols_rows ( const libxsmm_datatype dtype, void* data, const libxsmm_blasint br, const libxsmm_blasint ld, const libxsmm_blasint n, const libxsmm_blasint cols_rows ) {
  double* d_data = (double*) data;
  float* f_data = (float*) data;
  libxsmm_bfloat16* bf16_data = (libxsmm_bfloat16*) data;
  libxsmm_float16* f16_data = (libxsmm_float16*) data;
  libxsmm_bfloat8* bf8_data = (libxsmm_bfloat8*) data;
  libxsmm_hfloat8* hf8_data = (libxsmm_hfloat8*) data;

  libxsmm_blasint l_r, l_i, l_j;
  if (cols_rows == 0) {
    for (l_j = 0; l_j < n; l_j++) {
      double column_coeff = ( libxsmm_rng_f64() > 0.5 ) ? -1.0 : 1.0;
      for (l_r = 0; l_r < br; l_r++) {
        for (l_i = 0; l_i < ld; l_i++) {
          if ( dtype == LIBXSMM_DATATYPE_F64 ) {
            d_data[(l_r * ld * n) + (l_j * ld) + l_i] *= column_coeff;
          } else if ( dtype == LIBXSMM_DATATYPE_F32 ) {
            f_data[(l_r * ld * n) + (l_j * ld) + l_i] *= (float)column_coeff;
          } else if ( dtype == LIBXSMM_DATATYPE_BF16 ) {
            libxsmm_bfloat16_f32 tmp /*= { 0 }*/;
            tmp.i[0] = 0;
            tmp.i[1] = bf16_data[(l_r * ld * n) + (l_j * ld) + l_i];
            tmp.f *= (float)column_coeff;
            bf16_data[(l_r * ld * n) + (l_j * ld) + l_i] = tmp.i[1];
          } else if ( dtype == LIBXSMM_DATATYPE_F16 ) {
            if ( column_coeff < 0.0 ) f16_data[(l_r * ld * n) + (l_j * ld) + l_i] ^= 0x8000;
          } else if ( dtype == LIBXSMM_DATATYPE_BF8 ) {
            libxsmm_bfloat8_f16 tmp /*= { 0 }*/;
            float tmp_f = 0.0f;
            tmp.i[0] = 0;
            tmp.i[1] = bf8_data[(l_r * ld * n) + (l_j * ld) + l_i];
            tmp_f = libxsmm_convert_f16_to_f32( tmp.hf );
            tmp_f *= (float)column_coeff;
            libxsmm_rne_convert_fp32_bf8( &tmp_f, &(bf8_data[(l_r * ld * n) + (l_j * ld) + l_i]), 1 );
          } else if ( dtype == LIBXSMM_DATATYPE_HF8 ) {
            float tmp_f = 0.0f;
            libxsmm_convert_hf8_f32(&hf8_data[(l_r * ld * n) + (l_j * ld) + l_i], &tmp_f, 1);
            tmp_f *= (float)column_coeff;
            libxsmm_rne_convert_fp32_hf8( &tmp_f, &(hf8_data[(l_r * ld * n) + (l_j * ld) + l_i]), 1 );
          } else {
          }
        }
      }
    }
  } else {
    for (l_i = 0; l_i < ld; l_i++) {
      double row_coeff = ( libxsmm_rng_f64() > 0.5 ) ? -1.0 : 1.0;
      for (l_r = 0; l_r < br; l_r++) {
        for (l_j = 0; l_j < n; l_j++) {
          if ( dtype == LIBXSMM_DATATYPE_F64 ) {
            d_data[(l_r * ld * n) + (l_j * ld) + l_i] *= row_coeff;
          } else if ( dtype == LIBXSMM_DATATYPE_F32 ) {
            f_data[(l_r * ld * n) + (l_j * ld) + l_i] *= (float)row_coeff;
          } else if ( dtype == LIBXSMM_DATATYPE_BF16 ) {
            libxsmm_bfloat16_f32 tmp /*= { 0 }*/;
            tmp.i[0] = 0;
            tmp.i[1] = bf16_data[(l_r * ld * n) + (l_j * ld) + l_i];
            tmp.f *= (float)row_coeff;
            bf16_data[(l_r * ld * n) + (l_j * ld) + l_i] = tmp.i[1];
          } else if ( dtype == LIBXSMM_DATATYPE_F16 ) {
            if ( row_coeff < 0.0 ) f16_data[(l_r * ld * n) + (l_j * ld) + l_i] ^= 0x8000;
          } else if ( dtype == LIBXSMM_DATATYPE_BF8 ) {
            libxsmm_bfloat8_f16 tmp /*= { 0 }*/;
            float tmp_f = 0.0f;
            tmp.i[0] = 0;
            tmp.i[1] = bf8_data[(l_r * ld * n) + (l_j * ld) + l_i];
            tmp_f = libxsmm_convert_f16_to_f32( tmp.hf );
            tmp_f *= (float)row_coeff;
            libxsmm_rne_convert_fp32_bf8( &tmp_f, &(bf8_data[(l_r * ld * n) + (l_j * ld) + l_i]), 1 );
          }  else if ( dtype == LIBXSMM_DATATYPE_HF8 ) {
            float tmp_f = 0.0f;
            libxsmm_convert_hf8_f32(&hf8_data[(l_r * ld * n) + (l_j * ld) + l_i], &tmp_f, 1);
            tmp_f *= (float)row_coeff;
            libxsmm_rne_convert_fp32_hf8( &tmp_f, &(hf8_data[(l_r * ld * n) + (l_j * ld) + l_i]), 1 );
          } else {
          }
        }
      }
    }
  }
}

LIBXSMM_INLINE
void init_random_matrix( const gemm_def *i_gemm_def, const libxsmm_datatype dtype, void* data, const libxsmm_blasint br, const libxsmm_blasint ld, const libxsmm_blasint n, const libxsmm_blasint pos_val_only ) {
  double* d_data = (double*) data;
  float* f_data = (float*) data;
  libxsmm_bfloat16* bf16_data = (libxsmm_bfloat16*) data;
  libxsmm_float16* f16_data = (libxsmm_float16*) data;
  libxsmm_bfloat8* bf8_data = (libxsmm_bfloat8*) data;
  libxsmm_hfloat8* hf8_data = (libxsmm_hfloat8*) data;
  int* i_data = (int*) data;
  short* s_data = (short*) data;
  /* plain char is unsigned on aarch64 */
  signed char* sc_data = (signed char*) data;
  unsigned char* uc_data = (unsigned char*) data;
  libxsmm_blasint l_r, l_i, l_j;

  for (l_r = 0; l_r < br; l_r++) {
    for (l_i = 0; l_i < ld; l_i++) {
      for (l_j = 0; l_j < n; l_j++) {
        if ( dtype == LIBXSMM_DATATYPE_F64 ) {
          d_data[(l_r * ld * n) + (l_j * ld) + l_i] = (pos_val_only > 0 ) ? get_random_pos_p5_num() :  get_random_posneg_p5_num();
        } else if ( dtype == LIBXSMM_DATATYPE_F32 ) {
          f_data[(l_r * ld * n) + (l_j * ld) + l_i] = (pos_val_only > 0 ) ? (float)get_random_pos_p5_num() : (float)get_random_posneg_p5_num();
        } else if ( dtype == LIBXSMM_DATATYPE_BF32 ) {
          f_data[(l_r * ld * n) + (l_j * ld) + l_i] = (pos_val_only > 0 ) ? (float)get_random_pos_p5_num() : (float)get_random_posneg_p5_num();
        } else if ( dtype == LIBXSMM_DATATYPE_BF16 ) {
          libxsmm_bfloat16_f32 tmp /*= { 0 }*/;
          tmp.f = (pos_val_only > 0 ) ? (float)get_random_pos_p5_num() : (float)get_random_posneg_p5_num();
          bf16_data[(l_r * ld * n) + (l_j * ld) + l_i] = tmp.i[1];
        } else if ( dtype == LIBXSMM_DATATYPE_F16 ) {
          float val = (pos_val_only > 0 ) ? (float)get_random_pos_p5_num() : (float)get_random_posneg_p5_num();
          libxsmm_rne_convert_fp32_f16(&val, &(f16_data[(l_r * ld * n) + (l_j * ld) + l_i]), 1);
        } else if ( dtype == LIBXSMM_DATATYPE_BF8 ) {
          union libxsmm_bfloat8_f16 tmp/* = { 0 }*/;
          tmp.hf = libxsmm_convert_f32_to_f16( (float)get_random_posneg_p5_num() );
          bf8_data[(l_r * ld * n) + (l_j * ld) + l_i] = tmp.i[1];
        } else if ( dtype == LIBXSMM_DATATYPE_HF8 ) {
          float tmp_rnd = (float)get_random_posneg_p5_num();
          libxsmm_rne_convert_fp32_hf8( &tmp_rnd, &hf8_data[(l_r * ld * n) + (l_j * ld) + l_i], 1 );
        } else if ( dtype == LIBXSMM_DATATYPE_I32 ) {
          i_data[(l_r * ld * n) + (l_j * ld) + l_i] = (int)  (get_random_posneg_p5_num() * 40.0);
        } else if ( dtype == LIBXSMM_DATATYPE_I16 ) {
          s_data[(l_r * ld * n) + (l_j * ld) + l_i] = (short)(get_random_posneg_p5_num() * 40.0);
        } else if ( dtype == LIBXSMM_DATATYPE_I8 ) {
          if (i_gemm_def->is_Ai4Bf16_gemm > 0 || i_gemm_def->is_Ai4Bi8_gemm > 0 || i_gemm_def->is_Ai2Bi8_gemm > 0 || i_gemm_def->is_Ai1Bi8_gemm > 0) {
            if (i_gemm_def->is_Ai2Bi8_gemm > 0) {
               if ( pos_val_only != 0 ) {
                uc_data[(l_r * ld * n) + (l_j * ld) + l_i] = ((unsigned char) (get_random_pos_p5_num() * 10.0))%256;
              } else {
                sc_data[(l_r * ld * n) + (l_j * ld) + l_i] = (signed char)(((signed char) (get_random_posneg_p5_num() * 10.0))%2);
              }
            } else if (i_gemm_def->is_Ai1Bi8_gemm > 0) {
                unsigned char coin = ((unsigned char) (get_random_pos_p5_num() * 10.0))%2;
                sc_data[(l_r * ld * n) + (l_j * ld) + l_i] = (coin == 0) ? +1 : -1;
            } else {
              if ( pos_val_only != 0 ) {
                uc_data[(l_r * ld * n) + (l_j * ld) + l_i] = ((unsigned char) (get_random_pos_p5_num() * 10.0))%16;
              } else {
                sc_data[(l_r * ld * n) + (l_j * ld) + l_i] = (signed char)(((signed char) (get_random_posneg_p5_num() * 10.0))%8);
              }
            }
          } else {
            if ( pos_val_only != 0 ) {
              uc_data[(l_r * ld * n) + (l_j * ld) + l_i] = (unsigned char) (get_random_pos_p5_num() * 20.0);
            } else {
              sc_data[(l_r * ld * n) + (l_j * ld) + l_i] = (signed char) (get_random_posneg_p5_num() * 40.0);
            }
          }
        } else {
          /* should not happen, @TODO: need return type */
        }
      }
    }
  }
}

LIBXSMM_INLINE
void init_identity_matrix( const libxsmm_blasint vnni_pack, const libxsmm_datatype dtype, void* data, const libxsmm_blasint br, const libxsmm_blasint ld, const libxsmm_blasint n ) {
  double* d_data = (double*) data;
  float* f_data = (float*) data;
  libxsmm_bfloat16* bf16_data = (libxsmm_bfloat16*) data;
  libxsmm_float16* f16_data = (libxsmm_float16*) data;
  libxsmm_bfloat8* bf8_data = (libxsmm_bfloat8*) data;
  libxsmm_hfloat8* hf8_data = (libxsmm_hfloat8*) data;
  int* i_data = (int*) data;
  short* s_data = (short*) data;
  char* sc_data = (char*) data;
  libxsmm_blasint l_r, l_i, l_j, l_k;
  libxsmm_blasint l_n_block = ( vnni_pack != 0) ? libxsmm_cpuid_dot_pack_factor(dtype) : 1;

  for (l_r = 0; l_r < br; l_r++) {
    for (l_i = 0; l_i < ld; l_i++) {
      for (l_j = 0; l_j < n/l_n_block; l_j++) {
        for (l_k = 0; l_k < l_n_block; l_k++) {
          if ( dtype == LIBXSMM_DATATYPE_F64 ) {
            d_data[(l_r * ld * n) + (l_j * ld * l_n_block) + (l_i * l_n_block) + l_k] = ( l_i == (l_j*l_n_block + l_k) ) ? 1.0  : 0.0;
          } else if ( dtype == LIBXSMM_DATATYPE_F32 ) {
            f_data[(l_r * ld * n) + (l_j * ld * l_n_block) + (l_i * l_n_block) + l_k] = ( l_i == (l_j*l_n_block + l_k) ) ? 1.0f : 0.0f;
          } else if ( dtype == LIBXSMM_DATATYPE_BF16 ) {
            libxsmm_bfloat16_f32 tmp /*= { 0 }*/;
            tmp.f = ( l_i == (l_j*l_n_block + l_k) ) ? 1.0f : 0.0f;
            bf16_data[(l_r * ld * n) + (l_j * ld * l_n_block) + (l_i * l_n_block) + l_k] = tmp.i[1];
          } else if ( dtype == LIBXSMM_DATATYPE_F16 ) {
            float val = ( l_i == (l_j*l_n_block + l_k) ) ? 1.0f : 0.0f;
            libxsmm_rne_convert_fp32_f16(&val, &(f16_data[(l_r * ld * n) + (l_j * ld * l_n_block) + (l_i * l_n_block) + l_k]), 1);
          } else if ( dtype == LIBXSMM_DATATYPE_BF8 ) {
            union libxsmm_bfloat8_f16 tmp/* = { 0 }*/;
            tmp.hf = libxsmm_convert_f32_to_f16( ( l_i == (l_j*l_n_block + l_k) ) ? 1.0f : 0.0f );
            bf8_data[(l_r * ld * n) + (l_j * ld * l_n_block) + (l_i * l_n_block) + l_k] = tmp.i[1];
          } else if ( dtype == LIBXSMM_DATATYPE_HF8 ) {
            float tmp_rnd = ( l_i == (l_j*l_n_block + l_k) ) ? 1.0f : 0.0f;
            libxsmm_rne_convert_fp32_hf8( &tmp_rnd, &hf8_data[(l_r * ld * n) + (l_j * ld * l_n_block) + (l_i * l_n_block) + l_k], 1 );
          } else if ( dtype == LIBXSMM_DATATYPE_I32 ) {
            i_data[(l_r * ld * n) + (l_j * ld * l_n_block) + (l_i * l_n_block) + l_k] = ( l_i == (l_j*l_n_block + l_k) ) ? 1 : 0;
          } else if ( dtype == LIBXSMM_DATATYPE_I16 ) {
            s_data[(l_r * ld * n) + (l_j * ld * l_n_block) + (l_i * l_n_block) + l_k] = ( l_i == (l_j*l_n_block + l_k) ) ? 1 : 0;
          } else if ( dtype == LIBXSMM_DATATYPE_I8 ) {
            sc_data[(l_r * ld * n) + (l_j * ld * l_n_block) + (l_i * l_n_block) + l_k] = ( l_i == (l_j*l_n_block + l_k) ) ? 1 : 0;
          } else {
            /* should not happen, @TODO: need return type */
          }
        }
      }
    }
  }
}

LIBXSMM_INLINE
void init_zero_matrix( const libxsmm_datatype dtype, void* data, const libxsmm_blasint br, const libxsmm_blasint ld, const libxsmm_blasint n ) {
  char* l_data = (char*) data;
  memset( l_data, 0x0, (size_t)br*ld*n*LIBXSMM_TYPESIZE(dtype) );
}

LIBXSMM_INLINE
void init_garbage_matrix( const libxsmm_datatype dtype, void* data, const libxsmm_blasint br, const libxsmm_blasint ld, const libxsmm_blasint n ) {
  char* l_data = (char*) data;
  memset( l_data, 0xdeadbeef, (size_t)br*ld*n*LIBXSMM_TYPESIZE(dtype) );
}

LIBXSMM_INLINE
void convert_output_to_vnni2(gemm_def* i_gemm_def, void* l_c_gold ) {
  libxsmm_blasint l_i, l_j, l_i2;
  libxsmm_blasint ldc = i_gemm_def->ldc;
  libxsmm_blasint m = i_gemm_def->m;
  libxsmm_blasint n = i_gemm_def->n;

  if (i_gemm_def->c_type == LIBXSMM_DATATYPE_BF16 || i_gemm_def->c_type == LIBXSMM_DATATYPE_F16) {
    libxsmm_bfloat16* h_c   = (libxsmm_bfloat16*)l_c_gold;
    libxsmm_bfloat16* tmp_c = (libxsmm_bfloat16*) libxsmm_aligned_malloc((size_t)ldc*n*sizeof(libxsmm_bfloat16), 64);
    /* Copy to tmp_c */
    memcpy(tmp_c, h_c, (size_t)ldc*n*sizeof(libxsmm_bfloat16));
    /* convert to vnni */
    for (l_i = 0; l_i < n/2; l_i++) {
      for (l_j = 0; l_j < m; l_j++) {
        for (l_i2 = 0; l_i2 < 2; l_i2++) {
          h_c[(l_i*ldc*2)+(l_j*2)+l_i2] = tmp_c[(((l_i*2)+l_i2)*ldc)+l_j];
        }
      }
    }
    libxsmm_free(tmp_c);
  } else {
    /* Should not happen, @TODO need return type */
  }
}

LIBXSMM_INLINE
void convert_output_to_vnni4(gemm_def* i_gemm_def, void* l_c_gold ) {
  libxsmm_blasint l_i, l_j, l_i2;
  libxsmm_blasint ldc = i_gemm_def->ldc;
  libxsmm_blasint m = i_gemm_def->m;
  libxsmm_blasint n = i_gemm_def->n;

  if (i_gemm_def->c_type == LIBXSMM_DATATYPE_BF8) {
    libxsmm_bfloat8* h_c   = (libxsmm_bfloat8*)l_c_gold;
    libxsmm_bfloat8* tmp_c = (libxsmm_bfloat8*) libxsmm_aligned_malloc((size_t)ldc*n*sizeof(libxsmm_bfloat8), 64);
    /* Copy to tmp_c */
    memcpy(tmp_c, h_c, (size_t)ldc*n*sizeof(libxsmm_bfloat8));
    /* convert to vnni */
    for (l_i = 0; l_i < n/4; l_i++) {
      for (l_j = 0; l_j < m; l_j++) {
        for (l_i2 = 0; l_i2 < 4; l_i2++) {
          h_c[(l_i*ldc*4)+(l_j*4)+l_i2] = tmp_c[(((l_i*4)+l_i2)*ldc)+l_j];
        }
      }
    }
    libxsmm_free(tmp_c);
  } else if (i_gemm_def->c_type == LIBXSMM_DATATYPE_HF8) {
    libxsmm_hfloat8* h_c   = (libxsmm_hfloat8*)l_c_gold;
    libxsmm_hfloat8* tmp_c = (libxsmm_hfloat8*) libxsmm_aligned_malloc((size_t)ldc*n*sizeof(libxsmm_hfloat8), 64);
    /* Copy to tmp_c */
    memcpy(tmp_c, h_c, (size_t)ldc*n*sizeof(libxsmm_hfloat8));
    /* convert to vnni */
    for (l_i = 0; l_i < n/4; l_i++) {
      for (l_j = 0; l_j < m; l_j++) {
        for (l_i2 = 0; l_i2 < 4; l_i2++) {
          h_c[(l_i*ldc*4)+(l_j*4)+l_i2] = tmp_c[(((l_i*4)+l_i2)*ldc)+l_j];
        }
      }
    }
    libxsmm_free(tmp_c);
  } else if (i_gemm_def->c_type == LIBXSMM_DATATYPE_BF16 || i_gemm_def->c_type == LIBXSMM_DATATYPE_F16 || i_gemm_def->c_type == LIBXSMM_DATATYPE_I16) {
    libxsmm_bfloat16* h_c   = (libxsmm_bfloat16*)l_c_gold;
    libxsmm_bfloat16* tmp_c = (libxsmm_bfloat16*) libxsmm_aligned_malloc((size_t)ldc*n*sizeof(libxsmm_bfloat16), 64);
    /* Copy to tmp_c */
    memcpy(tmp_c, h_c, (size_t)ldc*n*sizeof(libxsmm_bfloat16));
    /* convert to vnni */
    for (l_i = 0; l_i < n/4; l_i++) {
      for (l_j = 0; l_j < m; l_j++) {
        for (l_i2 = 0; l_i2 < 4; l_i2++) {
          h_c[(l_i*ldc*4)+(l_j*4)+l_i2] = tmp_c[(((l_i*4)+l_i2)*ldc)+l_j];
        }
      }
    }
    libxsmm_free(tmp_c);
  } else {
    /* Should not happen, @TODO need return type */
  }
}

/* Upconvert a single FP8 byte to f32 based on its FP8 flavor (BF8=E5M2, HF8=E4M3).
   Enables mixed A/B FP8 GEMM reference where A and B use different FP8 types. */
LIBXSMM_INLINE
float sample_convert_fp8_to_f32_by_type( unsigned char in, libxsmm_datatype dtype ) {
  if ( dtype == LIBXSMM_DATATYPE_HF8 ) {
    float tmp_f = 0.0f;
    libxsmm_hfloat8 tmp_hf8 = (libxsmm_hfloat8)in;
    libxsmm_convert_hf8_f32( &tmp_hf8, &tmp_f, 1 );
    return tmp_f;
  } else {
    union libxsmm_bfloat8_f16 tmp_hf;
    tmp_hf.i[0] = 0;
    tmp_hf.i[1] = (libxsmm_bfloat8)in;
    return libxsmm_convert_f16_to_f32( tmp_hf.hf );
  }
}

/* Read the C element at l_idx as f32, regardless of its storage type (F32, BF8 or HF8). */
LIBXSMM_INLINE
float sample_convert_c_to_f32_by_type( const void* c, libxsmm_datatype dtype, libxsmm_blasint l_idx ) {
  if ( dtype == LIBXSMM_DATATYPE_F32 ) {
    return ((const float*)c)[l_idx];
  } else {
    return sample_convert_fp8_to_f32_by_type( ((const unsigned char*)c)[l_idx], dtype );
  }
}

/* Write an f32 accumulator back to the C element at l_idx, converting to its storage type (F32, BF8 or HF8). */
LIBXSMM_INLINE
void sample_convert_f32_to_c_by_type( float val, void* c, libxsmm_datatype dtype, libxsmm_blasint l_idx ) {
  if ( dtype == LIBXSMM_DATATYPE_F32 ) {
    ((float*)c)[l_idx] = val;
  } else if ( dtype == LIBXSMM_DATATYPE_HF8 ) {
    libxsmm_rne_convert_fp32_hf8( &val, &((libxsmm_hfloat8*)c)[l_idx], 1 );
  } else {
    libxsmm_rne_convert_fp32_bf8( &val, &((libxsmm_bfloat8*)c)[l_idx], 1 );
  }
}

LIBXSMM_INLINE
void ref_matmul( const gemm_def* i_gemm_def, const void* a, const void* b, void* c ) {
  libxsmm_blasint l_r, l_j, l_i, l_s, l_k2;
  libxsmm_blasint lda = i_gemm_def->lda;
  libxsmm_blasint ldb = i_gemm_def->ldb;
  libxsmm_blasint ldc = i_gemm_def->ldc;
  libxsmm_blasint m = i_gemm_def->m;
  libxsmm_blasint n = i_gemm_def->n;
  libxsmm_blasint k = i_gemm_def->k;

  if ( (i_gemm_def->a_type    == LIBXSMM_DATATYPE_F64) &&
       (i_gemm_def->b_type    == LIBXSMM_DATATYPE_F64) &&
       (i_gemm_def->c_type    == LIBXSMM_DATATYPE_F64) &&
       (i_gemm_def->comp_type == LIBXSMM_DATATYPE_F64)    ) {
    const double* d_a = (const double*)a;
    const double* d_b = (const double*)b;
    double*       d_c = (double*)c;

    for (l_j = 0; l_j < n; l_j++) {
      for (l_i = 0; l_i < m; l_i++) {
        if ( i_gemm_def->beta == 0 ) {
          d_c[(l_j * ldc) + l_i] = 0.0;
        }
        for (l_r = 0; l_r < i_gemm_def->br_count; l_r++) {
          for (l_s = 0; l_s < k; l_s++) {
            if (i_gemm_def->trans_b == 0) {
              if (i_gemm_def->trans_a == 0) {
                d_c[(l_j * ldc) + l_i] += d_a[(l_r * lda * k) + (l_s * lda) + l_i] *
                                                   d_b[(l_r * ldb * n) + (l_j * ldb) + l_s];
              } else {
                d_c[(l_j * ldc) + l_i] += d_a[(l_r * lda * m) + (l_i * lda) + l_s] *
                                                   d_b[(l_r * ldb * n) + (l_j * ldb) + l_s];
              } /* if-else l_trans_a */
            } else {
              if (i_gemm_def->trans_a == 0) {
                d_c[(l_j * ldc) + l_i] += d_a[(l_r * lda * k) + (l_s * lda) + l_i] *
                                                   d_b[(l_r * ldb * k) + (l_s * ldb) + l_j];
              } else {
                d_c[(l_j * ldc) + l_i] += d_a[(l_r * lda * m) + (l_i * lda) + l_s] *
                                                   d_b[(l_r * ldb * k) + (l_s * ldb) + l_j];
              } /* if-else l_trans_a */
            } /* if-else l_trans_b */
          }
        }
      }
    }
  } else if ( ((i_gemm_def->a_type    == LIBXSMM_DATATYPE_F32) || (i_gemm_def->a_type == LIBXSMM_DATATYPE_BF32)) &&
              ((i_gemm_def->b_type    == LIBXSMM_DATATYPE_F32) || (i_gemm_def->b_type == LIBXSMM_DATATYPE_BF32)) &&
              (i_gemm_def->c_type    == LIBXSMM_DATATYPE_F32) &&
              (i_gemm_def->comp_type == LIBXSMM_DATATYPE_F32)    ) {
    const float* f_a = (const float*)a;
    const float* f_b = (const float*)b;
    float* f_c = (float*)c;
    int l_use_bf16 = (i_gemm_def->a_type == LIBXSMM_DATATYPE_BF32) ? 1 : 0;
    int l_use_bf16_ace = ((k % 4 == 0) && !(16 >= (m * k) || 16 >= (k * n) || 16 >= (m * n))) ? 1 : 0;

    if ( (l_use_bf16 != 0) && (l_use_bf16_ace == 0) && ((libxsmm_get_target_archid() >= LIBXSMM_X86_AVX512_ACE1) && (libxsmm_get_target_archid() < LIBXSMM_X86_ALLFEAT)) ) {
      fprintf(stderr, "Warning: The current problem size is not suitable for using BF16 emulation on AVX-512 ACE. Falling back to regular FP32 computation.\n");
      l_use_bf16 = 0;
    }

    for (l_j = 0; l_j < n; l_j++) {
      for (l_i = 0; l_i < m; l_i++) {
        if (i_gemm_def->beta == 0) {
          f_c[(l_j * ldc) + l_i] = 0.0f;
        }
        for (l_r = 0; l_r < i_gemm_def->br_count; l_r++) {
          for (l_s = 0; l_s < k; l_s++) {
            float a_val, b_val;
            if (i_gemm_def->trans_b == 0) {
              if (i_gemm_def->trans_a == 0) {
                a_val = f_a[(l_r * lda * k) + (l_s * lda) + l_i];
                b_val = f_b[(l_r * ldb * n) + (l_j * ldb) + l_s];
              } else {
                a_val = f_a[(l_r * lda * m) + (l_i * lda) + l_s];
                b_val = f_b[(l_r * ldb * n) + (l_j * ldb) + l_s];
              } /* if-else l_trans_a */
            }
            else {
              if (i_gemm_def->trans_a == 0) {
                a_val = f_a[(l_r * lda * k) + (l_s * lda) + l_i];
                b_val = f_b[(l_r * ldb * k) + (l_s * ldb) + l_j];
              } else {
                a_val = f_a[(l_r * lda * m) + (l_i * lda) + l_s];
                b_val = f_b[(l_r * ldb * k) + (l_s * ldb) + l_j];
              } /* if-else l_trans_a */
            } /* if-else l_trans_b */
            if (l_use_bf16) {
              libxsmm_bfloat16 tmp_bf16;
              libxsmm_rne_convert_fp32_bf16(&a_val, &tmp_bf16, 1);
              libxsmm_convert_bf16_f32(&tmp_bf16, &a_val, 1);
              libxsmm_rne_convert_fp32_bf16(&b_val, &tmp_bf16, 1);
              libxsmm_convert_bf16_f32(&tmp_bf16, &b_val, 1);
            }
            f_c[(l_j * ldc) + l_i] += a_val * b_val;
          }
        }
      }
    }
  } else if ( (i_gemm_def->a_type    == LIBXSMM_DATATYPE_I16) &&
              (i_gemm_def->b_type    == LIBXSMM_DATATYPE_I16) &&
              (i_gemm_def->c_type    == LIBXSMM_DATATYPE_I32) &&
              (i_gemm_def->comp_type == LIBXSMM_DATATYPE_I32)    ) {
    const short* s_a = (const short*)a;
    const short* s_b = (const short*)b;
    int*   i_c = (int*)c;
    int l_k_block = (i_gemm_def->vnni_a != 0) ? libxsmm_cpuid_dot_pack_factor(i_gemm_def->a_type) : 1;

    for (l_j = 0; l_j < n; l_j++) {
      for (l_i = 0; l_i < m; l_i++) {
        if ( i_gemm_def->beta == 0 ) {
          i_c[(l_j * ldc) + l_i] = 0;
        }
        for (l_r = 0; l_r < i_gemm_def->br_count; l_r++) {
          for (l_s = 0; l_s < (k / l_k_block); l_s++) {
            for (l_k2 = 0; l_k2 < l_k_block; l_k2++) {
              i_c[(l_j * ldc) + l_i] += s_a[(l_r * lda * k) + (l_s * (lda*l_k_block)) + (l_i*l_k_block) + l_k2] *
                                        s_b[(l_r * ldb * n) + (l_j * ldb) + (l_s*l_k_block) + l_k2];
            }
          }
        }
      }
    }
  } else if (i_gemm_def->is_Amxfp4Bi8_gemm > 0) {
    const signed char* c_a = (const signed char*)a;
    const signed char* c_b = (const signed char*)b;
    float*  i_c_f = (float*)c;
    libxsmm_bfloat16* i_c_bf16 = (libxsmm_bfloat16*)c;
    int l_k_block = 32;
    int tmp_val = 0;

    for (l_j = 0; l_j < n; l_j++) {
      for (l_i = 0; l_i < m; l_i++) {
        float f32_accum = 0.0;
        if ( i_gemm_def->beta == 0 ) {
          if (i_gemm_def->c_type == LIBXSMM_DATATYPE_F32) {
            i_c_f[(l_j * ldc) + l_i] = 0.0f;
          }
          if (i_gemm_def->c_type == LIBXSMM_DATATYPE_BF16) {
            i_c_bf16[(l_j * ldc) + l_i] = (libxsmm_bfloat16)0;
          }
        }
        for (l_r = 0; l_r < i_gemm_def->br_count; l_r++) {
          for (l_s = 0; l_s < (k / l_k_block); l_s++) {
            float scale_mxfp4 = 0.0;
            float scale_b = 0.0;
            unsigned char scale_mxfp4_uchar = 0;
            unsigned int scale_mxfp4_u32 = 0;
            float *scalef_ptr = (float*)&scale_mxfp4_u32;
            tmp_val = 0;
            for (l_k2 = 0; l_k2 < l_k_block; l_k2++) {
              tmp_val += c_a[(l_r * lda * k) + (l_s * (lda*l_k_block)) + (l_i*l_k_block) + l_k2] *
                         c_b[(l_r * ldb * n) + (l_j * ldb) + (l_s*l_k_block) + l_k2];
            }
            /* Now we have to apply the scaling */
            scale_mxfp4_uchar = i_gemm_def->scf_u8[l_r * lda * (k/l_k_block) + l_s * lda + l_i];
            scale_mxfp4_u32 = (unsigned int) scale_mxfp4_uchar;
            scale_mxfp4_u32 = scale_mxfp4_u32 << 23;
            scale_mxfp4 = *scalef_ptr;
            scale_b = i_gemm_def->scf_b_f32[l_r * (ldb/32) * n + l_j * (ldb/32) + l_s];
            f32_accum += ((float)tmp_val) * scale_mxfp4 * scale_b;
          }
        }
        if (i_gemm_def->c_type == LIBXSMM_DATATYPE_F32) {
          i_c_f[(l_j * ldc) + l_i] += f32_accum;
        }
        if (i_gemm_def->c_type == LIBXSMM_DATATYPE_BF16) {
          float up_tmp;
          libxsmm_convert_bf16_f32( &i_c_bf16[(l_j * ldc) + l_i], &up_tmp, 1 );
          up_tmp += f32_accum;
          libxsmm_rne_convert_fp32_bf16(&up_tmp, &i_c_bf16[(l_j * ldc) + l_i], 1);
        }
      }
    }
  } else if ((i_gemm_def->is_Amxfp4Bmxfp4_gemm > 0) || (i_gemm_def->is_Anvfp4Bnvfp4_gemm > 0) || (i_gemm_def->is_Afmxfp4Bfmxfp4_gemm > 0)) {
    const libxsmm_bfloat8* bf8_a = (const libxsmm_bfloat8*)a;
    const libxsmm_bfloat8* bf8_b = (const libxsmm_bfloat8*)b;
    float*  i_c_f = (float*)c;
    int l_k_block = ((i_gemm_def->is_Anvfp4Bnvfp4_gemm > 0) || (i_gemm_def->is_Afmxfp4Bfmxfp4_gemm > 0)) ? 16 : 32;
    float tmp_val = 0.0;
    unsigned int l_k3 = 0;
    unsigned int k_scale_freq = 8;

    for (l_j = 0; l_j < n; l_j++) {
      for (l_i = 0; l_i < m; l_i++) {
        float f32_accum = 0.0;
        if ( i_gemm_def->beta == 0 ) {
          if (i_gemm_def->c_type == LIBXSMM_DATATYPE_F32) {
            i_c_f[(l_j * ldc) + l_i] = 0.0f;
          }
        }
        for (l_r = 0; l_r < i_gemm_def->br_count; l_r++) {
          for (l_s = 0; l_s < (k / l_k_block); l_s++) {
            float scale_a = 0.0;
            float scale_b = 0.0;
            unsigned char scale_uchar_a = 0;
            unsigned char scale_uchar_b = 0;
            unsigned int scale_u32 = 0;
            float *scalef_ptr = (float*)&scale_u32;

            for (l_k3 = 0; l_k3 < l_k_block/k_scale_freq; l_k3++) {
              tmp_val = 0.0;
              for (l_k2 = 0; l_k2 < (libxsmm_blasint)k_scale_freq; l_k2++) {
                libxsmm_bfloat8 l_bf8_a = bf8_a[(l_r * lda * k) + (l_s * (lda*l_k_block)) + (l_i*l_k_block) + l_k2 + k_scale_freq * l_k3];
                libxsmm_bfloat8 l_bf8_b = bf8_b[(l_r * ldb * k) + (l_s * (ldb*l_k_block)) + (l_j*l_k_block) + l_k2 + k_scale_freq * l_k3];
                union libxsmm_bfloat8_f16 tmp_a_hf;
                float tmp_a_f;
                union libxsmm_bfloat8_f16 tmp_b_hf;
                float tmp_b_f;
                tmp_a_hf.i[0] = 0;
                tmp_a_hf.i[1] = l_bf8_a;
                tmp_a_f = libxsmm_convert_f16_to_f32( tmp_a_hf.hf );
                tmp_b_hf.i[0] = 0;
                tmp_b_hf.i[1] = l_bf8_b;
                tmp_b_f = libxsmm_convert_f16_to_f32( tmp_b_hf.hf );
                tmp_val += tmp_a_f * tmp_b_f;
              }
              /* Now we have to apply the scaling */
              if ((i_gemm_def->is_Anvfp4Bnvfp4_gemm > 0) || (i_gemm_def->is_Afmxfp4Bfmxfp4_gemm > 0)) {
                /* NVFP4 block scales are stored as unsigned E4M3 (FMXFP4: unsigned E5M3);
                   decode them directly to FP32 and accumulate the scaling in FP32. */
                scale_uchar_a = i_gemm_def->scf_u8[l_r * lda * (k/l_k_block) + l_s * lda + l_i];
                scale_uchar_b = i_gemm_def->scf_b_u8[l_r * ldb * (k/l_k_block) + l_s * ldb + l_j];
                if (i_gemm_def->is_Afmxfp4Bfmxfp4_gemm > 0) {
                  scale_a = libxsmm_convert_ue5m3_to_f32( (libxsmm_ue5m3)scale_uchar_a );
                  scale_b = libxsmm_convert_ue5m3_to_f32( (libxsmm_ue5m3)scale_uchar_b );
                } else {
                  scale_a = libxsmm_convert_hf8_to_f32( (libxsmm_hfloat8)scale_uchar_a );
                  scale_b = libxsmm_convert_hf8_to_f32( (libxsmm_hfloat8)scale_uchar_b );
                }
              } else {
                scale_uchar_a = i_gemm_def->scf_u8[l_r * lda * (k/l_k_block) + l_s * lda + l_i];
                scale_uchar_b = i_gemm_def->scf_b_u8[l_r * ldb * (k/l_k_block) + l_s * ldb + l_j];
                scale_u32 = (unsigned int) scale_uchar_a;
                scale_u32 = scale_u32 << 23;
                scale_a = *scalef_ptr;

                scale_u32 = (unsigned int) scale_uchar_b;
                scale_u32 = scale_u32 << 23;
                scale_b = *scalef_ptr;
              }
              f32_accum += ((float)tmp_val) * scale_a * scale_b;
            }
          }
        }
        if (i_gemm_def->c_type == LIBXSMM_DATATYPE_F32) {
          i_c_f[(l_j * ldc) + l_i] += f32_accum;
        }
      }
    }
  } else if ((i_gemm_def->is_Amxint4Bmxint4_gemm > 0) || (i_gemm_def->is_Afmxint4Bfmxint4_gemm > 0)) {
    /* block-scaled int4: A and B stay packed two-per-byte in VNNI8 layout; MXINT4 uses E8M0
       block scales over 32 elements, FMXINT4 unsigned E5M3 ones over 16. The implicit bias is
       unity for all four sign combinations. */
    const unsigned char* int4_a = (const unsigned char*)a;
    const unsigned char* int4_b = (const unsigned char*)b;
    float*  i_c_f = (float*)c;
    const int l_a_unsigned = (i_gemm_def->a_type == LIBXSMM_DATATYPE_MXUINT4X2 || i_gemm_def->a_type == LIBXSMM_DATATYPE_FMXUINT4X2) ? 1 : 0;
    const int l_b_unsigned = (i_gemm_def->b_type == LIBXSMM_DATATYPE_MXUINT4X2 || i_gemm_def->b_type == LIBXSMM_DATATYPE_FMXUINT4X2) ? 1 : 0;
    const int l_k_block = (i_gemm_def->is_Afmxint4Bfmxint4_gemm > 0) ? 16 : 32;
    const unsigned int k_scale_freq = 8;

    for (l_j = 0; l_j < n; l_j++) {
      for (l_i = 0; l_i < m; l_i++) {
        float f32_accum = 0.0f;
        if ( i_gemm_def->beta == 0 ) {
          if (i_gemm_def->c_type == LIBXSMM_DATATYPE_F32) {
            i_c_f[(l_j * ldc) + l_i] = 0.0f;
          }
        }
        for (l_r = 0; l_r < i_gemm_def->br_count; l_r++) {
          for (l_s = 0; l_s < (k / l_k_block); l_s++) {
            unsigned int l_k3;
            float scale_a, scale_b;
            unsigned int scale_u32; float *scalef_ptr = (float*)&scale_u32;
            unsigned char sa = i_gemm_def->scf_u8[l_r * lda * (k/l_k_block) + l_s * lda + l_i];
            unsigned char sb = i_gemm_def->scf_b_u8[l_r * ldb * (k/l_k_block) + l_s * ldb + l_j];
            if (i_gemm_def->is_Afmxint4Bfmxint4_gemm > 0) {
              scale_a = libxsmm_convert_ue5m3_to_f32( (libxsmm_ue5m3)sa );
              scale_b = libxsmm_convert_ue5m3_to_f32( (libxsmm_ue5m3)sb );
            } else {
              scale_u32 = ((unsigned int)sa) << 23; scale_a = *scalef_ptr;
              scale_u32 = ((unsigned int)sb) << 23; scale_b = *scalef_ptr;
            }
            for (l_k3 = 0; l_k3 < (unsigned int)l_k_block/k_scale_freq; l_k3++) {
              int i32_val = 0;
              for (l_k2 = 0; l_k2 < (int)k_scale_freq; l_k2++) {
                int kpos = l_s*l_k_block + (int)(k_scale_freq*l_k3) + l_k2;
                int kk = kpos % 8;
                int kblk = kpos / 8;
                int byte_idx = kk / 2;
                unsigned char byte_a = int4_a[(l_r * lda * (k/2)) + (kblk*lda*4) + l_i*4 + byte_idx];
                unsigned char byte_b = int4_b[(l_r * ldb * (k/2)) + (kblk*ldb*4) + l_j*4 + byte_idx];
                unsigned char a4 = ((kk % 2) == 0) ? (byte_a & 0x0f) : ((byte_a >> 4) & 0x0f);
                unsigned char b4 = ((kk % 2) == 0) ? (byte_b & 0x0f) : ((byte_b >> 4) & 0x0f);
                int ia = (l_a_unsigned != 0) ? (int)a4 : (((a4 & 0x8) != 0) ? ((int)a4 - 16) : (int)a4);
                int ib = (l_b_unsigned != 0) ? (int)b4 : (((b4 & 0x8) != 0) ? ((int)b4 - 16) : (int)b4);
                i32_val += ia * ib;
              }
              f32_accum += (float)i32_val * scale_a * scale_b;
            }
          }
        }
        if (i_gemm_def->c_type == LIBXSMM_DATATYPE_F32) {
          i_c_f[(l_j * ldc) + l_i] += f32_accum;
        }
      }
    }
  } else if (i_gemm_def->is_Amxint8Bmxint8_gemm > 0) {
    /* MXINT8/MXUINT8: int8 elements with an E8M0 block scale each; A and B are independently
       signed or unsigned. Every element carries an implicit exponent bias of -6, so a product
       of two terms accumulates -12 independent of rank: the integer sum of products is scaled
       by 2^(-12 + scf_a + scf_b - 254). */
    const unsigned char* i8_a = (const unsigned char*)a;
    const unsigned char* i8_b = (const unsigned char*)b;
    const int l_a_unsigned = (i_gemm_def->a_type == LIBXSMM_DATATYPE_MXUINT8) ? 1 : 0;
    const int l_b_unsigned = (i_gemm_def->b_type == LIBXSMM_DATATYPE_MXUINT8) ? 1 : 0;
    float*  i_c_f = (float*)c;
    int l_k_block = 4;

    for (l_j = 0; l_j < n; l_j++) {
      for (l_i = 0; l_i < m; l_i++) {
        float f32_accum = 0.0;
        if ( i_gemm_def->beta == 0 ) {
          if (i_gemm_def->c_type == LIBXSMM_DATATYPE_F32) {
            i_c_f[(l_j * ldc) + l_i] = 0.0f;
          }
        }
        for (l_r = 0; l_r < i_gemm_def->br_count; l_r++) {
          for (l_s = 0; l_s < (k / l_k_block); l_s++) {
            int int_accum = 0;
            float scale_mxint8_a = 0.0;
            float scale_mxint8_b = 0.0;
            unsigned int scale_mxint8_u32 = 0;
            float *scalef_ptr = (float*)&scale_mxint8_u32;

            for (l_k2 = l_k_block - 1; l_k2 >= 0; l_k2--) {
              unsigned char tmp_a_u = i8_a[(l_r * lda * k) + (l_s * (lda*l_k_block)) + (l_i*l_k_block) + l_k2];
              unsigned char tmp_b_u = i8_b[(l_r * ldb * k) + (l_j * l_k_block) + (l_s * (ldb*l_k_block)) + l_k2];
              int tmp_a_i = (l_a_unsigned != 0) ? (int)tmp_a_u : (int)(signed char)tmp_a_u;
              int tmp_b_i = (l_b_unsigned != 0) ? (int)tmp_b_u : (int)(signed char)tmp_b_u;
              int_accum += tmp_a_i * tmp_b_i;
            }

            scale_mxint8_u32 = ((unsigned int)i_gemm_def->scf_u8[l_r * lda * (k/(l_k_block*8)) + l_s/8 * lda + l_i]) << 23;
            scale_mxint8_a = *scalef_ptr;
            scale_mxint8_u32 = ((unsigned int)i_gemm_def->scf_b_u8[l_r * ldb * (k/(l_k_block*8)) + l_s/8 * ldb + l_j]) << 23;
            scale_mxint8_b = *scalef_ptr;

            /* 1/4096 = 2^-12 is the combined implicit per-element exponent bias */
            f32_accum += ((float)int_accum) * scale_mxint8_a * scale_mxint8_b * (1.0f / 4096.0f);
          }
        }
        if (i_gemm_def->c_type == LIBXSMM_DATATYPE_F32) {
          i_c_f[(l_j * ldc) + l_i] += f32_accum;
        }
      }
    }
  } else if (i_gemm_def->is_Amxbf8Bmxbf8_gemm > 0) {
    const libxsmm_bfloat8* bf8_a = (const libxsmm_bfloat8*)a;
    const libxsmm_bfloat8* bf8_b = (const libxsmm_bfloat8*)b;
    float*  i_c_f = (float*)c;
    int l_k_block = 4;
    /* for mixed MXFP8 the B operand may be HF8 (e4m3) while A is BF8 (e5m2) */
    int l_b_is_hf8 = (i_gemm_def->b_type == LIBXSMM_DATATYPE_HF8) ? 1 : 0;

    for (l_j = 0; l_j < n; l_j++) {
      for (l_i = 0; l_i < m; l_i++) {
        float f32_accum = 0.0;
        if ( i_gemm_def->beta == 0 ) {
          if (i_gemm_def->c_type == LIBXSMM_DATATYPE_F32) {
            i_c_f[(l_j * ldc) + l_i] = 0.0f;
          }
        }
        for (l_r = 0; l_r < i_gemm_def->br_count; l_r++) {
          for (l_s = 0; l_s < (k / l_k_block); l_s++) {
            float tmp_val = 0.0f;
            float scale_mxfp8_a = 0.0;
            float scale_mxfp8_b = 0.0;
            unsigned char scale_mxfp8_uchar_a = 0;
            unsigned char scale_mxfp8_uchar_b = 0;
            unsigned int scale_mxfp8_u32 = 0;
            float *scalef_ptr = (float*)&scale_mxfp8_u32;

            for (l_k2 = l_k_block - 1; l_k2 >= 0; l_k2--) {
              libxsmm_bfloat8 l_bf8_a = bf8_a[(l_r * lda * k) + (l_s * (lda*l_k_block)) + (l_i*l_k_block) + l_k2];
              libxsmm_bfloat8 l_bf8_b = bf8_b[(l_r * ldb * k) + (l_j * l_k_block) + (l_s * (ldb*l_k_block)) + l_k2];
              union libxsmm_bfloat8_f16 tmp_a_hf;
              float tmp_a_f;
              float tmp_b_f;
              tmp_a_hf.i[0] = 0;
              tmp_a_hf.i[1] = l_bf8_a;
              tmp_a_f = libxsmm_convert_f16_to_f32( tmp_a_hf.hf );
              tmp_b_f = sample_convert_fp8_to_f32_by_type( (unsigned char)l_bf8_b, l_b_is_hf8 != 0 ? LIBXSMM_DATATYPE_HF8 : LIBXSMM_DATATYPE_BF8 );
              tmp_val += tmp_a_f * tmp_b_f;
            }

            scale_mxfp8_uchar_a = i_gemm_def->scf_u8[l_r * lda * (k/(l_k_block*8)) + l_s/8 * lda + l_i];
            scale_mxfp8_uchar_b = i_gemm_def->scf_b_u8[l_r * ldb * (k/(l_k_block*8)) + l_s/8 * ldb + l_j];

            scale_mxfp8_u32 = (unsigned int) scale_mxfp8_uchar_a;
            scale_mxfp8_u32 = scale_mxfp8_u32 << 23;
            scale_mxfp8_a = *scalef_ptr;

            scale_mxfp8_u32 = (unsigned int) scale_mxfp8_uchar_b;
            scale_mxfp8_u32 = scale_mxfp8_u32 << 23;
            scale_mxfp8_b = *scalef_ptr;

            f32_accum += ((float)tmp_val) * scale_mxfp8_a * scale_mxfp8_b;
          }
        }
        if (i_gemm_def->c_type == LIBXSMM_DATATYPE_F32) {
          i_c_f[(l_j * ldc) + l_i] += f32_accum;
        }
      }
    }
  } else if (i_gemm_def->is_Amxhf8Bmxhf8_gemm > 0) {
    const libxsmm_hfloat8* hf8_a = (const libxsmm_hfloat8*)a;
    const libxsmm_hfloat8* hf8_b = (const libxsmm_hfloat8*)b;
    float*  i_c_f = (float*)c;
    int l_k_block = 4;
    /* for mixed MXFP8 the B operand may be BF8 (e5m2) while A is HF8 (e4m3) */
    int l_b_is_bf8 = (i_gemm_def->b_type == LIBXSMM_DATATYPE_BF8) ? 1 : 0;

    for (l_j = 0; l_j < n; l_j++) {
      for (l_i = 0; l_i < m; l_i++) {
        float f32_accum = 0.0;
        if ( i_gemm_def->beta == 0 ) {
          if (i_gemm_def->c_type == LIBXSMM_DATATYPE_F32) {
            i_c_f[(l_j * ldc) + l_i] = 0.0f;
          }
        }
        for (l_r = 0; l_r < i_gemm_def->br_count; l_r++) {
          for (l_s = 0; l_s < (k / l_k_block); l_s++) {
            float tmp_val = 0.0f;
            float scale_mxfp8_a = 0.0;
            float scale_mxfp8_b = 0.0;
            unsigned char scale_mxfp8_uchar_a = 0;
            unsigned char scale_mxfp8_uchar_b = 0;
            unsigned int scale_mxfp8_u32 = 0;
            float *scalef_ptr = (float*)&scale_mxfp8_u32;

            for (l_k2 = l_k_block - 1; l_k2 >= 0; l_k2--) {
              float tmp_a_f;
              float tmp_b_f;

              libxsmm_convert_hf8_f32(&hf8_a[(l_r * lda * k) + (l_s * (lda*l_k_block)) + (l_i*l_k_block) + l_k2], &tmp_a_f, 1);
              tmp_b_f = sample_convert_fp8_to_f32_by_type( hf8_b[(l_r * ldb * k) + (l_j * l_k_block) + (l_s * (ldb*l_k_block)) + l_k2], l_b_is_bf8 != 0 ? LIBXSMM_DATATYPE_BF8 : LIBXSMM_DATATYPE_HF8 );

              tmp_val += tmp_a_f * tmp_b_f;
            }

            scale_mxfp8_uchar_a = i_gemm_def->scf_u8[l_r * lda * (k/(l_k_block*8)) + l_s/8 * lda + l_i];
            scale_mxfp8_uchar_b = i_gemm_def->scf_b_u8[l_r * ldb * (k/(l_k_block*8)) + l_s/8 * ldb + l_j];

            scale_mxfp8_u32 = (unsigned int) scale_mxfp8_uchar_a;
            scale_mxfp8_u32 = scale_mxfp8_u32 << 23;
            scale_mxfp8_a = *scalef_ptr;

            scale_mxfp8_u32 = (unsigned int) scale_mxfp8_uchar_b;
            scale_mxfp8_u32 = scale_mxfp8_u32 << 23;
            scale_mxfp8_b = *scalef_ptr;

            f32_accum += ((float)tmp_val) * scale_mxfp8_a * scale_mxfp8_b;
          }
        }
        if (i_gemm_def->c_type == LIBXSMM_DATATYPE_F32) {
          i_c_f[(l_j * ldc) + l_i] += f32_accum;
        }
      }
    }
  } else if (i_gemm_def->is_Amxhf6Bmxhf6_gemm > 0 || i_gemm_def->is_Amxbf6Bmxbf6_gemm > 0) {
    const libxsmm_hfloat8* hf8_a = (const libxsmm_hfloat8*)a;
    const libxsmm_hfloat8* hf8_b = (const libxsmm_hfloat8*)b;
    float*  i_c_f = (float*)c;
    int l_k_block = 4;

    for (l_j = 0; l_j < n; l_j++) {
      for (l_i = 0; l_i < m; l_i++) {
        float f32_accum = 0.0;
        if ( i_gemm_def->beta == 0 ) {
          if (i_gemm_def->c_type == LIBXSMM_DATATYPE_F32) {
            i_c_f[(l_j * ldc) + l_i] = 0.0f;
          }
        }
        for (l_r = 0; l_r < i_gemm_def->br_count; l_r++) {
          for (l_s = 0; l_s < (k / l_k_block); l_s++) {
            float tmp_val = 0.0f;
            float scale_mxfp6_a = 0.0;
            float scale_mxfp6_b = 0.0;
            unsigned char scale_mxfp6_uchar_a = 0;
            unsigned char scale_mxfp6_uchar_b = 0;
            unsigned int scale_mxfp6_u32 = 0;
            float *scalef_ptr = (float*)&scale_mxfp6_u32;

            for (l_k2 = l_k_block - 1; l_k2 >= 0; l_k2--) {
              float tmp_a_f;
              float tmp_b_f;

              libxsmm_convert_hf8_f32(&hf8_a[(l_r * lda * k) + (l_s * (lda*l_k_block)) + (l_i*l_k_block) + l_k2], &tmp_a_f, 1);
              libxsmm_convert_hf8_f32(&hf8_b[(l_r * ldb * k) + (l_j * l_k_block) + (l_s * (ldb*l_k_block)) + l_k2], &tmp_b_f, 1);

              tmp_val += tmp_a_f * tmp_b_f;
            }

            scale_mxfp6_uchar_a = i_gemm_def->scf_u8[l_r * lda * (k/(l_k_block*8)) + l_s/8 * lda + l_i];
            scale_mxfp6_uchar_b = i_gemm_def->scf_b_u8[l_r * ldb * (k/(l_k_block*8)) + l_s/8 * ldb + l_j];

            scale_mxfp6_u32 = (unsigned int) scale_mxfp6_uchar_a;
            scale_mxfp6_u32 = scale_mxfp6_u32 << 23;
            scale_mxfp6_a = *scalef_ptr;

            scale_mxfp6_u32 = (unsigned int) scale_mxfp6_uchar_b;
            scale_mxfp6_u32 = scale_mxfp6_u32 << 23;
            scale_mxfp6_b = *scalef_ptr;

            f32_accum += ((float)tmp_val) * scale_mxfp6_a * scale_mxfp6_b;
          }
        }
        if (i_gemm_def->c_type == LIBXSMM_DATATYPE_F32) {
          i_c_f[(l_j * ldc) + l_i] += f32_accum;
        }
      }
    }
  } else if ( (i_gemm_def->a_type    == LIBXSMM_DATATYPE_I8)  &&
              (i_gemm_def->b_type    == LIBXSMM_DATATYPE_I8)  &&
              (i_gemm_def->c_type    == LIBXSMM_DATATYPE_I32) &&
              (i_gemm_def->comp_type == LIBXSMM_DATATYPE_I32) &&
              (i_gemm_def->unsigned_a == 1) && (i_gemm_def->unsigned_b == 1) ) {
    const unsigned char* c_a = (const unsigned char*)a;
    const unsigned char* c_b = (const unsigned char*)b;
    int*           i_c = (int*)c;
    int l_k_block = (i_gemm_def->vnni_a != 0) ? libxsmm_cpuid_dot_pack_factor(i_gemm_def->a_type) : 1;
    if (i_gemm_def->is_Ai1Bi8_gemm > 0 || i_gemm_def->is_Ai2Bi8_gemm > 0) {
      l_k_block = 4;
    }

    for (l_j = 0; l_j < n; l_j++) {
      for (l_i = 0; l_i < m; l_i++) {
        if ( i_gemm_def->beta == 0 ) {
          i_c[(l_j * ldc) + l_i] = 0;
        }
        for (l_r = 0; l_r < i_gemm_def->br_count; l_r++) {
          for (l_s = 0; l_s < (k / l_k_block); l_s++) {
            for (l_k2 = 0; l_k2 < l_k_block; l_k2++) {
              const libxsmm_blasint l_b_off = ((i_gemm_def->trans_b > 0) && (i_gemm_def->vnni_b > 0)) ? ((l_r * ldb * k) + (l_j * l_k_block) + (l_s * (ldb*l_k_block)) + l_k2)
                : (((i_gemm_def->trans_b > 0) && (i_gemm_def->vnni_b == 0)) ? ((l_r * ldb * k) + (((l_s*l_k_block) + l_k2) * ldb) + l_j) : ((l_r * ldb * n) + (l_j * ldb) + (l_s*l_k_block) + l_k2));
              i_c[(l_j * ldc) + l_i] += c_a[(l_r * lda * k) + (l_s * (lda*l_k_block)) + (l_i*l_k_block) + l_k2] *
                                        c_b[l_b_off];
            }
          }
        }
      }
    }
  } else if ( (i_gemm_def->a_type    == LIBXSMM_DATATYPE_I8)  &&
              (i_gemm_def->b_type    == LIBXSMM_DATATYPE_I8)  &&
              (i_gemm_def->c_type    == LIBXSMM_DATATYPE_I32) &&
              (i_gemm_def->comp_type == LIBXSMM_DATATYPE_I32) &&
              (i_gemm_def->unsigned_a == 0) && (i_gemm_def->unsigned_b == 0) ) {
    const signed char* c_a = (const signed char*)a;
    const signed char* c_b = (const signed char*)b;
    int*           i_c = (int*)c;
    int l_k_block = (i_gemm_def->vnni_a != 0) ? libxsmm_cpuid_dot_pack_factor(i_gemm_def->a_type) : 1;
    if (i_gemm_def->is_Ai1Bi8_gemm > 0 || i_gemm_def->is_Ai2Bi8_gemm > 0) {
      l_k_block = 4;
    }

    for (l_j = 0; l_j < n; l_j++) {
      for (l_i = 0; l_i < m; l_i++) {
        if ( i_gemm_def->beta == 0 ) {
          i_c[(l_j * ldc) + l_i] = 0;
        }
        for (l_r = 0; l_r < i_gemm_def->br_count; l_r++) {
          for (l_s = 0; l_s < (k / l_k_block); l_s++) {
            for (l_k2 = 0; l_k2 < l_k_block; l_k2++) {
              const libxsmm_blasint l_b_off = ((i_gemm_def->trans_b > 0) && (i_gemm_def->vnni_b > 0)) ? ((l_r * ldb * k) + (l_j * l_k_block) + (l_s * (ldb*l_k_block)) + l_k2)
                : (((i_gemm_def->trans_b > 0) && (i_gemm_def->vnni_b == 0)) ? ((l_r * ldb * k) + (((l_s*l_k_block) + l_k2) * ldb) + l_j) : ((l_r * ldb * n) + (l_j * ldb) + (l_s*l_k_block) + l_k2));
              i_c[(l_j * ldc) + l_i] += c_a[(l_r * lda * k) + (l_s * (lda*l_k_block)) + (l_i*l_k_block) + l_k2] *
                                        c_b[l_b_off];
            }
          }
        }
      }
    }
  } else if ( (i_gemm_def->a_type    == LIBXSMM_DATATYPE_I8)  &&
              (i_gemm_def->b_type    == LIBXSMM_DATATYPE_I8)  &&
              (i_gemm_def->c_type    == LIBXSMM_DATATYPE_I32) &&
              (i_gemm_def->comp_type == LIBXSMM_DATATYPE_I32) &&
              (i_gemm_def->unsigned_a == 1) && (i_gemm_def->unsigned_b == 0) ) {
    const unsigned char* c_a = (const unsigned char*)a;
    const signed char*   c_b = (const signed char*)b;
    int*                 i_c = (int*)c;
    int l_k_block = (i_gemm_def->vnni_a != 0) ? libxsmm_cpuid_dot_pack_factor(i_gemm_def->a_type) : 1;
    if (i_gemm_def->is_Ai1Bi8_gemm > 0 || i_gemm_def->is_Ai2Bi8_gemm > 0) {
      l_k_block = 4;
    }

    for (l_j = 0; l_j < n; l_j++) {
      for (l_i = 0; l_i < m; l_i++) {
        if ( i_gemm_def->beta == 0 ) {
          i_c[(l_j * ldc) + l_i] = 0;
        }
        for (l_r = 0; l_r < i_gemm_def->br_count; l_r++) {
          for (l_s = 0; l_s < (k / l_k_block); l_s++) {
            for (l_k2 = 0; l_k2 < l_k_block; l_k2++) {
              const libxsmm_blasint l_b_off = ((i_gemm_def->trans_b > 0) && (i_gemm_def->vnni_b > 0)) ? ((l_r * ldb * k) + (l_j * l_k_block) + (l_s * (ldb*l_k_block)) + l_k2)
                : (((i_gemm_def->trans_b > 0) && (i_gemm_def->vnni_b == 0)) ? ((l_r * ldb * k) + (((l_s*l_k_block) + l_k2) * ldb) + l_j) : ((l_r * ldb * n) + (l_j * ldb) + (l_s*l_k_block) + l_k2));
              i_c[(l_j * ldc) + l_i] += c_a[(l_r * lda * k) + (l_s * (lda*l_k_block)) + (l_i*l_k_block) + l_k2] *
                                        c_b[l_b_off];
            }
          }
        }
      }
    }
  } else if ( (i_gemm_def->a_type    == LIBXSMM_DATATYPE_I8)  &&
              (i_gemm_def->b_type    == LIBXSMM_DATATYPE_I8)  &&
              (i_gemm_def->c_type    == LIBXSMM_DATATYPE_I32) &&
              (i_gemm_def->comp_type == LIBXSMM_DATATYPE_I32) &&
              (i_gemm_def->unsigned_a == 0) && (i_gemm_def->unsigned_b == 1) ) {
    const signed char*   c_a = (const signed char*)a;
    const unsigned char* c_b = (const unsigned char*)b;
    int*                 i_c = (int*)c;
    int l_k_block = (i_gemm_def->vnni_a != 0) ? libxsmm_cpuid_dot_pack_factor(i_gemm_def->a_type) : 1;
    if ( (i_gemm_def->is_Ai4Bi8_gemm > 0) || (i_gemm_def->is_Ai1Bi8_gemm > 0) || (i_gemm_def->is_Ai2Bi8_gemm > 0) ) {
      l_k_block = 4;
    }

    for (l_j = 0; l_j < n; l_j++) {
      for (l_i = 0; l_i < m; l_i++) {
        if ( i_gemm_def->beta == 0 ) {
          i_c[(l_j * ldc) + l_i] = 0;
        }
        for (l_r = 0; l_r < i_gemm_def->br_count; l_r++) {
          for (l_s = 0; l_s < (k / l_k_block); l_s++) {
            for (l_k2 = 0; l_k2 < l_k_block; l_k2++) {
              const libxsmm_blasint l_b_off = ((i_gemm_def->trans_b > 0) && (i_gemm_def->vnni_b > 0)) ? ((l_r * ldb * k) + (l_j * l_k_block) + (l_s * (ldb*l_k_block)) + l_k2)
                : (((i_gemm_def->trans_b > 0) && (i_gemm_def->vnni_b == 0)) ? ((l_r * ldb * k) + (((l_s*l_k_block) + l_k2) * ldb) + l_j) : ((l_r * ldb * n) + (l_j * ldb) + (l_s*l_k_block) + l_k2));
              i_c[(l_j * ldc) + l_i] += c_a[(l_r * lda * k) + (l_s * (lda*l_k_block)) + (l_i*l_k_block) + l_k2] *
                                        c_b[l_b_off];
            }
          }
        }
      }
    }
  } else if ( (i_gemm_def->a_type    == LIBXSMM_DATATYPE_I8)  &&
              (i_gemm_def->b_type    == LIBXSMM_DATATYPE_I8)  &&
              (i_gemm_def->c_type    == LIBXSMM_DATATYPE_F32) &&
              (i_gemm_def->comp_type == LIBXSMM_DATATYPE_I32) &&
              (i_gemm_def->unsigned_a == 1) && (i_gemm_def->unsigned_b == 1) ) {
    const unsigned char* c_a = (const unsigned char*)a;
    const unsigned char* c_b = (const unsigned char*)b;
    float*         c_c = (float*)c;
    int l_k_block = libxsmm_cpuid_dot_pack_factor(i_gemm_def->a_type);

    for (l_j = 0; l_j < n; l_j++) {
      for (l_i = 0; l_i < m; l_i++) {
        int tmp = 0;
        float ftmp;
        for (l_r = 0; l_r < i_gemm_def->br_count; l_r++) {
          for (l_s = 0; l_s < (k / l_k_block); l_s++) {
            for (l_k2 = 0; l_k2 < l_k_block; l_k2++) {
              const libxsmm_blasint l_b_off = ((i_gemm_def->trans_b > 0) && (i_gemm_def->vnni_b > 0)) ? ((l_r * ldb * k) + (l_j * l_k_block) + (l_s * (ldb*l_k_block)) + l_k2)
                : (((i_gemm_def->trans_b > 0) && (i_gemm_def->vnni_b == 0)) ? ((l_r * ldb * k) + (((l_s*l_k_block) + l_k2) * ldb) + l_j) : ((l_r * ldb * n) + (l_j * ldb) + (l_s*l_k_block) + l_k2));
              tmp += c_a[(l_r * lda * k) + (l_s * (lda*l_k_block)) + (l_i*l_k_block) + l_k2] *
                     c_b[l_b_off];
            }
          }
        }
        ftmp = (float)tmp;
        ftmp *= i_gemm_def->scf;
        if ( i_gemm_def->beta == 1 ) {
          ftmp += c_c[(l_j * ldc) + l_i];
        }

        c_c[(l_j * ldc) + l_i] = ftmp;
      }
    }
  } else if ( (i_gemm_def->a_type    == LIBXSMM_DATATYPE_I8)  &&
              (i_gemm_def->b_type    == LIBXSMM_DATATYPE_I8)  &&
              (i_gemm_def->c_type    == LIBXSMM_DATATYPE_F32) &&
              (i_gemm_def->comp_type == LIBXSMM_DATATYPE_I32) &&
              (i_gemm_def->unsigned_a == 0) && (i_gemm_def->unsigned_b == 0) ) {
    const signed char*   c_a = (const signed char*)a;
    const signed char*   c_b = (const signed char*)b;
    float*         c_c = (float*)c;
    int l_k_block = libxsmm_cpuid_dot_pack_factor(i_gemm_def->a_type);

    for (l_j = 0; l_j < n; l_j++) {
      for (l_i = 0; l_i < m; l_i++) {
        int tmp = 0;
        float ftmp;
        for (l_r = 0; l_r < i_gemm_def->br_count; l_r++) {
          for (l_s = 0; l_s < (k / l_k_block); l_s++) {
            for (l_k2 = 0; l_k2 < l_k_block; l_k2++) {
              const libxsmm_blasint l_b_off = ((i_gemm_def->trans_b > 0) && (i_gemm_def->vnni_b > 0)) ? ((l_r * ldb * k) + (l_j * l_k_block) + (l_s * (ldb*l_k_block)) + l_k2)
                : (((i_gemm_def->trans_b > 0) && (i_gemm_def->vnni_b == 0)) ? ((l_r * ldb * k) + (((l_s*l_k_block) + l_k2) * ldb) + l_j) : ((l_r * ldb * n) + (l_j * ldb) + (l_s*l_k_block) + l_k2));
              tmp += c_a[(l_r * lda * k) + (l_s * (lda*l_k_block)) + (l_i*l_k_block) + l_k2] *
                     c_b[l_b_off];
            }
          }
        }
        ftmp = (float)tmp;
        ftmp *= i_gemm_def->scf;
        if ( i_gemm_def->beta == 1 ) {
          ftmp += c_c[(l_j * ldc) + l_i];
        }

        c_c[(l_j * ldc) + l_i] = ftmp;
      }
    }
  } else if ( (i_gemm_def->a_type    == LIBXSMM_DATATYPE_I8)  &&
              (i_gemm_def->b_type    == LIBXSMM_DATATYPE_I8)  &&
              (i_gemm_def->c_type    == LIBXSMM_DATATYPE_F32) &&
              (i_gemm_def->comp_type == LIBXSMM_DATATYPE_I32) &&
              (i_gemm_def->unsigned_a == 1) && (i_gemm_def->unsigned_b == 0) ) {
    const unsigned char* c_a = (const unsigned char*)a;
    const signed char*   c_b = (const signed char*)b;
    float*               c_c = (float*)c;
    int l_k_block = libxsmm_cpuid_dot_pack_factor(i_gemm_def->a_type);

    for (l_j = 0; l_j < n; l_j++) {
      for (l_i = 0; l_i < m; l_i++) {
        int tmp = 0;
        float ftmp;
        for (l_r = 0; l_r < i_gemm_def->br_count; l_r++) {
          for (l_s = 0; l_s < (k / l_k_block); l_s++) {
            for (l_k2 = 0; l_k2 < l_k_block; l_k2++) {
              const libxsmm_blasint l_b_off = ((i_gemm_def->trans_b > 0) && (i_gemm_def->vnni_b > 0)) ? ((l_r * ldb * k) + (l_j * l_k_block) + (l_s * (ldb*l_k_block)) + l_k2)
                : (((i_gemm_def->trans_b > 0) && (i_gemm_def->vnni_b == 0)) ? ((l_r * ldb * k) + (((l_s*l_k_block) + l_k2) * ldb) + l_j) : ((l_r * ldb * n) + (l_j * ldb) + (l_s*l_k_block) + l_k2));
              tmp += c_a[(l_r * lda * k) + (l_s * (lda*l_k_block)) + (l_i*l_k_block) + l_k2] *
                     c_b[l_b_off];
            }
          }
        }
        ftmp = (float)tmp;
        ftmp *= i_gemm_def->scf;
        if ( i_gemm_def->beta == 1 ) {
          ftmp += c_c[(l_j * ldc) + l_i];
        }

        c_c[(l_j * ldc) + l_i] = ftmp;
      }
    }
  } else if ( (i_gemm_def->a_type    == LIBXSMM_DATATYPE_I8)  &&
              (i_gemm_def->b_type    == LIBXSMM_DATATYPE_I8)  &&
              (i_gemm_def->c_type    == LIBXSMM_DATATYPE_F32) &&
              (i_gemm_def->comp_type == LIBXSMM_DATATYPE_I32) &&
              (i_gemm_def->unsigned_a == 0) && (i_gemm_def->unsigned_b == 1) ) {
    const signed char*   c_a = (const signed char*)a;
    const unsigned char* c_b = (const unsigned char*)b;
    float*         c_c = (float*)c;
    int l_k_block = libxsmm_cpuid_dot_pack_factor(i_gemm_def->a_type);

    for (l_j = 0; l_j < n; l_j++) {
      for (l_i = 0; l_i < m; l_i++) {
        int tmp = 0;
        float ftmp;
        for (l_r = 0; l_r < i_gemm_def->br_count; l_r++) {
          for (l_s = 0; l_s < (k / l_k_block); l_s++) {
            for (l_k2 = 0; l_k2 < l_k_block; l_k2++) {
              const libxsmm_blasint l_b_off = ((i_gemm_def->trans_b > 0) && (i_gemm_def->vnni_b > 0)) ? ((l_r * ldb * k) + (l_j * l_k_block) + (l_s * (ldb*l_k_block)) + l_k2)
                : (((i_gemm_def->trans_b > 0) && (i_gemm_def->vnni_b == 0)) ? ((l_r * ldb * k) + (((l_s*l_k_block) + l_k2) * ldb) + l_j) : ((l_r * ldb * n) + (l_j * ldb) + (l_s*l_k_block) + l_k2));
              tmp += c_a[(l_r * lda * k) + (l_s * (lda*l_k_block)) + (l_i*l_k_block) + l_k2] *
                     c_b[l_b_off];
            }
          }
        }
        ftmp = (float)tmp;
        ftmp *= i_gemm_def->scf;
        if ( i_gemm_def->beta == 1 ) {
          ftmp += c_c[(l_j * ldc) + l_i];
        }

        c_c[(l_j * ldc) + l_i] = ftmp;
      }
    }
  } else if ( (i_gemm_def->a_type    == LIBXSMM_DATATYPE_I8)  &&
              (i_gemm_def->b_type    == LIBXSMM_DATATYPE_BF16) &&
              (i_gemm_def->c_type    == LIBXSMM_DATATYPE_BF16 || i_gemm_def->c_type    == LIBXSMM_DATATYPE_F32) ) {
    const signed char*         c_a = (const signed char*)a;
    const libxsmm_bfloat16* bf16_b = (const libxsmm_bfloat16*)b;
    libxsmm_bfloat16*       bf16_c = (libxsmm_bfloat16*)c;
    float*                   f32_c = (float*)c;
    int l_k_block = 1;
    libxsmm_bfloat16 tmp_bf16;
    float up_c;

    for (l_j = 0; l_j < n; l_j++) {
      for (l_i = 0; l_i < m; l_i++) {
        float ftmp = 0.0;
        for (l_r = 0; l_r < i_gemm_def->br_count; l_r++) {
          for (l_s = 0; l_s < (k / l_k_block); l_s++) {
            for (l_k2 = 0; l_k2 < l_k_block; l_k2++) {
              float a_use, b_use;
              signed char char_a = c_a[(l_r * lda * k) + (l_s * (lda*l_k_block)) + (l_i*l_k_block) + l_k2];
              int int_a = (int) char_a;
              a_use = (float) int_a;
              a_use = a_use * i_gemm_def->scf_f32[l_i];
              libxsmm_rne_convert_fp32_bf16(&a_use, &tmp_bf16, 1);
              libxsmm_convert_bf16_f32( &tmp_bf16, &a_use, 1 );
              tmp_bf16 = bf16_b[(l_r * ldb * n) + (l_j * ldb) + (l_s*l_k_block) + l_k2];
              libxsmm_convert_bf16_f32( &tmp_bf16, &b_use, 1 );
              ftmp += a_use * b_use;
            }
          }
        }
        if ( i_gemm_def->c_type    == LIBXSMM_DATATYPE_BF16 ) {
          if ( i_gemm_def->beta == 1 ) {
            tmp_bf16 = bf16_c[(l_j * ldc) + l_i];
            libxsmm_convert_bf16_f32( &tmp_bf16, &up_c, 1 );
            ftmp += up_c;
          }
          libxsmm_rne_convert_fp32_bf16(&ftmp, &tmp_bf16, 1);
          bf16_c[(l_j * ldc) + l_i] = tmp_bf16;
        } else {
          if ( i_gemm_def->beta == 1 ) {
            ftmp += f32_c[(l_j * ldc) + l_i];
          }
          f32_c[(l_j * ldc) + l_i] = ftmp;
        }
      }
    }
  } else if ( (i_gemm_def->a_type    == LIBXSMM_DATATYPE_BF8)  &&
              (i_gemm_def->b_type    == LIBXSMM_DATATYPE_F16) &&
              (i_gemm_def->c_type    == LIBXSMM_DATATYPE_F16 || i_gemm_def->c_type    == LIBXSMM_DATATYPE_F32) &&
              ((i_gemm_def->comp_type == LIBXSMM_DATATYPE_F16) || (i_gemm_def->comp_type == LIBXSMM_DATATYPE_F32) || (i_gemm_def->comp_type == LIBXSMM_DATATYPE_IMPLICIT))  ) {
    const libxsmm_bfloat8* bf8_a = (const libxsmm_bfloat8*)a;
    const libxsmm_float16* f16_b = (const libxsmm_float16*)b;
    libxsmm_float16*       f16_c = (libxsmm_float16*)c;
    float*                 f32_c = (float*)c;
    libxsmm_float16 c_tmp;
    libxsmm_float16 cur_b;
    float up_c;
    int l_k_block = 1;

    for (l_j = 0; l_j < n; l_j++) {
      for (l_i = 0; l_i < m; l_i++) {
        float ftmp = 0.0, b_use;
        for (l_r = 0; l_r < i_gemm_def->br_count; l_r++) {
          for (l_s = 0; l_s < (k / l_k_block); l_s++) {
            for (l_k2 = 0; l_k2 < l_k_block; l_k2++) {
              union libxsmm_bfloat8_f16 tmp_a_hf;
              float tmp_a_f;
              tmp_a_hf.i[0] = 0;
              tmp_a_hf.i[1] = bf8_a[(l_r * lda * k) + (l_s * (lda*l_k_block)) + (l_i*l_k_block) + l_k2];
              tmp_a_f = libxsmm_convert_f16_to_f32( tmp_a_hf.hf );
              if (i_gemm_def->trans_b == 0) {
                cur_b = f16_b[(l_r * ldb * n) + (l_j * ldb) + (l_s*l_k_block) + l_k2];
              } else {
                cur_b = f16_b[(l_r * ldb * k) + (l_s*l_k_block+l_k2) * ldb + l_j];
              }
              libxsmm_convert_f16_f32( &cur_b, &b_use, 1 );
              ftmp = gold_f16_acc_step( i_gemm_def, ftmp, tmp_a_f, b_use );
            }
          }
        }
        if ( i_gemm_def->c_type    == LIBXSMM_DATATYPE_F16 ) {
          if ( i_gemm_def->beta == 1 ) {
            c_tmp = f16_c[(l_j * ldc) + l_i];
            libxsmm_convert_f16_f32( &c_tmp, &up_c, 1 );
            ftmp += up_c;
          }
          libxsmm_rne_convert_fp32_f16(&ftmp, &c_tmp, 1);
          f16_c[(l_j * ldc) + l_i] = c_tmp;
        } else {
          if ( i_gemm_def->beta == 1 ) {
            ftmp += f32_c[(l_j * ldc) + l_i];
          }
          f32_c[(l_j * ldc) + l_i] = ftmp;
        }
      }
    }
  } else if ( (i_gemm_def->a_type    == LIBXSMM_DATATYPE_I8)  &&
              (i_gemm_def->b_type    == LIBXSMM_DATATYPE_F16) &&
              (i_gemm_def->c_type    == LIBXSMM_DATATYPE_F16) &&
              ((i_gemm_def->comp_type == LIBXSMM_DATATYPE_F16) || (i_gemm_def->comp_type == LIBXSMM_DATATYPE_F32) || (i_gemm_def->comp_type == LIBXSMM_DATATYPE_IMPLICIT))  ) {
    const signed char*       c_a = (const signed char*)a;
    const libxsmm_float16* f16_b = (const libxsmm_float16*)b;
    libxsmm_float16*       f16_c = (libxsmm_float16*)c;
    libxsmm_float16 c_tmp, cur_a, cur_b;
    float up_c;
    int l_k_block = 1;
    const int l_use_replacement_fma = (LIBXSMM_GEMM_F16_ACC_NONE != i_gemm_def->f16_acc) ? 1 : 0;

    for (l_j = 0; l_j < n; l_j++) {
      for (l_i = 0; l_i < m; l_i++) {
        float ftmp = 0.0, a_use, b_use;
        for (l_r = 0; l_r < i_gemm_def->br_count; l_r++) {
          for (l_s = 0; l_s < (k / l_k_block); l_s++) {
            for (l_k2 = 0; l_k2 < l_k_block; l_k2++) {
              signed char char_a = c_a[(l_r * lda * k) + (l_s * (lda*l_k_block)) + (l_i*l_k_block) + l_k2];
              short short_a = (short) char_a;
              int int_a = (int) char_a;
              if (l_use_replacement_fma > 0) {
                a_use = (float) short_a;
                libxsmm_rne_convert_fp32_f16(&a_use, &cur_a, 1);
                libxsmm_convert_f16_f32( &cur_a, &a_use, 1 );
              } else {
                a_use = (float) int_a;
              }
              if (i_gemm_def->fuse_zpt_sub > 0) {
                a_use = a_use - i_gemm_def->zpt_f32[l_i];
                if (l_use_replacement_fma > 0) {
                  libxsmm_rne_convert_fp32_f16(&a_use, &cur_a, 1);
                  libxsmm_convert_f16_f32( &cur_a, &a_use, 1 );
                }
              }
              a_use = a_use * i_gemm_def->scf_f32[l_i];
              if (l_use_replacement_fma > 0) {
                libxsmm_rne_convert_fp32_f16(&a_use, &c_tmp, 1);
                libxsmm_convert_f16_f32( &c_tmp, &a_use, 1 );
              }

              if (i_gemm_def->trans_b == 0) {
                cur_b = f16_b[(l_r * ldb * n) + (l_j * ldb) + (l_s*l_k_block) + l_k2];
              } else {
                cur_b = f16_b[(l_r * ldb * k) + (l_s*l_k_block+l_k2) * ldb + l_j];
              }
              libxsmm_convert_f16_f32( &cur_b, &b_use, 1 );
              ftmp = gold_f16_acc_step( i_gemm_def, ftmp, a_use, b_use );
            }
          }
        }
        if ( i_gemm_def->beta == 1 ) {
          c_tmp = f16_c[(l_j * ldc) + l_i];
          libxsmm_convert_f16_f32( &c_tmp, &up_c, 1 );
          ftmp += up_c;
        }
        libxsmm_rne_convert_fp32_f16(&ftmp, &c_tmp, 1);
        f16_c[(l_j * ldc) + l_i] = c_tmp;
      }
    }
  } else if ( (i_gemm_def->a_type    == LIBXSMM_DATATYPE_I8)  &&
              (i_gemm_def->b_type    == LIBXSMM_DATATYPE_F16) &&
              (i_gemm_def->c_type    == LIBXSMM_DATATYPE_F32) &&
              ((i_gemm_def->comp_type == LIBXSMM_DATATYPE_F16) || (i_gemm_def->comp_type == LIBXSMM_DATATYPE_F32) || (i_gemm_def->comp_type == LIBXSMM_DATATYPE_IMPLICIT))  ) {
    const signed char*       c_a = (const signed char*)a;
    const libxsmm_float16* f16_b = (const libxsmm_float16*)b;
    float*                 f32_c = (float*)c;
    float c_tmp_f32;
    libxsmm_float16 c_tmp, cur_a, cur_b;
    int l_k_block = 1;
    const int l_use_replacement_fma = (LIBXSMM_GEMM_F16_ACC_NONE != i_gemm_def->f16_acc) ? 1 : 0;

    for (l_j = 0; l_j < n; l_j++) {
      for (l_i = 0; l_i < m; l_i++) {
        float ftmp = 0.0, a_use, b_use;
        for (l_r = 0; l_r < i_gemm_def->br_count; l_r++) {
          for (l_s = 0; l_s < (k / l_k_block); l_s++) {
            for (l_k2 = 0; l_k2 < l_k_block; l_k2++) {
              signed char char_a = c_a[(l_r * lda * k) + (l_s * (lda*l_k_block)) + (l_i*l_k_block) + l_k2];
              short short_a = (short) char_a;
              int int_a = (int) char_a;
              if (l_use_replacement_fma > 0) {
                a_use = (float) short_a;
                libxsmm_rne_convert_fp32_f16(&a_use, &cur_a, 1);
                libxsmm_convert_f16_f32( &cur_a, &a_use, 1 );
              } else {
                a_use = (float) int_a;
              }
              if (i_gemm_def->fuse_zpt_sub > 0) {
                a_use = a_use - i_gemm_def->zpt_f32[l_i];
                if (l_use_replacement_fma > 0) {
                  libxsmm_rne_convert_fp32_f16(&a_use, &cur_a, 1);
                  libxsmm_convert_f16_f32( &cur_a, &a_use, 1 );
                }
              }
              a_use = a_use * i_gemm_def->scf_f32[l_i];
              if (l_use_replacement_fma > 0) {
                libxsmm_rne_convert_fp32_f16(&a_use, &c_tmp, 1);
                libxsmm_convert_f16_f32( &c_tmp, &a_use, 1 );
              }
              if (i_gemm_def->trans_b == 0) {
                cur_b = f16_b[(l_r * ldb * n) + (l_j * ldb) + (l_s*l_k_block) + l_k2];
              } else {
                cur_b = f16_b[(l_r * ldb * k) + (l_s*l_k_block+l_k2) * ldb + l_j];
              }
              libxsmm_convert_f16_f32( &cur_b, &b_use, 1 );
              ftmp = gold_f16_acc_step( i_gemm_def, ftmp, a_use, b_use );
            }
          }
        }
        if ( i_gemm_def->beta == 1 ) {
          c_tmp_f32 = f32_c[(l_j * ldc) + l_i];
          /* emulated F16 accumulation rounds an F32 C to F16 (as the JIT kernel) */
          if ( LIBXSMM_GEMM_F16_ACC_EMU == i_gemm_def->f16_acc ) {
            libxsmm_rne_convert_fp32_f16(&c_tmp_f32, &c_tmp, 1);
            libxsmm_convert_f16_f32( &c_tmp, &c_tmp_f32, 1 );
          }
          ftmp += c_tmp_f32;
        }
        f32_c[(l_j * ldc) + l_i] = ftmp;
      }
    }
  } else if ( (i_gemm_def->a_type    == LIBXSMM_DATATYPE_F16)  &&
              (i_gemm_def->b_type    == LIBXSMM_DATATYPE_F16)  &&
              (i_gemm_def->c_type    == LIBXSMM_DATATYPE_F16) &&
              ((i_gemm_def->comp_type == LIBXSMM_DATATYPE_F16) || (i_gemm_def->comp_type == LIBXSMM_DATATYPE_F32) || (i_gemm_def->comp_type == LIBXSMM_DATATYPE_IMPLICIT))  ) {
    const libxsmm_float16* f16_a = (const libxsmm_float16*)a;
    const libxsmm_float16* f16_b = (const libxsmm_float16*)b;
    libxsmm_float16*       f16_c = (libxsmm_float16*)c;
    libxsmm_float16 c_tmp, cur_a, cur_b;
    float up_c;
    int l_k_block = ( i_gemm_def->vnni_a != 0) ? libxsmm_cpuid_dot_pack_factor(i_gemm_def->a_type) : 1;

    for (l_j = 0; l_j < n; l_j++) {
      for (l_i = 0; l_i < m; l_i++) {
        float ftmp = 0.0, a_use, b_use;
        for (l_r = 0; l_r < i_gemm_def->br_count; l_r++) {
          for (l_s = 0; l_s < (k / l_k_block); l_s++) {
            for (l_k2 = 0; l_k2 < l_k_block; l_k2++) {
              if (i_gemm_def->trans_a == 0) {
                cur_a = f16_a[(l_r * lda * k) + (l_s * (lda*l_k_block)) + (l_i*l_k_block) + l_k2];
              } else {
                cur_a = f16_a[(l_r * lda * m) + (l_i * (lda*l_k_block)) + (l_s*l_k_block) + l_k2];
              }
              libxsmm_convert_f16_f32( &cur_a, &a_use, 1 );
              if ((i_gemm_def->trans_b > 0) && (i_gemm_def->vnni_b > 0)) {
                cur_b = f16_b[(l_r * ldb * k) + (l_j * l_k_block) + (l_s * (ldb*l_k_block)) + l_k2];
              } else if (i_gemm_def->trans_b > 0) {
                cur_b = f16_b[(l_r * ldb * k) + (l_s*l_k_block+l_k2) * ldb + l_j];
              } else {
                cur_b = f16_b[(l_r * ldb * n) + (l_j * ldb) + (l_s*l_k_block) + l_k2];
              }
              libxsmm_convert_f16_f32( &cur_b, &b_use, 1 );
              ftmp = gold_f16_acc_step( i_gemm_def, ftmp, a_use, b_use );
            }
          }
        }
        if ( i_gemm_def->beta == 1 ) {
          c_tmp = f16_c[(l_j * ldc) + l_i];
          libxsmm_convert_f16_f32( &c_tmp, &up_c, 1 );
          ftmp += up_c;
        }
        libxsmm_rne_convert_fp32_f16(&ftmp, &c_tmp, 1);
        f16_c[(l_j * ldc) + l_i] = c_tmp;
      }
    }
  } else if ( (i_gemm_def->a_type    == LIBXSMM_DATATYPE_F16)  &&
              (i_gemm_def->b_type    == LIBXSMM_DATATYPE_F16)  &&
              (i_gemm_def->c_type    == LIBXSMM_DATATYPE_F32) &&
              ((i_gemm_def->comp_type == LIBXSMM_DATATYPE_F16) || (i_gemm_def->comp_type == LIBXSMM_DATATYPE_F32) || (i_gemm_def->comp_type == LIBXSMM_DATATYPE_IMPLICIT))  ) {
    const libxsmm_float16* f16_a = (const libxsmm_float16*)a;
    const libxsmm_float16* f16_b = (const libxsmm_float16*)b;
    float*                 f32_c = (float*)c;
    libxsmm_float16 cur_a, cur_b;
    int l_k_block = ( i_gemm_def->vnni_a != 0) ? libxsmm_cpuid_dot_pack_factor(i_gemm_def->a_type) : 1;

    for (l_j = 0; l_j < n; l_j++) {
      for (l_i = 0; l_i < m; l_i++) {
        float ftmp = 0.0, a_use, b_use;
        for (l_r = 0; l_r < i_gemm_def->br_count; l_r++) {
          for (l_s = 0; l_s < (k / l_k_block); l_s++) {
            for (l_k2 = 0; l_k2 < l_k_block; l_k2++) {
              if (i_gemm_def->trans_a == 0) {
                cur_a = f16_a[(l_r * lda * k) + (l_s * (lda*l_k_block)) + (l_i*l_k_block) + l_k2];
              } else {
                cur_a = f16_a[(l_r * lda * m) + (l_i * (lda*l_k_block)) + (l_s*l_k_block) + l_k2];
              }
              libxsmm_convert_f16_f32( &cur_a, &a_use, 1 );
              if ((i_gemm_def->trans_b > 0) && (i_gemm_def->vnni_b > 0)) {
                cur_b = f16_b[(l_r * ldb * k) + (l_j * l_k_block) + (l_s * (ldb*l_k_block)) + l_k2];
              } else if (i_gemm_def->trans_b > 0) {
                cur_b = f16_b[(l_r * ldb * k) + (l_s*l_k_block+l_k2) * ldb + l_j];
              } else {
                cur_b = f16_b[(l_r * ldb * n) + (l_j * ldb) + (l_s*l_k_block) + l_k2];
              }
              libxsmm_convert_f16_f32( &cur_b, &b_use, 1 );
              ftmp = gold_f16_acc_step( i_gemm_def, ftmp, a_use, b_use );
            }
          }
        }
        if ( i_gemm_def->beta == 1 ) {
          ftmp += f32_c[(l_j * ldc) + l_i];
        }
        f32_c[(l_j * ldc) + l_i] = ftmp;
      }
    }
  } else if ( (i_gemm_def->a_type    == LIBXSMM_DATATYPE_BF16) &&
              (i_gemm_def->b_type    == LIBXSMM_DATATYPE_BF16) &&
              (i_gemm_def->c_type    == LIBXSMM_DATATYPE_F32)  &&
              (i_gemm_def->comp_type == LIBXSMM_DATATYPE_F32)     ) {
    const libxsmm_bfloat16* h_a = (const libxsmm_bfloat16*)a;
    const libxsmm_bfloat16* h_b = (const libxsmm_bfloat16*)b;
    float*                  f_c = (float*)c;
    int l_k_block = ( i_gemm_def->vnni_a != 0) ? (i_gemm_def->is_Amxfp4Bbf16_gemm > 0 || i_gemm_def->is_Anvfp4Bbf16_gemm > 0 || i_gemm_def->is_Amxhf8Bbf16_gemm > 0) ? 2 :  libxsmm_cpuid_dot_pack_factor(i_gemm_def->a_type) : 1;

    for (l_j = 0; l_j < n; l_j++) {
      for (l_i = 0; l_i < m; l_i++) {
        if ( i_gemm_def->beta == 0 ) {
          f_c[(l_j * ldc) + l_i] = 0.0f;
        }
        for (l_r = 0; l_r < i_gemm_def->br_count; l_r++) {
          for (l_s = 0; l_s < (k / l_k_block); l_s++) {
            for (l_k2 = l_k_block - 1; l_k2 >= 0; l_k2--) {
              union libxsmm_bfloat16_f32 tmp_a_f;
              union libxsmm_bfloat16_f32 tmp_b_f;
              tmp_a_f.i[0] = 0;
              if ( (i_gemm_def->trans_a == 0) && (i_gemm_def->vnni_a == 0) ) {
                tmp_a_f.i[1] = h_a[(l_r * lda * k) + (((l_s * l_k_block) + l_k2) * lda) + l_i];
              } else if ( (i_gemm_def->trans_a == 0) && (i_gemm_def->vnni_a > 0) ) {
                tmp_a_f.i[1] = h_a[(l_r * lda * k) + (l_s * (lda*l_k_block)) + (l_i*l_k_block) + l_k2];
              } else if ( (i_gemm_def->trans_a > 0) && ( i_gemm_def->vnni_a == 0) ) {
                tmp_a_f.i[1] = h_a[(l_r * lda * m) + (l_i * lda) + (l_s*l_k_block) + l_k2];
              } else {
                /* should happen */
              }
              tmp_b_f.i[0] = 0;
              if ((i_gemm_def->trans_b > 0) && (i_gemm_def->vnni_b > 0)) {
                tmp_b_f.i[1] = h_b[(l_r * ldb * k) + (l_j * l_k_block) + (l_s * (ldb*l_k_block)) + l_k2];
              } else if ( (i_gemm_def->trans_b > 0) && (i_gemm_def->vnni_b == 0) ) {
                tmp_b_f.i[1] = h_b[(l_r * ldb * k) + (((l_s*l_k_block) + l_k2) * ldb) + l_j];
              } else if ( (i_gemm_def->trans_b == 0) && (i_gemm_def->vnni_b == 0 ) ) {
                tmp_b_f.i[1] = h_b[(l_r * ldb * n) + (l_j * ldb) + (l_s*l_k_block) + l_k2];
              } else {
                /* should not happen */
              }
              f_c[(l_j * ldc) + l_i] += tmp_a_f.f * tmp_b_f.f;
            }
          }
        }
      }
    }
  } else if ( (i_gemm_def->a_type    == LIBXSMM_DATATYPE_BF16) &&
              (i_gemm_def->b_type    == LIBXSMM_DATATYPE_BF16) &&
              (i_gemm_def->c_type    == LIBXSMM_DATATYPE_BF16) &&
              (i_gemm_def->comp_type == LIBXSMM_DATATYPE_F32)     ) {
    const libxsmm_bfloat16* h_a = (const libxsmm_bfloat16*)a;
    const libxsmm_bfloat16* h_b = (const libxsmm_bfloat16*)b;
    libxsmm_bfloat16*       h_c = (libxsmm_bfloat16*)c;
    int l_k_block = ( i_gemm_def->vnni_a != 0) ? (i_gemm_def->is_Amxfp4Bbf16_gemm > 0 || i_gemm_def->is_Anvfp4Bbf16_gemm > 0 || i_gemm_def->is_Amxhf8Bbf16_gemm > 0) ? 2 :  libxsmm_cpuid_dot_pack_factor(i_gemm_def->a_type) : 1;
    float acc = 0.0f;
    libxsmm_bfloat16 h_acc;

    for (l_j = 0; l_j < n; l_j++) {
      for (l_i = 0; l_i < m; l_i++) {
        if ( i_gemm_def->beta == 0 ) {
          acc = 0.0f;
        } else {
          libxsmm_bfloat16_f32 tmp/* = { 0 }*/;
          tmp.i[0] = 0;
          tmp.i[1] = h_c[(l_j * ldc) + l_i];
          acc = tmp.f;
        }
        for (l_r = 0; l_r < i_gemm_def->br_count; l_r++) {
          for (l_s = 0; l_s < (k / l_k_block); l_s++) {
            for (l_k2 = l_k_block - 1; l_k2 >= 0; l_k2--) {
              union libxsmm_bfloat16_f32 tmp_a_f;
              union libxsmm_bfloat16_f32 tmp_b_f;
              tmp_a_f.i[0] = 0;
              if ( (i_gemm_def->trans_a == 0) && (i_gemm_def->vnni_a == 0) ) {
                tmp_a_f.i[1] = h_a[(l_r * lda * k) + (((l_s * l_k_block) + l_k2) * lda) + l_i];
              } else if ( (i_gemm_def->trans_a == 0) && (i_gemm_def->vnni_a > 0) ) {
                tmp_a_f.i[1] = h_a[(l_r * lda * k) + (l_s * (lda*l_k_block)) + (l_i*l_k_block) + l_k2];
              } else if ( (i_gemm_def->trans_a > 0) && ( i_gemm_def->vnni_a == 0) ) {
                tmp_a_f.i[1] = h_a[(l_r * lda * m) + (l_i * lda) + (l_s*l_k_block) + l_k2];
              } else {
                /* should happen */
              }
              tmp_b_f.i[0] = 0;
              if ((i_gemm_def->trans_b > 0) && (i_gemm_def->vnni_b > 0)) {
                tmp_b_f.i[1] = h_b[(l_r * ldb * k) + (l_j * l_k_block) + (l_s * (ldb*l_k_block)) + l_k2];
              } else if ( (i_gemm_def->trans_b > 0) && (i_gemm_def->vnni_b == 0) ) {
                tmp_b_f.i[1] = h_b[(l_r * ldb * k) + (((l_s*l_k_block) + l_k2) * ldb) + l_j];
              } else if ( (i_gemm_def->trans_b == 0) && (i_gemm_def->vnni_b == 0 ) ) {
                tmp_b_f.i[1] = h_b[(l_r * ldb * n) + (l_j * ldb) + (l_s*l_k_block) + l_k2];
              } else {
                /* should not happen */
              }
              acc += tmp_a_f.f * tmp_b_f.f;
            }
          }
        }
        libxsmm_rne_convert_fp32_bf16( &acc, &h_acc, 1 );
        h_c[(l_j * ldc) + l_i] = h_acc;
      }
    }
  } else if ( ((i_gemm_def->a_type == LIBXSMM_DATATYPE_BF8) || (i_gemm_def->a_type == LIBXSMM_DATATYPE_HF8)) &&
              ((i_gemm_def->b_type == LIBXSMM_DATATYPE_BF8) || (i_gemm_def->b_type == LIBXSMM_DATATYPE_HF8)) &&
              ((i_gemm_def->c_type == LIBXSMM_DATATYPE_F32) || (i_gemm_def->c_type == LIBXSMM_DATATYPE_BF8) ||
               (i_gemm_def->c_type == LIBXSMM_DATATYPE_HF8)) &&
              (i_gemm_def->comp_type == LIBXSMM_DATATYPE_F32)    ) {
    /* FP8 x FP8 -> {F32,BF8,HF8} (supports mixed A/B FP8 flavors: BF8=E5M2, HF8=E4M3) */
    const unsigned char* h_a = (const unsigned char*)a;
    const unsigned char* h_b = (const unsigned char*)b;
    int l_k_block = ( i_gemm_def->vnni_a != 0) ? libxsmm_cpuid_dot_pack_factor(i_gemm_def->a_type) : 1;
    for (l_j = 0; l_j < n; l_j++) {
      for (l_i = 0; l_i < m; l_i++) {
        float acc = ( i_gemm_def->beta == 0 ) ? 0.0f
          : sample_convert_c_to_f32_by_type( c, i_gemm_def->c_type, (l_j * ldc) + l_i );
        for (l_r = 0; l_r < i_gemm_def->br_count; l_r++) {
          for (l_s = 0; l_s < (k / l_k_block); l_s++) {
            for (l_k2 = l_k_block - 1; l_k2 >= 0; l_k2--) {
              unsigned char tmp_a_b = 0;
              unsigned char tmp_b_b = 0;
              float tmp_a_f;
              float tmp_b_f;
              if ( (i_gemm_def->trans_a == 0) && (i_gemm_def->vnni_a == 0) ) {
                tmp_a_b = h_a[(l_r * lda * k) + (((l_s * l_k_block) + l_k2) * lda) + l_i];
              } else if ( (i_gemm_def->trans_a == 0) && (i_gemm_def->vnni_a > 0) ) {
                tmp_a_b = h_a[(l_r * lda * k) + (l_s * (lda*l_k_block)) + (l_i*l_k_block) + l_k2];
              } else if ( (i_gemm_def->trans_a > 0) && ( i_gemm_def->vnni_a == 0) ) {
                tmp_a_b = h_a[(l_r * lda * m) + (l_i * lda) + (l_s*l_k_block) + l_k2];
              } else {
                /* should happen */
              }
              if ((i_gemm_def->trans_b > 0) && (i_gemm_def->vnni_b > 0)) {
                tmp_b_b = h_b[(l_r * ldb * k) + (l_j * l_k_block) + (l_s * (ldb*l_k_block)) + l_k2];
              } else if ( (i_gemm_def->trans_b > 0) && (i_gemm_def->vnni_b == 0) ) {
                tmp_b_b = h_b[(l_r * ldb * k) + (((l_s*l_k_block) + l_k2) * ldb) + l_j];
              } else if ( (i_gemm_def->trans_b == 0) && (i_gemm_def->vnni_b == 0 ) ) {
                tmp_b_b = h_b[(l_r * ldb * n) + (l_j * ldb) + (l_s*l_k_block) + l_k2];
              } else {
                /* should not happen */
              }
              tmp_a_f = sample_convert_fp8_to_f32_by_type( tmp_a_b, i_gemm_def->a_type );
              tmp_b_f = sample_convert_fp8_to_f32_by_type( tmp_b_b, i_gemm_def->b_type );

              acc += tmp_a_f * tmp_b_f;
            }
          }
        }
        sample_convert_f32_to_c_by_type( acc, c, i_gemm_def->c_type, (l_j * ldc) + l_i );
      }
    }
  }
}

LIBXSMM_INLINE
float gold_get_f32( libxsmm_datatype dtype, const void* data, size_t idx ) {
  float result = 0.0f;
  if ( LIBXSMM_DATATYPE_F32 == dtype ) {
    result = ((const float*)data)[idx];
  } else if ( LIBXSMM_DATATYPE_BF16 == dtype ) {
    libxsmm_convert_bf16_f32( (const libxsmm_bfloat16*)data + idx, &result, 1 );
  } else if ( LIBXSMM_DATATYPE_F16 == dtype ) {
    libxsmm_convert_f16_f32( (const libxsmm_float16*)data + idx, &result, 1 );
  } else if ( LIBXSMM_DATATYPE_BF8 == dtype ) {
    libxsmm_convert_bf8_f32( (const libxsmm_bfloat8*)data + idx, &result, 1 );
  } else if ( LIBXSMM_DATATYPE_HF8 == dtype ) {
    libxsmm_convert_hf8_f32( (const libxsmm_hfloat8*)data + idx, &result, 1 );
  }
  return result;
}

LIBXSMM_INLINE
void gold_set_f32( libxsmm_datatype dtype, void* data, size_t idx, float value ) {
  if ( LIBXSMM_DATATYPE_F32 == dtype ) {
    ((float*)data)[idx] = value;
  } else if ( LIBXSMM_DATATYPE_BF16 == dtype ) {
    libxsmm_rne_convert_fp32_bf16( &value, (libxsmm_bfloat16*)data + idx, 1 );
  } else if ( LIBXSMM_DATATYPE_F16 == dtype ) {
    libxsmm_rne_convert_fp32_f16( &value, (libxsmm_float16*)data + idx, 1 );
  } else if ( LIBXSMM_DATATYPE_BF8 == dtype ) {
    libxsmm_rne_convert_fp32_bf8( &value, (libxsmm_bfloat8*)data + idx, 1 );
  } else if ( LIBXSMM_DATATYPE_HF8 == dtype ) {
    libxsmm_rne_convert_fp32_hf8( &value, (libxsmm_hfloat8*)data + idx, 1 );
  }
}

/* fused epilogue: beta*C plus the products, then bias, then activation in F32, rounded once to C */
LIBXSMM_INLINE
void ref_fused_matmul( gemm_def* i_gemm_def_in, void* l_a, void* l_b, void* l_c_gold, fusion_args *ref_fusion_arguments ) {
  gemm_def l_gemm_def = *i_gemm_def_in;
  gemm_def *i_gemm_def = &l_gemm_def;
  const libxsmm_datatype l_c_type = i_gemm_def->c_type;
  const libxsmm_blasint ldc = i_gemm_def->ldc, m = i_gemm_def->m, n = i_gemm_def->n;
  float *l_t = NULL;
  libxsmm_blasint i, j;

  if ( (i_gemm_def->binary_postop != COLBIAS_ADD) && (i_gemm_def->unary_postop == OP_NONE) ) {
    ref_matmul( i_gemm_def, l_a, l_b, l_c_gold );
    return;
  }
  l_t = (float*)libxsmm_aligned_malloc((size_t)ldc * (size_t)n * sizeof(float), 64);
  for (j = 0; j < n; j++) {
    for (i = 0; i < ldc; i++) {
      l_t[j*ldc+i] = ( (0 != i_gemm_def->beta) && (i < m) ) ? gold_get_f32( l_c_type, l_c_gold, (size_t)j*ldc+i ) : 0.0f;
    }
  }
  i_gemm_def->c_type = LIBXSMM_DATATYPE_F32;
  i_gemm_def->beta = 1.0;
  ref_matmul( i_gemm_def, l_a, l_b, l_t );

  if (i_gemm_def->binary_postop == COLBIAS_ADD) {
    const size_t l_nbias = (size_t)i_gemm_def->bop_ld * ((0 != i_gemm_def->bias_full) ? (size_t)n : 1);
    size_t l_b_i;
    if (i_gemm_def->unary_postop == RELU_BITMASK) {
      /* a bias of twice the largest magnitude */
      float max_float = -(FLT_MAX);
      for (j = 0; j < n; j++) {
        for (i = 0; i < m; i++) {
          max_float = LIBXSMM_MAX(LIBXSMM_ABS(l_t[j*ldc+i]), max_float);
        }
      }
      for (l_b_i = 0; l_b_i < l_nbias; l_b_i++) {
        gold_set_f32( i_gemm_def->bias_type, ref_fusion_arguments->colbias, l_b_i, 2 * max_float );
      }
    }
    for (j = 0; j < n; j++) {
      for (i = 0; i < m; i++) {
        l_t[j*ldc+i] += gold_get_f32( i_gemm_def->bias_type, ref_fusion_arguments->colbias,
                                      (0 != i_gemm_def->bias_full) ? ((size_t)j*i_gemm_def->bop_ld+i) : (size_t)i );
      }
    }
  }

  if ( i_gemm_def->unary_postop == SIGMOID ) {
    if (0 != i_gemm_def->store_cp) {
      for (j = 0; j < n; j++) {
        for (i = 0; i < m; i++) {
          gold_set_f32( l_c_type, l_c_gold, (size_t)j*ldc+i, l_t[j*ldc+i] );
        }
      }
      l_c_gold = ref_fusion_arguments->cp;
    }
    apply_sigmoid(i_gemm_def, l_t);
  } else if ( (i_gemm_def->unary_postop == RELU_NOBITMASK) || (i_gemm_def->unary_postop == RELU_BITMASK) ) {
    if (0 != i_gemm_def->store_cp) {
      for (j = 0; j < n; j++) {
        for (i = 0; i < m; i++) {
          gold_set_f32( l_c_type, l_c_gold, (size_t)j*ldc+i, l_t[j*ldc+i] );
        }
      }
      l_c_gold = ref_fusion_arguments->cp;
    }
    apply_relu(i_gemm_def, l_t, ref_fusion_arguments->relu_bitmask, ( i_gemm_def->unary_postop == RELU_NOBITMASK ) ? 0 : 1);
  }

  for (j = 0; j < n; j++) {
    for (i = 0; i < m; i++) {
      gold_set_f32( l_c_type, l_c_gold, (size_t)j*ldc+i, l_t[j*ldc+i] );
    }
  }
  libxsmm_free(l_t);
}

LIBXSMM_INLINE
double check_matrix( const libxsmm_datatype dtype, const void* data_gold, const void* data, const libxsmm_blasint ld, const libxsmm_blasint m, const libxsmm_blasint n ) {
  libxsmm_matdiff_info l_diff;
  double error = 0.0;

  libxsmm_matdiff_clear(&l_diff);
  if ( dtype == LIBXSMM_DATATYPE_F64 ) {
    libxsmm_matdiff(&l_diff, LIBXSMM_DATATYPE_F64, m, n, data_gold, data, &ld, &ld);
    error = l_diff.normf_rel;
  } else if ( dtype == LIBXSMM_DATATYPE_F32 ) {
#if 0
    float* data_gold_f = (float*)data_gold;
    float* data_f      = (float*)data;
    libxsmm_blasint l_i, l_j;

    for (l_i = 0; l_i < m; l_i++) {
      for (l_j = 0; l_j < n; l_j++) {
        printf("gold: %10.10f, computed: %10.10f, diff: %10.10f\n", data_gold_f[(l_j * ld) + l_i], data_f[(l_j * ld) + l_i], data_gold_f[(l_j * ld) + l_i]-data_f[(l_j * ld) + l_i] );
      }
    }
#endif
    libxsmm_matdiff(&l_diff, LIBXSMM_DATATYPE_F32, m, n, data_gold, data, &ld, &ld);
    error = l_diff.normf_rel;
  } else if ( dtype == LIBXSMM_DATATYPE_BF16 ) {
    float* data_gold_f = (float*)malloc( sizeof(float) * ld * n );
    float* data_f      = (float*)malloc( sizeof(float) * ld * n );
#if 0
    libxsmm_blasint l_i, l_j;
#endif

    libxsmm_convert_bf16_f32( (const libxsmm_bfloat16*)data_gold, data_gold_f, ld*n );
    libxsmm_convert_bf16_f32( (const libxsmm_bfloat16*)data,      data_f,      ld*n );
#if 0
    for (l_i = 0; l_i < m; l_i++) {
      for (l_j = 0; l_j < n; l_j++) {
        printf("gold: %10.10f, computed: %10.10f, diff: %10.10f\n", data_gold_f[(l_j * ld) + l_i], data_f[(l_j * ld) + l_i], data_gold_f[(l_j * ld) + l_i]-data_f[(l_j * ld) + l_i] );
      }
      printf("\n");
    }
#endif
    libxsmm_matdiff(&l_diff, LIBXSMM_DATATYPE_F32, m, n, data_gold_f, data_f, &ld, &ld);
    error = l_diff.normf_rel;

    free( data_f );
    free( data_gold_f );
  } else if ( dtype == LIBXSMM_DATATYPE_F16 ) {
    float* data_gold_f = (float*)malloc( sizeof(float) * ld * n );
    float* data_f      = (float*)malloc( sizeof(float) * ld * n );

    libxsmm_convert_f16_f32( (const libxsmm_float16*)data_gold, data_gold_f, ld*n );
    libxsmm_convert_f16_f32( (const libxsmm_float16*)data,      data_f,      ld*n );
    libxsmm_matdiff(&l_diff, LIBXSMM_DATATYPE_F32, m, n, data_gold_f, data_f, &ld, &ld);
    error = l_diff.normf_rel;

    free( data_f );
    free( data_gold_f );
  } else if ( dtype == LIBXSMM_DATATYPE_BF8 ) {
    float* data_gold_f = (float*)malloc( ld * n * sizeof(float) );
    float* data_f      = (float*)malloc( ld * n * sizeof(float) );

    libxsmm_convert_bf8_f32( (const libxsmm_bfloat8*)data_gold, data_gold_f, ld*n );
    libxsmm_convert_bf8_f32( (const libxsmm_bfloat8*)data,      data_f,      ld*n );
    libxsmm_matdiff(&l_diff, LIBXSMM_DATATYPE_F32, m, n, data_gold_f, data_f, &ld, &ld);
    error = l_diff.normf_rel;

    free( data_f );
    free( data_gold_f );
  } else if ( dtype == LIBXSMM_DATATYPE_HF8 ) {
    float* data_gold_f = (float*)malloc( ld * n * sizeof(float) );
    float* data_f      = (float*)malloc( ld * n * sizeof(float) );

    libxsmm_convert_hf8_f32( (const libxsmm_hfloat8*)data_gold, data_gold_f, ld*n );
    libxsmm_convert_hf8_f32( (const libxsmm_hfloat8*)data,      data_f,      ld*n );
    libxsmm_matdiff(&l_diff, LIBXSMM_DATATYPE_F32, m, n, data_gold_f, data_f, &ld, &ld);
    error = l_diff.normf_rel;

#if 0
    libxsmm_blasint l_i, l_j;
    for (l_i = 0; l_i < m; l_i++) {
      for (l_j = 0; l_j < n; l_j++) {
        printf("gold: %f, computed: %f\n", data_gold_f[(l_j * ld) + l_i], data_f[(l_j * ld) + l_i] );
      }
    }
#endif

    free( data_f );
    free( data_gold_f );
  } else if ( dtype == LIBXSMM_DATATYPE_I32 ) {
#if 0
    int* data_gold_f = (int*)data_gold;
    int* data_f      = (int*)data;
    libxsmm_blasint l_i, l_j;

    for (l_i = 0; l_i < m; l_i++) {
      for (l_j = 0; l_j < n; l_j++) {
        printf("gold: %i, computed: %i, diff: %i\n", data_gold_f[(l_j * ld) + l_i], data_f[(l_j * ld) + l_i], data_gold_f[(l_j * ld) + l_i]-data_f[(l_j * ld) + l_i] );
      }
    }
#endif
    libxsmm_matdiff(&l_diff, LIBXSMM_DATATYPE_I32, m, n, data_gold, data, &ld, &ld);
    error = l_diff.normf_rel;
  } else if ( dtype == LIBXSMM_DATATYPE_I8 ) {
    libxsmm_matdiff(&l_diff, LIBXSMM_DATATYPE_I8, m, n, data_gold, data, &ld, &ld);
    error = l_diff.normf_rel;
  } else {
    error = 100.0;
  }

  printf("Printing Norms:\n");
  printf("L1 reference  : %.25g\n", l_diff.l1_ref);
  printf("L1 test       : %.25g\n", l_diff.l1_tst);
  printf("L2 abs.error  : %.24f\n", l_diff.l2_abs);
  printf("L2 rel.error  : %.24f\n", l_diff.l2_rel);
  printf("Linf abs.error: %.24f\n", l_diff.linf_abs);
  printf("Linf rel.error: %.24f\n", l_diff.linf_rel);
  printf("Check-norm    : %.24f\n\n", error);

  /* attempt to catch some corner/degenerated cases */
  if (error > 0.6 && l_diff.linf_abs < 0.004) {
    error = l_diff.linf_abs;
  }

  return error;
}

LIBXSMM_INLINE
double jit_matmul( const gemm_def*    i_gemm_def,
                   const void*        i_a,
                   const void*        i_b,
                   void*              o_c,
                   void*              o_c_perf,
                   const int          i_reps,
                   const unsigned int i_print_jit_info,
                   fusion_args        *i_fusion_arguments ) {
  /* define function pointer */
  libxsmm_kernel_info info;
  libxsmm_xmmfunction l_test_jit = { NULL };
  libxsmm_xmmfunction cfg_tr = { NULL };
  libxsmm_xmmfunction rls_tr = { NULL };
  libxsmm_timer_tickint l_start;
  libxsmm_mmkernel_info l_info;
  libxsmm_gemm_shape l_shape;
  libxsmm_gemm_batch_reduce_config l_brconfig;
  libxsmm_gemm_ext_unary_argops l_argops;
  libxsmm_gemm_ext_binary_postops l_postops;
  libxsmm_tilecfg_state l_tilestate;
  libxsmm_bitfield l_flags = LIBXSMM_GEMM_FLAGS('N', 'N');
  libxsmm_bitfield l_prefetch_flags = 0;
  unsigned int l_decompress = (i_gemm_def->br_type == 4) ? 1 : 0;
  unsigned short *l_decompress_bitmap = NULL;
  char *l_compressed_weights = NULL;
#if defined(USE_GEMM_EXT_FRONTEND)
  libxsmm_gemm_ext_param gemm_param;
#else
  libxsmm_gemm_param gemm_param;
#endif
  double l_jittime, l_runtime;
  size_t l_t, l_r;
  const char** l_a_addr = (const char**)malloc(sizeof(char*)*i_gemm_def->br_count);
  const char** l_b_addr = (const char**)malloc(sizeof(char*)*i_gemm_def->br_count);
  char** l_a_scf_addr = (char**)malloc(sizeof(char*)*i_gemm_def->br_count);
  float** l_b_scf_addr = (float**)malloc(sizeof(float*)*i_gemm_def->br_count);
  char** l_b_scf_addr_i8 = (char**)malloc(sizeof(char*)*i_gemm_def->br_count);
  char** l_a_zpt_addr = (char**)malloc(sizeof(char*)*i_gemm_def->br_count);
  long long* l_a_offs = (long long*)malloc(sizeof(long long)*i_gemm_def->br_count);
  long long* l_b_offs = (long long*)malloc(sizeof(long long)*i_gemm_def->br_count);
  double l_beta = i_gemm_def->beta;
  unsigned long long l_br = (unsigned long long)i_gemm_def->br_count;
  int l_cfg_flags = 0;
  int l_rls_flags = 0;
  int l_asize_divide_factor = 1;
  int l_bsize_divide_factor = 1;
  int l_divider = ((i_gemm_def->is_Anvfp4Bnvfp4_gemm > 0) || (i_gemm_def->is_Afmxfp4Bfmxfp4_gemm > 0) || (i_gemm_def->is_Afmxint4Bfmxint4_gemm > 0) || (i_gemm_def->is_Anvfp4Bbf16_gemm > 0)) ? 16 : 32;
  long long l_lda = (long long)i_gemm_def->lda;
  long long l_ldb = (long long)i_gemm_def->ldb;
  long long l_ldc = (long long)i_gemm_def->ldc;
  long long l_stride_a = 0;
  long long l_stride_b = 0;

  if (0 == i_gemm_def) {
    fprintf(stderr, "JIT: unsupported descriptor arguments or data type!\n");
    return EXIT_FAILURE;
  }

  if (i_gemm_def->is_Ai4Bf16_gemm > 0 || i_gemm_def->is_Ai4Bi8_gemm > 0 || i_gemm_def->is_Abf8Bbf16_gemm > 0 || i_gemm_def->is_Abf8Bf16_gemm > 0 || i_gemm_def->is_Ahf8Bbf16_gemm > 0 || i_gemm_def->is_Amxfp4Bbf16_gemm > 0 || i_gemm_def->is_Amxfp4Bfp32_gemm > 0 || i_gemm_def->is_Amxfp4Bi8_gemm > 0 || i_gemm_def->is_Anvfp4Bbf16_gemm > 0) {
    l_asize_divide_factor = 2;
  }
  if (i_gemm_def->is_Ai2Bi8_gemm > 0) {
    l_asize_divide_factor = 4;
  }
  if (i_gemm_def->is_Ai1Bi8_gemm > 0) {
    l_asize_divide_factor = 8;
  }

  if (i_gemm_def->is_Amxfp4Bmxfp4_gemm > 0 || i_gemm_def->is_Anvfp4Bnvfp4_gemm > 0 || i_gemm_def->is_Afmxfp4Bfmxfp4_gemm > 0 || i_gemm_def->is_Amxint4Bmxint4_gemm > 0 || i_gemm_def->is_Afmxint4Bfmxint4_gemm > 0) {
    l_asize_divide_factor = 2;
    l_bsize_divide_factor = 2;
  }

  /* setup brgemm offsets */
  if ( i_gemm_def->br_type == 2 ) {
    for ( l_r = 0 ; l_r < (size_t)i_gemm_def->br_count; l_r++ ) {
      if (i_gemm_def->trans_a == 0) {
        l_a_offs[l_r] = l_r * (long long)(i_gemm_def->lda * i_gemm_def->k)/l_asize_divide_factor * LIBXSMM_TYPESIZE(i_gemm_def->a_type);
      } else {
        l_a_offs[l_r] = l_r * (long long)i_gemm_def->lda * i_gemm_def->m * LIBXSMM_TYPESIZE(i_gemm_def->a_type);
      }
      if (i_gemm_def->trans_b == 0) {
        l_b_offs[l_r] = l_r * (long long)i_gemm_def->ldb * i_gemm_def->n * LIBXSMM_TYPESIZE(i_gemm_def->b_type);
      } else {
        l_b_offs[l_r] = l_r * (long long)i_gemm_def->ldb * (i_gemm_def->k/l_bsize_divide_factor) * LIBXSMM_TYPESIZE(i_gemm_def->b_type);
      }
    }
  }

  /* unsigned A/B operands are encoded directly via the (unsigned) datatype in the GEMM shape */
  if ( (i_gemm_def->a_type == LIBXSMM_DATATYPE_I8) && (i_gemm_def->b_type == LIBXSMM_DATATYPE_F16) && ((i_gemm_def->c_type == LIBXSMM_DATATYPE_F16) || (i_gemm_def->c_type == LIBXSMM_DATATYPE_F32)) ) {
    l_flags |= LIBXSMM_GEMM_FLAG_USE_COL_VEC_SCF;
  }
  if ( (i_gemm_def->is_Amxfp4Bbf16_gemm == 0) && (i_gemm_def->is_Anvfp4Bbf16_gemm == 0) && (i_gemm_def->is_Amxhf8Bbf16_gemm == 0) && (i_gemm_def->a_type == LIBXSMM_DATATYPE_I8) && (i_gemm_def->b_type == LIBXSMM_DATATYPE_BF16) && ((i_gemm_def->c_type == LIBXSMM_DATATYPE_BF16) || (i_gemm_def->c_type == LIBXSMM_DATATYPE_F32)) ) {
    l_flags |= LIBXSMM_GEMM_FLAG_USE_COL_VEC_SCF;
  }
  if (i_gemm_def->is_Ai4Bf16_gemm > 0) {
    l_flags |= LIBXSMM_GEMM_FLAG_VNNI_A;
  }
  if (i_gemm_def->is_Ai4Bf16_gemm > 0) {
    l_flags |= LIBXSMM_GEMM_FLAG_USE_COL_VEC_ZPT;
  }
  if (i_gemm_def->is_Amxfp4Bi8_gemm > 0) {
    l_flags |= LIBXSMM_GEMM_FLAG_VNNI_A;
    l_flags |= LIBXSMM_GEMM_FLAG_INTLV_A_FORMAT;
  }

  if (i_gemm_def->is_Ai4Bi8_gemm > 0) {
    l_flags |= LIBXSMM_GEMM_FLAG_VNNI_A;
    l_flags |= LIBXSMM_GEMM_FLAG_INTLV_A_FORMAT;
    if (i_gemm_def->br_type == 1 || i_gemm_def->br_type == 2 || i_gemm_def->br_type == 3) {
      l_flags |= LIBXSMM_GEMM_FLAG_USE_MxK_ZPT;
    } else {
      l_flags |= LIBXSMM_GEMM_FLAG_USE_COL_VEC_ZPT;
    }
  }

  if (i_gemm_def->is_Ai2Bi8_gemm > 0) {
    l_flags |= LIBXSMM_GEMM_FLAG_VNNI_A;
    l_flags |= LIBXSMM_GEMM_FLAG_INTLV_A_FORMAT;
  }

  if (i_gemm_def->is_Ai1Bi8_gemm > 0) {
    l_flags |= LIBXSMM_GEMM_FLAG_VNNI_A;
  }

  if (i_gemm_def->is_Amxfp4Bbf16_gemm > 0 || i_gemm_def->is_Amxfp4Bfp32_gemm > 0 || i_gemm_def->is_Anvfp4Bbf16_gemm > 0 || i_gemm_def->is_Amxhf8Bbf16_gemm > 0) {
    l_flags |= LIBXSMM_GEMM_FLAG_VNNI_A;
  }
  if (l_decompress > 0) {
    l_flags |= LIBXSMM_GEMM_FLAG_DECOMPRESS_A_VIA_BITMASK;
    compress_sparse_A_with_bitmap(i_gemm_def, i_a, &l_decompress_bitmap, &l_compressed_weights);
  }

  l_flags |= (0 != i_gemm_def->trans_a ? LIBXSMM_GEMM_FLAG_TRANS_A : 0);
  l_flags |= (0 != i_gemm_def->trans_b ? LIBXSMM_GEMM_FLAG_TRANS_B : 0);
  l_flags |= (0 != i_gemm_def->vnni_a ? LIBXSMM_GEMM_FLAG_VNNI_A : 0);
  l_flags |= (0 != i_gemm_def->vnni_b ? LIBXSMM_GEMM_FLAG_VNNI_B : 0);
  l_flags |= (0 != i_gemm_def->vnni_c ? LIBXSMM_GEMM_FLAG_VNNI_C : 0);
  l_flags |= (0 != i_gemm_def->aligned_a ? LIBXSMM_GEMM_FLAG_ALIGN_A : 0);
  l_flags |= (0 != i_gemm_def->aligned_c ? LIBXSMM_GEMM_FLAG_ALIGN_C : 0);
  l_flags |= ( l_beta == 0 ) ? LIBXSMM_GEMM_FLAG_BETA_0 : 0;
  { /* 1: load C upfront, 2: add C at the store, otherwise heuristic */
    const char *const l_env_c_hint = getenv("GEMM_KERNEL_C_LOAD_HINT");
    const int l_c_hint = (NULL != l_env_c_hint) ? atoi(l_env_c_hint) : 0;
    l_flags |= (1 == l_c_hint) ? LIBXSMM_GEMM_FLAG_UPFRONTLOAD_C_HINT_BETANONZERO : ((2 == l_c_hint) ? LIBXSMM_GEMM_FLAG_LATELOAD_C_HINT_BETANONZERO : 0);
  }

  /* setting update GEMM struct */
  {
  libxsmm_datatype l_c_jit_type = (i_gemm_def->is_Cmxfp4 > 0) ? LIBXSMM_DATATYPE_MXFP4X2 : ((i_gemm_def->is_Cmxbf8 > 0) ? LIBXSMM_DATATYPE_MXBF8 : i_gemm_def->c_type);
  libxsmm_datatype l_a_jit_type = (i_gemm_def->is_Abf8Bbf16_gemm > 0 || i_gemm_def->is_Abf8Bf16_gemm > 0) ? LIBXSMM_DATATYPE_BF8 :
      ((i_gemm_def->is_Ahf8Bbf16_gemm > 0) ? LIBXSMM_DATATYPE_HF8 :
      ((i_gemm_def->is_Ai4Bf16_gemm > 0 || i_gemm_def->is_Ai4Bi8_gemm > 0) ? (i_gemm_def->unsigned_a ? LIBXSMM_DATATYPE_U4X2 : LIBXSMM_DATATYPE_I4X2) :
      ((i_gemm_def->is_Ai2Bi8_gemm > 0) ? LIBXSMM_DATATYPE_I2X4 :
      ((i_gemm_def->is_Ai1Bi8_gemm > 0) ? LIBXSMM_DATATYPE_I1X8 :
      ((i_gemm_def->is_Amxfp4Bbf16_gemm > 0 || i_gemm_def->is_Amxfp4Bfp32_gemm > 0 || i_gemm_def->is_Amxfp4Bi8_gemm > 0) ? LIBXSMM_DATATYPE_MXFP4X2 :
      ((i_gemm_def->is_Anvfp4Bbf16_gemm > 0) ? LIBXSMM_DATATYPE_NVFP4X2 :
      ((i_gemm_def->is_Amxhf8Bbf16_gemm > 0) ? LIBXSMM_DATATYPE_MXHF8 :
      (i_gemm_def->unsigned_a ? LIBXSMM_DATATYPE_U8 : i_gemm_def->a_type))))))));
  libxsmm_datatype l_b_jit_type = (i_gemm_def->unsigned_b ? LIBXSMM_DATATYPE_U8 : i_gemm_def->b_type);
  /* a negative LD in the shape makes it a kernel-call argument (matrix_arg.quinary) */
  l_shape = libxsmm_create_gemm_shape( i_gemm_def->m,  i_gemm_def->n, i_gemm_def->k,
      (i_gemm_def->is_dynld != 0) ? -1 : i_gemm_def->lda, (i_gemm_def->is_dynld != 0) ? -1 : i_gemm_def->ldb, (i_gemm_def->is_dynld != 0) ? -1 : i_gemm_def->ldc,
      l_a_jit_type, l_b_jit_type, l_c_jit_type, i_gemm_def->comp_type );
  }

  /* setting BRGEMM config struct */
  if (i_gemm_def->br_type == 1) {
    l_brconfig.br_type = LIBXSMM_GEMM_BATCH_REDUCE_ADDRESS;
    l_brconfig.br_stride_a_hint = 0;
    l_brconfig.br_stride_b_hint = 0;
    l_brconfig.br_unroll_hint = (unsigned char)(( i_gemm_def->br_unroll == 0 ) ? 0 : i_gemm_def->br_count);
  } else if (i_gemm_def->br_type == 2) {
    l_brconfig.br_type = LIBXSMM_GEMM_BATCH_REDUCE_OFFSET;
    l_brconfig.br_stride_a_hint = 0;
    l_brconfig.br_stride_b_hint = 0;
    l_brconfig.br_unroll_hint = (unsigned char)(( i_gemm_def->br_unroll == 0 ) ? 0 : i_gemm_def->br_count);
  } else if (i_gemm_def->br_type == 3) {
    l_brconfig.br_type = LIBXSMM_GEMM_BATCH_REDUCE_STRIDE;
    l_brconfig.br_unroll_hint = (unsigned char)(( i_gemm_def->br_unroll == 0 ) ? 0 : i_gemm_def->br_count);
    l_brconfig.br_stride_a_hint = (i_gemm_def->trans_a == 0) ? (i_gemm_def->lda*i_gemm_def->k)/l_asize_divide_factor*LIBXSMM_TYPESIZE(i_gemm_def->a_type) : i_gemm_def->lda*i_gemm_def->m*LIBXSMM_TYPESIZE(i_gemm_def->a_type);
    l_brconfig.br_stride_b_hint = (i_gemm_def->trans_b == 0) ? i_gemm_def->ldb*i_gemm_def->n*LIBXSMM_TYPESIZE(i_gemm_def->b_type) : i_gemm_def->ldb*(i_gemm_def->k/l_bsize_divide_factor)*LIBXSMM_TYPESIZE(i_gemm_def->b_type);
    if ( i_gemm_def->is_Amxhf6Bmxhf6_gemm > 0 || i_gemm_def->is_Amxbf6Bmxbf6_gemm > 0 ) {
      l_brconfig.br_stride_a_hint = (l_brconfig.br_stride_a_hint*6)/8;
      l_brconfig.br_stride_b_hint = (l_brconfig.br_stride_b_hint*6)/8;
    }
    l_brconfig.br_unroll_hint = (unsigned char)(( i_gemm_def->br_unroll == 0 ) ? 0 : i_gemm_def->br_count);
    if ( i_gemm_def->is_dynld != 0 ) {
      l_stride_a = (long long)l_brconfig.br_stride_a_hint;
      l_stride_b = (long long)l_brconfig.br_stride_b_hint;
      l_brconfig.br_stride_a_hint = 0;
      l_brconfig.br_stride_b_hint = 0;
    }
  } else {
    l_brconfig.br_type = LIBXSMM_GEMM_BATCH_REDUCE_NONE;
    l_brconfig.br_stride_a_hint = 0;
    l_brconfig.br_stride_b_hint = 0;
    l_brconfig.br_unroll_hint = 0;
  }

  /* setting prefetch flags */
  l_prefetch_flags = i_gemm_def->prefetch;

  /* setting ext structs to 0 */
  memset( &l_argops, 0, sizeof(libxsmm_gemm_ext_unary_argops) );
  memset( &l_postops, 0, sizeof(libxsmm_gemm_ext_binary_postops) );
  memset( &l_tilestate, 0, sizeof(libxsmm_tilecfg_state) );

  /* Setup fusion postops */
  if (i_gemm_def->binary_postop != OP_NONE ) {
    if (i_gemm_def->binary_postop == COLBIAS_ADD) {
      l_postops.d_in_type      = i_gemm_def->bias_type;
      l_postops.d_binary_flags = (0 != i_gemm_def->bias_full) ? LIBXSMM_MELTW_FLAG_BINARY_NONE : LIBXSMM_MELTW_FLAG_BINARY_BCAST_COL_IN_0;
      l_postops.d_binary_type  = LIBXSMM_MELTW_TYPE_BINARY_ADD;
      l_postops.ldd            = i_gemm_def->bop_ld;
    }
  }

  if (i_gemm_def->unary_postop != OP_NONE ) {
    if (i_gemm_def->unary_postop == SIGMOID) {
      l_argops.ldcp = i_gemm_def->ldc;
      l_argops.cp_unary_type  = LIBXSMM_MELTW_TYPE_UNARY_SIGMOID;
    }

    if (i_gemm_def->unary_postop == RELU_NOBITMASK) {
      l_argops.ldcp = i_gemm_def->ldc;
      l_argops.cp_unary_type  = LIBXSMM_MELTW_TYPE_UNARY_RELU;
    }

    if (i_gemm_def->unary_postop == RELU_BITMASK) {
      l_argops.ldcp = i_gemm_def->uop_ld*8;
      l_argops.cp_unary_type  = LIBXSMM_MELTW_TYPE_UNARY_RELU;
      l_argops.cp_unary_flags = LIBXSMM_MELTW_FLAG_UNARY_BITMASK_2BYTEMULT;
    }
    l_argops.store_cp = (0 != i_gemm_def->store_cp) ? 1 : 0;
  }

  l_start = libxsmm_timer_tick();
  if (i_gemm_def->tc_config) {
    l_cfg_flags = LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG | l_flags;
    l_rls_flags = LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG | l_flags;
    l_flags |= (LIBXSMM_GEMM_FLAG_NO_SETUP_TILECONFIG | LIBXSMM_GEMM_FLAG_NO_RESET_TILECONFIG);
    cfg_tr.tilecfg = libxsmm_dispatch_tilecfg_gemm( l_shape, l_cfg_flags );
    rls_tr.tilecfg = libxsmm_dispatch_tilecfg_gemm( l_shape, l_rls_flags );
  }
#if defined(USE_GEMM_EXT_FRONTEND)
  l_test_jit.gemm_ext = libxsmm_dispatch_brgemm_ext( l_shape, l_flags, l_prefetch_flags, l_brconfig, l_argops, l_postops );
#else
  l_test_jit.gemm = libxsmm_dispatch_brgemm( l_shape, l_flags, l_prefetch_flags, l_brconfig );
#endif
  l_jittime = libxsmm_timer_duration(l_start, libxsmm_timer_tick());
  g_jittime = l_jittime;
  if (l_test_jit.xmm == NULL) {
    if (0 != g_perf_mode) {
      free( (void*)l_a_addr ); free( (void*)l_a_scf_addr ); free( (void*)l_a_zpt_addr );
      free( (void*)l_b_addr ); free( (void*)l_b_scf_addr ); free( (void*)l_b_scf_addr_i8 );
      free( (void*)l_a_offs ); free( (void*)l_b_offs );
      return -1.0;
    }
    fprintf(stderr, "\nERROR: LIBXSMM could not create a kernel for this GEMM configuration:\n");
    fprintf(stderr, "       neither a JIT-ed kernel nor a reference (fallback) implementation is available.\n");
    fprintf(stderr, "       Please run with LIBXSMM_VERBOSE=-1 and/or with a debug mode LIBXSMM library for details.\n");
    print_offending_cmdline( i_gemm_def );
    exit(EXIT_FAILURE);
  }
  libxsmm_get_kernel_info(l_test_jit.ptr_const, &info);
  is_reference_kernel = info.is_reference_kernel;

  /* receive kernel information */
  libxsmm_get_mmkernel_info(l_test_jit, &l_info);

  /* reset GEMM parameter */
#if defined(USE_GEMM_EXT_FRONTEND)
  memset( &gemm_param, 0, sizeof(libxsmm_gemm_ext_param) );
  /* Setup fusion arguments */
  if (i_gemm_def->binary_postop != OP_NONE ) {
    if (i_gemm_def->binary_postop == COLBIAS_ADD) {
      gemm_param.d.primary = i_fusion_arguments->colbias;
    }
  }

  if (i_gemm_def->unary_postop != OP_NONE ) {
    if (i_gemm_def->unary_postop == RELU_BITMASK) {
      gemm_param.c.secondary  =  i_fusion_arguments->relu_bitmask;
    }
    if (0 != i_gemm_def->store_cp) {
      gemm_param.c.secondary  =  i_fusion_arguments->cp;
    }
  }
#else
  LIBXSMM_UNUSED(i_fusion_arguments);
  memset( &gemm_param, 0, sizeof(libxsmm_gemm_param) );
#endif

  gemm_param.op.tertiary = &l_br;
  gemm_param.c.primary = (void*)o_c;
  gemm_param.c.tertiary = (void*)(uintptr_t)(( i_gemm_def->a_type == LIBXSMM_DATATYPE_I8 && i_gemm_def->b_type == LIBXSMM_DATATYPE_I8 && i_gemm_def->c_type == LIBXSMM_DATATYPE_F32 ) ? &(i_gemm_def->scf) : NULL);
  gemm_param.a.tertiary = (void*)(( i_gemm_def->a_type == LIBXSMM_DATATYPE_I8 && i_gemm_def->b_type == LIBXSMM_DATATYPE_F16 && (i_gemm_def->c_type == LIBXSMM_DATATYPE_F16 || i_gemm_def->c_type == LIBXSMM_DATATYPE_F32) ) ? i_gemm_def->scf_f16 :
      (void*)(( i_gemm_def->a_type == LIBXSMM_DATATYPE_I8 && i_gemm_def->b_type == LIBXSMM_DATATYPE_BF16 && (i_gemm_def->c_type == LIBXSMM_DATATYPE_BF16 || i_gemm_def->c_type == LIBXSMM_DATATYPE_F32) ) ? i_gemm_def->scf_f32 : NULL));
  gemm_param.a.quaternary = (void*)((i_gemm_def->is_Ai4Bf16_gemm > 0 && i_gemm_def->a_type == LIBXSMM_DATATYPE_I8 && i_gemm_def->b_type == LIBXSMM_DATATYPE_F16 && (i_gemm_def->c_type == LIBXSMM_DATATYPE_F16 || i_gemm_def->c_type == LIBXSMM_DATATYPE_F32)) ? i_gemm_def->zpt_f16 : NULL);
  if (i_gemm_def->is_Ai4Bi8_gemm > 0) {
    gemm_param.a.quaternary = i_gemm_def->zpt_u8;
  }
  if (i_gemm_def->is_Amxfp4Bbf16_gemm > 0 || i_gemm_def->is_Amxfp4Bfp32_gemm > 0 || i_gemm_def->is_Amxfp4Bi8_gemm > 0 || i_gemm_def->is_Amxfp4Bmxfp4_gemm > 0 || i_gemm_def->is_Anvfp4Bnvfp4_gemm > 0 || i_gemm_def->is_Afmxfp4Bfmxfp4_gemm > 0 || i_gemm_def->is_Amxint4Bmxint4_gemm > 0 || i_gemm_def->is_Afmxint4Bfmxint4_gemm > 0 || i_gemm_def->is_Amxhf6Bmxhf6_gemm > 0 || i_gemm_def->is_Amxbf6Bmxbf6_gemm > 0 || i_gemm_def->is_Amxbf8Bmxbf8_gemm > 0 || i_gemm_def->is_Amxhf8Bmxhf8_gemm > 0 || i_gemm_def->is_Amxint8Bmxint8_gemm > 0 || i_gemm_def->is_Anvfp4Bbf16_gemm > 0 || i_gemm_def->is_Amxhf8Bbf16_gemm > 0) {
    gemm_param.a.tertiary = i_gemm_def->scf_u8;
  }
  if (i_gemm_def->is_Amxfp4Bi8_gemm > 0) {
    gemm_param.b.tertiary = i_gemm_def->scf_b_f32;
  }
  if (i_gemm_def->is_Amxfp4Bmxfp4_gemm > 0 || i_gemm_def->is_Anvfp4Bnvfp4_gemm > 0 || i_gemm_def->is_Afmxfp4Bfmxfp4_gemm > 0 || i_gemm_def->is_Amxint4Bmxint4_gemm > 0 || i_gemm_def->is_Afmxint4Bfmxint4_gemm > 0 || i_gemm_def->is_Amxhf6Bmxhf6_gemm > 0 || i_gemm_def->is_Amxbf6Bmxbf6_gemm > 0 || i_gemm_def->is_Amxbf8Bmxbf8_gemm > 0 || i_gemm_def->is_Amxhf8Bmxhf8_gemm > 0 || i_gemm_def->is_Amxint8Bmxint8_gemm > 0) {
    gemm_param.b.tertiary = i_gemm_def->scf_b_u8;
  }
  if (i_gemm_def->is_Cmxfp4 > 0 || i_gemm_def->is_Cmxbf8 > 0) {
    gemm_param.c.tertiary = i_gemm_def->scf_c_u8;
  }

  /* run external tileconfig */
  if (i_gemm_def->tc_config) {
    /* this is to trigger the different ABI behavior in the kernel */
    if ( i_gemm_def->m % 2 == 0 ) {
      cfg_tr.tilecfg( &l_tilestate );
    } else {
      cfg_tr.tilecfg( NULL );
    }
  }

  if ( i_gemm_def->is_dynld != 0 ) {
    gemm_param.a.quinary = &l_lda;
    gemm_param.b.quinary = &l_ldb;
    gemm_param.c.quinary = &l_ldc;
  }

  /* run correctness */
  if (i_gemm_def->br_type == 0) {
    gemm_param.a.primary = (void*)(uintptr_t)i_a;
    gemm_param.b.primary = (void*)(uintptr_t)i_b;
    if ( l_info.prefetch != LIBXSMM_GEMM_PREFETCH_NONE ) {
      gemm_param.a.senary = (void*)(uintptr_t)i_a;
      gemm_param.b.senary = (void*)(uintptr_t)i_b;
      gemm_param.c.senary = (void*)o_c;
    }
#if defined(USE_GEMM_EXT_FRONTEND)
    l_test_jit.gemm_ext( &gemm_param );
#else
    l_test_jit.gemm( &gemm_param );
#endif
  } else if (i_gemm_def->br_type == 1) {
    gemm_param.a.primary = l_a_addr;
    gemm_param.b.primary = l_b_addr;
    for ( l_r = 0 ; l_r < (size_t)i_gemm_def->br_count; l_r++ ) {
      if (i_gemm_def->trans_a == 0) {
        l_a_addr[l_r] = (const char*)i_a + (l_r * (size_t)(i_gemm_def->lda*i_gemm_def->k)/l_asize_divide_factor * LIBXSMM_TYPESIZE(i_gemm_def->a_type));
        if (i_gemm_def->is_Amxfp4Bbf16_gemm > 0 || i_gemm_def->is_Amxfp4Bfp32_gemm > 0 || i_gemm_def->is_Amxfp4Bi8_gemm > 0 || i_gemm_def->is_Amxfp4Bmxfp4_gemm > 0 || i_gemm_def->is_Anvfp4Bnvfp4_gemm > 0 || i_gemm_def->is_Afmxfp4Bfmxfp4_gemm > 0 || i_gemm_def->is_Amxint4Bmxint4_gemm > 0 || i_gemm_def->is_Afmxint4Bfmxint4_gemm > 0 || i_gemm_def->is_Amxhf6Bmxhf6_gemm > 0 || i_gemm_def->is_Amxbf6Bmxbf6_gemm > 0 || i_gemm_def->is_Amxbf8Bmxbf8_gemm > 0 || i_gemm_def->is_Amxhf8Bmxhf8_gemm > 0 || i_gemm_def->is_Amxint8Bmxint8_gemm > 0 || i_gemm_def->is_Anvfp4Bbf16_gemm > 0 || i_gemm_def->is_Amxhf8Bbf16_gemm > 0) {
          gemm_param.a.tertiary = l_a_scf_addr;
          l_a_scf_addr[l_r] = (char*)i_gemm_def->scf_u8 + (l_r * (size_t)i_gemm_def->lda * (size_t)(i_gemm_def->k/l_divider * LIBXSMM_TYPESIZE(i_gemm_def->a_type)));
        }
        if (i_gemm_def->is_Ai4Bi8_gemm > 0) {
          gemm_param.a.quaternary = l_a_zpt_addr;
          l_a_zpt_addr[l_r] = (char*)i_gemm_def->zpt_u8 + (l_r * (size_t)i_gemm_def->lda * (size_t)(LIBXSMM_TYPESIZE(i_gemm_def->a_type)));
        }
      } else {
        l_a_addr[l_r] = (const char*)i_a + (l_r * (size_t)i_gemm_def->lda * (size_t)i_gemm_def->m * LIBXSMM_TYPESIZE(i_gemm_def->a_type));
      }
      if (i_gemm_def->trans_b == 0) {
        l_b_addr[l_r] = (const char*)i_b + (l_r * (size_t)i_gemm_def->ldb * (size_t)i_gemm_def->n * LIBXSMM_TYPESIZE(i_gemm_def->b_type));
        if (i_gemm_def->is_Amxfp4Bi8_gemm > 0) {
          gemm_param.b.tertiary = l_b_scf_addr;
          l_b_scf_addr[l_r] = (float*)i_gemm_def->scf_b_f32 + (l_r * (size_t)(i_gemm_def->ldb/32 * i_gemm_def->n));
        }
      } else {
        if (i_gemm_def->is_Amxfp4Bmxfp4_gemm > 0 || i_gemm_def->is_Anvfp4Bnvfp4_gemm > 0 || i_gemm_def->is_Afmxfp4Bfmxfp4_gemm > 0 || i_gemm_def->is_Amxint4Bmxint4_gemm > 0 || i_gemm_def->is_Afmxint4Bfmxint4_gemm > 0 || i_gemm_def->is_Amxhf6Bmxhf6_gemm > 0 || i_gemm_def->is_Amxbf6Bmxbf6_gemm > 0 || i_gemm_def->is_Amxbf8Bmxbf8_gemm > 0 || i_gemm_def->is_Amxhf8Bmxhf8_gemm > 0 || i_gemm_def->is_Amxint8Bmxint8_gemm > 0) {
          gemm_param.b.tertiary = l_b_scf_addr_i8;
          l_b_scf_addr_i8[l_r] = (char*)i_gemm_def->scf_b_u8 + (l_r * (size_t)i_gemm_def->ldb * (size_t)(i_gemm_def->k/l_divider) * LIBXSMM_TYPESIZE(i_gemm_def->b_type));
          l_b_addr[l_r] = (const char*)i_b + (l_r * (size_t)i_gemm_def->ldb * (size_t)(i_gemm_def->k/l_bsize_divide_factor) * LIBXSMM_TYPESIZE(i_gemm_def->b_type));
        } else {
          l_b_addr[l_r] = (const char*)i_b + (l_r * (size_t)i_gemm_def->ldb * (size_t)i_gemm_def->k * LIBXSMM_TYPESIZE(i_gemm_def->b_type));
        }
      }
    }
#if defined(USE_GEMM_EXT_FRONTEND)
    l_test_jit.gemm_ext( &gemm_param );
#else
    l_test_jit.gemm( &gemm_param );
#endif
  } else if (i_gemm_def->br_type == 2) {
    gemm_param.a.primary = (void*)(uintptr_t)i_a;
    gemm_param.a.secondary = l_a_offs;
    gemm_param.b.primary = (void*)(uintptr_t)i_b;
    gemm_param.b.secondary = l_b_offs;
#if defined(USE_GEMM_EXT_FRONTEND)
    l_test_jit.gemm_ext( &gemm_param );
#else
    l_test_jit.gemm( &gemm_param );
#endif
  } else if (i_gemm_def->br_type == 3) {
    gemm_param.a.primary = (void*)(uintptr_t)i_a;
    if ( i_gemm_def->is_dynld != 0 ) {
      gemm_param.a.secondary = &l_stride_a;
    }
    gemm_param.b.primary = (void*)(uintptr_t)i_b;
    if ( i_gemm_def->is_dynld != 0 ) {
      gemm_param.b.secondary = &l_stride_b;
    }
#if defined(USE_GEMM_EXT_FRONTEND)
    l_test_jit.gemm_ext( &gemm_param );
#else
    l_test_jit.gemm( &gemm_param );
#endif
  } else if (i_gemm_def->br_type == 4) {
    gemm_param.a.primary = (void*)l_compressed_weights;
    gemm_param.a.secondary = (void*)l_decompress_bitmap;
    gemm_param.b.primary = (void*)(uintptr_t)i_b;
#if defined(USE_GEMM_EXT_FRONTEND)
    l_test_jit.gemm_ext( &gemm_param );
#else
    l_test_jit.gemm( &gemm_param );
#endif
  }
  /* run performance */
  gemm_param.c.primary = (void*)o_c_perf;
  if (0 != i_gemm_def->store_cp) {
    gemm_param.c.secondary = i_fusion_arguments->cp_perf;
  }
  l_start = libxsmm_timer_tick();
  if (i_gemm_def->br_type == 0) {
    gemm_param.a.primary = (void*)(uintptr_t)i_a;
    gemm_param.b.primary = (void*)(uintptr_t)i_b;
    if ( l_info.prefetch != LIBXSMM_GEMM_PREFETCH_NONE ) {
      gemm_param.a.senary = (void*)(uintptr_t)i_a;
      gemm_param.b.senary = (void*)(uintptr_t)i_b;
      gemm_param.c.senary = (void*)o_c_perf;
    }
    for (l_t = 0; l_t < (size_t)i_reps; l_t++) {
#if defined(USE_GEMM_EXT_FRONTEND)
      l_test_jit.gemm_ext( &gemm_param );
#else
      l_test_jit.gemm( &gemm_param );
#endif
    }
  } else if (i_gemm_def->br_type == 1) {
    gemm_param.a.primary = l_a_addr;
    gemm_param.b.primary = l_b_addr;
    assert(NULL != l_a_addr && NULL != l_b_addr);
    for (l_t = 0; l_t < (size_t)i_reps; l_t++) {
      for ( l_r = 0 ; l_r < (size_t)i_gemm_def->br_count; l_r++ ) {
        if (i_gemm_def->trans_a == 0) {
          l_a_addr[l_r] = (const char*)i_a + (l_r * (size_t)(i_gemm_def->lda * i_gemm_def->k)/l_asize_divide_factor * LIBXSMM_TYPESIZE(i_gemm_def->a_type));
          if (i_gemm_def->is_Amxfp4Bbf16_gemm > 0 || i_gemm_def->is_Amxfp4Bfp32_gemm > 0 || i_gemm_def->is_Amxfp4Bi8_gemm > 0 || i_gemm_def->is_Amxfp4Bmxfp4_gemm > 0 || i_gemm_def->is_Amxhf6Bmxhf6_gemm > 0 || i_gemm_def->is_Amxbf6Bmxbf6_gemm > 0 || i_gemm_def->is_Amxbf8Bmxbf8_gemm > 0 || i_gemm_def->is_Amxhf8Bmxhf8_gemm > 0 || i_gemm_def->is_Amxint8Bmxint8_gemm > 0 || i_gemm_def->is_Anvfp4Bbf16_gemm > 0 || i_gemm_def->is_Amxhf8Bbf16_gemm > 0) {
            gemm_param.a.tertiary = l_a_scf_addr;
            l_a_scf_addr[l_r] = (char*)i_gemm_def->scf_u8 + (l_r * (size_t)i_gemm_def->lda * (size_t)(i_gemm_def->k/l_divider * LIBXSMM_TYPESIZE(i_gemm_def->a_type)));
          }
          if (i_gemm_def->is_Ai4Bi8_gemm > 0) {
            gemm_param.a.quaternary = l_a_zpt_addr;
            l_a_zpt_addr[l_r] = (char*)i_gemm_def->zpt_u8 + (l_r * (size_t)i_gemm_def->lda * (size_t)(LIBXSMM_TYPESIZE(i_gemm_def->a_type)));
          }
        } else {
          l_a_addr[l_r] = (const char*)i_a + (l_r * (size_t)i_gemm_def->lda * (size_t)i_gemm_def->m * LIBXSMM_TYPESIZE(i_gemm_def->a_type));
        }
        if (i_gemm_def->trans_b == 0) {
          l_b_addr[l_r] = (const char*)i_b + (l_r * (size_t)i_gemm_def->ldb * (size_t)i_gemm_def->n * LIBXSMM_TYPESIZE(i_gemm_def->b_type));
          if (i_gemm_def->is_Amxfp4Bi8_gemm > 0) {
            gemm_param.b.tertiary = l_b_scf_addr;
            l_b_scf_addr[l_r] = (float*)i_gemm_def->scf_b_f32 + (l_r * (size_t)(i_gemm_def->ldb/32 * i_gemm_def->n));
          }
        } else {
          if (i_gemm_def->is_Amxfp4Bmxfp4_gemm > 0 || i_gemm_def->is_Amxhf6Bmxhf6_gemm > 0 || i_gemm_def->is_Amxbf6Bmxbf6_gemm > 0 || i_gemm_def->is_Amxbf8Bmxbf8_gemm > 0 || i_gemm_def->is_Amxhf8Bmxhf8_gemm > 0 || i_gemm_def->is_Amxint8Bmxint8_gemm > 0) {
            gemm_param.b.tertiary = l_b_scf_addr_i8;
            l_b_scf_addr_i8[l_r] = (char*)i_gemm_def->scf_b_u8 + (l_r * (size_t)i_gemm_def->ldb * (size_t)(i_gemm_def->k/l_divider) * LIBXSMM_TYPESIZE(i_gemm_def->b_type));
            l_b_addr[l_r] = (const char*)i_b + (l_r * (size_t)i_gemm_def->ldb * (size_t)(i_gemm_def->k/l_bsize_divide_factor) * LIBXSMM_TYPESIZE(i_gemm_def->b_type));
          } else {
            l_b_addr[l_r] = (const char*)i_b + (l_r * (size_t)i_gemm_def->ldb * (size_t)i_gemm_def->k * LIBXSMM_TYPESIZE(i_gemm_def->b_type));
          }
        }
      }
#if defined(USE_GEMM_EXT_FRONTEND)
      l_test_jit.gemm_ext( &gemm_param );
#else
      l_test_jit.gemm( &gemm_param );
#endif
    }
  } else if (i_gemm_def->br_type == 2) {
    gemm_param.a.primary = (void*)(uintptr_t)i_a;
    gemm_param.a.secondary = l_a_offs;
    gemm_param.b.primary = (void*)(uintptr_t)i_b;
    gemm_param.b.secondary = l_b_offs;
    for (l_t = 0; l_t < (size_t)i_reps; l_t++) {
#if defined(USE_GEMM_EXT_FRONTEND)
      l_test_jit.gemm_ext( &gemm_param );
#else
      l_test_jit.gemm( &gemm_param );
#endif
    }
  } else if (i_gemm_def->br_type == 3) {
    gemm_param.a.primary = (void*)(uintptr_t)i_a;
    if ( i_gemm_def->is_dynld != 0 ) {
      gemm_param.a.secondary = &l_stride_a;
    }
    gemm_param.b.primary = (void*)(uintptr_t)i_b;
    if ( i_gemm_def->is_dynld != 0 ) {
      gemm_param.b.secondary = &l_stride_b;
    }
    for (l_t = 0; l_t < (size_t)i_reps; l_t++) {
#if defined(USE_GEMM_EXT_FRONTEND)
      l_test_jit.gemm_ext( &gemm_param );
#else
      l_test_jit.gemm( &gemm_param );
#endif
    }
  } else if (i_gemm_def->br_type == 4) {
    gemm_param.a.primary = (void*)l_compressed_weights;
    gemm_param.a.secondary = (void*)l_decompress_bitmap;
    gemm_param.b.primary = (void*)(uintptr_t)i_b;
    for (l_t = 0; l_t < (size_t)i_reps; l_t++) {
#if defined(USE_GEMM_EXT_FRONTEND)
      l_test_jit.gemm_ext( &gemm_param );
#else
      l_test_jit.gemm( &gemm_param );
#endif
    }
  }

  l_runtime = libxsmm_timer_duration(l_start, libxsmm_timer_tick());

  /* run external tilerelease */
  if (i_gemm_def->tc_config) {
    /* this is to trigger the different ABI behavior in the kernel */
    if ( i_gemm_def->m % 2 == 0 ) {
      rls_tr.tilecfg( &l_tilestate );
    } else {
      rls_tr.tilecfg( NULL );
    }
  }

  if ( i_print_jit_info == 0 ) {
    printf("function pointer address: %llx\n", (unsigned long long)l_test_jit.xmm);
    printf("%fs for creating jit\n", l_jittime);
  }

  free( (void*)l_a_addr );
  free( (void*)l_a_scf_addr );
  free( (void*)l_a_zpt_addr );
  free( (void*)l_b_addr );
  free( (void*)l_a_offs );
  free( (void*)l_b_offs );
  if (l_decompress > 0) {
    libxsmm_free(l_compressed_weights);
    libxsmm_free(l_decompress_bitmap);
  }
  return l_runtime;
}

/* small integer in a buffer of the given type (exact in every type and summation order) */
LIBXSMM_INLINE
void perf_set( libxsmm_datatype dtype, int is_unsigned, void* data, size_t idx, int value ) {
  const float l_value = (float)value;
  if ( LIBXSMM_DATATYPE_F64 == dtype ) {
    ((double*)data)[idx] = value;
  } else if ( LIBXSMM_DATATYPE_F32 == dtype ) {
    ((float*)data)[idx] = l_value;
  } else if ( LIBXSMM_DATATYPE_BF16 == dtype ) {
    libxsmm_rne_convert_fp32_bf16( &l_value, (libxsmm_bfloat16*)data + idx, 1 );
  } else if ( LIBXSMM_DATATYPE_F16 == dtype ) {
    libxsmm_rne_convert_fp32_f16( &l_value, (libxsmm_float16*)data + idx, 1 );
  } else if ( LIBXSMM_DATATYPE_BF8 == dtype ) {
    libxsmm_rne_convert_fp32_bf8( &l_value, (libxsmm_bfloat8*)data + idx, 1 );
  } else if ( LIBXSMM_DATATYPE_HF8 == dtype ) {
    libxsmm_rne_convert_fp32_hf8( &l_value, (libxsmm_hfloat8*)data + idx, 1 );
  } else if ( LIBXSMM_DATATYPE_I32 == dtype ) {
    ((int*)data)[idx] = value;
  } else if ( LIBXSMM_DATATYPE_I16 == dtype ) {
    ((short*)data)[idx] = (short)value;
  } else if ( 0 != is_unsigned ) {
    ((unsigned char*)data)[idx] = (unsigned char)value;
  } else {
    ((signed char*)data)[idx] = (signed char)value;
  }
}

LIBXSMM_INLINE
double perf_get( libxsmm_datatype dtype, const void* data, size_t idx ) {
  float l_value = 0.0f;
  if ( LIBXSMM_DATATYPE_F64 == dtype ) return ((const double*)data)[idx];
  if ( LIBXSMM_DATATYPE_F32 == dtype ) return ((const float*)data)[idx];
  if ( LIBXSMM_DATATYPE_I32 == dtype ) return ((const int*)data)[idx];
  if ( LIBXSMM_DATATYPE_BF16 == dtype ) libxsmm_convert_bf16_f32( (const libxsmm_bfloat16*)data + idx, &l_value, 1 );
  else if ( LIBXSMM_DATATYPE_F16 == dtype ) libxsmm_convert_f16_f32( (const libxsmm_float16*)data + idx, &l_value, 1 );
  else if ( LIBXSMM_DATATYPE_BF8 == dtype ) libxsmm_convert_bf8_f32( (const libxsmm_bfloat8*)data + idx, &l_value, 1 );
  else if ( LIBXSMM_DATATYPE_HF8 == dtype ) libxsmm_convert_hf8_f32( (const libxsmm_hfloat8*)data + idx, &l_value, 1 );
  return l_value;
}

/* offset after a region: next page plus a distinct skew (no 4K aliasing between operands) */
LIBXSMM_INLINE
size_t perf_next( size_t offset, size_t size, size_t skew ) {
  return ((offset + size + 4095) & ~(size_t)4095) + skew;
}

/* one case of the performance mode; returns 0: ok, 1: n/a (no JIT kernel), 2: FAIL (wrong result), 3: invalid case */
LIBXSMM_INLINE
int perf_case( const char* i_line, double i_target, int i_rounds, double* o_gflops, double* o_jit_us ) {
  char l_a_dt[16], l_b_dt[16], l_comp_dt[16], l_c_dt[16], l_br[16];
  int l_m, l_n, l_k, l_trans_a, l_trans_b, l_vnni_a, l_beta, l_count, l_status = 0, l_r;
  int l_lda = 0, l_ldb = 0, l_ldc = 0, l_fields;
  gemm_def l_gemm_def;
  fusion_args l_fusion;
  char *l_arena = NULL, *l_a = NULL, *l_b = NULL, *l_c_perf = NULL, *l_c = NULL, *l_c_gold = NULL, *l_c_init = NULL;
  size_t l_size_a, l_size_b, l_size_c, l_i, l_j;
  double l_time = 0.0, l_best = 0.0;
  int l_reps = 1;

  l_fields = sscanf( i_line, "%*s %15s %15s %15s %15s %i %i %i %i %i %i %i %15s %i %i %i %i", l_a_dt, l_b_dt, l_comp_dt, l_c_dt,
                     &l_m, &l_n, &l_k, &l_trans_a, &l_trans_b, &l_vnni_a, &l_beta, l_br, &l_count, &l_lda, &l_ldb, &l_ldc );
  if ( 13 != l_fields && 16 != l_fields ) {
    return 3;
  }
  if ( 13 == l_fields ) { /* minimal LDs */
    l_lda = (0 == l_trans_a) ? l_m : l_k;
    l_ldb = (0 == l_trans_b) ? l_k : l_n;
    l_ldc = l_m;
  }
  memset( &l_gemm_def, 0, sizeof(l_gemm_def) );
  memset( &l_fusion, 0, sizeof(l_fusion) );
  l_gemm_def.a_type = char_to_libxsmm_datatype( l_a_dt );
  l_gemm_def.b_type = char_to_libxsmm_datatype( l_b_dt );
  l_gemm_def.comp_type = char_to_libxsmm_datatype( l_comp_dt );
  l_gemm_def.c_type = char_to_libxsmm_datatype( l_c_dt );
  l_gemm_def.br_type = (0 == strcmp("addr", l_br)) ? 1 : ((0 == strcmp("offs", l_br)) ? 2 : ((0 == strcmp("strd", l_br)) ? 3 : 0));
  if ( LIBXSMM_DATATYPE_UNSUPPORTED == l_gemm_def.a_type || LIBXSMM_DATATYPE_UNSUPPORTED == l_gemm_def.b_type ||
       LIBXSMM_DATATYPE_UNSUPPORTED == l_gemm_def.comp_type || LIBXSMM_DATATYPE_UNSUPPORTED == l_gemm_def.c_type ||
       0 >= l_m || 0 >= l_n || 0 >= l_k || 0 >= l_count || (0 == l_gemm_def.br_type && 1 != l_count) ||
       (0 != l_vnni_a && 0 != l_trans_a) || l_lda < ((0 == l_trans_a) ? l_m : l_k) ||
       l_ldb < ((0 == l_trans_b) ? l_k : l_n) || l_ldc < l_m ) {
    return 3;
  }
  /* unsigned operands as in the correctness mode: signed type plus flag */
  if ( LIBXSMM_DATATYPE_U8 == l_gemm_def.a_type ) {
    l_gemm_def.a_type = LIBXSMM_DATATYPE_I8;
    l_gemm_def.unsigned_a = 1;
  }
  if ( LIBXSMM_DATATYPE_U8 == l_gemm_def.b_type ) {
    l_gemm_def.b_type = LIBXSMM_DATATYPE_I8;
    l_gemm_def.unsigned_b = 1;
  }
  /* I8 inputs with F32 C: scale factor 1 keeps the result exact */
  if ( LIBXSMM_DATATYPE_I8 == l_gemm_def.a_type && LIBXSMM_DATATYPE_F32 == l_gemm_def.c_type ) {
    l_gemm_def.scf = 1.0f;
  }
  if ( 0 != l_vnni_a && 0 != (l_k % libxsmm_cpuid_dot_pack_factor( l_gemm_def.a_type )) ) return 1;
  { /* the gold models the F16 accumulation of the kernel the library dispatches for the target */
    libxsmm_descriptor_blob l_blob;
    const libxsmm_gemm_descriptor *const l_desc = libxsmm_gemm_descriptor_init( &l_blob,
      l_gemm_def.a_type, l_gemm_def.b_type, l_gemm_def.comp_type, l_gemm_def.c_type,
      1, 1, 1, 1, 1, 1, (0 != l_vnni_a) ? LIBXSMM_GEMM_FLAG_VNNI_A : 0, 0 );
    l_gemm_def.f16_acc = (NULL != l_desc) ? libxsmm_generator_gemm_f16_acc( (unsigned int)libxsmm_get_target_archid(), l_desc ) : LIBXSMM_GEMM_F16_ACC_NONE;
  }
  l_gemm_def.bias_type = l_gemm_def.c_type;
  l_gemm_def.m = l_m;
  l_gemm_def.n = l_n;
  l_gemm_def.k = l_k;
  l_gemm_def.lda = l_lda;
  l_gemm_def.ldb = l_ldb;
  l_gemm_def.ldc = l_ldc;
  l_gemm_def.alpha = 1.0;
  l_gemm_def.beta = (0 != l_beta) ? 1.0 : 0.0;
  l_gemm_def.trans_a = l_trans_a;
  l_gemm_def.trans_b = l_trans_b;
  l_gemm_def.vnni_a = l_vnni_a;
  l_gemm_def.prefetch = LIBXSMM_GEMM_PREFETCH_NONE;
  l_gemm_def.br_count = l_count;

  l_size_a = (size_t)l_gemm_def.lda * (size_t)((0 == l_trans_a) ? l_k : l_m) * (size_t)l_count;
  l_size_b = (size_t)l_gemm_def.ldb * (size_t)((0 == l_trans_b) ? l_n : l_k) * (size_t)l_count;
  l_size_c = (size_t)l_ldc * (size_t)l_n;
  { /* operands of the timed calls in one page-aligned arena at fixed offsets: same alignment in every run */
    const size_t l_ob = perf_next( 0, l_size_a * LIBXSMM_TYPESIZE(l_gemm_def.a_type), 256 );
    const size_t l_oc = perf_next( l_ob, l_size_b * LIBXSMM_TYPESIZE(l_gemm_def.b_type), 512 );
    l_arena = (char*)libxsmm_aligned_malloc( l_oc + l_size_c * LIBXSMM_TYPESIZE(l_gemm_def.c_type), 4096 );
    if ( NULL != l_arena ) {
      l_a = l_arena; l_b = l_arena + l_ob; l_c_perf = l_arena + l_oc;
    }
  }
  l_c = (char*)malloc( l_size_c * LIBXSMM_TYPESIZE(l_gemm_def.c_type) );
  l_c_gold = (char*)malloc( l_size_c * LIBXSMM_TYPESIZE(l_gemm_def.c_type) );
  l_c_init = (char*)malloc( l_size_c * LIBXSMM_TYPESIZE(l_gemm_def.c_type) );
  if ( NULL == l_arena || NULL == l_c || NULL == l_c_gold || NULL == l_c_init ) {
    l_status = 2;
    goto perf_done;
  }
  /* unsigned 0..2, signed -1..1; C must be overwritten with beta=0 */
  srand(1);
  for (l_i = 0; l_i < l_size_a; ++l_i) {
    perf_set( l_gemm_def.a_type, l_gemm_def.unsigned_a, l_a, l_i, (0 != l_gemm_def.unsigned_a) ? rand() % 3 : rand() % 3 - 1 );
  }
  for (l_i = 0; l_i < l_size_b; ++l_i) {
    perf_set( l_gemm_def.b_type, l_gemm_def.unsigned_b, l_b, l_i, (0 != l_gemm_def.unsigned_b) ? rand() % 3 : rand() % 3 - 1 );
  }
  for (l_i = 0; l_i < l_size_c; ++l_i) {
    perf_set( l_gemm_def.c_type, 0, l_c_init, l_i, (0 != l_beta) ? rand() % 3 - 1 : 7 );
  }
  memcpy( l_c_gold, l_c_init, l_size_c * LIBXSMM_TYPESIZE(l_gemm_def.c_type) );
  memcpy( l_c, l_c_init, l_size_c * LIBXSMM_TYPESIZE(l_gemm_def.c_type) );
  memcpy( l_c_perf, l_c_init, l_size_c * LIBXSMM_TYPESIZE(l_gemm_def.c_type) );
  ref_matmul( &l_gemm_def, l_a, l_b, l_c_gold );

  /* JIT and one checked call */
  if ( 0 > jit_matmul( &l_gemm_def, l_a, l_b, l_c, l_c_perf, 0, 1, &l_fusion ) || 0 != is_reference_kernel ) {
    l_status = 1;
    goto perf_done;
  }
  *o_jit_us = 1e6 * g_jittime;
  for (l_j = 0; l_j < (size_t)l_n; ++l_j) {
    for (l_i = 0; l_i < (size_t)l_m; ++l_i) {
      const double l_expect = perf_get( l_gemm_def.c_type, l_c_gold, l_j * l_ldc + l_i );
      const double l_got = perf_get( l_gemm_def.c_type, l_c, l_j * l_ldc + l_i );
      if ( l_got != l_expect ) {
        fprintf( stderr, "gemm_kernel perf: C[%i,%i] = %g, expected %g: %s", (int)l_i, (int)l_j, l_got, l_expect, i_line );
        l_status = 2;
        goto perf_done;
      }
    }
  }

  /* calibrate the repetitions to the target time, then the best of the rounds */
  for (;;) {
    l_time = jit_matmul( &l_gemm_def, l_a, l_b, l_c, l_c_perf, l_reps, 1, &l_fusion );
    if ( l_time >= 0.2 * i_target || l_reps >= (1 << 30) / 100 ) break;
    l_reps *= (l_time > 0 && 0.4 * i_target / l_time < 100) ? (int)(0.4 * i_target / l_time) + 1 : 100;
  }
  l_reps = (l_time > 0) ? (int)LIBXSMM_MIN(l_reps * i_target / l_time + 1, 1 << 30) : l_reps;
  for (l_r = 0; l_r < i_rounds; ++l_r) {
    l_time = jit_matmul( &l_gemm_def, l_a, l_b, l_c, l_c_perf, l_reps, 1, &l_fusion );
    if ( 0 == l_r || l_time < l_best ) l_best = l_time;
  }
  *o_gflops = (l_best > 0) ? 2e-9 * l_m * l_n * l_k * l_count * (double)l_reps / l_best : 0;

perf_done:
  libxsmm_free( l_arena );
  free( l_c ); free( l_c_gold ); free( l_c_init );
  return l_status;
}

/* Performance mode (scripts/tool_perf.py): "gemm_kernel perf" reads one case per line from stdin,
 * "ID A B COMP C M N K TRANS_A TRANS_B VNNI_A BETA BR COUNT [LDA LDB LDC]" (BR: none, addr, offs, strd; minimal LDs by default),
 * and prints "ID STATUS GFLOPS JIT_US" (STATUS: ok, n/a, FAIL). Timing: best of PERF_ROUNDS (3) samples
 * of PERF_TARGET_US (1000) microseconds. */
LIBXSMM_INLINE
int perf_main(void) {
  const char *const l_env_target = getenv("PERF_TARGET_US"), *const l_env_rounds = getenv("PERF_ROUNDS");
  const double l_target = 1e-6 * ((NULL != l_env_target && 0 < atof(l_env_target)) ? atof(l_env_target) : 1000.0);
  const int l_rounds = (NULL != l_env_rounds && 0 < atoi(l_env_rounds)) ? atoi(l_env_rounds) : 3;
  static const char *const l_names[] = { "ok", "n/a", "FAIL", "FAIL" };
  char l_line[1024], l_id[256];
  g_perf_mode = 1;
  libxsmm_init();
  while ( NULL != fgets( l_line, sizeof(l_line), stdin ) ) {
    double l_gflops = 0, l_jit_us = 0;
    int l_status;
    if ( 1 != sscanf( l_line, "%255s", l_id ) ) continue;
    l_status = perf_case( l_line, l_target, l_rounds, &l_gflops, &l_jit_us );
    if ( 3 == l_status ) fprintf( stderr, "gemm_kernel perf: invalid case: %s", l_line );
    printf( "%s %s %.5g %.4g\n", l_id, l_names[l_status], l_gflops, l_jit_us );
    fflush( stdout );
  }
  libxsmm_finalize();
  return EXIT_SUCCESS;
}

LIBXSMM_INLINE
void print_help(void) {
  printf("\n\n");
  printf("1. Usage (dense*dense=dense, correctness and performance):\n");
  printf("    A Precision (I8, U8, I16, BF8, HF8, BF16, F32, F64)\n");
  printf("    B Precision (I8, U8, I16, BF8, HF8, BF16, F32, F64)\n");
  printf("    Compute Precision (I32, F32, F64)\n");
  printf("    C Precision (I32, BF8, HF8, BF16, F32, F64)\n");
  printf("    M\n");
  printf("    N\n");
  printf("    K\n");
  printf("    LDA\n");
  printf("    LDB\n");
  printf("    LDC\n");
  printf("    alpha: 1\n");
  printf("    beta: 0 or 1\n");
  printf("    0: unaligned A, otherwise aligned\n");
  printf("    0: unaligned C, otherwise aligned\n");
  printf("    0: A normal, 1: A trans\n");
  printf("    0: B normal, 1: B trans\n");
  printf("    0: A normal, 1: A vnni\n");
  printf("    0: B normal, 1: B vnni\n");
  printf("    0: C normal, 1: C vnni\n");
  printf("    PREFETCH: nopf (none), AL2\n");
  printf("    BRGEMM/SPMM: nobr, addrbr, offsbr, strdbr, spmm\n");
  printf("    BRsize: 1 - N (or sparsity factor for spmm)\n");
  printf("    BRunroll: 0/1\n");
  printf("    #repetitions\n");
  printf("    tile configuration: 1 - external, 0 - internal\n");
#if defined(USE_GEMM_EXT_FRONTEND)
  printf("    post_gemm_binary: 0 - none, 1 - colbias_add\n");
  printf("    post_gemm_unary: 0 - none, 1 - relu_nobitmask, 2 - relu_bitmask, 3 - sigmoid \n");
#endif
  printf("\n\n");
  printf("2. Usage (dense*dense=dense, performance only option available):\n");
  printf("    A Precision (I8, U8, I16, BF8, HF8, BF16, F32, F64)\n");
  printf("    B Precision (I8, U8, I16, BF8, HF8, BF16, F32, F64)\n");
  printf("    Compute Precision (I32, F32, F64)\n");
  printf("    C Precision (I32, BF8, HF8, BF16, F32, F64)\n");
  printf("    filename with space-sperated sizes (M N K LDA LDB LDC)\n");
  printf("    alpha: 1\n");
  printf("    beta: 0 or 1\n");
  printf("    0: unaligned A, otherwise aligned\n");
  printf("    0: unaligned C, otherwise aligned\n");
  printf("    0: A normal, 1: A trans\n");
  printf("    0: B normal, 1: B trans\n");
  printf("    0: A normal, 1: A vnni\n");
  printf("    0: B normal, 1: B vnni\n");
  printf("    0: C normal, 1: C vnni\n");
  printf("    BRGEMM/SPMM: nobr, addrbr, offsbr, strdbr, spmm\n");
  printf("    BRsize: 1 - N (or sparsity factor for spmm)\n");
  printf("    BRunroll: 0/1\n");
  printf("    #repetitions\n");
  printf("    0: no check, otherwise: run check\n");
  printf("    tile configuration: 1 - external, 0 - internal\n");
#if defined(USE_GEMM_EXT_FRONTEND)
  printf("    post_gemm_binary: 0 - none, 1 - colbias_add\n");
  printf("    post_gemm_unary: 0 - none, 1 - relu_nobitmask, 2 - relu_bitmask, 3 - sigmoid \n");
#endif
  printf("\n\n");
  printf("3. Usage (performance mode, cases from stdin, see perf_main): perf\n");
  printf("\n\n");
}

int main(int argc, char* argv []) {
  char* l_a_dt = NULL;
  char* l_b_dt = NULL;
  char* l_comp_dt = NULL;
  char* l_c_dt = NULL;
  libxsmm_datatype l_dtype_a = LIBXSMM_DATATYPE_UNSUPPORTED;
  libxsmm_datatype l_dtype_b = LIBXSMM_DATATYPE_UNSUPPORTED;
  libxsmm_datatype l_dtype_c = LIBXSMM_DATATYPE_UNSUPPORTED;
  libxsmm_datatype l_dtype_comp = LIBXSMM_DATATYPE_UNSUPPORTED;
  libxsmm_blasint l_lda = 0, l_ldb = 0, l_ldc = 0;
  /* LDs as given on the command line / test file (-1/-2 select dynld) */
  libxsmm_blasint l_lda_in = 0, l_ldb_in = 0, l_ldc_in = 0;
  libxsmm_blasint l_m = 0, l_n = 0, l_k = 0;
  int l_aligned_a = 0;
  int l_aligned_c = 0;
  int l_trans_a = 0;
  int l_trans_b = 0;
  int l_vnni_a = 0;
  int l_vnni_b = 0;
  int l_vnni_c = 0;
  double l_alpha = 0;
  double l_beta = 0;
  int l_br = 1;
  int l_br_type = 0;
  int l_br_unroll = 0;
  double l_runtime_libxsmm = 0;
  int l_file_input = 0;
  char* l_file_name = NULL;
  FILE *l_file_handle = NULL;
  int l_run_check = 0;
  double l_total_max_error = 0.0;
  double l_total_max_error_bitmask = 0.0;
  double l_total_max_error_scales = 0.0;
  int l_exact_len = 1;
  int l_tc_config = 0;
  int l_reps;
  int l_binary_postop = OP_NONE;
  int l_unary_postop = OP_NONE;
  libxsmm_gemm_prefetch_type l_prefetch = LIBXSMM_GEMM_PREFETCH_NONE;
  gemm_def l_gemm_def;
  int l_n_threads = 1;
  unsigned int l_keep_going = 0;
  unsigned int l_retry_case = 0;
  /* A = 0: C is only (beta*C +) bias and must match the reference exactly, e.g. no premature rounding */
  const char *const l_env_zero_a = getenv("GEMM_KERNEL_ZERO_A");
  const int l_zero_a = ( (NULL != l_env_zero_a) && ('\0' != *l_env_zero_a) && ('0' != *l_env_zero_a) ) ? 1 : 0;
  /* F16 accumulation (libxsmm_generator_gemm_f16_acc) must match the reference exactly (e.g. a single chain per element) */
  const char *const l_env_exact = getenv("GEMM_KERNEL_EXACT");
  const int l_exact_f16 = ( (NULL != l_env_exact) && ('\0' != *l_env_exact) && ('0' != *l_env_exact) ) ? 1 : 0;
  /* datatype of the binary post-op D (default: C's), and D as a full matrix instead of a column broadcast */
  const char *const l_env_bias_type = getenv("GEMM_KERNEL_BIAS_TYPE");
  const char *const l_env_bias_full = getenv("GEMM_KERNEL_BIAS_FULL");
  const unsigned int l_bias_full = ( (NULL != l_env_bias_full) && ('\0' != *l_env_bias_full) && ('0' != *l_env_bias_full) ) ? 1 : 0;
  const char *const l_env_store_cp = getenv("GEMM_KERNEL_STORE_CP");
  const unsigned int l_store_cp = ( (NULL != l_env_store_cp) && ('\0' != *l_env_store_cp) && ('0' != *l_env_store_cp) ) ? 1 : 0;
  /* ReLU bitmask stride from M instead of ldc (ldcp independent of a padded C) */
  const char *const l_env_mask_ld_m = getenv("GEMM_KERNEL_MASK_LD_M");
  const int l_mask_ld_m = ( (NULL != l_env_mask_ld_m) && ('\0' != *l_env_mask_ld_m) && ('0' != *l_env_mask_ld_m) ) ? 1 : 0;
  float l_spfrac = 0.4f;
  int l_divider = 32;
  double l_dtype_a_size = 0.0;
  double l_dtype_b_size = 0.0;
  double l_dtype_c_size = 0.0;

# if defined(__APPLE__) && defined(__arm64__)
#  if 1
  pthread_set_qos_class_self_np( QOS_CLASS_USER_INTERACTIVE, 0 );
#  else
  pthread_set_qos_class_self_np( QOS_CLASS_BACKGROUND, 0 );
#  endif
# endif
  l_divider = 32;

  g_argc = argc;
  g_argv = argv;

  if ( 2 == argc && 0 == strcmp( "perf", argv[1] ) ) {
    int (*volatile l_perf)(void) = perf_main; /* call via volatile pointer: not inlined into this frame */
#if !defined(__cplusplus) && !defined(_MSC_VER) && !defined(__STDC_NO_VLA__)
    /* the stack starts at the same offset within a page in every run (ASLR, environment size) */
    char l_probe;
    volatile char l_pad[(((size_t)&l_probe) & 4095) + 64];
    l_pad[0] = 0;
    return l_perf() + l_pad[0];
#else
    return l_perf();
#endif
  }

  l_gemm_def.is_Ai4Bf16_gemm = 0;
  l_gemm_def.is_Ai4Bi8_gemm = 0;
  l_gemm_def.is_Ai2Bi8_gemm = 0;
  l_gemm_def.is_Ai1Bi8_gemm = 0;
  l_gemm_def.is_Amxfp4Bbf16_gemm = 0;
  l_gemm_def.is_Amxfp4Bfp32_gemm = 0;
  l_gemm_def.is_Amxfp4Bi8_gemm = 0;
  l_gemm_def.is_Anvfp4Bbf16_gemm = 0;
  l_gemm_def.is_Amxhf8Bbf16_gemm = 0;
  l_gemm_def.is_Amxbf8Bmxbf8_gemm = 0;
  l_gemm_def.is_Amxhf8Bmxhf8_gemm = 0;
  l_gemm_def.is_Amxint8Bmxint8_gemm = 0;
  l_gemm_def.is_Amxfp4Bmxfp4_gemm = 0;
  l_gemm_def.is_Anvfp4Bnvfp4_gemm = 0;
  l_gemm_def.is_Afmxfp4Bfmxfp4_gemm = 0;
  l_gemm_def.is_Amxint4Bmxint4_gemm = 0;
  l_gemm_def.is_Afmxint4Bfmxint4_gemm = 0;
  l_gemm_def.is_Amxhf6Bmxhf6_gemm = 0;
  l_gemm_def.is_Amxbf6Bmxbf6_gemm = 0;
  l_gemm_def.is_Abf8Bbf16_gemm = 0;
  l_gemm_def.is_Abf8Bf16_gemm = 0;
  l_gemm_def.is_Ahf8Bbf16_gemm = 0;
  l_gemm_def.is_dynld = 0;
  l_gemm_def.is_Cmxfp4 = 0;
  l_gemm_def.is_Cmxbf8 = 0;
  l_gemm_def.scf_c_u8 = NULL;
  l_gemm_def.is_Abf32Bbf32_gemm = 0;
  /* check argument count for a valid range */
  if ( argc == 25 || argc == 26 || argc == 27 || argc == 28 ) {
    /* datatypes */
    l_a_dt = argv[1];
    l_b_dt = argv[2];
    l_comp_dt = argv[3];
    l_c_dt = argv[4];
    l_gemm_def.fuse_zpt_sub = 0;
    if (strcmp(argv[1], "I4") == 0) {
      l_dtype_a_size = 0.5;
      l_gemm_def.is_Ai4Bf16_gemm = 1;
      l_dtype_a    = LIBXSMM_DATATYPE_I8;
      l_gemm_def.fuse_zpt_sub = 1;
    } else if (strcmp(argv[1], "U4") == 0) {
      l_dtype_a_size = 0.5;
      if (strcmp(argv[2], "F16") == 0) {
        l_gemm_def.is_Ai4Bf16_gemm = 1;
        l_dtype_a    = LIBXSMM_DATATYPE_U8;
      }
      if (strcmp(argv[2], "U8") == 0) {
        l_gemm_def.is_Ai4Bi8_gemm = 1;
        l_dtype_a    = LIBXSMM_DATATYPE_I8;
      }
      l_gemm_def.fuse_zpt_sub = 1;
    } else if (strcmp(argv[1], "I2") == 0) {
      if (strcmp(argv[2], "U8") == 0 || strcmp(argv[2], "I8") == 0) {
        l_gemm_def.is_Ai2Bi8_gemm = 1;
        l_dtype_a    = LIBXSMM_DATATYPE_I8;
      }
    } else if (strcmp(argv[1], "I1") == 0) {
      if (strcmp(argv[2], "U8") == 0 || strcmp(argv[2], "I8") == 0) {
        l_gemm_def.is_Ai1Bi8_gemm = 1;
        l_dtype_a    = LIBXSMM_DATATYPE_I8;
      }
    } else if ((strcmp(argv[1], "MXFP4") == 0 || strcmp(argv[1], "MXFP4_VIA_MXFP8") == 0) && strcmp(argv[1], argv[2]) == 0) {
      l_dtype_a_size = 1;
      l_gemm_def.is_Amxfp4Bmxfp4_gemm = 1;
      l_dtype_a    = LIBXSMM_DATATYPE_MXFP4X2;
      l_dtype_b    = LIBXSMM_DATATYPE_MXFP4X2;
    } else if ((strcmp(argv[1], "NVFP4") == 0) && strcmp(argv[1], argv[2]) == 0) {
      l_dtype_a_size = 1;
      l_gemm_def.is_Anvfp4Bnvfp4_gemm = 1;
      l_dtype_a    = LIBXSMM_DATATYPE_NVFP4X2;
    } else if ((strcmp(argv[1], "FMXFP4") == 0) && strcmp(argv[1], argv[2]) == 0) {
      l_dtype_a_size = 1;
      l_gemm_def.is_Afmxfp4Bfmxfp4_gemm = 1;
      l_dtype_a    = LIBXSMM_DATATYPE_FMXFP4X2;
    } else if ((strcmp(argv[1], "MXINT4") == 0 || strcmp(argv[1], "MXUINT4") == 0) &&
               (strcmp(argv[2], "MXINT4") == 0 || strcmp(argv[2], "MXUINT4") == 0)) {
      l_dtype_a_size = 1;
      l_gemm_def.is_Amxint4Bmxint4_gemm = 1;
      l_dtype_a    = (strcmp(argv[1], "MXINT4") == 0) ? LIBXSMM_DATATYPE_MXINT4X2 : LIBXSMM_DATATYPE_MXUINT4X2;
    } else if ((strcmp(argv[1], "FMXINT4") == 0 || strcmp(argv[1], "FMXUINT4") == 0) &&
               (strcmp(argv[2], "FMXINT4") == 0 || strcmp(argv[2], "FMXUINT4") == 0)) {
      l_dtype_a_size = 1;
      l_gemm_def.is_Afmxint4Bfmxint4_gemm = 1;
      l_dtype_a    = (strcmp(argv[1], "FMXINT4") == 0) ? LIBXSMM_DATATYPE_FMXINT4X2 : LIBXSMM_DATATYPE_FMXUINT4X2;
    } else if (strcmp(argv[1], "NVFP4") == 0 && strcmp(argv[2], "BF16") == 0) {
      l_dtype_a_size = 0.5625;
      l_gemm_def.is_Anvfp4Bbf16_gemm = 1;
      l_dtype_a    = LIBXSMM_DATATYPE_I8;
    } else if (strcmp(argv[1], "MXHF8") == 0 && strcmp(argv[2], "BF16") == 0) {
      l_dtype_a_size = 1.03125;
      l_gemm_def.is_Amxhf8Bbf16_gemm = 1;
      l_dtype_a    = LIBXSMM_DATATYPE_I8;
    } else if (strcmp(argv[1], "MXFP4") == 0) {
      l_dtype_a_size = 0.53125;
      if (strcmp(argv[2], "BF16") == 0) {
        l_gemm_def.is_Amxfp4Bbf16_gemm = 1;
        l_dtype_a    = LIBXSMM_DATATYPE_I8;
      }
      if (strcmp(argv[2], "F32") == 0) {
        l_gemm_def.is_Amxfp4Bfp32_gemm = 1;
        l_dtype_a    = LIBXSMM_DATATYPE_I8;
      }
      if (strcmp(argv[2], "I8") == 0) {
        l_gemm_def.is_Amxfp4Bi8_gemm = 1;
        l_dtype_a    = LIBXSMM_DATATYPE_I8;
      }
    } else if (strcmp(argv[1], "BF8") == 0 && strcmp(argv[2], "BF16") == 0) {
      l_dtype_a_size = 1;
      l_gemm_def.is_Abf8Bbf16_gemm = 1;
      l_dtype_a    = LIBXSMM_DATATYPE_BF16;
    } else if (strcmp(argv[1], "BF8") == 0 && strcmp(argv[2], "F16") == 0 && atoi(argv[17]) > 0) {
      l_dtype_a_size = 1;
      l_gemm_def.is_Abf8Bf16_gemm = 1;
      l_dtype_a    = LIBXSMM_DATATYPE_F16;
    } else if (strcmp(argv[1], "HF8") == 0 && strcmp(argv[2], "BF16") == 0) {
      l_dtype_a_size = 1;
      l_gemm_def.is_Ahf8Bbf16_gemm = 1;
      l_dtype_a    = LIBXSMM_DATATYPE_BF16;
    } else if (strcmp(argv[1], "BF32") == 0 && strcmp(argv[2], "BF32") == 0) {
      l_gemm_def.is_Abf32Bbf32_gemm = 1;
      l_dtype_a    = LIBXSMM_DATATYPE_BF32;
      l_dtype_a_size = (double)(LIBXSMM_TYPESIZE(LIBXSMM_DATATYPE_BF32));
    } else {
      l_dtype_a    = char_to_libxsmm_datatype( l_a_dt );
      l_dtype_a_size = (double)(LIBXSMM_TYPESIZE(l_dtype_a));
    }
    if ((strcmp(argv[1], "MXBF8") == 0) && strcmp(argv[1], argv[2]) == 0) {
      l_gemm_def.is_Amxbf8Bmxbf8_gemm = 1;
      l_dtype_a    = LIBXSMM_DATATYPE_MXBF8;
      l_dtype_b    = LIBXSMM_DATATYPE_MXBF8;
    }
    if ((strcmp(argv[1], "MXHF8") == 0) && strcmp(argv[1], argv[2]) == 0) {
      l_gemm_def.is_Amxhf8Bmxhf8_gemm = 1;
      l_dtype_a    = LIBXSMM_DATATYPE_MXHF8;
      l_dtype_b    = LIBXSMM_DATATYPE_MXHF8;
    }
    if ((strcmp(argv[1], "MXFP4") == 0 || strcmp(argv[1], "MXFP4_VIA_MXFP8") == 0) && strcmp(argv[1], argv[2]) == 0) {
      l_gemm_def.is_Amxfp4Bmxfp4_gemm = 1;
      l_dtype_a    = LIBXSMM_DATATYPE_MXFP4X2;
      l_dtype_b    = LIBXSMM_DATATYPE_MXFP4X2;
    }
    if ((strcmp(argv[1], "NVFP4") == 0) && strcmp(argv[1], argv[2]) == 0) {
      l_gemm_def.is_Anvfp4Bnvfp4_gemm = 1;
      l_dtype_a    = LIBXSMM_DATATYPE_NVFP4X2;
      l_dtype_b    = LIBXSMM_DATATYPE_NVFP4X2;
    }
    if ((strcmp(argv[1], "MXHF6") == 0) && strcmp(argv[1], argv[2]) == 0) {
      l_gemm_def.is_Amxhf6Bmxhf6_gemm = 1;
      l_dtype_a    = LIBXSMM_DATATYPE_MXHF6;
      l_dtype_b    = LIBXSMM_DATATYPE_MXHF6;
    }
    if ((strcmp(argv[1], "MXBF6") == 0) && strcmp(argv[1], argv[2]) == 0) {
      l_gemm_def.is_Amxbf6Bmxbf6_gemm = 1;
      l_dtype_a    = LIBXSMM_DATATYPE_MXBF6;
      l_dtype_b    = LIBXSMM_DATATYPE_MXBF6;
    }
    if (l_gemm_def.is_Abf32Bbf32_gemm) {
      l_dtype_b = LIBXSMM_DATATYPE_BF32;
    } else if (l_gemm_def.is_Amxbf8Bmxbf8_gemm){
      l_dtype_b = LIBXSMM_DATATYPE_MXBF8;
    } else if (l_gemm_def.is_Amxhf8Bmxhf8_gemm){
      l_dtype_b = LIBXSMM_DATATYPE_MXHF8;
    } else if (l_gemm_def.is_Amxfp4Bmxfp4_gemm) {
      l_dtype_b = LIBXSMM_DATATYPE_MXFP4X2;
    } else if (l_gemm_def.is_Anvfp4Bnvfp4_gemm) {
      l_dtype_b = LIBXSMM_DATATYPE_NVFP4X2;
    } else if (l_gemm_def.is_Afmxfp4Bfmxfp4_gemm) {
      l_dtype_b = LIBXSMM_DATATYPE_FMXFP4X2;
    } else if (l_gemm_def.is_Amxint4Bmxint4_gemm) {
      l_dtype_b = (strcmp(argv[2], "MXINT4") == 0) ? LIBXSMM_DATATYPE_MXINT4X2 : LIBXSMM_DATATYPE_MXUINT4X2;
    } else if (l_gemm_def.is_Afmxint4Bfmxint4_gemm) {
      l_dtype_b = (strcmp(argv[2], "FMXINT4") == 0) ? LIBXSMM_DATATYPE_FMXINT4X2 : LIBXSMM_DATATYPE_FMXUINT4X2;
    } else if (l_gemm_def.is_Amxhf6Bmxhf6_gemm) {
      l_dtype_b = LIBXSMM_DATATYPE_MXHF6;
    } else if (l_gemm_def.is_Amxbf6Bmxbf6_gemm) {
      l_dtype_b = LIBXSMM_DATATYPE_MXBF6;
    } else {
      l_dtype_b    = char_to_libxsmm_datatype( l_b_dt );
    }
    l_dtype_comp = char_to_libxsmm_datatype( l_comp_dt );
    if (l_gemm_def.is_Amxfp4Bmxfp4_gemm > 0 && strcmp(l_c_dt, "MXFP4") == 0) {
      l_gemm_def.is_Cmxfp4 = 1;
      l_dtype_c = LIBXSMM_DATATYPE_F32;
    } else if (l_gemm_def.is_Amxbf8Bmxbf8_gemm > 0 && strcmp(l_c_dt, "MXBF8") == 0) {
      l_gemm_def.is_Cmxbf8 = 1;
      l_dtype_c = LIBXSMM_DATATYPE_F32;
    } else {
      l_dtype_c    = char_to_libxsmm_datatype( l_c_dt );
    }
    /* mixed MXFP6: A and B use different FP6 flavors (MXBF6=e3m2, MXHF6=e2m3). Flag one
       MXFP6 harness path (flavor-agnostic for sizing/scales) and keep per-operand dtypes
       so the JIT descriptor and the golden reference decode each operand correctly. */
    if ( ((strcmp(argv[1], "MXBF6") == 0) || (strcmp(argv[1], "MXHF6") == 0)) &&
         ((strcmp(argv[2], "MXBF6") == 0) || (strcmp(argv[2], "MXHF6") == 0)) &&
         (strcmp(argv[1], argv[2]) != 0) ) {
      l_dtype_a = (strcmp(argv[1], "MXBF6") == 0) ? LIBXSMM_DATATYPE_MXBF6 : LIBXSMM_DATATYPE_MXHF6;
      l_dtype_b = (strcmp(argv[2], "MXBF6") == 0) ? LIBXSMM_DATATYPE_MXBF6 : LIBXSMM_DATATYPE_MXHF6;
      l_gemm_def.is_Amxbf6Bmxbf6_gemm = (l_dtype_a == LIBXSMM_DATATYPE_MXBF6) ? 1 : 0;
      l_gemm_def.is_Amxhf6Bmxhf6_gemm = (l_dtype_a == LIBXSMM_DATATYPE_MXHF6) ? 1 : 0;
    }
    /* mixed MXFP8: A and B use different FP8 flavors (MXBF8=e5m2, MXHF8=e4m3). Flag one
       MXFP8 harness path based on A's flavor (scales/sizing are flavor-agnostic) and keep
       per-operand dtypes so the JIT descriptor and golden reference decode each operand. */
    if ( ((strcmp(argv[1], "MXBF8") == 0) || (strcmp(argv[1], "MXHF8") == 0)) &&
         ((strcmp(argv[2], "MXBF8") == 0) || (strcmp(argv[2], "MXHF8") == 0)) &&
         (strcmp(argv[1], argv[2]) != 0) ) {
      l_dtype_a = (strcmp(argv[1], "MXBF8") == 0) ? LIBXSMM_DATATYPE_MXBF8 : LIBXSMM_DATATYPE_MXHF8;
      l_dtype_b = (strcmp(argv[2], "MXBF8") == 0) ? LIBXSMM_DATATYPE_MXBF8 : LIBXSMM_DATATYPE_MXHF8;
      l_gemm_def.is_Amxbf8Bmxbf8_gemm = (l_dtype_a == LIBXSMM_DATATYPE_MXBF8) ? 1 : 0;
      l_gemm_def.is_Amxhf8Bmxhf8_gemm = (l_dtype_a == LIBXSMM_DATATYPE_MXHF8) ? 1 : 0;
    }
    /* MXINT8/MXUINT8: MX-scaled int8 A and B (8-bit, VNNI4, E8M0 block scales as MXFP8) */
    if ( ((strcmp(argv[1], "MXINT8") == 0) || (strcmp(argv[1], "MXUINT8") == 0)) &&
         ((strcmp(argv[2], "MXINT8") == 0) || (strcmp(argv[2], "MXUINT8") == 0)) ) {
      l_dtype_a = (strcmp(argv[1], "MXINT8") == 0) ? LIBXSMM_DATATYPE_MXINT8 : LIBXSMM_DATATYPE_MXUINT8;
      l_dtype_b = (strcmp(argv[2], "MXINT8") == 0) ? LIBXSMM_DATATYPE_MXINT8 : LIBXSMM_DATATYPE_MXUINT8;
      l_gemm_def.is_Amxint8Bmxint8_gemm = 1;
    }
    l_dtype_b_size = (double)(LIBXSMM_TYPESIZE(l_dtype_b));
    l_dtype_c_size = (double)(LIBXSMM_TYPESIZE(l_dtype_c));

    /* setting vlaues to avoid diff by zero */
    l_dtype_a_size = ( l_dtype_a_size == 0.0 ) ? 1.0 : l_dtype_a_size;
    l_dtype_b_size = ( l_dtype_b_size == 0.0 ) ? 1.0 : l_dtype_b_size;
    l_dtype_c_size = ( l_dtype_c_size == 0.0 ) ? 1.0 : l_dtype_c_size;

    /* xgemm sizes */
    l_m = atoi(argv[5]);
    l_n = atoi(argv[6]);
    l_k = atoi(argv[7]);
    l_lda = atoi(argv[8]);
    l_ldb = atoi(argv[9]);
    l_ldc = atoi(argv[10]);

    /* some sugar */
    l_alpha = atof(argv[11]);
    l_beta = atof(argv[12]);
    l_aligned_a = atoi(argv[13]);
    l_aligned_c = atoi(argv[14]);
    l_trans_a = atoi(argv[15]);
    l_trans_b = atoi(argv[16]);
    l_vnni_a = atoi(argv[17]);
    l_vnni_b = atoi(argv[18]);
    l_vnni_c = atoi(argv[19]);

    /* set value of prefetch flag */
    if (strcmp("nopf", argv[20]) == 0) {
      l_prefetch = LIBXSMM_GEMM_PREFETCH_NONE;
    }
    else if (strcmp("AL2", argv[20]) == 0) {
      l_prefetch = LIBXSMM_GEMM_PREFETCH_AL2;
    }
    else {
      print_help();
      return EXIT_FAILURE;
    }

    if (strcmp("nobr", argv[21]) == 0) {
      l_br_type = 0;
    }
    else if (strcmp("addrbr", argv[21]) == 0) {
      l_br_type = 1;
    }
    else if (strcmp("offsbr", argv[21]) == 0) {
      l_br_type = 2;
    }
    else if (strcmp("strdbr", argv[21]) == 0) {
      l_br_type = 3;
    }
    else if (strcmp("spmm", argv[21]) == 0) {
      l_br_type = 4;
    }
    else {
      print_help();
      return EXIT_FAILURE;
    }

    /* arch specific stuff */
    if (l_br_type == 4) {
      l_spfrac = (float)atof(argv[22]);
    } else {
      l_br = atoi(argv[22]);
    }
    l_br_unroll = atoi(argv[23]);
    l_reps = atoi(argv[24]);

    /* optional flags */
    if ( argc >= 26 ) {
      l_tc_config = atoi(argv[25]);
    } else {
      l_tc_config = 0;
    }
    if ( argc >= 27 ) {
      l_binary_postop = atoi(argv[26]);
    }
    if ( argc >= 28 ) {
      l_unary_postop = atoi(argv[27]);
    }

    l_file_input = 0;
    l_run_check = 1;
  } else if ( argc == 20 || argc == 21 || argc == 22 || argc == 23 ) {
    l_file_input = 1;
    /* datatypes */
    l_a_dt = argv[1];
    l_b_dt = argv[2];
    l_comp_dt = argv[3];
    l_c_dt = argv[4];
    l_gemm_def.fuse_zpt_sub = 0;
    if (strcmp(argv[1], "I4") == 0) {
      l_gemm_def.is_Ai4Bf16_gemm = 1;
      l_dtype_a    = LIBXSMM_DATATYPE_I8;
      l_gemm_def.fuse_zpt_sub = 1;
    } else if (strcmp(argv[1], "U4") == 0) {
      if (strcmp(argv[2], "F16") == 0) {
        l_gemm_def.is_Ai4Bf16_gemm = 1;
        l_dtype_a    = LIBXSMM_DATATYPE_U8;
      }
      if (strcmp(argv[2], "U8") == 0) {
        l_gemm_def.is_Ai4Bi8_gemm = 1;
        l_dtype_a    = LIBXSMM_DATATYPE_I8;
      }
      l_gemm_def.fuse_zpt_sub = 1;
    } else if (strcmp(argv[1], "I2") == 0) {
      if (strcmp(argv[2], "U8") == 0 || strcmp(argv[2], "I8") == 0 ) {
        l_gemm_def.is_Ai2Bi8_gemm = 1;
        l_dtype_a    = LIBXSMM_DATATYPE_I8;
      }
    } else if (strcmp(argv[1], "I1") == 0) {
      if (strcmp(argv[2], "U8") == 0 || strcmp(argv[2], "I8") == 0) {
        l_gemm_def.is_Ai1Bi8_gemm = 1;
        l_dtype_a    = LIBXSMM_DATATYPE_I8;
      }
    }  else if ((strcmp(argv[1], "MXFP4") == 0 || strcmp(argv[1], "MXFP4_VIA_MXFP8") == 0) && strcmp(argv[1], argv[2]) == 0) {
      l_gemm_def.is_Amxfp4Bmxfp4_gemm = 1;
      l_dtype_a    = LIBXSMM_DATATYPE_MXFP4X2;
      l_dtype_b    = LIBXSMM_DATATYPE_MXFP4X2;
    }  else if ((strcmp(argv[1], "NVFP4") == 0) && strcmp(argv[1], argv[2]) == 0) {
      l_gemm_def.is_Anvfp4Bnvfp4_gemm = 1;
      l_dtype_a    = LIBXSMM_DATATYPE_NVFP4X2;
    }  else if ((strcmp(argv[1], "FMXFP4") == 0) && strcmp(argv[1], argv[2]) == 0) {
      l_gemm_def.is_Afmxfp4Bfmxfp4_gemm = 1;
      l_dtype_a    = LIBXSMM_DATATYPE_FMXFP4X2;
    } else if ((strcmp(argv[1], "MXINT4") == 0 || strcmp(argv[1], "MXUINT4") == 0) &&
               (strcmp(argv[2], "MXINT4") == 0 || strcmp(argv[2], "MXUINT4") == 0)) {
      l_gemm_def.is_Amxint4Bmxint4_gemm = 1;
      l_dtype_a    = (strcmp(argv[1], "MXINT4") == 0) ? LIBXSMM_DATATYPE_MXINT4X2 : LIBXSMM_DATATYPE_MXUINT4X2;
    } else if ((strcmp(argv[1], "FMXINT4") == 0 || strcmp(argv[1], "FMXUINT4") == 0) &&
               (strcmp(argv[2], "FMXINT4") == 0 || strcmp(argv[2], "FMXUINT4") == 0)) {
      l_gemm_def.is_Afmxint4Bfmxint4_gemm = 1;
      l_dtype_a    = (strcmp(argv[1], "FMXINT4") == 0) ? LIBXSMM_DATATYPE_FMXINT4X2 : LIBXSMM_DATATYPE_FMXUINT4X2;
    } else if (strcmp(argv[1], "NVFP4") == 0 && strcmp(argv[2], "BF16") == 0) {
      l_gemm_def.is_Anvfp4Bbf16_gemm = 1;
      l_dtype_a    = LIBXSMM_DATATYPE_I8;
    } else if (strcmp(argv[1], "MXHF8") == 0 && strcmp(argv[2], "BF16") == 0) {
      l_gemm_def.is_Amxhf8Bbf16_gemm = 1;
      l_dtype_a    = LIBXSMM_DATATYPE_I8;
    } else if (strcmp(argv[1], "MXFP4") == 0) {
      if (strcmp(argv[2], "BF16") == 0) {
        l_gemm_def.is_Amxfp4Bbf16_gemm = 1;
        l_dtype_a    = LIBXSMM_DATATYPE_I8;
      }
      if (strcmp(argv[2], "F32") == 0) {
        l_gemm_def.is_Amxfp4Bfp32_gemm = 1;
        l_dtype_a    = LIBXSMM_DATATYPE_I8;
      }
      if (strcmp(argv[2], "I8") == 0) {
        l_gemm_def.is_Amxfp4Bi8_gemm = 1;
        l_dtype_a    = LIBXSMM_DATATYPE_I8;
      }
    } else if (strcmp(argv[1], "BF8") == 0 && strcmp(argv[2], "BF16") == 0) {
      l_gemm_def.is_Abf8Bbf16_gemm = 1;
      l_dtype_a    = LIBXSMM_DATATYPE_BF16;
    } else if (strcmp(argv[1], "BF8") == 0 && strcmp(argv[2], "F16") == 0 && atoi(argv[12]) > 0) {
      l_gemm_def.is_Abf8Bf16_gemm = 1;
      l_dtype_a    = LIBXSMM_DATATYPE_F16;
    } else if (strcmp(argv[1], "HF8") == 0 && strcmp(argv[2], "BF16") == 0) {
      l_gemm_def.is_Ahf8Bbf16_gemm = 1;
      l_dtype_a    = LIBXSMM_DATATYPE_BF16;
    } else if (strcmp(argv[1], "BF32") == 0 && strcmp(argv[2], "BF32") == 0) {
      l_gemm_def.is_Abf32Bbf32_gemm = 1;
      l_dtype_a    = LIBXSMM_DATATYPE_BF32;
    } else {
      l_dtype_a    = char_to_libxsmm_datatype( l_a_dt );
    }
    if ((strcmp(argv[1], "MXBF8") == 0) && strcmp(argv[1], argv[2]) == 0) {
      l_gemm_def.is_Amxbf8Bmxbf8_gemm = 1;
      l_dtype_a    = LIBXSMM_DATATYPE_MXBF8;
      l_dtype_b    = LIBXSMM_DATATYPE_MXBF8;
    }
    if ((strcmp(argv[1], "MXHF8") == 0) && strcmp(argv[1], argv[2]) == 0) {
      l_gemm_def.is_Amxhf8Bmxhf8_gemm = 1;
      l_dtype_a    = LIBXSMM_DATATYPE_MXHF8;
      l_dtype_b    = LIBXSMM_DATATYPE_MXHF8;
    }
    if ((strcmp(argv[1], "MXFP4") == 0 || strcmp(argv[1], "MXFP4_VIA_MXFP8") == 0) && strcmp(argv[1], argv[2]) == 0) {
      l_gemm_def.is_Amxfp4Bmxfp4_gemm = 1;
      l_dtype_a    = LIBXSMM_DATATYPE_MXFP4X2;
      l_dtype_b    = LIBXSMM_DATATYPE_MXFP4X2;
    }
    if ((strcmp(argv[1], "NVFP4") == 0) && strcmp(argv[1], argv[2]) == 0) {
      l_gemm_def.is_Anvfp4Bnvfp4_gemm = 1;
      l_dtype_a    = LIBXSMM_DATATYPE_NVFP4X2;
      l_dtype_b    = LIBXSMM_DATATYPE_NVFP4X2;
    }
    if ((strcmp(argv[1], "MXHF6") == 0) && strcmp(argv[1], argv[2]) == 0) {
      l_gemm_def.is_Amxhf6Bmxhf6_gemm = 1;
      l_dtype_a    = LIBXSMM_DATATYPE_MXHF6;
      l_dtype_b    = LIBXSMM_DATATYPE_MXHF6;
    }
    if ((strcmp(argv[1], "MXBF6") == 0) && strcmp(argv[1], argv[2]) == 0) {
      l_gemm_def.is_Amxbf6Bmxbf6_gemm = 1;
      l_dtype_a    = LIBXSMM_DATATYPE_MXBF6;
      l_dtype_b    = LIBXSMM_DATATYPE_MXBF6;
    }
    if (l_gemm_def.is_Abf32Bbf32_gemm) {
      l_dtype_b = LIBXSMM_DATATYPE_BF32;
    } else if (l_gemm_def.is_Amxbf8Bmxbf8_gemm) {
      l_dtype_b = LIBXSMM_DATATYPE_MXBF8;
    } else if (l_gemm_def.is_Amxhf8Bmxhf8_gemm) {
      l_dtype_b = LIBXSMM_DATATYPE_MXHF8;
    } else if (l_gemm_def.is_Amxfp4Bmxfp4_gemm) {
      l_dtype_b = LIBXSMM_DATATYPE_MXFP4X2;
    } else if (l_gemm_def.is_Anvfp4Bnvfp4_gemm) {
      l_dtype_b = LIBXSMM_DATATYPE_NVFP4X2;
    } else if (l_gemm_def.is_Afmxfp4Bfmxfp4_gemm) {
      l_dtype_b = LIBXSMM_DATATYPE_FMXFP4X2;
    } else if (l_gemm_def.is_Amxint4Bmxint4_gemm) {
      l_dtype_b = (strcmp(argv[2], "MXINT4") == 0) ? LIBXSMM_DATATYPE_MXINT4X2 : LIBXSMM_DATATYPE_MXUINT4X2;
    } else if (l_gemm_def.is_Afmxint4Bfmxint4_gemm) {
      l_dtype_b = (strcmp(argv[2], "FMXINT4") == 0) ? LIBXSMM_DATATYPE_FMXINT4X2 : LIBXSMM_DATATYPE_FMXUINT4X2;
    } else if (l_gemm_def.is_Amxhf6Bmxhf6_gemm) {
      l_dtype_b = LIBXSMM_DATATYPE_MXHF6;
    } else if (l_gemm_def.is_Amxbf6Bmxbf6_gemm) {
      l_dtype_b = LIBXSMM_DATATYPE_MXBF6;
    } else {
      l_dtype_b    = char_to_libxsmm_datatype( l_b_dt );
    }
    l_dtype_comp = char_to_libxsmm_datatype( l_comp_dt );
    if (l_gemm_def.is_Amxfp4Bmxfp4_gemm > 0 && strcmp(l_c_dt, "MXFP4") == 0) {
      l_gemm_def.is_Cmxfp4 = 1;
      l_dtype_c = LIBXSMM_DATATYPE_F32;
    } else if (l_gemm_def.is_Amxbf8Bmxbf8_gemm > 0 && strcmp(l_c_dt, "MXBF8") == 0) {
      l_gemm_def.is_Cmxbf8 = 1;
      l_dtype_c = LIBXSMM_DATATYPE_F32;
    } else {
      l_dtype_c    = char_to_libxsmm_datatype( l_c_dt );
    }
    /* mixed MXFP6: A and B use different FP6 flavors (MXBF6=e3m2, MXHF6=e2m3). Flag one
       MXFP6 harness path (flavor-agnostic for sizing/scales) and keep per-operand dtypes
       so the JIT descriptor and the golden reference decode each operand correctly. */
    if ( ((strcmp(argv[1], "MXBF6") == 0) || (strcmp(argv[1], "MXHF6") == 0)) &&
         ((strcmp(argv[2], "MXBF6") == 0) || (strcmp(argv[2], "MXHF6") == 0)) &&
         (strcmp(argv[1], argv[2]) != 0) ) {
      l_dtype_a = (strcmp(argv[1], "MXBF6") == 0) ? LIBXSMM_DATATYPE_MXBF6 : LIBXSMM_DATATYPE_MXHF6;
      l_dtype_b = (strcmp(argv[2], "MXBF6") == 0) ? LIBXSMM_DATATYPE_MXBF6 : LIBXSMM_DATATYPE_MXHF6;
      l_gemm_def.is_Amxbf6Bmxbf6_gemm = (l_dtype_a == LIBXSMM_DATATYPE_MXBF6) ? 1 : 0;
      l_gemm_def.is_Amxhf6Bmxhf6_gemm = (l_dtype_a == LIBXSMM_DATATYPE_MXHF6) ? 1 : 0;
    }
    /* mixed MXFP8: A and B use different FP8 flavors (MXBF8=e5m2, MXHF8=e4m3). Flag one
       MXFP8 harness path based on A's flavor (scales/sizing are flavor-agnostic) and keep
       per-operand dtypes so the JIT descriptor and golden reference decode each operand. */
    if ( ((strcmp(argv[1], "MXBF8") == 0) || (strcmp(argv[1], "MXHF8") == 0)) &&
         ((strcmp(argv[2], "MXBF8") == 0) || (strcmp(argv[2], "MXHF8") == 0)) &&
         (strcmp(argv[1], argv[2]) != 0) ) {
      l_dtype_a = (strcmp(argv[1], "MXBF8") == 0) ? LIBXSMM_DATATYPE_MXBF8 : LIBXSMM_DATATYPE_MXHF8;
      l_dtype_b = (strcmp(argv[2], "MXBF8") == 0) ? LIBXSMM_DATATYPE_MXBF8 : LIBXSMM_DATATYPE_MXHF8;
      l_gemm_def.is_Amxbf8Bmxbf8_gemm = (l_dtype_a == LIBXSMM_DATATYPE_MXBF8) ? 1 : 0;
      l_gemm_def.is_Amxhf8Bmxhf8_gemm = (l_dtype_a == LIBXSMM_DATATYPE_MXHF8) ? 1 : 0;
    }
    /* MXINT8/MXUINT8: MX-scaled int8 A and B (8-bit, VNNI4, E8M0 block scales as MXFP8) */
    if ( ((strcmp(argv[1], "MXINT8") == 0) || (strcmp(argv[1], "MXUINT8") == 0)) &&
         ((strcmp(argv[2], "MXINT8") == 0) || (strcmp(argv[2], "MXUINT8") == 0)) ) {
      l_dtype_a = (strcmp(argv[1], "MXINT8") == 0) ? LIBXSMM_DATATYPE_MXINT8 : LIBXSMM_DATATYPE_MXUINT8;
      l_dtype_b = (strcmp(argv[2], "MXINT8") == 0) ? LIBXSMM_DATATYPE_MXINT8 : LIBXSMM_DATATYPE_MXUINT8;
      l_gemm_def.is_Amxint8Bmxint8_gemm = 1;
    }

    l_file_name = argv[5];
    l_alpha = atof(argv[6]);
    l_beta = atof(argv[7]);
    l_aligned_a = atoi(argv[8]);
    l_aligned_c = atoi(argv[9]);
    l_trans_a = atoi(argv[10]);
    l_trans_b = atoi(argv[11]);
    l_vnni_a = atoi(argv[12]);
    l_vnni_b = atoi(argv[13]);
    l_vnni_c = atoi(argv[14]);

    if (strcmp("nobr", argv[15]) == 0) {
      l_br_type = 0;
    }
    else if (strcmp("addrbr", argv[15]) == 0) {
      l_br_type = 1;
    }
    else if (strcmp("offsbr", argv[15]) == 0) {
      l_br_type = 2;
    }
    else if (strcmp("strdbr", argv[15]) == 0) {
      l_br_type = 3;
    }
    else if (strcmp("spmm", argv[15]) == 0) {
      l_br_type = 4;
    }
    else {
      print_help();
      return EXIT_FAILURE;
    }
    if (l_br_type == 4) {
      l_spfrac = (float)atof(argv[16]);
    } else {
      l_br = atoi(argv[16]);
    }
    l_br_unroll = atoi(argv[17]);
    l_reps = atoi(argv[18]);
    l_run_check = atoi(argv[19]);

    /* optional flags */
    if ( argc >= 21 ) {
      l_tc_config = atoi(argv[20]);
    } else {
      l_tc_config = 0;
    }
    if ( argc >= 22 ) {
      l_binary_postop = atoi(argv[21]);
    }
    if ( argc >= 23 ) {
      l_unary_postop = atoi(argv[22]);
    }

    l_prefetch = LIBXSMM_GEMM_PREFETCH_NONE;
  } else {
    print_help();
    return EXIT_FAILURE;
  }


#ifndef  USE_GEMM_EXT_FRONTEND
  if (l_binary_postop != 0 || l_unary_postop != 0) {
    printf("ERROR: Requested GEMM fusion but the EXT_FRONTEND is NOT used. Exiting...\n");
    return EXIT_FAILURE;
  }
#endif

  { const char* env_arch = getenv("LIBXSMM_TARGET");
    const int is_env_SPR = (
      env_arch == libxsmm_stristr(env_arch, "spr") ||
      env_arch == libxsmm_stristr(env_arch, "amx"));
    int arch_cpuid = libxsmm_cpuid(NULL);

    if ((!is_env_SPR && arch_cpuid < LIBXSMM_X86_AVX512_SPR)
      && (l_tc_config)) {
      printf("Warning: external tile configuration will be ingnored\n");
      l_tc_config = 0;
    }
  }

  l_br = (l_br < 1) ? 1 : l_br;
  l_br = (l_br_type == 0 || l_br_type == 4) ? 1 : l_br;
  l_br_unroll = (l_br_type == 0 || l_br_type == 4) ? 0 : l_br_unroll;

  /* check alpha */
  if ( LIBXSMM_NEQ(l_alpha, 1.0) ) {
    fprintf(stderr, "JIT: alpha needs to be 1.0!\n");
    exit(EXIT_FAILURE);
  }

  /* check beta */
  if ( LIBXSMM_NEQ(l_beta, 0.0) && LIBXSMM_NEQ(l_beta, 1.0) ) {
    fprintf(stderr, "JIT: beta needs to be 0.0 or 1.0!\n");
    exit(EXIT_FAILURE);
  }

  if ( LIBXSMM_NEQ(l_beta, 0.0) && (l_vnni_c > 0) ) {
    fprintf(stderr, "Warning: beta needs to be 0.0 when C_vnni fusion is requested... setting beta to 0.0...\n");
    l_beta = 0.0;
  }
  if ( (0 != l_store_cp) && (l_unary_postop != RELU_NOBITMASK) && (l_unary_postop != SIGMOID) ) {
    fprintf(stderr, "ERROR: GEMM_KERNEL_STORE_CP requires ReLU without bitmask or sigmoid\n");
    exit(EXIT_FAILURE);
  }

  /* check MXFP4 C constraints */
  if ( l_gemm_def.is_Cmxfp4 > 0 ) {
    if ( LIBXSMM_NEQ(l_beta, 0.0) ) {
      fprintf(stderr, "ERROR: MXFP4 C output requires beta = 0!\n");
      exit(EXIT_FAILURE);
    }
    if ( l_file_input == 0 && (l_m % 32 != 0 || l_ldc % 32 != 0) ) {
      fprintf(stderr, "ERROR: MXFP4 C output requires M and LDC to be multiples of 32!\n");
      exit(EXIT_FAILURE);
    }
  }

  /* check mxbf8 C constraints */
  if ( l_gemm_def.is_Cmxbf8 > 0 ) {
    if ( LIBXSMM_NEQ(l_beta, 0.0) ) {
      fprintf(stderr, "ERROR: mxbf8 C output requires beta = 0!\n");
      exit(EXIT_FAILURE);
    }
    if ( l_file_input == 0 && (l_m % 32 != 0 || l_ldc % 32 != 0) ) {
      fprintf(stderr, "ERROR: mxbf8 C output requires M and LDC to be multiples of 32!\n");
      exit(EXIT_FAILURE);
    }
  }

  /* check if we have entered supported datatpes */
  if ( !(
         ((l_dtype_a == LIBXSMM_DATATYPE_F64)  && (l_dtype_b == LIBXSMM_DATATYPE_F64)  && (l_dtype_comp == LIBXSMM_DATATYPE_F64) && (l_dtype_c == LIBXSMM_DATATYPE_F64))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_F32)  && (l_dtype_b == LIBXSMM_DATATYPE_F32)  && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_F32))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_BF32) && (l_dtype_b == LIBXSMM_DATATYPE_BF32) && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_F32))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_I16)  && (l_dtype_b == LIBXSMM_DATATYPE_I16)  && (l_dtype_comp == LIBXSMM_DATATYPE_I32) && (l_dtype_c == LIBXSMM_DATATYPE_I32))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_U8)   && (l_dtype_b == LIBXSMM_DATATYPE_U8)   && (l_dtype_comp == LIBXSMM_DATATYPE_I32) && (l_dtype_c == LIBXSMM_DATATYPE_I32))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_I8)   && (l_dtype_b == LIBXSMM_DATATYPE_I8)   && (l_dtype_comp == LIBXSMM_DATATYPE_I32) && (l_dtype_c == LIBXSMM_DATATYPE_I32))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_U8)   && (l_dtype_b == LIBXSMM_DATATYPE_I8)   && (l_dtype_comp == LIBXSMM_DATATYPE_I32) && (l_dtype_c == LIBXSMM_DATATYPE_I32))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_I8)   && (l_dtype_b == LIBXSMM_DATATYPE_U8)   && (l_dtype_comp == LIBXSMM_DATATYPE_I32) && (l_dtype_c == LIBXSMM_DATATYPE_I32))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_U8)   && (l_dtype_b == LIBXSMM_DATATYPE_U8)   && (l_dtype_comp == LIBXSMM_DATATYPE_I32) && (l_dtype_c == LIBXSMM_DATATYPE_F32))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_I8)   && (l_dtype_b == LIBXSMM_DATATYPE_I8)   && (l_dtype_comp == LIBXSMM_DATATYPE_I32) && (l_dtype_c == LIBXSMM_DATATYPE_F32))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_I8)   && (l_dtype_b == LIBXSMM_DATATYPE_I8)   && (l_dtype_comp == LIBXSMM_DATATYPE_I32) && (l_dtype_c == LIBXSMM_DATATYPE_BF16)) ||
         ((l_dtype_a == LIBXSMM_DATATYPE_U8)   && (l_dtype_b == LIBXSMM_DATATYPE_I8)   && (l_dtype_comp == LIBXSMM_DATATYPE_I32) && (l_dtype_c == LIBXSMM_DATATYPE_F32))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_I8)   && (l_dtype_b == LIBXSMM_DATATYPE_U8)   && (l_dtype_comp == LIBXSMM_DATATYPE_I32) && (l_dtype_c == LIBXSMM_DATATYPE_F32))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_I8)   && (l_dtype_b == LIBXSMM_DATATYPE_BF16)  && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_BF16))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_I8)   && (l_dtype_b == LIBXSMM_DATATYPE_BF16)  && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_F32))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_I8)   && (l_dtype_b == LIBXSMM_DATATYPE_F32)  && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_F32))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_BF8)   && (l_dtype_b == LIBXSMM_DATATYPE_BF16)  && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_BF16))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_BF8)   && (l_dtype_b == LIBXSMM_DATATYPE_BF16)  && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_F32))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_HF8)   && (l_dtype_b == LIBXSMM_DATATYPE_BF16)  && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_BF16))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_HF8)   && (l_dtype_b == LIBXSMM_DATATYPE_BF16)  && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_F32))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_U8)   && (l_dtype_b == LIBXSMM_DATATYPE_BF16)  && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_BF16))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_U8)   && (l_dtype_b == LIBXSMM_DATATYPE_BF16)  && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_F32))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_BF8)   && (l_dtype_b == LIBXSMM_DATATYPE_F16)  && (l_dtype_comp == LIBXSMM_DATATYPE_F16) && (l_dtype_c == LIBXSMM_DATATYPE_F16))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_BF8)   && (l_dtype_b == LIBXSMM_DATATYPE_F16)  && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_F16))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_BF8)   && (l_dtype_b == LIBXSMM_DATATYPE_F16)  && (l_dtype_comp == LIBXSMM_DATATYPE_IMPLICIT) && (l_dtype_c == LIBXSMM_DATATYPE_F16))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_BF8)   && (l_dtype_b == LIBXSMM_DATATYPE_F16)  && (l_dtype_comp == LIBXSMM_DATATYPE_F16) && (l_dtype_c == LIBXSMM_DATATYPE_F32))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_BF8)   && (l_dtype_b == LIBXSMM_DATATYPE_F16)  && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_F32))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_BF8)   && (l_dtype_b == LIBXSMM_DATATYPE_F16)  && (l_dtype_comp == LIBXSMM_DATATYPE_IMPLICIT) && (l_dtype_c == LIBXSMM_DATATYPE_F32))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_I8)   && (l_dtype_b == LIBXSMM_DATATYPE_F16)  && (l_dtype_comp == LIBXSMM_DATATYPE_F16) && (l_dtype_c == LIBXSMM_DATATYPE_F16))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_I8)   && (l_dtype_b == LIBXSMM_DATATYPE_F16)  && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_F16))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_I8)   && (l_dtype_b == LIBXSMM_DATATYPE_F16)  && (l_dtype_comp == LIBXSMM_DATATYPE_IMPLICIT) && (l_dtype_c == LIBXSMM_DATATYPE_F16))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_I8)   && (l_dtype_b == LIBXSMM_DATATYPE_F16)  && (l_dtype_comp == LIBXSMM_DATATYPE_F16) && (l_dtype_c == LIBXSMM_DATATYPE_F32))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_I8)   && (l_dtype_b == LIBXSMM_DATATYPE_F16)  && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_F32))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_I8)   && (l_dtype_b == LIBXSMM_DATATYPE_F16)  && (l_dtype_comp == LIBXSMM_DATATYPE_IMPLICIT) && (l_dtype_c == LIBXSMM_DATATYPE_F32))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_U8)   && (l_dtype_b == LIBXSMM_DATATYPE_F16)  && (l_dtype_comp == LIBXSMM_DATATYPE_F16) && (l_dtype_c == LIBXSMM_DATATYPE_F16))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_U8)   && (l_dtype_b == LIBXSMM_DATATYPE_F16)  && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_F16))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_U8)   && (l_dtype_b == LIBXSMM_DATATYPE_F16)  && (l_dtype_comp == LIBXSMM_DATATYPE_IMPLICIT) && (l_dtype_c == LIBXSMM_DATATYPE_F16))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_U8)   && (l_dtype_b == LIBXSMM_DATATYPE_F16)  && (l_dtype_comp == LIBXSMM_DATATYPE_F16) && (l_dtype_c == LIBXSMM_DATATYPE_F32))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_U8)   && (l_dtype_b == LIBXSMM_DATATYPE_F16)  && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_F32))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_U8)   && (l_dtype_b == LIBXSMM_DATATYPE_F16)  && (l_dtype_comp == LIBXSMM_DATATYPE_IMPLICIT) && (l_dtype_c == LIBXSMM_DATATYPE_F32))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_F16)  && (l_dtype_b == LIBXSMM_DATATYPE_F16)  && (l_dtype_comp == LIBXSMM_DATATYPE_F16) && (l_dtype_c == LIBXSMM_DATATYPE_F16))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_F16)  && (l_dtype_b == LIBXSMM_DATATYPE_F16)  && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_F16))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_F16)  && (l_dtype_b == LIBXSMM_DATATYPE_F16)  && (l_dtype_comp == LIBXSMM_DATATYPE_IMPLICIT) && (l_dtype_c == LIBXSMM_DATATYPE_F16))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_F16)  && (l_dtype_b == LIBXSMM_DATATYPE_F16)  && (l_dtype_comp == LIBXSMM_DATATYPE_F16) && (l_dtype_c == LIBXSMM_DATATYPE_F32))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_F16)  && (l_dtype_b == LIBXSMM_DATATYPE_F16)  && (l_dtype_comp == LIBXSMM_DATATYPE_F16) && (l_dtype_c == LIBXSMM_DATATYPE_F16))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_F16)  && (l_dtype_b == LIBXSMM_DATATYPE_F16)  && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_F32))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_F16)  && (l_dtype_b == LIBXSMM_DATATYPE_F16)  && (l_dtype_comp == LIBXSMM_DATATYPE_IMPLICIT) && (l_dtype_c == LIBXSMM_DATATYPE_F32))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_BF16) && (l_dtype_b == LIBXSMM_DATATYPE_BF16) && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_F32))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_BF16) && (l_dtype_b == LIBXSMM_DATATYPE_BF16) && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_BF16)) ||
         ((l_dtype_a == LIBXSMM_DATATYPE_BF8)  && (l_dtype_b == LIBXSMM_DATATYPE_BF8)  && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_F32))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_BF8)  && (l_dtype_b == LIBXSMM_DATATYPE_BF8)  && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_BF8))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_HF8)  && (l_dtype_b == LIBXSMM_DATATYPE_HF8)  && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_F32))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_HF8)  && (l_dtype_b == LIBXSMM_DATATYPE_HF8)  && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_HF8))  ||
         (((l_dtype_a == LIBXSMM_DATATYPE_BF8) || (l_dtype_a == LIBXSMM_DATATYPE_HF8)) && ((l_dtype_b == LIBXSMM_DATATYPE_BF8) || (l_dtype_b == LIBXSMM_DATATYPE_HF8)) && (l_dtype_a != l_dtype_b) && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && ((l_dtype_c == LIBXSMM_DATATYPE_F32) || (l_dtype_c == LIBXSMM_DATATYPE_BF8) || (l_dtype_c == LIBXSMM_DATATYPE_HF8)))  ||
         ((l_dtype_a == LIBXSMM_DATATYPE_MXBF8)  && (l_dtype_b == LIBXSMM_DATATYPE_MXBF8)  && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_F32))   ||
         ((l_dtype_a == LIBXSMM_DATATYPE_MXHF8)  && (l_dtype_b == LIBXSMM_DATATYPE_MXHF8)  && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_F32))   ||
         ((l_dtype_a == LIBXSMM_DATATYPE_MXFP4X2)  && (l_dtype_b == LIBXSMM_DATATYPE_MXFP4X2)  && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_F32))   ||
         ((l_dtype_a == LIBXSMM_DATATYPE_NVFP4X2)  && (l_dtype_b == LIBXSMM_DATATYPE_NVFP4X2)  && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_F32))   ||
         ((l_dtype_a == LIBXSMM_DATATYPE_FMXFP4X2) && (l_dtype_b == LIBXSMM_DATATYPE_FMXFP4X2) && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_F32))   ||
         (((l_dtype_a == LIBXSMM_DATATYPE_MXINT4X2) || (l_dtype_a == LIBXSMM_DATATYPE_MXUINT4X2)) && ((l_dtype_b == LIBXSMM_DATATYPE_MXINT4X2) || (l_dtype_b == LIBXSMM_DATATYPE_MXUINT4X2)) && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_F32))   ||
         (((l_dtype_a == LIBXSMM_DATATYPE_FMXINT4X2) || (l_dtype_a == LIBXSMM_DATATYPE_FMXUINT4X2)) && ((l_dtype_b == LIBXSMM_DATATYPE_FMXINT4X2) || (l_dtype_b == LIBXSMM_DATATYPE_FMXUINT4X2)) && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_F32))   ||
         ((l_dtype_a == LIBXSMM_DATATYPE_MXHF6)  && (l_dtype_b == LIBXSMM_DATATYPE_MXHF6)  && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_F32))   ||
         ((l_dtype_a == LIBXSMM_DATATYPE_MXBF6)  && (l_dtype_b == LIBXSMM_DATATYPE_MXBF6)  && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_F32))   ||
         (((l_dtype_a == LIBXSMM_DATATYPE_MXBF6) || (l_dtype_a == LIBXSMM_DATATYPE_MXHF6)) && ((l_dtype_b == LIBXSMM_DATATYPE_MXBF6) || (l_dtype_b == LIBXSMM_DATATYPE_MXHF6)) && (l_dtype_a != l_dtype_b) && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_F32)) ||
         (((l_dtype_a == LIBXSMM_DATATYPE_MXBF8) || (l_dtype_a == LIBXSMM_DATATYPE_MXHF8)) && ((l_dtype_b == LIBXSMM_DATATYPE_MXBF8) || (l_dtype_b == LIBXSMM_DATATYPE_MXHF8)) && (l_dtype_a != l_dtype_b) && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_F32)) ||
         (((l_dtype_a == LIBXSMM_DATATYPE_MXINT8) || (l_dtype_a == LIBXSMM_DATATYPE_MXUINT8)) && ((l_dtype_b == LIBXSMM_DATATYPE_MXINT8) || (l_dtype_b == LIBXSMM_DATATYPE_MXUINT8)) && (l_dtype_comp == LIBXSMM_DATATYPE_F32) && (l_dtype_c == LIBXSMM_DATATYPE_F32))
        ) ) {
    fprintf(stderr, "Unsupported precion combination: a: %s, b: %s, comp: %s, c: %s!\n", l_a_dt, l_b_dt, l_comp_dt, l_c_dt);
    exit(EXIT_FAILURE);
  }

  l_gemm_def.unsigned_a = 0;
  l_gemm_def.unsigned_b = 0;
  l_gemm_def.unsigned_c = 0;
  l_gemm_def.scf = 0.0;

  /* handle unsigned cases */
  if ( l_dtype_a == LIBXSMM_DATATYPE_U8 ) {
    l_dtype_a = LIBXSMM_DATATYPE_I8;
    l_gemm_def.unsigned_a = 1;
  }
  if ( l_dtype_b == LIBXSMM_DATATYPE_U8 ) {
    l_dtype_b = LIBXSMM_DATATYPE_I8;
    l_gemm_def.unsigned_b = 1;
  }
  if ( ((l_dtype_a == LIBXSMM_DATATYPE_I8) || (l_dtype_a == LIBXSMM_DATATYPE_U8)) && (l_dtype_c == LIBXSMM_DATATYPE_F32) ) {
    l_gemm_def.scf = 1.0f;
  }

  /* setting static GEMM parameters */
  l_gemm_def.a_type = l_dtype_a;
  l_gemm_def.b_type = l_dtype_b;
  l_gemm_def.comp_type = l_dtype_comp;
  l_gemm_def.c_type = l_dtype_c;
  { /* the gold models the F16 accumulation of the kernel the library dispatches for the target */
    libxsmm_descriptor_blob l_blob;
    /* VNNI BF8 x F16 keeps A as F16 for the gold, but dispatches BF8 */
    const libxsmm_gemm_descriptor *const l_desc = libxsmm_gemm_descriptor_init( &l_blob,
      (0 != l_gemm_def.is_Abf8Bf16_gemm) ? LIBXSMM_DATATYPE_BF8 : l_dtype_a, l_dtype_b, l_dtype_comp, l_dtype_c,
      1, 1, 1, 1, 1, 1, (0 != l_vnni_a) ? LIBXSMM_GEMM_FLAG_VNNI_A : 0, 0 );
    l_gemm_def.f16_acc = (NULL != l_desc) ? libxsmm_generator_gemm_f16_acc( (unsigned int)libxsmm_get_target_archid(), l_desc ) : LIBXSMM_GEMM_F16_ACC_NONE;
  }
  l_gemm_def.bias_type = (NULL != l_env_bias_type && '\0' != *l_env_bias_type) ? char_to_libxsmm_datatype( l_env_bias_type ) : l_dtype_c;
  l_gemm_def.bias_full = l_bias_full;
  l_gemm_def.store_cp = l_store_cp;
  l_gemm_def.alpha = l_alpha;
  l_gemm_def.beta = l_beta;
  l_gemm_def.trans_a = l_trans_a;
  l_gemm_def.trans_b = l_trans_b;
  l_gemm_def.vnni_a = l_vnni_a;
  l_gemm_def.vnni_b = l_vnni_b;
  l_gemm_def.vnni_c = l_vnni_c;
  l_gemm_def.aligned_a = l_aligned_a;
  l_gemm_def.aligned_c = l_aligned_c;
  l_gemm_def.prefetch = l_prefetch;
  l_gemm_def.br_type = l_br_type;
  l_gemm_def.br_count = l_br;
  l_gemm_def.br_unroll = l_br_unroll;
  l_gemm_def.tc_config = l_tc_config;
  l_gemm_def.binary_postop = l_binary_postop;
  l_gemm_def.unary_postop  = l_unary_postop;

  if ((l_gemm_def.c_type != LIBXSMM_DATATYPE_BF16) && (l_gemm_def.c_type != LIBXSMM_DATATYPE_F16) && (l_gemm_def.c_type != LIBXSMM_DATATYPE_BF8) && (l_gemm_def.c_type != LIBXSMM_DATATYPE_HF8)) {
    if (l_vnni_c > 0) {
      fprintf(stderr, "ERROR: requested C to be converted to vnni but output prec is not BF16 or BF8 or HF8!\n");
      exit(EXIT_FAILURE);
    }
  }

  if ( l_file_input != 0 ) {
    l_file_handle = fopen( l_file_name, "r" );
  } else {
    if ( l_trans_a == 0 && l_trans_b == 0 ) {
      printf("------------------------------------------------\n");
      printf("RUNNING (%ix%i) X (%ix%i) = (%ix%i)\na:%s, b:%s, comp:%s, c:%s, BR=%i\n", l_m, l_k, l_k, l_n, l_m, l_n, l_a_dt, l_b_dt, l_comp_dt, l_c_dt, l_br);
      printf("------------------------------------------------\n");
    } else if ( l_trans_a == 1 && l_trans_b == 0 ) {
      printf("------------------------------------------------\n");
      printf("RUNNING (%ix%i)^T X (%ix%i) = (%ix%i)\na:%s, b:%s, comp:%s, c:%s, BR=%i\n", l_m, l_k, l_k, l_n, l_m, l_n, l_a_dt, l_b_dt, l_comp_dt, l_c_dt, l_br);
      printf("------------------------------------------------\n");
    } else if ( l_trans_a == 0 && l_trans_b == 1 ) {
      printf("------------------------------------------------\n");
      printf("RUNNING (%ix%i) X (%ix%i)^T = (%ix%i)\na:%s, b:%s, comp:%s, c:%s, BR=%i\n", l_m, l_k, l_k, l_n, l_m, l_n, l_a_dt, l_b_dt, l_comp_dt, l_c_dt, l_br);
      printf("------------------------------------------------\n");
    } else {
      printf("------------------------------------------------\n");
      printf("RUNNING (%ix%i)^T X (%ix%i)^T = (%ix%i)\na:%s, b:%s, comp:%s, c:%s, BR=%i\n", l_m, l_k, l_k, l_n, l_m, l_n, l_a_dt, l_b_dt, l_comp_dt, l_c_dt, l_br);
      printf("------------------------------------------------\n");
    }
  }

  /* read the number of threads */
#if defined(_OPENMP) && defined(LIBXSMM_PARALLEL_KERNEL_TEST)
# pragma omp parallel
  {
    LIBXSMM_OMP_MASKED
    {
      l_n_threads = omp_get_num_threads();
    }
  }
#else
  l_n_threads = 1;
#endif

  l_keep_going = 0;
  l_retry_case = 0;
  do {
    double error = 0.0;
    double error_bitmask = 0.0;
    double error_scales = 0.0;

#if !defined(LIBXSMM_PARALLEL_KERNEL_TEST)
    if ( l_retry_case == 0 ) {
#endif
      if ( l_file_input != 0 ) {
        char l_line[512];
        if ( fgets( l_line, 512, l_file_handle) == NULL ) {
          l_keep_going = 0;
          break;
        } else {
          l_keep_going = 1;
        }
        if ( 6 != sscanf( l_line, "%i %i %i %i %i %i", &l_m, &l_n, &l_k, &l_lda, &l_ldb, &l_ldc ) ) exit(EXIT_FAILURE);

        if (l_keep_going == 0) break;
      }
      l_lda_in = l_lda;
      l_ldb_in = l_ldb;
      l_ldc_in = l_ldc;
      /* in units of 1/64 below 2^24: products (up to 1 each), prior C (up to 5/8), and bias
         (up to 5/8, or twice the largest result with bias and ReLU bitmask): 3*K*br + 2 */
      if ( 3.0 * l_k * l_br + 2.0 > 262144.0 ) {
        l_exact_len = 0;
      }
#if !defined(LIBXSMM_PARALLEL_KERNEL_TEST)
    }
#endif

    l_gemm_def.m = l_m;
    l_gemm_def.n = l_n;
    l_gemm_def.k = l_k;

    /* -1/-2 request runtime LDs; the buffers then use tight (-1) or 2x (-2) LDs which are passed at kernel call */
    l_gemm_def.is_dynld = ( (l_lda_in < 0) && (l_ldb_in < 0) && (l_ldc_in < 0) ) ? 1 : 0;
    if ( l_gemm_def.is_dynld != 0 ) {
      const libxsmm_blasint l_ld_factor = -l_lda_in;
      l_gemm_def.lda = l_ld_factor * ( (l_gemm_def.trans_a == 0) ? l_m : l_k );
      l_gemm_def.ldb = l_ld_factor * ( (l_gemm_def.trans_b == 0) ? l_k : l_n );
      l_gemm_def.ldc = l_ld_factor * l_m;
    } else {
      l_gemm_def.lda = l_lda_in;
      l_gemm_def.ldb = l_ldb_in;
      l_gemm_def.ldc = l_ldc_in;
    }
    /* the remainder of the iteration works with the resolved LDs */
    l_lda = l_gemm_def.lda;
    l_ldb = l_gemm_def.ldb;
    l_ldc = l_gemm_def.ldc;
    if ( ( l_lda < ((l_gemm_def.trans_a == 0) ? l_m : l_k) ) ||
         ( l_ldb < ((l_gemm_def.trans_b == 0) ? l_k : l_n) ) ||
         ( l_ldc < l_m ) ) {
      fprintf(stderr, "ERROR: invalid LDs lda=%i ldb=%i ldc=%i for m=%i n=%i k=%i (all LDs negative selects runtime-set LDs)\n",
              l_lda_in, l_ldb_in, l_ldc_in, l_m, l_n, l_k);
      exit(EXIT_FAILURE);
    }
    /* restore datatype/vnni parameters which may be overwritten by the per-type
       run sections (e.g. MX kernels set a_type/b_type to BF8/HF8 for the gold
       reference); without this restore subsequent file-input iterations would
       reuse the corrupted descriptor */
    l_gemm_def.a_type = l_dtype_a;
    l_gemm_def.b_type = l_dtype_b;
    l_gemm_def.c_type = l_dtype_c;
    l_gemm_def.vnni_a = l_vnni_a;
    l_gemm_def.vnni_b = l_vnni_b;

    /* set rng seed */
    libxsmm_rng_set_seed( 555 );
#if defined(_OPENMP) && defined(LIBXSMM_PARALLEL_KERNEL_TEST)
#   pragma omp parallel reduction(+:l_runtime_libxsmm)
#endif
    {
      char *l_a, *l_b, *l_c, *l_c_perf, *l_c_gold, *l_a_aux = NULL, *l_c_init = NULL;
      char *l_colbias = NULL, *l_relu_bitmask = NULL, *l_relu_bitmask_gold = NULL, *l_c_act = NULL, *l_c_act_gold = NULL, *l_c_act_perf = NULL;
      /* F16 compute with F32 or F16 C: C rows >= M and bytes past C must stay untouched */
      const int l_check_c_bounds = ( (l_gemm_def.a_type == LIBXSMM_DATATYPE_F16) && (l_gemm_def.b_type == LIBXSMM_DATATYPE_F16) &&
                                     (l_gemm_def.comp_type == LIBXSMM_DATATYPE_F16) && (l_vnni_c == 0) &&
                                     ((l_gemm_def.c_type == LIBXSMM_DATATYPE_F32) || (l_gemm_def.c_type == LIBXSMM_DATATYPE_F16)) ) ? 1 : 0;
      /* VNNI C: the padding rows (M..ldc-1) of each packed column block must stay untouched */
      const libxsmm_blasint l_c_pack = (0 == l_vnni_c) ? 1 : ( ((l_gemm_def.c_type == LIBXSMM_DATATYPE_BF16) || (l_gemm_def.c_type == LIBXSMM_DATATYPE_F16)) &&
        ((4 != libxsmm_cpuid_dot_pack_factor(l_gemm_def.c_type)) || (0 != (l_n % 4))) ) ? 2 : 4;
      const size_t l_c_size = (size_t)l_ldc * (size_t)l_n * LIBXSMM_TYPESIZE(l_gemm_def.c_type);
      unsigned char *l_c_gold_scf_mxfp4 = NULL;
      unsigned char *l_c_gold_scf_mxfp8 = NULL;
      fusion_args fusion_arguments;
      fusion_args ref_fusion_arguments;

      memset(&fusion_arguments, 0, sizeof(fusion_args));
      memset(&ref_fusion_arguments, 0, sizeof(fusion_args));

      if (l_gemm_def.trans_a == 0) {
        l_a      = (char*)libxsmm_aligned_malloc((size_t)l_lda * (size_t)l_k * (size_t)l_br * LIBXSMM_TYPESIZE(l_gemm_def.a_type), 64);
      } else {
        l_a      = (char*)libxsmm_aligned_malloc((size_t)l_lda * (size_t)l_m * (size_t)l_br * LIBXSMM_TYPESIZE(l_gemm_def.a_type), 64);
      }
      if (l_gemm_def.trans_b == 0) {
        l_b      = (char*)libxsmm_aligned_malloc((size_t)l_ldb * (size_t)l_n * (size_t)l_br * LIBXSMM_TYPESIZE(l_gemm_def.b_type), 64);
      } else {
        l_b      = (char*)libxsmm_aligned_malloc((size_t)l_ldb * (size_t)l_k * (size_t)l_br * LIBXSMM_TYPESIZE(l_gemm_def.b_type), 64);
      }
      l_c      = (char*)libxsmm_aligned_malloc(l_c_size + C_GUARD, 64);
      if ((l_check_c_bounds != 0) || (l_vnni_c != 0)) {
        l_c_init = (char*)libxsmm_aligned_malloc(l_c_size, 64);
      }
      l_c_perf = (char*)libxsmm_aligned_malloc((size_t)l_ldc * (size_t)l_n * LIBXSMM_TYPESIZE(l_gemm_def.c_type), 64);
      l_c_gold = (char*)libxsmm_aligned_malloc((size_t)l_ldc * (size_t)l_n * LIBXSMM_TYPESIZE(l_gemm_def.c_type), 64);

      if ( (l_dtype_a    == LIBXSMM_DATATYPE_I8)  && (l_dtype_b == LIBXSMM_DATATYPE_F16) &&
           (l_dtype_comp == LIBXSMM_DATATYPE_F16 || l_dtype_comp == LIBXSMM_DATATYPE_F32 || l_dtype_comp == LIBXSMM_DATATYPE_IMPLICIT ) && (l_dtype_c == LIBXSMM_DATATYPE_F16 || l_dtype_c == LIBXSMM_DATATYPE_F32) ) {
        libxsmm_blasint scf_i = 0;
        float *tmp_scf_f32 = (float*)libxsmm_aligned_malloc(l_gemm_def.m * sizeof(float), 64);
        libxsmm_float16 *tmp_scf = (libxsmm_float16*)libxsmm_aligned_malloc(l_gemm_def.m * sizeof(libxsmm_float16), 64);
        float *tmp_zpt_f32 = (float*)libxsmm_aligned_malloc(l_gemm_def.m * sizeof(float), 64);
        libxsmm_float16 *tmp_zpt = (libxsmm_float16*)libxsmm_aligned_malloc(l_gemm_def.m * sizeof(libxsmm_float16), 64);
        for (scf_i = 0; scf_i < l_gemm_def.m; scf_i++) {
          tmp_scf_f32[scf_i] = (float)0.1f * (float)get_random_posneg_p5_num();
          tmp_zpt_f32[scf_i] = (float)0.2f * (float)get_random_posneg_p5_num();
        }
        l_gemm_def.scf_f32 = tmp_scf_f32;
        l_gemm_def.scf_f16 = tmp_scf;
        l_gemm_def.zpt_f32 = tmp_zpt_f32;
        l_gemm_def.zpt_f16 = tmp_zpt;
        libxsmm_rne_convert_fp32_f16(l_gemm_def.scf_f32, l_gemm_def.scf_f16, l_gemm_def.m);
        libxsmm_convert_f16_f32( l_gemm_def.scf_f16, l_gemm_def.scf_f32, l_gemm_def.m );
        libxsmm_rne_convert_fp32_f16(l_gemm_def.zpt_f32, l_gemm_def.zpt_f16, l_gemm_def.m);
        libxsmm_convert_f16_f32( l_gemm_def.zpt_f16, l_gemm_def.zpt_f32, l_gemm_def.m );
      }

      if (l_gemm_def.is_Ai4Bi8_gemm > 0) {
        libxsmm_blasint scf_i = 0;
        unsigned char *tmp_zpt_u8 = (unsigned char*)libxsmm_aligned_malloc(l_lda * l_br * sizeof(unsigned char), 64);
        for (scf_i = 0; scf_i < l_lda * l_br ; scf_i++) {
          tmp_zpt_u8[scf_i] = (unsigned char) (get_random_pos_p5_num() * 20.0);
        }
        l_gemm_def.zpt_u8 = tmp_zpt_u8;
      }

      if (l_gemm_def.is_Amxfp4Bbf16_gemm > 0 || l_gemm_def.is_Amxfp4Bfp32_gemm > 0 || l_gemm_def.is_Amxfp4Bi8_gemm > 0 || l_gemm_def.is_Amxfp4Bmxfp4_gemm > 0 || l_gemm_def.is_Anvfp4Bnvfp4_gemm > 0 || l_gemm_def.is_Afmxfp4Bfmxfp4_gemm > 0 || l_gemm_def.is_Amxint4Bmxint4_gemm > 0 || l_gemm_def.is_Afmxint4Bfmxint4_gemm > 0 || l_gemm_def.is_Amxhf6Bmxhf6_gemm > 0 || l_gemm_def.is_Amxbf6Bmxbf6_gemm > 0 || l_gemm_def.is_Amxbf8Bmxbf8_gemm > 0 || l_gemm_def.is_Amxhf8Bmxhf8_gemm > 0 || l_gemm_def.is_Amxint8Bmxint8_gemm > 0 || l_gemm_def.is_Anvfp4Bbf16_gemm > 0 || l_gemm_def.is_Amxhf8Bbf16_gemm > 0) {
        libxsmm_blasint scf_i = 0;
        unsigned int n_scf;
        unsigned char *tmp_scf_u8;
        l_divider = ((l_gemm_def.is_Anvfp4Bnvfp4_gemm > 0) || (l_gemm_def.is_Afmxfp4Bfmxfp4_gemm > 0) || (l_gemm_def.is_Afmxint4Bfmxint4_gemm > 0) || (l_gemm_def.is_Anvfp4Bbf16_gemm > 0)) ? 16 : 32;
        n_scf = (size_t)l_lda * (l_gemm_def.k/l_divider) * l_br;
        tmp_scf_u8 = (unsigned char*)libxsmm_aligned_malloc(n_scf * sizeof(unsigned char), 64);
        for (scf_i = 0; scf_i < (libxsmm_blasint)n_scf; scf_i++) {
          /* NVFP4 uses unsigned E4M3 block scales, FMXFP4/FMXINT4 unsigned E5M3, MX* E8M0 exponents */
          tmp_scf_u8[scf_i] = (unsigned char) (((l_gemm_def.is_Afmxfp4Bfmxfp4_gemm > 0) || (l_gemm_def.is_Afmxint4Bfmxint4_gemm > 0)) ? (104+rand()%40) : ((l_gemm_def.is_Anvfp4Bnvfp4_gemm > 0) ? (56+rand()%10) : (126+rand()%10)));
          if (l_gemm_def.is_Anvfp4Bbf16_gemm > 0) {
            /* E4M3 incl. subnormals up to 28.0 */
            tmp_scf_u8[scf_i] = (unsigned char)(1+rand()%94);
          }
          if (l_gemm_def.is_Amxhf8Bbf16_gemm > 0) {
            tmp_scf_u8[scf_i] = (unsigned char)(120+rand()%16);
          }
        }
        l_gemm_def.scf_u8 = tmp_scf_u8;
        if (l_gemm_def.is_Amxfp4Bi8_gemm > 0 ) {
          float *tmp_scf_b_f32;
          n_scf = (size_t)l_n * (l_ldb/32) * l_br;
          tmp_scf_b_f32 = (float*)libxsmm_aligned_malloc(n_scf * sizeof(float), 64);
          for (scf_i = 0; scf_i < (libxsmm_blasint)n_scf; scf_i++) {
            tmp_scf_b_f32[scf_i] = (float)get_random_posneg_p5_num();
          }
          l_gemm_def.scf_b_f32 = tmp_scf_b_f32;
        }
        if (l_gemm_def.is_Amxfp4Bmxfp4_gemm > 0 || l_gemm_def.is_Anvfp4Bnvfp4_gemm > 0 || l_gemm_def.is_Afmxfp4Bfmxfp4_gemm > 0 || l_gemm_def.is_Amxint4Bmxint4_gemm > 0 || l_gemm_def.is_Afmxint4Bfmxint4_gemm > 0 || l_gemm_def.is_Amxhf6Bmxhf6_gemm > 0 || l_gemm_def.is_Amxbf6Bmxbf6_gemm > 0 || l_gemm_def.is_Amxbf8Bmxbf8_gemm > 0 || l_gemm_def.is_Amxhf8Bmxhf8_gemm > 0 || l_gemm_def.is_Amxint8Bmxint8_gemm > 0) {
          unsigned char *tmp_scf_b_u8;
          n_scf = (size_t)l_ldb * (l_gemm_def.k/l_divider) * l_br;
          tmp_scf_b_u8 = (unsigned char*)libxsmm_aligned_malloc(n_scf * sizeof(unsigned char), 64);
          for (scf_i = 0; scf_i < (libxsmm_blasint)n_scf; scf_i++) {
            /* NVFP4 uses unsigned E4M3 block scales, FMXFP4/FMXINT4 unsigned E5M3, MX* E8M0 exponents */
            tmp_scf_b_u8[scf_i] = (unsigned char) (((l_gemm_def.is_Afmxfp4Bfmxfp4_gemm > 0) || (l_gemm_def.is_Afmxint4Bfmxint4_gemm > 0)) ? (104+rand()%40) : ((l_gemm_def.is_Anvfp4Bnvfp4_gemm > 0) ? (56+rand()%10) : (126+rand()%10)));
          }
          l_gemm_def.scf_b_u8 = tmp_scf_b_u8;
        }
      }

      if (l_gemm_def.is_Cmxfp4 > 0) {
        unsigned int n_c_scf = (unsigned int)((size_t)(l_ldc/32) * (size_t)l_n);
        unsigned char *tmp_scf_c_u8 = (unsigned char*)libxsmm_aligned_malloc(n_c_scf * sizeof(unsigned char), 64);
        memset(tmp_scf_c_u8, 0, n_c_scf * sizeof(unsigned char));
        l_gemm_def.scf_c_u8 = tmp_scf_c_u8;
        if (l_m % 32 != 0 || l_ldc % 32 != 0) {
          fprintf(stderr, "ERROR: MXFP4 C output requires M and LDC to be multiples of 32!\n");
          exit(EXIT_FAILURE);
        }
      }

      if (l_gemm_def.is_Cmxbf8 > 0) {
        unsigned int n_c_scf = (unsigned int)((size_t)(l_ldc/32) * (size_t)l_n);
        unsigned char *tmp_scf_c_u8 = (unsigned char*)libxsmm_aligned_malloc(n_c_scf * sizeof(unsigned char), 64);
        memset(tmp_scf_c_u8, 0, n_c_scf * sizeof(unsigned char));
        l_gemm_def.scf_c_u8 = tmp_scf_c_u8;
        if (l_m % 32 != 0 || l_ldc % 32 != 0) {
          fprintf(stderr, "ERROR: mxbf8 C output requires M and LDC to be multiples of 32!\n");
          exit(EXIT_FAILURE);
        }
      }

      if ( (l_dtype_a    == LIBXSMM_DATATYPE_I8)  && (l_dtype_b == LIBXSMM_DATATYPE_BF16) &&
           (l_dtype_c == LIBXSMM_DATATYPE_BF16 || l_dtype_c == LIBXSMM_DATATYPE_F32) ) {
        libxsmm_blasint scf_i = 0;
        float *tmp_scf_f32 = (float*)libxsmm_aligned_malloc(l_gemm_def.m * sizeof(float), 64);
        for (scf_i = 0; scf_i < l_gemm_def.m; scf_i++) {
          tmp_scf_f32[scf_i] = (float)0.1f * (float)get_random_posneg_p5_num();
        }
        l_gemm_def.scf_f32 = tmp_scf_f32;
      }

      if (l_gemm_def.binary_postop == COLBIAS_ADD) {
        l_gemm_def.bop_ld = l_ldc;
        l_colbias = (char*)libxsmm_aligned_malloc((size_t)l_gemm_def.bop_ld * ((0 != l_gemm_def.bias_full) ? (size_t)l_n : 1) * LIBXSMM_TYPESIZE(l_gemm_def.bias_type), 64);
        init_random_matrix( &l_gemm_def, l_gemm_def.bias_type, l_colbias, 1, l_gemm_def.bop_ld, (0 != l_gemm_def.bias_full) ? l_n : 1, 0 );
        fusion_arguments.colbias = l_colbias;
        ref_fusion_arguments.colbias = l_colbias;
      }

      if (l_gemm_def.unary_postop == RELU_BITMASK) {
        libxsmm_blasint mask_ld = LIBXSMM_UPDIV((0 != l_mask_ld_m) ? l_m : l_ldc, 16)*2;
        l_gemm_def.uop_ld   = mask_ld;
        l_relu_bitmask      = (char*)libxsmm_aligned_malloc(((size_t)mask_ld) * (size_t)l_n + RELU_BITMASK_GUARD, 64);
        l_relu_bitmask_gold = (char*)libxsmm_aligned_malloc(((size_t)mask_ld) * (size_t)l_n, 64);
        memset(l_relu_bitmask + ((size_t)mask_ld) * (size_t)l_n, RELU_BITMASK_GUARD_BYTE, RELU_BITMASK_GUARD);
        init_zero_matrix( LIBXSMM_DATATYPE_I8, l_relu_bitmask, 1, mask_ld, l_n );
        memcpy(l_relu_bitmask_gold, l_relu_bitmask, sizeof(char) * mask_ld * l_n);
        fusion_arguments.relu_bitmask = l_relu_bitmask;
        ref_fusion_arguments.relu_bitmask = l_relu_bitmask_gold;
      }

      if (0 != l_gemm_def.store_cp) {
        l_c_act      = (char*)libxsmm_aligned_malloc(l_c_size + C_GUARD, 64);
        l_c_act_gold = (char*)libxsmm_aligned_malloc(l_c_size, 64);
        memset( l_c_act, 0x5A, l_c_size + C_GUARD );
        l_c_act_perf = (char*)libxsmm_aligned_malloc(l_c_size, 64);
        memset( l_c_act_gold, 0x5A, l_c_size );
        fusion_arguments.cp = l_c_act;
        fusion_arguments.cp_perf = l_c_act_perf;
        ref_fusion_arguments.cp = l_c_act_gold;
      }

      if (l_gemm_def.trans_a == 0) {
        if ( l_retry_case == 0 ) {
          if (l_gemm_def.is_Abf8Bbf16_gemm > 0) {
            libxsmm_blasint l_ai = 0;
            libxsmm_bfloat8 *l_bf8_a;
            libxsmm_bfloat16 *l_bf16_a;
            float l_tmp_a;
            l_a_aux  = (char*)libxsmm_aligned_malloc((size_t)l_lda * (size_t)l_k * (size_t)l_br * 1, 64);
            l_bf8_a = (libxsmm_bfloat8*)l_a_aux;
            l_bf16_a = (libxsmm_bfloat16*)l_a;
            init_random_matrix( &l_gemm_def, LIBXSMM_DATATYPE_BF8, l_a_aux, l_br, l_lda, l_k, (l_gemm_def.unary_postop == RELU_BITMASK) ? 1 : l_gemm_def.unsigned_a );
            for (l_ai = 0; l_ai < l_lda * l_k * l_br; l_ai++) {
              libxsmm_convert_bf8_f32( (const libxsmm_bfloat8*)&l_bf8_a[l_ai], (float*)&l_tmp_a, 1 );
              libxsmm_rne_convert_fp32_bf16( (const float*)&l_tmp_a, (libxsmm_bfloat16*)&l_bf16_a[l_ai], 1 );
            }
          } else if (l_gemm_def.is_Abf8Bf16_gemm > 0) {
            libxsmm_blasint l_ai = 0;
            libxsmm_bfloat8 *l_bf8_a;
            libxsmm_float16 *l_f16_a;
            float l_tmp_a;
            l_a_aux  = (char*)libxsmm_aligned_malloc((size_t)l_lda * (size_t)l_k * (size_t)l_br * 1, 64);
            l_bf8_a = (libxsmm_bfloat8*)l_a_aux;
            l_f16_a = (libxsmm_float16*)l_a;
            init_random_matrix( &l_gemm_def, LIBXSMM_DATATYPE_BF8, l_a_aux, l_br, l_lda, l_k, (l_gemm_def.unary_postop == RELU_BITMASK) ? 1 : l_gemm_def.unsigned_a );
            for (l_ai = 0; l_ai < l_lda * l_k * l_br; l_ai++) {
              libxsmm_convert_bf8_f32( (libxsmm_bfloat8*)&l_bf8_a[l_ai], (float*)&l_tmp_a, 1 );
              libxsmm_rne_convert_fp32_f16( (float*)&l_tmp_a, (libxsmm_float16*)&l_f16_a[l_ai], 1 );
            }
          } else if (l_gemm_def.is_Ahf8Bbf16_gemm > 0) {
            libxsmm_blasint l_ai = 0;
            libxsmm_hfloat8 *l_hf8_a;
            libxsmm_bfloat16 *l_bf16_a;
            float l_tmp_a;
            l_a_aux  = (char*)libxsmm_aligned_malloc((size_t)l_lda * (size_t)l_k * (size_t)l_br * 1, 64);
            l_hf8_a = (libxsmm_hfloat8*)l_a_aux;
            l_bf16_a = (libxsmm_bfloat16*)l_a;
            init_random_matrix( &l_gemm_def, LIBXSMM_DATATYPE_HF8, l_a_aux, l_br, l_lda, l_k, (l_gemm_def.unary_postop == RELU_BITMASK) ? 1 : l_gemm_def.unsigned_a );
            for (l_ai = 0; l_ai < l_lda * l_k * l_br; l_ai++) {
              libxsmm_convert_hf8_f32( (const libxsmm_hfloat8*)&l_hf8_a[l_ai], (float*)&l_tmp_a, 1 );
              libxsmm_rne_convert_fp32_bf16( (const float*)&l_tmp_a, (libxsmm_bfloat16*)&l_bf16_a[l_ai], 1 );
            }
          } else {
            init_random_matrix( &l_gemm_def, l_gemm_def.a_type, l_a, l_br, l_lda, l_k, (l_gemm_def.unary_postop == RELU_BITMASK) ? 1 : (l_gemm_def.is_Ai4Bi8_gemm > 0 ? 1 : l_gemm_def.unsigned_a) );
          }
        } else {
          init_identity_matrix( l_gemm_def.vnni_a, l_gemm_def.a_type, l_a, l_br, l_lda, l_k );
        }
      } else {
        if ( l_retry_case == 0 ) {
          init_random_matrix( &l_gemm_def, l_gemm_def.a_type, l_a, l_br, l_lda, l_m, (l_gemm_def.unary_postop == RELU_BITMASK) ? 1 : (l_gemm_def.is_Ai4Bi8_gemm > 0 ? 1 : l_gemm_def.unsigned_a) );
        } else {
          init_identity_matrix( l_gemm_def.vnni_a, l_gemm_def.a_type, l_a, l_br, l_lda, l_m );
        }
      }
      if (l_zero_a != 0) {
        /* mixed-precision A (e.g., BF8/HF8 with F16 B) is converted from a separate buffer that is not zeroed */
        if ( (l_gemm_def.a_type != LIBXSMM_DATATYPE_F16) || (l_gemm_def.b_type != LIBXSMM_DATATYPE_F16) ) {
          fprintf(stderr, "ERROR: GEMM_KERNEL_ZERO_A requires F16 A and B\n");
          exit(EXIT_FAILURE);
        }
        init_zero_matrix( l_gemm_def.a_type, l_a, l_br, l_lda, (l_gemm_def.trans_a == 0) ? l_k : l_m );
      }
      if (l_gemm_def.trans_b == 0) {
        init_random_matrix( &l_gemm_def, l_gemm_def.b_type, l_b, l_br, l_ldb, l_n, (l_gemm_def.unary_postop == RELU_BITMASK) ? 1 : l_gemm_def.unsigned_b );
        if (l_gemm_def.unary_postop == RELU_BITMASK) {
          negate_random_cols_rows( l_gemm_def.b_type, l_b, l_br, l_ldb, l_n, 0 );
        }
      } else {
        init_random_matrix( &l_gemm_def, l_gemm_def.b_type, l_b, l_br, l_ldb, l_k, (l_gemm_def.unary_postop == RELU_BITMASK) ? 1 : l_gemm_def.unsigned_b );
        if (l_gemm_def.unary_postop == RELU_BITMASK) {
          negate_random_cols_rows( l_gemm_def.b_type, l_b, l_br, l_ldb, l_k, 1 );
        }
      }
      if ( l_beta == 0 ) {
        init_garbage_matrix( l_gemm_def.c_type, l_c,      1, l_ldc, l_n );
        init_garbage_matrix( l_gemm_def.c_type, l_c_perf, 1, l_ldc, l_n );
        init_garbage_matrix( l_gemm_def.c_type, l_c_gold, 1, l_ldc, l_n );
      } else if ( (l_check_c_bounds != 0) && ((l_gemm_def.binary_postop == 0) || (l_zero_a != 0)) ) {
        /* nonzero prior C, F16-exact (F16 C); with A = 0, F32 C exceeds the F16 range (C must be added in F32) */
        if (l_gemm_def.c_type == LIBXSMM_DATATYPE_F16) {
          init_random_matrix( &l_gemm_def, LIBXSMM_DATATYPE_F16, l_c_gold, 1, l_ldc, l_n, 0 );
        } else {
          init_random_matrix( &l_gemm_def, LIBXSMM_DATATYPE_F16, l_c, 1, l_ldc, l_n, 0 );
          libxsmm_convert_f16_f32( (const libxsmm_float16*)l_c, (float*)l_c_gold, (size_t)l_ldc * (size_t)l_n );
          if (l_zero_a != 0) {
            size_t l_i;
            for (l_i = 0; l_i < (size_t)l_ldc * (size_t)l_n; ++l_i) {
              ((float*)l_c_gold)[l_i] *= 131072.0f;
            }
          }
        }
        memcpy( l_c,      l_c_gold, l_c_size );
        memcpy( l_c_perf, l_c_gold, l_c_size );
      } else {
        init_zero_matrix( l_gemm_def.c_type, l_c,      1, l_ldc, l_n );
        init_zero_matrix( l_gemm_def.c_type, l_c_perf, 1, l_ldc, l_n );
        init_zero_matrix( l_gemm_def.c_type, l_c_gold, 1, l_ldc, l_n );
      }
      memset( l_c + l_c_size, C_GUARD_BYTE, C_GUARD );
      if (NULL != l_c_init) {
        memcpy( l_c_init, l_c, l_c_size );
      }

      /* run gold solution */
#if defined(_OPENMP) && defined(LIBXSMM_PARALLEL_KERNEL_TEST)
      LIBXSMM_OMP_MASKED
#endif
      {
        if (l_binary_postop != 0 || l_unary_postop != 0) {
          ref_fused_matmul( &l_gemm_def, l_a, l_b, l_c_gold, &ref_fusion_arguments );
        } else {
          if (l_gemm_def.is_Ai4Bi8_gemm > 0) {
            /* We create a new tensor of i4 in vnni8-interleaved format (l_gemm_def.is_Ai4Bf16_gemm > 0)from A... */
            char *l_a_i4  = (char*)libxsmm_aligned_malloc((size_t)l_lda * (size_t)((((l_k+7)/8)*8)/2) * (size_t)l_br * LIBXSMM_TYPESIZE(l_gemm_def.a_type), 64);
            libxsmm_blasint l_ar = 0, l_am = 0, l_ak = 0, l_akk = 0;
            unsigned char *uc_a = (unsigned char*) l_a;
            unsigned char *uc_ai4 = (unsigned char*) l_a_i4;
            for (l_ar = 0; l_ar < l_br; l_ar++) {
              for (l_am = 0; l_am < l_m; l_am++) {
                for (l_ak = 0; l_ak < l_k; l_ak+=8) {
                  unsigned char even = uc_a[(l_ar * l_lda * l_k) + ((l_ak/4+0) * l_lda * 4) + l_am * 4 + 0];
                  unsigned char odd =  uc_a[(l_ar * l_lda * l_k) + ((l_ak/4+1) * l_lda * 4) + l_am * 4 + 0];
                  unsigned char result;
                  even = even & 0x0f;
                  odd = (odd & 0x0f) << 4;
                  result = even | odd;
                  uc_ai4[(l_ar * l_lda * (l_k/2)) + ((l_ak/8) * l_lda * 4) + 4 * l_am + 0] = result;

                  even = uc_a[(l_ar * l_lda * l_k) + ((l_ak/4+0) * l_lda * 4) + l_am * 4 + 1];
                  odd =  uc_a[(l_ar * l_lda * l_k) + ((l_ak/4+1) * l_lda * 4) + l_am * 4 + 1];
                  even = even & 0x0f;
                  odd = (odd & 0x0f) << 4;
                  result = even | odd;
                  uc_ai4[(l_ar * l_lda * (l_k/2)) + ((l_ak/8) * l_lda * 4) + 4 * l_am + 1] = result;

                  even = uc_a[(l_ar * l_lda * l_k) + ((l_ak/4+0) * l_lda * 4) + l_am * 4 + 2];
                  odd =  uc_a[(l_ar * l_lda * l_k) + ((l_ak/4+1) * l_lda * 4) + l_am * 4 + 2];
                  even = even & 0x0f;
                  odd = (odd & 0x0f) << 4;
                  result = even | odd;
                  uc_ai4[(l_ar * l_lda * (l_k/2)) + ((l_ak/8) * l_lda * 4) + 4 * l_am + 2] = result;

                  even = uc_a[(l_ar * l_lda * l_k) + ((l_ak/4+0) * l_lda * 4) + l_am * 4 + 3];
                  odd =  uc_a[(l_ar * l_lda * l_k) + ((l_ak/4+1) * l_lda * 4) + l_am * 4 + 3];
                  even = even & 0x0f;
                  odd = (odd & 0x0f) << 4;
                  result = even | odd;
                  uc_ai4[(l_ar * l_lda * (l_k/2)) + ((l_ak/8) * l_lda * 4) + 4 * l_am + 3] = result;
                }
              }
            }
            l_runtime_libxsmm = jit_matmul( &l_gemm_def, l_a_i4, l_b, l_c, l_c_perf, l_reps, l_file_input, &fusion_arguments );
            libxsmm_free(l_a_i4);

            /* Subtract zero points from weights... they are assumed to be in vnni format */
            for (l_ar = 0; l_ar < l_br; l_ar++) {
              for (l_ak = 0; l_ak < l_k/4; l_ak++) {
                for (l_am = 0; l_am < l_m; l_am++) {
                  unsigned char zero_pt = l_gemm_def.zpt_u8[l_ar * l_lda + l_am];
                  for (l_akk = 0; l_akk < 4; l_akk++) {
                    unsigned char elt = uc_a[(l_ar * l_lda * l_k) + (l_ak * l_lda * 4) + l_am * 4 + l_akk];
                    char res = elt - zero_pt;
                    uc_a[(l_ar * l_lda * l_k) + (l_ak * l_lda * 4) + l_am * 4 + l_akk] = res;
                  }
                }
              }
            }
          }

          if (l_gemm_def.is_Ai2Bi8_gemm > 0) {
            /* We create a new tensor of i2 in vnni4-interleaved format from A... */
            unsigned char *l_a_i2  = (unsigned char*)libxsmm_aligned_malloc((size_t)l_lda * (size_t)((((l_k+3)/4)*4)/4) * (size_t)l_br * LIBXSMM_TYPESIZE(l_gemm_def.a_type), 64);
            libxsmm_blasint l_ar = 0, l_am = 0, l_ak = 0;
            signed char *c_a = (signed char*) l_a;
            for (l_ar = 0; l_ar < l_br; l_ar++) {
              for (l_am = 0; l_am < l_m; l_am+=4) {
                for (l_ak = 0; l_ak < l_k; l_ak+=4) {
                  if (l_m == 64) {
                    libxsmm_blasint l_am_load = (l_am/4)%16 + (l_am/4)/16*64;
                    signed char m0k0 = c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am_load+0) * 4 + 0];
                    signed char m0k1 = c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am_load+0) * 4 + 1];
                    signed char m0k2 = c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am_load+0) * 4 + 2];
                    signed char m0k3 = c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am_load+0) * 4 + 3];
                    signed char m1k0 = c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am_load+16) * 4 + 0];
                    signed char m1k1 = c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am_load+16) * 4 + 1];
                    signed char m1k2 = c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am_load+16) * 4 + 2];
                    signed char m1k3 = c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am_load+16) * 4 + 3];
                    signed char m2k0 = c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am_load+32) * 4 + 0];
                    signed char m2k1 = c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am_load+32) * 4 + 1];
                    signed char m2k2 = c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am_load+32) * 4 + 2];
                    signed char m2k3 = c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am_load+32) * 4 + 3];
                    signed char m3k0 = c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am_load+48) * 4 + 0];
                    signed char m3k1 = c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am_load+48) * 4 + 1];
                    signed char m3k2 = c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am_load+48) * 4 + 2];
                    signed char m3k3 = c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am_load+48) * 4 + 3];
                    unsigned char packed_k0 = pack_2bit_encoding(m0k0, m1k0, m2k0, m3k0);
                    unsigned char packed_k1 = pack_2bit_encoding(m0k1, m1k1, m2k1, m3k1);
                    unsigned char packed_k2 = pack_2bit_encoding(m0k2, m1k2, m2k2, m3k2);
                    unsigned char packed_k3 = pack_2bit_encoding(m0k3, m1k3, m2k3, m3k3);
                    l_a_i2[(l_ar * l_lda * l_k/4) + (l_ak/4) * l_lda + (l_am/4) * 4 + 0] = packed_k0;
                    l_a_i2[(l_ar * l_lda * l_k/4) + (l_ak/4) * l_lda + (l_am/4) * 4 + 1] = packed_k1;
                    l_a_i2[(l_ar * l_lda * l_k/4) + (l_ak/4) * l_lda + (l_am/4) * 4 + 2] = packed_k2;
                    l_a_i2[(l_ar * l_lda * l_k/4) + (l_ak/4) * l_lda + (l_am/4) * 4 + 3] = packed_k3;
                  } else if (l_m == 32) {
                    libxsmm_blasint l_am_load = (l_am/4)%8 + (l_am/4)/8*32;
                    signed char m0k0 = c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am_load+0) * 4 + 0];
                    signed char m0k1 = c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am_load+0) * 4 + 1];
                    signed char m0k2 = c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am_load+0) * 4 + 2];
                    signed char m0k3 = c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am_load+0) * 4 + 3];
                    signed char m1k0 = c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am_load+8) * 4 + 0];
                    signed char m1k1 = c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am_load+8) * 4 + 1];
                    signed char m1k2 = c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am_load+8) * 4 + 2];
                    signed char m1k3 = c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am_load+8) * 4 + 3];
                    signed char m2k0 = c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am_load+16) * 4 + 0];
                    signed char m2k1 = c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am_load+16) * 4 + 1];
                    signed char m2k2 = c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am_load+16) * 4 + 2];
                    signed char m2k3 = c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am_load+16) * 4 + 3];
                    signed char m3k0 = c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am_load+24) * 4 + 0];
                    signed char m3k1 = c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am_load+24) * 4 + 1];
                    signed char m3k2 = c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am_load+24) * 4 + 2];
                    signed char m3k3 = c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am_load+24) * 4 + 3];
                    unsigned char packed_k0 = pack_2bit_encoding(m0k0, m1k0, m2k0, m3k0);
                    unsigned char packed_k1 = pack_2bit_encoding(m0k1, m1k1, m2k1, m3k1);
                    unsigned char packed_k2 = pack_2bit_encoding(m0k2, m1k2, m2k2, m3k2);
                    unsigned char packed_k3 = pack_2bit_encoding(m0k3, m1k3, m2k3, m3k3);
                    l_a_i2[(l_ar * l_lda * l_k/4) + (l_ak/4) * l_lda + (l_am/4) * 4 + 0] = packed_k0;
                    l_a_i2[(l_ar * l_lda * l_k/4) + (l_ak/4) * l_lda + (l_am/4) * 4 + 1] = packed_k1;
                    l_a_i2[(l_ar * l_lda * l_k/4) + (l_ak/4) * l_lda + (l_am/4) * 4 + 2] = packed_k2;
                    l_a_i2[(l_ar * l_lda * l_k/4) + (l_ak/4) * l_lda + (l_am/4) * 4 + 3] = packed_k3;
                  } else {
                  }
                }
              }
            }
            l_runtime_libxsmm = jit_matmul( &l_gemm_def, l_a_i2, l_b, l_c, l_c_perf, l_reps, l_file_input, &fusion_arguments );
            libxsmm_free(l_a_i2);
          }

          if (l_gemm_def.is_Ai1Bi8_gemm > 0) {
            /* We create a new tensor of i1 in vnni4  format from A... */
            unsigned char *l_a_i1  = (unsigned char*)libxsmm_aligned_malloc((size_t)l_lda * (size_t)((((l_k+7)/8)*8)/8) * (size_t)l_br * LIBXSMM_TYPESIZE(l_gemm_def.a_type), 64);
            libxsmm_blasint l_ar = 0, l_am = 0, l_ak = 0;
            char *c_a = (char*) l_a;
            for (l_ar = 0; l_ar < l_br; l_ar++) {
             for (l_ak = 0; l_ak < l_k; l_ak+=4) {
              for (l_am = 0; l_am < l_m; l_am+=2) {
                  char m0k0 = (c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am+0) * 4 + 0] == 1) ? 0 : 1;
                  char m0k1 = (c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am+0) * 4 + 1] == 1) ? 0 : 1;
                  char m0k2 = (c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am+0) * 4 + 2] == 1) ? 0 : 1;
                  char m0k3 = (c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am+0) * 4 + 3] == 1) ? 0 : 1;
                  char m1k0 = (c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am+1) * 4 + 0] == 1) ? 0 : 1;
                  char m1k1 = (c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am+1) * 4 + 1] == 1) ? 0 : 1;
                  char m1k2 = (c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am+1) * 4 + 2] == 1) ? 0 : 1;
                  char m1k3 = (c_a[(l_ar * l_lda * l_k) + ((l_ak/4) * l_lda * 4) + (l_am+1) * 4 + 3] == 1) ? 0 : 1;
                  unsigned char packed = 0;
                  packed = m0k0 | (m0k1 << 1) | (m0k2 << 2) | (m0k3 << 3) | (m1k0 << 4) | (m1k1 << 5) | (m1k2 << 6) | (m1k3 << 7);
                  l_a_i1[(l_ar * l_lda * l_k/8) + ((l_ak/4) * l_lda * 4)/8 + (l_am*4)/8] = packed;
                }
              }
            }
            l_runtime_libxsmm = jit_matmul( &l_gemm_def, l_a_i1, l_b, l_c, l_c_perf, l_reps, l_file_input, &fusion_arguments );
            libxsmm_free(l_a_i1);
          }


          if (l_gemm_def.is_Amxfp4Bbf16_gemm > 0) {
            libxsmm_blasint l_ar = 0, l_am = 0, l_ak = 0, l_akk = 0;
            char *l_a_mxfp4  = (char*)libxsmm_aligned_malloc((size_t)l_lda * ((size_t)l_k/2) * (size_t)l_br, 64);
            unsigned char scale_exp = 0;
            unsigned int scale_exp_u32 = 0;
            float *scalef_ptr = (float*)&scale_exp_u32;
            float scale_expf = 0.0;
            libxsmm_bfloat16 *l_a_new = NULL;
            libxsmm_free(l_a);
            l_a  = (char*)libxsmm_aligned_malloc((size_t)l_lda * (size_t)l_k * (size_t)l_br * sizeof(libxsmm_bfloat16), 64);
            l_a_new = (libxsmm_bfloat16*)l_a;

            /* Create new A in mxfp4-vnvi2 */
            for (l_ar = 0; l_ar < l_br; l_ar++) {
              for (l_am = 0; l_am < l_m; l_am++) {
                for (l_ak = 0; l_ak < l_k/2; l_ak++) {
                  if (l_ak % 16 == 0) {
                    scale_exp = l_gemm_def.scf_u8[l_ar * l_lda * (l_k/32) + (l_ak/16) * l_lda + l_am];
                    scale_exp_u32 = (unsigned int) scale_exp;
                    scale_exp_u32 = scale_exp_u32 << 23;
                    scale_expf = *scalef_ptr;
                  }
                  for (l_akk = 0; l_akk < 2; l_akk+=2) {
                    unsigned char even = (unsigned char) (rand()%16);
                    unsigned char odd = (unsigned char) (rand()%16);
                    unsigned char result;
                    float evenf = convert_mxfp4_to_float(even) * scale_expf;
                    float oddf = convert_mxfp4_to_float(odd) * scale_expf;
                    libxsmm_bfloat16 evenbf16;
                    libxsmm_bfloat16 oddbf16;
                    libxsmm_rne_convert_fp32_bf16( &evenf, &evenbf16, 1 );
                    libxsmm_rne_convert_fp32_bf16( &oddf, &oddbf16, 1 );
                    even = even & 0x0f;
                    odd = (odd & 0x0f) << 4;
                    result = even | odd;
                    l_a_mxfp4[(l_ar * l_lda * (l_k/2)) + (l_ak * l_lda) + l_am] = result;
                    l_a_new[(l_ar * l_lda * l_k) + (l_ak * l_lda * 2) + l_am * 2 + 0] = evenbf16;
                    l_a_new[(l_ar * l_lda * l_k) + (l_ak * l_lda * 2) + l_am * 2 + 1] = oddbf16;
                  }
                }
              }
            }

            l_runtime_libxsmm = jit_matmul( &l_gemm_def, l_a_mxfp4, l_b, l_c, l_c_perf, l_reps, l_file_input, &fusion_arguments );
            libxsmm_free(l_a_mxfp4);
            l_gemm_def.a_type = LIBXSMM_DATATYPE_BF16;
            l_gemm_def.vnni_a = 1;
          }

          if (l_gemm_def.is_Anvfp4Bbf16_gemm > 0 || l_gemm_def.is_Amxhf8Bbf16_gemm > 0) {
            /* A: NVFP4 [K/2][lda] bytes (even k low nibble) with E4M3 scales [K/16][lda], resp. MXHF8 [K/2][lda][2]
             * with E8M0 scales [K/32][lda]; the gold A is its exact BF16 dequantization in VNNI2 */
            const libxsmm_blasint l_blk = (l_gemm_def.is_Anvfp4Bbf16_gemm > 0) ? 16 : 32;
            const size_t l_a_lp_size = (size_t)l_lda * (size_t)l_k * (size_t)l_br / ((l_gemm_def.is_Anvfp4Bbf16_gemm > 0) ? 2 : 1);
            unsigned char *l_a_lp = (unsigned char*)libxsmm_aligned_malloc(l_a_lp_size, 64);
            libxsmm_bfloat16 *l_a_new = NULL;
            libxsmm_blasint l_ar = 0, l_am = 0, l_ak = 0, l_akk = 0;
            memset(l_a_lp, 0, l_a_lp_size);
            libxsmm_free(l_a);
            l_a  = (char*)libxsmm_aligned_malloc((size_t)l_lda * (size_t)l_k * (size_t)l_br * sizeof(libxsmm_bfloat16), 64);
            l_a_new = (libxsmm_bfloat16*)l_a;
            for (l_ar = 0; l_ar < l_br; l_ar++) {
              for (l_ak = 0; l_ak < l_k/2; l_ak++) {
                for (l_am = 0; l_am < l_m; l_am++) {
                  const unsigned char l_scf_u8 = l_gemm_def.scf_u8[l_ar * l_lda * (l_k/l_blk) + ((2*l_ak)/l_blk) * l_lda + l_am];
                  float l_scf = 0.0f;
                  if (l_gemm_def.is_Anvfp4Bbf16_gemm > 0) {
                    const unsigned char even = (unsigned char)(rand()%16);
                    const unsigned char odd = (unsigned char)(rand()%16);
                    libxsmm_convert_hf8_f32( (const libxsmm_hfloat8*)&l_scf_u8, &l_scf, 1 );
                    l_a_lp[(l_ar * l_lda * (l_k/2)) + (l_ak * l_lda) + l_am] = (unsigned char)(even | (odd << 4));
                    for (l_akk = 0; l_akk < 2; l_akk++) {
                      const float l_val = convert_mxfp4_to_float((l_akk == 0) ? even : odd) * l_scf;
                      libxsmm_rne_convert_fp32_bf16( &l_val, &l_a_new[(l_ar * l_lda * l_k) + (l_ak * l_lda * 2) + l_am * 2 + l_akk], 1 );
                    }
                  } else {
                    libxsmm_float_uint l_scf_bits;
                    l_scf_bits.u = ((unsigned int)l_scf_u8) << 23;
                    l_scf = l_scf_bits.f;
                    for (l_akk = 0; l_akk < 2; l_akk++) {
                      /* E4M3 without NaN (S.1111.111) */
                      unsigned char l_hf8 = (unsigned char)(rand()%256);
                      float l_val = 0.0f;
                      if ((l_hf8 & 0x7f) == 0x7f) {
                        l_hf8 = (unsigned char)(l_hf8 - 1);
                      }
                      libxsmm_convert_hf8_f32( (const libxsmm_hfloat8*)&l_hf8, &l_val, 1 );
                      l_val *= l_scf;
                      l_a_lp[(l_ar * l_lda * l_k) + (l_ak * l_lda * 2) + l_am * 2 + l_akk] = l_hf8;
                      libxsmm_rne_convert_fp32_bf16( &l_val, &l_a_new[(l_ar * l_lda * l_k) + (l_ak * l_lda * 2) + l_am * 2 + l_akk], 1 );
                    }
                  }
                }
              }
            }
            l_runtime_libxsmm = jit_matmul( &l_gemm_def, l_a_lp, l_b, l_c, l_c_perf, l_reps, l_file_input, &fusion_arguments );
            libxsmm_free(l_a_lp);
            l_gemm_def.a_type = LIBXSMM_DATATYPE_BF16;
            l_gemm_def.vnni_a = 1;
          }

          if (l_gemm_def.is_Amxfp4Bfp32_gemm > 0) {
            libxsmm_blasint l_ar = 0, l_am = 0, l_ak = 0, l_akk = 0;
            char *l_a_mxfp4  = (char*)libxsmm_aligned_malloc((size_t)l_lda * ((size_t)l_k/2) * (size_t)l_br, 64);
            unsigned char scale_exp = 0;
            unsigned int scale_exp_u32 = 0;
            float *scalef_ptr = (float*)&scale_exp_u32;
            float scale_expf = 0.0;
            float *l_a_new = NULL;
            libxsmm_free(l_a);
            l_a  = (char*)libxsmm_aligned_malloc((size_t)l_lda * (size_t)l_k * (size_t)l_br * sizeof(float), 64);
            l_a_new = (float*)l_a;

            /* Create new A in mxfp4-vnvi2 */
            for (l_ar = 0; l_ar < l_br; l_ar++) {
              for (l_am = 0; l_am < l_m; l_am++) {
                for (l_ak = 0; l_ak < l_k/2; l_ak++) {
                  if (l_ak % 16 == 0) {
                    scale_exp = l_gemm_def.scf_u8[l_ar * l_lda * (l_k/32) + (l_ak/16) * l_lda + l_am];
                    scale_exp_u32 = (unsigned int) scale_exp;
                    scale_exp_u32 = scale_exp_u32 << 23;
                    scale_expf = *scalef_ptr;
                  }
                  for (l_akk = 0; l_akk < 2; l_akk+=2) {
                    unsigned char even = (unsigned char) (rand()%16);
                    unsigned char odd = (unsigned char) (rand()%16);
                    unsigned char result;
                    float evenf = convert_mxfp4_to_float(even) * scale_expf;
                    float oddf = convert_mxfp4_to_float(odd) * scale_expf;
                    even = even & 0x0f;
                    odd = (odd & 0x0f) << 4;
                    result = even | odd;
                    l_a_mxfp4[(l_ar * l_lda * (l_k/2)) + (l_ak * l_lda) + l_am] = result;
                    l_a_new[(l_ar * l_lda * l_k) + ((2 * l_ak + 0) * l_lda) + l_am] = evenf;
                    l_a_new[(l_ar * l_lda * l_k) + ((2 * l_ak + 1) * l_lda) + l_am] = oddf;
                  }
                }
              }
            }

            l_runtime_libxsmm = jit_matmul( &l_gemm_def, l_a_mxfp4, l_b, l_c, l_c_perf, l_reps, l_file_input, &fusion_arguments );
            libxsmm_free(l_a_mxfp4);
            l_gemm_def.a_type = LIBXSMM_DATATYPE_F32;
            l_gemm_def.vnni_a = 1;
          }

          if (l_gemm_def.is_Amxfp4Bi8_gemm > 0) {
            libxsmm_blasint l_ar = 0, l_am = 0, l_ak = 0, l_akk = 0;
            char *l_a_mxfp4  = (char*)libxsmm_aligned_malloc((size_t)l_lda * ((size_t)l_k/2) * (size_t)l_br, 64);
            char *l_a_new = NULL;
            libxsmm_free(l_a);
            l_a  = (char*)libxsmm_aligned_malloc((size_t)l_lda * (size_t)l_k * (size_t)l_br * sizeof(char), 64);
            l_a_new = (char*)l_a;

            /* Create new A in mxfp4-vnvi8 interleaved format */
            for (l_ar = 0; l_ar < l_br; l_ar++) {
              for (l_am = 0; l_am < l_m; l_am++) {
                for (l_ak = 0; l_ak < l_k/8; l_ak++) {
                  for (l_akk = 0; l_akk < 8; l_akk+=2) {
                    unsigned char even = (rand()%16);
                    unsigned char odd = (rand()%16);
                    unsigned char result;
                    libxsmm_blasint l_k0 = l_ak * 8 + l_akk/2 + 0;
                    libxsmm_blasint l_k1 = l_ak * 8 + l_akk/2 + 4;
                    char evench = convert_mxfp4_to_char(even);
                    char oddch = convert_mxfp4_to_char(odd);
                    even = even & 0x0f;
                    odd = (odd & 0x0f) << 4;
                    result = even | odd;
                    l_a_mxfp4[(l_ar * l_lda * (l_k/2)) + ((l_k0/8) * l_lda * 4) + l_am * 4 + (l_k0%4)] = result;
                    l_a_new[(l_ar * l_lda * l_k) + ((l_k0/32) * l_lda * 32) + l_am * 32 + (l_k0%32)] = evench;
                    l_a_new[(l_ar * l_lda * l_k) + ((l_k1/32) * l_lda * 32) + l_am * 32 + (l_k1%32)] = oddch;
                  }
                }
              }
            }

            l_runtime_libxsmm = jit_matmul( &l_gemm_def, l_a_mxfp4, l_b, l_c, l_c_perf, l_reps, l_file_input, &fusion_arguments );
            libxsmm_free(l_a_mxfp4);
            l_gemm_def.a_type = LIBXSMM_DATATYPE_I8;
            l_gemm_def.vnni_a = 1;
          }

          if (l_gemm_def.is_Amxfp4Bmxfp4_gemm > 0 || l_gemm_def.is_Anvfp4Bnvfp4_gemm > 0 || l_gemm_def.is_Afmxfp4Bfmxfp4_gemm > 0) {
            libxsmm_blasint l_ar = 0, l_am = 0, l_ak = 0, l_akk = 0;
            unsigned char *l_a_mxfp4  = (unsigned char*)libxsmm_aligned_malloc((size_t)l_lda * ((size_t)l_k/2) * (size_t)l_br, 64);
            unsigned char *l_a_new = NULL;
            unsigned char *l_b_mxfp4  = (unsigned char*)libxsmm_aligned_malloc((size_t)l_ldb * ((size_t)l_k/2) * (size_t)l_br, 64);
            unsigned char *l_b_new = NULL;
            libxsmm_free(l_a);
            libxsmm_free(l_b);
            l_a  = (char*)libxsmm_aligned_malloc((size_t)l_lda * (size_t)l_k * (size_t)l_br * sizeof(char), 64);
            l_a_new = (unsigned char*)l_a;
            l_b  = (char*)libxsmm_aligned_malloc((size_t)l_ldb * (size_t)l_k * (size_t)l_br * sizeof(char), 64);
            l_b_new = (unsigned char*)l_b;

            /* Create new A in mxfp4-vnni8 interleaved format */
            for (l_ar = 0; l_ar < l_br; l_ar++) {
              for (l_am = 0; l_am < l_m; l_am++) {
                for (l_ak = 0; l_ak < l_k/8; l_ak++) {
                  for (l_akk = 0; l_akk < 8; l_akk+=2) {
                    unsigned char even = (rand()%16);
                    unsigned char odd = (rand()%16);
                    unsigned char result;
                    libxsmm_blasint g_k = l_ak * 8 + l_akk;
                    unsigned char evench = convert_mxfp4_to_bf8(even);
                    unsigned char oddch = convert_mxfp4_to_bf8(odd);
                    even = even & 0x0f;
                    odd = (odd & 0x0f) << 4;
                    result = even | odd;
                    l_a_mxfp4[(l_ar * l_lda * (l_k/2)) + (l_ak * l_lda * 4) + l_am * 4 + l_akk/2] = result;
                    l_a_new[(l_ar * l_lda * l_k) + (g_k/l_divider * l_lda * l_divider) + l_am * l_divider + g_k % l_divider + 0] = evench;
                    l_a_new[(l_ar * l_lda * l_k) + (g_k/l_divider * l_lda * l_divider) + l_am * l_divider + g_k % l_divider + 1] = oddch;
                  }
                }
              }
            }

            /* Create new B in mxfp4-vnni8 interleaved format */
            for (l_ar = 0; l_ar < l_br; l_ar++) {
              for (l_am = 0; l_am < l_n; l_am++) {
                for (l_ak = 0; l_ak < l_k/8; l_ak++) {
                  for (l_akk = 0; l_akk < 8; l_akk+=2) {
                    unsigned char even = (rand()%16);
                    unsigned char odd = (rand()%16);
                    unsigned char result;
                    libxsmm_blasint g_k = l_ak * 8 + l_akk;
                    unsigned char evench = convert_mxfp4_to_bf8(even);
                    unsigned char oddch = convert_mxfp4_to_bf8(odd);
                    even = even & 0x0f;
                    odd = (odd & 0x0f) << 4;
                    result = even | odd;
                    l_b_mxfp4[(l_ar * l_ldb * (l_k/2)) + (l_ak * l_ldb * 4) + l_am * 4 + l_akk/2] = result;
                    l_b_new[(l_ar * l_ldb * l_k) + ((g_k/l_divider) * l_ldb * l_divider) + l_am * l_divider + g_k % l_divider + 0] = evench;
                    l_b_new[(l_ar * l_ldb * l_k) + ((g_k/l_divider) * l_ldb * l_divider) + l_am * l_divider + g_k % l_divider + 1] = oddch;
                  }
                }
              }
            }

            /* For Cmxfp4: use properly MXFP4-sized buffers for JIT to catch OOB writes */
            if (l_gemm_def.is_Cmxfp4 > 0) {
              char *l_c_mxfp4_jit = (char*)libxsmm_aligned_malloc((size_t)(l_ldc/2) * (size_t)l_n, 64);
              char *l_c_perf_mxfp4_jit = (char*)libxsmm_aligned_malloc((size_t)(l_ldc/2) * (size_t)l_n, 64);
              l_runtime_libxsmm = jit_matmul( &l_gemm_def, l_a_mxfp4, l_b_mxfp4, l_c_mxfp4_jit, l_c_perf_mxfp4_jit, l_reps, l_file_input, &fusion_arguments );
              /* Dequantize JIT MXFP4 C output back to F32 for comparison */
              {
                libxsmm_blasint l_cj, l_ci, l_cp;
                float *f32_c = (float*)l_c;
                unsigned char *mxfp4_c = (unsigned char*)l_c_mxfp4_jit;
                unsigned char *scf_c = l_gemm_def.scf_c_u8;
                for (l_cj = 0; l_cj < l_n; l_cj++) {
                  for (l_ci = 0; l_ci < l_m; l_ci += 32) {
                    unsigned char scale_byte = scf_c[l_cj * (l_ldc/32) + l_ci/32];
                    unsigned int scale_u32 = (unsigned int)scale_byte << 23;
                    float scale_f;
                    memcpy(&scale_f, &scale_u32, sizeof(scale_f));
                    for (l_cp = 0; l_cp < 16; l_cp++) {
                      unsigned char packed = mxfp4_c[l_cj * (l_ldc/2) + l_ci/2 + l_cp];
                      unsigned char lo_nib = packed & 0x0F;
                      unsigned char hi_nib = (packed >> 4) & 0x0F;
                      f32_c[l_cj * l_ldc + l_ci + 2*l_cp]     = convert_mxfp4_to_float(lo_nib) * scale_f;
                      f32_c[l_cj * l_ldc + l_ci + 2*l_cp + 1] = convert_mxfp4_to_float(hi_nib) * scale_f;
                    }
                  }
                }
              }
              libxsmm_free(l_c_mxfp4_jit);
              libxsmm_free(l_c_perf_mxfp4_jit);
            } else {
              l_runtime_libxsmm = jit_matmul( &l_gemm_def, l_a_mxfp4, l_b_mxfp4, l_c, l_c_perf, l_reps, l_file_input, &fusion_arguments );
            }
            libxsmm_free(l_a_mxfp4);
            libxsmm_free(l_b_mxfp4);
            l_gemm_def.a_type = LIBXSMM_DATATYPE_BF8;
            l_gemm_def.b_type = LIBXSMM_DATATYPE_BF8;
            l_gemm_def.vnni_a = 1;
            l_gemm_def.vnni_b = 1;
          }

          if (l_gemm_def.is_Amxint4Bmxint4_gemm > 0 || l_gemm_def.is_Afmxint4Bfmxint4_gemm > 0) {
            libxsmm_blasint l_ar = 0, l_am = 0, l_ak = 0, l_akk = 0;
            unsigned char *l_a_new = NULL;
            unsigned char *l_b_new = NULL;
            libxsmm_free(l_a);
            libxsmm_free(l_b);
            /* the reference consumes the same packed nibbles as the JIT kernel, so a single
               VNNI8 buffer per operand is enough here */
            l_a  = (char*)libxsmm_aligned_malloc((size_t)l_lda * ((size_t)l_k/2) * (size_t)l_br, 64);
            l_a_new = (unsigned char*)l_a;
            l_b  = (char*)libxsmm_aligned_malloc((size_t)l_ldb * ((size_t)l_k/2) * (size_t)l_br, 64);
            l_b_new = (unsigned char*)l_b;

            for (l_ar = 0; l_ar < l_br; l_ar++) {
              for (l_am = 0; l_am < l_m; l_am++) {
                for (l_ak = 0; l_ak < l_k/8; l_ak++) {
                  for (l_akk = 0; l_akk < 8; l_akk+=2) {
                    unsigned char even = (unsigned char)(rand()%16);
                    unsigned char odd  = (unsigned char)(rand()%16);
                    l_a_new[(l_ar * l_lda * (l_k/2)) + (l_ak * l_lda * 4) + l_am * 4 + l_akk/2] = (unsigned char)((even & 0x0f) | ((odd & 0x0f) << 4));
                  }
                }
              }
            }
            for (l_ar = 0; l_ar < l_br; l_ar++) {
              for (l_am = 0; l_am < l_n; l_am++) {
                for (l_ak = 0; l_ak < l_k/8; l_ak++) {
                  for (l_akk = 0; l_akk < 8; l_akk+=2) {
                    unsigned char even = (unsigned char)(rand()%16);
                    unsigned char odd  = (unsigned char)(rand()%16);
                    l_b_new[(l_ar * l_ldb * (l_k/2)) + (l_ak * l_ldb * 4) + l_am * 4 + l_akk/2] = (unsigned char)((even & 0x0f) | ((odd & 0x0f) << 4));
                  }
                }
              }
            }

            l_runtime_libxsmm = jit_matmul( &l_gemm_def, l_a, l_b, l_c, l_c_perf, l_reps, l_file_input, &fusion_arguments );
            l_gemm_def.vnni_a = 1;
            l_gemm_def.vnni_b = 1;
          }

          if (l_gemm_def.is_Amxbf8Bmxbf8_gemm > 0) {
            unsigned char *l_a_new = NULL;
            unsigned char *l_b_new = NULL;
            libxsmm_blasint l_ar = 0, l_am = 0, l_ak = 0;
            /* for mixed MXFP8 the B operand may carry the other FP8 flavor (MXHF8) */
            int l_b_is_hf8 = (l_gemm_def.b_type == LIBXSMM_DATATYPE_MXHF8) ? 1 : 0;
            libxsmm_free(l_a);
            libxsmm_free(l_b);
            l_a  = (char*)libxsmm_aligned_malloc((size_t)l_lda * (size_t)l_k * (size_t)l_br * sizeof(char), 64);
            l_a_new = (unsigned char*)l_a;
            l_b  = (char*)libxsmm_aligned_malloc((size_t)l_ldb * (size_t)l_k * (size_t)l_br * sizeof(char), 64);
            l_b_new = (unsigned char*)l_b;

            /* Create new A in mxfp8-vnni4 interleaved format */
            for (l_ar = 0; l_ar < l_br; l_ar++) {
              for (l_ak = 0; l_ak < l_k/4; l_ak++) {
                for (l_am = 0; l_am < l_m; l_am++) {
                  union libxsmm_bfloat8_f16 tmp/* = { 0 }*/;

                  tmp.hf = libxsmm_convert_f32_to_f16( (float)get_random_posneg_p5_num() );
                  l_a_new[(l_ar * l_lda * l_k) + (l_ak * l_lda * 4) + (l_am * 4) + 0] = tmp.i[1];
                  tmp.hf = libxsmm_convert_f32_to_f16( (float)get_random_posneg_p5_num() );
                  l_a_new[(l_ar * l_lda * l_k) + (l_ak * l_lda * 4) + (l_am * 4) + 1] = tmp.i[1];
                  tmp.hf = libxsmm_convert_f32_to_f16( (float)get_random_posneg_p5_num() );
                  l_a_new[(l_ar * l_lda * l_k) + (l_ak * l_lda * 4) + (l_am * 4) + 2] = tmp.i[1];
                  tmp.hf = libxsmm_convert_f32_to_f16( (float)get_random_posneg_p5_num() );
                  l_a_new[(l_ar * l_lda * l_k) + (l_ak * l_lda * 4) + (l_am * 4) + 3] = tmp.i[1];
                }
              }
            }

            /* Create new B in mxfp8-vnni4 interleaved format */
            for (l_ar = 0; l_ar < l_br; l_ar++) {
              for (l_ak = 0; l_ak < l_k/4; l_ak++) {
                for (l_am = 0; l_am < l_n; l_am++) {
                  if ( l_b_is_hf8 != 0 ) {
                    float l_fb[4];
                    l_fb[0] = (float)get_random_posneg_p5_num();
                    l_fb[1] = (float)get_random_posneg_p5_num();
                    l_fb[2] = (float)get_random_posneg_p5_num();
                    l_fb[3] = (float)get_random_posneg_p5_num();
                    libxsmm_rne_convert_fp32_hf8( l_fb, (libxsmm_hfloat8*)&l_b_new[(l_ar * l_ldb * l_k) + (l_ak * l_ldb * 4) + (l_am * 4)], 4 );
                  } else {
                    union libxsmm_bfloat8_f16 tmp/* = { 0 }*/;

                    tmp.hf = libxsmm_convert_f32_to_f16( (float)get_random_posneg_p5_num() );
                    l_b_new[(l_ar * l_ldb * l_k) + (l_ak * l_ldb * 4) + (l_am * 4) + 0] = tmp.i[1];
                    tmp.hf = libxsmm_convert_f32_to_f16( (float)get_random_posneg_p5_num() );
                    l_b_new[(l_ar * l_ldb * l_k) + (l_ak * l_ldb * 4) + (l_am * 4) + 1] = tmp.i[1];
                    tmp.hf = libxsmm_convert_f32_to_f16( (float)get_random_posneg_p5_num() );
                    l_b_new[(l_ar * l_ldb * l_k) + (l_ak * l_ldb * 4) + (l_am * 4) + 2] = tmp.i[1];
                    tmp.hf = libxsmm_convert_f32_to_f16( (float)get_random_posneg_p5_num() );
                    l_b_new[(l_ar * l_ldb * l_k) + (l_ak * l_ldb * 4) + (l_am * 4) + 3] = tmp.i[1];
                  }
                }
              }
            }

            /* For Cmxbf8: use properly mxbf8-sized buffers for JIT */
            if (l_gemm_def.is_Cmxbf8 > 0) {
              char *l_c_mxfp8_jit = (char*)libxsmm_aligned_malloc((size_t)l_ldc * (size_t)l_n, 64);
              char *l_c_perf_mxfp8_jit = (char*)libxsmm_aligned_malloc((size_t)l_ldc * (size_t)l_n, 64);
              l_runtime_libxsmm = jit_matmul( &l_gemm_def, l_a_new, l_b_new, l_c_mxfp8_jit, l_c_perf_mxfp8_jit, l_reps, l_file_input, &fusion_arguments );
              /* Dequantize JIT mxbf8 C output back to F32 for comparison */
              {
                libxsmm_blasint l_cj, l_ci, l_cp;
                float *f32_c = (float*)l_c;
                unsigned char *mxfp8_c = (unsigned char*)l_c_mxfp8_jit;
                unsigned char *scf_c = l_gemm_def.scf_c_u8;
                for (l_cj = 0; l_cj < l_n; l_cj++) {
                  for (l_ci = 0; l_ci < l_m; l_ci += 32) {
                    unsigned char scale_byte = scf_c[l_cj * (l_ldc/32) + l_ci/32];
                    unsigned int scale_u32 = (unsigned int)scale_byte << 23;
                    float scale_f;
                    memcpy(&scale_f, &scale_u32, sizeof(scale_f));
                    for (l_cp = 0; l_cp < 32; l_cp++) {
                      float elem_f;
                      libxsmm_convert_bf8_f32( (const libxsmm_bfloat8*)&mxfp8_c[l_cj * l_ldc + l_ci + l_cp], &elem_f, 1 );
                      f32_c[l_cj * l_ldc + l_ci + l_cp] = elem_f * scale_f;
                    }
                  }
                }
              }
              libxsmm_free(l_c_mxfp8_jit);
              libxsmm_free(l_c_perf_mxfp8_jit);
            } else {
              l_runtime_libxsmm = jit_matmul( &l_gemm_def, l_a_new, l_b_new, l_c, l_c_perf, l_reps, l_file_input, &fusion_arguments );
            }

            l_gemm_def.a_type = LIBXSMM_DATATYPE_BF8;
            l_gemm_def.b_type = (l_b_is_hf8 != 0) ? LIBXSMM_DATATYPE_HF8 : LIBXSMM_DATATYPE_BF8;
            l_gemm_def.vnni_a = 1;
            l_gemm_def.vnni_b = 1;
          }

          if (l_gemm_def.is_Amxint8Bmxint8_gemm > 0) {
            unsigned char *l_a_new = NULL;
            unsigned char *l_b_new = NULL;
            const int l_a_uns = (l_gemm_def.a_type == LIBXSMM_DATATYPE_MXUINT8) ? 1 : 0;
            const int l_b_uns = (l_gemm_def.b_type == LIBXSMM_DATATYPE_MXUINT8) ? 1 : 0;
            libxsmm_blasint l_ar = 0, l_am = 0, l_ak = 0, l_ap = 0;
            libxsmm_free(l_a);
            libxsmm_free(l_b);
            l_a  = (char*)libxsmm_aligned_malloc((size_t)l_lda * (size_t)l_k * (size_t)l_br * sizeof(char), 64);
            l_a_new = (unsigned char*)l_a;
            l_b  = (char*)libxsmm_aligned_malloc((size_t)l_ldb * (size_t)l_k * (size_t)l_br * sizeof(char), 64);
            l_b_new = (unsigned char*)l_b;

            /* Create new A in mxint8-vnni4 interleaved format */
            for (l_ar = 0; l_ar < l_br; l_ar++) {
              for (l_ak = 0; l_ak < l_k/4; l_ak++) {
                for (l_am = 0; l_am < l_m; l_am++) {
                  for (l_ap = 0; l_ap < 4; l_ap++) {
                    l_a_new[(l_ar * l_lda * l_k) + (l_ak * l_lda * 4) + (l_am * 4) + l_ap] =
                      (unsigned char)((l_a_uns != 0) ? (rand() % 256) : ((rand() % 255) - 127));
                  }
                }
              }
            }

            /* Create new B in mxint8-vnni4 interleaved format */
            for (l_ar = 0; l_ar < l_br; l_ar++) {
              for (l_ak = 0; l_ak < l_k/4; l_ak++) {
                for (l_am = 0; l_am < l_n; l_am++) {
                  for (l_ap = 0; l_ap < 4; l_ap++) {
                    l_b_new[(l_ar * l_ldb * l_k) + (l_ak * l_ldb * 4) + (l_am * 4) + l_ap] =
                      (unsigned char)((l_b_uns != 0) ? (rand() % 256) : ((rand() % 255) - 127));
                  }
                }
              }
            }

            l_runtime_libxsmm = jit_matmul( &l_gemm_def, l_a_new, l_b_new, l_c, l_c_perf, l_reps, l_file_input, &fusion_arguments );
          }

          if (l_gemm_def.is_Amxhf8Bmxhf8_gemm > 0) {
            unsigned char *l_a_new = NULL;
            unsigned char *l_b_new = NULL;
            libxsmm_blasint l_ar = 0, l_am = 0, l_ak = 0;
            /* for mixed MXFP8 the B operand may carry the other FP8 flavor (MXBF8) */
            int l_b_is_bf8 = (l_gemm_def.b_type == LIBXSMM_DATATYPE_MXBF8) ? 1 : 0;
            libxsmm_free(l_a);
            libxsmm_free(l_b);
            l_a  = (char*)libxsmm_aligned_malloc((size_t)l_lda * (size_t)l_k * (size_t)l_br * sizeof(char), 64);
            l_a_new = (unsigned char*)l_a;
            l_b  = (char*)libxsmm_aligned_malloc((size_t)l_ldb * (size_t)l_k * (size_t)l_br * sizeof(char), 64);
            l_b_new = (unsigned char*)l_b;

            /* Create new A in mxfp8-vnni4 interleaved format */
            for (l_ar = 0; l_ar < l_br; l_ar++) {
              for (l_ak = 0; l_ak < l_k/4; l_ak++) {
                for (l_am = 0; l_am < l_m; l_am++) {
                  float l_fa[4];
                  l_fa[0] = (float)get_random_posneg_p5_num();
                  l_fa[1] = (float)get_random_posneg_p5_num();
                  l_fa[2] = (float)get_random_posneg_p5_num();
                  l_fa[3] = (float)get_random_posneg_p5_num();
                  libxsmm_rne_convert_fp32_hf8( l_fa, (libxsmm_hfloat8*)&l_a_new[(l_ar * l_lda * l_k) + (l_ak * l_lda * 4) + (l_am * 4)], 4 );
                }
              }
            }

            /* Create new B in mxfp8-vnni4 interleaved format */
            for (l_ar = 0; l_ar < l_br; l_ar++) {
              for (l_ak = 0; l_ak < l_k/4; l_ak++) {
                for (l_am = 0; l_am < l_n; l_am++) {
                  if ( l_b_is_bf8 != 0 ) {
                    union libxsmm_bfloat8_f16 tmp/* = { 0 }*/;

                    tmp.hf = libxsmm_convert_f32_to_f16( (float)get_random_posneg_p5_num() );
                    l_b_new[(l_ar * l_ldb * l_k) + (l_ak * l_ldb * 4) + (l_am * 4) + 0] = tmp.i[1];
                    tmp.hf = libxsmm_convert_f32_to_f16( (float)get_random_posneg_p5_num() );
                    l_b_new[(l_ar * l_ldb * l_k) + (l_ak * l_ldb * 4) + (l_am * 4) + 1] = tmp.i[1];
                    tmp.hf = libxsmm_convert_f32_to_f16( (float)get_random_posneg_p5_num() );
                    l_b_new[(l_ar * l_ldb * l_k) + (l_ak * l_ldb * 4) + (l_am * 4) + 2] = tmp.i[1];
                    tmp.hf = libxsmm_convert_f32_to_f16( (float)get_random_posneg_p5_num() );
                    l_b_new[(l_ar * l_ldb * l_k) + (l_ak * l_ldb * 4) + (l_am * 4) + 3] = tmp.i[1];
                  } else {
                    float l_fb[4];
                    l_fb[0] = (float)get_random_posneg_p5_num();
                    l_fb[1] = (float)get_random_posneg_p5_num();
                    l_fb[2] = (float)get_random_posneg_p5_num();
                    l_fb[3] = (float)get_random_posneg_p5_num();
                    libxsmm_rne_convert_fp32_hf8( l_fb, (libxsmm_hfloat8*)&l_b_new[(l_ar * l_ldb * l_k) + (l_ak * l_ldb * 4) + (l_am * 4)], 4 );
                  }
                }
              }
            }

            l_runtime_libxsmm = jit_matmul( &l_gemm_def, l_a_new, l_b_new, l_c, l_c_perf, l_reps, l_file_input, &fusion_arguments );

            l_gemm_def.a_type = LIBXSMM_DATATYPE_HF8;
            l_gemm_def.b_type = (l_b_is_bf8 != 0) ? LIBXSMM_DATATYPE_BF8 : LIBXSMM_DATATYPE_HF8;
            l_gemm_def.vnni_a = 1;
            l_gemm_def.vnni_b = 1;
          }

          if (l_gemm_def.is_Amxhf6Bmxhf6_gemm > 0) {
            libxsmm_blasint l_ar = 0, l_am = 0, l_ak = 0;
            unsigned char *l_a_mxfp6  = (unsigned char*)libxsmm_aligned_malloc((size_t)((l_lda*6)/8) * (size_t)l_k * (size_t)l_br, 64);
            unsigned char *l_a_new = NULL;
            unsigned char *l_b_mxfp6  = (unsigned char*)libxsmm_aligned_malloc((size_t)((l_ldb*6)/8) * (size_t)l_k * (size_t)l_br, 64);
            unsigned char *l_b_new = NULL;
            libxsmm_free(l_a);
            libxsmm_free(l_b);
            l_a  = (char*)libxsmm_aligned_malloc((size_t)l_lda * (size_t)l_k * (size_t)l_br * sizeof(char), 64);
            l_a_new = (unsigned char*)l_a;
            l_b  = (char*)libxsmm_aligned_malloc((size_t)l_ldb * (size_t)l_k * (size_t)l_br * sizeof(char), 64);
            l_b_new = (unsigned char*)l_b;

            /* Create new A in mxfp6-vnni4 interleaved format */
            for (l_ar = 0; l_ar < l_br; l_ar++) {
              for (l_ak = 0; l_ak < l_k/4; l_ak++) {
                for (l_am = 0; l_am < l_m; l_am++) {
                  unsigned int value = 0x0;
                  unsigned char* valptr = (unsigned char*)&value;
                  unsigned char val0 = (unsigned char)(rand() % 64 );
                  unsigned char val1 = (unsigned char)(rand() % 64 );
                  unsigned char val2 = (unsigned char)(rand() % 64 );
                  unsigned char val3 = (unsigned char)(rand() % 64 );

                  value |= (val0 & 0x3f);
                  value |= (val1 & 0x3f) << 6;
                  value |= (val2 & 0x3f) << 12;
                  value |= (val3 & 0x3f) << 18;

                  l_a_mxfp6[(l_ar * ((l_lda*6)/8) * l_k) + (l_ak * l_lda * 3) + (l_am * 3) + 0] = valptr[0];
                  l_a_mxfp6[(l_ar * ((l_lda*6)/8) * l_k) + (l_ak * l_lda * 3) + (l_am * 3) + 1] = valptr[1];
                  l_a_mxfp6[(l_ar * ((l_lda*6)/8) * l_k) + (l_ak * l_lda * 3) + (l_am * 3) + 2] = valptr[2];

                  l_a_new[(l_ar * l_lda * l_k) + (l_ak * l_lda * 4) + (l_am * 4) + 0] = (l_gemm_def.a_type == LIBXSMM_DATATYPE_MXBF6) ? convert_f6_e3m2_to_hf8( val0 ) : convert_fp6_e2m3_to_hf8( val0 );
                  l_a_new[(l_ar * l_lda * l_k) + (l_ak * l_lda * 4) + (l_am * 4) + 1] = (l_gemm_def.a_type == LIBXSMM_DATATYPE_MXBF6) ? convert_f6_e3m2_to_hf8( val1 ) : convert_fp6_e2m3_to_hf8( val1 );
                  l_a_new[(l_ar * l_lda * l_k) + (l_ak * l_lda * 4) + (l_am * 4) + 2] = (l_gemm_def.a_type == LIBXSMM_DATATYPE_MXBF6) ? convert_f6_e3m2_to_hf8( val2 ) : convert_fp6_e2m3_to_hf8( val2 );
                  l_a_new[(l_ar * l_lda * l_k) + (l_ak * l_lda * 4) + (l_am * 4) + 3] = (l_gemm_def.a_type == LIBXSMM_DATATYPE_MXBF6) ? convert_f6_e3m2_to_hf8( val3 ) : convert_fp6_e2m3_to_hf8( val3 );
                }
              }
            }

            /* Create new B in mxfp6-vnni4 interleaved format */
            for (l_ar = 0; l_ar < l_br; l_ar++) {
              for (l_ak = 0; l_ak < l_k/4; l_ak++) {
                for (l_am = 0; l_am < l_n; l_am++) {
                  unsigned int value = 0x0;
                  unsigned char* valptr = (unsigned char*)&value;
                  unsigned char val0 = (unsigned char)(rand() % 64 );
                  unsigned char val1 = (unsigned char)(rand() % 64 );
                  unsigned char val2 = (unsigned char)(rand() % 64 );
                  unsigned char val3 = (unsigned char)(rand() % 64 );

                  value |= (val0 & 0x3f);
                  value |= (val1 & 0x3f) << 6;
                  value |= (val2 & 0x3f) << 12;
                  value |= (val3 & 0x3f) << 18;

                  l_b_mxfp6[(l_ar * ((l_ldb*6)/8) * l_k) + (l_ak * l_ldb * 3) + (l_am * 3) + 0] = valptr[0];
                  l_b_mxfp6[(l_ar * ((l_ldb*6)/8) * l_k) + (l_ak * l_ldb * 3) + (l_am * 3) + 1] = valptr[1];
                  l_b_mxfp6[(l_ar * ((l_ldb*6)/8) * l_k) + (l_ak * l_ldb * 3) + (l_am * 3) + 2] = valptr[2];

                  l_b_new[(l_ar * l_ldb * l_k) + (l_ak * l_ldb * 4) + (l_am * 4) + 0] = (l_gemm_def.b_type == LIBXSMM_DATATYPE_MXBF6) ? convert_f6_e3m2_to_hf8( val0 ) : convert_fp6_e2m3_to_hf8( val0 );
                  l_b_new[(l_ar * l_ldb * l_k) + (l_ak * l_ldb * 4) + (l_am * 4) + 1] = (l_gemm_def.b_type == LIBXSMM_DATATYPE_MXBF6) ? convert_f6_e3m2_to_hf8( val1 ) : convert_fp6_e2m3_to_hf8( val1 );
                  l_b_new[(l_ar * l_ldb * l_k) + (l_ak * l_ldb * 4) + (l_am * 4) + 2] = (l_gemm_def.b_type == LIBXSMM_DATATYPE_MXBF6) ? convert_f6_e3m2_to_hf8( val2 ) : convert_fp6_e2m3_to_hf8( val2 );
                  l_b_new[(l_ar * l_ldb * l_k) + (l_ak * l_ldb * 4) + (l_am * 4) + 3] = (l_gemm_def.b_type == LIBXSMM_DATATYPE_MXBF6) ? convert_f6_e3m2_to_hf8( val3 ) : convert_fp6_e2m3_to_hf8( val3 );
                }
              }
            }

            l_runtime_libxsmm = jit_matmul( &l_gemm_def, l_a_mxfp6, l_b_mxfp6, l_c, l_c_perf, l_reps, l_file_input, &fusion_arguments );

            libxsmm_free(l_a_mxfp6);
            libxsmm_free(l_b_mxfp6);
            l_gemm_def.a_type = LIBXSMM_DATATYPE_HF8;
            l_gemm_def.b_type = LIBXSMM_DATATYPE_HF8;
            l_gemm_def.vnni_a = 1;
            l_gemm_def.vnni_b = 1;
          }

          if (l_gemm_def.is_Amxbf6Bmxbf6_gemm > 0) {
            libxsmm_blasint l_ar = 0, l_am = 0, l_ak = 0;
            unsigned char *l_a_mxfp6  = (unsigned char*)libxsmm_aligned_malloc((size_t)((l_lda*6)/8) * (size_t)l_k * (size_t)l_br, 64);
            unsigned char *l_a_new = NULL;
            unsigned char *l_b_mxfp6  = (unsigned char*)libxsmm_aligned_malloc((size_t)((l_ldb*6)/8) * (size_t)l_k * (size_t)l_br, 64);
            unsigned char *l_b_new = NULL;
            libxsmm_free(l_a);
            libxsmm_free(l_b);
            l_a  = (char*)libxsmm_aligned_malloc((size_t)l_lda * (size_t)l_k * (size_t)l_br * sizeof(char), 64);
            l_a_new = (unsigned char*)l_a;
            l_b  = (char*)libxsmm_aligned_malloc((size_t)l_ldb * (size_t)l_k * (size_t)l_br * sizeof(char), 64);
            l_b_new = (unsigned char*)l_b;

            /* Create new A in mxfp6-vnni4 interleaved format */
            for (l_ar = 0; l_ar < l_br; l_ar++) {
              for (l_ak = 0; l_ak < l_k/4; l_ak++) {
                for (l_am = 0; l_am < l_m; l_am++) {
                  unsigned int value = 0x0;
                  unsigned char* valptr = (unsigned char*)&value;
                  unsigned char val0 = (unsigned char)(rand() % 64 );
                  unsigned char val1 = (unsigned char)(rand() % 64 );
                  unsigned char val2 = (unsigned char)(rand() % 64 );
                  unsigned char val3 = (unsigned char)(rand() % 64 );

                  value |= (val0 & 0x3f);
                  value |= (val1 & 0x3f) << 6;
                  value |= (val2 & 0x3f) << 12;
                  value |= (val3 & 0x3f) << 18;

                  l_a_mxfp6[(l_ar * ((l_lda*6)/8) * l_k) + (l_ak * l_lda * 3) + (l_am * 3) + 0] = valptr[0];
                  l_a_mxfp6[(l_ar * ((l_lda*6)/8) * l_k) + (l_ak * l_lda * 3) + (l_am * 3) + 1] = valptr[1];
                  l_a_mxfp6[(l_ar * ((l_lda*6)/8) * l_k) + (l_ak * l_lda * 3) + (l_am * 3) + 2] = valptr[2];

                  l_a_new[(l_ar * l_lda * l_k) + (l_ak * l_lda * 4) + (l_am * 4) + 0] = (l_gemm_def.a_type == LIBXSMM_DATATYPE_MXHF6) ? convert_fp6_e2m3_to_hf8( val0 ) : convert_f6_e3m2_to_hf8( val0 );
                  l_a_new[(l_ar * l_lda * l_k) + (l_ak * l_lda * 4) + (l_am * 4) + 1] = (l_gemm_def.a_type == LIBXSMM_DATATYPE_MXHF6) ? convert_fp6_e2m3_to_hf8( val1 ) : convert_f6_e3m2_to_hf8( val1 );
                  l_a_new[(l_ar * l_lda * l_k) + (l_ak * l_lda * 4) + (l_am * 4) + 2] = (l_gemm_def.a_type == LIBXSMM_DATATYPE_MXHF6) ? convert_fp6_e2m3_to_hf8( val2 ) : convert_f6_e3m2_to_hf8( val2 );
                  l_a_new[(l_ar * l_lda * l_k) + (l_ak * l_lda * 4) + (l_am * 4) + 3] = (l_gemm_def.a_type == LIBXSMM_DATATYPE_MXHF6) ? convert_fp6_e2m3_to_hf8( val3 ) : convert_f6_e3m2_to_hf8( val3 );
                }
              }
            }

            /* Create new B in mxfp6-vnni4 interleaved format */
            for (l_ar = 0; l_ar < l_br; l_ar++) {
              for (l_ak = 0; l_ak < l_k/4; l_ak++) {
                for (l_am = 0; l_am < l_n; l_am++) {
                  unsigned int value = 0x0;
                  unsigned char* valptr = (unsigned char*)&value;
                  unsigned char val0 = (unsigned char)(rand() % 64 );
                  unsigned char val1 = (unsigned char)(rand() % 64 );
                  unsigned char val2 = (unsigned char)(rand() % 64 );
                  unsigned char val3 = (unsigned char)(rand() % 64 );

                  value |= (val0 & 0x3f);
                  value |= (val1 & 0x3f) << 6;
                  value |= (val2 & 0x3f) << 12;
                  value |= (val3 & 0x3f) << 18;

                  l_b_mxfp6[(l_ar * ((l_ldb*6)/8) * l_k) + (l_ak * l_ldb * 3) + (l_am * 3) + 0] = valptr[0];
                  l_b_mxfp6[(l_ar * ((l_ldb*6)/8) * l_k) + (l_ak * l_ldb * 3) + (l_am * 3) + 1] = valptr[1];
                  l_b_mxfp6[(l_ar * ((l_ldb*6)/8) * l_k) + (l_ak * l_ldb * 3) + (l_am * 3) + 2] = valptr[2];

                  l_b_new[(l_ar * l_ldb * l_k) + (l_ak * l_ldb * 4) + (l_am * 4) + 0] = (l_gemm_def.b_type == LIBXSMM_DATATYPE_MXHF6) ? convert_fp6_e2m3_to_hf8( val0 ) : convert_f6_e3m2_to_hf8( val0 );
                  l_b_new[(l_ar * l_ldb * l_k) + (l_ak * l_ldb * 4) + (l_am * 4) + 1] = (l_gemm_def.b_type == LIBXSMM_DATATYPE_MXHF6) ? convert_fp6_e2m3_to_hf8( val1 ) : convert_f6_e3m2_to_hf8( val1 );
                  l_b_new[(l_ar * l_ldb * l_k) + (l_ak * l_ldb * 4) + (l_am * 4) + 2] = (l_gemm_def.b_type == LIBXSMM_DATATYPE_MXHF6) ? convert_fp6_e2m3_to_hf8( val2 ) : convert_f6_e3m2_to_hf8( val2 );
                  l_b_new[(l_ar * l_ldb * l_k) + (l_ak * l_ldb * 4) + (l_am * 4) + 3] = (l_gemm_def.b_type == LIBXSMM_DATATYPE_MXHF6) ? convert_fp6_e2m3_to_hf8( val3 ) : convert_f6_e3m2_to_hf8( val3 );
                }
              }
            }

            l_runtime_libxsmm = jit_matmul( &l_gemm_def, l_a_mxfp6, l_b_mxfp6, l_c, l_c_perf, l_reps, l_file_input, &fusion_arguments );

            libxsmm_free(l_a_mxfp6);
            libxsmm_free(l_b_mxfp6);
            l_gemm_def.a_type = LIBXSMM_DATATYPE_HF8;
            l_gemm_def.b_type = LIBXSMM_DATATYPE_HF8;
            l_gemm_def.vnni_a = 1;
            l_gemm_def.vnni_b = 1;
          }

          /* SPMM: Sparsify A based on requested sparsity factor  */
          if (l_br_type == 4) {
            libxsmm_blasint l_am = 0, l_ak = 0;
            libxsmm_bfloat16 *bf16_a = (libxsmm_bfloat16*) l_a;
            libxsmm_float16 *f16_a = (libxsmm_float16*) l_a;
            float *fp32_a = (float*) l_a;
            for (l_ak = 0; l_ak < l_k; l_ak++) {
              for (l_am = 0; l_am < l_m; l_am++) {
                float l_coinflip = (float)libxsmm_rng_f64();
                if (l_coinflip <= l_spfrac) {
                  if (l_gemm_def.a_type == LIBXSMM_DATATYPE_BF16) {
                    bf16_a[l_ak * l_m + l_am] = (libxsmm_bfloat16)0;
                  }
                  if (l_gemm_def.a_type == LIBXSMM_DATATYPE_F16) {
                    f16_a[l_ak * l_m + l_am] = (libxsmm_float16)0;
                  }
                  if (l_gemm_def.a_type == LIBXSMM_DATATYPE_F32) {
                    fp32_a[l_ak * l_m + l_am] = (float)0;
                  }
                }
              }
            }
          }

          ref_matmul( &l_gemm_def, l_a, l_b, l_c_gold );

          if (l_gemm_def.is_Amxfp4Bbf16_gemm > 0) {
            l_gemm_def.a_type = LIBXSMM_DATATYPE_I8;
          }
          if (l_gemm_def.is_Anvfp4Bbf16_gemm > 0 || l_gemm_def.is_Amxhf8Bbf16_gemm > 0) {
            l_gemm_def.a_type = LIBXSMM_DATATYPE_I8;
          }
          if (l_gemm_def.is_Amxfp4Bfp32_gemm > 0) {
            l_gemm_def.a_type = LIBXSMM_DATATYPE_I8;
          }
          /* Reference downconvert F32 gold to MXFP4, then dequantize back to F32 */
          if (l_gemm_def.is_Cmxfp4 > 0) {
            float *f32_gold = (float*)l_c_gold;
            libxsmm_blasint l_cj = 0, l_ci = 0, l_cp = 0;
            unsigned char *l_c_gold_mxfp4 = (unsigned char*)libxsmm_aligned_malloc((size_t)(l_ldc/2) * (size_t)l_n, 64);
            unsigned char *l_c_gold_scf = (unsigned char*)libxsmm_aligned_malloc((size_t)(l_ldc/32) * (size_t)l_n, 64);
            /* Quantize F32 to MXFP4 */
            ref_convert_f32_matrix_to_mxfp4(f32_gold, l_c_gold_mxfp4, l_c_gold_scf, l_m, l_n, l_ldc);
            /* Dequantize MXFP4 back to F32 to reflect quantization loss in gold */
            for (l_cj = 0; l_cj < l_n; l_cj++) {
              for (l_ci = 0; l_ci < l_m; l_ci += 32) {
                unsigned char scale_byte = l_c_gold_scf[l_cj * (l_ldc/32) + l_ci/32];
                unsigned int scale_u32 = (unsigned int)scale_byte << 23;
                float scale_f;
                memcpy(&scale_f, &scale_u32, sizeof(scale_f));
                for (l_cp = 0; l_cp < 16; l_cp++) {
                  unsigned char packed = l_c_gold_mxfp4[l_cj * (l_ldc/2) + l_ci/2 + l_cp];
                  unsigned char lo_nib = packed & 0x0F;
                  unsigned char hi_nib = (packed >> 4) & 0x0F;
                  f32_gold[l_cj * l_ldc + l_ci + 2*l_cp]     = convert_mxfp4_to_float(lo_nib) * scale_f;
                  f32_gold[l_cj * l_ldc + l_ci + 2*l_cp + 1] = convert_mxfp4_to_float(hi_nib) * scale_f;
                }
              }
            }
            libxsmm_free(l_c_gold_mxfp4);
            /* Keep gold scales for comparison with JIT scales */
            l_c_gold_scf_mxfp4 = l_c_gold_scf;
          }
          /* Reference downconvert F32 gold to mxbf8, then dequantize back to F32 */
          if (l_gemm_def.is_Cmxbf8 > 0) {
            float *f32_gold = (float*)l_c_gold;
            libxsmm_blasint l_cj = 0, l_ci = 0, l_cp = 0;
            unsigned char *l_c_gold_mxfp8 = (unsigned char*)libxsmm_aligned_malloc((size_t)l_ldc * (size_t)l_n, 64);
            unsigned char *l_c_gold_scf = (unsigned char*)libxsmm_aligned_malloc((size_t)(l_ldc/32) * (size_t)l_n, 64);
            /* Quantize F32 to mxbf8 */
            ref_convert_f32_matrix_to_mxbf8(f32_gold, l_c_gold_mxfp8, l_c_gold_scf, l_m, l_n, l_ldc);
            /* Dequantize mxbf8 back to F32 to reflect quantization loss in gold */
            for (l_cj = 0; l_cj < l_n; l_cj++) {
              for (l_ci = 0; l_ci < l_m; l_ci += 32) {
                unsigned char scale_byte = l_c_gold_scf[l_cj * (l_ldc/32) + l_ci/32];
                unsigned int scale_u32 = (unsigned int)scale_byte << 23;
                float scale_f;
                memcpy(&scale_f, &scale_u32, sizeof(scale_f));
                for (l_cp = 0; l_cp < 32; l_cp++) {
                  float elem_f;
                  libxsmm_convert_bf8_f32( (const libxsmm_bfloat8*)&l_c_gold_mxfp8[l_cj * l_ldc + l_ci + l_cp], &elem_f, 1 );
                  f32_gold[l_cj * l_ldc + l_ci + l_cp] = elem_f * scale_f;
                }
              }
            }
            libxsmm_free(l_c_gold_mxfp8);
            /* Keep gold scales for comparison with JIT scales */
            l_c_gold_scf_mxfp8 = l_c_gold_scf;
          }
        }
        if (l_vnni_c > 0) {
          if ( l_gemm_def.c_type == LIBXSMM_DATATYPE_BF16 || l_gemm_def.c_type == LIBXSMM_DATATYPE_F16 ) {
            if ( libxsmm_cpuid_dot_pack_factor(l_gemm_def.c_type) == 4 && (l_gemm_def.n % 4 == 0)) {
              convert_output_to_vnni4(&l_gemm_def, l_c_gold);
            } else {
              convert_output_to_vnni2(&l_gemm_def, l_c_gold);
            }
          } else {
            convert_output_to_vnni4(&l_gemm_def, l_c_gold);
          }
        }
      }

      /* run LIBXSMM solution */
      if (l_gemm_def.is_Ai4Bf16_gemm > 0) {
        /* We create a new tensor of i4 in vnni2 format from A... */
        char *l_a_i4  = (char*)libxsmm_aligned_malloc((size_t)l_lda * (size_t)(l_k/2) * (size_t)l_br * LIBXSMM_TYPESIZE(l_gemm_def.a_type), 64);
        libxsmm_blasint l_ar = 0, l_am = 0, l_ak = 0;
        unsigned char *uc_a = (unsigned char*) l_a;
        unsigned char *uc_ai4 = (unsigned char*) l_a_i4;
        for (l_ar = 0; l_ar < l_br; l_ar++) {
          for (l_am = 0; l_am < l_m; l_am++) {
            for (l_ak = 0; l_ak < l_k; l_ak+=2) {
              unsigned char even = uc_a[(l_ar * l_lda * l_k) + (l_ak * l_lda) + l_am];
              unsigned char odd =  uc_a[(l_ar * l_lda * l_k) + ((l_ak+1) * l_lda) + l_am];
              unsigned char result;
              even = even & 0x0f;
              odd = (odd & 0x0f) << 4;
              result = even | odd;
              uc_ai4[(l_ar * l_lda * (l_k/2)) + ((l_ak/2) * l_lda) + l_am] = result;
            }
          }
        }
        l_runtime_libxsmm = jit_matmul( &l_gemm_def, l_a_i4, l_b, l_c, l_c_perf, l_reps, l_file_input, &fusion_arguments );
        libxsmm_free(l_a_i4);
      } else if ((l_gemm_def.is_Abf8Bbf16_gemm > 0 || l_gemm_def.is_Abf8Bf16_gemm > 0 || l_gemm_def.is_Ahf8Bbf16_gemm > 0) && (l_br_type != 4)) {
        l_runtime_libxsmm = jit_matmul( &l_gemm_def, l_a_aux, l_b, l_c, l_c_perf, l_reps, l_file_input, &fusion_arguments );
      } else if ((l_gemm_def.is_Ai4Bi8_gemm > 0 || l_gemm_def.is_Ai2Bi8_gemm > 0 || l_gemm_def.is_Ai1Bi8_gemm > 0 || l_gemm_def.is_Amxfp4Bbf16_gemm > 0 || l_gemm_def.is_Anvfp4Bbf16_gemm > 0 || l_gemm_def.is_Amxhf8Bbf16_gemm > 0 || l_gemm_def.is_Amxfp4Bfp32_gemm > 0 || l_gemm_def.is_Amxfp4Bi8_gemm > 0 || l_gemm_def.is_Amxfp4Bmxfp4_gemm > 0 || l_gemm_def.is_Anvfp4Bnvfp4_gemm > 0 || l_gemm_def.is_Afmxfp4Bfmxfp4_gemm > 0 || l_gemm_def.is_Amxint4Bmxint4_gemm > 0 || l_gemm_def.is_Afmxint4Bfmxint4_gemm > 0 || l_gemm_def.is_Amxhf6Bmxhf6_gemm > 0 || l_gemm_def.is_Amxbf6Bmxbf6_gemm > 0 || l_gemm_def.is_Amxbf8Bmxbf8_gemm > 0 || l_gemm_def.is_Amxhf8Bmxhf8_gemm > 0 || l_gemm_def.is_Amxint8Bmxint8_gemm > 0 ) && (l_br_type != 4)) {
        /* Do nothing, already ran it... */
      } else {
        l_runtime_libxsmm = jit_matmul( &l_gemm_def, l_a, l_b, l_c, l_c_perf, l_reps, l_file_input, &fusion_arguments );
      }
#if defined(_OPENMP) && defined(LIBXSMM_PARALLEL_KERNEL_TEST)
       printf("runtime [s], GFLOPS for thread %i: %f : %f\n", omp_get_thread_num(), l_runtime_libxsmm, ((double)((double)l_reps * (double)l_m * (double)l_n * (double)l_k * (double)l_br) * 2.0) / (l_runtime_libxsmm * 1.0e9) );
#endif
      /* run compare */
#if defined(_OPENMP) && defined(LIBXSMM_PARALLEL_KERNEL_TEST)
      LIBXSMM_OMP_MASKED
#endif
      {
        if (l_vnni_c > 0) {
          if ( l_gemm_def.c_type == LIBXSMM_DATATYPE_BF16 || l_gemm_def.c_type == LIBXSMM_DATATYPE_F16) {
            if ( libxsmm_cpuid_dot_pack_factor(l_gemm_def.c_type) == 4 && (l_gemm_def.n % 4 == 0)) {
              error = check_matrix( l_gemm_def.c_type, l_c_gold, l_c, l_ldc*4, l_m*4, l_n/4 );
            } else {
              error = check_matrix( l_gemm_def.c_type, l_c_gold, l_c, l_ldc*2, l_m*2, l_n/2 );
            }
          } else {
            error = check_matrix( l_gemm_def.c_type, l_c_gold, l_c, l_ldc*4, l_m*4, l_n/4 );
          }
        } else if ( (l_gemm_def.unary_postop == SIGMOID) &&
                    ((l_gemm_def.c_type == LIBXSMM_DATATYPE_F32) || (l_gemm_def.c_type == LIBXSMM_DATATYPE_F64)) ) {
          /* sigmoid is in (0, 1): a relative error is not meaningful for results near 0 */
          libxsmm_matdiff_info l_diff;
          libxsmm_matdiff_clear(&l_diff);
          libxsmm_matdiff(&l_diff, l_gemm_def.c_type, l_m, l_n, l_c_gold, l_c, &l_ldc, &l_ldc);
          error = l_diff.linf_abs;
        } else {
          error = check_matrix( l_gemm_def.c_type, l_c_gold, l_c, l_ldc, l_m, l_n );
        }
        if (l_check_c_bounds != 0) {
          const size_t l_tsize = LIBXSMM_TYPESIZE(l_gemm_def.c_type);
          libxsmm_blasint l_cn;
          int l_g;
          for (l_cn = 0; l_cn < l_n; ++l_cn) {
            const size_t l_off = ((size_t)l_cn * (size_t)l_ldc + (size_t)l_m) * l_tsize;
            if (0 != memcmp(l_c + l_off, l_c_init + l_off, (size_t)(l_ldc - l_m) * l_tsize)) {
              fprintf(stderr, "ERROR: C written beyond row %i in column %i\n", (int)l_m, (int)l_cn);
              exit(EXIT_FAILURE);
            }
          }
          for (l_g = 0; l_g < C_GUARD; ++l_g) {
            if (C_GUARD_BYTE != (unsigned char)l_c[l_c_size + l_g]) {
              fprintf(stderr, "ERROR: C written past its end (byte %i)\n", l_g);
              exit(EXIT_FAILURE);
            }
          }
        }
        if (l_vnni_c != 0) {
          const size_t l_tsize = LIBXSMM_TYPESIZE(l_gemm_def.c_type);
          libxsmm_blasint l_cb;
          for (l_cb = 0; l_cb < l_n / l_c_pack; ++l_cb) {
            const size_t l_off = ((size_t)l_cb * (size_t)l_ldc + (size_t)l_m) * l_c_pack * l_tsize;
            if (0 != memcmp(l_c + l_off, l_c_init + l_off, (size_t)(l_ldc - l_m) * l_c_pack * l_tsize)) {
              fprintf(stderr, "ERROR: VNNI C written beyond row %i in column block %i\n", (int)l_m, (int)l_cb);
              exit(EXIT_FAILURE);
            }
          }
        }
        if (l_unary_postop == RELU_BITMASK) {
          const unsigned char *const l_guard = (const unsigned char*)l_relu_bitmask + ((size_t)l_gemm_def.uop_ld) * (size_t)l_n;
          int l_g;
          error_bitmask = check_matrix( LIBXSMM_DATATYPE_I8, l_relu_bitmask_gold, l_relu_bitmask, l_gemm_def.uop_ld, (l_m+7)/8, l_n );
          for (l_g = 0; l_g < RELU_BITMASK_GUARD; ++l_g) {
            if (RELU_BITMASK_GUARD_BYTE != l_guard[l_g]) {
              fprintf(stderr, "ERROR: relu bitmask written past its end (byte %i)\n", l_g);
              exit(EXIT_FAILURE);
            }
          }
        }
        if (0 != l_gemm_def.store_cp) {
          const size_t l_tsize = LIBXSMM_TYPESIZE(l_gemm_def.c_type);
          libxsmm_blasint l_cn;
          int l_g;
          error = LIBXSMM_MAX( error, check_matrix( l_gemm_def.c_type, l_c_act_gold, l_c_act, l_ldc, l_m, l_n ) );
          for (l_cn = 0; l_cn < l_n; ++l_cn) {
            const size_t l_off = ((size_t)l_cn * (size_t)l_ldc + (size_t)l_m) * l_tsize;
            if (0 != memcmp(l_c_act + l_off, l_c_act_gold + l_off, (size_t)(l_ldc - l_m) * l_tsize)) {
              fprintf(stderr, "ERROR: Cp written beyond row %i in column %i\n", (int)l_m, (int)l_cn);
              exit(EXIT_FAILURE);
            }
          }
          for (l_g = 0; l_g < C_GUARD; ++l_g) {
            if (0x5A != (unsigned char)l_c_act[l_c_size + l_g]) {
              fprintf(stderr, "ERROR: Cp written past its end (byte %i)\n", l_g);
              exit(EXIT_FAILURE);
            }
          }
        }
        if (l_gemm_def.is_Cmxfp4 > 0 && l_c_gold_scf_mxfp4 != NULL) {
          libxsmm_blasint l_scf_ld = l_ldc / 32;
          libxsmm_blasint l_scf_m = l_m / 32;
          error_scales = check_matrix( LIBXSMM_DATATYPE_I8, l_c_gold_scf_mxfp4, l_gemm_def.scf_c_u8, l_scf_ld, l_scf_m, l_n );
        }
        if (l_gemm_def.is_Cmxbf8 > 0 && l_c_gold_scf_mxfp8 != NULL) {
          libxsmm_blasint l_scf_ld = l_ldc / 32;
          libxsmm_blasint l_scf_m = l_m / 32;
          error_scales = check_matrix( LIBXSMM_DATATYPE_I8, l_c_gold_scf_mxfp8, l_gemm_def.scf_c_u8, l_scf_ld, l_scf_m, l_n );
        }
      }

      if ( (l_dtype_a    == LIBXSMM_DATATYPE_I8)  && (l_dtype_b == LIBXSMM_DATATYPE_F16) &&
           (l_dtype_comp == LIBXSMM_DATATYPE_F16 || l_dtype_comp == LIBXSMM_DATATYPE_F32 || l_dtype_comp == LIBXSMM_DATATYPE_IMPLICIT ) && (l_dtype_c == LIBXSMM_DATATYPE_F16 || l_dtype_c == LIBXSMM_DATATYPE_F32) ) {
        libxsmm_free(l_gemm_def.scf_f32);
        libxsmm_free(l_gemm_def.scf_f16);
        libxsmm_free(l_gemm_def.zpt_f32);
        libxsmm_free(l_gemm_def.zpt_f16);
      }
      if (l_gemm_def.is_Ai4Bi8_gemm > 0) {
        libxsmm_free(l_gemm_def.zpt_u8);
      }
      if (l_gemm_def.is_Amxfp4Bbf16_gemm > 0 || l_gemm_def.is_Amxfp4Bfp32_gemm > 0 || l_gemm_def.is_Amxfp4Bi8_gemm > 0 || l_gemm_def.is_Amxfp4Bmxfp4_gemm > 0 || l_gemm_def.is_Anvfp4Bnvfp4_gemm > 0 || l_gemm_def.is_Afmxfp4Bfmxfp4_gemm > 0 || l_gemm_def.is_Amxint4Bmxint4_gemm > 0 || l_gemm_def.is_Afmxint4Bfmxint4_gemm > 0 || l_gemm_def.is_Amxhf6Bmxhf6_gemm > 0 || l_gemm_def.is_Amxbf6Bmxbf6_gemm > 0 || l_gemm_def.is_Amxbf8Bmxbf8_gemm > 0 || l_gemm_def.is_Amxhf8Bmxhf8_gemm > 0 || l_gemm_def.is_Amxint8Bmxint8_gemm > 0 || l_gemm_def.is_Anvfp4Bbf16_gemm > 0 || l_gemm_def.is_Amxhf8Bbf16_gemm > 0) {
        libxsmm_free(l_gemm_def.scf_u8);
      }
      if (l_gemm_def.is_Amxfp4Bi8_gemm > 0) {
        libxsmm_free(l_gemm_def.scf_b_f32);
      }
      if (l_gemm_def.is_Amxfp4Bmxfp4_gemm > 0 || l_gemm_def.is_Anvfp4Bnvfp4_gemm > 0 || l_gemm_def.is_Afmxfp4Bfmxfp4_gemm > 0 || l_gemm_def.is_Amxint4Bmxint4_gemm > 0 || l_gemm_def.is_Afmxint4Bfmxint4_gemm > 0 || l_gemm_def.is_Amxhf6Bmxhf6_gemm > 0 || l_gemm_def.is_Amxbf6Bmxbf6_gemm > 0 || l_gemm_def.is_Amxbf8Bmxbf8_gemm > 0 || l_gemm_def.is_Amxhf8Bmxhf8_gemm > 0 || l_gemm_def.is_Amxint8Bmxint8_gemm > 0) {
        libxsmm_free(l_gemm_def.scf_b_u8);
      }
      if (l_gemm_def.is_Cmxfp4 > 0) {
        libxsmm_free(l_gemm_def.scf_c_u8);
      }
      if (l_gemm_def.is_Cmxbf8 > 0) {
        libxsmm_free(l_gemm_def.scf_c_u8);
      }
      if ( (l_dtype_a    == LIBXSMM_DATATYPE_I8)  && (l_dtype_b == LIBXSMM_DATATYPE_BF16) &&
           (l_dtype_c == LIBXSMM_DATATYPE_BF16 || l_dtype_c == LIBXSMM_DATATYPE_F32) ) {
        libxsmm_free(l_gemm_def.scf_f32);
      }
      if (l_a_aux != NULL) {
        libxsmm_free(l_a_aux);
      }
      libxsmm_free(l_a);
      libxsmm_free(l_b);
      libxsmm_free(l_c);
      if (l_c_init != NULL) {
        libxsmm_free(l_c_init);
      }
      libxsmm_free(l_c_perf);
      libxsmm_free(l_c_gold);
      if (l_gemm_def.binary_postop == COLBIAS_ADD) {
        libxsmm_free(l_colbias);
      }
      if (l_gemm_def.unary_postop == RELU_BITMASK) {
        libxsmm_free(l_relu_bitmask);
        libxsmm_free(l_relu_bitmask_gold);
      }
      if (0 != l_gemm_def.store_cp) {
        libxsmm_free(l_c_act);
        libxsmm_free(l_c_act_gold);
        libxsmm_free(l_c_act_perf);
      }
      if (l_c_gold_scf_mxfp4 != NULL) {
        libxsmm_free(l_c_gold_scf_mxfp4);
      }
      if (l_c_gold_scf_mxfp8 != NULL) {
        libxsmm_free(l_c_gold_scf_mxfp8);
      }

    } /* close parallel region */

    if (l_binary_postop != OP_NONE) {
      if (l_binary_postop == COLBIAS_ADD) {
        printf("Fusing colbias add in GEMM\n");
      } else {

      }
    }

    if (l_unary_postop != OP_NONE) {
      if (l_unary_postop == RELU_NOBITMASK) {
        printf("Fusing RELU NOBITMASK in GEMM\n");
      } else if (l_unary_postop == RELU_BITMASK) {
        printf("Fusing RELU BITMASK in GEMM\n");
      } else if (l_unary_postop == SIGMOID) {
        printf("Fusing SIGMOID in GEMM\n");
      } else {

      }
    }

    if (l_vnni_c > 0) {
      printf("Converting C to vnni format in GEMM\n");
    }

#if !defined(LIBXSMM_PARALLEL_KERNEL_TEST)
    if ( (error > 0.008) && (l_retry_case == 0) ) {
      l_retry_case = 1;
    } else if ( l_retry_case == 1 ) {
      l_retry_case = 0;
    }
#endif

    if ( l_file_input == 0 ) {
      printf("%fs for libxsmm\n", l_runtime_libxsmm);
      printf("%f GFLOPS for libxsmm\n", ((double)((double)l_reps * (double)l_m * (double)l_n * (double)l_k * (double)l_br) * (double)l_n_threads * 2.0) / (l_runtime_libxsmm * 1.0e9));
      printf("%f GB/s\n", ((double)((double)l_reps * (((((double)l_m * (double)l_k * l_dtype_a_size) + ((double)l_k * (double)l_n * l_dtype_b_size)) * (double)l_br) + ((double)l_m * (double)l_n * l_dtype_c_size)) * (double)l_n_threads)) / (l_runtime_libxsmm * 1.0e9));
      printf("max. error: %f\n", error);
      printf("kernel: %s\n", (0 != is_reference_kernel) ? "reference" : "jit");
#if !defined(LIBXSMM_PARALLEL_KERNEL_TEST)
      l_retry_case = 0;
#endif
      if (l_gemm_def.unary_postop == RELU_BITMASK) {
        printf("max. error relu_bitmask: %f\n", error_bitmask);
      }
      if (l_gemm_def.is_Cmxfp4 > 0 || l_gemm_def.is_Cmxbf8 > 0) {
        printf("max. error C_scales: %f\n", error_scales);
      }
    } else {
      if ( l_run_check == 1 ) {
        if (l_gemm_def.unary_postop == RELU_BITMASK) {
          printf("%s %s %s %s %i %i %i %i %i %i %i %i %i %f %f %f %f\n", l_a_dt, l_b_dt, l_comp_dt, l_c_dt, l_m, l_n, l_k, l_lda, l_ldb, l_ldc, l_br, l_br_type, l_br_unroll, ((double)((double)l_reps * (double)l_m * (double)l_n * (double)l_k * (double)l_br * (double)l_n_threads) * 2.0) / (l_runtime_libxsmm * 1.0e9), ((double)((double)l_reps * (((((double)l_m * (double)l_k * l_dtype_a_size) + ((double)l_k * (double)l_n * l_dtype_b_size)) * (double)l_br) + ((double)l_m * (double)l_n * l_dtype_c_size)) * (double)l_n_threads)) / (l_runtime_libxsmm * 1.0e9), error,  error_bitmask );
        } else {
          printf("%s %s %s %s %i %i %i %i %i %i %i %i %i %f %f %f\n", l_a_dt, l_b_dt, l_comp_dt, l_c_dt, l_m, l_n, l_k, l_lda, l_ldb, l_ldc, l_br, l_br_type, l_br_unroll, ((double)((double)l_reps * (double)l_m * (double)l_n * (double)l_k * (double)l_br * (double)l_n_threads) * 2.0) / (l_runtime_libxsmm * 1.0e9), ((double)((double)l_reps * (((((double)l_m * (double)l_k * l_dtype_a_size) + ((double)l_k * (double)l_n * l_dtype_b_size)) * (double)l_br) + ((double)l_m * (double)l_n * l_dtype_c_size)) * (double)l_n_threads)) / (l_runtime_libxsmm * 1.0e9), error );
        }
      } else {
        printf("%s %s %s %s %i %i %i %i %i %i %i %i %i %f %f\n", l_a_dt, l_b_dt, l_comp_dt, l_c_dt, l_m, l_n, l_k, l_lda, l_ldb, l_ldc, l_br, l_br_type, l_br_unroll, ((double)((double)l_reps * (double)l_m * (double)l_n * (double)l_k * (double)l_br * (double)l_n_threads) * 2.0) / (l_runtime_libxsmm * 1.0e9), ((double)((double)l_reps * (((((double)l_m * (double)l_k * l_dtype_a_size) + ((double)l_k * (double)l_n * l_dtype_b_size)) * (double)l_br) + ((double)l_m * (double)l_n * l_dtype_c_size)) * (double)l_n_threads)) / (l_runtime_libxsmm * 1.0e9) );
      }
      {
        const char *prefetch = NULL, *br_type = NULL;
        switch (l_prefetch) {
          case LIBXSMM_GEMM_PREFETCH_NONE: prefetch = "nopf"; break;
          case LIBXSMM_GEMM_PREFETCH_AL2: prefetch = "AL2"; break;
          default: prefetch = "unknown";
        }
        switch (l_br_type) {
          case 0: br_type = "nobr"; break;
          case 1: br_type = "addrbr"; break;
          case 2: br_type = "offsbr"; break;
          case 3: br_type = "strdbr"; break;
          case 4: br_type = "spmm"; break;
          default: br_type = "unknown";
        }

        assert(NULL != prefetch && NULL != br_type);
        l_runtime_libxsmm /= (double)l_n_threads;
#if defined(USE_GEMM_EXT_FRONTEND)
        printf("Command line:\n%s %s %s %s %s %i %i %i %i %i %i %f %f %i %i %i %i %i %i %i %s %s %i %i %i %i %i %i\n\n", argv[0], l_a_dt, l_b_dt, l_comp_dt, l_c_dt,
          l_m, l_n, l_k, l_lda_in, l_ldb_in, l_ldc_in, l_alpha, l_beta, l_aligned_a, l_aligned_c, l_trans_a, l_trans_b, l_vnni_a, l_vnni_b, l_vnni_c,
          prefetch, br_type, l_br, l_br_unroll, l_reps, l_tc_config, l_binary_postop, l_unary_postop);
#else
        printf("Command line:\n%s %s %s %s %s %i %i %i %i %i %i %f %f %i %i %i %i %i %i %i %s %s %i %i %i %i\n\n", argv[0], l_a_dt, l_b_dt, l_comp_dt, l_c_dt,
          l_m, l_n, l_k, l_lda_in, l_ldb_in, l_ldc_in, l_alpha, l_beta, l_aligned_a, l_aligned_c, l_trans_a, l_trans_b, l_vnni_a, l_vnni_b, l_vnni_c,
          prefetch, br_type, l_br, l_br_unroll, l_reps, l_tc_config);
#endif
      }
      printf("%fs for LIBXSMM\n", l_runtime_libxsmm);
      printf("%f GFLOPS\n", ((double)((double)l_reps * (double)l_m * (double)l_n * (double)l_k * (double)l_br * (double)l_n_threads) * 2.0) / (l_runtime_libxsmm * 1.0e9));
      printf("%f GB/s\n", ((double)((double)l_reps * (((((double)l_m * (double)l_k * l_dtype_a_size) + ((double)l_k * (double)l_n * l_dtype_b_size)) * (double)l_br) + ((double)l_m * (double)l_n * l_dtype_c_size)) * (double)l_n_threads)) / (l_runtime_libxsmm * 1.0e9) );
      if ( l_retry_case == 0 ) {
        printf("max. error: %f\n", error);
      } else {
        printf("\nRetrying this test case with A as identity matrix\n\n");
      }
    }

    if ( (l_total_max_error < error) && (l_run_check == 1) && (l_retry_case == 0) ) {
      l_total_max_error = error;
    }
    /* sigmoid is a rational approximation that differs by a few ulp between kernels: not exact */
    if ( ((l_zero_a != 0) || ((l_exact_f16 != 0) && (LIBXSMM_GEMM_F16_ACC_NONE != l_gemm_def.f16_acc))) && (SIGMOID != l_unary_postop) &&
         (l_run_check == 1) && ((0.0 != error) || (0.0 != error_bitmask)) ) {
      fprintf(stderr, "ERROR: %s requires an exact result (error %g, bitmask error %g)\n", (0 != l_zero_a) ? "GEMM_KERNEL_ZERO_A" : "GEMM_KERNEL_EXACT", error, error_bitmask);
      exit(EXIT_FAILURE);
    }
    if (l_gemm_def.unary_postop == RELU_BITMASK) {
      /* F16-B fails on any bitmask error: signs are set per column, so a retry must not discard it */
      if ( (l_total_max_error_bitmask < error_bitmask) && (l_run_check == 1) && ((l_retry_case == 0) || (l_gemm_def.b_type == LIBXSMM_DATATYPE_F16)) ) {
        l_total_max_error_bitmask = error_bitmask;
      }
    }
    if (l_gemm_def.is_Cmxfp4 > 0 || l_gemm_def.is_Cmxbf8 > 0) {
      if ( (l_total_max_error_scales < error_scales) && (l_run_check == 1) && (l_retry_case == 0) ) {
        l_total_max_error_scales = error_scales;
      }
    }
    tests_executed++;
  } while ( (l_keep_going > 0 && is_reference_kernel == 0) || (l_keep_going > 0 && is_reference_kernel > 0 && tests_executed < REFERENCE_TEST_LIMIT) );

  if ( l_file_input != 0 ) {
    fclose( l_file_handle );
  } else {
    printf("------------------------------------------------\n");
  }

  /* Print total max error */
  printf("\n\n Total Max Error %f\n\n", l_total_max_error );
  if (l_gemm_def.unary_postop == RELU_BITMASK) {
    printf("\n\n Total Max Error bitmask %f\n\n", l_total_max_error_bitmask );
  }
  if (l_gemm_def.is_Cmxfp4 > 0 || l_gemm_def.is_Cmxbf8 > 0) {
    printf("\n\n Total Max Error C_scales %f\n\n", l_total_max_error_scales );
  }

  /* Check scales error for MXFP4/MXBF8 C output */
  if (l_gemm_def.is_Cmxfp4 > 0 || l_gemm_def.is_Cmxbf8 > 0) {
    if ( l_total_max_error_scales > 0.0 ) {
      return EXIT_FAILURE;
    }
  }

  if ( l_gemm_def.c_type == LIBXSMM_DATATYPE_BF16 ) {
    if (l_gemm_def.unary_postop == SIGMOID) {
      if ( l_total_max_error >= 0.007 ) {
        return EXIT_FAILURE;
      } else {
        return libxsmm_return_success_code(is_reference_kernel);
      }
    } else if ( (l_gemm_def.unary_postop == RELU_BITMASK) || (l_gemm_def.unary_postop == RELU_NOBITMASK) ) {
      if ( l_total_max_error_bitmask >= 0.005 || l_total_max_error >= 0.005 ) {
        return EXIT_FAILURE;
      } else {
        return libxsmm_return_success_code(is_reference_kernel);
      }
    } else {
      if ( l_total_max_error >= 0.005 ) {
        return EXIT_FAILURE;
      } else {
        return libxsmm_return_success_code(is_reference_kernel);
      }
    }
  } else if ( l_gemm_def.b_type == LIBXSMM_DATATYPE_F16 ) {
    if ( l_total_max_error >= 0.008 || l_total_max_error_bitmask > 0.0 ) {
      return EXIT_FAILURE;
    } else {
      return libxsmm_return_success_code(is_reference_kernel);
    }
  } else if ( l_gemm_def.c_type == LIBXSMM_DATATYPE_BF8 ) {
    if (l_gemm_def.unary_postop == SIGMOID) {
      if ( l_total_max_error >= 0.009 ) {
        if (l_gemm_def.binary_postop == COLBIAS_ADD) {
           return EXIT_FAILURE;
        } else {
          if ( l_total_max_error >= 0.018 ) {
            return EXIT_FAILURE;
          } else {
            return libxsmm_return_success_code(is_reference_kernel);
          }
        }
      } else {
        return libxsmm_return_success_code(is_reference_kernel);
      }
    } else if ( (l_gemm_def.unary_postop == RELU_BITMASK) || (l_gemm_def.unary_postop == RELU_NOBITMASK) ) {
      if ( l_total_max_error_bitmask >= 0.005 || l_total_max_error >= 0.005 ) {
        return EXIT_FAILURE;
      } else {
        return libxsmm_return_success_code(is_reference_kernel);
      }
    } else {
      if ( l_total_max_error >= 0.005 ) {
        return EXIT_FAILURE;
      } else {
        return libxsmm_return_success_code(is_reference_kernel);
      }
    }
  } else if ( l_gemm_def.c_type == LIBXSMM_DATATYPE_HF8 ) {
    if (l_gemm_def.unary_postop == SIGMOID) {
      if ( l_total_max_error >= 0.009 ) {
        if (l_gemm_def.binary_postop == COLBIAS_ADD) {
           return EXIT_FAILURE;
        } else {
          if ( l_total_max_error >= 0.018 ) {
            return EXIT_FAILURE;
          } else {
            return libxsmm_return_success_code(is_reference_kernel);
          }
        }
      } else {
        return libxsmm_return_success_code(is_reference_kernel);
      }
    } else if ( (l_gemm_def.unary_postop == RELU_BITMASK) || (l_gemm_def.unary_postop == RELU_NOBITMASK) ) {
      if ( l_total_max_error_bitmask >= 0.005 || l_total_max_error >= 0.005 ) {
        return EXIT_FAILURE;
      } else {
        return libxsmm_return_success_code(is_reference_kernel);
      }
    } else {
      if ( l_total_max_error >= 0.005 ) {
        return EXIT_FAILURE;
      } else {
        return libxsmm_return_success_code(is_reference_kernel);
      }
    }
  } else {
    /* multiples of 1/8 (init_random_matrix) sum exactly in F32/F64 in any order, i.e., the result equals the reference;
       original operand types (MX and quantized types are rewritten for the reference) */
    const int l_exact = ( (l_exact_len != 0) &&
                          ((l_gemm_def.c_type == LIBXSMM_DATATYPE_F32) || (l_gemm_def.c_type == LIBXSMM_DATATYPE_F64)) &&
                          (l_dtype_a == l_dtype_b) && (l_gemm_def.comp_type != LIBXSMM_DATATYPE_F16) &&
                          ((l_dtype_a == LIBXSMM_DATATYPE_F32) || (l_dtype_a == LIBXSMM_DATATYPE_F64) ||
                           (l_dtype_a == LIBXSMM_DATATYPE_BF32) || (l_dtype_a == LIBXSMM_DATATYPE_BF16) ||
                           (l_dtype_a == LIBXSMM_DATATYPE_BF8) || (l_dtype_a == LIBXSMM_DATATYPE_HF8)) ) ? 1 : 0;
    if (l_gemm_def.unary_postop == SIGMOID) {
      /* absolute error for F32/F64 C */
      if ( l_total_max_error >= 0.0007 ) {
        return EXIT_FAILURE;
      } else {
        return libxsmm_return_success_code(is_reference_kernel);
      }
    } else if ( (l_gemm_def.unary_postop == RELU_BITMASK) || (l_gemm_def.unary_postop == RELU_NOBITMASK) ) {
      if ( (l_exact != 0) ? ((l_total_max_error_bitmask > 0.0) || (l_total_max_error > 0.0))
                          : ((l_total_max_error_bitmask >= 0.00002) || (l_total_max_error >= 0.000012)) ) {
        return EXIT_FAILURE;
      } else {
        return libxsmm_return_success_code(is_reference_kernel);
      }
    } else {
      if ( (l_exact != 0) ? (l_total_max_error > 0.0) : (l_total_max_error >= 0.000012) ) {
        return EXIT_FAILURE;
      } else {
        return libxsmm_return_success_code(is_reference_kernel);
      }
    }
  }
}
