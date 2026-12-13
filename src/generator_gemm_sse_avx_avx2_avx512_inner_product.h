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
#ifndef GENERATOR_GEMM_SSE_AVX_AVX2_AVX512_INNER_PRODUCT_H
#define GENERATOR_GEMM_SSE_AVX_AVX2_AVX512_INNER_PRODUCT_H

#include "generator_common.h"

/* load kinds of a k-step, any other value is the size in bytes of a partial (chunk) load (a power of two) */
#define LIBXSMM_GEMM_IP_LOAD_FULL 0
#define LIBXSMM_GEMM_IP_LOAD_MASK 3

/* AVX-512 mask register for the K remainder */
#define LIBXSMM_GEMM_IP_MASK_K 1

/* general purpose registers */
#define LIBXSMM_GEMM_IP_GP_A       LIBXSMM_X86_GP_REG_RDI
#define LIBXSMM_GEMM_IP_GP_B       LIBXSMM_X86_GP_REG_RSI
#define LIBXSMM_GEMM_IP_GP_C       LIBXSMM_X86_GP_REG_RDX
#define LIBXSMM_GEMM_IP_GP_BRCOUNT LIBXSMM_X86_GP_REG_RCX
#define LIBXSMM_GEMM_IP_GP_AOFF    LIBXSMM_X86_GP_REG_R8
#define LIBXSMM_GEMM_IP_GP_BOFF    LIBXSMM_X86_GP_REG_R9
#define LIBXSMM_GEMM_IP_GP_NOFF    LIBXSMM_X86_GP_REG_R10
#define LIBXSMM_GEMM_IP_GP_NLOOP   LIBXSMM_X86_GP_REG_R11
#define LIBXSMM_GEMM_IP_GP_KLOOP   LIBXSMM_X86_GP_REG_R12
#define LIBXSMM_GEMM_IP_GP_BRLOOP  LIBXSMM_X86_GP_REG_R13
#define LIBXSMM_GEMM_IP_GP_ACUR    LIBXSMM_X86_GP_REG_R14
#define LIBXSMM_GEMM_IP_GP_BCUR    LIBXSMM_X86_GP_REG_R15
#define LIBXSMM_GEMM_IP_GP_MOFF    LIBXSMM_X86_GP_REG_RBX
#define LIBXSMM_GEMM_IP_GP_TMP     LIBXSMM_X86_GP_REG_RAX

/* compute flavors of a k-step */
#define LIBXSMM_GEMM_IP_COMP_FMA      0 /* F32/F64: FMA, or mul+add without FMA */
#define LIBXSMM_GEMM_IP_COMP_BF16_DOT 1 /* BF16 pairs via VDPBF16PS */
#define LIBXSMM_GEMM_IP_COMP_F16_DOT  2 /* F16 pairs via VDPPHPS */
#define LIBXSMM_GEMM_IP_COMP_BF16_CVT 3 /* even/odd BF16 elements up-converted by shift/and, two F32 FMAs */
#define LIBXSMM_GEMM_IP_COMP_F16_CVT  4 /* F16 up-converted by VCVTPH2PS, one F32 FMA */
#define LIBXSMM_GEMM_IP_COMP_BF16_NE  5 /* even/odd BF16 elements by AVX-NE-CONVERT loads, two F32 FMAs */

/* FP8 operands are up-converted to F16 words first: BF8 exactly (shift), HF8 natively (AVX10.2) or
 * emulated as 2^-8 * HF8 (shift/and, compensated at the C update; S.1111.111 NaN is not propagated) */
#define LIBXSMM_GEMM_IP_FP8_NONE   0
#define LIBXSMM_GEMM_IP_FP8_BF8    1
#define LIBXSMM_GEMM_IP_FP8_HF8    2
#define LIBXSMM_GEMM_IP_FP8_HF8EMU 3

typedef struct libxsmm_gemm_ip_config {
  unsigned int arch;
  unsigned int is_f64;
  unsigned int tsize;       /* bytes per element of C and of the accumulators */
  unsigned int in_tsize;    /* bytes per element of A and B */
  unsigned int comp;        /* LIBXSMM_GEMM_IP_COMP_* */
  unsigned int vlen;        /* accumulator elements per vector register */
  unsigned int kvlen;       /* K elements consumed by a full k-step */
  unsigned int parts;       /* registers per A^T row and per B column in a k-step */
  unsigned int nconst;      /* constant registers at the top of the register file */
  unsigned int fp8_a;       /* LIBXSMM_GEMM_IP_FP8_* of A and B */
  unsigned int fp8_b;
  unsigned int scale_exp;   /* C update scales by 2^scale_exp (emulated HF8 operands) */
  unsigned int cvt_tmp;     /* scratch register after B for the FP8 conversion and the scale */
  unsigned int lanes128;    /* accumulator elements per 128-bit lane */
  unsigned int nlanes128;   /* 128-bit lanes per vector register */
  char vname;
  unsigned int nregs;       /* VEX-only shuffles restrict non-zmm targets to 16 registers */
  unsigned int is_sse;      /* legacy encodings: two-operand, destructive */
  unsigned int has_fma;
  unsigned int use_masks;   /* AVX-512 masking for the K remainder */
  unsigned int beta_one;
  unsigned int br_type;     /* 0: none, else the LIBXSMM_GEMM_FLAG_BATCH_REDUCE_* flag */
  unsigned int use_moff;    /* more than one m-block: MOFF holds the A^T byte offset of the m-block */
  /* instructions */
  unsigned int i_vmov;      /* full vector load/store of accumulator elements */
  unsigned int i_mov16;
  unsigned int i_mov8;
  unsigned int i_mov4;
  unsigned int i_xor;
  unsigned int i_add;
  unsigned int i_mul;
  unsigned int i_fma;       /* FMA or dot-product instruction accumulating into F32/F64 */
} libxsmm_gemm_ip_config;

/* register file of a k-step for i_mb rows: A^T parts, B parts, product temporary (no FMA) or conversion
 * scratch, accumulators; constants live at the top of the register file */
LIBXSMM_API_INLINE unsigned int libxsmm_generator_gemm_ip_reg_a( const libxsmm_gemm_ip_config* i_cfg, unsigned int i_mb,
                                                                 unsigned int i_m, unsigned int i_part ) {
  LIBXSMM_UNUSED( i_cfg );
  return i_part * i_mb + i_m;
}

LIBXSMM_API_INLINE unsigned int libxsmm_generator_gemm_ip_reg_b( const libxsmm_gemm_ip_config* i_cfg, unsigned int i_mb, unsigned int i_part ) {
  return i_cfg->parts * i_mb + i_part;
}

LIBXSMM_API_INLINE unsigned int libxsmm_generator_gemm_ip_reg_tmp( const libxsmm_gemm_ip_config* i_cfg, unsigned int i_mb ) {
  return i_cfg->parts * (i_mb + 1);
}

LIBXSMM_API_INLINE unsigned int libxsmm_generator_gemm_ip_acc_start( const libxsmm_gemm_ip_config* i_cfg, unsigned int i_mb ) {
  return i_cfg->parts * (i_mb + 1) + (((i_cfg->has_fma == 0) || (i_cfg->cvt_tmp != 0)) ? 1 : 0);
}

LIBXSMM_API_INLINE unsigned int libxsmm_generator_gemm_ip_reg_const( const libxsmm_gemm_ip_config* i_cfg ) {
  return i_cfg->nregs - 1;
}

/**
 * Single decision point between the outer-product x86 GEMM kernel (which transposes A on the stack
 * when TRANS_A is set) and the inner-product kernel below. Returns 1 if the inner-product kernel
 * supports the descriptor and is estimated to be faster on the target architecture.
 * LIBXSMM_X86_GEMM_INNER_PRODUCT=0 disables, =1 forces the inner-product kernel (when supported).
 */
LIBXSMM_API_INTERN unsigned int libxsmm_generator_gemm_x86_use_inner_product( const libxsmm_generated_code* i_generated_code,
                                                                              const libxsmm_gemm_descriptor* i_xgemm_desc );

/**
 * GEMM with A transposed (row-major, contiguous in K) and B normal (contiguous in K): every C(m,n) is
 * a dot product of two contiguous vectors. Full SIMD loads of A and B along K, FMAs (or BF16/F16 dot
 * products) into one accumulator per C element and nested tree reductions at the end.
 * F32/F64, BF16/F16 A and B with F32 C, and BF8/HF8 A and B (any pairing) with F32 C. The k-steps are
 * generated by the ISA microkernels.
 */
LIBXSMM_API_INTERN void libxsmm_generator_gemm_sse_avx_avx2_avx512_inner_product_kernel( libxsmm_generated_code*        io_generated_code,
                                                                                         const libxsmm_gemm_descriptor* i_xgemm_desc );

#endif /* GENERATOR_GEMM_SSE_AVX_AVX2_AVX512_INNER_PRODUCT_H */
