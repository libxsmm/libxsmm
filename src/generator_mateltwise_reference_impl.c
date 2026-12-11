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
#include "generator_mateltwise_common.h"
#include "generator_common.h"
#include "generator_mateltwise_reference_impl.h"
#include <libxsmm_math.h>
#include <utils/libxsmm_lpflt_quant.h>

LIBXSMM_API_INTERN
float libxsmm_fsigmoid(float x) {
  return (LIBXSMM_TANHF(x/2.0f) + 1.0f)/2.0f;
}

LIBXSMM_API_INTERN
float libxsmm_fsigmoid_inv(float x) {
  return libxsmm_fsigmoid(x) * (1.0f-libxsmm_fsigmoid(x));
}

LIBXSMM_API_INTERN
float libxsmm_tanh_inv(float x) {
  return 1.0f-LIBXSMM_TANHF(x)*LIBXSMM_TANHF(x);
}

LIBXSMM_API_INTERN
float libxsmm_gelu(float x) {
  return (LIBXSMM_ERFF(x/LIBXSMM_SQRTF(2.0f)) + 1.0f)*0.5f*x;
}

LIBXSMM_API_INTERN
float libxsmm_gelu_inv(float x) {
  return (0.5f + 0.5f * LIBXSMM_ERFF(x/LIBXSMM_SQRTF(2.0f)) + x/(LIBXSMM_SQRTF(2.0f*M_PI)) * LIBXSMM_EXPF(-0.5f*x*x) );
}

LIBXSMM_API_INTERN
void libxsmm_lsfr_Xwide( unsigned int* rng_state, float* prng_out, const unsigned int width ) {
  union { unsigned int i; float f; } rng_num = { 0 };
  const unsigned int state_ld = 16;
  const float one = 1.0f;
  unsigned int w;

  for ( w = 0 ; w < width; ++w ) {
    unsigned int state_0 = rng_state[w + (0 * state_ld)];
    unsigned int state_1 = rng_state[w + (1 * state_ld)];
    unsigned int state_2 = rng_state[w + (2 * state_ld)];
    unsigned int state_3 = rng_state[w + (3 * state_ld)];
    unsigned int tmp_0, tmp_1;
    rng_num.i = state_3 + state_0;
    rng_num.i = rng_num.i >> 9;
    rng_num.i = 0x3f800000 | rng_num.i;
    prng_out[w] = rng_num.f - one;
    tmp_0 = state_1 << 9;
    state_2 = state_2 ^ state_0;
    state_3 = state_3 ^ state_1;
    state_1 = state_1 ^ state_2;
    state_0 = state_0 ^ state_3;
    state_2 = state_2 ^ tmp_0;
    tmp_0 = state_3 << 11;
    tmp_1 = state_3 >> 21;
    state_3 = tmp_0 | tmp_1;
    rng_state[w + (0 * state_ld)] = state_0;
    rng_state[w + (1 * state_ld)] = state_1;
    rng_state[w + (2 * state_ld)] = state_2;
    rng_state[w + (3 * state_ld)] = state_3;
  }
}

LIBXSMM_API_INTERN
float libxsmm_fp32_unary_compute(float in, libxsmm_meltw_unary_type op) {
  float res = 0;
  if ( op == LIBXSMM_MELTW_TYPE_UNARY_IDENTITY || op == LIBXSMM_MELTW_TYPE_UNARY_REPLICATE_COL_VAR || op == LIBXSMM_MELTW_TYPE_UNARY_DUMP) {
    res = in;
  } else if ( op == LIBXSMM_MELTW_TYPE_UNARY_NEGATE) {
    res = -1.0f * in;
  } else if (op == LIBXSMM_MELTW_TYPE_UNARY_X2) {
    res = in * in;
  } else if (op == LIBXSMM_MELTW_TYPE_UNARY_XOR) {
    res = 0;
  } else if (op == LIBXSMM_MELTW_TYPE_UNARY_TANH) {
    res = LIBXSMM_TANHF(in);
  } else if (op == LIBXSMM_MELTW_TYPE_UNARY_SIGMOID) {
    res = libxsmm_fsigmoid(in);
  } else if (op == LIBXSMM_MELTW_TYPE_UNARY_GELU) {
    res = libxsmm_gelu(in);
  } else if (op == LIBXSMM_MELTW_TYPE_UNARY_GELU_INV) {
    res = libxsmm_gelu_inv(in);
  } else if (op == LIBXSMM_MELTW_TYPE_UNARY_TANH_INV) {
    res = libxsmm_tanh_inv(in);
  } else if (op == LIBXSMM_MELTW_TYPE_UNARY_SIGMOID_INV) {
    res = libxsmm_fsigmoid_inv(in);
  } else if (op == LIBXSMM_MELTW_TYPE_UNARY_SQRT) {
    res = LIBXSMM_SQRTF(in);
  } else if (op == LIBXSMM_MELTW_TYPE_UNARY_INC) {
    res = in + 1.0f;
  } else if (op == LIBXSMM_MELTW_TYPE_UNARY_RECIPROCAL) {
    res = 1.0f/in;
  } else if (op == LIBXSMM_MELTW_TYPE_UNARY_RECIPROCAL_SQRT) {
    res = 1.0f/LIBXSMM_SQRTF(in);
  } else if (op == LIBXSMM_MELTW_TYPE_UNARY_EXP) {
    res = LIBXSMM_EXPF(in);
  } else {
    LIBXSMM_ASSERT_MSG(0/*false*/, "Invalid OP");
  }
  return res;
}

LIBXSMM_API_INTERN
double libxsmm_fp64_unary_compute(double in, libxsmm_meltw_unary_type op) {
  double res = 0;
  if ( op == LIBXSMM_MELTW_TYPE_UNARY_IDENTITY || op == LIBXSMM_MELTW_TYPE_UNARY_REPLICATE_COL_VAR || op == LIBXSMM_MELTW_TYPE_UNARY_DUMP) {
    res = in;
  } else if ( op == LIBXSMM_MELTW_TYPE_UNARY_NEGATE) {
    res = -1.0 * in;
  } else if (op == LIBXSMM_MELTW_TYPE_UNARY_X2) {
    res = in * in;
  } else if (op == LIBXSMM_MELTW_TYPE_UNARY_XOR) {
    res = 0;
  } else if (op == LIBXSMM_MELTW_TYPE_UNARY_SQRT) {
    res = sqrt(in);
  } else if (op == LIBXSMM_MELTW_TYPE_UNARY_INC) {
    res = in + 1.0;
  } else if (op == LIBXSMM_MELTW_TYPE_UNARY_RECIPROCAL) {
    res = 1.0/in;
  } else if (op == LIBXSMM_MELTW_TYPE_UNARY_RECIPROCAL_SQRT) {
    res = 1.0/sqrt(in);
  } else {
    LIBXSMM_ASSERT_MSG(0/*false*/, "Invalid OP");
  }
  return res;
}

LIBXSMM_API_INTERN
int libxsmm_is_cmp_op(libxsmm_meltw_binary_type op) {
  int result = 0;
  if (op == LIBXSMM_MELTW_TYPE_BINARY_CMP_OP_GT || op == LIBXSMM_MELTW_TYPE_BINARY_CMP_OP_GE || op == LIBXSMM_MELTW_TYPE_BINARY_CMP_OP_LT || op == LIBXSMM_MELTW_TYPE_BINARY_CMP_OP_LE || op == LIBXSMM_MELTW_TYPE_BINARY_CMP_OP_EQ || op == LIBXSMM_MELTW_TYPE_BINARY_CMP_OP_NE) {
    result = 1;
  }
  return result;
}

LIBXSMM_API_INTERN
void libxsmm_set_bit(unsigned char *bit_matrix, libxsmm_blasint i, libxsmm_blasint j, libxsmm_blasint ld) {
  libxsmm_blasint byte_pos = i/8;
  libxsmm_blasint pos_in_byte = i%8;
  unsigned char byte_to_write = 1;
  byte_to_write = (unsigned char)(byte_to_write << pos_in_byte);
  bit_matrix[byte_pos + j * (ld/8)] |= byte_to_write;
}

LIBXSMM_API_INTERN
void libxsmm_zero_bit(unsigned char *bit_matrix, libxsmm_blasint i, libxsmm_blasint j, libxsmm_blasint ld) {
  libxsmm_blasint byte_pos = i/8;
  libxsmm_blasint pos_in_byte = i%8;
  unsigned char and_mask = 1;
  and_mask = (unsigned char)(and_mask << pos_in_byte);
  and_mask = ~and_mask;
  bit_matrix[byte_pos + j * (ld/8)] = bit_matrix[byte_pos + j * (ld/8)] & and_mask;
}

LIBXSMM_API_INTERN
unsigned char libxsmm_extract_bit(const char *bit_matrix, libxsmm_blasint i, libxsmm_blasint j, libxsmm_blasint ld) {
  unsigned char result = 0;
  libxsmm_blasint byte_load = i/8;
  libxsmm_blasint pos_in_byte = i%8;
  char byte_loaded = bit_matrix[byte_load + j * (ld/8)];
  result = ((unsigned char)(byte_loaded << (7-pos_in_byte))) >> 7;
  result = (result == 0) ? 0 : 1;
  return result;
}

LIBXSMM_API_INTERN
float libxsmm_fp32_binary_compute(float in0, float in1, float out, libxsmm_meltw_binary_type op) {
  float res = out;
  if ( op == LIBXSMM_MELTW_TYPE_BINARY_ADD) {
    res = in0 + in1;
  } else if ( op == LIBXSMM_MELTW_TYPE_BINARY_SUB) {
    res = in0 - in1;
  } else if ( op == LIBXSMM_MELTW_TYPE_BINARY_MUL) {
    res = in0 * in1;
  } else if ( op == LIBXSMM_MELTW_TYPE_BINARY_DIV) {
    res = in0 / in1;
  } else if ( op == LIBXSMM_MELTW_TYPE_BINARY_MULADD) {
    res += in0 * in1;
  } else if ( op == LIBXSMM_MELTW_TYPE_BINARY_MAX) {
    res = (in0 > in1) ? in0 : in1;
  } else if ( op == LIBXSMM_MELTW_TYPE_BINARY_MIN) {
    res = (in0 > in1) ? in1 : in0;
  } else if ( op == LIBXSMM_MELTW_TYPE_BINARY_CMP_OP_GT) {
    res = (in0 > in1) ? 1 : 0;
  } else if ( op == LIBXSMM_MELTW_TYPE_BINARY_CMP_OP_GE) {
    res = (in0 >= in1 ) ? 1 : 0;
  } else if ( op == LIBXSMM_MELTW_TYPE_BINARY_CMP_OP_LT) {
    res = (in0 < in1) ? 1 : 0;
  } else if ( op == LIBXSMM_MELTW_TYPE_BINARY_CMP_OP_LE) {
    res = (in0 <= in1) ? 1 : 0;
  } else if ( op == LIBXSMM_MELTW_TYPE_BINARY_CMP_OP_EQ) {
    res = (in0 == in1) ? 1 : 0;
  } else if ( op == LIBXSMM_MELTW_TYPE_BINARY_CMP_OP_NE) {
    res = (in0 != in1) ? 1 : 0;
  } else {
    LIBXSMM_ASSERT_MSG(0/*false*/, "Invalid OP");
  }
  return res;
}

LIBXSMM_API_INTERN
double libxsmm_fp64_binary_compute(double in0, double in1, double out, libxsmm_meltw_binary_type op) {
  double res = out;
  if ( op == LIBXSMM_MELTW_TYPE_BINARY_ADD) {
    res = in0 + in1;
  } else  if ( op == LIBXSMM_MELTW_TYPE_BINARY_SUB) {
    res = in0 - in1;
  } else if ( op == LIBXSMM_MELTW_TYPE_BINARY_MUL) {
    res = in0 * in1;
  } else if ( op == LIBXSMM_MELTW_TYPE_BINARY_DIV) {
    res = in0 / in1;
  } else if ( op == LIBXSMM_MELTW_TYPE_BINARY_MULADD) {
    res += in0 * in1;
  } else if ( op == LIBXSMM_MELTW_TYPE_BINARY_MAX) {
    res = (in0 > in1) ? in0 : in1;
  } else if ( op == LIBXSMM_MELTW_TYPE_BINARY_MIN) {
    res = (in0 > in1) ? in1 : in0;
  } else {
    LIBXSMM_ASSERT_MSG(0/*false*/, "Invalid OP");
  }
  return res;
}

LIBXSMM_API_INTERN
libxsmm_blasint libxsmm_elementwise_get_index(libxsmm_blasint i, libxsmm_blasint j, libxsmm_blasint ld, const libxsmm_meltw_descriptor *i_mateltwise_desc, unsigned int operand_id) {
  libxsmm_blasint result = 0;
  unsigned int bcast_row = (((operand_id == 0) && (libxsmm_meltw_descriptor_get_operation(i_mateltwise_desc) == LIBXSMM_MELTW_OPERATION_UNARY) && ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_BCAST_ROW) > 0)) ||
                            ((operand_id == 0) && (libxsmm_meltw_descriptor_get_operation(i_mateltwise_desc) == LIBXSMM_MELTW_OPERATION_BINARY) && ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_BINARY_BCAST_ROW_IN_0) > 0)) ||
                            ((operand_id == 0) && (libxsmm_meltw_descriptor_get_operation(i_mateltwise_desc) == LIBXSMM_MELTW_OPERATION_TERNARY) && ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_TERNARY_BCAST_ROW_IN_0) > 0)) ||
                            ((operand_id == 1) && (libxsmm_meltw_descriptor_get_operation(i_mateltwise_desc) == LIBXSMM_MELTW_OPERATION_BINARY) && ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_BINARY_BCAST_ROW_IN_1) > 0)) ||
                            ((operand_id == 1) && (libxsmm_meltw_descriptor_get_operation(i_mateltwise_desc) == LIBXSMM_MELTW_OPERATION_TERNARY) && ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_TERNARY_BCAST_ROW_IN_1) > 0)) ||
                            ((operand_id == 2) && (libxsmm_meltw_descriptor_get_operation(i_mateltwise_desc) == LIBXSMM_MELTW_OPERATION_TERNARY) && ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_TERNARY_BCAST_ROW_IN_2) > 0))) ? 1 : 0;
  unsigned int bcast_col = (((operand_id == 0) && (libxsmm_meltw_descriptor_get_operation(i_mateltwise_desc) == LIBXSMM_MELTW_OPERATION_UNARY) && (libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_REPLICATE_COL_VAR)) ||
                            ((operand_id == 0) && (libxsmm_meltw_descriptor_get_operation(i_mateltwise_desc) == LIBXSMM_MELTW_OPERATION_UNARY) && ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_BCAST_COL) > 0)) ||
                            ((operand_id == 0) && (libxsmm_meltw_descriptor_get_operation(i_mateltwise_desc) == LIBXSMM_MELTW_OPERATION_BINARY) && ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_BINARY_BCAST_COL_IN_0) > 0)) ||
                            ((operand_id == 0) && (libxsmm_meltw_descriptor_get_operation(i_mateltwise_desc) == LIBXSMM_MELTW_OPERATION_TERNARY) && ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_TERNARY_BCAST_COL_IN_0) > 0)) ||
                            ((operand_id == 1) && (libxsmm_meltw_descriptor_get_operation(i_mateltwise_desc) == LIBXSMM_MELTW_OPERATION_BINARY) && ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_BINARY_BCAST_COL_IN_1) > 0)) ||
                            ((operand_id == 1) && (libxsmm_meltw_descriptor_get_operation(i_mateltwise_desc) == LIBXSMM_MELTW_OPERATION_TERNARY) && ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_TERNARY_BCAST_COL_IN_1) > 0)) ||
                            ((operand_id == 2) && (libxsmm_meltw_descriptor_get_operation(i_mateltwise_desc) == LIBXSMM_MELTW_OPERATION_TERNARY) && ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_TERNARY_BCAST_COL_IN_2) > 0))) ? 1 : 0;
  unsigned int bcast_sca = (((operand_id == 0) && (libxsmm_meltw_descriptor_get_operation(i_mateltwise_desc) == LIBXSMM_MELTW_OPERATION_UNARY) && ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_BCAST_SCALAR) > 0)) ||
                            ((operand_id == 0) && (libxsmm_meltw_descriptor_get_operation(i_mateltwise_desc) == LIBXSMM_MELTW_OPERATION_BINARY) && ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_BINARY_BCAST_SCALAR_IN_0) > 0)) ||
                            ((operand_id == 0) && (libxsmm_meltw_descriptor_get_operation(i_mateltwise_desc) == LIBXSMM_MELTW_OPERATION_TERNARY) && ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_TERNARY_BCAST_SCALAR_IN_0) > 0)) ||
                            ((operand_id == 1) && (libxsmm_meltw_descriptor_get_operation(i_mateltwise_desc) == LIBXSMM_MELTW_OPERATION_BINARY) && ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_BINARY_BCAST_SCALAR_IN_1) > 0)) ||
                            ((operand_id == 1) && (libxsmm_meltw_descriptor_get_operation(i_mateltwise_desc) == LIBXSMM_MELTW_OPERATION_TERNARY) && ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_TERNARY_BCAST_SCALAR_IN_1) > 0)) ||
                            ((operand_id == 2) && (libxsmm_meltw_descriptor_get_operation(i_mateltwise_desc) == LIBXSMM_MELTW_OPERATION_TERNARY) && ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_TERNARY_BCAST_SCALAR_IN_2) > 0))) ? 1 : 0;
  if (bcast_row > 0) {
    result = j * ld;
  } else if (bcast_col > 0) {
    result = i;
  } else if (bcast_sca > 0) {
    result = 0;
  } else {
    result = i + j * ld;
  }
  return result;
}

LIBXSMM_API_INTERN
float libxsmm_elementwise_get_float_value(const void *in, libxsmm_blasint i, libxsmm_blasint j, libxsmm_blasint ld, libxsmm_datatype dtype_in, const libxsmm_meltw_descriptor *i_mateltwise_desc, unsigned int operand_id) {
  float result = 0.0;
  if ( dtype_in == LIBXSMM_DATATYPE_F32 ) {
    const float* f_in = (const float*)in;
    result = f_in[libxsmm_elementwise_get_index(i, j, ld, i_mateltwise_desc, operand_id)];
  } else if ( dtype_in == LIBXSMM_DATATYPE_BF16 ) {
    const libxsmm_bfloat16* bf16_in = (const libxsmm_bfloat16*)in;
    result = libxsmm_convert_bf16_to_f32(bf16_in[libxsmm_elementwise_get_index(i, j, ld, i_mateltwise_desc, operand_id)]);
  } else if ( dtype_in == LIBXSMM_DATATYPE_F16 ) {
    const libxsmm_float16* f16_in = (const libxsmm_float16*)in;
    result = libxsmm_convert_f16_to_f32(f16_in[libxsmm_elementwise_get_index(i, j, ld, i_mateltwise_desc, operand_id)]);
  } else if ( dtype_in == LIBXSMM_DATATYPE_BF8 ) {
    const libxsmm_bfloat8* bf8_in = (const libxsmm_bfloat8*)in;
    result = libxsmm_convert_bf8_to_f32(bf8_in[libxsmm_elementwise_get_index(i, j, ld, i_mateltwise_desc, operand_id)]);
  } else if ( dtype_in == LIBXSMM_DATATYPE_HF8 ) {
    const libxsmm_hfloat8* hf8_in = (const libxsmm_hfloat8*)in;
    result = libxsmm_convert_hf8_to_f32(hf8_in[libxsmm_elementwise_get_index(i, j, ld, i_mateltwise_desc, operand_id)]);
  } else {
    /* should not happen */
  }
  return result;
}

LIBXSMM_API_INTERN
void libxsmm_elementwise_store_value(void *out, void* out_value_ptr, libxsmm_blasint i, libxsmm_blasint j, libxsmm_blasint ldo, unsigned int use_stoch, libxsmm_datatype dtype_out, void *rng_state, unsigned int seed_idx) {
  float out_value = *((float*)out_value_ptr);
  if ( dtype_out == LIBXSMM_DATATYPE_F32 ) {
    float* f_out = (float*)out;
    f_out[(j*ldo) + i] = out_value;
  } else if ( dtype_out == LIBXSMM_DATATYPE_BF16 ) {
    libxsmm_bfloat16* bf16_out = (libxsmm_bfloat16*)out;
    bf16_out[(j*ldo) + i] = libxsmm_convert_f32_to_bf16_rne(out_value);
  } else if ( dtype_out == LIBXSMM_DATATYPE_F16 ) {
    libxsmm_float16* f16_out = (libxsmm_float16*)out;
    f16_out[(j*ldo) + i] = libxsmm_convert_f32_to_f16(out_value);
  } else if ( dtype_out == LIBXSMM_DATATYPE_BF8 ) {
    libxsmm_bfloat8* bf8_out = (libxsmm_bfloat8*)out;
    if (use_stoch > 0) {
      libxsmm_stochastic_convert_fp32_bf8(&out_value, &(bf8_out[(j*ldo) + i]), 1, rng_state, seed_idx);
    } else {
      bf8_out[(j*ldo) + i] = libxsmm_convert_f32_to_bf8_rne(out_value);
    }
  } else if ( dtype_out == LIBXSMM_DATATYPE_HF8 ) {
    libxsmm_hfloat8* hf8_out = (libxsmm_hfloat8*)out;
    hf8_out[(j*ldo) + i] = libxsmm_convert_f32_to_hf8_rne(out_value);
  } else {
    /* should not happen */
  }
  return;
}

LIBXSMM_API_INTERN
unsigned int libxsmm_is_reduce_op(const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  unsigned int result = 0;
  if ( libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_REDUCE_X_X2_OP_ADD ||
       libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_REDUCE_X_OP_ADD ||
       libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_REDUCE_X2_OP_ADD ||
       libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_REDUCE_X_OP_MAX ||
       libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_REDUCE_X_OP_MIN ||
       libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_REDUCE_COLS_IDX_OP_ADD ||
       libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_REDUCE_COLS_IDX_OP_MAX ||
       libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_REDUCE_COLS_IDX_OP_MIN ||
       libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_REDUCE_X_OP_ABSMAX  ) {
    result = 1;
  }
  return result;
}

LIBXSMM_API_INTERN
unsigned int libxsmm_elementwise_bitmove_typesize(libxsmm_datatype dtype) {
  switch ((int)dtype) {
    case LIBXSMM_DATATYPE_F64: case LIBXSMM_DATATYPE_I64: case LIBXSMM_DATATYPE_U64:
      return 8;
    case LIBXSMM_DATATYPE_F32: case LIBXSMM_DATATYPE_I32: case LIBXSMM_DATATYPE_U32:
      return 4;
    case LIBXSMM_DATATYPE_BF16: case LIBXSMM_DATATYPE_F16: case LIBXSMM_DATATYPE_I16: case LIBXSMM_DATATYPE_U16:
      return 2;
    case LIBXSMM_DATATYPE_BF8: case LIBXSMM_DATATYPE_HF8: case LIBXSMM_DATATYPE_I8: case LIBXSMM_DATATYPE_U8:
      return 1;
    default:
      return 0;
  }
}

LIBXSMM_API_INTERN
unsigned int libxsmm_elementwise_is_bitcopy(const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  const libxsmm_datatype dtype_in = (libxsmm_datatype)libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0);
  const libxsmm_datatype dtype_out = (libxsmm_datatype)libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT);
  const unsigned int op = libxsmm_meltw_descriptor_get_param(i_mateltwise_desc);
  return ( (LIBXSMM_MELTW_OPERATION_UNARY == libxsmm_meltw_descriptor_get_operation(i_mateltwise_desc)) &&
           ((LIBXSMM_MELTW_TYPE_UNARY_IDENTITY == op) || (LIBXSMM_MELTW_TYPE_UNARY_REPLICATE_COL_VAR == op) || (LIBXSMM_MELTW_TYPE_UNARY_DUMP == op)) &&
           (0 != libxsmm_elementwise_bitmove_typesize(dtype_in)) &&
           (LIBXSMM_GETENUM_SIGNED_DATATYPE(dtype_in) == LIBXSMM_GETENUM_SIGNED_DATATYPE(dtype_out)) ) ? 1 : 0;
}

LIBXSMM_API_INTERN
void libxsmm_ref_transpose(libxsmm_meltw_unary_param *param, const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  libxsmm_blasint i, j;
  const char *in = (const char*)param->in.primary;
  char* out = (char*)param->out.primary;
  const libxsmm_blasint M = i_mateltwise_desc->m;
  const libxsmm_blasint N = i_mateltwise_desc->n;
  const libxsmm_blasint ldi = i_mateltwise_desc->ldi;
  const libxsmm_blasint ldo = i_mateltwise_desc->ldo;
  const size_t tsize = libxsmm_elementwise_bitmove_typesize((libxsmm_datatype)libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0));

  for ( i = 0; i < N; ++i ) {
    for ( j = 0; j < M; ++j ) {
      memcpy(out + (size_t)((j*ldo)+i)*tsize, in + (size_t)((i*ldi)+j)*tsize, tsize);
    }
  }
}

LIBXSMM_API_INTERN
void libxsmm_ref_vnni2_to_vnni2T_16bit(libxsmm_meltw_unary_param *param, const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  libxsmm_blasint i, j, j2, i2;
  unsigned short *in = (unsigned short*)param->in.primary;
  unsigned short *out = (unsigned short*)param->out.primary;
  const libxsmm_blasint M = i_mateltwise_desc->m;
  const libxsmm_blasint N = i_mateltwise_desc->n;
  const libxsmm_blasint ldi = i_mateltwise_desc->ldi;
  const libxsmm_blasint ldo = i_mateltwise_desc->ldo;
  for ( j = 0; j < M/2; ++j ) {
    for ( i = 0; i < N/2 ; ++i ) {
      for ( j2 = 0; j2 < 2; ++j2 ) {
        for ( i2 = 0; i2 < 2; ++i2 ) {
          out[j*ldo*2+j2+(i*2+i2)*2] = in[i*ldi*2+i2+(j*2+j2)*2];
        }
      }
    }
  }
  return;
}

LIBXSMM_API_INTERN
void libxsmm_ref_vnni4_to_vnni4T_16bit(libxsmm_meltw_unary_param *param, const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  libxsmm_blasint i, j, j2, i2;
  unsigned short *in = (unsigned short*)param->in.primary;
  unsigned short *out = (unsigned short*)param->out.primary;
  const libxsmm_blasint M = i_mateltwise_desc->m;
  const libxsmm_blasint N = i_mateltwise_desc->n;
  const libxsmm_blasint ldi = i_mateltwise_desc->ldi;
  const libxsmm_blasint ldo = i_mateltwise_desc->ldo;
  /* to vnni */
  for ( j = 0; j < M/4; ++j ) {
    for ( i = 0; i < N/4 ; ++i ) {
      for ( j2 = 0; j2 < 4; ++j2 ) {
        for ( i2 = 0; i2 < 4; ++i2 ) {
          out[j*ldo*4+j2+(i*4+i2)*4] = in[i*ldi*4+i2+(j*4+j2)*4];
        }
      }
    }
  }
  return;
}

LIBXSMM_API_INTERN
void libxsmm_ref_vnni4_to_vnni4T_08bit(libxsmm_meltw_unary_param *param, const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  libxsmm_blasint i, j, j2, i2;
  unsigned char *in = (unsigned char*)param->in.primary;
  unsigned char *out = (unsigned char*)param->out.primary;
  const libxsmm_blasint M = i_mateltwise_desc->m;
  const libxsmm_blasint N = i_mateltwise_desc->n;
  const libxsmm_blasint ldi = i_mateltwise_desc->ldi;
  const libxsmm_blasint ldo = i_mateltwise_desc->ldo;
  /* to vnni */
  for ( j = 0; j < M/4; ++j ) {
    for ( i = 0; i < N/4 ; ++i ) {
      for ( j2 = 0; j2 < 4; ++j2 ) {
        for ( i2 = 0; i2 < 4; ++i2 ) {
          out[j*ldo*4+j2+(i*4+i2)*4] = in[i*ldi*4+i2+(j*4+j2)*4];
        }
      }
    }
  }
}

LIBXSMM_API_INTERN
void libxsmm_ref_vnni8_to_vnni8T_16bit(libxsmm_meltw_unary_param *param, const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  libxsmm_blasint i, j, j2, i2;
  unsigned short *in = (unsigned short*)param->in.primary;
  unsigned short *out = (unsigned short*)param->out.primary;
  const libxsmm_blasint M = i_mateltwise_desc->m;
  const libxsmm_blasint N = i_mateltwise_desc->n;
  const libxsmm_blasint ldi = i_mateltwise_desc->ldi;
  const libxsmm_blasint ldo = i_mateltwise_desc->ldo;
  /* to vnni */
  for ( j = 0; j < M/8; ++j ) {
    for ( i = 0; i < N/8 ; ++i ) {
      for ( j2 = 0; j2 < 8; ++j2 ) {
        for ( i2 = 0; i2 < 8; ++i2 ) {
          out[j*ldo*8+j2+(i*8+i2)*8] = in[i*ldi*8+i2+(j*8+j2)*8];
        }
      }
    }
  }
  return;
}

LIBXSMM_API_INTERN
void libxsmm_ref_vnni8_to_vnni8T_08bit(libxsmm_meltw_unary_param *param, const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  libxsmm_blasint i, j, j2, i2;
  unsigned char *in = (unsigned char*)param->in.primary;
  unsigned char *out = (unsigned char*)param->out.primary;
  const libxsmm_blasint M = i_mateltwise_desc->m;
  const libxsmm_blasint N = i_mateltwise_desc->n;
  const libxsmm_blasint ldi = i_mateltwise_desc->ldi;
  const libxsmm_blasint ldo = i_mateltwise_desc->ldo;
  /* to vnni */
  for ( j = 0; j < M/8; ++j ) {
    for ( i = 0; i < N/8 ; ++i ) {
      for ( j2 = 0; j2 < 8; ++j2 ) {
        for ( i2 = 0; i2 < 8; ++i2 ) {
          out[j*ldo*8+j2+(i*8+i2)*8] = in[i*ldi*8+i2+(j*8+j2)*8];
        }
      }
    }
  }
  return;
}

LIBXSMM_API_INTERN
void libxsmm_ref_norm_to_vnni2_16bit(libxsmm_meltw_unary_param *param, const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  libxsmm_blasint i, j, j2;
  unsigned short *in = (unsigned short*)param->in.primary;
  unsigned short *out = (unsigned short*)param->out.primary;
  const libxsmm_blasint M = i_mateltwise_desc->m;
  const libxsmm_blasint N = i_mateltwise_desc->n;
  const libxsmm_blasint ldi = i_mateltwise_desc->ldi;
  const libxsmm_blasint ldo = i_mateltwise_desc->ldo;
  libxsmm_blasint Nn = N + (N%2);

  for ( i = 0; i < ldo*Nn; ++i ) {
    out[i] = 0;
  }
  /* to vnni */
  for ( j = 0; j < Nn/2; ++j ) {
    for ( i = 0; i < M ; ++i ) {
      for ( j2 = 0; (j2 < 2) && ((j*2)+j2 < N); ++j2 ) {
        out[(j*ldo*2)+(i*2)+j2] = in[(((j*2)+j2)*ldi)+i];
      }
    }
  }

  return;
}

LIBXSMM_API_INTERN
void libxsmm_ref_norm_to_vnni2T_16bit(libxsmm_meltw_unary_param *param, const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  libxsmm_blasint i, j, i2;
  unsigned short *in = (unsigned short*)param->in.primary;
  unsigned short *out = (unsigned short*)param->out.primary;
  const libxsmm_blasint M = i_mateltwise_desc->m;
  const libxsmm_blasint N = i_mateltwise_desc->n;
  const libxsmm_blasint ldi = i_mateltwise_desc->ldi;
  const libxsmm_blasint ldo = i_mateltwise_desc->ldo;

  /* to vnni */
  for ( i = 0; i < M/2; ++i ) {
    for ( j = 0; j < N ; ++j ) {
      for ( i2 = 0; i2 < 2; ++i2 ) {
        out[(i*ldo*2)+(j*2)+i2] = in[(j*ldi)+(i*2+i2)];
      }
    }
  }

  return;
}

LIBXSMM_API_INTERN
void libxsmm_ref_vnni8T_to_norm_16bit(libxsmm_meltw_unary_param *param, const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  libxsmm_blasint i, j, i2;
  unsigned short *in = (unsigned short*)param->in.primary;
  unsigned short *out = (unsigned short*)param->out.primary;
  const libxsmm_blasint M = i_mateltwise_desc->n;
  const libxsmm_blasint N = i_mateltwise_desc->m;
  const libxsmm_blasint ldi = i_mateltwise_desc->ldi;
  const libxsmm_blasint ldo = i_mateltwise_desc->ldo;
  /* to vnni */
  for ( i = 0; i < M/8; ++i ) {
    for ( j = 0; j < N ; ++j ) {
      for ( i2 = 0; i2 < 8; ++i2 ) {
        out[(j*ldo)+(i*8)+i2] = in[(i*ldi*8)+(j*8+i2)];
      }
    }
  }

  return;
}

LIBXSMM_API_INTERN
void libxsmm_ref_vnni4T_to_norm_16bit(libxsmm_meltw_unary_param *param, const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  libxsmm_blasint i, j, i2;
  unsigned short *in = (unsigned short*)param->in.primary;
  unsigned short *out = (unsigned short*)param->out.primary;
  const libxsmm_blasint M = i_mateltwise_desc->n;
  const libxsmm_blasint N = i_mateltwise_desc->m;
  const libxsmm_blasint ldi = i_mateltwise_desc->ldi;
  const libxsmm_blasint ldo = i_mateltwise_desc->ldo;

  /* to vnni */
  for ( i = 0; i < M/4; ++i ) {
    for ( j = 0; j < N ; ++j ) {
      for ( i2 = 0; i2 < 4; ++i2 ) {
        out[(j*ldo)+(i*4)+i2] = in[(i*ldi*4)+(j*4+i2)];
      }
    }
  }

  return;
}

LIBXSMM_API_INTERN
void libxsmm_ref_vnni2T_to_norm_16bit(libxsmm_meltw_unary_param *param, const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  libxsmm_blasint i, j, i2;
  unsigned short *in = (unsigned short*)param->in.primary;
  unsigned short *out = (unsigned short*)param->out.primary;
  const libxsmm_blasint M = i_mateltwise_desc->n;
  const libxsmm_blasint N = i_mateltwise_desc->m;
  const libxsmm_blasint ldi = i_mateltwise_desc->ldi;
  const libxsmm_blasint ldo = i_mateltwise_desc->ldo;

  /* to vnni */
  for ( i = 0; i < M/2; ++i ) {
    for ( j = 0; j < N ; ++j ) {
      for ( i2 = 0; i2 < 2; ++i2 ) {
        out[(j*ldo)+(i*2)+i2] = in[(i*ldi*2)+(j*2+i2)];
      }
    }
  }
  return;
}

LIBXSMM_API_INTERN
void libxsmm_ref_norm_to_vnni4T_16bit(libxsmm_meltw_unary_param *param, const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  libxsmm_blasint i, j, i2;
  unsigned short *in = (unsigned short*)param->in.primary;
  unsigned short *out = (unsigned short*)param->out.primary;
  const libxsmm_blasint M = i_mateltwise_desc->m;
  const libxsmm_blasint N = i_mateltwise_desc->n;
  const libxsmm_blasint ldi = i_mateltwise_desc->ldi;
  const libxsmm_blasint ldo = i_mateltwise_desc->ldo;

  /* to vnni */
  for ( i = 0; i < M/4; ++i ) {
    for ( j = 0; j < N ; ++j ) {
      for ( i2 = 0; i2 < 4; ++i2 ) {
        out[(i*ldo*4)+(j*4)+i2] = in[(j*ldi)+(i*4+i2)];
      }
    }
  }
  return;
}

LIBXSMM_API_INTERN
void libxsmm_ref_norm_to_vnni8T_16bit(libxsmm_meltw_unary_param *param, const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  libxsmm_blasint i, j, i2;
  unsigned short *in = (unsigned short*)param->in.primary;
  unsigned short *out = (unsigned short*)param->out.primary;
  const libxsmm_blasint M = i_mateltwise_desc->m;
  const libxsmm_blasint N = i_mateltwise_desc->n;
  const libxsmm_blasint ldi = i_mateltwise_desc->ldi;
  const libxsmm_blasint ldo = i_mateltwise_desc->ldo;

  /* to vnni */
  for ( i = 0; i < M/8; ++i ) {
    for ( j = 0; j < N ; ++j ) {
      for ( i2 = 0; i2 < 8; ++i2 ) {
        out[(i*ldo*8)+(j*8)+i2] = in[(j*ldi)+(i*8+i2)];
      }
    }
  }
  return;
}

LIBXSMM_API_INTERN
void libxsmm_ref_norm_to_vnni4_16bit(libxsmm_meltw_unary_param *param, const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  libxsmm_blasint i, j, j2;
  unsigned short *in = (unsigned short*)param->in.primary;
  unsigned short *out = (unsigned short*)param->out.primary;
  const libxsmm_blasint M = i_mateltwise_desc->m;
  const libxsmm_blasint N = i_mateltwise_desc->n;
  const libxsmm_blasint ldi = i_mateltwise_desc->ldi;
  const libxsmm_blasint ldo = i_mateltwise_desc->ldo;
  libxsmm_blasint Nn = ((N%4) == 0) ? N : LIBXSMM_UP(N, 4);

  for ( i = 0; i < ldo*Nn; ++i ) {
    out[i] = 0;
  }
  /* to vnni */
  for ( j = 0; j < Nn/4; ++j ) {
    for ( i = 0; i < M ; ++i ) {
      for ( j2 = 0; (j2 < 4) && ((j*4)+j2 < N); ++j2 ) {
        out[(j*ldo*4)+(i*4)+j2] = in[(((j*4)+j2)*ldi)+i];
      }
    }
  }
  return;
}

LIBXSMM_API_INTERN
void libxsmm_ref_norm_to_vnni8_16bit(libxsmm_meltw_unary_param *param, const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  libxsmm_blasint i, j, j2;
  unsigned short *in = (unsigned short*)param->in.primary;
  unsigned short *out = (unsigned short*)param->out.primary;
  const libxsmm_blasint M = i_mateltwise_desc->m;
  const libxsmm_blasint N = i_mateltwise_desc->n;
  const libxsmm_blasint ldi = i_mateltwise_desc->ldi;
  const libxsmm_blasint ldo = i_mateltwise_desc->ldo;
  libxsmm_blasint Nn = ((N%8) == 0) ? N : LIBXSMM_UP(N, 8);

  for ( i = 0; i < ldo*Nn; ++i ) {
    out[i] = 0;
  }
  /* to vnni */
  for ( j = 0; j < Nn/8; ++j ) {
    for ( i = 0; i < M ; ++i ) {
      for ( j2 = 0; (j2 < 8) && ((j*8)+j2 < N); ++j2 ) {
        out[(j*ldo*8)+(i*8)+j2] = in[(((j*8)+j2)*ldi)+i];
      }
    }
  }
  return;
}

LIBXSMM_API_INTERN
void libxsmm_ref_norm_to_vnni4_08bit(libxsmm_meltw_unary_param *param, const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  libxsmm_blasint i, j, j2;
  unsigned char *in = (unsigned char*)param->in.primary;
  unsigned char *out = (unsigned char*)param->out.primary;
  const libxsmm_blasint M = i_mateltwise_desc->m;
  const libxsmm_blasint N = i_mateltwise_desc->n;
  const libxsmm_blasint ldi = i_mateltwise_desc->ldi;
  const libxsmm_blasint ldo = i_mateltwise_desc->ldo;
  libxsmm_blasint Nn = ((N%4) == 0) ? N : LIBXSMM_UP(N, 4);

  for ( i = 0; i < ldo*Nn; ++i ) {
    out[i] = 0;
  }
  /* to vnni */
  for ( j = 0; j < Nn/4; ++j ) {
    for ( i = 0; i < M ; ++i ) {
      for ( j2 = 0; (j2 < 4) && ((j*4)+j2 < N); ++j2 ) {
        out[(j*ldo*4)+(i*4)+j2] = in[(((j*4)+j2)*ldi)+i];
      }
    }
  }
  return;
}

LIBXSMM_API_INTERN
void libxsmm_ref_norm_to_vnni8_08bit(libxsmm_meltw_unary_param *param, const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  libxsmm_blasint i, j, j2;
  unsigned char *in = (unsigned char*)param->in.primary;
  unsigned char *out = (unsigned char*)param->out.primary;
  const libxsmm_blasint M = i_mateltwise_desc->m;
  const libxsmm_blasint N = i_mateltwise_desc->n;
  const libxsmm_blasint ldi = i_mateltwise_desc->ldi;
  const libxsmm_blasint ldo = i_mateltwise_desc->ldo;
  libxsmm_blasint Nn = ((N%8) == 0) ? N : LIBXSMM_UP(N, 8);

  for ( i = 0; i < ldo*Nn; ++i ) {
    out[i] = 0;
  }
  /* to vnni */
  for ( j = 0; j < Nn/8; ++j ) {
    for ( i = 0; i < M ; ++i ) {
      for ( j2 = 0; (j2 < 8) && ((j*8)+j2 < N); ++j2 ) {
        out[(j*ldo*8)+(i*8)+j2] = in[(((j*8)+j2)*ldi)+i];
      }
    }
  }
  return;
}

LIBXSMM_API_INTERN
void libxsmm_ref_vnni4_to_norm_08bit(libxsmm_meltw_unary_param *param, const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  libxsmm_blasint i, j;
  unsigned char *in = (unsigned char*)param->in.primary;
  unsigned char *out = (unsigned char*)param->out.primary;
  const libxsmm_blasint M = i_mateltwise_desc->m;
  const libxsmm_blasint N = i_mateltwise_desc->n;
  const libxsmm_blasint ldi = i_mateltwise_desc->ldi;
  const libxsmm_blasint ldo = i_mateltwise_desc->ldo;

  /* to vnni */
  for ( i = 0; i < N; ++i ) {
    for ( j = 0; j < M; ++j ) {
      out[(i*ldo)+j] = in[((i/4)*ldi*4)+j*4+(i%4)];
    }
  }
  return;
}

LIBXSMM_API_INTERN
void libxsmm_ref_vnni8_to_norm_08bit(libxsmm_meltw_unary_param *param, const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  libxsmm_blasint i, j;
  unsigned char *in = (unsigned char*)param->in.primary;
  unsigned char *out = (unsigned char*)param->out.primary;
  const libxsmm_blasint M = i_mateltwise_desc->m;
  const libxsmm_blasint N = i_mateltwise_desc->n;
  const libxsmm_blasint ldi = i_mateltwise_desc->ldi;
  const libxsmm_blasint ldo = i_mateltwise_desc->ldo;

  for ( i = 0; i < N; ++i ) {
    for ( j = 0; j < M; ++j ) {
      out[(i*ldo)+j] = in[((i/8)*ldi*8)+j*8+(i%8)];
    }
  }
  return;
}

LIBXSMM_API_INTERN
void libxsmm_ref_vnni4_to_vnni2_08bit(libxsmm_meltw_unary_param *param, const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  libxsmm_blasint i, j;
  unsigned char *in = (unsigned char*)param->in.primary;
  unsigned char *out = (unsigned char*)param->out.primary;
  const libxsmm_blasint M = i_mateltwise_desc->m;
  const libxsmm_blasint N = i_mateltwise_desc->n;
  const libxsmm_blasint ldi = i_mateltwise_desc->ldi;
  const libxsmm_blasint ldo = i_mateltwise_desc->ldo;

  /* to vnni */
  for ( i = 0; i < N; ++i ) {
    for ( j = 0; j < M; ++j ) {
      out[((i/2)*ldo*2)+j*2+(i%2)] = in[((i/4)*ldi*4)+j*4+(i%4)];
    }
  }
  return;
}

LIBXSMM_API_INTERN
void libxsmm_ref_norm_padn_mod2_16bit(libxsmm_meltw_unary_param *param, const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  libxsmm_blasint i, j;
  unsigned short *in = (unsigned short*)param->in.primary;
  unsigned short *out = (unsigned short*)param->out.primary;
  const libxsmm_blasint M = i_mateltwise_desc->m;
  const libxsmm_blasint N = i_mateltwise_desc->n;
  const libxsmm_blasint ldi = i_mateltwise_desc->ldi;
  const libxsmm_blasint ldo = i_mateltwise_desc->ldo;
  libxsmm_blasint Nn = ((N%2) == 0) ? N : N+1;

  for ( i = 0; i < ldo*Nn; ++i ) {
    out[i] = 0;
  }
  /* to vnni */
  for ( j = 0; j < N; ++j ) {
    for ( i = 0; i < M ; ++i ) {
      out[(j*ldo)+i] = in[(j*ldi)+i];
    }
  }
  return;
}

LIBXSMM_API_INTERN
void libxsmm_ref_norm_padm_mod2_16bit(libxsmm_meltw_unary_param *param, const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  libxsmm_blasint i, j;
  unsigned short *in = (unsigned short*)param->in.primary;
  unsigned short *out = (unsigned short*)param->out.primary;
  const libxsmm_blasint M = i_mateltwise_desc->m;
  const libxsmm_blasint N = i_mateltwise_desc->n;
  const libxsmm_blasint ldi = i_mateltwise_desc->ldi;
  const libxsmm_blasint ldo = i_mateltwise_desc->ldo;

  for ( i = 0; i < ldo*N; ++i ) {
    out[i] = 0;
  }

  /* to vnni */
  for ( j = 0; j < N; ++j ) {
    for ( i = 0; i < M ; ++i ) {
      out[(j*ldo)+i] = in[(j*ldi)+i];
    }
  }
  return;
}

LIBXSMM_API_INTERN
void libxsmm_ref_norm_padnm_mod2_16bit(libxsmm_meltw_unary_param *param, const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  libxsmm_blasint i, j;
  unsigned short *in = (unsigned short*)param->in.primary;
  unsigned short *out = (unsigned short*)param->out.primary;
  const libxsmm_blasint M = i_mateltwise_desc->m;
  const libxsmm_blasint N = i_mateltwise_desc->n;
  const libxsmm_blasint ldi = i_mateltwise_desc->ldi;
  const libxsmm_blasint ldo = i_mateltwise_desc->ldo;
  libxsmm_blasint Nn = ((N%2) == 0) ? N : N+1;

  for ( i = 0; i < ldo*Nn; ++i ) {
    out[i] = 0;
  }

  /* to vnni */
  for ( j = 0; j < N; ++j ) {
    for ( i = 0; i < M ; ++i ) {
      out[(j*ldo)+i] = in[(j*ldi)+i];
    }
  }
  return;
}

LIBXSMM_API_INTERN
void libxsmm_ref_norm_padn_mod4_08bit(libxsmm_meltw_unary_param *param, const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  libxsmm_blasint i, j;
  unsigned char *in = (unsigned char*)param->in.primary;
  unsigned char *out = (unsigned char*)param->out.primary;
  const libxsmm_blasint M = i_mateltwise_desc->m;
  const libxsmm_blasint N = i_mateltwise_desc->n;
  const libxsmm_blasint ldi = i_mateltwise_desc->ldi;
  const libxsmm_blasint ldo = i_mateltwise_desc->ldo;
  libxsmm_blasint Nn = ((N%4) == 0) ? N : LIBXSMM_UP(N, 4);

  for ( i = 0; i < ldo*Nn; ++i ) {
    out[i] = 0;
  }

  /* to vnni */
  for ( j = 0; j < N; ++j ) {
    for ( i = 0; i < M ; ++i ) {
      out[(j*ldo)+i] = in[(j*ldi)+i];
    }
  }
  return;
}

LIBXSMM_API_INTERN
void libxsmm_ref_norm_padm_mod4_08bit(libxsmm_meltw_unary_param *param, const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  libxsmm_blasint i, j;
  unsigned char *in = (unsigned char*)param->in.primary;
  unsigned char *out = (unsigned char*)param->out.primary;
  const libxsmm_blasint M = i_mateltwise_desc->m;
  const libxsmm_blasint N = i_mateltwise_desc->n;
  const libxsmm_blasint ldi = i_mateltwise_desc->ldi;
  const libxsmm_blasint ldo = i_mateltwise_desc->ldo;

  for ( i = 0; i < ldo*N; ++i ) {
    out[i] = 0;
  }

  /* to vnni */
  for ( j = 0; j < N; ++j ) {
    for ( i = 0; i < M ; ++i ) {
      out[(j*ldo)+i] = in[(j*ldi)+i];
    }
  }
  return;
}

LIBXSMM_API_INTERN
void libxsmm_ref_norm_padnm_mod4_08bit(libxsmm_meltw_unary_param *param, const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  libxsmm_blasint i, j;
  unsigned char *in = (unsigned char*)param->in.primary;
  unsigned char *out = (unsigned char*)param->out.primary;
  const libxsmm_blasint M = i_mateltwise_desc->m;
  const libxsmm_blasint N = i_mateltwise_desc->n;
  const libxsmm_blasint ldi = i_mateltwise_desc->ldi;
  const libxsmm_blasint ldo = i_mateltwise_desc->ldo;
  libxsmm_blasint Nn = ((N%4) == 0) ? N : LIBXSMM_UP(N, 4);

  for ( i = 0; i < ldo*Nn; ++i ) {
    out[i] = 0;
  }

  /* to vnni */
  for ( j = 0; j < N; ++j ) {
    for ( i = 0; i < M ; ++i ) {
      out[(j*ldo)+i] = in[(j*ldi)+i];
    }
  }

  return;
}

typedef void (*libxsmm_ref_transform_function)(libxsmm_meltw_unary_param *param, const libxsmm_meltw_descriptor *i_mateltwise_desc);

/* NULL if the reference has no implementation for the transform and element width */
LIBXSMM_API_INTERN
libxsmm_ref_transform_function libxsmm_elementwise_transform_ref_function(const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  const libxsmm_datatype dtype_in = (libxsmm_datatype)libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0);
  const libxsmm_datatype dtype_out = (libxsmm_datatype)libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT);
  const unsigned int tsize = libxsmm_elementwise_bitmove_typesize(dtype_in);
  libxsmm_ref_transform_function result = NULL;

  if ( (0 == tsize) || (tsize != libxsmm_elementwise_bitmove_typesize(dtype_out)) ) {
    return NULL;
  }
  switch ( (int)libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) ) {
    case LIBXSMM_MELTW_TYPE_UNARY_TRANSFORM_NORM_TO_NORMT:
      result = libxsmm_ref_transpose; break;
    case LIBXSMM_MELTW_TYPE_UNARY_TRANSFORM_VNNI2_TO_VNNI2T:
      result = (2 == tsize) ? libxsmm_ref_vnni2_to_vnni2T_16bit : NULL; break;
    case LIBXSMM_MELTW_TYPE_UNARY_TRANSFORM_VNNI4_TO_VNNI4T:
      result = (2 == tsize) ? libxsmm_ref_vnni4_to_vnni4T_16bit : ((1 == tsize) ? libxsmm_ref_vnni4_to_vnni4T_08bit : NULL); break;
    case LIBXSMM_MELTW_TYPE_UNARY_TRANSFORM_VNNI8_TO_VNNI8T:
      result = (2 == tsize) ? libxsmm_ref_vnni8_to_vnni8T_16bit : ((1 == tsize) ? libxsmm_ref_vnni8_to_vnni8T_08bit : NULL); break;
    case LIBXSMM_MELTW_TYPE_UNARY_TRANSFORM_NORM_TO_VNNI2:
    case LIBXSMM_MELTW_TYPE_UNARY_TRANSFORM_NORM_TO_VNNI2_PAD:
      result = (2 == tsize) ? libxsmm_ref_norm_to_vnni2_16bit : NULL; break;
    case LIBXSMM_MELTW_TYPE_UNARY_TRANSFORM_NORM_TO_VNNI2T:
      result = (2 == tsize) ? libxsmm_ref_norm_to_vnni2T_16bit : NULL; break;
    case LIBXSMM_MELTW_TYPE_UNARY_TRANSFORM_NORM_TO_VNNI4T:
      result = (2 == tsize) ? libxsmm_ref_norm_to_vnni4T_16bit : NULL; break;
    case LIBXSMM_MELTW_TYPE_UNARY_TRANSFORM_NORM_TO_VNNI8T:
      result = (2 == tsize) ? libxsmm_ref_norm_to_vnni8T_16bit : NULL; break;
    case LIBXSMM_MELTW_TYPE_UNARY_TRANSFORM_VNNI2T_TO_NORM:
      result = (2 == tsize) ? libxsmm_ref_vnni2T_to_norm_16bit : NULL; break;
    case LIBXSMM_MELTW_TYPE_UNARY_TRANSFORM_VNNI4T_TO_NORM:
      result = (2 == tsize) ? libxsmm_ref_vnni4T_to_norm_16bit : NULL; break;
    case LIBXSMM_MELTW_TYPE_UNARY_TRANSFORM_VNNI8T_TO_NORM:
      result = (2 == tsize) ? libxsmm_ref_vnni8T_to_norm_16bit : NULL; break;
    case LIBXSMM_MELTW_TYPE_UNARY_TRANSFORM_NORM_TO_VNNI4:
    case LIBXSMM_MELTW_TYPE_UNARY_TRANSFORM_NORM_TO_VNNI4_PAD:
      result = (2 == tsize) ? libxsmm_ref_norm_to_vnni4_16bit : ((1 == tsize) ? libxsmm_ref_norm_to_vnni4_08bit : NULL); break;
    case LIBXSMM_MELTW_TYPE_UNARY_TRANSFORM_NORM_TO_VNNI8:
    case LIBXSMM_MELTW_TYPE_UNARY_TRANSFORM_NORM_TO_VNNI8_PAD:
      result = (2 == tsize) ? libxsmm_ref_norm_to_vnni8_16bit : ((1 == tsize) ? libxsmm_ref_norm_to_vnni8_08bit : NULL); break;
    case LIBXSMM_MELTW_TYPE_UNARY_TRANSFORM_VNNI4_TO_VNNI2:
      result = ((1 == tsize) && (0 == i_mateltwise_desc->n % 4)) ? libxsmm_ref_vnni4_to_vnni2_08bit : NULL; break;
    case LIBXSMM_MELTW_TYPE_UNARY_TRANSFORM_VNNI4_TO_NORM:
      result = ((1 == tsize) && (0 == i_mateltwise_desc->n % 4)) ? libxsmm_ref_vnni4_to_norm_08bit : NULL; break;
    case LIBXSMM_MELTW_TYPE_UNARY_TRANSFORM_VNNI8_TO_NORM:
      result = ((1 == tsize) && (0 == i_mateltwise_desc->n % 8)) ? libxsmm_ref_vnni8_to_norm_08bit : NULL; break;
    case LIBXSMM_MELTW_TYPE_UNARY_TRANSFORM_PADN_MOD2:
      result = (2 == tsize) ? libxsmm_ref_norm_padn_mod2_16bit : NULL; break;
    case LIBXSMM_MELTW_TYPE_UNARY_TRANSFORM_PADM_MOD2:
      result = (2 == tsize) ? libxsmm_ref_norm_padm_mod2_16bit : NULL; break;
    case LIBXSMM_MELTW_TYPE_UNARY_TRANSFORM_PADNM_MOD2:
      result = (2 == tsize) ? libxsmm_ref_norm_padnm_mod2_16bit : NULL; break;
    case LIBXSMM_MELTW_TYPE_UNARY_TRANSFORM_PADN_MOD4:
      result = (1 == tsize) ? libxsmm_ref_norm_padn_mod4_08bit : NULL; break;
    case LIBXSMM_MELTW_TYPE_UNARY_TRANSFORM_PADM_MOD4:
      result = (1 == tsize) ? libxsmm_ref_norm_padm_mod4_08bit : NULL; break;
    case LIBXSMM_MELTW_TYPE_UNARY_TRANSFORM_PADNM_MOD4:
      result = (1 == tsize) ? libxsmm_ref_norm_padnm_mod4_08bit : NULL; break;
    default: ;
  }
  return result;
}

LIBXSMM_API_INTERN
void libxsmm_elementwise_transform_kernel(libxsmm_meltw_unary_param *param, const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  const libxsmm_ref_transform_function function = libxsmm_elementwise_transform_ref_function(i_mateltwise_desc);
  LIBXSMM_ASSERT(NULL != function);
  if (NULL != function) {
    function(param, i_mateltwise_desc);
  }
}

LIBXSMM_API_INTERN
void libxsmm_elementwise_reduce_kernel(libxsmm_meltw_unary_param *param, const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  libxsmm_blasint m = i_mateltwise_desc->m;
  libxsmm_blasint n = i_mateltwise_desc->n;
  libxsmm_blasint ld_in = i_mateltwise_desc->ldi;
  libxsmm_blasint ld_out = i_mateltwise_desc->ldo;
  libxsmm_datatype dtype_in = (libxsmm_datatype)libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0);
  libxsmm_datatype dtype_out = (libxsmm_datatype)libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT);
  unsigned int reduce_rows = ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_REDUCE_ROWS) > 0) ? 1 : 0;
  int result_size = (reduce_rows == 1) ? n : ld_out;
  void *in = (void*)param->in.primary;
  void *result_reduce_elts = (void*)param->out.primary;
  void *result_reduce_elts_sq = (char*)result_reduce_elts + result_size * LIBXSMM_TYPESIZE(dtype_out);
  void *cols_ind_array = (void*)param->in.secondary;
  void *ref_argop_off = (void*)param->out.secondary;
  libxsmm_blasint i = 0, j = 0, jj = 0, n_cols = 0;
  unsigned int *col_idx_32bit = (unsigned int*) cols_ind_array;
  unsigned long long *col_idx_64bit = (unsigned long long*) cols_ind_array;
  unsigned int *argop_idx_32bit = (unsigned int*) ref_argop_off;
  unsigned long long *argop_idx_64bit = (unsigned long long*) ref_argop_off;
  unsigned int reduce_on_output = ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_REDUCE_INIT_ACC) > 0) ? 1 : 0 ;
  unsigned int reduce_op = 0;
  unsigned int record_idx = ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_REDUCE_RECORD_ARGOP) > 0) ? 1 : 0 ;
  unsigned long long n_cols_idx = 0;
  unsigned int index_tsize = ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_IDX_SIZE_4BYTES) > 0) ? 4 : 8;
  unsigned int reduce_elts = 0, reduce_elts_sq = 0;
  /* Configuration of redice kernel */
  if (libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_REDUCE_X_X2_OP_ADD) {
    reduce_op = 0;
    reduce_elts = 1;
    reduce_elts_sq = 1;
  }
  if (libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_REDUCE_X_OP_ADD) {
    reduce_op = 0;
    reduce_elts = 1;
    reduce_elts_sq = 0;
  }
  if (libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_REDUCE_X2_OP_ADD) {
    reduce_op = 0;
    reduce_elts = 0;
    reduce_elts_sq = 1;
  }
  if (libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_REDUCE_X_OP_MAX) {
    reduce_op = 1;
    reduce_elts = 1;
    reduce_elts_sq = 0;
  }
  if (libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_REDUCE_X_OP_ABSMAX) {
    reduce_op = 3;
    reduce_elts = 1;
    reduce_elts_sq = 0;
  }
  if (libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_REDUCE_X_OP_MIN) {
    reduce_op = 2;
    reduce_elts = 1;
    reduce_elts_sq = 0;
  }
  if (libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_REDUCE_COLS_IDX_OP_ADD) {
    reduce_op = 0;
    reduce_elts = 1;
    reduce_elts_sq = 0;
    n_cols_idx = *((unsigned long long*)(param->in.tertiary));
  }
  if (libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_REDUCE_COLS_IDX_OP_MAX) {
    reduce_op = 1;
    reduce_elts = 1;
    reduce_elts_sq = 0;
    n_cols_idx = *((unsigned long long*)(param->in.tertiary));
  }
  if (libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_REDUCE_COLS_IDX_OP_MIN) {
    reduce_op = 2;
    reduce_elts = 1;
    reduce_elts_sq = 0;
    n_cols_idx = *((unsigned long long*)(param->in.tertiary));
  }
  if (reduce_elts == 0 && reduce_elts_sq == 1) {
    result_reduce_elts_sq = (void*)param->out.primary;
  }

  if (dtype_in == LIBXSMM_DATATYPE_F64 && dtype_out == LIBXSMM_DATATYPE_F64) {
    double *in_f64 = (double*)in;
    double *out_elts_f64 = (double*)result_reduce_elts;
    double *out_elts_sq_f64 = (double*)result_reduce_elts_sq;
    double *tmp_result_elts = NULL, *tmp_result_elts_squared = NULL;
    tmp_result_elts = (double*) malloc( sizeof(double)*result_size );
    tmp_result_elts_squared = (double*) malloc( sizeof(double)*result_size );
    for (i = 0; i < result_size; i++) {
      if (reduce_elts) tmp_result_elts[i] = 0.0;
      if (reduce_elts_sq) out_elts_sq_f64[i] = 0.0;
    }
    if (reduce_op == 0) {
      /* Calculate reference results... */
      if (reduce_rows == 1) {
        for (j = 0; j < n; j++) {
          if (reduce_elts) tmp_result_elts[j] = 0.0;
          if (reduce_elts_sq) tmp_result_elts_squared[j] = 0.0;
          for (i = 0; i < m; i++) {
            double in_val = in_f64[i + j * ld_in];
            if (reduce_elts) tmp_result_elts[j] += in_val;
            if (reduce_elts_sq) tmp_result_elts_squared[j] += in_val * in_val;
          }
        }
        if (reduce_on_output > 0) {
          for (j = 0; j < n; j++) {
            if (reduce_elts) {
              double out_val = out_elts_f64[j];
              tmp_result_elts[j] += out_val;
            }
            if (reduce_elts_sq) {
              double out_val = out_elts_sq_f64[j];
              tmp_result_elts_squared[j] += out_val;
            }
          }
        }
      } else {
        if (n_cols_idx == 0) {
          /* In this case we reduce columns */
          for (i = 0; i < m; i++) {
            if (reduce_elts) tmp_result_elts[i] = 0.0;
            if (reduce_elts_sq) tmp_result_elts_squared[i] = 0.0;
            for (j = 0; j < n; j++) {
              double in_val = in_f64[i + j * ld_in];
              if (reduce_elts) tmp_result_elts[i] += in_val;
              if (reduce_elts_sq) tmp_result_elts_squared[i] += in_val * in_val;
            }
          }
          if (reduce_on_output > 0) {
            for (i = 0; i < m; i++) {
              if (reduce_elts) {
                double out_val = out_elts_f64[i];
                tmp_result_elts[i] += out_val;
              }
              if (reduce_elts_sq) {
                double out_val = out_elts_sq_f64[i];
                tmp_result_elts_squared[i] += out_val;
              }
            }
          }
        } else {
          for (i = 0; i < m; i++) {
            tmp_result_elts[i] = 0.0;
            for (jj = 0; jj < (libxsmm_blasint)n_cols_idx; jj++) {
              double in_val;
              j = (libxsmm_blasint) ((index_tsize == 4) ? col_idx_32bit[jj] : col_idx_64bit[jj]);
              in_val  = in_f64[i + j * ld_in];
              tmp_result_elts[i] += in_val;
            }
          }
        }
      }
    } else {
      if (reduce_rows == 1) {
        for (j = 0; j < n; j++) {
          tmp_result_elts[j] = in_f64[j * ld_in];
          for (i = 0; i < m; i++) {
            double in_val = in_f64[i + j * ld_in];;
            tmp_result_elts[j] = (reduce_op == 1) ? LIBXSMM_MAX( tmp_result_elts[j], in_val )
                                                  : (reduce_op == 3) ?  LIBXSMM_MAX( LIBXSMM_ABS(tmp_result_elts[j]), LIBXSMM_ABS(in_val) )
                                                                     :  LIBXSMM_MIN( tmp_result_elts[j], in_val );
          }
        }
      } else {
        if (n_cols_idx == 0) {
          n_cols = n;
        } else {
          n_cols = n_cols_idx;
        }
        if (reduce_op == 1 || reduce_op == 3) {
          for (i = 0; i < m; i++) {
            tmp_result_elts[i] = (reduce_op == 1) ? -FLT_MAX : 0;
            for (jj = 0; jj < n_cols; jj++) {
              double in_val;
              if (n_cols_idx == 0) {
                j = jj;
              } else {
                j = (libxsmm_blasint) ((index_tsize == 4) ? col_idx_32bit[jj] : col_idx_64bit[jj]);
              }
              in_val = in_f64[i + j * ld_in];
              if (reduce_op == 3) in_val = LIBXSMM_ABS(in_val);
              if (record_idx > 0) {
                if (in_val >= tmp_result_elts[i] ) {
                  tmp_result_elts[i] = in_val;
                  if (index_tsize == 4) {
                    argop_idx_32bit[i] = (unsigned int)j;
                  } else {
                    argop_idx_64bit[i] = (unsigned long long)j;
                  }
                }
              } else {
                tmp_result_elts[i] = LIBXSMM_MAX( in_val, tmp_result_elts[i]);
              }
            }
          }
        } else if (reduce_op == 2) {
          for (i = 0; i < m; i++) {
            tmp_result_elts[i] = FLT_MAX;
            for (jj = 0; jj < n_cols; jj++) {
              double in_val;
              if (n_cols_idx == 0) {
                j = jj;
              } else {
                j = (libxsmm_blasint) ((index_tsize == 4) ? col_idx_32bit[jj] : col_idx_64bit[jj]);
              }
              in_val = in_f64[i + j * ld_in];
              if (record_idx > 0) {
                if (in_val <= tmp_result_elts[i] ) {
                  tmp_result_elts[i] = in_val;
                  if (index_tsize == 4) {
                    argop_idx_32bit[i] = (unsigned int)j;
                  } else {
                    argop_idx_64bit[i] = (unsigned long long)j;
                  }
                }
              } else {
                tmp_result_elts[i] = LIBXSMM_MIN( in_val, tmp_result_elts[i]);
              }
            }
          }
        } else {
          printf("Should not happen\n");
        }
      }
    }

    /* Now store the tmp result to output  */
    for (i = 0; i < result_size; i++) {
      if (reduce_elts) out_elts_f64[i] = tmp_result_elts[i];
      if (reduce_elts_sq) out_elts_sq_f64[i] = out_elts_sq_f64[i];
    }
    free (tmp_result_elts);
    free (tmp_result_elts_squared);
  } else {
    float *tmp_result_elts = NULL, *tmp_result_elts_squared = NULL;
    tmp_result_elts = (float*) malloc( sizeof(float)*result_size );
    tmp_result_elts_squared = (float*) malloc( sizeof(float)*result_size );
    if (reduce_op == 0) {
      /* Calculate reference results... */
      if (reduce_rows == 1) {
        for (j = 0; j < n; j++) {
          if (reduce_elts) tmp_result_elts[j] = 0.0;
          if (reduce_elts_sq) tmp_result_elts_squared[j] = 0.0;
          for (i = 0; i < m; i++) {
            float in_val = libxsmm_elementwise_get_float_value(in, i, j, ld_in, dtype_in, i_mateltwise_desc, 3);
            if (reduce_elts) tmp_result_elts[j] += in_val;
            if (reduce_elts_sq) tmp_result_elts_squared[j] += in_val * in_val;
          }
        }
        if (reduce_on_output > 0) {
          for (j = 0; j < n; j++) {
            if (reduce_elts) {
              float out_val = libxsmm_elementwise_get_float_value(result_reduce_elts, j, 0, ld_out, dtype_out, i_mateltwise_desc, 3);
              tmp_result_elts[j] += out_val;
            }
            if (reduce_elts_sq) {
              float out_val = libxsmm_elementwise_get_float_value(result_reduce_elts_sq, j, 0, ld_out, dtype_out, i_mateltwise_desc, 3);
              tmp_result_elts_squared[j] += out_val;
            }
          }
        }
      } else {
        if (n_cols_idx == 0) {
          /* In this case we reduce columns */
          for (i = 0; i < m; i++) {
            if (reduce_elts) tmp_result_elts[i] = 0.0;
            if (reduce_elts_sq) tmp_result_elts_squared[i] = 0.0;
            for (j = 0; j < n; j++) {
              float in_val = libxsmm_elementwise_get_float_value(in, i, j, ld_in, dtype_in, i_mateltwise_desc, 3);
              if (reduce_elts) tmp_result_elts[i] += in_val;
              if (reduce_elts_sq) tmp_result_elts_squared[i] += in_val * in_val;
            }
          }
          if (reduce_on_output > 0) {
            for (i = 0; i < m; i++) {
              if (reduce_elts) {
                float out_val = libxsmm_elementwise_get_float_value(result_reduce_elts, i, 0, ld_out, dtype_out, i_mateltwise_desc, 3);
                tmp_result_elts[i] += out_val;
              }
              if (reduce_elts_sq) {
                float out_val = libxsmm_elementwise_get_float_value(result_reduce_elts_sq, i, 0, ld_out, dtype_out, i_mateltwise_desc, 3);
                tmp_result_elts_squared[i] += out_val;
              }
            }
          }
        } else {
          for (i = 0; i < m; i++) {
            tmp_result_elts[i] = 0.0;
            for (jj = 0; jj < (libxsmm_blasint)n_cols_idx; jj++) {
              float in_val;
              j = (libxsmm_blasint) ((index_tsize == 4) ? col_idx_32bit[jj] : col_idx_64bit[jj]);
              in_val  = libxsmm_elementwise_get_float_value(in, i, j, ld_in, dtype_in, i_mateltwise_desc, 3);
              tmp_result_elts[i] += in_val;
            }
          }
        }
      }
    } else {
      if (reduce_rows == 1) {
        for (j = 0; j < n; j++) {
          tmp_result_elts[j] = libxsmm_elementwise_get_float_value(in, 0, j, ld_in, dtype_in, i_mateltwise_desc, 3);
          for (i = 0; i < m; i++) {
            float in_val  = libxsmm_elementwise_get_float_value(in, i, j, ld_in, dtype_in, i_mateltwise_desc, 3);
            tmp_result_elts[j] = (reduce_op == 1) ? LIBXSMM_MAX( tmp_result_elts[j], in_val )
                                                  : (reduce_op == 3) ?  LIBXSMM_MAX( LIBXSMM_ABS(tmp_result_elts[j]), LIBXSMM_ABS(in_val) )
                                                                     :  LIBXSMM_MIN( tmp_result_elts[j], in_val );
          }
        }
      } else {
        if (n_cols_idx == 0) {
          n_cols = n;
        } else {
          n_cols = n_cols_idx;
        }
        if (reduce_op == 1 || reduce_op == 3) {
          for (i = 0; i < m; i++) {
            tmp_result_elts[i] = (reduce_op == 1) ? -FLT_MAX : 0;
            for (jj = 0; jj < n_cols; jj++) {
              float in_val;
              if (n_cols_idx == 0) {
                j = jj;
              } else {
                j = (libxsmm_blasint) ((index_tsize == 4) ? col_idx_32bit[jj] : col_idx_64bit[jj]);
              }
              in_val = libxsmm_elementwise_get_float_value(in, i, j, ld_in, dtype_in, i_mateltwise_desc, 3);
              if (reduce_op == 3) in_val = LIBXSMM_ABS(in_val);
              if (record_idx > 0) {
                if (in_val >= tmp_result_elts[i] ) {
                  tmp_result_elts[i] = in_val;
                  if (index_tsize == 4) {
                    argop_idx_32bit[i] = (unsigned int)j;
                  } else {
                    argop_idx_64bit[i] = (unsigned long long)j;
                  }
                }
              } else {
                tmp_result_elts[i] = LIBXSMM_MAX( in_val, tmp_result_elts[i]);
              }
            }
          }
        }
        if (reduce_op == 2) {
          for (i = 0; i < m; i++) {
            tmp_result_elts[i] = FLT_MAX;
            for (jj = 0; jj < n_cols; jj++) {
              float in_val;
              if (n_cols_idx == 0) {
                j = jj;
              } else {
                j = (libxsmm_blasint) ((index_tsize == 4) ? col_idx_32bit[jj] : col_idx_64bit[jj]);
              }
              in_val = libxsmm_elementwise_get_float_value(in, i, j, ld_in, dtype_in, i_mateltwise_desc, 3);
              if (record_idx > 0) {
                if (in_val <= tmp_result_elts[i] ) {
                  tmp_result_elts[i] = in_val;
                  if (index_tsize == 4) {
                    argop_idx_32bit[i] = (unsigned int)j;
                  } else {
                    argop_idx_64bit[i] = (unsigned long long)j;
                  }
                }
              } else {
                tmp_result_elts[i] = LIBXSMM_MIN( in_val, tmp_result_elts[i]);
              }
            }
          }
        }
      }
    }

    /* Now store the tmp result to output  */
    for (i = 0; i < result_size; i++) {
      if (reduce_elts) libxsmm_elementwise_store_value(result_reduce_elts, (void*)&tmp_result_elts[i], i, 0, ld_out, 0, dtype_out, NULL, 0);
      if (reduce_elts_sq) libxsmm_elementwise_store_value(result_reduce_elts_sq, (void*)&tmp_result_elts_squared[i], i, 0, ld_out, 0, dtype_out, NULL, 0);
    }
    free (tmp_result_elts);
    free (tmp_result_elts_squared);
  }
  return;
}

LIBXSMM_API_INTERN
void libxsmm_elementwise_gather_scatter_kernel(libxsmm_meltw_unary_param *param, const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  libxsmm_blasint m = i_mateltwise_desc->m;
  libxsmm_blasint n = i_mateltwise_desc->n;
  libxsmm_blasint inp_ld = i_mateltwise_desc->ldi;
  libxsmm_blasint out_ld = i_mateltwise_desc->ldo;
  libxsmm_datatype dtype_in =  (libxsmm_datatype)libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0);
  libxsmm_blasint i, j, ind, ind2;
  unsigned int use_32bit_dtype = (4 == libxsmm_elementwise_bitmove_typesize(dtype_in)) ? 1 : 0;
  unsigned int use_16bit_dtype = (2 == libxsmm_elementwise_bitmove_typesize(dtype_in)) ? 1 : 0;
  unsigned int use_8bit_dtype = (1 == libxsmm_elementwise_bitmove_typesize(dtype_in)) ? 1 : 0;
  unsigned int use_64bit_index = ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_IDX_SIZE_8BYTES) > 0) ? 1 : 0;
  unsigned long long *ind_array_64bit = (unsigned long long*) ((libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_GATHER) ? param->in.secondary : param->out.secondary);
  unsigned int *ind_array_32bit = (unsigned int*) ((libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_GATHER) ? param->in.secondary : param->out.secondary);
  float *sinp = (float*) param->in.primary;
  float *sout = (float*) param->out.primary;
  unsigned short *binp = (unsigned short*) param->in.primary;
  unsigned short *bout = (unsigned short*) param->out.primary;
  unsigned char *cinp = (unsigned char*) param->in.primary;
  unsigned char *cout = (unsigned char*) param->out.primary;
  libxsmm_blasint inp_m = 0, inp_n = 0, out_m = 0, out_n = 0;

  if (libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_GATHER) {
    if ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_GS_COLS) > 0) {
      out_m = m;
      out_n = n;
    } else if ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_GS_ROWS) > 0) {
      out_m = m;
      out_n = n;
    } else {
      out_m = m;
      out_n = n;
    }
  } else {
    if ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_GS_COLS) > 0) {
      inp_n = n;
      out_m = m;
    } else if ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_GS_ROWS) > 0) {
      inp_m = m;
      inp_n = n;
    } else  {
      inp_m = m;
      inp_n = n;
    }
  }

  if (use_32bit_dtype == 1) {
    if (use_64bit_index == 1) {
      if (libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_GATHER) {
        if ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_GS_COLS) > 0) {
          for (ind = 0; ind < out_n; ind++) {
            j = (libxsmm_blasint)ind_array_64bit[ind];
            for (i = 0; i < out_m; i++) {
              sout[i + ind * out_ld] = sinp[i + j * inp_ld];
            }
          }
        } else if ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_GS_ROWS) > 0) {
          for (ind = 0; ind < out_m; ind++) {
            i = (libxsmm_blasint)ind_array_64bit[ind];
            for (j = 0; j < out_n; j++) {
              sout[ind + j * out_ld] = sinp[i + j * inp_ld];
            }
          }
        } else {
          for (ind2 = 0; ind2 < out_n; ind2++) {
            for (ind = 0; ind < out_m; ind++) {
              i = (libxsmm_blasint)ind_array_64bit[ind + ind2 * out_m];
              sout[ind + ind2 * out_ld] = sinp[i];
            }
          }
        }
      } else {
        if ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_GS_COLS) > 0) {
          for (ind = 0; ind < inp_n; ind++) {
            j = (libxsmm_blasint)ind_array_64bit[ind];
            for (i = 0; i < out_m; i++) {
              sout[i + j * out_ld] = sinp[i + ind * inp_ld];
            }
          }
        } else if ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_GS_ROWS) > 0) {
          for (ind = 0; ind < inp_m; ind++) {
            i = (libxsmm_blasint)ind_array_64bit[ind];
            for (j = 0; j < inp_n; j++) {
              sout[i + j * out_ld] = sinp[ind + j * inp_ld];
            }
          }
        } else  {
          for (ind2 = 0; ind2 < inp_n; ind2++) {
            for (ind = 0; ind < inp_m; ind++) {
              i = (libxsmm_blasint)ind_array_64bit[ind + ind2 * inp_m];
              sout[i] = sinp[ind + ind2 * inp_ld ];
            }
          }
        }
      }
    } else {
      if (libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_GATHER) {
        if ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_GS_COLS) > 0) {
          for (ind = 0; ind < out_n; ind++) {
            j = ind_array_32bit[ind];
            for (i = 0; i < out_m; i++) {
              sout[i + ind * out_ld] = sinp[i + j * inp_ld];
            }
          }
        } else if ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_GS_ROWS) > 0) {
          for (ind = 0; ind < out_m; ind++) {
            i = ind_array_32bit[ind];
            for (j = 0; j < out_n; j++) {
              sout[ind + j * out_ld] = sinp[i + j * inp_ld];
            }
          }
        } else  {
          for (ind2 = 0; ind2 < out_n; ind2++) {
            for (ind = 0; ind < out_m; ind++) {
              i = ind_array_32bit[ind + ind2 * out_m];
              sout[ind + ind2 * out_ld] = sinp[i];
            }
          }
        }
      } else {
        if ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_GS_COLS) > 0) {
          for (ind = 0; ind < inp_n; ind++) {
            j = ind_array_32bit[ind];
            for (i = 0; i < out_m; i++) {
              sout[i + j * out_ld] = sinp[i + ind * inp_ld];
            }
          }
        } else if ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_GS_ROWS) > 0) {
          for (ind = 0; ind < inp_m; ind++) {
            i = ind_array_32bit[ind];
            for (j = 0; j < inp_n; j++) {
              sout[i + j * out_ld] = sinp[ind + j * inp_ld];
            }
          }
        } else  {
          for (ind2 = 0; ind2 < inp_n; ind2++) {
            for (ind = 0; ind < inp_m; ind++) {
              i = ind_array_32bit[ind + ind2 * inp_m];
              sout[i] = sinp[ind + ind2 * inp_ld ];
            }
          }
        }
      }
    }
  } else if (use_16bit_dtype == 1) {
    if (use_64bit_index == 1) {
      if (libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_GATHER) {
        if ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_GS_COLS) > 0) {
          for (ind = 0; ind < out_n; ind++) {
            j = (libxsmm_blasint)ind_array_64bit[ind];
            for (i = 0; i < out_m; i++) {
              bout[i + ind * out_ld] = binp[i + j * inp_ld];
            }
          }
        } else if ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_GS_ROWS) > 0) {
          for (ind = 0; ind < out_m; ind++) {
            i = (libxsmm_blasint)ind_array_64bit[ind];
            for (j = 0; j < out_n; j++) {
              bout[ind + j * out_ld] = binp[i + j * inp_ld];
            }
          }
        } else {
          for (ind2 = 0; ind2 < out_n; ind2++) {
            for (ind = 0; ind < out_m; ind++) {
              i = (libxsmm_blasint)ind_array_64bit[ind + ind2 * out_m];
              bout[ind + ind2 * out_ld] = binp[i];
            }
          }
        }
      } else {
        if ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_GS_COLS) > 0) {
          for (ind = 0; ind < inp_n; ind++) {
            j = (libxsmm_blasint)ind_array_64bit[ind];
            for (i = 0; i < out_m; i++) {
              bout[i + j * out_ld] = binp[i + ind * inp_ld];
            }
          }
        } else if ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_GS_ROWS) > 0) {
          for (ind = 0; ind < inp_m; ind++) {
            i = (libxsmm_blasint)ind_array_64bit[ind];
            for (j = 0; j < inp_n; j++) {
              bout[i + j * out_ld] = binp[ind + j * inp_ld];
            }
          }
        } else  {
          for (ind2 = 0; ind2 < inp_n; ind2++) {
            for (ind = 0; ind < inp_m; ind++) {
              i = (libxsmm_blasint)ind_array_64bit[ind + ind2 * inp_m];
              bout[i] = binp[ind + ind2 * inp_ld ];
            }
          }
        }
      }
    } else {
      if (libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_GATHER) {
        if ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_GS_COLS) > 0) {
          for (ind = 0; ind < out_n; ind++) {
            j = ind_array_32bit[ind];
            for (i = 0; i < out_m; i++) {
              bout[i + ind * out_ld] = binp[i + j * inp_ld];
            }
          }
        } else if ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_GS_ROWS) > 0) {
          for (ind = 0; ind < out_m; ind++) {
            i = ind_array_32bit[ind];
            for (j = 0; j < out_n; j++) {
              bout[ind + j * out_ld] = binp[i + j * inp_ld];
            }
          }
        } else  {
          for (ind2 = 0; ind2 < out_n; ind2++) {
            for (ind = 0; ind < out_m; ind++) {
              i = ind_array_32bit[ind + ind2 * out_m];
              bout[ind + ind2 * out_ld] = binp[i];
            }
          }
        }
      } else {
        if ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_GS_COLS) > 0) {
          for (ind = 0; ind < inp_n; ind++) {
            j = ind_array_32bit[ind];
            for (i = 0; i < out_m; i++) {
              bout[i + j * out_ld] = binp[i + ind * inp_ld];
            }
          }
        } else if ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_GS_ROWS) > 0) {
          for (ind = 0; ind < inp_m; ind++) {
            i = ind_array_32bit[ind];
            for (j = 0; j < inp_n; j++) {
              bout[i + j * out_ld] = binp[ind + j * inp_ld];
            }
          }
        } else  {
          for (ind2 = 0; ind2 < inp_n; ind2++) {
            for (ind = 0; ind < inp_m; ind++) {
              i = ind_array_32bit[ind + ind2 * inp_m];
              bout[i] = binp[ind + ind2 * inp_ld ];
            }
          }
        }
      }
    }
  } else if (use_8bit_dtype == 1) {
    if (use_64bit_index == 1) {
      if (libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_GATHER) {
        if ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_GS_COLS) > 0) {
          for (ind = 0; ind < out_n; ind++) {
            j = (libxsmm_blasint)ind_array_64bit[ind];
            for (i = 0; i < out_m; i++) {
              cout[i + ind * out_ld] = cinp[i + j * inp_ld];
            }
          }
        } else if ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_GS_ROWS) > 0) {
          for (ind = 0; ind < out_m; ind++) {
            i = (libxsmm_blasint)ind_array_64bit[ind];
            for (j = 0; j < out_n; j++) {
              cout[ind + j * out_ld] = cinp[i + j * inp_ld];
            }
          }
        } else {
          for (ind2 = 0; ind2 < out_n; ind2++) {
            for (ind = 0; ind < out_m; ind++) {
              i = (libxsmm_blasint)ind_array_64bit[ind + ind2 * out_m];
              cout[ind + ind2 * out_ld] = cinp[i];
            }
          }
        }
      } else {
        if ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_GS_COLS) > 0) {
          for (ind = 0; ind < inp_n; ind++) {
            j = (libxsmm_blasint)ind_array_64bit[ind];
            for (i = 0; i < out_m; i++) {
              cout[i + j * out_ld] = cinp[i + ind * inp_ld];
            }
          }
        } else if ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_GS_ROWS) > 0) {
          for (ind = 0; ind < inp_m; ind++) {
            i = (libxsmm_blasint)ind_array_64bit[ind];
            for (j = 0; j < inp_n; j++) {
              cout[i + j * out_ld] = cinp[ind + j * inp_ld];
            }
          }
        } else  {
          for (ind2 = 0; ind2 < inp_n; ind2++) {
            for (ind = 0; ind < inp_m; ind++) {
              i = (libxsmm_blasint)ind_array_64bit[ind + ind2 * inp_m];
              cout[i] = cinp[ind + ind2 * inp_ld ];
            }
          }
        }
      }
    } else {
      if (libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_GATHER) {
        if ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_GS_COLS) > 0) {
          for (ind = 0; ind < out_n; ind++) {
            j = ind_array_32bit[ind];
            for (i = 0; i < out_m; i++) {
              cout[i + ind * out_ld] = cinp[i + j * inp_ld];
            }
          }
        } else if ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_GS_ROWS) > 0) {
          for (ind = 0; ind < out_m; ind++) {
            i = ind_array_32bit[ind];
            for (j = 0; j < out_n; j++) {
              cout[ind + j * out_ld] = cinp[i + j * inp_ld];
            }
          }
        } else  {
          for (ind2 = 0; ind2 < out_n; ind2++) {
            for (ind = 0; ind < out_m; ind++) {
              i = ind_array_32bit[ind + ind2 * out_m];
              cout[ind + ind2 * out_ld] = cinp[i];
            }
          }
        }
      } else {
        if ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_GS_COLS) > 0) {
          for (ind = 0; ind < inp_n; ind++) {
            j = ind_array_32bit[ind];
            for (i = 0; i < out_m; i++) {
              cout[i + j * out_ld] = cinp[i + ind * inp_ld];
            }
          }
        } else if ((i_mateltwise_desc->flags & LIBXSMM_MELTW_FLAG_UNARY_GS_ROWS) > 0) {
          for (ind = 0; ind < inp_m; ind++) {
            i = ind_array_32bit[ind];
            for (j = 0; j < inp_n; j++) {
              cout[i + j * out_ld] = cinp[ind + j * inp_ld];
            }
          }
        } else  {
          for (ind2 = 0; ind2 < inp_n; ind2++) {
            for (ind = 0; ind < inp_m; ind++) {
              i = ind_array_32bit[ind + ind2 * inp_m];
              cout[i] = cinp[ind + ind2 * inp_ld ];
            }
          }
        }
      }
    }
  }
  return;
}

/* ========================================================================== */
/* Golden-reference helpers for the MX/NV low-precision quantization TPPs.    */
/* ========================================================================== */

typedef union { float f; unsigned int u; } libxsmm_ref_f32u;

/* Quantize |x| to a 3-bit unsigned E2M1 code (0x0..0x7) using RNE. */
LIBXSMM_API_INTERN
unsigned char libxsmm_ref_encode_e2m1_abs(float absval);
LIBXSMM_API_INTERN
unsigned char libxsmm_ref_encode_e2m1_abs(float absval) {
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

/* Convert float to E4M3 (HF8) byte using RNE (bias 7, no Inf, 0xF/0 == 448). */
LIBXSMM_API_INTERN
unsigned char libxsmm_ref_float_to_hf8(float val);
LIBXSMM_API_INTERN
unsigned char libxsmm_ref_float_to_hf8(float val) {
  libxsmm_ref_f32u u;
  unsigned int sign, f_exp, f_mant;
  int unbiased;
  unsigned int e4m3_exp, e4m3_mant;

  u.f = val;
  sign = (u.u >> 31) & 1u;
  f_exp  = (u.u >> 23) & 0xFFu;
  f_mant = u.u & 0x7FFFFFu;

  /* NaN */
  if (f_exp == 0xFF && f_mant != 0) {
    return (unsigned char)((sign << 7) | 0x7F);  /* E4M3 NaN */
  }
  /* Inf or too large -> clamp to max normal (448) */
  if (f_exp == 0xFF || LIBXSMM_FABSF(val) > 448.0f) {
    return (unsigned char)((sign << 7) | 0x78);  /* exp=0xF, mant=0 => 448 */
  }
  /* Zero */
  if (f_exp == 0 && f_mant == 0) {
    return (unsigned char)(sign << 7);
  }
  /* FP32 subnormal - very tiny, flush to zero for E4M3 */
  if (f_exp == 0) {
    return (unsigned char)(sign << 7);
  }
  unbiased = (int)f_exp - 127;

  /* E4M3 range: exp 0x1..0xE => unbiased -6..+7, exp 0xF mant=0 => +8 (special max) */
  if (unbiased > 8) {
    return (unsigned char)((sign << 7) | 0x78); /* clamp to 448 */
  }
  if (unbiased < -9) {
    return (unsigned char)(sign << 7); /* too small, flush to zero */
  }

  /* Normal E4M3 encoding with RNE */
  if (unbiased >= -6) {
    unsigned int round_bit = (f_mant >> 19) & 1u;
    unsigned int sticky = (f_mant & 0x7FFFFu) ? 1u : 0u;
    unsigned int trunc_mant = f_mant >> 20;
    e4m3_exp = (unsigned int)(unbiased + 7);
    if (round_bit && (sticky || (trunc_mant & 1u))) {
      trunc_mant++;
    }
    if (trunc_mant >= 8) {
      trunc_mant = 0;
      e4m3_exp++;
    }
    e4m3_mant = trunc_mant;
    /* Check for overflow into special max */
    if (e4m3_exp >= 0xF) {
      return (unsigned char)((sign << 7) | 0x78); /* clamp to 448 */
    }
    return (unsigned char)((sign << 7) | (e4m3_exp << 3) | e4m3_mant);
  } else {
    /* Subnormal E4M3: unbiased < -6, so e4m3_exp = 0, value = 2^(-6) * mant/8 */
    int shift = -6 - unbiased; /* how many extra right-shifts */
    unsigned int full_mant = (1u << 3) | ((f_mant >> 20) & 0x7u); /* 1.mmm in 4 bits */
    unsigned int round_bit, sticky, trunc_mant;
    if (shift >= 4) {
      return (unsigned char)(sign << 7); /* too small */
    }
    /* Shift right by 'shift' with RNE */
    trunc_mant = full_mant >> shift;
    round_bit = (full_mant >> (shift - 1)) & 1u;
    sticky = (full_mant & ((1u << (shift - 1)) - 1u)) ? 1u : 0u;
    /* Also include original sticky bits from fp32 mantissa */
    if (f_mant & 0xFFFFFu) sticky = 1u;
    if (round_bit && (sticky || (trunc_mant & 1u))) {
      trunc_mant++;
    }
    if (trunc_mant >= 8) {
      /* Promoted to normal */
      return (unsigned char)((sign << 7) | (1u << 3) | 0u);
    }
    return (unsigned char)((sign << 7) | (trunc_mant & 0x7u));
  }
}

/* Convert a block of 32 FP32 values to MXFP4 (E2M1, blocksize=32, E8M0 scale). */
LIBXSMM_API_INTERN
void libxsmm_ref_fp32_to_mxfp4_block(const float *in, unsigned char *out_data, unsigned char *out_scale);
LIBXSMM_API_INTERN
void libxsmm_ref_fp32_to_mxfp4_block(const float *in, unsigned char *out_data, unsigned char *out_scale) {
  libxsmm_ref_f32u mx;
  float amax = 0.0f;
  int   shared_exp, scale_mant, i;
  float scale;
  unsigned int is_inf_or_nan = 0;
  unsigned char lo, hi;

  /* 1. Max absolute value (propagates NaN like the MX reference) */
  for (i = 0; i < 32; i++) {
    float a = LIBXSMM_FABSF(in[i]);
    if (a > amax || a != a) amax = a;
  }

  /* 2. Shared biased exponent, offset by elem_emax = 2 */
  mx.f = amax;
  shared_exp = (int)((mx.u >> 23) & 0xFFu);
  is_inf_or_nan = (shared_exp == 0xFF);
  shared_exp -= 2;
  if (is_inf_or_nan) shared_exp = 0xFF;
  if (shared_exp < 0) shared_exp = 0;

  *out_scale = (unsigned char)shared_exp;

  /* 3. Construct the shared scale as a float from the E8M0 exponent */
  scale_mant = (shared_exp == 0 || is_inf_or_nan > 0) ? (1 << 22) : 0;
  mx.u = ((unsigned int)shared_exp << 23) | (unsigned int)scale_mant;
  scale = mx.f;

  /* Implementation dependent when shared exp is Inf/NaN: all entries Max Normal FP4 */
  if (is_inf_or_nan) {
    for (i = 0; i < 16; i++) out_data[i] = 0x77;
    return;
  }

  /* 4. Scale each element, encode E2M1 */
  for (i = 0; i < 16; i++) {
    float v0 = in[2*i]     / scale;
    float v1 = in[2*i + 1] / scale;
    libxsmm_ref_f32u u0, u1;
    unsigned char s0, s1;
    u0.f = in[2*i];     s0 = (u0.u >> 31) ? 0x8u : 0u;
    u1.f = in[2*i + 1]; s1 = (u1.u >> 31) ? 0x8u : 0u;
    lo = (unsigned char)(s0 | libxsmm_ref_encode_e2m1_abs(LIBXSMM_FABSF(v0)));
    hi = (unsigned char)(s1 | libxsmm_ref_encode_e2m1_abs(LIBXSMM_FABSF(v1)));
    out_data[i] = (unsigned char)((hi << 4) | lo);
  }
}

/* Convert a block of 16 FP32 values to NVFP4 (E2M1, blocksize=16, E4M3 scale). */
LIBXSMM_API_INTERN
void libxsmm_ref_fp32_to_nvfp4_block(const float *in, unsigned char *out_data, unsigned char *out_scale);
LIBXSMM_API_INTERN
void libxsmm_ref_fp32_to_nvfp4_block(const float *in, unsigned char *out_data, unsigned char *out_scale) {
  float amax = 0.0f;
  int i;
  float scale_f;
  unsigned char scale_hf8;

  /* 1. Max absolute value */
  for (i = 0; i < 16; i++) {
    float a = LIBXSMM_FABSF(in[i]);
    if (a > amax || a != a) amax = a;
  }

  /* 2. Compute E4M3 scale: scale = amax / 6.0, in BF16 precision */
  if (amax == 0.0f) {
    scale_hf8 = 0;
    scale_f = 0.0f;
  } else {
    libxsmm_bfloat16_f32 rcp6;
    libxsmm_bfloat16 amax_bf16;
    float raw_scale;
    rcp6.i[0] = 0;
    rcp6.i[1] = 0x3E2A; /* 1/6 in BF16 */
    libxsmm_rne_convert_fp32_bf16(&amax, &amax_bf16, 1);
    { libxsmm_bfloat16_f32 t; t.i[0] = 0; t.i[1] = amax_bf16; amax = t.f; }
    raw_scale = amax * rcp6.f;
    {
      libxsmm_bfloat16 raw_scale_bf16;
      libxsmm_rne_convert_fp32_bf16(&raw_scale, &raw_scale_bf16, 1);
      { libxsmm_bfloat16_f32 t; t.i[0] = 0; t.i[1] = raw_scale_bf16; raw_scale = t.f; }
    }
    scale_hf8 = libxsmm_ref_float_to_hf8(raw_scale);
    scale_f = libxsmm_convert_hf8_to_f32((libxsmm_hfloat8)scale_hf8);
  }

  *out_scale = scale_hf8;

  /* 3. If scale is zero, all outputs are zero */
  if (scale_f == 0.0f) {
    for (i = 0; i < 8; i++) out_data[i] = 0;
    return;
  }

  /* 4. Compute BF16 reciprocal of scale, multiply each element, encode E2M1 */
  {
    libxsmm_bfloat16 scale_bf16;
    float scale_bf16_f, rcp_f;
    libxsmm_bfloat16 rcp_bf16;

    libxsmm_rne_convert_fp32_bf16(&scale_f, &scale_bf16, 1);
    { libxsmm_bfloat16_f32 t; t.i[0] = 0; t.i[1] = scale_bf16; scale_bf16_f = t.f; }
    rcp_f = 1.0f / scale_bf16_f;
    libxsmm_rne_convert_fp32_bf16(&rcp_f, &rcp_bf16, 1);
    { libxsmm_bfloat16_f32 t; t.i[0] = 0; t.i[1] = rcp_bf16; rcp_f = t.f; }

    for (i = 0; i < 8; i++) {
      float v0 = in[2*i]     * rcp_f;
      float v1 = in[2*i + 1] * rcp_f;
      libxsmm_bfloat16 bf16_v0, bf16_v1;
      libxsmm_ref_f32u u0, u1;
      unsigned char s0, s1, lo, hi;
      libxsmm_rne_convert_fp32_bf16(&v0, &bf16_v0, 1);
      libxsmm_rne_convert_fp32_bf16(&v1, &bf16_v1, 1);
      { libxsmm_bfloat16_f32 t0, t1;
        t0.i[0] = 0; t0.i[1] = bf16_v0; v0 = t0.f;
        t1.i[0] = 0; t1.i[1] = bf16_v1; v1 = t1.f;
      }
      u0.f = in[2*i];     s0 = (u0.u >> 31) ? 0x8u : 0u;
      u1.f = in[2*i + 1]; s1 = (u1.u >> 31) ? 0x8u : 0u;
      lo = (unsigned char)(s0 | libxsmm_ref_encode_e2m1_abs(LIBXSMM_FABSF(v0)));
      hi = (unsigned char)(s1 | libxsmm_ref_encode_e2m1_abs(LIBXSMM_FABSF(v1)));
      out_data[i] = (unsigned char)((hi << 4) | lo);
    }
  }
}

/* Convert a block of 32 FP32 values to MXFP8 (E5M2 / BF8, blocksize=32). */
LIBXSMM_API_INTERN
void libxsmm_ref_fp32_to_mxfp8_block(const float *in, unsigned char *out_data, unsigned char *out_scale);
LIBXSMM_API_INTERN
void libxsmm_ref_fp32_to_mxfp8_block(const float *in, unsigned char *out_data, unsigned char *out_scale) {
  libxsmm_ref_f32u mx;
  float amax = 0.0f;
  int   shared_exp, scale_mant, i;
  float scale;
  unsigned int is_inf_or_nan = 0;

  /* 1. Max absolute value (propagates NaN like the MX reference) */
  for (i = 0; i < 32; i++) {
    float a = LIBXSMM_FABSF(in[i]);
    if (a > amax || a != a) amax = a;
  }

  /* 2. Shared biased exponent, offset by elem_emax = 15 (for E5M2) */
  mx.f = amax;
  shared_exp = (int)((mx.u >> 23) & 0xFFu);
  is_inf_or_nan = (shared_exp == 0xFF);
  shared_exp -= 15;
  if (is_inf_or_nan) shared_exp = 0xFF;
  if (shared_exp < 0) shared_exp = 0;

  *out_scale = (unsigned char)shared_exp;

  /* 3. Construct the shared scale as a float from the E8M0 exponent */
  scale_mant = (shared_exp == 0 || is_inf_or_nan > 0) ? (1 << 22) : 0;
  mx.u = ((unsigned int)shared_exp << 23) | (unsigned int)scale_mant;
  scale = mx.f;

  /* Implementation dependent when shared exp is Inf/NaN: all entries Max Normal BF8 */
  if (is_inf_or_nan) {
    for (i = 0; i < 32; i++) out_data[i] = 0x7B;
    return;
  }

  /* 4. Scale each element, convert to BF8 (E5M2) */
  for (i = 0; i < 32; i++) {
    float v = in[i] / scale;
    libxsmm_bfloat8 bf8_v;
    libxsmm_rne_convert_fp32_bf8(&v, &bf8_v, 1);
    out_data[i] = (unsigned char)bf8_v;
  }
}

LIBXSMM_API_INTERN
void libxsmm_reference_unary_elementwise(libxsmm_meltw_unary_param *param, const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  if (libxsmm_is_reduce_op(i_mateltwise_desc) > 0) {
    libxsmm_elementwise_reduce_kernel( param, i_mateltwise_desc);
  } else if (libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_GATHER || libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_SCATTER) {
    libxsmm_elementwise_gather_scatter_kernel( param, i_mateltwise_desc);
  } else if (libxsmm_is_transform_op(i_mateltwise_desc) > 0) {
    libxsmm_elementwise_transform_kernel( param, i_mateltwise_desc);
  } else {
    libxsmm_blasint i, j;
    libxsmm_blasint M = i_mateltwise_desc->m;
    libxsmm_blasint N = (libxsmm_blasint) (( libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_REPLICATE_COL_VAR) ? *((unsigned long long*)(param->op.primary)) : i_mateltwise_desc->n);
    libxsmm_blasint ldi = i_mateltwise_desc->ldi;
    libxsmm_blasint ldo = i_mateltwise_desc->ldo;
    libxsmm_datatype dtype_in = (libxsmm_datatype)libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0);
    libxsmm_datatype dtype_out = (libxsmm_datatype)libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT);
    libxsmm_datatype dtype_comp = (libxsmm_datatype)libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_COMP);
    libxsmm_bitfield flags =  i_mateltwise_desc->flags;
    void *rng_state = (void*) param->op.secondary;
    void *in = (void*)param->in.primary;
    void *out = (void*)param->out.primary;
    void *out_dump = (void*)param->out.secondary;
    unsigned int seed_idx = 0;

    if (libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_REDUCE_TO_SCALAR_OP_ADD) {
      float acc_f32 = 0.0f;
      double acc_f64 = 0.0;
      for ( j = 0; j < N; ++j ) {
        for ( i = 0; i < M; ++i ) {
          if (dtype_in == LIBXSMM_DATATYPE_F64 && dtype_out == LIBXSMM_DATATYPE_F64 && dtype_comp == LIBXSMM_DATATYPE_F64) {
            double *in_double = (double*)in;
            double in_val_double = in_double[libxsmm_elementwise_get_index(i, j, ldi, i_mateltwise_desc, 0)];
            acc_f64 += in_val_double;
          } else {
            float in_val  = libxsmm_elementwise_get_float_value(in, i, j, ldi, dtype_in, i_mateltwise_desc, 0);
            acc_f32 += in_val;
          }
        }
      }
      if (dtype_in == LIBXSMM_DATATYPE_F64 && dtype_out == LIBXSMM_DATATYPE_F64 && dtype_comp == LIBXSMM_DATATYPE_F64) {
        double *out_f64 = (double*)out;
        out_f64[0] = acc_f64;
      } else {
        libxsmm_elementwise_store_value(out, (void*)&acc_f32, 0, 0, ldo, 0, dtype_out, NULL, 0);
      }
    } else if ( libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_REDUCE_X_OP_ADD_NCNC_FORMAT ) {
      libxsmm_blasint bc = i_mateltwise_desc->m;
      libxsmm_blasint bn = i_mateltwise_desc->n;
      libxsmm_blasint C = i_mateltwise_desc->ldi;
      libxsmm_blasint ic = 0, iC = 0, iN = 0, i_n = 0;
      N = i_mateltwise_desc->ldo;
      for (iC = 0; iC < C/bc; iC++) {
        for (ic = 0; ic < bc; ic++) {
          libxsmm_blasint c = iC*bc+ic;
          float tmp = 0.0f;
          for (iN = 0; iN < N/bn; iN++) {
            for (i_n = 0; i_n < bn; i_n++) {
              libxsmm_blasint offset = iN * C * bn + iC * bn * bc + i_n * bc + ic;
              float in_val  = libxsmm_elementwise_get_float_value(in, offset, 0, offset, dtype_in, i_mateltwise_desc, 0);
              tmp += in_val;
            }
          }
          libxsmm_elementwise_store_value(out, (void*)&tmp, c, 0, ldo, 0, dtype_out, NULL, 0);
        }
      }
    } else if (  libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_RELU ||
          libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_LEAKY_RELU ||
          libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_ELU ) {
      unsigned int bitm = ( (flags & LIBXSMM_MELTW_FLAG_UNARY_BITMASK_2BYTEMULT) > 0 ) ? 1 : 0;
      libxsmm_blasint mask_ld = (bitm == 0) ? ldo : LIBXSMM_UPDIV(ldo, 16)*16;
      float alpha = (libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_RELU) ? 1.0f : *((float*)(param->op.primary)) ;
      unsigned char *relu_mask = (unsigned char*) param->out.secondary;
      for (j = 0; j < N; j++) {
        for (i = 0; i < M; i++) {
          float in_val  = libxsmm_elementwise_get_float_value(in, i, j, ldi, dtype_in, i_mateltwise_desc, 0);
          float out_val = 0.0;
          if (libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_RELU) {
            out_val = ( in_val <= 0.0f ) ? 0.0f : in_val;
          } else if (libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_LEAKY_RELU) {
            out_val = ( in_val <= 0.0f ) ? alpha*in_val : in_val;
          } else if (libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_ELU) {
            out_val = ( in_val <= 0.0f ) ? alpha*(LIBXSMM_EXPF(in_val)-1.0f) : in_val;
          } else {
            /* Should not happen  */
          }
          libxsmm_elementwise_store_value(out, (void*)&out_val, i, j, ldo, 0, dtype_out, NULL, 0);
          if (bitm > 0) {
            if ( ( in_val <= 0.0f ) ) {
              libxsmm_zero_bit((unsigned char*)relu_mask, i, j, mask_ld);
            } else {
              libxsmm_set_bit((unsigned char*)relu_mask, i, j, mask_ld);
            }
          }
        }
      }
    } else if ( libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_RELU_INV ||
                libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_LEAKY_RELU_INV ||
                libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_ELU_INV ) {
      unsigned int bitm = ( (flags & LIBXSMM_MELTW_FLAG_UNARY_BITMASK_2BYTEMULT) > 0 ) ? 1 : 0;
      libxsmm_blasint mask_ld = (bitm == 0) ? ldi : LIBXSMM_UPDIV(ldi, 16)*16;
      float alpha = (libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_RELU_INV) ? 1.0f : *((float*)(param->op.primary)) ;
      unsigned char *relu_mask = (unsigned char*) param->in.secondary;
      void *out_fwd = (void*) param->in.secondary;
      for (j = 0; j < N; j++) {
        for (i = 0; i < M; i++) {
          float in_val  = libxsmm_elementwise_get_float_value(in, i, j, ldi, dtype_in, i_mateltwise_desc, 0);
          float out_val = 0.0;
          if (libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_RELU_INV) {
            unsigned char bit_val = libxsmm_extract_bit((const char*)relu_mask, i, j, mask_ld);
            out_val = ( bit_val == 0 ) ? 0.0f : in_val;
          } else if (libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_LEAKY_RELU_INV) {
            unsigned char bit_val = libxsmm_extract_bit((const char*)relu_mask, i, j, mask_ld);
            out_val = ( bit_val == 0 ) ? alpha*in_val : in_val;
          } else if (libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_ELU_INV) {
            float out_fwd_val = libxsmm_elementwise_get_float_value(out_fwd, i, j, ldi, dtype_in, i_mateltwise_desc, 0);
            out_val = ( out_fwd_val > 0 ) ? in_val : in_val * (out_fwd_val + alpha);
          } else {
            /* Should not happen  */
          }
          libxsmm_elementwise_store_value(out, (void*)&out_val, i, j, ldo, 0, dtype_out, NULL, 0);
        }
      }
    } else if ( libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_QUANT ) {
      unsigned int skip_scf_cvt = ( (flags & LIBXSMM_MELTW_FLAG_UNARY_NO_SCF_QUANT) > 0 ) ? 1 : 0;
      unsigned int signed_sat = ( (flags & LIBXSMM_MELTW_FLAG_UNARY_SIGN_SAT_QUANT) > 0 ) ? 1 : 0;
      unsigned int is_mx_nv_quant = ( (dtype_out == LIBXSMM_DATATYPE_MXFP4X2) || (dtype_out == LIBXSMM_DATATYPE_NVFP4X2) || (dtype_out == LIBXSMM_DATATYPE_MXBF8) ) ? 1 : 0;
      float *in_ptr = (float*)in;
      float scf_quant = ( (skip_scf_cvt > 0) || (is_mx_nv_quant > 0) ) ? 1.0f : *((float*)(param->in.secondary));
      if ( (dtype_in == LIBXSMM_DATATYPE_F32) && (dtype_out == LIBXSMM_DATATYPE_I8) ) {
        char *char_data = (char*)out;
        for ( j = 0; j < N; ++j ) {
          for ( i = 0; i < M; ++i ) {
            float in_f = in_ptr[libxsmm_elementwise_get_index(i, j, ldi, i_mateltwise_desc, 0)];
            if (signed_sat > 0) {
              float tmp = libxsmm_nearbyintf( in_f * scf_quant );
              if (tmp < -128) {
                tmp = -128.0;
              }
              if (tmp > 127) {
                tmp = 127.0;
              }
              char_data[(j*ldo)+i] = (char) tmp;
            } else {
              char_data[(j*ldo)+i] = (char) (0x000000ff & ((int)libxsmm_nearbyintf( in_f * scf_quant )));
            }
          }
        }
      } else if ( (dtype_in == LIBXSMM_DATATYPE_F32) && (dtype_out == LIBXSMM_DATATYPE_I16) ) {
        short *short_data = (short*)out;
        for ( j = 0; j < N; ++j ) {
          for ( i = 0; i < M; ++i ) {
            float in_f = in_ptr[libxsmm_elementwise_get_index(i, j, ldi, i_mateltwise_desc, 0)];
            if (signed_sat > 0) {
              float tmp = libxsmm_nearbyintf( in_f * scf_quant );
              if (tmp < -32768) {
                tmp = -32768.0;
              }
              if (tmp > 32767) {
                tmp = 32767.0;
              }
              short_data[(j*ldo)+i] = (short) tmp;
            } else {
              short_data[(j*ldo)+i] = (short) (0x0000ffff & ((int)libxsmm_nearbyintf( in_f * scf_quant )));
            }
          }
        }
      } else if ( (dtype_in == LIBXSMM_DATATYPE_F32) && (dtype_out == LIBXSMM_DATATYPE_I32) ) {
        int *int_data = (int*)out;
        for ( j = 0; j < N; ++j ) {
          for ( i = 0; i < M; ++i ) {
            float in_f = in_ptr[libxsmm_elementwise_get_index(i, j, ldi, i_mateltwise_desc, 0)];
            int_data[(j*ldo)+i] = libxsmm_nearbyintf( in_f * scf_quant );
          }
        }
      } else if ( (dtype_in == LIBXSMM_DATATYPE_BF16) && (dtype_out == LIBXSMM_DATATYPE_MXFP4X2) ) {
        /* BF16 -> MXFP4 (E2M1, blocksize=32, E8M0 scale) */
        const libxsmm_bfloat16 *in_bf16 = (const libxsmm_bfloat16*)in;
        unsigned char *out_data = (unsigned char*)out;
        unsigned char *scale_data = (unsigned char*)out_dump;
        libxsmm_blasint ldo_bytes = ldo / 2;   /* MXFP4X2: 2 values per output byte */
        libxsmm_blasint ldo_scales = ldo / 32;  /* one E8M0 scale per 32-element block */
        libxsmm_blasint num_blocks_m = M / 32;
        libxsmm_blasint b, k;
        for ( j = 0; j < N; ++j ) {
          for ( b = 0; b < num_blocks_m; ++b ) {
            float block_f32[32];
            unsigned char block_out[16];
            unsigned char block_scale;
            for ( k = 0; k < 32; ++k ) {
              libxsmm_bfloat16_f32 tmp;
              tmp.i[0] = 0;
              tmp.i[1] = in_bf16[(j*ldi) + b*32 + k];
              block_f32[k] = tmp.f;
            }
            libxsmm_ref_fp32_to_mxfp4_block( block_f32, block_out, &block_scale );
            for ( k = 0; k < 16; ++k ) {
              out_data[(j*ldo_bytes) + b*16 + k] = block_out[k];
            }
            scale_data[(j*ldo_scales) + b] = block_scale;
          }
        }
      } else if ( (dtype_in == LIBXSMM_DATATYPE_BF16) && (dtype_out == LIBXSMM_DATATYPE_NVFP4X2) ) {
        /* BF16 -> NVFP4 (E2M1, blocksize=16, E4M3 scale) */
        const libxsmm_bfloat16 *in_bf16 = (const libxsmm_bfloat16*)in;
        unsigned char *out_data = (unsigned char*)out;
        unsigned char *scale_data = (unsigned char*)out_dump;
        libxsmm_blasint ldo_bytes = ldo / 2;   /* NVFP4X2: 2 values per output byte */
        libxsmm_blasint ldo_scales = ldo / 16;  /* one E4M3 scale per 16-element block */
        libxsmm_blasint num_blocks_m = M / 16;
        libxsmm_blasint b, k;
        for ( j = 0; j < N; ++j ) {
          for ( b = 0; b < num_blocks_m; ++b ) {
            float block_f32[16];
            unsigned char block_out[8];
            unsigned char block_scale;
            for ( k = 0; k < 16; ++k ) {
              libxsmm_bfloat16_f32 tmp;
              tmp.i[0] = 0;
              tmp.i[1] = in_bf16[(j*ldi) + b*16 + k];
              block_f32[k] = tmp.f;
            }
            libxsmm_ref_fp32_to_nvfp4_block( block_f32, block_out, &block_scale );
            for ( k = 0; k < 8; ++k ) {
              out_data[(j*ldo_bytes) + b*8 + k] = block_out[k];
            }
            scale_data[(j*ldo_scales) + b] = block_scale;
          }
        }
      } else if ( (dtype_in == LIBXSMM_DATATYPE_BF16) && (dtype_out == LIBXSMM_DATATYPE_MXBF8) ) {
        /* BF16 -> MXFP8 (E5M2 / BF8, blocksize=32, E8M0 scale) */
        const libxsmm_bfloat16 *in_bf16 = (const libxsmm_bfloat16*)in;
        unsigned char *out_data = (unsigned char*)out;
        unsigned char *scale_data = (unsigned char*)out_dump;
        libxsmm_blasint ldo_scales = ldo / 32;  /* one E8M0 scale per 32-element block */
        libxsmm_blasint num_blocks_m = M / 32;
        libxsmm_blasint b, k;
        for ( j = 0; j < N; ++j ) {
          for ( b = 0; b < num_blocks_m; ++b ) {
            float block_f32[32];
            unsigned char block_out[32];
            unsigned char block_scale;
            for ( k = 0; k < 32; ++k ) {
              libxsmm_bfloat16_f32 tmp;
              tmp.i[0] = 0;
              tmp.i[1] = in_bf16[(j*ldi) + b*32 + k];
              block_f32[k] = tmp.f;
            }
            libxsmm_ref_fp32_to_mxfp8_block( block_f32, block_out, &block_scale );
            for ( k = 0; k < 32; ++k ) {
              out_data[(j*ldo) + b*32 + k] = block_out[k];
            }
            scale_data[(j*ldo_scales) + b] = block_scale;
          }
        }
      } else {
        /* Should not happen  */
      }
    } else if ( libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_DEQUANT ) {
      unsigned int skip_scf_cvt = ( (flags & LIBXSMM_MELTW_FLAG_UNARY_NO_SCF_QUANT) > 0 ) ? 1 : 0;
      float *out_data = (float*)out;
      float scf_dequant = (skip_scf_cvt > 0) ? 1.0f : *((float*)(param->in.secondary));
      if ( (dtype_out == LIBXSMM_DATATYPE_F32) && (dtype_in == LIBXSMM_DATATYPE_I8) ) {
        char *char_data = (char*)in;
        for ( j = 0; j < N; ++j ) {
          for ( i = 0; i < M; ++i ) {
            char in_val = char_data[libxsmm_elementwise_get_index(i, j, ldi, i_mateltwise_desc, 0)];
            out_data[(j*ldo)+i] = ((float)in_val)* scf_dequant;
          }
        }
      } else if ( (dtype_out == LIBXSMM_DATATYPE_F32) && (dtype_in == LIBXSMM_DATATYPE_I16) ) {
        short *short_data = (short*)in;
        for ( j = 0; j < N; ++j ) {
          for ( i = 0; i < M; ++i ) {
            short in_val = short_data[libxsmm_elementwise_get_index(i, j, ldi, i_mateltwise_desc, 0)];
            out_data[(j*ldo)+i] = ((float)in_val)* scf_dequant;
          }
        }
      } else if ( (dtype_out == LIBXSMM_DATATYPE_F32) && (dtype_in == LIBXSMM_DATATYPE_I32) ) {
        int *int_data = (int*)in;
        for ( j = 0; j < N; ++j ) {
          for ( i = 0; i < M; ++i ) {
            int in_val = int_data[libxsmm_elementwise_get_index(i, j, ldi, i_mateltwise_desc, 0)];
            out_data[(j*ldo)+i] = ((float)in_val)* scf_dequant;
          }
        }
      } else {
        /* Should not happen  */
      }
    } else if ( libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_DROPOUT ) {
      unsigned int bitm = ( (flags & LIBXSMM_MELTW_FLAG_UNARY_BITMASK_2BYTEMULT) > 0 ) ? 1 : 0;
      libxsmm_blasint mask_ld = (bitm == 0) ? ldo : LIBXSMM_UPDIV(ldo, 16)*16;
      float vrng[16];
      float p = *((float*)(param->op.primary));
      float pn = 1 - p;
      float pi = 1/pn;
      libxsmm_blasint jj;
      libxsmm_blasint w = libxsmm_cpuid_vlen32(libxsmm_target_archid);
      unsigned char *dropout_mask = (unsigned char*) param->out.secondary;
      for (j = 0; j < 16; j++) {
        vrng[j] = 0.0;
      }
      for (j = 0; j < N; j++) {
        for (i = 0; i < (libxsmm_blasint)LIBXSMM_LO2(M, w); i+=w) {
          libxsmm_lsfr_Xwide( (unsigned int*)rng_state, vrng, w );
          for ( jj = 0; jj < w; ++jj ) {
            float in_val  = libxsmm_elementwise_get_float_value(in, i+jj, j, ldi, dtype_in, i_mateltwise_desc, 0);
            float out_val = ( vrng[jj] < pn ) ? pi * in_val : 0.0f;
            libxsmm_elementwise_store_value(out, (void*)&out_val, i+jj, j, ldo, 0, dtype_out, NULL, 0);
            if (bitm > 0) {
              if ( vrng[jj] < pn ) {
                libxsmm_set_bit((unsigned char*)dropout_mask, i+jj, j, mask_ld);
              } else {
                libxsmm_zero_bit((unsigned char*)dropout_mask, i+jj, j, mask_ld);
              }
            }
          }
        }
        if (i < M) {
          libxsmm_lsfr_Xwide( (unsigned int*)rng_state, vrng, w );
          jj = 0;
          for ( ; i < M; ++i ) {
            float in_val  = libxsmm_elementwise_get_float_value(in, i, j, ldi, dtype_in, i_mateltwise_desc, 0);
            float out_val = ( vrng[jj] < pn ) ? pi * in_val : 0.0f;
            libxsmm_elementwise_store_value(out, (void*)&out_val, i, j, ldo, 0, dtype_out, NULL, 0);
            if (bitm > 0) {
              if ( vrng[jj] < pn ) {
                libxsmm_set_bit((unsigned char*)dropout_mask, i, j, mask_ld);
              } else {
                libxsmm_zero_bit((unsigned char*)dropout_mask, i, j, mask_ld);
              }
            }
            jj++;
          }
        }
      }
    } else if ( libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_DROPOUT_INV ) {
      unsigned int bitm = ( (flags & LIBXSMM_MELTW_FLAG_UNARY_BITMASK_2BYTEMULT) > 0 ) ? 1 : 0;
      libxsmm_blasint mask_ld = (bitm == 0) ? ldi : LIBXSMM_UPDIV(ldi, 16)*16;
      float p = *((float*)(param->op.primary));
      float pn = 1.0f - p;
      float pi = 1.0f/pn;
      unsigned char *dropout_mask = (unsigned char*) param->in.secondary;
      for ( j = 0; j < N; ++j ) {
        for ( i = 0; i < M; ++i ) {
          float in_val  = libxsmm_elementwise_get_float_value(in, i, j, ldi, dtype_in, i_mateltwise_desc, 0) * pi;
          unsigned char bit_val = libxsmm_extract_bit((const char*)dropout_mask, i, j, mask_ld);
          float out_val = (bit_val > 0) ? in_val : 0.0f;
          libxsmm_elementwise_store_value(out, (void*)&out_val, i, j, ldo, 0, dtype_out, NULL, 0);
        }
      }
    } else if ( libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_UNZIP ) {
      /* Special case for unzip TPP */
      float *_in = (float*)in;
      unsigned long long offset = *((unsigned long long*)(param->out.secondary));
      libxsmm_bfloat16 *out_lo = (libxsmm_bfloat16*)out;
      libxsmm_bfloat16 *out_hi = (libxsmm_bfloat16*)((char*)out + offset);
      for (j = 0; j < N; j++) {
        for (i = 0; i < M; i++) {
          libxsmm_bfloat16_f32 bf16_hp;
          bf16_hp.f = _in[libxsmm_elementwise_get_index(i, j, ldi, i_mateltwise_desc, 0)];
          out_lo[j * ldo + i] = bf16_hp.i[0];
          out_hi[j * ldo + i] = bf16_hp.i[1];
        }
      }
    } else if (libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_DECOMP_FP32_TO_BF16X2 ||
               libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_DECOMP_FP32_TO_BF16X3) {
      unsigned long long *strides = (unsigned long long*)(param->out.secondary);
      /* Special case for decompose TPP */
      for ( j = 0; j < N; ++j ) {
        for ( i = 0; i < M; ++i ) {
          float in_value = 0.0f;
          libxsmm_bfloat16 out1_value = 0, out2_value = 0, out3_value = 0;
          float ftmp = 0.0f, ftmp2 = 0.0f;
          libxsmm_bfloat16_f32 tmp;
          const float* f_in = (const float*)in;
          libxsmm_bfloat16* bf16_out = (libxsmm_bfloat16*)out;
          in_value = f_in[libxsmm_elementwise_get_index(i, j, ldi, i_mateltwise_desc, 0)];
          tmp.f = in_value;
          tmp.i[0] = 0;
          out1_value = tmp.i[1];
          ftmp = in_value - tmp.f;
          if ( libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_DECOMP_FP32_TO_BF16X3 ) {
            tmp.f = ftmp;
            tmp.i[0] = 0;
            out2_value = tmp.i[1];
            ftmp2 = ftmp - tmp.f;
            out3_value = libxsmm_convert_f32_to_bf16_rne(ftmp2);
          } else {
            out2_value = libxsmm_convert_f32_to_bf16_rne(ftmp);
          }
          bf16_out[(j*ldo) + i                   ] = out1_value;
          bf16_out[(j*ldo) + i + (strides[0]/2)  ] = out2_value;
          if (libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_DECOMP_FP32_TO_BF16X3) {
            bf16_out[(j*ldo) + i + (strides[1]/2)] = out3_value;
          }
        }
      }
    } else if ( 0 != libxsmm_elementwise_is_bitcopy(i_mateltwise_desc) ) {
      const size_t tsize = libxsmm_elementwise_bitmove_typesize(dtype_in);
      for ( j = 0; j < N; ++j ) {
        for ( i = 0; i < M; ++i ) {
          const size_t src = (size_t)libxsmm_elementwise_get_index(i, j, ldi, i_mateltwise_desc, 0) * tsize;
          const size_t dst = (size_t)(i + j * ldo) * tsize;
          memcpy((char*)out + dst, (const char*)in + src, tsize);
          if (libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_DUMP) {
            memcpy((char*)out_dump + dst, (const char*)in + src, tsize);
          }
        }
      }
    } else {
      for ( j = 0; j < N; ++j ) {
        for ( i = 0; i < M; ++i ) {
          if (dtype_in == LIBXSMM_DATATYPE_F64 && dtype_out == LIBXSMM_DATATYPE_F64 && dtype_comp == LIBXSMM_DATATYPE_F64) {
            double *in_double = (double*)in;
            double *out_double = (double*)out;
            double in_val_double = in_double[libxsmm_elementwise_get_index(i, j, ldi, i_mateltwise_desc, 0)];
            out_double[i + j * ldo] = libxsmm_fp64_unary_compute(in_val_double, (libxsmm_meltw_unary_type)libxsmm_meltw_descriptor_get_param(i_mateltwise_desc));
            if (libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_DUMP) {
              double* out1 = (double*)out_dump;
              out1[i + j * ldo] =  out_double[i + j * ldo];
            }
          } else {
            float in_val  = libxsmm_elementwise_get_float_value(in, i, j, ldi, dtype_in, i_mateltwise_desc, 0);
            float out_val = libxsmm_fp32_unary_compute(in_val, (libxsmm_meltw_unary_type)libxsmm_meltw_descriptor_get_param(i_mateltwise_desc));
            libxsmm_elementwise_store_value(out, (void*)&out_val, i, j, ldo, ((flags & LIBXSMM_MELTW_FLAG_UNARY_STOCHASTIC_ROUND) > 0 ), dtype_out, rng_state, seed_idx);
            seed_idx++;
            if (libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_UNARY_DUMP) {
              if (((flags & LIBXSMM_MELTW_FLAG_UNARY_STOCHASTIC_ROUND) > 0) && (dtype_out == LIBXSMM_DATATYPE_BF8)) {
                char* out0 = (char*)out;
                char* out1 = (char*)out_dump;
                out1[i + j * ldo] = out0[i + j * ldo];
              } else {
                libxsmm_elementwise_store_value(out_dump, (void*)&out_val, i, j, ldo, 0, dtype_out, NULL, 0);
              }
            }
          }
        }
      }
    }
  }
  return;
}

LIBXSMM_API_INTERN
void libxsmm_reference_binary_elementwise(libxsmm_meltw_binary_param *param, const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  libxsmm_blasint i, j;
  libxsmm_blasint M = i_mateltwise_desc->m;
  libxsmm_blasint N = i_mateltwise_desc->n;
  libxsmm_blasint ldi = i_mateltwise_desc->ldi;
  libxsmm_blasint ldi1 = i_mateltwise_desc->ldi2;
  libxsmm_blasint ldo = i_mateltwise_desc->ldo;
  libxsmm_datatype dtype_in = (libxsmm_datatype)libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0);
  libxsmm_datatype dtype_in1 = (libxsmm_datatype)libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN1);
  libxsmm_datatype dtype_out = (libxsmm_datatype)libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT);
  libxsmm_datatype dtype_comp = (libxsmm_datatype)libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_COMP);
  libxsmm_bitfield flags =  i_mateltwise_desc->flags;
  void *rng_state = (void*) param->op.secondary;
  void *in = (void*)param->in0.primary;
  void *in1 = (void*)param->in1.primary;
  void *out = (void*)param->out.primary;
  unsigned int seed_idx = 0;

  if (libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_BINARY_MUL_AND_REDUCE_TO_SCALAR_OP_ADD) {
    float acc_f32 = 0.0f;
    double acc_f64 = 0.0;
    for ( j = 0; j < N; ++j ) {
      for ( i = 0; i < M; ++i ) {
        if (dtype_in == LIBXSMM_DATATYPE_F64 && dtype_in1 == LIBXSMM_DATATYPE_F64 && dtype_out == LIBXSMM_DATATYPE_F64 && dtype_comp == LIBXSMM_DATATYPE_F64) {
          double *in_double = (double*)in;
          double *in1_double = (double*)in1;
          double in_val_double = in_double[libxsmm_elementwise_get_index(i, j, ldi, i_mateltwise_desc, 0)];
          double in1_val_double = in1_double[libxsmm_elementwise_get_index(i, j, ldi1, i_mateltwise_desc, 1)];
          acc_f64 += in_val_double * in1_val_double;
        } else {
          float in_val  = libxsmm_elementwise_get_float_value(in, i, j, ldi, dtype_in, i_mateltwise_desc, 0);
          float in1_val  = libxsmm_elementwise_get_float_value(in1, i, j, ldi1, dtype_in1, i_mateltwise_desc, 1);
          acc_f32 += in_val * in1_val;
        }
      }
    }
    if (dtype_in == LIBXSMM_DATATYPE_F64 && dtype_in1 == LIBXSMM_DATATYPE_F64 && dtype_out == LIBXSMM_DATATYPE_F64 && dtype_comp == LIBXSMM_DATATYPE_F64) {
      double *out_f64 = (double*)out;
      out_f64[0] = acc_f64;
    } else {
      libxsmm_elementwise_store_value(out, (void*)&acc_f32, 0, 0, ldo, 0, dtype_out, NULL, 0);
    }
  } else if ( libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_BINARY_ZIP ) {
    /* Special case for zip TPP */
    float *out_res = (float*)out;
    libxsmm_bfloat16 *in_lo = (libxsmm_bfloat16*)in;
    libxsmm_bfloat16 *in_hi = (libxsmm_bfloat16*)in1;
    for (j = 0; j < N; j++) {
      for (i = 0; i < M; i++) {
        libxsmm_bfloat16_f32 bf16_hp;
        bf16_hp.i[0] = in_lo[libxsmm_elementwise_get_index(i, j, ldi, i_mateltwise_desc, 0)];
        bf16_hp.i[1] = in_hi[libxsmm_elementwise_get_index(i, j, ldi1, i_mateltwise_desc, 1)];
        out_res[j * ldo + i] = bf16_hp.f;
      }
    }
  } else {
    for ( j = 0; j < N; ++j ) {
      for ( i = 0; i < M; ++i ) {
        if (dtype_in == LIBXSMM_DATATYPE_F64 && dtype_in1 == LIBXSMM_DATATYPE_F64 && dtype_out == LIBXSMM_DATATYPE_F64 && dtype_comp == LIBXSMM_DATATYPE_F64) {
          double *in_double = (double*)in;
          double *in1_double = (double*)in1;
          double *out_double = (double*)out;
          double in_val_double = in_double[libxsmm_elementwise_get_index(i, j, ldi, i_mateltwise_desc, 0)];
          double in1_val_double = in1_double[libxsmm_elementwise_get_index(i, j, ldi1, i_mateltwise_desc, 1)];
          out_double[i + j * ldo] = libxsmm_fp64_binary_compute(in_val_double, in1_val_double, out_double[i + j * ldo], (libxsmm_meltw_binary_type)libxsmm_meltw_descriptor_get_param(i_mateltwise_desc));
        } else {
          float in_val  = libxsmm_elementwise_get_float_value(in, i, j, ldi, dtype_in, i_mateltwise_desc, 0);
          float in1_val  = libxsmm_elementwise_get_float_value(in1, i, j, ldi1, dtype_in1, i_mateltwise_desc, 1);
          if (libxsmm_is_cmp_op((libxsmm_meltw_binary_type)libxsmm_meltw_descriptor_get_param(i_mateltwise_desc)) > 0) {
            unsigned int l_ldo = LIBXSMM_UPDIV(ldo, 16)*16;
            float out_value = libxsmm_fp32_binary_compute(in_val, in1_val, 0.0,(libxsmm_meltw_binary_type)libxsmm_meltw_descriptor_get_param(i_mateltwise_desc));
            unsigned char result_bit = (out_value > 0.1) ? 1 : 0;
            if (result_bit > 0) {
              libxsmm_set_bit((unsigned char*)out, i, j, l_ldo);
            } else {
              libxsmm_zero_bit((unsigned char*)out, i, j, l_ldo);
            }
          } else {
            float out_in  = libxsmm_elementwise_get_float_value(out, i, j, ldo, dtype_out, i_mateltwise_desc, 3);
            float out_val = libxsmm_fp32_binary_compute(in_val, in1_val, out_in, (libxsmm_meltw_binary_type)libxsmm_meltw_descriptor_get_param(i_mateltwise_desc));
            libxsmm_elementwise_store_value(out, (void*)&out_val, i, j, ldo, ((flags & LIBXSMM_MELTW_FLAG_BINARY_STOCHASTIC_ROUND) > 0 ), dtype_out, rng_state, seed_idx);
          }
          seed_idx++;
        }
      }
    }
  }
  return;
}

LIBXSMM_API_INTERN
void libxsmm_reference_ternary_elementwise(libxsmm_meltw_ternary_param *param, const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  libxsmm_blasint i, j;
  libxsmm_blasint M = i_mateltwise_desc->m;
  libxsmm_blasint N = i_mateltwise_desc->n;
  libxsmm_blasint ldi = i_mateltwise_desc->ldi;
  libxsmm_blasint ldi1 = i_mateltwise_desc->ldi2;
  libxsmm_blasint ldi2 = i_mateltwise_desc->ldi3;
  libxsmm_blasint ldo = i_mateltwise_desc->ldo;
  libxsmm_datatype dtype_in = (libxsmm_datatype)libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0);
  libxsmm_datatype dtype_in1 = (libxsmm_datatype)libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN1);
  libxsmm_datatype dtype_in2 = (libxsmm_datatype)libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN2);
  libxsmm_datatype dtype_out = (libxsmm_datatype)libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT);
  libxsmm_datatype dtype_comp = (libxsmm_datatype)libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_COMP);
  libxsmm_bitfield flags =  i_mateltwise_desc->flags;
  void *rng_state = (void*) param->op.secondary;
  void *in = (void*)param->in0.primary;
  void *in1 = (void*)param->in1.primary;
  void *in2 = (void*)param->in2.primary;
  void *out = (void*)param->out.primary;
  unsigned int seed_idx = 0;

  if (0 != libxsmm_generator_mateltwise_is_int_select(i_mateltwise_desc)) {
    const size_t tsize = libxsmm_elementwise_bitmove_typesize(dtype_in);
    const libxsmm_blasint l_ld2 = LIBXSMM_UPDIV(ldi2, 16)*16;
    for ( j = 0; j < N; ++j ) {
      for ( i = 0; i < M; ++i ) {
        const unsigned char bit_val = libxsmm_extract_bit((const char*)in2, i, j, l_ld2);
        const char *src = (bit_val == 0) ? (const char*)in + (size_t)libxsmm_elementwise_get_index(i, j, ldi, i_mateltwise_desc, 0) * tsize
                                         : (const char*)in1 + (size_t)libxsmm_elementwise_get_index(i, j, ldi1, i_mateltwise_desc, 1) * tsize;
        memcpy((char*)out + (size_t)(i + j * ldo) * tsize, src, tsize);
      }
    }
  } else if (libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_TERNARY_SELECT) {
    for ( j = 0; j < N; ++j ) {
      for ( i = 0; i < M; ++i ) {
        libxsmm_blasint l_ld2 = LIBXSMM_UPDIV(ldi2, 16)*16;
        if (dtype_in == LIBXSMM_DATATYPE_F64 && dtype_in1 == LIBXSMM_DATATYPE_F64 && dtype_out == LIBXSMM_DATATYPE_F64 && dtype_comp == LIBXSMM_DATATYPE_F64) {
          double *in_double = (double*)in;
          double *in1_double = (double*)in1;
          double *out_double = (double*)out;
          double in_val_double = in_double[libxsmm_elementwise_get_index(i, j, ldi, i_mateltwise_desc, 0)];
          double in1_val_double = in1_double[libxsmm_elementwise_get_index(i, j, ldi1, i_mateltwise_desc, 1)];
          unsigned char bit_val = libxsmm_extract_bit((const char*)in2, i, j, l_ld2);
          double out_value = (bit_val == 0) ? in_val_double : in1_val_double;
          out_double[i + j * ldo] = out_value;
        } else {
          float in_val  = libxsmm_elementwise_get_float_value(in, i, j, ldi, dtype_in, i_mateltwise_desc, 0);
          float in1_val  = libxsmm_elementwise_get_float_value(in1, i, j, ldi1, dtype_in1, i_mateltwise_desc, 1);
          unsigned char bit_val = libxsmm_extract_bit((const char*)in2, i, j, l_ld2);
          float out_value = (bit_val == 0) ? in_val : in1_val;
          libxsmm_elementwise_store_value(out, (void*)&out_value, i, j, ldo, ((flags & LIBXSMM_MELTW_FLAG_TERNARY_STOCHASTIC_ROUND) > 0 ), dtype_out, rng_state, seed_idx);
          seed_idx++;
        }
      }
    }
  } else if (libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_TERNARY_MULADD || libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_TERNARY_NMULADD) {
    for ( j = 0; j < N; ++j ) {
      for ( i = 0; i < M; ++i ) {
        float out_tmp = 0.0f;
        float in_val  = libxsmm_elementwise_get_float_value(in, i, j, ldi, dtype_in, i_mateltwise_desc, 0);
        float in1_val  = libxsmm_elementwise_get_float_value(in1, i, j, ldi1, dtype_in1, i_mateltwise_desc, 1);
        float in2_val  = libxsmm_elementwise_get_float_value(in2, i, j, ldi2, dtype_in2, i_mateltwise_desc, 2);
        if (libxsmm_meltw_descriptor_get_param(i_mateltwise_desc) == LIBXSMM_MELTW_TYPE_TERNARY_MULADD) {
          out_tmp = in2_val + in_val * in1_val;
        } else {
          out_tmp = in1_val - in_val * in2_val;
        }
        libxsmm_elementwise_store_value(out, (void*)&out_tmp, i, j, ldo, ((flags & LIBXSMM_MELTW_FLAG_TERNARY_STOCHASTIC_ROUND) > 0 ), dtype_out, rng_state, seed_idx);
        seed_idx++;
      }
    }
  } else {

  }
  return;
}

LIBXSMM_API_INTERN
void libxsmm_reference_elementwise(void *param, const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  if (libxsmm_meltw_descriptor_get_operation(i_mateltwise_desc) == LIBXSMM_MELTW_OPERATION_UNARY) {
    libxsmm_reference_unary_elementwise((libxsmm_meltw_unary_param*)param, i_mateltwise_desc);
  } else if (libxsmm_meltw_descriptor_get_operation(i_mateltwise_desc) == LIBXSMM_MELTW_OPERATION_BINARY) {
    libxsmm_reference_binary_elementwise((libxsmm_meltw_binary_param*)param, i_mateltwise_desc);
  } else if (libxsmm_meltw_descriptor_get_operation(i_mateltwise_desc) == LIBXSMM_MELTW_OPERATION_TERNARY) {
    libxsmm_reference_ternary_elementwise((libxsmm_meltw_ternary_param*)param, i_mateltwise_desc);
  } else {
    /* Should not happen  */
  }
  return;
}

LIBXSMM_API_INTERN
unsigned int libxsmm_elementwise_is_reference_float_type(libxsmm_datatype dtype) {
  return ( (LIBXSMM_DATATYPE_F32 == dtype) || (LIBXSMM_DATATYPE_BF16 == dtype) || (LIBXSMM_DATATYPE_F16 == dtype) ||
           (LIBXSMM_DATATYPE_BF8 == dtype) || (LIBXSMM_DATATYPE_HF8 == dtype) ) ? 1 : 0;
}

LIBXSMM_API_INTERN
unsigned int libxsmm_reference_elementwise_supported(const libxsmm_meltw_descriptor *i_mateltwise_desc) {
  const unsigned int op = libxsmm_meltw_descriptor_get_param(i_mateltwise_desc);
  const libxsmm_datatype dtype_in = (libxsmm_datatype)libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN0);
  const libxsmm_datatype dtype_out = (libxsmm_datatype)libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_OUT);
  const libxsmm_datatype dtype_comp = (libxsmm_datatype)libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_COMP);
  const unsigned int float_in = libxsmm_elementwise_is_reference_float_type(dtype_in);
  const unsigned int float_out = libxsmm_elementwise_is_reference_float_type(dtype_out);
  const unsigned int has_f64 = (libxsmm_generator_mateltwise_involves_prec(i_mateltwise_desc, LIBXSMM_DATATYPE_F64) > 0) ? 1 : 0;
  unsigned int result = 0;
  /* the float path cannot load/store other types (e.g., F64 or integers) and would leave the output unchanged */
  if (libxsmm_meltw_descriptor_get_operation(i_mateltwise_desc) == LIBXSMM_MELTW_OPERATION_BINARY) {
    const libxsmm_datatype dtype_in1 = (libxsmm_datatype)libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN1);
    const unsigned int float_in1 = libxsmm_elementwise_is_reference_float_type(dtype_in1);
    const unsigned int arith = ( (LIBXSMM_MELTW_TYPE_BINARY_ADD == op) || (LIBXSMM_MELTW_TYPE_BINARY_SUB == op) ||
                                 (LIBXSMM_MELTW_TYPE_BINARY_MUL == op) || (LIBXSMM_MELTW_TYPE_BINARY_DIV == op) ||
                                 (LIBXSMM_MELTW_TYPE_BINARY_MULADD == op) || (LIBXSMM_MELTW_TYPE_BINARY_MAX == op) ||
                                 (LIBXSMM_MELTW_TYPE_BINARY_MIN == op) ||
                                 (LIBXSMM_MELTW_TYPE_BINARY_MUL_AND_REDUCE_TO_SCALAR_OP_ADD == op) ) ? 1 : 0;
    if (0 != has_f64) {
      /* comparisons have IMPLICIT output and no F64 path */
      result = ( (libxsmm_generator_mateltwise_all_inp_comp_out_prec(i_mateltwise_desc, LIBXSMM_DATATYPE_F64) > 0) && (0 != arith) ) ? 1 : 0;
    } else if (LIBXSMM_MELTW_TYPE_BINARY_ZIP == op) {
      result = ( (2 == libxsmm_elementwise_bitmove_typesize(dtype_in)) && (2 == libxsmm_elementwise_bitmove_typesize(dtype_in1)) &&
                 (4 == libxsmm_elementwise_bitmove_typesize(dtype_out)) ) ? 1 : 0;
    } else if (libxsmm_is_cmp_op((libxsmm_meltw_binary_type)op) > 0) {
      result = ( (0 != float_in) && (0 != float_in1) && (LIBXSMM_DATATYPE_IMPLICIT == dtype_out) ) ? 1 : 0;
    } else {
      result = ( (0 != arith) && (0 != float_in) && (0 != float_in1) && (0 != float_out) ) ? 1 : 0;
    }
  } else if (libxsmm_meltw_descriptor_get_operation(i_mateltwise_desc) == LIBXSMM_MELTW_OPERATION_TERNARY) {
    const libxsmm_datatype dtype_in1 = (libxsmm_datatype)libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN1);
    const libxsmm_datatype dtype_in2 = (libxsmm_datatype)libxsmm_meltw_getenum_precision(i_mateltwise_desc, LIBXSMM_MELTW_FIELD_IN2);
    if (0 != has_f64) {
      /* only SELECT has an F64 path; its selector (in2) is a bitmask */
      result = ( (LIBXSMM_MELTW_TYPE_TERNARY_SELECT == op) && (LIBXSMM_DATATYPE_F64 == dtype_in) && (LIBXSMM_DATATYPE_F64 == dtype_in1) &&
                 (LIBXSMM_DATATYPE_F64 == dtype_comp) && (LIBXSMM_DATATYPE_F64 == dtype_out) ) ? 1 : 0;
    } else if (LIBXSMM_MELTW_TYPE_TERNARY_SELECT == op) {
      result = ( ((0 != float_in) && (0 != libxsmm_elementwise_is_reference_float_type(dtype_in1)) && (0 != float_out)) ||
                 (0 != libxsmm_generator_mateltwise_is_int_select(i_mateltwise_desc)) ) ? 1 : 0;
    } else if ( (LIBXSMM_MELTW_TYPE_TERNARY_MULADD == op) || (LIBXSMM_MELTW_TYPE_TERNARY_NMULADD == op) ) {
      result = ( (0 != float_in) && (0 != libxsmm_elementwise_is_reference_float_type(dtype_in1)) &&
                 (0 != libxsmm_elementwise_is_reference_float_type(dtype_in2)) && (0 != float_out) ) ? 1 : 0;
    }
  } else if (libxsmm_meltw_descriptor_get_operation(i_mateltwise_desc) == LIBXSMM_MELTW_OPERATION_UNARY) {
    const unsigned int all_f64 = ( (LIBXSMM_DATATYPE_F64 == dtype_in) && (LIBXSMM_DATATYPE_F64 == dtype_out) && (LIBXSMM_DATATYPE_F64 == dtype_comp) ) ? 1 : 0;
    if (libxsmm_is_transform_op(i_mateltwise_desc) > 0) {
      result = (NULL != libxsmm_elementwise_transform_ref_function(i_mateltwise_desc)) ? 1 : 0;
    } else if ( (LIBXSMM_MELTW_TYPE_UNARY_GATHER == op) || (LIBXSMM_MELTW_TYPE_UNARY_SCATTER == op) ) {
      /* the reference loads and stores with the input width */
      const unsigned int tsize = libxsmm_elementwise_bitmove_typesize(dtype_in);
      result = ( ((1 == tsize) || (2 == tsize) || (4 == tsize)) &&
                 (tsize == libxsmm_elementwise_bitmove_typesize(dtype_out)) ) ? 1 : 0;
    } else if (libxsmm_is_reduce_op(i_mateltwise_desc) > 0) {
      result = ( ((0 != float_in) && (0 != float_out)) || ((LIBXSMM_DATATYPE_F64 == dtype_in) && (LIBXSMM_DATATYPE_F64 == dtype_out)) ) ? 1 : 0;
    } else if ( (LIBXSMM_MELTW_TYPE_UNARY_IDENTITY == op) || (LIBXSMM_MELTW_TYPE_UNARY_REPLICATE_COL_VAR == op) || (LIBXSMM_MELTW_TYPE_UNARY_DUMP == op) ||
                (LIBXSMM_MELTW_TYPE_UNARY_NEGATE == op) || (LIBXSMM_MELTW_TYPE_UNARY_X2 == op) || (LIBXSMM_MELTW_TYPE_UNARY_XOR == op) ||
                (LIBXSMM_MELTW_TYPE_UNARY_SQRT == op) || (LIBXSMM_MELTW_TYPE_UNARY_INC == op) || (LIBXSMM_MELTW_TYPE_UNARY_RECIPROCAL == op) ||
                (LIBXSMM_MELTW_TYPE_UNARY_RECIPROCAL_SQRT == op) ) {
      /* generic element-wise path: byte copy, float conversion, or all-F64 */
      result = ( (0 != libxsmm_elementwise_is_bitcopy(i_mateltwise_desc)) || ((0 != float_in) && (0 != float_out)) || (0 != all_f64) ) ? 1 : 0;
    } else if (LIBXSMM_MELTW_TYPE_UNARY_REDUCE_TO_SCALAR_OP_ADD == op) {
      result = ( ((0 != float_in) && (0 != float_out)) || (0 != all_f64) ) ? 1 : 0;
    } else if ( (LIBXSMM_MELTW_TYPE_UNARY_TANH == op) || (LIBXSMM_MELTW_TYPE_UNARY_TANH_INV == op) || (LIBXSMM_MELTW_TYPE_UNARY_SIGMOID == op) ||
                (LIBXSMM_MELTW_TYPE_UNARY_SIGMOID_INV == op) || (LIBXSMM_MELTW_TYPE_UNARY_GELU == op) || (LIBXSMM_MELTW_TYPE_UNARY_GELU_INV == op) ||
                (LIBXSMM_MELTW_TYPE_UNARY_EXP == op) || (LIBXSMM_MELTW_TYPE_UNARY_REDUCE_X_OP_ADD_NCNC_FORMAT == op) ||
                (LIBXSMM_MELTW_TYPE_UNARY_RELU == op) || (LIBXSMM_MELTW_TYPE_UNARY_RELU_INV == op) ||
                (LIBXSMM_MELTW_TYPE_UNARY_LEAKY_RELU == op) || (LIBXSMM_MELTW_TYPE_UNARY_LEAKY_RELU_INV == op) ||
                (LIBXSMM_MELTW_TYPE_UNARY_ELU == op) || (LIBXSMM_MELTW_TYPE_UNARY_ELU_INV == op) ||
                (LIBXSMM_MELTW_TYPE_UNARY_DROPOUT == op) || (LIBXSMM_MELTW_TYPE_UNARY_DROPOUT_INV == op) ) {
      result = ( (0 != float_in) && (0 != float_out) ) ? 1 : 0;
    } else if (LIBXSMM_MELTW_TYPE_UNARY_QUANT == op) {
      result = ( ((LIBXSMM_DATATYPE_F32 == dtype_in) && ((LIBXSMM_DATATYPE_I8 == dtype_out) || (LIBXSMM_DATATYPE_I16 == dtype_out) || (LIBXSMM_DATATYPE_I32 == dtype_out))) ||
                 ((LIBXSMM_DATATYPE_BF16 == dtype_in) && ((LIBXSMM_DATATYPE_MXFP4X2 == dtype_out) || (LIBXSMM_DATATYPE_NVFP4X2 == dtype_out) || (LIBXSMM_DATATYPE_MXBF8 == dtype_out))) ) ? 1 : 0;
    } else if (LIBXSMM_MELTW_TYPE_UNARY_DEQUANT == op) {
      result = ( (LIBXSMM_DATATYPE_F32 == dtype_out) &&
                 ((LIBXSMM_DATATYPE_I8 == dtype_in) || (LIBXSMM_DATATYPE_I16 == dtype_in) || (LIBXSMM_DATATYPE_I32 == dtype_in)) ) ? 1 : 0;
    } else if (LIBXSMM_MELTW_TYPE_UNARY_UNZIP == op) {
      result = ( (4 == libxsmm_elementwise_bitmove_typesize(dtype_in)) && (2 == libxsmm_elementwise_bitmove_typesize(dtype_out)) ) ? 1 : 0;
    } else if ( (LIBXSMM_MELTW_TYPE_UNARY_DECOMP_FP32_TO_BF16X2 == op) || (LIBXSMM_MELTW_TYPE_UNARY_DECOMP_FP32_TO_BF16X3 == op) ) {
      result = ( (LIBXSMM_DATATYPE_F32 == dtype_in) && (LIBXSMM_DATATYPE_BF16 == dtype_out) ) ? 1 : 0;
    }
  }
  return result;
}
