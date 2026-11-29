/******************************************************************************
* Copyright (c) Intel Corporation - All rights reserved.                      *
* This file is part of the LIBXSMM library.                                   *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/libxsmm/libxsmm/                    *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
#include <libxsmm_source.h>

/* Immediates of libxsmm_x86_instruction_alu_imm beyond 32-bit (see libxsmm/libxsmm#1008). */


LIBXSMM_INLINE unsigned int aluimm_emit(unsigned int instr, unsigned int reg, long long imm,
  unsigned char* buffer, unsigned int* size)
{
  libxsmm_generated_code code;
  memset(&code, 0, sizeof(code));
  code.generated_code = buffer;
  code.buffer_size = 64;
  code.code_type = 2;
  code.arch = LIBXSMM_X86_AVX2;
  libxsmm_x86_instruction_alu_imm(&code, instr, reg, imm);
  *size = code.code_size;
  return code.last_error;
}


/* returns non-zero if the code contains "movabs imm64, %r15" with the given immediate */
LIBXSMM_INLINE int aluimm_has_movabs_r15(const unsigned char* code, unsigned int size, long long imm)
{
  unsigned int i, j;
  for (i = 0; i + 10 <= size; ++i) {
    if (0x49 == code[i] && 0xBF == code[i + 1]) {
      for (j = 0; j < 8; ++j) {
        if (code[i + 2 + j] != (unsigned char)(((unsigned long long)imm) >> (8 * j))) break;
      }
      if (8 == j) return 1;
    }
  }
  return 0;
}


int main(void)
{
  const long long big[] = { 0x100000000LL, 0x80000000LL, 0xFFFFFFF0LL, -0x80000001LL, 0x123456789ALL };
  const unsigned int instr[] = { LIBXSMM_X86_INSTR_ADDQ, LIBXSMM_X86_INSTR_SUBQ, LIBXSMM_X86_INSTR_CMPQ,
    LIBXSMM_X86_INSTR_IMUL, LIBXSMM_X86_INSTR_ANDQ, LIBXSMM_X86_INSTR_MOVQ };
  unsigned char buffer[64];
  unsigned int size = 0, i, j;
  int result = EXIT_SUCCESS;

  libxsmm_set_handle_error(0); /* expected errors below */

  /* values outside int32 are emitted as 64-bit immediates (never truncated) */
  for (i = 0; i < sizeof(instr) / sizeof(*instr); ++i) {
    for (j = 0; j < sizeof(big) / sizeof(*big); ++j) {
      const unsigned int reg = (LIBXSMM_X86_INSTR_MOVQ == instr[i]) ? LIBXSMM_X86_GP_REG_R15 : LIBXSMM_X86_GP_REG_RCX;
      if (0 != aluimm_emit(instr[i], reg, big[j], buffer, &size) || 0 == aluimm_has_movabs_r15(buffer, size, big[j])) {
        fprintf(stderr, "ERROR: instr=0x%08x imm=%lli not emitted as 64-bit immediate\n", instr[i], big[j]);
        result = EXIT_FAILURE;
      }
    }
  }

  /* values within int32 keep the short encoding */
  if (0 != aluimm_emit(LIBXSMM_X86_INSTR_ADDQ, LIBXSMM_X86_GP_REG_RCX, -0x80000000LL, buffer, &size) || 7 < size) {
    fprintf(stderr, "ERROR: int32 immediate not emitted as imm32\n");
    result = EXIT_FAILURE;
  }

  /* RSP cannot be adjusted through a pushed temporary */
  if (LIBXSMM_ERR_UNSUP_SIZE != aluimm_emit(LIBXSMM_X86_INSTR_SUBQ, LIBXSMM_X86_GP_REG_RSP, 0x100000000LL, buffer, &size)) {
    fprintf(stderr, "ERROR: 64-bit RSP adjustment not rejected\n");
    result = EXIT_FAILURE;
  }

  /* explicit-width encodings reject values that do not fit */
  if (LIBXSMM_ERR_UNSUP_SIZE != aluimm_emit(LIBXSMM_X86_INSTR_ADDQ_RM_IMM32, LIBXSMM_X86_GP_REG_RCX, 0x80000000LL, buffer, &size)
    || LIBXSMM_ERR_UNSUP_SIZE != aluimm_emit(LIBXSMM_X86_INSTR_MOVD_RM_IMM32, LIBXSMM_X86_GP_REG_RCX, 0x100000000LL, buffer, &size)
    || LIBXSMM_ERR_UNSUP_SIZE != aluimm_emit(LIBXSMM_X86_INSTR_MOVB_RM_IMM8, LIBXSMM_X86_GP_REG_RCX, 256, buffer, &size))
  {
    fprintf(stderr, "ERROR: out-of-range immediate for explicit-width encoding not rejected\n");
    result = EXIT_FAILURE;
  }
  if (0 != aluimm_emit(LIBXSMM_X86_INSTR_ANDD_RM_IMM32, LIBXSMM_X86_GP_REG_RCX, 0xFFFFFFFFLL, buffer, &size)
    || 0 != aluimm_emit(LIBXSMM_X86_INSTR_MOVB_RM_IMM8, LIBXSMM_X86_GP_REG_RCX, -128, buffer, &size))
  {
    fprintf(stderr, "ERROR: in-range immediate for explicit-width encoding rejected\n");
    result = EXIT_FAILURE;
  }

  libxsmm_set_handle_error(1);
  return result;
}
