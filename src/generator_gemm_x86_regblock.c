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
#include "generator_gemm_x86_regblock.h"
#include "generator_gemm_sse_avx_avx2_avx512.h"


LIBXSMM_API_INTERN void libxsmm_generator_gemm_x86_rb_set_masking( libxsmm_micro_kernel_config* io_micro_kernel_config,
                                                                   unsigned int                 i_use_mask ) {
  io_micro_kernel_config->use_masking_a_c = i_use_mask;
  if ( i_use_mask != 0 ) {
    io_micro_kernel_config->c_vmove_nts_instruction = ( io_micro_kernel_config->c_vmove_nts_instruction == LIBXSMM_X86_INSTR_VMOVNTPS ) ? LIBXSMM_X86_INSTR_VMOVAPS : io_micro_kernel_config->c_vmove_nts_instruction;
    io_micro_kernel_config->c_vmove_nts_instruction = ( io_micro_kernel_config->c_vmove_nts_instruction == LIBXSMM_X86_INSTR_VMOVNTPD ) ? LIBXSMM_X86_INSTR_VMOVAPD : io_micro_kernel_config->c_vmove_nts_instruction;
  } else {
    io_micro_kernel_config->c_vmove_nts_instruction = ( io_micro_kernel_config->c_vmove_nts_instruction == LIBXSMM_X86_INSTR_VMOVAPS ) ? LIBXSMM_X86_INSTR_VMOVNTPS : io_micro_kernel_config->c_vmove_nts_instruction;
    io_micro_kernel_config->c_vmove_nts_instruction = ( io_micro_kernel_config->c_vmove_nts_instruction == LIBXSMM_X86_INSTR_VMOVAPD ) ? LIBXSMM_X86_INSTR_VMOVNTPD : io_micro_kernel_config->c_vmove_nts_instruction;
  }
}


LIBXSMM_API_INTERN unsigned int libxsmm_generator_gemm_x86_rb_plan_legacy( libxsmm_x86_rb_plan*               o_plan,
                                                                           const libxsmm_micro_kernel_config* i_micro_kernel_config,
                                                                           const libxsmm_gemm_descriptor*     i_xgemm_desc,
                                                                           unsigned int                       i_arch,
                                                                           const unsigned int                 i_n_N[2],
                                                                           const unsigned int                 i_n_n[2] ) {
  libxsmm_micro_kernel_config l_config = *i_micro_kernel_config;
  libxsmm_x86_rb_npass l_pass;
  const unsigned int l_m = (unsigned int)i_xgemm_desc->m;
  const unsigned int l_n = (unsigned int)i_xgemm_desc->n;
  unsigned int l_m_done = 0, l_n_done = 0, l_i = 0;
  unsigned int l_m_blocking = libxsmm_generator_gemm_sse_avx_avx2_avx512_get_m_blocking( &l_config, i_xgemm_desc, i_arch, 0 );

  memset( o_plan, 0, sizeof(*o_plan) );
  memset( &l_pass, 0, sizeof(l_pass) );

  while ( l_m_done != l_m ) {
    const unsigned int l_m_done_old = l_m_done;
    if ( l_m_blocking == 0 ) {
      return LIBXSMM_ERR_M_BLOCK;
    }
    l_m_done += ((l_m - l_m_done_old) / l_m_blocking) * l_m_blocking;
    if ( (l_m_done != l_m_done_old) && (l_m_done > 0) ) {
      if ( l_pass.n_mseg == LIBXSMM_X86_RB_MAX_MSEGS ) {
        return LIBXSMM_ERR_M_BLOCK;
      }
      l_pass.mseg[l_pass.n_mseg].m_off = l_m_done_old;
      l_pass.mseg[l_pass.n_mseg].m_range = l_m_done - l_m_done_old;
      l_pass.mseg[l_pass.n_mseg].m_block = l_m_blocking;
      l_pass.mseg[l_pass.n_mseg].use_mask = l_config.use_masking_a_c;
      ++l_pass.n_mseg;
    }
    l_m_blocking = libxsmm_generator_gemm_sse_avx_avx2_avx512_get_m_blocking( &l_config, i_xgemm_desc, i_arch, l_m_blocking );
  }

  while ( l_n_done != l_n ) {
    if ( (l_i == 2) || (i_n_N[l_i] == 0) ) {
      return LIBXSMM_ERR_N_BLOCK;
    }
    o_plan->pass[l_i] = l_pass;
    o_plan->pass[l_i].n_off = l_n_done;
    o_plan->pass[l_i].n_range = i_n_N[l_i];
    o_plan->pass[l_i].n_block = i_n_n[l_i];
    l_n_done += i_n_N[l_i];
    ++l_i;
  }
  o_plan->n_pass = l_i;

  return 0;
}


LIBXSMM_API_INTERN void libxsmm_generator_gemm_x86_rb_plan_print( const libxsmm_x86_rb_plan*     i_plan,
                                                                  const libxsmm_gemm_descriptor* i_xgemm_desc,
                                                                  unsigned int                   i_arch ) {
  const char *const l_env = getenv("LIBXSMM_X86_GEMM_RB_VERBOSE");
  unsigned int l_p, l_s;
  if ( (NULL == l_env) || (0 == atoi(l_env)) ) {
    return;
  }
  fprintf( stderr, "LIBXSMM_X86_GEMM_RB: arch=%u M=%u N=%u K=%u:", i_arch,
           (unsigned int)i_xgemm_desc->m, (unsigned int)i_xgemm_desc->n, (unsigned int)i_xgemm_desc->k );
  for ( l_p = 0; l_p < i_plan->n_pass; ++l_p ) {
    const libxsmm_x86_rb_npass* l_pass = &(i_plan->pass[l_p]);
    fprintf( stderr, " [n %u+%u/%u:", l_pass->n_off, l_pass->n_range, l_pass->n_block );
    for ( l_s = 0; l_s < l_pass->n_mseg; ++l_s ) {
      fprintf( stderr, " m %u+%u/%u%s", l_pass->mseg[l_s].m_off, l_pass->mseg[l_s].m_range,
               l_pass->mseg[l_s].m_block, (0 != l_pass->mseg[l_s].use_mask) ? "m" : "" );
    }
    fprintf( stderr, "]" );
  }
  fprintf( stderr, "\n" );
}
