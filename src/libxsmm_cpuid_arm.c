/******************************************************************************
* Copyright (c) Intel Corporation - All rights reserved.                      *
* This file is part of the LIBXSMM library.                                   *
*                                                                             *
* For information on the license, see the LICENSE file.                       *
* Further information: https://github.com/libxsmm/libxsmm/                    *
* SPDX-License-Identifier: BSD-3-Clause                                       *
******************************************************************************/
/* Hans Pabst (Intel Corp.)
******************************************************************************/
#include <libxsmm_cpuid.h>
#include <libxsmm_generator.h>
#include <libxsmm_sync.h>
#include "libxsmm_main.h"

#include <signal.h>
#include <setjmp.h>
#if defined(LIBXSMM_PLATFORM_AARCH64) && defined(__linux__)
# include <sys/auxv.h>
/* HWCAP_ASIMDDP (Linux kernel ABI) */
# define LIBXSMM_CPUID_ARM_HWCAP_ASIMDDP (1UL << 20)
#endif

#if !defined(LIBXSMM_CPUID_ARM_BASELINE) && 0
# define LIBXSMM_CPUID_ARM_BASELINE LIBXSMM_AARCH64_NEOV1
#endif
#if !defined(LIBXSMM_CPUID_ARM_CNTB_FALLBACK) && 1
# define LIBXSMM_CPUID_ARM_CNTB_FALLBACK
#endif
#if !defined(LIBXSMM_CPUID_ARM_MODEL_FALLBACK)
# if 0
#   define LIBXSMM_CPUID_ARM_MODEL_FALLBACK
# elif defined(__APPLE__) && defined(__arm64__)
#   include <sys/sysctl.h>
#   define LIBXSMM_CPUID_ARM_MODEL_FALLBACK
# endif
#endif

#if defined(LIBXSMM_PLATFORM_AARCH64)
# if defined(_MSC_VER)
#   pragma warning(push)
#   pragma warning(disable: 4611)
# endif
LIBXSMM_APIVAR_DEFINE(jmp_buf internal_cpuid_arm_jmp_buf);
/* FEAT_DotProd (accessed atomically): 0 unknown, 1 absent, 2 present */
LIBXSMM_APIVAR_DEFINE(int internal_cpuid_arm_dotprod);
/* FEAT_DotProd as reported by the OS (thread-safe, no signal handling): 0 if the OS cannot tell */
LIBXSMM_API_INTERN int internal_cpuid_arm_dotprod_os(void);
LIBXSMM_API_INTERN int internal_cpuid_arm_dotprod_os(void) {
  int result = 0;
# if defined(__APPLE__) && defined(__arm64__)
  int value = 0;
  size_t size = sizeof(value);
  if (0 == sysctlbyname("hw.optional.arm.FEAT_DotProd", &value, &size, NULL, 0)) result = (0 != value) ? 2 : 1;
# elif defined(__linux__)
  result = (0 != (getauxval(AT_HWCAP) & LIBXSMM_CPUID_ARM_HWCAP_ASIMDDP)) ? 2 : 1;
# endif
  return result;
}
LIBXSMM_API_INTERN void internal_cpuid_arm_sigill(int /*signum*/);
LIBXSMM_API_INTERN void internal_cpuid_arm_sigill(int signum) {
  void (*const handler)(int) = signal(signum, internal_cpuid_arm_sigill);
  LIBXSMM_ASSERT(SIGILL == signum);
  if (SIG_ERR != handler) longjmp(internal_cpuid_arm_jmp_buf, 1);
}
LIBXSMM_API_INTERN int libxsmm_cpuid_arm_svcntb(void);
LIBXSMM_API_INTERN int libxsmm_cpuid_arm_svcntb(void) {
  int result = 0;
  if (0 == setjmp(internal_cpuid_arm_jmp_buf)) {
# if (defined(__has_builtin) && __has_builtin(__builtin_sve_svcntb)) && 0
    const uint64_t vlen_bytes = __builtin_sve_svcntb();
    if (0 < vlen_bytes && 256 >= vlen_bytes) result = (int)vlen_bytes;
# elif !defined(_MSC_VER) /* TODO: improve condition */
    register uint64_t vlen_bytes __asm__("x0") = 0;
    __asm__ __volatile__(".byte 0xe0, 0xe3, 0x20, 0x04" /*cntb %0*/ : "=r"(vlen_bytes));
    if (0 < vlen_bytes && 256 >= vlen_bytes) result = (int)vlen_bytes;
# endif
  }
  return result;
}
/* Call late (not upfront) since MIDR_EL1 failure cannot always be trapped. */
LIBXSMM_API_INTERN char libxsmm_cpuid_arm_vendor(void);
LIBXSMM_API_INTERN char libxsmm_cpuid_arm_vendor(void) {
  uint64_t result = 0;
  if (0 == setjmp(internal_cpuid_arm_jmp_buf)) {
    LIBXSMM_ARM_MRS(result, MIDR_EL1);
  }
  return (char)(0xFF & (result >> 24));
}
#endif


LIBXSMM_API unsigned int libxsmm_cpuid_arm_mmla_gemm_pack_b_to_vnnit_on_stack(void)
{
#if defined(LIBXSMM_PLATFORM_X86)
  return 0;
#else
  const char *const l_env_b_vnnit_in_stack = getenv("LIBXSMM_AARCH64_MMLA_GEMM_B_INPUT_PACKING_ON_STACK");
  unsigned int l_b_vnnit_in_stack = 0;
  if ( 0 == l_env_b_vnnit_in_stack ) {
  } else {
    l_b_vnnit_in_stack = atoi(l_env_b_vnnit_in_stack);
  }
  return l_b_vnnit_in_stack;
#endif
}


LIBXSMM_API int libxsmm_cpuid_arm_use_bfdot(void)
{
#if defined(LIBXSMM_PLATFORM_X86)
  return 0;
#else
  const char *const l_env_aarch64_bfdot = getenv("LIBXSMM_AARCH64_USE_BFDOT");
  int result = 0;
  if ( 0 == l_env_aarch64_bfdot ) {
    result = 0;
  } else {
    if ( atoi(l_env_aarch64_bfdot) != 0 ) {
      result = 1;
    }
  }
  return result;
#endif
}

LIBXSMM_API int libxsmm_cpuid_arm_use_i8dot(void)
{
#if defined(LIBXSMM_PLATFORM_X86)
  return 0;
#else
  const char *const l_env_aarch64_i8dot = getenv("LIBXSMM_AARCH64_USE_I8DOT");
  int result = 0;
  if ( 0 == l_env_aarch64_i8dot ) {
    result = 0;
  } else {
    if ( atoi(l_env_aarch64_i8dot) != 0 ) {
      result = 1;
    }
  }
  return result;
#endif
}

LIBXSMM_API_INTERN unsigned int libxsmm_cpuid_arm_midr(void)
{
#if defined(LIBXSMM_PLATFORM_AARCH64) && defined(__linux__)
  /* ~0U: not yet determined */
  static unsigned int midr = ~0U;
  unsigned int result = LIBXSMM_ATOMIC_LOAD(&midr, LIBXSMM_ATOMIC_RELAXED);
  if (~0U == result) {
    uint64_t value = 0;
    /* HWCAP_CPUID: the kernel emulates MIDR_EL1 reads at EL0 */
    if (0 != (getauxval(AT_HWCAP) & (1UL << 11))) {
      LIBXSMM_ARM_MRS(value, MIDR_EL1);
    }
    result = (unsigned int)(0xFFFFFFFF & value);
    LIBXSMM_ATOMIC_STORE(&midr, result, LIBXSMM_ATOMIC_RELAXED);
  }
  return result;
#else
  return 0;
#endif
}

LIBXSMM_API int libxsmm_cpuid_arm_has_dotprod(void)
{
#if defined(LIBXSMM_PLATFORM_AARCH64)
  int state = LIBXSMM_ATOMIC_LOAD(&internal_cpuid_arm_dotprod, LIBXSMM_ATOMIC_SEQ_CST);
  if (0 == state) {
    state = internal_cpuid_arm_dotprod_os();
    if (0 != state) {
      LIBXSMM_ATOMIC_STORE(&internal_cpuid_arm_dotprod, state, LIBXSMM_ATOMIC_SEQ_CST);
    }
    else { /* returns after the one-time CPUID detection has published its features */
      libxsmm_cpuid_arm(NULL);
      state = LIBXSMM_ATOMIC_LOAD(&internal_cpuid_arm_dotprod, LIBXSMM_ATOMIC_SEQ_CST);
    }
  }
  /* unknown (e.g., LIBXSMM_CPUID_ARM_BASELINE without OS support) is not cached and counts as absent */
  return (2 == state) ? 1 : 0;
#else
  return 1; /* generating for another platform: the target is trusted */
#endif
}

LIBXSMM_API int libxsmm_cpuid_arm_m4_use_neon_non_gemm(void){
#if defined(LIBXSMM_PLATFORM_X86)
  return 0;
#else
  const char *const l_env_use_neon = getenv("LIBXSMM_AARCH64_USE_NEON");
  int result = 0;
  if( 0 == l_env_use_neon){
    result = 0;
  } else {
    if( atoi(l_env_use_neon) != 0){
      result = 1;
    }
    }
  return result;
#endif
}

LIBXSMM_API int libxsmm_cpuid_arm(libxsmm_cpuid_info* info)
{
  /* volatile: modified across the setjmp-based feature probes */
  volatile int result = LIBXSMM_TARGET_ARCH_UNKNOWN;
#if defined(LIBXSMM_PLATFORM_AARCH64)
  /* the first caller detects; concurrent callers wait until the result including all features is published */
  static int detected = LIBXSMM_TARGET_ARCH_UNKNOWN, detect_ticket = 0, detect_done = 0;
  libxsmm_cpuid_info cpuid_info;
  size_t model_size = 0;
  LIBXSMM_UNUSED(model_size); /* only read by the register-probe path's MODEL_FALLBACK */
# if !defined(LIBXSMM_CPUID_ARM_MODEL_FALLBACK)
  if (NULL != info)
# endif
  {
    size_t cpuinfo_model_size = sizeof(cpuid_info.model);
    libxsmm_cpuid_model(cpuid_info.model, &cpuinfo_model_size);
    LIBXSMM_ASSERT(0 != cpuinfo_model_size || '\0' == *cpuid_info.model);
    model_size = cpuinfo_model_size;
    cpuid_info.constant_tsc = 1;
  }
  if (0 != LIBXSMM_ATOMIC_LOAD(&detect_done, LIBXSMM_ATOMIC_SEQ_CST)) {
    result = detected;
  }
  else if (1 != LIBXSMM_ATOMIC_ADD_FETCH(&detect_ticket, 1, LIBXSMM_ATOMIC_SEQ_CST)) {
    while (0 == LIBXSMM_ATOMIC_LOAD(&detect_done, LIBXSMM_ATOMIC_SEQ_CST)) { LIBXSMM_SYNC_PAUSE; }
    result = detected;
  }
  else { /* detect features (once) */
# if defined(LIBXSMM_CPUID_ARM_BASELINE)
    result = LIBXSMM_CPUID_ARM_BASELINE;
# elif defined(__APPLE__) && defined(__arm64__)
    int sme_supported = 0;
    size_t size = sizeof(sme_supported);

    if (sysctlbyname("hw.optional.arm.FEAT_SME", &sme_supported, &size, NULL, 0) == 0) {
      if (sme_supported == 1 && libxsmm_cpuid_arm_m4_use_neon_non_gemm() == 0) {
          result = LIBXSMM_AARCH64_APPL_M4;
      } else {
          result = LIBXSMM_AARCH64_APPL_M1;
      }
    } else {
      fprintf(stderr, "LIBXSMM WARNING: Apple CPU detection failed !\n");
    }
# else
    void (*const handler)(int) = signal(SIGILL, internal_cpuid_arm_sigill);
    result = LIBXSMM_AARCH64_V81;
    if (SIG_ERR != handler) {
      uint64_t id_aa64isar1_el1 = 0;
      volatile uint64_t id_aa64isar0_el1 = 0;
      if (0 == setjmp(internal_cpuid_arm_jmp_buf)) {
        LIBXSMM_ARM_MRS(id_aa64isar1_el1, ID_AA64ISAR1_EL1);
      }
      if (0 == setjmp(internal_cpuid_arm_jmp_buf)) {
        LIBXSMM_ARM_MRS(id_aa64isar0_el1, ID_AA64ISAR0_EL1);
      }
      /* DP field: SDOT/UDOT (optional before Armv8.4) */
      LIBXSMM_ATOMIC_STORE(&internal_cpuid_arm_dotprod, (0 != (0xF & (id_aa64isar0_el1 >> 44))) ? 2 : 1, LIBXSMM_ATOMIC_SEQ_CST);
      if (LIBXSMM_AARCH64_V82 <= result
        || /* DPB */ 0 != (0xF & id_aa64isar1_el1))
      {
        volatile uint64_t id_aa64pfr0_el1 = 0;
        volatile int no_access = 0; /* try libxsmm_cpuid_arm_svcntb */
        if (LIBXSMM_AARCH64_V82 > result) result = LIBXSMM_AARCH64_V82;
        if (0 == setjmp(internal_cpuid_arm_jmp_buf)) {
          LIBXSMM_ARM_MRS(id_aa64pfr0_el1, ID_AA64PFR0_EL1);
        }
        else no_access = 1;
        if (0 != (0xF & (id_aa64pfr0_el1 >> 32)) || 0 != no_access) { /* SVE */
          const int vlen_bytes = libxsmm_cpuid_arm_svcntb();
          switch (vlen_bytes) {
            case 16: { /* SVE 256-bit */
              const int sve128 = (1 == (0xF & (id_aa64isar1_el1 >> 44))
                ? LIBXSMM_AARCH64_NEOV2 /* BF16 */
                : LIBXSMM_AARCH64_SVE128);
              if (sve128 > result) result = sve128;
            } break;
            case 32: { /* SVE 256-bit */
              const int sve256 = (1 == (0xF & (id_aa64isar1_el1 >> 44))
                ? LIBXSMM_AARCH64_NEOV1 /* BF16 */
                : LIBXSMM_AARCH64_SVE256);
              if (sve256 > result) result = sve256;
            } break;
#   if defined(LIBXSMM_CPUID_ARM_CNTB_FALLBACK)
            case 0: /* fallback (hack) */
#   endif
            case 64: { /* SVE 512-bit */
              const char vendor = libxsmm_cpuid_arm_vendor();
              if ('F' == vendor) { /* Fujitsu */
                if (LIBXSMM_AARCH64_A64FX > result) {
#   if defined(LIBXSMM_CPUID_ARM_CNTB_FALLBACK)
                  if (0 != libxsmm_verbosity && 0 == vlen_bytes) { /* library code is expected to be mute */
                    fprintf(stderr, "LIBXSMM WARNING: assuming SVE 512-bit vector length!\n");
                  }
#   endif
                  result = LIBXSMM_AARCH64_A64FX;
                }
              }
              else
#   if defined(LIBXSMM_CPUID_ARM_CNTB_FALLBACK)
              if (64 == vlen_bytes)
#   endif
              {
                LIBXSMM_ASSERT(0 == no_access);
                if (LIBXSMM_AARCH64_SVE512 > result) result = LIBXSMM_AARCH64_SVE512;
              }
            } break;
            default: if (0 != libxsmm_verbosity) { /* library code is expected to be mute */
              if (0 != no_access || 0 == vlen_bytes) {
                fprintf(stderr, "LIBXSMM WARNING: cannot determine SVE vector length!\n");
              }
              else {
                fprintf(stderr, "LIBXSMM WARNING: unexpected SVE %i-bit vector length!\n",
                  vlen_bytes * 8);
              }
            }
          }
        }
      }
#   if defined(LIBXSMM_CPUID_ARM_MODEL_FALLBACK)
      else if (0 != model_size) { /* determine CPU based on vendor-string (everything else failed) */
        if (LIBXSMM_AARCH64_APPL_M1 > result && 0 == strncmp("Apple M1", cpuid_info.model, model_size)) {
          result = LIBXSMM_AARCH64_APPL_M1;
        }
      }
#   endif
      /* restore original state */
      signal(SIGILL, handler);
    }
# endif
    detected = result;
    LIBXSMM_ATOMIC_STORE(&detect_done, 1, LIBXSMM_ATOMIC_SEQ_CST);
  }
  if (NULL != info) memcpy(info, &cpuid_info, sizeof(cpuid_info));
#else
# if !defined(NDEBUG)
  static int error_once = 0;
  if (0 != libxsmm_verbosity /* library code is expected to be mute */
    && 1 == LIBXSMM_ATOMIC_ADD_FETCH(&error_once, 1, LIBXSMM_ATOMIC_RELAXED))
  {
    fprintf(stderr, "LIBXSMM WARNING: libxsmm_cpuid_arm called on non-ARM platform!\n");
  }
# endif
  if (NULL != info) memset(info, 0, sizeof(*info));
#endif
  return result;
}

#if defined(LIBXSMM_PLATFORM_AARCH64) && defined(_MSC_VER)
# pragma warning(pop)
#endif
