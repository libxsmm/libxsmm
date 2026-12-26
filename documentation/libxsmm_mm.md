## Matrix Multiplication

### Overview<a name="small-matrix-multiplication-smm"></a>

To perform the dense matrix-matrix multiplication <i>C<sub>m&#8239;x&#8239;n</sub> = alpha &middot; A<sub>m&#8239;x&#8239;k</sub> &middot; B<sub>k&#8239;x&#8239;n</sub> + beta &middot; C<sub>m&#8239;x&#8239;n</sub></i>, the full-blown GEMM interface can be treated with "default arguments" (which is deviating from the BLAS standard, however without compromising the binary compatibility).

```C
libxsmm_?gemm(NULL/*transa*/, NULL/*transb*/,
  &m/*required*/, &n/*required*/, &k/*required*/,
  NULL/*alpha*/, a/*required*/, NULL/*lda*/,
                 b/*required*/, NULL/*ldb*/,
   NULL/*beta*/, c/*required*/, NULL/*ldc*/);
```

For the C interface (with type prefix `s` or `d`), all arguments including m, n, and k are passed by pointer. This is needed for binary compatibility with the original GEMM/BLAS interface.

```C
libxsmm_gemm(NULL/*transa*/, NULL/*transb*/,
  m/*required*/, n/*required*/, k/*required*/,
  NULL/*alpha*/, a/*required*/, NULL/*lda*/,
                 b/*required*/, NULL/*ldb*/,
   NULL/*beta*/, c/*required*/, NULL/*ldc*/);
```

The C++ interface is also supplying overloaded versions where m, n, and k can be passed <span>by&#8209;value</span> (making it clearer that m, n, and k are non-optional arguments).

```FORTRAN
! Dense matrix multiplication (single/double-precision).
CALL libxsmm_?gemm(m=m, n=n, k=k, a=a, b=b, c=c)
! Dense matrix multiplication (generic interface).
CALL libxsmm_gemm(m=m, n=n, k=k, a=a, b=b, c=c)
```

### Problem Size Limits<a name="problem-size-limits"></a>

LIBXSMM targets small matrices and it is the caller's responsibility to tile larger problems. Two hard limits exist for the JIT backend and both are enforced at dispatch-time:

* **Operand extent**: each of the three operands must occupy less than 2 GiB (`lda`&middot;`k`, `ldb`&middot;`n`, and `ldc`&middot;`n` scaled by the respective element size, with `m` and `k` swapped in for a transposed A or B). Memory operands of the generated code carry a signed 32-bit displacement, hence larger operands cannot be expressed.
* **Stack scratch**: some kernels reformat an operand (e.g. a flat A that is converted to VNNI layout) into a buffer carved out of the caller's stack. The required amount grows with `m`&middot;`k`, `k`&middot;`n`, or `m`&middot;`n` and is capped at 2 MB by default. Set `LIBXSMM_GEMM_STACK_SCRATCH_LIMIT` (Bytes, `0` disables the check) to raise the cap if the calling threads have a sufficiently large stack.

A shape that violates either limit is not rejected: the dispatch transparently falls back to the (correct but non-optimized) reference kernel, and `libxsmm_get_kernel_info` reports `is_reference_kernel`. Running with `LIBXSMM_VERBOSE=2` prints the reason. Note that `LIBXSMM_MAX_MNK` only guides the auto-dispatch of the BLAS-style wrappers (`libxsmm_?gemm`) and has no effect on explicitly dispatched kernels such as `libxsmm_dispatch_gemm` or `libxsmm_dispatch_brgemm`.

The operand extent limit applies to the sparse kernels as well: `libxsmm_create_spgemm_csr_areg` (and hence `libxsmm_fsspmdm_create`, which builds on it) requires `ldb`&middot;`k` and `ldc`&middot;`m` to stay below 2 GiB. Oversized shapes no longer yield a kernel that reads and writes outside of the operands; `libxsmm_fsspmdm_create` falls back to its dense kernel instead.

### x86 Register Blocking<a name="x86-register-blocking"></a>

For plain F32/F64 GEMMs (no fused operations, no VNNI or transposed A, no address/offset batch-reduce, compile-time leading dimensions), the JIT chooses the register blocking of SSE3, SSE4.2, AVX, AVX2 (HSW, ADL, SRF), and AVX-512 (256- and 512-bit, SKX up to GNR, NVL, DMR, ACE1, and ACE2) kernels by a per-microarchitecture cost model. The model includes streaming A from L2 when A does not fit into L1; for strided batch-reduce kernels, whose batch count is only known at runtime, it assumes 16 batches. On ACE2_HPC, these GEMMs keep using the FP32/FP64 outer-product kernel. The planner is enabled by default; `LIBXSMM_X86_GEMM_REGBLOCK=0` restores the previous blocking. With the planner, the following K-loop options are enabled by default and can be disabled individually: extra accumulator sets for single-vector AVX-512 tiles (`LIBXSMM_X86_GEMM_RB_ACCK=0`) and prefetching C (`LIBXSMM_X86_GEMM_RB_CPF=0`). Tools to measure and re-tune the planner on other machines are in [samples/xgemm/perf_regression](https://github.com/libxsmm/libxsmm/tree/main/samples/xgemm/perf_regression).

**Numerics of adding C after the K loop**: on x86 (SSE, AVX, AVX2, AVX-512, and AMX tiles, all precisions), like optimized BLAS kernels, the accumulators start at zero and C (beta=1) as well as a fused column bias are added after all products are summed, whereas the previous code accumulated into C. Results can differ in rounding and in the sign of a zero result (e.g., `-0` products added to `C=-0` give `+0`, which also applies to K=0 or a batch count of zero), and a sum of products that overflows (or cancels) before C is added is no longer compensated by C (e.g., F32 with `A=FLT_MAX`, `B=2`, and `C=-FLT_MAX` yields infinity instead of `FLT_MAX`). For low-precision C (BF16, F16, FP8), C is up-converted and added in the accumulator precision before the result is rounded once.

### AArch64 Register Blocking<a name="aarch64-register-blocking"></a>

On AArch64, the JIT chooses the register blocking of the ASIMD (Apple M1/M4, generic Armv8, and the F32/F64 kernels of Neoverse V2), SVE128, SVE256, and SVE512 GEMM kernels by a per-core cost model (Apple M1/M4, Neoverse V2, Neoverse V1; SVE512 uses the SVE256 model). It covers F32/F64, BF16 with BFDOT or BFMMLA, and int8 with SDOT/UDOT/USDOT or SMMLA (VNNI-formatted A), for kernels without fused operations, transposed A or B, VNNI-formatted B, or address batch-reduce. As on x86, the plan consists of up to two M strips, each with its own (equalized) N blocking; the model also accounts for A streamed from L2 and for B re-read from L2 by several M tiles. With the planner, the SVE and the ASIMD int8 kernels compute the addresses of B (and A) without a chain of pointer increments, and the SVE BFMMLA/SMMLA kernels use a packed register map that allows up to 14 columns. The planner is enabled by default; `LIBXSMM_AARCH64_GEMM_REGBLOCK=0` restores the previous blocking and code. `LIBXSMM_AARCH64_GEMM_RB_PLAN=<rows>x<n>[,<n2>]` forces a plan (calibration), and `LIBXSMM_AARCH64_GEMM_RB_VERBOSE=1` prints the plan of every kernel.

### Manual Code Dispatch

Successively calling a kernel (i.e., multiple times) allows for amortizing the cost of the code dispatch. Moreover, to customize the dispatch mechanism, one can rely on the following interface.

```C
/** Call dispatched (*function_ptr)(a, b, c [, pa, pb, pc]). */
libxsmm_[s|d]mmfunction libxsmm_[type-prefix]mmdispatch(
  libxsmm_blasint m, libxsmm_blasint n, libxsmm_blasint k,
  /** NULL: tight fit (m) */ const libxsmm_blasint* lda,
  /** NULL: tight fit (k) */ const libxsmm_blasint* ldb,
  /** NULL: tight fit (m) */ const libxsmm_blasint* ldc,
  /** NULL: LIBXSMM_ALPHA */ const type* alpha,
  /** NULL: LIBXSMM_BETA  */ const type* beta,
  /** NULL: LIBXSMM_FLAGS */ const int* flags,
  /** NULL: LIBXSMM_PREFETCH_NONE (not LIBXSMM_PREFETCH!) */
  const int* prefetch);
```

Overloaded function signatures are provided and allow to omit arguments (C++ and FORTRAN), which are then derived from the [configurable defaults](https://github.com/libxsmm/libxsmm/blob/main/include/libxsmm_config.h). In C++, `libxsmm_mmfunction<type>` can be used to instantiate a functor rather than making a distinction between numeric types per type-prefix. For lower precision GEMMs, `libxsmm_mmfunction<itype,otype=itype>` optionally takes a second type (output type).

```C
/* generates or dispatches the code specialization */
libxsmm_mmfunction<T> xmm(m, n, k);
if (xmm) { /* JIT'ted code */
  /* can be parallelized per, e.g., OpenMP */
  for (int i = 0; i < n; ++i) {
    xmm(a+i*asize, b+i*bsize, c+i*csize);
  }
}
```

Similarly in FORTRAN (see [samples/utilities/smmbench/smm.f](https://github.com/libxsmm/libxsmm/blob/main/samples/utilities/smmbench/smm.f)), a generic interface (`libxsmm_mmdispatch`) can be used to dispatch a `LIBXSMM_?MMFUNCTION`. The handle encapsulated by such a `LIBXSMM_?MMFUNCTION` can be called per `libxsmm_call`. Beside of dispatching code, one can also call statically generated kernels (e.g., `libxsmm_dmm_4_4_4`) by using the prototype functions included with the FORTRAN and C/C++ interface. Prototypes are present whenever static code was requested at compile-time of the library (e.g. per `make MNK="1 2 3 4 5"`).

```FORTRAN
TYPE(LIBXSMM_DMMFUNCTION) :: xmm
CALL libxsmm_dispatch(xmm, m, n, k)
IF (libxsmm_available(xmm)) THEN
  DO i = LBOUND(c, 3), UBOUND(c, 3) ! consider OpenMP
    CALL libxsmm_dmmcall(xmm, a(:,:,i), b(:,:,i), c(:,:,i))
  END DO
END IF
```

### Batched Multiplication

In case of batched SMMs, it can be beneficial to supply "next locations" such that the upcoming operands are prefetched ahead of time. Such a location would be the address of the next matrix to be multiplied (and not any of the floating-point elements within the "current" matrix-operand). The "prefetch strategy" is requested at dispatch-time of a kernel. A [strategy](libxsmm_be.md#prefetch-strategy) other than `LIBXSMM_PREFETCH_NONE` turns the signature of a JIT'ted kernel into a function with six arguments (`a,b,c, pa,pb,pc` instead of `a,b,c`). To defer the decision about the strategy to a CPUID-based mechanism, one can choose `LIBXSMM_PREFETCH_AUTO`.

```C
int prefetch = LIBXSMM_PREFETCH_AUTO;
int flags = 0; /* LIBXSMM_FLAGS */
libxsmm_dmmfunction xmm = NULL;
double alpha = 1, beta = 0;
xmm = libxsmm_dmmdispatch(23/*m*/, 23/*n*/, 23/*k*/,
  NULL/*lda*/, NULL/*ldb*/, NULL/*ldc*/,
  &alpha, &beta, &flags, &prefetch);
```

Above, pointer-arguments of `libxsmm_dmmdispatch` can be NULL (or OPTIONAL in FORTRAN): for LDx this means a "tight" leading dimension, alpha, beta, and flags are given by a [default value](https://github.com/libxsmm/libxsmm/blob/main/include/libxsmm_config.h) (which is selected at compile-time), and for the prefetch strategy a NULL-argument refers to "no prefetch" (which is equivalent to an explicit `LIBXSMM_PREFETCH_NONE`). By design, the prefetch strategy can be changed at runtime (as soon as valid next-locations are used) without changing the call-site (kernel-signature with six arguments).

<a name="implicit-batches"></a>

```C
if (0 < n) { /* check that n is at least 1 */
# pragma parallel omp private(i)
  for (i = 0; i < (n - 1); ++i) {
    const double *const ai = a + i * asize;
    const double *const bi = b + i * bsize;
    double *const ci = c + i * csize;
    xmm(ai, bi, ci, ai + asize, bi + bsize, ci + csize);
  }
  xmm(a + (n - 1) * asize, b + (n - 1) * bsize, c + (n - 1) * csize,
  /* pseudo prefetch for last element of batch (avoids page fault) */
      a + (n - 1) * asize, b + (n - 1) * bsize, c + (n - 1) * csize);
}
```

To process a batch of matrix multiplications and to prefetch the operands of the next multiplication ahead of time, the code presented in the [Overview](#overview) section may be modified as shown above. The last multiplication is peeled from the main batch to avoid prefetching out-of-bounds (OOB). Prefetching from an invalid address does not trap an exception, but an (unnecessary) page fault can be avoided.

### User-Data Dispatch

It can be desired to dispatch user-defined data, i.e., to query a value based on a key. This functionality can be used to, e.g., dispatch multiple kernels in one step if a code location relies on multiple kernels. This way, one can pay the cost of dispatch one time per task rather than according to the number of JIT-kernels used by this task. This functionality is detailed in the section about [Service Functions](libxsmm_aux.md#user-data-dispatch).

