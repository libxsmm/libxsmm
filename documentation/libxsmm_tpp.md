## Tensor Processing Primitives

### Overview

LIBXSMM Application Programming Interface (API) delivers functionality conceptionally in two steps, i.e., "dispatch", which JIT-compiles a kernel by selecting the optimal placement of instructions for a particular set of operands and returns a function pointer, and "invoke", which calls that function pointer with the actual operands.

The basic pattern is:
```
// Get the shape of the operands to build the right operand
op_shape = libxsmm_create_<op>_shape(matrix dimensions, leading dimensions, data types);

// Define a new kernel
libxsmm_xsmmfunction kernel = {NULL};

// Dispatch (JIT compile or retrieve the previously compiled function)
kernel.<op> = libxsmm_dispatch_<op>(op_shape, FLAGS);

// Prepare the execution parameters
libxsmm_<op>_param op_param;
op_param.?.? = op parameters

// Call the kernel
kernel.<op>(&op_param);
```

The `<op>` pattern is different, depending on the operation group you want to call.

There are four operation groups:

* `meltw_unary`: For element-wise operations with a single input and a single output (ex. ReLU).
* `melw_binary`: For element-wise operations with two inputs and a single output (ex. Add, Sub).
* `meltw_ternary`: For element-wise operations with three inputs and a single output (ex. ??).
* `gemm` or `brgemm`: For matrix multiplication operations with three inputs and a single output (ex. GEMM, BRGEMM).

In any of those operations:

* The output can alias with one of the inputs (ex. accumulation, in-place operations).
* If one input has a lower rank than the other, and the dimensions are compatible, a broadcast is performed before the operation.
* If one input has a smaller type (of the same family) than the other, a (safe) type promotion is performed before the operation.

**Approximate math**: by default, TPPs and matrix equations may use fast approximations, e.g., hardware reciprocal and reciprocal square-root estimates (with a Newton step where the estimate alone is too coarse) or a low-order polynomial for the exponential function. Setting the environment variable `LIBXSMM_FAST_MATH_OFF=1` disables these approximations on all platforms: reciprocal, (reciprocal) square-root use IEEE division and square-root instructions, and the most accurate available exponential is used. The setting is evaluated when a kernel is generated (JIT).

### Unary Operations

```
libxsmm_meltw_unary_shape libxsmm_create_meltw_unary_shape( const libxsmm_blasint m, const libxsmm_blasint n,
                                                                          const libxsmm_blasint ldi, const libxsmm_blasint ldo,
                                                                          const libxsmm_datatype in0_type, const libxsmm_datatype out_type, const libxsmm_datatype comp_type );

libxsmm_meltwfunction_unary libxsmm_dispatch_meltw_unary( const libxsmm_meltw_unary_type unary_type, const libxsmm_meltw_unary_shape unary_shape, const libxsmm_bitfield unary_flags );
```

Pure data-movement TPPs (all `LIBXSMM_MELTW_TYPE_UNARY_TRANSFORM_*`, `GATHER`, `SCATTER`, and `IDENTITY`/`REPLICATE_COL_VAR` with `in0_type == out_type`) perform no computation: `comp_type` can be `LIBXSMM_DATATYPE_IMPLICIT`. Transforms, gather and scatter only depend on the element width, i.e., the same kernel is used for any signed, unsigned or floating-point type of equal width (`in0_type` and `out_type` must be the same type, signedness aside).

### Binary Operations

```
libxsmm_meltw_binary_shape libxsmm_create_meltw_binary_shape( const libxsmm_blasint m, const libxsmm_blasint n,
                                                                            const libxsmm_blasint ldi, const libxsmm_blasint ldi2, const libxsmm_blasint ldo,
                                                                            const libxsmm_datatype in0_type, const libxsmm_datatype in1_type, const libxsmm_datatype out_type, const libxsmm_datatype comp_type );
libxsmm_meltwfunction_binary libxsmm_dispatch_meltw_binary( const libxsmm_meltw_binary_type binary_type, const libxsmm_meltw_binary_shape binary_shape, const libxsmm_bitfield binary_flags );
```

### Ternary Operations

```
libxsmm_meltw_ternary_shape libxsmm_create_meltw_ternary_shape( const libxsmm_blasint m, const libxsmm_blasint n,
                                                                              const libxsmm_blasint ldi, const libxsmm_blasint ldi2, const libxsmm_blasint ldi3, const libxsmm_blasint ldo,
                                                                              const libxsmm_datatype in0_type, const libxsmm_datatype in1_type, const libxsmm_datatype in2_type, const libxsmm_datatype out_type, const libxsmm_datatype comp_  type );

libxsmm_meltwfunction_ternary libxsmm_dispatch_meltw_ternary( const libxsmm_meltw_ternary_type ternary_type, const libxsmm_meltw_ternary_shape ternary_shape, const libxsmm_bitfield ternary_flags );
```

### GEMM Operations

```
libxsmm_gemm_shape libxsmm_create_gemm_shape( const libxsmm_blasint m, const libxsmm_blasint n, const libxsmm_blasint k,
                                                            const libxsmm_blasint lda, const libxsmm_blasint ldb, const libxsmm_blasint ldc,
                                                            const libxsmm_datatype a_in_type, const libxsmm_datatype b_in_type, const libxsmm_datatype out_type, const libxsmm_datatype comp_type );

  /** Query or JIT-generate SMM-kernel general mixed precision options and batch reduce; returns NULL if it does not exist or if JIT is not supported */
  libxsmm_gemmfunction libxsmm_dispatch_gemm( const libxsmm_gemm_shape gemm_shape, const libxsmm_bitfield gemm_flags,
                                                          const libxsmm_bitfield prefetch_flags );
  /** Query or JIT-generate BRGEMM-kernel general mixed precision options and batch reduce; returns NULL if it does not exist or if JIT is not supported */
  libxsmm_gemmfunction libxsmm_dispatch_brgemm( const libxsmm_gemm_shape gemm_shape, const libxsmm_bitfield gemm_flags,
                                                            const libxsmm_bitfield prefetch_flags, const libxsmm_gemm_batch_reduce_config brgemm_config );
  /** Query or JIT-generate BRGEMM-kernel with fusion, general mixed precision options and batch reduce; returns NULL if it does not exist or if JIT is not supported */
  libxsmm_gemmfunction_ext libxsmm_dispatch_brgemm_ext( const libxsmm_gemm_shape gemm_shape, const libxsmm_bitfield gemm_flags,
                                                                    const libxsmm_bitfield prefetch_flags, const libxsmm_gemm_batch_reduce_config brgemm_config,
                                                                    const libxsmm_gemm_ext_unary_argops unary_argops, const libxsmm_gemm_ext_binary_postops binary_postops );
```

For a fused ReLU bitmask, `ldcp` is in bits, a multiple of 16, and at least M. With `store_cp` (for the backward pass), C keeps the result before the activation and the activation is written to Cp (`c.secondary`, same type and leading dimension as C); this applies to ReLU without bitmask and to sigmoid with an F32, F16, BF16, BF8, or HF8 C (F32 C only for I8 A and B) (ReLU with bitmask stores the activation into C and the bitmask into `c.secondary`). Inverse ReLU (`LIBXSMM_MELTW_TYPE_UNARY_RELU_INV`) is not supported as a fused epilogue; apply it as a separate unary TPP after the GEMM. A VNNI C (`LIBXSMM_GEMM_FLAG_VNNI_C`) cannot be combined with an activation, and BF16 A and B cannot be combined with an F16 bias. Unsupported fusions make `libxsmm_dispatch_brgemm_ext` return NULL.

With an F16 B (and an F16, I8, BF8, or I4 A), the accumulation depends on the target: `comp_type` IMPLICIT means F16 on SPR and later and F32 otherwise, and ACE or AMX tiles accumulate in F32 even for an F16 `comp_type`. `libxsmm_generator_gemm_f16_acc` returns the accumulation of a descriptor for a target (F32, F16 rounded per step via F32, or a fused F16 multiply-add), and the reference GEMM (fallback) computes the same. The reference adds beta*C and the bias D (column broadcast or full matrix, of type `d_in_type`) to the products in F32, then applies the activation, and rounds once to the type of C.
