#!/usr/bin/env bash

HERE=$(cd "$(dirname "$0")" && pwd -P)

if [[ -z "${SSIZE}" ]]; then
  SAMPLESIZE=10
else
  SAMPLESIZE=${SSIZE}
fi

TMPFILE=$(mktemp)
trap 'rm ${TMPFILE}' EXIT

PREC=PRECDESC

for BINARY_POSTOP in 0 1; do
  for UNARY_POSTOP in 0 1 2 3; do
    for LD in 'eqld' 'gtld' 'dyneqld' 'dyngtld'; do
      for AVNNI in 0 1; do
        for BVNNI in 0 1; do
          for CVNNI in 0 1; do
            for TRA in 0 1; do
              for TRB in 0 1; do
                for STACK in 0; do
                  # check if the current experiment has eltwise fusion
                  NOFUSION=0
                  MSTART=1
                  NSTART=1
                  KSTART=1
                  MSTEP=1
                  NSTEP=1
                  KSTEP=1

                  if [[ -z "${SSIZE}" ]]; then
                    SAMPLESIZE=10
                  else
                    SAMPLESIZE=${SSIZE}
                  fi

                  if [ "$PREC" == 'U4_U8_I32_I32' ] ; then
                    SAMPLESIZE=10
                  fi

                  if [ "$PREC" == 'I2_U8_I32_I32' ] ; then
                    SAMPLESIZE=10
                  fi

                  if [ "$PREC" == 'I2_I8_I32_I32' ] ; then
                    SAMPLESIZE=10
                  fi

                  if [ "$PREC" == 'I1_U8_I32_I32' ] ; then
                    SAMPLESIZE=10
                  fi

                  if [ "$PREC" == 'I1_I8_I32_I32' ] ; then
                    SAMPLESIZE=10
                  fi

                  #split PREC string into 4 variables


                  if [[ ("$BINARY_POSTOP" == '0'  &&  "$UNARY_POSTOP" == '0') ]]; then
                    NOFUSION=1
                  fi

                  # TODO for now we are skipping several cases for dynld as we don't even handle them in reference code
                  if [[ ("$LD" == 'dyneqld' || "$LD" == 'dyngtld') ]] ; then
                    if [ "$NOFUSION" == '0' ] ; then
                      continue
                    fi
                    if [ "$CVNNI" == '1' ] ; then
                      continue
                    fi
                  fi

                  # TODO: all the "continue" ifs should be handled by allow list outside of this script
                  # TODO fix BVNNI supprt in the script
                  if [ "$BVNNI" == '1' ] ; then
                    continue
                  fi
                  if [[ ("$AVNNI" == '1' || "$BVNNI" = '1') && ("$TRA" == '1' || "$TRB" == '1') ]] ; then
                    continue;
                  fi

                  # some precision don't support fusion at all
                  if [[ ( "$PREC" == 'F64_F64_F64_F64' || "$PREC" == 'I16_I16_I32_I32' || "$PREC" == 'U8_I8_I32_I32' || "$PREC" == 'I8_U8_I32_I32' || "$PREC" == 'U8_U8_I32_I32' || "$PREC" == 'I8_I8_I32_I32' || "$PREC" == 'U8_I8_I32_F32' || "$PREC" == 'I8_U8_I32_F32' || "$PREC" == 'U8_U8_I32_F32' || "$PREC" == 'I8_I8_I32_F32' || "$PREC" == 'F16_F16_IMPLICIT_F16' || "$PREC" == 'I8_F16_IMPLICIT_F16' || "$PREC" == 'F16_F16_F16_F16' || "$PREC" == 'I8_F16_F16_F16' || "$PREC" == 'I8_F16_F32_F16' || "$PREC" == 'F16_F16_IMPLICIT_F32' || "$PREC" == 'I8_F16_IMPLICIT_F32' || "$PREC" == 'F16_F16_F16_F32' || "$PREC" == 'I8_F16_F16_F32'  || "$PREC" == 'I8_F16_F32_F32' || "$PREC" == 'I8_BF16_F32_F32' || "$PREC" == 'I8_BF16_F32_BF16' || "$PREC" == 'BF8_F16_IMPLICIT_F16' || "$PREC" == 'BF8_F16_F32_F16' || "$PREC" == 'BF8_F16_F16_F16' || "$PREC" == 'BF8_F16_IMPLICIT_F32' || "$PREC" == 'BF8_F16_F16_F32' || "$PREC" == 'BF8_F16_F32_F32' || "$PREC" == 'I4_F16_IMPLICIT_F16' || "$PREC" == 'I4_F16_F32_F16' || "$PREC" == 'I4_F16_F16_F16' || "$PREC" == 'U4_U8_I32_I32' || "$PREC" == 'I2_U8_I32_I32' || "$PREC" == 'I2_I8_I32_I32' || "$PREC" == 'I1_U8_I32_I32' || "$PREC" == 'I1_I8_I32_I32' || "$PREC" == 'I4_F16_IMPLICIT_F32' || "$PREC" == 'I4_F16_F16_F32' || "$PREC" == 'I4_F16_F32_F32' || "$PREC" == 'U4_F16_IMPLICIT_F16' || "$PREC" == 'U4_F16_F32_F16' || "$PREC" == 'U4_F16_F16_F16' || "$PREC" == 'U4_F16_IMPLICIT_F32' || "$PREC" == 'U4_F16_F16_F32' || "$PREC" == 'U4_F16_F32_F32' || "$PREC" == 'U8_F16_F16_F16' || "$PREC" == 'U8_F16_F32_F16' || "$PREC" == 'U8_F16_IMPLICIT_F32' || "$PREC" == 'U8_F16_F16_F32' || "$PREC" == 'U8_F16_F32_F32' || "$PREC" == 'U8_BF16_F32_F32' || "$PREC" == 'U8_BF16_F32_BF16' || "$PREC" == 'U8_F16_IMPLICIT_F16' || "$PREC" == 'BF8_BF16_F32_F32' || "$PREC" == 'BF8_BF16_F32_BF16' || "$PREC" == 'HF8_BF16_F32_F32' || "$PREC" == 'HF8_BF16_F32_BF16' || "$PREC" == 'MXFP4_BF16_F32_F32' || "$PREC" == 'MXFP4_BF16_F32_BF16' || "$PREC" == 'NVFP4_BF16_F32_F32' || "$PREC" == 'NVFP4_BF16_F32_BF16' || "$PREC" == 'MXHF8_BF16_F32_F32' || "$PREC" == 'MXHF8_BF16_F32_BF16' || "$PREC" == 'MXFP4_I8_I32_F32' || "$PREC" == 'MXFP4_I8_I32_BF16' || "$PREC" == 'MXFP4_F32_F32_F32') && ( "$NOFUSION" == '0' ) ]] ; then
                    continue
                  fi

                  # we only test storing in VNNI layout when there is no other fusion
                  if [[ ("$BINARY_POSTOP" != '0'  ||  "$UNARY_POSTOP" != '0') && ( "$CVNNI" == '1') ]]; then
                    continue
                  fi

                  # loading A in VNNI layout is only supported/makes sense for select precision
                  if [[ ("$PREC" == 'F64_F64_F64_F64' || "$PREC" == 'F32_F32_F32_F32' || "$PREC" == 'BF32_BF32_F32_F32' || "$PREC" == 'F16_F16_IMPLICIT_F16' || "$PREC" == 'I8_F16_IMPLICIT_F16' || "$PREC" == 'F16_F16_F16_F16' || "$PREC" == 'I8_F16_F16_F16' || "$PREC" == 'I8_F16_F32_F16' || "$PREC" == 'F16_F16_IMPLICIT_F32' || "$PREC" == 'I8_F16_IMPLICIT_F32' || "$PREC" == 'F16_F16_F16_F32' || "$PREC" == 'I8_F16_F16_F32'  || "$PREC" == 'I8_F16_F32_F32' || "$PREC" == 'I8_BF16_F32_F32' || "$PREC" == 'I8_BF16_F32_BF16' || "$PREC" == 'BF8_F16_IMPLICIT_F16' || "$PREC" == 'BF8_F16_F16_F16' || "$PREC" == 'BF8_F16_IMPLICIT_F32' || "$PREC" == 'BF8_F16_F16_F32' || "$PREC" == 'I4_F16_IMPLICIT_F16' || "$PREC" == 'I4_F16_F32_F16' || "$PREC" == 'I4_F16_F16_F16' || "$PREC" == 'I4_F16_IMPLICIT_F32' || "$PREC" == 'I4_F16_F16_F32' || "$PREC" == 'I4_F16_F32_F32' || "$PREC" == 'U4_F16_IMPLICIT_F16' || "$PREC" == 'U4_F16_F32_F16' || "$PREC" == 'U4_F16_F16_F16' || "$PREC" == 'U4_F16_IMPLICIT_F32' || "$PREC" == 'U4_F16_F16_F32' || "$PREC" == 'U4_F16_F32_F32' || "$PREC" == 'U8_F16_F16_F16' || "$PREC" == 'U8_F16_F32_F16' || "$PREC" == 'U8_F16_IMPLICIT_F32' || "$PREC" == 'U8_F16_F16_F32' || "$PREC" == 'U8_F16_F32_F32' || "$PREC" == 'U8_BF16_F32_F32' || "$PREC" == 'U8_BF16_F32_BF16' || "$PREC" == 'U8_F16_IMPLICIT_F16' ) && ( "$AVNNI" == '1' ) ]]; then
                    continue
                  fi

                  if [[ ("$PREC" == 'BF8_F16_F32_F16' || "$PREC" == 'BF8_F16_F32_F32') && ( "$AVNNI" == '1' ) && ( "$TRB" == '1' ) ]]; then
                    continue
                  fi

                  # loading B in VNNI layout is only supported/makes sense for select precision
                  if [[ ("$PREC" == 'F64_F64_F64_F64' || "$PREC" == 'F32_F32_F32_F32' || "$PREC" == 'BF32_BF32_F32_F32' || "$PREC" == 'I16_I16_I32_I32' || "$PREC" == 'U8_I8_I32_I32' || "$PREC" == 'I8_U8_I32_I32' || "$PREC" == 'U8_U8_I32_I32' || "$PREC" == 'I8_I8_I32_I32' || "$PREC" == 'U8_I8_I32_F32' || "$PREC" == 'I8_U8_I32_F32' || "$PREC" == 'U8_U8_I32_F32' || "$PREC" == 'I8_I8_I32_F32' || "$PREC" == 'BF8_BF8_F32_F32' || "$PREC" == 'BF8_BF8_F32_BF8' || "$PREC" == 'HF8_HF8_F32_F32' || "$PREC" == 'HF8_HF8_F32_HF8' || "$PREC" == 'BF8_HF8_F32_F32' || "$PREC" == 'HF8_BF8_F32_F32' || "$PREC" == 'BF8_HF8_F32_BF8' || "$PREC" == 'HF8_BF8_F32_HF8' || "$PREC" == 'BF8_HF8_F32_HF8' || "$PREC" == 'HF8_BF8_F32_BF8' || "$PREC" == 'F16_F16_IMPLICIT_F16' || "$PREC" == 'I8_F16_IMPLICIT_F16' || "$PREC" == 'F16_F16_F16_F16' || "$PREC" == 'I8_F16_F16_F16' || "$PREC" == 'F16_F16_F32_F16' || "$PREC" == 'I8_F16_F32_F16' || "$PREC" == 'F16_F16_IMPLICIT_F32' || "$PREC" == 'I8_F16_IMPLICIT_F32' || "$PREC" == 'F16_F16_F16_F32' || "$PREC" == 'I8_F16_F16_F32' || "$PREC" == 'F16_F16_F32_F32' || "$PREC" == 'I8_F16_F32_F32'|| "$PREC" == 'I8_BF16_F32_F32' || "$PREC" == 'I8_BF16_F32_BF16' || "$PREC" == 'BF8_F16_IMPLICIT_F16' || "$PREC" == 'BF8_F16_F32_F16' || "$PREC" == 'BF8_F16_F16_F16' || "$PREC" == 'BF8_F16_IMPLICIT_F32' || "$PREC" == 'BF8_F16_F16_F32' || "$PREC" == 'BF8_F16_F32_F32' || "$PREC" == 'I4_F16_IMPLICIT_F16' || "$PREC" == 'I4_F16_F32_F16' || "$PREC" == 'I4_F16_F16_F16' || "$PREC" == 'I4_F16_IMPLICIT_F32' || "$PREC" == 'U4_U8_I32_I32' || "$PREC" == 'I2_U8_I32_I32' || "$PREC" == 'I2_I8_I32_I32' || "$PREC" == 'I1_U8_I32_I32' || "$PREC" == 'I1_I8_I32_I32' || "$PREC" == 'I4_F16_F16_F32' || "$PREC" == 'I4_F16_F32_F32' || "$PREC" == 'U4_F16_IMPLICIT_F16' || "$PREC" == 'U4_F16_F32_F16' || "$PREC" == 'U4_F16_F16_F16' || "$PREC" == 'U4_F16_IMPLICIT_F32' || "$PREC" == 'U4_F16_F16_F32' || "$PREC" == 'U4_F16_F32_F32' || "$PREC" == 'U8_F16_F16_F16' || "$PREC" == 'U8_F16_F32_F16' || "$PREC" == 'U8_F16_IMPLICIT_F32' || "$PREC" == 'U8_F16_F16_F32' || "$PREC" == 'U8_F16_F32_F32' || "$PREC" == 'U8_BF16_F32_F32' || "$PREC" == 'U8_BF16_F32_BF16' || "$PREC" == 'U8_F16_IMPLICIT_F16' || "$PREC" == 'BF8_BF16_F32_F32' || "$PREC" == 'BF8_BF16_F32_BF16' || "$PREC" == 'HF8_BF16_F32_F32' || "$PREC" == 'HF8_BF16_F32_BF16' || "$PREC" == 'MXFP4_BF16_F32_F32' || "$PREC" == 'MXFP4_BF16_F32_BF16' || "$PREC" == 'NVFP4_BF16_F32_F32' || "$PREC" == 'NVFP4_BF16_F32_BF16' || "$PREC" == 'MXHF8_BF16_F32_F32' || "$PREC" == 'MXHF8_BF16_F32_BF16' || "$PREC" == 'MXFP4_I8_I32_F32' || "$PREC" == 'MXFP4_I8_I32_BF16' || "$PREC" == 'MXFP4_F32_F32_F32') && ( "$BVNNI" == '1' ) ]]; then
                    continue
                  fi

                  # loading A in VNNI layout is mandatory for select precision
                  if [[ ("$PREC" == 'U8_U8_I32_I32' || "$PREC" == 'I8_I8_I32_I32' || "$PREC" == 'U8_I8_I32_F32' || "$PREC" == 'I8_U8_I32_F32' || "$PREC" == 'U8_U8_I32_F32' || "$PREC" == 'I8_I8_I32_F32' || "$PREC" == 'U4_U8_I32_I32' || "$PREC" == 'I2_U8_I32_I32' || "$PREC" == 'I2_I8_I32_I32' || "$PREC" == 'I1_U8_I32_I32' || "$PREC" == 'I1_I8_I32_I32') && ( "$AVNNI" == '0' ) ]]; then
                    continue
                  fi

                  # loading A in VNNI layout is mandatory for select precision
                  if [[ ( "$PREC" == 'BF8_BF16_F32_F32' || "$PREC" == 'BF8_BF16_F32_BF16' || "$PREC" == 'HF8_BF16_F32_F32' || "$PREC" == 'HF8_BF16_F32_BF16' || "$PREC" == 'MXFP4_BF16_F32_F32' || "$PREC" == 'MXFP4_BF16_F32_BF16' || "$PREC" == 'NVFP4_BF16_F32_F32' || "$PREC" == 'NVFP4_BF16_F32_BF16' || "$PREC" == 'MXHF8_BF16_F32_F32' || "$PREC" == 'MXHF8_BF16_F32_BF16' || "$PREC" == 'MXFP4_I8_I32_F32' || "$PREC" == 'MXFP4_I8_I32_BF16' || "$PREC" == 'MXFP4_F32_F32_F32' || "$PREC" == 'MXBF8_MXBF8_F32_F32' || "$PREC" == 'MXHF8_MXHF8_F32_F32' || "$PREC" == 'MXBF8_MXHF8_F32_F32' || "$PREC" == 'MXHF8_MXBF8_F32_F32' || "$PREC" == 'MXBF6_MXBF6_F32_F32' || "$PREC" == 'MXHF6_MXHF6_F32_F32' || "$PREC" == 'MXBF6_MXHF6_F32_F32' || "$PREC" == 'MXHF6_MXBF6_F32_F32' || "$PREC" == 'MXINT8_MXINT8_F32_F32' || "$PREC" == 'MXFP4_MXFP4_F32_F32' || "$PREC" == 'MXBF8_MXBF8_F32_MXBF8' || "$PREC" == 'MXFP4_MXFP4_F32_MXFP4' || "$PREC" == 'NVFP4_NVFP4_F32_F32' || "$PREC" == 'FMXFP4_FMXFP4_F32_F32' || "$PREC" == 'MXINT4_MXINT4_F32_F32' || "$PREC" == 'MXINT4_MXUINT4_F32_F32' || "$PREC" == 'MXUINT4_MXINT4_F32_F32' || "$PREC" == 'MXUINT4_MXUINT4_F32_F32' || "$PREC" == 'FMXINT4_FMXINT4_F32_F32' || "$PREC" == 'FMXINT4_FMXUINT4_F32_F32' || "$PREC" == 'FMXUINT4_FMXINT4_F32_F32' || "$PREC" == 'FMXUINT4_FMXUINT4_F32_F32' || "$PREC" == 'MXINT8_MXUINT8_F32_F32' || "$PREC" == 'MXUINT8_MXINT8_F32_F32' || "$PREC" == 'MXUINT8_MXUINT8_F32_F32' ) && ( "$AVNNI" == '0' ) ]]; then
                    continue
                  fi


                  # storing in VNNI layout is only supported/makes sense for select precision
                  if [[ ("$PREC" == 'F64_F64_F64_F64' || "$PREC" == 'F32_F32_F32_F32' || "$PREC" == 'BF32_BF32_F32_F32' || "$PREC" == 'BF16_BF16_F32_F32' || "$PREC" == 'I16_I16_I32_I32' || "$PREC" == 'U8_I8_I32_I32' || "$PREC" == 'I8_U8_I32_I32' || "$PREC" == 'U8_U8_I32_I32' || "$PREC" == 'I8_I8_I32_I32' || "$PREC" == 'U8_I8_I32_F32' || "$PREC" == 'I8_U8_I32_F32' || "$PREC" == 'U8_U8_I32_F32' || "$PREC" == 'I8_I8_I32_F32' || "$PREC" == 'F16_F16_IMPLICIT_F16' || "$PREC" == 'I8_F16_IMPLICIT_F16' || "$PREC" == 'F16_F16_F16_F16' || "$PREC" == 'I8_F16_F16_F16' || "$PREC" == 'I8_F16_F32_F16' || "$PREC" == 'F16_F16_IMPLICIT_F32' || "$PREC" == 'I8_F16_IMPLICIT_F32' || "$PREC" == 'F16_F16_F16_F32' || "$PREC" == 'I8_F16_F16_F32' || "$PREC" == 'F16_F16_F32_F32' || "$PREC" == 'I8_F16_F32_F32' || "$PREC" == 'I8_BF16_F32_F32' || "$PREC" == 'I8_BF16_F32_BF16' || "$PREC" == 'BF8_F16_IMPLICIT_F16' || "$PREC" == 'BF8_F16_F32_F16' || "$PREC" == 'BF8_F16_F16_F16' || "$PREC" == 'BF8_F16_IMPLICIT_F32' || "$PREC" == 'BF8_F16_F16_F32' || "$PREC" == 'BF8_F16_F32_F32' || "$PREC" == 'I4_F16_IMPLICIT_F16' || "$PREC" == 'I4_F16_F32_F16' || "$PREC" == 'I4_F16_F16_F16' || "$PREC" == 'I4_F16_IMPLICIT_F32' || "$PREC" == 'I4_F16_F16_F32' || "$PREC" == 'I4_F16_F32_F32' || "$PREC" == 'U4_U8_I32_I32' || "$PREC" == 'I2_U8_I32_I32' || "$PREC" == 'I2_I8_I32_I32' || "$PREC" == 'I1_U8_I32_I32' || "$PREC" == 'I1_I8_I32_I32' || "$PREC" == 'U4_F16_IMPLICIT_F16' || "$PREC" == 'U4_F16_F32_F16' || "$PREC" == 'U4_F16_F16_F16' || "$PREC" == 'U4_F16_IMPLICIT_F32' || "$PREC" == 'U4_F16_F16_F32' || "$PREC" == 'U4_F16_F32_F32' || "$PREC" == 'U8_F16_F16_F16' || "$PREC" == 'U8_F16_F32_F16' || "$PREC" == 'U8_F16_IMPLICIT_F32' || "$PREC" == 'U8_F16_F16_F32' || "$PREC" == 'U8_F16_F32_F32' || "$PREC" == 'U8_BF16_F32_F32' || "$PREC" == 'U8_BF16_F32_BF16' || "$PREC" == 'U8_F16_IMPLICIT_F16' || "$PREC" == 'BF8_BF16_F32_F32' || "$PREC" == 'BF8_BF16_F32_BF16' || "$PREC" == 'HF8_BF16_F32_F32' || "$PREC" == 'HF8_BF16_F32_BF16' || "$PREC" == 'MXFP4_BF16_F32_F32' || "$PREC" == 'MXFP4_BF16_F32_BF16' || "$PREC" == 'NVFP4_BF16_F32_F32' || "$PREC" == 'NVFP4_BF16_F32_BF16' || "$PREC" == 'MXHF8_BF16_F32_F32' || "$PREC" == 'MXHF8_BF16_F32_BF16' ) && ( "$CVNNI" == '1' ) ]]; then
                    continue
                  fi

                  # low precision has no transpose support
                  if [[ ( (("$PREC" == 'F16_F16_F32_F32' || "$PREC" == 'F16_F16_F32_F16') && ("$AVNNI" == '1' )) || "$PREC" == 'I16_I16_I32_I32' || "$PREC" == 'U8_I8_I32_I32' || "$PREC" == 'I8_U8_I32_I32' || "$PREC" == 'U8_U8_I32_I32' || "$PREC" == 'I8_I8_I32_I32' || "$PREC" == 'U4_U8_I32_I32' || "$PREC" == 'I2_U8_I32_I32' || "$PREC" == 'I2_I8_I32_I32' || "$PREC" == 'I1_U8_I32_I32' || "$PREC" == 'I1_I8_I32_I32' || "$PREC" == 'U8_I8_I32_F32' || "$PREC" == 'I8_U8_I32_F32' || "$PREC" == 'U8_U8_I32_F32' || "$PREC" == 'I8_I8_I32_F32' || "$PREC" == 'I8_BF16_F32_F32' || "$PREC" == 'I8_BF16_F32_BF16' || "$PREC" == 'U8_BF16_F32_F32' || "$PREC" == 'U8_BF16_F32_BF16' || "$PREC" == 'BF8_BF16_F32_F32' || "$PREC" == 'BF8_BF16_F32_BF16' || "$PREC" == 'HF8_BF16_F32_F32' || "$PREC" == 'HF8_BF16_F32_BF16' || "$PREC" == 'MXFP4_BF16_F32_F32' || "$PREC" == 'MXFP4_BF16_F32_BF16' || "$PREC" == 'NVFP4_BF16_F32_F32' || "$PREC" == 'NVFP4_BF16_F32_BF16' || "$PREC" == 'MXHF8_BF16_F32_F32' || "$PREC" == 'MXHF8_BF16_F32_BF16' || "$PREC" == 'MXFP4_I8_I32_F32' || "$PREC" == 'MXFP4_I8_I32_BF16' || "$PREC" == 'MXFP4_F32_F32_F32' || "$PREC" == 'MXBF8_MXBF8_F32_F32' || "$PREC" == 'MXHF8_MXHF8_F32_F32' || "$PREC" == 'MXBF8_MXHF8_F32_F32' || "$PREC" == 'MXHF8_MXBF8_F32_F32' || "$PREC" == 'MXBF6_MXBF6_F32_F32' || "$PREC" == 'MXHF6_MXHF6_F32_F32' || "$PREC" == 'MXBF6_MXHF6_F32_F32' || "$PREC" == 'MXHF6_MXBF6_F32_F32' || "$PREC" == 'MXINT8_MXINT8_F32_F32' || "$PREC" == 'MXFP4_MXFP4_F32_F32' || "$PREC" == 'MXBF8_MXBF8_F32_MXBF8' || "$PREC" == 'MXFP4_MXFP4_F32_MXFP4' || "$PREC" == 'NVFP4_NVFP4_F32_F32' || "$PREC" == 'FMXFP4_FMXFP4_F32_F32' || "$PREC" == 'MXINT4_MXINT4_F32_F32' || "$PREC" == 'MXINT4_MXUINT4_F32_F32' || "$PREC" == 'MXUINT4_MXINT4_F32_F32' || "$PREC" == 'MXUINT4_MXUINT4_F32_F32' || "$PREC" == 'FMXINT4_FMXINT4_F32_F32' || "$PREC" == 'FMXINT4_FMXUINT4_F32_F32' || "$PREC" == 'FMXUINT4_FMXINT4_F32_F32' || "$PREC" == 'FMXUINT4_FMXUINT4_F32_F32' || "$PREC" == 'MXINT8_MXUINT8_F32_F32' || "$PREC" == 'MXUINT8_MXINT8_F32_F32' || "$PREC" == 'MXUINT8_MXUINT8_F32_F32' ) && ( "$TRA" == '1'  ||  "$TRB" == '1') ]]; then
                    continue
                  fi

                  # low precision has no transpose support
                  if [[ ( "$PREC" == 'F16_F16_IMPLICIT_F16' || "$PREC" == 'I8_F16_IMPLICIT_F16' || "$PREC" == 'F16_F16_F16_F16' || "$PREC" == 'I8_F16_F16_F16' || "$PREC" == 'I8_F16_F32_F16' || "$PREC" == 'F16_F16_IMPLICIT_F32' || "$PREC" == 'I8_F16_IMPLICIT_F32' || "$PREC" == 'F16_F16_F16_F32' || "$PREC" == 'I8_F16_F16_F32' || "$PREC" == 'I8_F16_F32_F32' || "$PREC" == 'BF8_F16_IMPLICIT_F16' || "$PREC" == 'BF8_F16_F32_F16' || "$PREC" == 'BF8_F16_F16_F16' || "$PREC" == 'BF8_F16_IMPLICIT_F32' || "$PREC" == 'BF8_F16_F16_F32' || "$PREC" == 'BF8_F16_F32_F32' || "$PREC" == 'U4_U8_I32_I32' || "$PREC" == 'I2_U8_I32_I32' || "$PREC" == 'I2_I8_I32_I32' || "$PREC" == 'I1_U8_I32_I32' || "$PREC" == 'I1_I8_I32_I32' || "$PREC" == 'I4_F16_IMPLICIT_F16' || "$PREC" == 'I4_F16_F32_F16' || "$PREC" == 'I4_F16_F16_F16' || "$PREC" == 'I4_F16_IMPLICIT_F32' || "$PREC" == 'I4_F16_F16_F32' || "$PREC" == 'I4_F16_F32_F32' || "$PREC" == 'U4_F16_IMPLICIT_F16' || "$PREC" == 'U4_F16_F32_F16' || "$PREC" == 'U4_F16_F16_F16' || "$PREC" == 'U4_F16_IMPLICIT_F32' || "$PREC" == 'U4_F16_F16_F32' || "$PREC" == 'U4_F16_F32_F32' || "$PREC" == 'U8_F16_F16_F16' || "$PREC" == 'U8_F16_F32_F16' || "$PREC" == 'U8_F16_IMPLICIT_F32' || "$PREC" == 'U8_F16_F16_F32' || "$PREC" == 'U8_F16_F32_F32' || "$PREC" == 'U8_BF16_F32_F32' || "$PREC" == 'U8_BF16_F32_BF16' || "$PREC" == 'U8_F16_IMPLICIT_F16' || "$PREC" == 'BF8_BF16_F32_F32' || "$PREC" == 'BF8_BF16_F32_BF16' || "$PREC" == 'HF8_BF16_F32_F32' || "$PREC" == 'HF8_BF16_F32_BF16' || "$PREC" == 'MXFP4_BF16_F32_F32' || "$PREC" == 'MXFP4_BF16_F32_BF16' || "$PREC" == 'NVFP4_BF16_F32_F32' || "$PREC" == 'NVFP4_BF16_F32_BF16' || "$PREC" == 'MXHF8_BF16_F32_F32' || "$PREC" == 'MXHF8_BF16_F32_BF16' || "$PREC" == 'MXFP4_I8_I32_F32' || "$PREC" == 'MXFP4_I8_I32_BF16' || "$PREC" == 'MXFP4_F32_F32_F32' ) && ( "$TRA" == '1' ) ]]; then
                    continue
                  fi

                  if [ "$PREC" == 'F64_F64_F64_F64' ] ; then
                    OUTNAME="dgemm_"
                  elif [ "$PREC" == 'F32_F32_F32_F32' ] ; then
                    OUTNAME="sgemm_"
                  elif [ "$PREC" == 'BF32_BF32_F32_F32' ] ; then
                    OUTNAME="bf32gemm_"
                  elif [[ ("$PREC" == 'I16_I16_I32_I32') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="i16i32gemm_"
                    KSTART=2
                    KSTEP=2
                  elif [[ ("$PREC" == 'I16_I16_I32_I32') && ("$AVNNI" == '0') ]] ; then
                    OUTNAME="i16i32flatgemm_"
                    KSTART=2
                    KSTEP=2
                  elif [ "$PREC" == 'I8_BF16_F32_F32' ] ; then
                    OUTNAME="i8bf16f32gemm_"
                    KSTART=2
                    KSTEP=2
                  elif [ "$PREC" == 'U8_BF16_F32_F32' ] ; then
                    OUTNAME="u8bf16f32gemm_"
                    KSTART=2
                    KSTEP=2
                  elif [ "$PREC" == 'I8_BF16_F32_BF16' ] ; then
                    OUTNAME="i8bf16bf16gemm_"
                    KSTART=2
                    KSTEP=2
                  elif [ "$PREC" == 'U8_BF16_F32_BF16' ] ; then
                    OUTNAME="u8bf16bf16gemm_"
                    KSTART=2
                    KSTEP=2
                  elif [ "$PREC" == 'F16_F16_IMPLICIT_F16' ] ; then
                    OUTNAME="f16f16implicitf16gemm_"
                  elif [ "$PREC" == 'I8_F16_IMPLICIT_F16' ] ; then
                    OUTNAME="i8f16implicitf16gemm_"
                  elif [ "$PREC" == 'U8_F16_IMPLICIT_F16' ] ; then
                    OUTNAME="u8f16implicitf16gemm_"
                  elif [[ ("$PREC" == 'BF8_F16_IMPLICIT_F16') && ("$AVNNI" == '0') ]] ; then
                    OUTNAME="bf8f16implicitf16flatgemm_"
                  elif [[ ("$PREC" == 'BF8_F16_IMPLICIT_F16') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="bf8f16implicitf16gemm_"
                  elif [ "$PREC" == 'I4_F16_IMPLICIT_F16' ] ; then
                    OUTNAME="i4f16implicitf16gemm_"
                    KSTART=2
                    KSTEP=2
                  elif [ "$PREC" == 'U4_F16_IMPLICIT_F16' ] ; then
                    OUTNAME="u4f16implicitf16gemm_"
                    KSTART=2
                    KSTEP=2
                  elif [ "$PREC" == 'F16_F16_F16_F16' ] ; then
                    OUTNAME="f16f16f16f16gemm_"
                  elif [ "$PREC" == 'I8_F16_F16_F16' ] ; then
                    OUTNAME="i8f16f16f16gemm_"
                  elif [ "$PREC" == 'U8_F16_F16_F16' ] ; then
                    OUTNAME="u8f16f16f16gemm_"
                  elif [[ ("$PREC" == 'BF8_F16_F16_F16') && ("$AVNNI" == '0') ]] ; then
                    OUTNAME="bf8f16f16f16flatgemm_"
                  elif [[ ("$PREC" == 'BF8_F16_F16_F16') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="bf8f16f16f16gemm_"
                  elif [ "$PREC" == 'I4_F16_F16_F16' ] ; then
                    OUTNAME="i4f16f16f16gemm_"
                    KSTART=2
                    KSTEP=2
                  elif [ "$PREC" == 'U4_U8_I32_I32' ] ; then
                    OUTNAME="u4u8i32i32gemm_"
                    KSTART=8
                    KSTEP=8
                  elif [ "$PREC" == 'I2_U8_I32_I32' ] ; then
                    OUTNAME="i2u8i32i32gemm_"
                    MSTART=32
                    MSTEP=32
                    KSTART=4
                    KSTEP=4
                  elif [ "$PREC" == 'I2_I8_I32_I32' ] ; then
                    OUTNAME="i2i8i32i32gemm_"
                    MSTART=32
                    MSTEP=32
                    KSTART=4
                    KSTEP=4
                  elif [ "$PREC" == 'I1_U8_I32_I32' ] ; then
                    OUTNAME="i1u8i32i32gemm_"
                    MSTART=32
                    MSTEP=32
                    KSTART=4
                    KSTEP=4
                  elif [ "$PREC" == 'I1_I8_I32_I32' ] ; then
                    OUTNAME="i1i8i32i32gemm_"
                    MSTART=32
                    MSTEP=32
                    KSTART=4
                    KSTEP=4
                  elif [ "$PREC" == 'U4_F16_F16_F16' ] ; then
                    OUTNAME="u4f16f16f16gemm_"
                    KSTART=2
                    KSTEP=2
                  elif [[ ("$PREC" == 'F16_F16_F32_F16') && ("$AVNNI" == '1')  ]] ; then
                    OUTNAME="f16f16f32f16gemm_"
                    KSTART=2
                    KSTEP=2
                  elif [[ ("$PREC" == 'F16_F16_F32_F16') && ("$AVNNI" == '0')  ]] ; then
                    OUTNAME="f16f16f32f16_flatgemm_"
                  elif [ "$PREC" == 'I8_F16_F32_F16' ] ; then
                    OUTNAME="i8f16f32f16gemm_"
                  elif [ "$PREC" == 'U8_F16_F32_F16' ] ; then
                    OUTNAME="u8f16f32f16gemm_"
                  elif [[ ("$PREC" == 'BF8_F16_F32_F16') && ("$AVNNI" == '0') ]] ; then
                    OUTNAME="bf8f16f32f16flatgemm_"
                  elif [[ ("$PREC" == 'BF8_F16_F32_F16') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="bf8f16f32f16gemm_"
                    KSTART=2
                    KSTEP=2
                  elif [ "$PREC" == 'I4_F16_F32_F16' ] ; then
                    OUTNAME="i4f16f32f16gemm_"
                    KSTART=2
                    KSTEP=2
                  elif [ "$PREC" == 'U4_F16_F32_F16' ] ; then
                    OUTNAME="u4f16f32f16gemm_"
                    KSTART=2
                    KSTEP=2
                  elif [ "$PREC" == 'F16_F16_IMPLICIT_F32' ] ; then
                    OUTNAME="f16f16implicitf32gemm_"
                  elif [ "$PREC" == 'I8_F16_IMPLICIT_F32' ] ; then
                    OUTNAME="i8f16implicitf32gemm_"
                  elif [ "$PREC" == 'U8_F16_IMPLICIT_F32' ] ; then
                    OUTNAME="u8f16implicitf32gemm_"
                  elif [[ ("$PREC" == 'BF8_F16_IMPLICIT_F32') && ("$AVNNI" == '0') ]] ; then
                    OUTNAME="bf8f16implicitf32flatgemm_"
                  elif [[ ("$PREC" == 'BF8_F16_IMPLICIT_F32') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="bf8f16implicitf32gemm_"
                  elif [ "$PREC" == 'I4_F16_IMPLICIT_F32' ] ; then
                    OUTNAME="i4f16implicitf32gemm_"
                    KSTART=2
                    KSTEP=2
                  elif [ "$PREC" == 'U4_F16_IMPLICIT_F32' ] ; then
                    OUTNAME="u4f16implicitf32gemm_"
                    KSTART=2
                    KSTEP=2
                  elif [ "$PREC" == 'F16_F16_F16_F32' ] ; then
                    OUTNAME="f16f16f16f32gemm_"
                  elif [ "$PREC" == 'I8_F16_F16_F32' ] ; then
                    OUTNAME="i8f16f16f32gemm_"
                  elif [ "$PREC" == 'U8_F16_F16_F32' ] ; then
                    OUTNAME="u8f16f16f32gemm_"
                  elif [[ ("$PREC" == 'BF8_F16_F16_F32') && ("$AVNNI" == '0') ]] ; then
                    OUTNAME="bf8f16f16f32flatgemm_"
                  elif [[ ("$PREC" == 'BF8_F16_F16_F32') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="bf8f16f16f32gemm_"
                  elif [ "$PREC" == 'I4_F16_F16_F32' ] ; then
                    OUTNAME="i4f16f16f32gemm_"
                    KSTART=2
                    KSTEP=2
                  elif [ "$PREC" == 'U4_F16_F16_F32' ] ; then
                    OUTNAME="u4f16f16f32gemm_"
                    KSTART=2
                    KSTEP=2
                  elif [[ ("$PREC" == 'F16_F16_F32_F32') && ("$AVNNI" == '1')  ]] ; then
                    OUTNAME="f16f16f32f32gemm_"
                    KSTART=2
                    KSTEP=2
                  elif [[ ("$PREC" == 'F16_F16_F32_F32') && ("$AVNNI" == '0')  ]] ; then
                    OUTNAME="f16f16f32f32_flatgemm_"
                  elif [ "$PREC" == 'I8_F16_F32_F32' ] ; then
                    OUTNAME="i8f16f32f32gemm_"
                  elif [ "$PREC" == 'U8_F16_F32_F32' ] ; then
                    OUTNAME="u8f16f32f32gemm_"
                  elif [[ ("$PREC" == 'BF8_F16_F32_F32') && ("$AVNNI" == '0') ]] ; then
                    OUTNAME="bf8f16f32f32flatgemm_"
                  elif [[ ("$PREC" == 'BF8_F16_F32_F32') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="bf8f16f32f32gemm_"
                    KSTART=2
                    KSTEP=2
                  elif [ "$PREC" == 'I4_F16_F32_F32' ] ; then
                    OUTNAME="i4f16f32f32gemm_"
                    KSTART=2
                    KSTEP=2
                  elif [ "$PREC" == 'U4_F16_F32_F32' ] ; then
                    OUTNAME="u4f16f32f32gemm_"
                    KSTART=2
                    KSTEP=2
                  elif [[ ("$PREC" == 'U8_I8_I32_I32') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="usi8i32gemm_"
                    KSTART=4
                    KSTEP=4
                  elif [[ ("$PREC" == 'U8_I8_I32_I32') && ("$AVNNI" == '0') ]] ; then
                    OUTNAME="usi8i32flatgemm_"
                    KSTART=4
                    KSTEP=4
                  elif [[ "$PREC" == 'I8_U8_I32_I32' && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="sui8i32gemm_"
                    KSTART=4
                    KSTEP=4
                  elif [[ "$PREC" == 'I8_U8_I32_I32' && ("$AVNNI" == '0') ]] ; then
                    OUTNAME="sui8i32flatgemm_"
                    KSTART=4
                    KSTEP=4
                  elif [ "$PREC" == 'U8_U8_I32_I32' ] ; then
                    OUTNAME="uui8i32gemm_"
                    KSTART=4
                    KSTEP=4
                  elif [ "$PREC" == 'I8_I8_I32_I32' ] ; then
                    OUTNAME="ssi8i32gemm_"
                    KSTART=4
                    KSTEP=4
                  elif [ "$PREC" == 'U8_I8_I32_F32' ] ; then
                    OUTNAME="usi8f32gemm_"
                    KSTART=4
                    KSTEP=4
                  elif [ "$PREC" == 'I8_U8_I32_F32' ] ; then
                    OUTNAME="sui8f32gemm_"
                    KSTART=4
                    KSTEP=4
                  elif [ "$PREC" == 'U8_U8_I32_F32' ] ; then
                    OUTNAME="uui8f32gemm_"
                    KSTART=4
                    KSTEP=4
                  elif [ "$PREC" == 'I8_I8_I32_F32' ] ; then
                    OUTNAME="ssi8f32gemm_"
                    KSTART=4
                    KSTEP=4
                  elif [[ ("$PREC" == 'BF16_BF16_F32_BF16') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="bf16gemm_"
                    KSTART=2
                    KSTEP=2
                  elif [[ ("$PREC" == 'BF16_BF16_F32_F32') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="bf16f32gemm_"
                    KSTART=2
                    KSTEP=2
                  elif [[ ("$PREC" == 'BF8_BF16_F32_BF16') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="bf8bf16gemm_"
                    KSTART=2
                    KSTEP=2
                  elif [[ ("$PREC" == 'BF8_BF16_F32_F32') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="bf8bf16f32gemm_"
                    KSTART=2
                    KSTEP=2
                  elif [[ ("$PREC" == 'HF8_BF16_F32_BF16') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="hf8bf16gemm_"
                    KSTART=2
                    KSTEP=2
                  elif [[ ("$PREC" == 'HF8_BF16_F32_F32') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="hf8bf16f32gemm_"
                    KSTART=2
                    KSTEP=2
                  elif [[ ("$PREC" == 'MXFP4_BF16_F32_BF16') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="mxfp4bf16gemm_"
                    KSTART=32
                    KSTEP=32
                  elif [[ ("$PREC" == 'MXFP4_BF16_F32_F32') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="mxfp4bf16f32gemm_"
                    KSTART=32
                    KSTEP=32
                  elif [[ ("$PREC" == 'NVFP4_BF16_F32_BF16') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="nvfp4bf16gemm_"
                    KSTART=16
                    KSTEP=16
                  elif [[ ("$PREC" == 'NVFP4_BF16_F32_F32') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="nvfp4bf16f32gemm_"
                    KSTART=16
                    KSTEP=16
                  elif [[ ("$PREC" == 'MXHF8_BF16_F32_BF16') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="mxhf8bf16gemm_"
                    KSTART=32
                    KSTEP=32
                  elif [[ ("$PREC" == 'MXHF8_BF16_F32_F32') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="mxhf8bf16f32gemm_"
                    KSTART=32
                    KSTEP=32
                  elif [[ ("$PREC" == 'MXFP4_I8_I32_BF16') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="mxfp4i8bf16gemm_"
                    KSTART=32
                    KSTEP=32
                  elif [[ ("$PREC" == 'MXFP4_I8_I32_F32') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="mxfp4i8f32gemm_"
                    KSTART=32
                    KSTEP=32
                  elif [[ ("$PREC" == 'MXFP4_F32_F32_F32') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="mxfp4f32gemm_"
                    KSTART=32
                    KSTEP=32
                  elif [[ ("$PREC" == 'BF16_BF16_F32_BF16') && ("$AVNNI" == '0') ]] ; then
                    OUTNAME="bf16_flatgemm_"
                    KSTART=2
                    KSTEP=2
                  elif [[ ("$PREC" == 'BF16_BF16_F32_F32') && ("$AVNNI" == '0') ]] ; then
                    OUTNAME="bf16f32_flatgemm_"
                    KSTART=2
                    KSTEP=2
                  elif [[ ("$PREC" == 'BF8_BF8_F32_BF8') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="bf8gemm_"
                    KSTART=4
                    KSTEP=4
                  elif [[ ("$PREC" == 'BF8_BF8_F32_F32') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="bf8f32gemm_"
                    KSTART=4
                    KSTEP=4
                  elif [[ ("$PREC" == 'HF8_HF8_F32_HF8') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="hf8gemm_"
                    KSTART=4
                    KSTEP=4
                  elif [[ ("$PREC" == 'HF8_HF8_F32_F32') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="hf8f32gemm_"
                    KSTART=4
                    KSTEP=4
                  elif [[ ("$PREC" == 'BF8_HF8_F32_F32') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="bf8hf8f32gemm_"
                    KSTART=4
                    KSTEP=4
                  elif [[ ("$PREC" == 'HF8_BF8_F32_F32') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="hf8bf8f32gemm_"
                    KSTART=4
                    KSTEP=4
                  elif [[ ("$PREC" == 'BF8_HF8_F32_BF8') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="bf8hf8bf8gemm_"
                    KSTART=4
                    KSTEP=4
                  elif [[ ("$PREC" == 'HF8_BF8_F32_HF8') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="hf8bf8hf8gemm_"
                    KSTART=4
                    KSTEP=4
                  elif [[ ("$PREC" == 'BF8_HF8_F32_HF8') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="bf8hf8hf8gemm_"
                    KSTART=4
                    KSTEP=4
                  elif [[ ("$PREC" == 'HF8_BF8_F32_BF8') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="hf8bf8bf8gemm_"
                    KSTART=4
                    KSTEP=4
                  elif [[ ("$PREC" == 'BF8_BF8_F32_BF8') && ("$AVNNI" == '0') ]] ; then
                    OUTNAME="bf8_flatgemm_"
                    KSTART=4
                    KSTEP=4
                  elif [[ ("$PREC" == 'BF8_BF8_F32_F32') && ("$AVNNI" == '0') ]] ; then
                    OUTNAME="bf8f32_flatgemm_"
                    KSTART=4
                    KSTEP=4
                  elif [[ ("$PREC" == 'HF8_HF8_F32_HF8') && ("$AVNNI" == '0') ]] ; then
                    OUTNAME="hf8_flatgemm_"
                    KSTART=4
                    KSTEP=4
                  elif [[ ("$PREC" == 'HF8_HF8_F32_F32') && ("$AVNNI" == '0') ]] ; then
                    OUTNAME="hf8f32_flatgemm_"
                    KSTART=4
                    KSTEP=4
                  elif [[ ("$PREC" == 'BF8_HF8_F32_F32') && ("$AVNNI" == '0') ]] ; then
                    OUTNAME="bf8hf8f32_flatgemm_"
                    KSTART=4
                    KSTEP=4
                  elif [[ ("$PREC" == 'HF8_BF8_F32_F32') && ("$AVNNI" == '0') ]] ; then
                    OUTNAME="hf8bf8f32_flatgemm_"
                    KSTART=4
                    KSTEP=4
                  elif [[ ("$PREC" == 'BF8_HF8_F32_BF8') && ("$AVNNI" == '0') ]] ; then
                    OUTNAME="bf8hf8bf8_flatgemm_"
                    KSTART=4
                    KSTEP=4
                  elif [[ ("$PREC" == 'HF8_BF8_F32_HF8') && ("$AVNNI" == '0') ]] ; then
                    OUTNAME="hf8bf8hf8_flatgemm_"
                    KSTART=4
                    KSTEP=4
                  elif [[ ("$PREC" == 'BF8_HF8_F32_HF8') && ("$AVNNI" == '0') ]] ; then
                    OUTNAME="bf8hf8hf8_flatgemm_"
                    KSTART=4
                    KSTEP=4
                  elif [[ ("$PREC" == 'HF8_BF8_F32_BF8') && ("$AVNNI" == '0') ]] ; then
                    OUTNAME="hf8bf8bf8_flatgemm_"
                    KSTART=4
                    KSTEP=4
                  elif [[ ("$PREC" == 'MXBF8_MXBF8_F32_F32') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="mxbf8mxbf8f32gemm_"
                    KSTART=4
                    KSTEP=4
                  elif [[ ("$PREC" == 'MXHF8_MXHF8_F32_F32') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="mxhf8mxhf8f32gemm_"
                    KSTART=4
                    KSTEP=4
                  elif [[ ("$PREC" == 'MXBF8_MXHF8_F32_F32') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="mxbf8mxhf8f32gemm_"
                    KSTART=4
                    KSTEP=4
                  elif [[ ("$PREC" == 'MXHF8_MXBF8_F32_F32') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="mxhf8mxbf8f32gemm_"
                    KSTART=4
                    KSTEP=4
                  elif [[ ("$PREC" == 'MXBF6_MXBF6_F32_F32') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="mxbf6mxbf6f32gemm_"
                    KSTART=4
                    KSTEP=4
                  elif [[ ("$PREC" == 'MXHF6_MXHF6_F32_F32') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="mxhf6mxhf6f32gemm_"
                    KSTART=4
                    KSTEP=4
                  elif [[ ("$PREC" == 'MXBF6_MXHF6_F32_F32') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="mxbf6mxhf6f32gemm_"
                    KSTART=4
                    KSTEP=4
                  elif [[ ("$PREC" == 'MXHF6_MXBF6_F32_F32') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="mxhf6mxbf6f32gemm_"
                    KSTART=4
                    KSTEP=4
                  elif [[ ("$PREC" == 'MXINT8_MXINT8_F32_F32') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="mxint8mxint8f32gemm_"
                    KSTART=4
                    KSTEP=4
                  elif [[ ("$PREC" == 'MXINT8_MXUINT8_F32_F32' || "$PREC" == 'MXUINT8_MXINT8_F32_F32' || "$PREC" == 'MXUINT8_MXUINT8_F32_F32') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="$(echo ${PREC} | tr 'A-Z' 'a-z' | sed 's/_f32_f32$/f32/;s/_//')gemm_"
                    KSTART=4
                    KSTEP=4
                  elif [[ ("$PREC" == 'MXFP4_MXFP4_F32_F32') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="mxfp4mxfp4f32gemm_"
                    KSTART=8
                    KSTEP=8
                  elif [[ ("$PREC" == 'MXBF8_MXBF8_F32_MXBF8') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="mxbf8mxbf8mxbf8gemm_"
                    KSTART=4
                    KSTEP=4
                  elif [[ ("$PREC" == 'MXFP4_MXFP4_F32_MXFP4') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="mxfp4mxfp4mxfp4gemm_"
                    KSTART=8
                    KSTEP=8
                  elif [[ ("$PREC" == 'NVFP4_NVFP4_F32_F32') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="nvfp4nvfp4f32gemm_"
                    KSTART=8
                    KSTEP=8
                  elif [[ ("$PREC" == 'FMXFP4_FMXFP4_F32_F32') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="fmxfp4fmxfp4f32gemm_"
                    KSTART=8
                    KSTEP=8
                  elif [[ ("$PREC" == 'MXINT4_MXINT4_F32_F32' || "$PREC" == 'MXINT4_MXUINT4_F32_F32' || "$PREC" == 'MXUINT4_MXINT4_F32_F32' || "$PREC" == 'MXUINT4_MXUINT4_F32_F32' || "$PREC" == 'FMXINT4_FMXINT4_F32_F32' || "$PREC" == 'FMXINT4_FMXUINT4_F32_F32' || "$PREC" == 'FMXUINT4_FMXINT4_F32_F32' || "$PREC" == 'FMXUINT4_FMXUINT4_F32_F32') && ("$AVNNI" == '1') ]] ; then
                    OUTNAME="$(echo ${PREC} | tr 'A-Z' 'a-z' | sed 's/_f32_f32$/f32/;s/_//')gemm_"
                    KSTART=8
                    KSTEP=8
                   else
                    continue
                  fi

                  if [ "$CVNNI" == '1' ] ; then
                    if [ "$PREC" == 'BF16_BF16_F32_BF16' ] ; then
                      NSTART=2
                      NSTEP=2
                    elif [ "$PREC" == 'F16_F16_F32_F16' ] ; then
                      NSTART=2
                      NSTEP=2
                    elif [ "$PREC" == 'BF8_BF8_F32_BF8' ] ; then
                      NSTART=4
                      NSTEP=4
                    elif [ "$PREC" == 'HF8_HF8_F32_HF8' ] ; then
                      NSTART=4
                      NSTEP=4
                    else
                      continue
                    fi
                  fi

                  if [ "$TRA" == '0' ] ; then
                    OUTNAME=$OUTNAME"n"
                  else
                    OUTNAME=$OUTNAME"t"
                  fi

                  if [ "$TRB" == '0' ] ; then
                    OUTNAME=$OUTNAME"n_"$LD
                  else
                    OUTNAME=$OUTNAME"t_"$LD
                  fi

                  if [ "$NOFUSION" == '0' ] ; then
                    OUTNAME=$OUTNAME"_bop"$BINARY_POSTOP"_uop"$UNARY_POSTOP"_cvnni"$CVNNI".slurm"
                  else
                    if [ "$CVNNI" == '1' ] ; then
                      OUTNAME=$OUTNAME"_bop"$BINARY_POSTOP"_uop"$UNARY_POSTOP"_cvnni"$CVNNI".slurm"
                    else
                      OUTNAME=$OUTNAME".slurm"
                    fi
                  fi

                  #echo "Copying "$TPLNAME" to "$OUTNAME
                  sed "s/PREC=0/PREC=\"${PREC}\"/g" ${HERE}/gemm_kernel_fused.tpl \
                  | sed "s/TRA=0/TRA=${TRA}/g" \
                  | sed "s/TRB=0/TRB=${TRB}/g" \
                  | sed "s/BINARY_POSTOP=0/BINARY_POSTOP=${BINARY_POSTOP}/g" \
                  | sed "s/UNARY_POSTOP=0/UNARY_POSTOP=${UNARY_POSTOP}/g" \
                  | sed "s/AVNNI=0/AVNNI=${AVNNI}/g" \
                  | sed "s/BVNNI=0/BVNNI=${BVNNI}/g" \
                  | sed "s/CVNNI=0/CVNNI=${CVNNI}/g" \
                  | sed "s/MSTART/${MSTART}/g" \
                  | sed "s/MSTEP/${MSTEP}/g" \
                  | sed "s/NSTART/${NSTART}/g" \
                  | sed "s/NSTEP/${NSTEP}/g" \
                  | sed "s/KSTART/${KSTART}/g" \
                  | sed "s/KSTEP/${KSTEP}/g" \
                  | sed "s/SAMPLESIZE/${SAMPLESIZE}/g" \
                  >${HERE}/${OUTNAME}

                  # for gtld we need to touch up the script
                  if [ "$LD" == 'gtld' ] ; then
                    sed "s/+ str(m) + ' ' + str(k) + ' ' + str(m)/+ '100 100 100'/g" ${HERE}/${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/${OUTNAME}
                  fi

                  # for dynld we need to touch up the script
                  if [ "$LD" == 'dyneqld' ] ; then
                    sed "s/+ str(m) + ' ' + str(k) + ' ' + str(m)/+ '-1 -1 -1'/g" ${HERE}/${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/${OUTNAME}
                  fi
                  if [ "$LD" == 'dyngtld' ] ; then
                    sed "s/+ str(m) + ' ' + str(k) + ' ' + str(m)/+ '-2 -2 -2'/g" ${HERE}/${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/${OUTNAME}
                  fi

                  # trB we need to switch LDB
                  if [[ ("$TRA" == '1') && ("$TRB" == '0') ]] ; then
                    sed "s/+ str(m) + ' ' + str(k) + ' ' + str(m)/+ str(k) + ' ' + str(k) + ' ' + str(m)/g" ${HERE}/${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/${OUTNAME}
                  fi

                  # trB we need to switch LDB
                  if [[ ("$TRA" == '0') && ("$TRB" == '1') ]] ; then
                    sed "s/+ str(m) + ' ' + str(k) + ' ' + str(m)/+ str(m) + ' ' + str(n) + ' ' + str(m)/g" ${HERE}/${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/${OUTNAME}
                  fi

                  # trA,trB we need to switch LDB
                  if [[ ("$TRA" == '1') && ("$TRB" == '1') ]] ; then
                    sed "s/+ str(m) + ' ' + str(k) + ' ' + str(m)/+ str(k) + ' ' + str(n) + ' ' + str(m)/g" ${HERE}/${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/${OUTNAME}
                  fi

                  # nofusion, we use the regular kernel
                  if [ "$NOFUSION" == '1' ] ; then
                    sed 's/gemm_kernel_fused/gemm_kernel/g' ${HERE}/${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/${OUTNAME}
                    sed 's/ ${BINARY_POSTOP} ${UNARY_POSTOP}//g' ${HERE}/${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/${OUTNAME}
                  fi

                  # MXFP4/MXBF8 C output only supports beta = 0, drop the beta = 1 (TESTFILE2) invocations
                  if [[ ( "$PREC" == 'MXBF8_MXBF8_F32_MXBF8' || "$PREC" == 'MXFP4_MXFP4_F32_MXFP4' ) ]] ; then
                    sed '/gemm_kernel.*TESTFILE2/d' ${HERE}/${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/${OUTNAME}
                  fi

                  # Export BFDOT variable
                  if [[ ( "$PREC" == 'BF16_BF16_F32_F32' || "$PREC" == 'BF16_BF16_F32_BF16' ) && ("$AVNNI" == '1') ]] ; then
                    sed 's/LIBXSMM_ENV_VAR/LIBXSMM_AARCH64_USE_BFDOT/g' ${HERE}/${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/${OUTNAME}
                  fi

                  # Export IDOT variable
                  if [[ ( "$PREC" == 'I8_U8_I32_F32' || "$PREC" == 'I8_U8_I32_I32' || "$PREC" == 'U8_I8_I32_F32' || "$PREC" == 'U8_I8_I32_I32' || \
                          "$PREC" == 'U8_U8_I32_F32' || "$PREC" == 'U8_U8_I32_I32' || "$PREC" == 'I8_I8_I32_F32' || "$PREC" == 'I8_I8_I32_I32' ) && ("$AVNNI" == '1') ]] ; then
                    sed 's/LIBXSMM_ENV_VAR/LIBXSMM_AARCH64_USE_I8DOT/g' ${HERE}/${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/${OUTNAME}
                  fi

                  # Adjust sampling space for mxfp4 kernels
                  if [[ ( "$PREC" == 'MXFP4_BF16_F32_BF16' || "$PREC" == 'MXFP4_BF16_F32_F32' || "$PREC" == 'MXFP4_I8_I32_F32' || "$PREC" == 'MXFP4_I8_I32_BF16' || "$PREC" == 'MXFP4_F32_F32_F32' || "$PREC" == 'MXHF8_BF16_F32_BF16' || "$PREC" == 'MXHF8_BF16_F32_F32' || "$PREC" == 'NVFP4_BF16_F32_BF16' || "$PREC" == 'NVFP4_BF16_F32_F32' ) ]] ; then
                    sed 's/randnumk = rnd.sample(range(16,101,16)/randnumk = rnd.sample(range(16,505,16)/g' ${HERE}/${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/${OUTNAME}
                    sed 's/randnumk = rnd.sample(range(32,101,32)/randnumk = rnd.sample(range(32,505,32)/g' ${HERE}/${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/${OUTNAME}
                    sed "s/+ '100 100 100'/+ '100 640 100'/g" ${HERE}/${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/${OUTNAME}
                  fi

                  # For C in MX format (A=B=C MX), ldc must be a multiple of 32; use 128 for the gtld case
                  if [[ ( "$PREC" == 'MXBF8_MXBF8_F32_MXBF8' || "$PREC" == 'MXFP4_MXFP4_F32_MXFP4' ) && ( "$LD" == 'gtld' ) ]] ; then
                    sed "s/+ '100 100 100'/+ '128 128 128'/g" ${HERE}/${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/${OUTNAME}
                  fi

                  # Adjust sampling space for int2/int1 kernels - restrict M to only 32 and 64
                  if [[ ( "$PREC" == 'I2_U8_I32_I32' || "$PREC" == 'I2_I8_I32_I32' || "$PREC" == 'I1_U8_I32_I32' || "$PREC" == 'I1_I8_I32_I32' ) ]] ; then
                    sed 's/randnumm = rnd\.sample(range(32,101,32), 10)/randnumm = [32, 64]/g' ${HERE}/${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/${OUTNAME}
                  fi

                  # MMLA for BF16
                  if [[ "$PREC" == 'BF16_BF16_F32_F32' || "$PREC" == 'BF16_BF16_F32_BF16' ]] ; then
                    cp ${HERE}/${OUTNAME} ${HERE}/mmla_${OUTNAME}
                    sed 's/randnumk = rnd.sample(range(2,101,2)/randnumk = rnd.sample(range(4,101,4)/g' ${HERE}/mmla_${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/mmla_${OUTNAME}
                    sed 's/LIBXSMM_AARCH64_USE_BFDOT=1/LIBXSMM_AARCH64_USE_BFDOT=0/g' ${HERE}/mmla_${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/mmla_${OUTNAME}
                    if [ "$CVNNI" == '1' ] ; then
                      sed 's/randnumn = rnd.sample(range(2,101,2)/randnumn = rnd.sample(range(4,101,4)/g' ${HERE}/mmla_${OUTNAME} >${TMPFILE}
                      cp ${TMPFILE} ${HERE}/mmla_${OUTNAME}
                    fi
                    chmod 755 ${HERE}/mmla_${OUTNAME}

                    if [[ "$AVNNI" == '1' ]] ; then
                      # create MMLA scripts with B in VNNIT
                      NEWNAME=mmla_bvnni_${OUTNAME}
                      NEWNAME="${NEWNAME/_nn_/_nt_}"
                      sed \
                        -e "s/+ str(m) + ' ' + str(k) + ' ' + str(m)/+ str(m) + ' ' + str(n) + ' ' + str(m)/g" \
                        -e "s/BVNNI=0/BVNNI=1/g" \
                        -e 's/TRB=0/TRB=1/g' \
                        ${HERE}/mmla_${OUTNAME} >${HERE}/${NEWNAME}
                      chmod 755 ${HERE}/${NEWNAME}
                    fi
                  fi

                  # MMLA for I8
                  if [[ ( "$PREC" == 'I8_U8_I32_F32' || "$PREC" == 'I8_U8_I32_I32' || "$PREC" == 'U8_I8_I32_F32' || "$PREC" == 'U8_I8_I32_I32' || \
                          "$PREC" == 'U8_U8_I32_F32' || "$PREC" == 'U8_U8_I32_I32' || "$PREC" == 'I8_I8_I32_F32' || "$PREC" == 'I8_I8_I32_I32' ) && ("$AVNNI" == '1') ]] ; then
                    cp ${HERE}/${OUTNAME} ${HERE}/mmla_${OUTNAME}
                    sed 's/randnumk = rnd.sample(range(4,101,4)/randnumk = rnd.sample(range(8,201,8)/g' ${HERE}/mmla_${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/mmla_${OUTNAME}
                    if [ "$LD" == 'gtld' ] ; then
                      sed "s/+ '100 100 100'/+ '100 200 100'/g" ${HERE}/mmla_${OUTNAME} >${TMPFILE}
                      cp ${TMPFILE} ${HERE}/mmla_${OUTNAME}
                    fi
                    sed 's/LIBXSMM_AARCH64_USE_I8DOT=1/LIBXSMM_AARCH64_USE_I8DOT=0/g' ${HERE}/mmla_${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/mmla_${OUTNAME}
                    chmod 755 ${HERE}/mmla_${OUTNAME}
                    # int8 MMLA must not depend on BFDOT (packing and kernel selection)
                    sed 's/^export LIBXSMM_AARCH64_USE_I8DOT=0$/export LIBXSMM_AARCH64_USE_I8DOT=0\nexport LIBXSMM_AARCH64_USE_BFDOT=1/' ${HERE}/mmla_${OUTNAME} >${HERE}/mixdot_${OUTNAME}
                    chmod 755 ${HERE}/mixdot_${OUTNAME}
                  fi

                  # BFDOT for BF16 wth B in VNNIT
                  if [[ ( "$PREC" == 'BF16_BF16_F32_F32' || "$PREC" == 'BF16_BF16_F32_BF16' ) && ("$AVNNI" == '1') ]] ; then
                    # create BFDOT scripts with B in VNNIT
                    NEWNAME=bfdot_bvnni_${OUTNAME}
                    NEWNAME="${NEWNAME/_nn_/_nt_}"
                    sed \
                      -e "s/+ str(m) + ' ' + str(k) + ' ' + str(m)/+ str(m) + ' ' + str(n) + ' ' + str(m)/g" \
                      -e "s/BVNNI=0/BVNNI=1/g" \
                      -e 's/TRB=0/TRB=1/g' \
                      ${HERE}/${OUTNAME} >${HERE}/${NEWNAME}
                    chmod 755 ${HERE}/${NEWNAME}
                  fi

                  # ACE for FP32 emulation, k=4
                  if [[ ( "$PREC" == 'BF32_BF32_F32_F32' ) && ("$UNARY_POSTOP" != '2') ]] ; then
                    cp ${HERE}/${OUTNAME} ${HERE}/acef32_k4_${OUTNAME}
                    sed 's/randnumm = rnd.sample(range(1,101,1), .*)/randnumm = rnd.sample(range(5,101,1), 4)/g' ${HERE}/acef32_k4_${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/acef32_k4_${OUTNAME}
                    sed 's/randnumk = rnd.sample(range(1,101,1), .*)/randnumk = rnd.sample(range(4,101,4), 4)/g' ${HERE}/acef32_k4_${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/acef32_k4_${OUTNAME}
                    sed 's/randnumn = rnd.sample(range(1,101,1), .*)/randnumn = rnd.sample(range(5,101,1), 4)/g' ${HERE}/acef32_k4_${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/acef32_k4_${OUTNAME}
                    chmod 755 ${HERE}/acef32_k4_${OUTNAME}
                  fi

                  # ACE for BF16/F16, k=2
                  if [[ ( "$PREC" == 'BF16_BF16_F32_F32' || "$PREC" == 'BF16_BF16_F32_BF16' || "$PREC" == 'F16_F16_F32_F32' || "$PREC" == 'F16_F16_F32_F16' ) && ("$UNARY_POSTOP" != '2') ]] ; then
                    if [[ ("$AVNNI" == '1') && ( "$TRA" == '1' ) ]] ; then
                      continue
                    fi
                    cp ${HERE}/${OUTNAME} ${HERE}/ace_k2_${OUTNAME}
                    sed 's/randnumm = rnd.sample(range(1,101,1), .*)/randnumm = rnd.sample(range(16,101,16), 4)/g' ${HERE}/ace_k2_${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/ace_k2_${OUTNAME}
                    sed 's/randnumk = rnd.sample(range([0-9]*,101,[0-9]*), .*)/randnumk = rnd.sample(range(2,101,2), 4)/g' ${HERE}/ace_k2_${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/ace_k2_${OUTNAME}
                    sed 's/randnumn = rnd.sample(range(1,101,1), .*)/randnumn = rnd.sample(range(16,101,16), 4)/g' ${HERE}/ace_k2_${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/ace_k2_${OUTNAME}
                    sed 's/randnumn = rnd.sample(range(2,101,2), .*)/randnumn = rnd.sample(range(16,101,16), 4)/g' ${HERE}/ace_k2_${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/ace_k2_${OUTNAME}
                    if [ "$CVNNI" == '1' ] ; then
                      sed 's/randnumn = rnd.sample(range(4,101,4), .*)/randnumn = rnd.sample(range(16,101,16), 4)/g' ${HERE}/ace_k2_${OUTNAME} >${TMPFILE}
                      cp ${TMPFILE} ${HERE}/ace_k2_${OUTNAME}
                    fi
                    chmod 755 ${HERE}/ace_k2_${OUTNAME}

                    # create ACE scripts with B in VNNIT
                    if [[ ( "$TRA" == '0' ) && ( "$TRB" == '0' ) && ( "$AVNNI" == '1' ) ]] ; then
                      NEWNAME=ace_k2_bvnni_${OUTNAME}
                      NEWNAME="${NEWNAME/_nn_/_nt_}"
                      sed \
                        -e "s/+ str(m) + ' ' + str(k) + ' ' + str(m)/+ str(m) + ' ' + str(n) + ' ' + str(m)/g" \
                        -e "s/BVNNI=0/BVNNI=1/g" \
                        -e 's/TRB=0/TRB=1/g' \
                        ${HERE}/ace_k2_${OUTNAME} >${HERE}/${NEWNAME}
                      chmod 755 ${HERE}/${NEWNAME}
                    fi
                  fi

                  # ACE for BF16/F16, k=8
                  if [[ ( "$PREC" == 'BF16_BF16_F32_F32' || "$PREC" == 'BF16_BF16_F32_BF16' || "$PREC" == 'F16_F16_F32_F32' || "$PREC" == 'F16_F16_F32_F16' ) && ("$UNARY_POSTOP" != '2') ]] ; then
                    if [[ ("$AVNNI" == '1') && ( "$TRA" == '1' ) ]] ; then
                      continue
                    fi
                    cp ${HERE}/${OUTNAME} ${HERE}/ace_k8_${OUTNAME}
                    sed 's/randnumm = rnd.sample(range(1,101,1), .*)/randnumm = rnd.sample(range(16,101,16), 4)/g' ${HERE}/ace_k8_${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/ace_k8_${OUTNAME}
                    sed 's/randnumk = rnd.sample(range([0-9]*,101,[0-9]*), .*)/randnumk = rnd.sample(range(8,101,8), 4)/g' ${HERE}/ace_k8_${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/ace_k8_${OUTNAME}
                    sed 's/randnumn = rnd.sample(range(1,101,1), .*)/randnumn = rnd.sample(range(16,101,16), 4)/g' ${HERE}/ace_k8_${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/ace_k8_${OUTNAME}
                    sed 's/randnumn = rnd.sample(range(2,101,2), .*)/randnumn = rnd.sample(range(16,101,16), 4)/g' ${HERE}/ace_k8_${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/ace_k8_${OUTNAME}
                    if [ "$CVNNI" == '1' ] ; then
                      sed 's/randnumn = rnd.sample(range(4,101,4), .*)/randnumn = rnd.sample(range(16,101,16), 4)/g' ${HERE}/ace_k8_${OUTNAME} >${TMPFILE}
                      cp ${TMPFILE} ${HERE}/ace_k8_${OUTNAME}
                    fi
                    chmod 755 ${HERE}/ace_k8_${OUTNAME}

                    # create ACE scripts with B in VNNIT
                    if [[ ( "$TRA" == '0' ) && ( "$TRB" == '0' ) && ( "$AVNNI" == '1' ) ]] ; then
                      NEWNAME=ace_k8_bvnni_${OUTNAME}
                      NEWNAME="${NEWNAME/_nn_/_nt_}"
                      sed \
                        -e "s/+ str(m) + ' ' + str(k) + ' ' + str(m)/+ str(m) + ' ' + str(n) + ' ' + str(m)/g" \
                        -e "s/BVNNI=0/BVNNI=1/g" \
                        -e 's/TRB=0/TRB=1/g' \
                        ${HERE}/ace_k8_${OUTNAME} >${HERE}/${NEWNAME}
                      chmod 755 ${HERE}/${NEWNAME}
                    fi
                  fi

                  # ACE for BF8 and HF8, k=4
                  if [[ ( "$PREC" == 'BF8_BF8_F32_F32' || "$PREC" == 'BF8_BF8_F32_BF8' || "$PREC" == 'HF8_HF8_F32_F32' || "$PREC" == 'HF8_HF8_F32_HF8' || "$PREC" == 'BF8_HF8_F32_F32' || "$PREC" == 'HF8_BF8_F32_F32' || "$PREC" == 'BF8_HF8_F32_BF8' || "$PREC" == 'HF8_BF8_F32_HF8' || "$PREC" == 'BF8_HF8_F32_HF8' || "$PREC" == 'HF8_BF8_F32_BF8' ) && ("$UNARY_POSTOP" != '2') ]] ; then
                    if [[ ("$AVNNI" == '1') && ( "$TRA" == '1' ) ]] ; then
                      continue
                    fi
                    cp ${HERE}/${OUTNAME} ${HERE}/ace_k4_${OUTNAME}
                    sed 's/randnumm = rnd.sample(range(1,101,1), .*)/randnumm = rnd.sample(range(16,101,16), 4)/g' ${HERE}/ace_k4_${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/ace_k4_${OUTNAME}
                    sed 's/randnumk = rnd.sample(range(2,101,2), .*)/randnumk = rnd.sample(range(4,101,4), 4)/g' ${HERE}/ace_k4_${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/ace_k4_${OUTNAME}
                    sed 's/randnumn = rnd.sample(range(1,101,1), .*)/randnumn = rnd.sample(range(16,101,16), 4)/g' ${HERE}/ace_k4_${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/ace_k4_${OUTNAME}
                    sed 's/randnumn = rnd.sample(range(2,101,2), .*)/randnumn = rnd.sample(range(16,101,16), 4)/g' ${HERE}/ace_k4_${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/ace_k4_${OUTNAME}
                    if [ "$CVNNI" == '1' ] ; then
                      sed 's/randnumn = rnd.sample(range(4,101,4), .*)/randnumn = rnd.sample(range(16,101,16), 4)/g' ${HERE}/ace_k4_${OUTNAME} >${TMPFILE}
                      cp ${TMPFILE} ${HERE}/ace_k4_${OUTNAME}
                    fi
                    chmod 755 ${HERE}/ace_k4_${OUTNAME}

                    # create ACE scripts with B in VNNIT
                    if [[ ( "$TRA" == '0' ) && ( "$TRB" == '0' ) && ( "$AVNNI" == '1' ) ]] ; then
                      NEWNAME=ace_k4_bvnni_${OUTNAME}
                      NEWNAME="${NEWNAME/_nn_/_nt_}"
                      sed \
                        -e "s/+ str(m) + ' ' + str(k) + ' ' + str(m)/+ str(m) + ' ' + str(n) + ' ' + str(m)/g" \
                        -e "s/BVNNI=0/BVNNI=1/g" \
                        -e 's/TRB=0/TRB=1/g' \
                        ${HERE}/ace_k4_${OUTNAME} >${HERE}/${NEWNAME}
                      chmod 755 ${HERE}/${NEWNAME}
                    fi
                  fi

                  # ACE for int8 (all sign combinations), k=4, B in VNNIT (AVNNI=1, BVNNI=1, BTRANS=1)
                  if [[ ( "$PREC" == 'U8_I8_I32_I32' || "$PREC" == 'I8_U8_I32_I32' || "$PREC" == 'U8_U8_I32_I32' || "$PREC" == 'I8_I8_I32_I32' || "$PREC" == 'U8_I8_I32_F32' || "$PREC" == 'I8_U8_I32_F32' || "$PREC" == 'U8_U8_I32_F32' || "$PREC" == 'I8_I8_I32_F32' ) && ("$UNARY_POSTOP" == '0') && ("$BINARY_POSTOP" == '0') ]] ; then
                    if [[ ("$AVNNI" == '1') && ( "$TRA" == '1' ) ]] ; then
                      continue
                    fi
                    cp ${HERE}/${OUTNAME} ${HERE}/ace_k4_${OUTNAME}
                    sed 's/randnumm = rnd.sample(range(1,101,1), .*)/randnumm = rnd.sample(range(16,101,16), 4)/g' ${HERE}/ace_k4_${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/ace_k4_${OUTNAME}
                    sed 's/randnumk = rnd.sample(range([0-9]*,101,[0-9]*), .*)/randnumk = rnd.sample(range(4,101,4), 4)/g' ${HERE}/ace_k4_${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/ace_k4_${OUTNAME}
                    sed 's/randnumn = rnd.sample(range(1,101,1), .*)/randnumn = rnd.sample(range(16,101,16), 4)/g' ${HERE}/ace_k4_${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/ace_k4_${OUTNAME}
                    sed 's/randnumn = rnd.sample(range(2,101,2), .*)/randnumn = rnd.sample(range(16,101,16), 4)/g' ${HERE}/ace_k4_${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/ace_k4_${OUTNAME}
                    if [ "$CVNNI" == '1' ] ; then
                      sed 's/randnumn = rnd.sample(range(4,101,4), .*)/randnumn = rnd.sample(range(16,101,16), 4)/g' ${HERE}/ace_k4_${OUTNAME} >${TMPFILE}
                      cp ${TMPFILE} ${HERE}/ace_k4_${OUTNAME}
                    fi
                    chmod 755 ${HERE}/ace_k4_${OUTNAME}

                    # create ACE scripts with B in VNNIT
                    if [[ ( "$TRA" == '0' ) && ( "$TRB" == '0' ) && ( "$AVNNI" == '1' ) ]] ; then
                      NEWNAME=ace_k4_bvnni_${OUTNAME}
                      NEWNAME="${NEWNAME/_nn_/_nt_}"
                      sed \
                        -e "s/+ str(m) + ' ' + str(k) + ' ' + str(m)/+ str(m) + ' ' + str(n) + ' ' + str(m)/g" \
                        -e "s/BVNNI=0/BVNNI=1/g" \
                        -e 's/TRB=0/TRB=1/g' \
                        ${HERE}/ace_k4_${OUTNAME} >${HERE}/${NEWNAME}
                      chmod 755 ${HERE}/${NEWNAME}
                    fi
                  fi

                  # ACE for BF8 and HF8, k=16
                  if [[ ( "$PREC" == 'BF8_BF8_F32_F32' || "$PREC" == 'BF8_BF8_F32_BF8' || "$PREC" == 'HF8_HF8_F32_F32' || "$PREC" == 'HF8_HF8_F32_HF8' || "$PREC" == 'BF8_HF8_F32_F32' || "$PREC" == 'HF8_BF8_F32_F32' || "$PREC" == 'BF8_HF8_F32_BF8' || "$PREC" == 'HF8_BF8_F32_HF8' || "$PREC" == 'BF8_HF8_F32_HF8' || "$PREC" == 'HF8_BF8_F32_BF8' ) && ("$UNARY_POSTOP" != '2') ]] ; then
                    if [[ ("$AVNNI" == '1') && ( "$TRA" == '1' ) ]] ; then
                      continue
                    fi
                    cp ${HERE}/${OUTNAME} ${HERE}/ace_k16_${OUTNAME}
                    sed 's/randnumm = rnd.sample(range(1,101,1), .*)/randnumm = rnd.sample(range(16,101,16), 4)/g' ${HERE}/ace_k16_${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/ace_k16_${OUTNAME}
                    sed 's/randnumk = rnd.sample(range(2,101,2), .*)/randnumk = rnd.sample(range(16,101,16), 4)/g' ${HERE}/ace_k16_${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/ace_k16_${OUTNAME}
                    sed 's/randnumn = rnd.sample(range(1,101,1), .*)/randnumn = rnd.sample(range(16,101,16), 4)/g' ${HERE}/ace_k16_${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/ace_k16_${OUTNAME}
                    sed 's/randnumn = rnd.sample(range(2,101,2), .*)/randnumn = rnd.sample(range(16,101,16), 4)/g' ${HERE}/ace_k16_${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/ace_k16_${OUTNAME}
                    if [ "$CVNNI" == '1' ] ; then
                      sed 's/randnumn = rnd.sample(range(4,101,4), .*)/randnumn = rnd.sample(range(16,101,16), 4)/g' ${HERE}/ace_k16_${OUTNAME} >${TMPFILE}
                      cp ${TMPFILE} ${HERE}/ace_k16_${OUTNAME}
                    fi
                    chmod 755 ${HERE}/ace_k16_${OUTNAME}

                    # create ACE scripts with B in VNNIT
                    if [[ ( "$TRA" == '0' ) && ( "$TRB" == '0' ) && ( "$AVNNI" == '1' ) ]] ; then
                      NEWNAME=ace_k16_bvnni_${OUTNAME}
                      NEWNAME="${NEWNAME/_nn_/_nt_}"
                      sed \
                        -e "s/+ str(m) + ' ' + str(k) + ' ' + str(m)/+ str(m) + ' ' + str(n) + ' ' + str(m)/g" \
                        -e "s/BVNNI=0/BVNNI=1/g" \
                        -e 's/TRB=0/TRB=1/g' \
                        ${HERE}/ace_k16_${OUTNAME} >${HERE}/${NEWNAME}
                      chmod 755 ${HERE}/${NEWNAME}
                    fi
                  fi

                  # ACE for MXBF8, MXHF8, MXINT8, MXBF6, MXHF6 and MXFP4 (k multiple of 32, only A in VNNI and B in VNNI and transposed)
                  if [[ ( "$PREC" == 'MXBF8_MXBF8_F32_F32' || "$PREC" == 'MXHF8_MXHF8_F32_F32' || "$PREC" == 'MXBF8_MXHF8_F32_F32' || "$PREC" == 'MXHF8_MXBF8_F32_F32' || "$PREC" == 'MXBF6_MXBF6_F32_F32' || "$PREC" == 'MXHF6_MXHF6_F32_F32' || "$PREC" == 'MXBF6_MXHF6_F32_F32' || "$PREC" == 'MXHF6_MXBF6_F32_F32' || "$PREC" == 'MXINT8_MXINT8_F32_F32' || "$PREC" == 'MXFP4_MXFP4_F32_F32' || "$PREC" == 'MXBF8_MXBF8_F32_MXBF8' || "$PREC" == 'MXFP4_MXFP4_F32_MXFP4' || "$PREC" == 'NVFP4_NVFP4_F32_F32' || "$PREC" == 'FMXFP4_FMXFP4_F32_F32' || "$PREC" == 'MXINT4_MXINT4_F32_F32' || "$PREC" == 'MXINT4_MXUINT4_F32_F32' || "$PREC" == 'MXUINT4_MXINT4_F32_F32' || "$PREC" == 'MXUINT4_MXUINT4_F32_F32' || "$PREC" == 'FMXINT4_FMXINT4_F32_F32' || "$PREC" == 'FMXINT4_FMXUINT4_F32_F32' || "$PREC" == 'FMXUINT4_FMXINT4_F32_F32' || "$PREC" == 'FMXUINT4_FMXUINT4_F32_F32' || "$PREC" == 'MXINT8_MXUINT8_F32_F32' || "$PREC" == 'MXUINT8_MXINT8_F32_F32' || "$PREC" == 'MXUINT8_MXUINT8_F32_F32' ) && ("$UNARY_POSTOP" == '0') && ("$BINARY_POSTOP" == '0') ]] ; then
                    if [[ ( "$TRA" == '0' ) && ( "$TRB" == '0' ) && ( "$AVNNI" == '1' ) ]] ; then
                      # MX types scale a 32-element block along k, NVFP4 a 16-element one, so k must be a multiple of that
                      MXKBLOCK=32
                      if [[ ( "$PREC" == 'NVFP4_NVFP4_F32_F32' || "$PREC" == 'FMXFP4_FMXFP4_F32_F32' || "$PREC" == 'FMXINT4_FMXINT4_F32_F32' || "$PREC" == 'FMXINT4_FMXUINT4_F32_F32' || "$PREC" == 'FMXUINT4_FMXINT4_F32_F32' || "$PREC" == 'FMXUINT4_FMXUINT4_F32_F32' ) ]] ; then
                        MXKBLOCK=16
                      fi
                      ACEK="acemx_k${MXKBLOCK}"
                      cp ${HERE}/${OUTNAME} ${HERE}/${ACEK}_${OUTNAME}
                      sed 's/randnumm = rnd.sample(range(1,101,1), .*)/randnumm = rnd.sample(range(16,101,16), 4)/g' ${HERE}/${ACEK}_${OUTNAME} >${TMPFILE}
                      cp ${TMPFILE} ${HERE}/${ACEK}_${OUTNAME}
                      # For C in MX format (A=B=C MX), M (and thus ldc in the eqld case) must be a multiple of 32
                      if [[ ( "$PREC" == 'MXBF8_MXBF8_F32_MXBF8' || "$PREC" == 'MXFP4_MXFP4_F32_MXFP4' ) ]] ; then
                        sed 's/randnumm = rnd.sample(range(16,101,16), 4)/randnumm = rnd.sample(range(32,101,32), 3)/g' ${HERE}/${ACEK}_${OUTNAME} >${TMPFILE}
                        cp ${TMPFILE} ${HERE}/${ACEK}_${OUTNAME}
                      fi
                      sed "s/randnumk = rnd.sample(range([0-9]*,101,[0-9]*), .*)/randnumk = rnd.sample(range(${MXKBLOCK},101,${MXKBLOCK}), 3)/g" ${HERE}/${ACEK}_${OUTNAME} >${TMPFILE}
                      cp ${TMPFILE} ${HERE}/${ACEK}_${OUTNAME}
                      sed 's/randnumn = rnd.sample(range(1,101,1), .*)/randnumn = rnd.sample(range(16,101,16), 4)/g' ${HERE}/${ACEK}_${OUTNAME} >${TMPFILE}
                      cp ${TMPFILE} ${HERE}/${ACEK}_${OUTNAME}
                      sed 's/randnumn = rnd.sample(range(2,101,2), .*)/randnumn = rnd.sample(range(16,101,16), 4)/g' ${HERE}/${ACEK}_${OUTNAME} >${TMPFILE}
                      cp ${TMPFILE} ${HERE}/${ACEK}_${OUTNAME}

                      # create ACE script with B in VNNIT
                      NEWNAME=${ACEK}_bvnni_${OUTNAME}
                      NEWNAME="${NEWNAME/_nn_/_nt_}"
                      sed \
                        -e "s/+ str(m) + ' ' + str(k) + ' ' + str(m)/+ str(m) + ' ' + str(n) + ' ' + str(m)/g" \
                        -e "s/BVNNI=0/BVNNI=1/g" \
                        -e 's/TRB=0/TRB=1/g' \
                        -e 's/addrbr/strdbr/g' \
                        -e 's/offsbr/strdbr/g' \
                        ${HERE}/${ACEK}_${OUTNAME} >${HERE}/${NEWNAME}
                      chmod 755 ${HERE}/${NEWNAME}
                      rm -f ${HERE}/${ACEK}_${OUTNAME}
                      rm -f ${HERE}/${OUTNAME}
                      continue
                    fi
                  fi

                  # MX x MX only supports the A-VNNI / B-VNNI-and-transposed layout, so drop any
                  # remaining plain base script (e.g. UNARY_POSTOP=2 which has no ACE variant)
                  if [[ ( "$PREC" == 'MXBF8_MXBF8_F32_F32' || "$PREC" == 'MXHF8_MXHF8_F32_F32' || "$PREC" == 'MXBF8_MXHF8_F32_F32' || "$PREC" == 'MXHF8_MXBF8_F32_F32' || "$PREC" == 'MXBF6_MXBF6_F32_F32' || "$PREC" == 'MXHF6_MXHF6_F32_F32' || "$PREC" == 'MXBF6_MXHF6_F32_F32' || "$PREC" == 'MXHF6_MXBF6_F32_F32' || "$PREC" == 'MXINT8_MXINT8_F32_F32' || "$PREC" == 'MXFP4_MXFP4_F32_F32' || "$PREC" == 'MXBF8_MXBF8_F32_MXBF8' || "$PREC" == 'MXFP4_MXFP4_F32_MXFP4' || "$PREC" == 'NVFP4_NVFP4_F32_F32' || "$PREC" == 'FMXFP4_FMXFP4_F32_F32' || "$PREC" == 'MXINT4_MXINT4_F32_F32' || "$PREC" == 'MXINT4_MXUINT4_F32_F32' || "$PREC" == 'MXUINT4_MXINT4_F32_F32' || "$PREC" == 'MXUINT4_MXUINT4_F32_F32' || "$PREC" == 'FMXINT4_FMXINT4_F32_F32' || "$PREC" == 'FMXINT4_FMXUINT4_F32_F32' || "$PREC" == 'FMXUINT4_FMXINT4_F32_F32' || "$PREC" == 'FMXUINT4_FMXUINT4_F32_F32' || "$PREC" == 'MXINT8_MXUINT8_F32_F32' || "$PREC" == 'MXUINT8_MXINT8_F32_F32' || "$PREC" == 'MXUINT8_MXUINT8_F32_F32' ) ]] ; then
                    rm -f ${HERE}/${OUTNAME}
                    continue
                  fi

                  # remove env variable
                  if [ "$STACK" == '0' ] ; then
                    sed "/export LIBXSMM_ENV_VAR=1/d" ${HERE}/${OUTNAME} >${TMPFILE}
                    cp ${TMPFILE} ${HERE}/${OUTNAME}
                  fi

                  chmod 755 ${HERE}/${OUTNAME}

                done
              done
            done
          done
        done
      done
    done
  done
done
