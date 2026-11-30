#!/usr/bin/env bash

TESTFILE1=$(mktemp)

if [ -x "$(command -v python3)" ]; then
  PYTHON=$(command -v python3)
else
  PYTHON=$(command -v python)
fi

${PYTHON} << END
import random as rnd
import time as time
rnd.seed(time.time())
randnum = rnd.sample(range(1,101), SAMPLESIZE)
f1 = open("${TESTFILE1}", "w+")
for bc in randnum:
    bn = rnd.randint(1, 8)
    line = str(bc) + '_' + str(bn) + '_' \
         + str(bc * rnd.randint(1, 4)) + '_' + str(bn * rnd.randint(1, 8)) + '\n'
    f1.write(line)
f1.close()
END

PREC_IN=0
PREC_OUT=0

for i in `cat ${TESTFILE1}`
do
  BC=`echo ${i} | awk -F"_" '{print $1}'`
  BN=`echo ${i} | awk -F"_" '{print $2}'`
  C=`echo ${i} | awk -F"_" '{print $3}'`
  N=`echo ${i} | awk -F"_" '{print $4}'`
  echo ${BC} ${BN} ${C} ${N}
  ${BIN_INSTR_TOOL} ./eltwise_unary_reduce ${BC} ${N} ${C} 1 0 0 0 ${PREC_IN} 0 0 0 0 0 ${BN} ${PREC_OUT}
done

rm ${TESTFILE1}
