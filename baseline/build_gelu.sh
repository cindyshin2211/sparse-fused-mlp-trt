#!/bin/bash
# build_gelu.sh — build gelu_plugin.cu (GeluAsPlugin, a standalone element-wise GELU TensorRT plugin) into libgelu_as.so, using the B_* toolchain settings of env.sh.
set -u; X=$(cd $(dirname $0) && pwd); source $X/../env.sh; export PATH=$(dirname $B_NVCC):$PATH
$B_NVCC ${B_CCBIN:+-ccbin $B_CCBIN} -arch=$B_ARCH -std=c++17 -O3 -shared -Xcompiler -fPIC -I $B_TRTINC -I $B_CUDAINC $X/gelu_plugin.cu -L$B_TRTLIB -l:$B_TRTSO -L$B_CUDALIB -lcudart -o $X/libgelu_as.so && echo "OK $CHIP $(md5sum < $X/gelu_plugin.cu | cut -c1-8)"
