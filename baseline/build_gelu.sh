#!/bin/bash
# build_gelu.sh — build gelu_plugin.cu into libgelu_as.so (standalone element-wise GELU TensorRT plugin).
#   (original development notes below, in Korean)
# bgelu.sh — 11/28: gelu_plugin.cu (GeluAsPlugin) 를 이 칩용 libgelu_as.so 로 빌드 (k5-1122/chip.env 의 B_* 를 쓴다). Ada 판은 다른 세션이 만들었다.
set -u; X=$(cd $(dirname $0) && pwd); source $X/../env.sh; export PATH=$(dirname $B_NVCC):$PATH
$B_NVCC ${B_CCBIN:+-ccbin $B_CCBIN} -arch=$B_ARCH -std=c++17 -O3 -shared -Xcompiler -fPIC -I $B_TRTINC -I $B_CUDAINC $X/gelu_plugin.cu -L$B_TRTLIB -l:$B_TRTSO -L$B_CUDALIB -lcudart -o $X/libgelu_as.so && echo "OK $CHIP $(md5sum < $X/gelu_plugin.cu | cut -c1-8)"
