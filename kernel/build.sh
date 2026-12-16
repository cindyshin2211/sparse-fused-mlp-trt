#!/bin/bash
# build.sh <config> <tile...> — build the plugin .so for one model size and one or more tile configurations.
#   config: rl:<S|B|L|H>:<NP> (vision FP16; NP = upper bound on batch x tokens: 6000, 25600 or 74000), f16gpt2:<NP>, f16glu:<NP>, i8:<size>:<NP>, i8glu:<NP>
#   K5X="<extra -D flags>" K5TAG=<suffix> builds a variant into a separate folder. Output: kernel/so/<config>/<tile>/.../p.so
#   (original development notes below, in Korean)
# bk5.sh <구성> <타일...> — 11/22 단일 소스 k5 빌드. 모든 모델 · 정밀도 · 칩 공통. 칩 설정은 chip.env (각 칩 grid-1121/chip.env 와 같은 B_*).
#   구성 (플래그는 기존 빌드 스크립트와 글자까지 같게 맞췄다 → SASS 비교로 기존 결과 유효성 확인, docs/최신/커널/2026-11-22_커널소스_단일화_k5.md):
#     rl:<S|B|L|H>:<NP>   비전 FP16 (ViT · DeiT · CaiT · BEiT · Mixer channel MLP). RLW, fc2 256x128_s2 는 RLROTW.  ← grid-1121/build_grid.sh
#     f16gpt2:<NP>        GPT-2 medium FP16 (FusedMlpR 4096/1024, RESLN 없음, GELU erf).                 ← llmgrid-1122/build.sh mlp
#     f16glu:<NP>         Gemma-2B FP16 GeGLU (FusedMlpS, -DFC1_GEGLU, 차원은 플러그인 속성).           ← llmgrid-1122/build.sh glu (= swiglu-1112 build_glu.sh)
#     i8:<vitL|deitB|gpt2m>:<NP>  INT8 I8LnMlpSparse (LN2+Q → fc1+tanh GELU+Q (FC1_DIRECT) → fc2+잔차).       ← uni-a6000-1120/build_uni.sh I8
#     i8d:<...>:<NP>      위와 같고 fc2 만 dense (FC2_DENSE2, sparse 몫 대조).                            ← build_uni.sh I8D
#     i8glu:<NP>          Gemma-2B INT8 I8RmsGluSparse (RMSNorm+Q → GeGLU fc1+Q → down+잔차, -DI8_GLU -DI8_RMS). 11/22 신규
#   arch · ACC16 (5090) 는 chip.env 의 B_ARCH · B_XF. 5090 누산기 스필 수정은 ACC16 이면 자동 (K5_EPI_UNROLL).
#   K5X=<추가 플래그> K5TAG=<폴더 접미사> (11/22, 예 K5X=-DSPLITK_RES K5TAG=skres).
#   출력 so/<구성 경로>/<타일>/{k.o,p.so,log} (-Xptxas -v 로그). 이미 p.so 가 있으면 건너뜀. 동시 B_JOBS 개.
set -u; G=$(cd $(dirname $0) && pwd); source $G/../env.sh; cfg=$1; shift; cd $G/src
export PATH=$(dirname $B_NVCC):$PATH LD_LIBRARY_PATH=$B_CUDALIB:$B_TRTLIB
. k5/config.sh
declare -A T=([128x128]="128 64 128 64" [256x128]="256 64 128 64" [128x64]="128 64 64 32" [64x64]="64 32 64 32" [128x32]="128 64 32 16" [64x32]="64 32 32 16" [256x64]="256 64 64 32" [128x256]="128 64 256 64")
declare -A MD=([S]="1536 384" [B]="3072 768" [L]="4096 1024" [H]="5120 1280" [vitL]="4096 1024" [deitB]="3072 768" [gpt2m]="4096 1024")
tf(){ read a b c e <<<"${T[$1]}"; echo "-DTB$2_M=$a -DWP$2_M=$b -DTB$2_N=$c -DWP$2_N=$e"; }
ROT="-DMLOOP_OPT -DMLOOP_NOMASK=1 -DMLOOP_ROT2=1 -DFC2_EPI_SMEM_MAX=65536"
F="-DFC2_SPLITK -DFC1_GELU_AS -DFC2_DIRECT -DH_TOKEN -DNO_EVT"; inc="-I k5 -I kroot -I $B_CUT -I $B_CUTU"
IFS=: read kind a1 a2 <<<"$cfg"
one(){ n=$1; f1=${n%%_*}; s1=3; case $f1 in *s*) s1=${f1#*s}; f1=${f1%s*};; esac; r=${n#*_}; f2=${r%_s*}; s=${n##*_s}
  o3=""; PC=k5/fused_mlp_plugin.cpp; PX=""; CL=FusedMlpR
  case $kind in
    rl) read H D <<<"${MD[$a1]}"; NP=$a2; v=RLW; x="-DMLP_RESLN -DRES_PREFETCH -DMLP_LN1 -DLN_WARP"; case $n in *_256x128_s2) v=RLROTW; x="$x $ROT";; esac; x="$x -DSHARED_BUF ${B_XF:-}"
        DM="-DMLP_M1=$H -DMLP_K1=$D -DMLP_M2=$D -DMLP_K2=$H"; DATA=mx; O=$G/so/rl/$a1/$n/${v}_np$NP;;
    f16gpt2) NP=$a1; x="${B_XF:-}"; case $n in *_256x128_s2) x="$x $ROT";; esac; DM="-DMLP_M1=4096 -DMLP_K1=1024 -DMLP_M2=1024 -DMLP_K2=4096"; DATA=mx; O=$G/so/f16gpt2/$n/np$NP;;
    f16glu) NP=$a1; x="${B_XF:-} -DFC1_GEGLU"; case $n in *_256x128_s2) x="$x $ROT";; esac; DM=""; DATA=ll; CL=FusedMlpS; O=$G/so/f16glu/$n/np$NP;;
    i8|i8d) read H D <<<"${MD[$a1]}"; NP=$a2; x="-DMLP_INT8 -DFC1_DIRECT"; [ $kind = i8d ] && x="$x -DFC2_DENSE2"; o3="-O3 -ftz=true"; PC=k5/fused_mlp_i8_plugin.cpp; PX="-DWITH_LN"
        x="$x ${I8XF:-}"   # 11/22 I8XF=<추가 플래그> I8XT=<경로 꼬리표> (INT8 batch 수정 시험: -DI8_FC1_SMEM0 · -DEPI_UNROLL). 비우면 기존과 같다
        DM="-DMLP_M1=$H -DMLP_K1=$D -DMLP_M2=$D -DMLP_K2=$H"; DATA=mx; O=$G/so/$kind${I8XT:-}/$a1/$n/np$NP;;
    i8glu) NP=$a1; x="-DMLP_INT8 -DI8_GLU -DI8_RMS"; o3="-O3 -ftz=true"; PC=k5/fused_mlp_i8_plugin.cpp; PX="-DWITH_LN -DI8_GLU"
        DM="-DMLP_M1=32768 -DMLP_K1=2048 -DMLP_M2=2048 -DMLP_K2=16384"; DATA=mx; O=$G/so/i8glu/$n/np$NP;;
    *) echo "구성 $cfg?"; return 1;; esac
  x="$x ${K5X:-}"; [ -n "${K5TAG:-}" ] && O=${O}_${K5TAG}   # 11/22: 추가 플래그 K5X (예 -DSPLITK_RES), 출력 폴더 접미사 K5TAG
  [ -f $O/p.so ] && return 0; mkdir -p $O
  DF="-DMLP_CLASS=$CL -DMLP_DATA=\\\"$DATA\\\" $DM -DN_PAD_MAX=$NP"
  eval $B_NVCC ${B_CCBIN:+-ccbin $B_CCBIN} -arch=$B_ARCH -std=c++17 $o3 -Xptxas -v $PAPER_BASE $F $(tf $f1 1) $(tf $f2 2) -DST1=$s1 -DST2=$s $x $DF -Xcompiler -fPIC -c $inc k5/fused_mlp.cu -o $O/k.o > $O/log 2>&1 &&
  $B_CXX -std=c++17 -O2 -shared -fPIC -I k5 -I $B_TRTINC -I $B_CUDAINC $x $PX -DMLP_CLASS=$CL $DM $PC $O/k.o -L$B_TRTLIB -l:$B_TRTSO -L$B_CUDALIB -lcudart -o $O/p.so >> $O/log 2>&1 && echo "OK $cfg $n" || { echo "FAIL $cfg $n: $(grep -m2 error $O/log | tr '\n' ' ' | cut -c1-240)"; rm -f $O/p.so; }; }
for n in "$@"; do one $n & while [ $(jobs -r | wc -l) -ge ${B_JOBS:-4} ]; do sleep 3; done; done; wait
