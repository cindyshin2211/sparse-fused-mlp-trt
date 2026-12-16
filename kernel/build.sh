#!/bin/bash
# build.sh <config> <tile...> - build the plugin .so for one configuration and one or more tile configurations.
#   One kernel source for every model, precision and GPU. Toolchain settings (B_*) come from ../env.sh.
#   config:
#     rl:<S|B|L|H>:<NP>           vision FP16 (ViT, DeiT, CaiT, BEiT, Mixer channel MLP). Variant RLW; fc2 256x128_s2 builds RLROTW.
#     f16gpt2:<NP>                GPT-2 medium FP16 (FusedMlpR 4096/1024, no residual/LN in the plugin, erf GELU)
#     f16glu:<NP>                 Gemma-2B FP16 GeGLU (FusedMlpS, -DFC1_GEGLU, dimensions are plugin attributes)
#     i8:<vitL|deitB|gpt2m>:<NP>  INT8 I8LnMlpSparse (LN2+Q -> fc1 + tanh GELU + Q -> fc2 + residual)
#     i8d:<...>:<NP>              same, with dense fc2 (-DFC2_DENSE2)
#     i8glu:<NP>                  Gemma-2B INT8 I8RmsGluSparse (RMSNorm+Q -> GeGLU fc1 + Q -> down + residual)
#   NP is the upper bound on rows (batch x tokens): 6000, 25600 or 74000.
#   Tile: <fc1 tile>[s<stages>]_<fc2 tile>_s<stages>, for example 128x64s4_64x32_s3 (fc1 stages default to 3).
#   B_ARCH and B_XF come from env.sh (RTX 5090: B_XF="-DACC16").
#   K5X="<extra -D flags>" K5TAG=<suffix> builds a variant into a folder with that suffix (for example K5X=-DFC1_DENSE2 K5TAG=dn).
#   I8XF="<extra INT8 flags>" I8XT=<path tag> does the same for the INT8 configurations.
#   Output: so/<config path>/<tile>/.../{k.o,p.so,log} (log has ptxas -v output). Existing p.so is skipped. B_JOBS builds run in parallel.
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
        x="$x ${I8XF:-}"
        DM="-DMLP_M1=$H -DMLP_K1=$D -DMLP_M2=$D -DMLP_K2=$H"; DATA=mx; O=$G/so/$kind${I8XT:-}/$a1/$n/np$NP;;
    i8glu) NP=$a1; x="-DMLP_INT8 -DI8_GLU -DI8_RMS"; o3="-O3 -ftz=true"; PC=k5/fused_mlp_i8_plugin.cpp; PX="-DWITH_LN -DI8_GLU"
        DM="-DMLP_M1=32768 -DMLP_K1=2048 -DMLP_M2=2048 -DMLP_K2=16384"; DATA=mx; O=$G/so/i8glu/$n/np$NP;;
    *) echo "unknown config $cfg"; return 1;; esac
  x="$x ${K5X:-}"; [ -n "${K5TAG:-}" ] && O=${O}_${K5TAG}
  [ -f $O/p.so ] && return 0; mkdir -p $O
  DF="-DMLP_CLASS=$CL -DMLP_DATA=\\\"$DATA\\\" $DM -DN_PAD_MAX=$NP"
  eval $B_NVCC ${B_CCBIN:+-ccbin $B_CCBIN} -arch=$B_ARCH -std=c++17 $o3 -Xptxas -v $PAPER_BASE $F $(tf $f1 1) $(tf $f2 2) -DST1=$s1 -DST2=$s $x $DF -Xcompiler -fPIC -c $inc k5/fused_mlp.cu -o $O/k.o > $O/log 2>&1 &&
  $B_CXX -std=c++17 -O2 -shared -fPIC -I k5 -I $B_TRTINC -I $B_CUDAINC $x $PX -DMLP_CLASS=$CL $DM $PC $O/k.o -L$B_TRTLIB -l:$B_TRTSO -L$B_CUDALIB -lcudart -o $O/p.so >> $O/log 2>&1 && echo "OK $cfg $n" || { echo "FAIL $cfg $n: $(grep -m2 error $O/log | tr '\n' ' ' | cut -c1-240)"; rm -f $O/p.so; }; }
for n in "$@"; do one $n & while [ $(jobs -r | wc -l) -ge ${B_JOBS:-4} ]; do sleep 3; done; done; wait
