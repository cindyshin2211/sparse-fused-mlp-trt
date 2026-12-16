#!/bin/bash
# ablation_2x2.sh <key> <timm name> <batch> — 2x2 ablation (sparse/dense fc1 x fused/unfused GELU) plus TensorRT 2:4 and four fair-dense candidates.
#   All variants use one tile: TILE=..., else res/<key>.sf.tile or res/<key>.tile, else the batch-1 tile of the same model. Three interleaved builds per variant.
#     trt = TensorRT 2:4 on the original graph (TensorRT picks a dense fc1 with fused GELU)
#     SF  = final kernel: sparse fc1 + GELU epilogue                        kernel/so/rl/<size>/<tile>/<v>_np<NP>/p.so
#     SU  = SF with -DFC1_UNFUSED (bias epilogue + separate GELU kernel)    ..._uf
#     DF  = SF with -DFC1_DENSE2 (dense fc1 main loop, same tile, stages and epilogue)   ..._dn
#     DU  = -DFC1_DENSE2 -DFC1_UNFUSED                                      ..._dnuf
#     DK1-DK4 = fair-dense candidates: dense fc1 with K tile 32 (-DFC1_DENSE2 -DTB1_K=32 -DWP1_K=32) and fc1 tiles 128x64 st4, 128x64 st5, 128x128 st4, 64x64 st4; fc2 keeps the grid tile
#               (fair sparse effect = SF / min(DF, DK*))
#   All variants are built from the same source and differ only in the K5X flags. fc2 is sparse in all of them. Timing: CUDA Graph median (rg4.py).
#   FCN3_CS="SF DF DU" measures only the listed variants and skips the DK builds.
#   Output: res/<key>.fcn3.jsonl (k,c,tile,b,g), res/<key>.fcn3_err.txt (rel, top-1 agreement and NaN against trt)
set -u; G=$(cd $(dirname $0) && pwd); source $G/../env.sh; k=$1 tn=$2 B=$3; cd $G; mkdir -p res
case $tn in deit_small*|deit3_small*|cait_s24*) sz=S;; deit_base*|deit3_base*|beit_base*|vit_base*|mixer_b16*) sz=B;; vit_large*|deit3_large*|mixer_l16*) sz=L;; vit_huge*) sz=H;; *) echo "unknown model size $tn"; exit 1;; esac
case $tn in *_384) T=577;; vit_huge_patch14*) T=257;; *) T=197;; esac; R=$((B*T)); NP=6000; [ $R -gt 6000 ] && NP=25600; [ $R -gt 25600 ] && NP=74000
PT=1; case $tn in mixer*) PT=0;; esac
t=${TILE:-$(cat res/$k.sf.tile res/$k.tile 2>/dev/null | head -1)}; [ -n "$t" ] || t=$(cat res/${k%_b*}_b1.sf.tile res/${k%_b*}_b1.tile 2>/dev/null | head -1); [ -n "$t" ] || { echo "$(date +%m-%d_%H:%M) $k fcn3 no tile" >> progress.log; exit 1; }
v=RLW; case $t in *_256x128_s2) v=RLROTW;; esac; K5=$G/../kernel; D=$K5/so/rl/$sz/$t/${v}_np$NP
declare -A SO=([SF]=$D/p.so [SU]=${D}_uf/p.so [DF]=${D}_dn/p.so [DU]=${D}_dnuf/p.so)
f2=${t#*_}; DKT=(128x64s4_$f2 128x64s5_$f2 128x128s4_$f2 64x64s4_$f2); i=1
[ -n "${FCN3_CS:-}" ] && DKT=(); for x in ${DKT[@]}; do vx=RLW; case $x in *_256x128_s2) vx=RLROTW;; esac; SO[DK$i]=$K5/so/rl/$sz/$x/${vx}_np${NP}_dk32/p.so
  [ -f ${SO[DK$i]} ] || K5X="-DFC1_DENSE2 -DTB1_K=32 -DWP1_K=32" K5TAG=dk32 bash $K5/build.sh rl:$sz:$NP $x; i=$((i+1)); done
exec 9>$K5/.lockfcn3; flock 9   # two runs on the same machine must not build the same .so at once
[ -f ${SO[SF]} ] || bash $K5/build.sh rl:$sz:$NP $t
[ -f ${SO[SU]} ] || K5X=-DFC1_UNFUSED K5TAG=uf bash $K5/build.sh rl:$sz:$NP $t
[ -f ${SO[DF]} ] || K5X=-DFC1_DENSE2 K5TAG=dn bash $K5/build.sh rl:$sz:$NP $t
[ -f ${SO[DU]} ] || K5X="-DFC1_DENSE2 -DFC1_UNFUSED" K5TAG=dnuf bash $K5/build.sh rl:$sz:$NP $t
flock -u 9; exec 9>&-
for c in SF SU DF DU; do [ -f ${SO[$c]} ] || { echo "$(date +%m-%d_%H:%M) $k fcn3 missing so $c ($t)" >> progress.log; exit 1; }; done
eval "$ENVCMD" > /dev/null 2>&1; export LD_LIBRARY_PATH=$LP FUSED_FC2_SPLITK=1 PYTHONWARNINGS=ignore HF_HOME=${HFH:-/dev/shm/hf_cf1}
CKP=$(bash $G/warm.sh $k.fcn3); trap "kill $CKP 2>/dev/null" EXIT
W=$WROOT/fcn3/$k; mkdir -p $W/tmp; export TMPDIR=$W/tmp; out=$G/res/$k.fcn3.jsonl; : > $out; ER=$G/res/$k.fcn3_err.txt; : > $ER
echo "$(date +%m-%d_%H:%M) $k fcn3 start tile $t NP $NP (GPU ${CUDA_VISIBLE_DEVICES:-?})" >> progress.log
( cd $W && { [ -f m.onnx ] || BATCH=$B $PY $G/export.py $tn m.onnx m.json; } && rm -rf data && SURG_PT=$PT SURG_LN1=1 $PY $G/surg_res3.py m.onnx m.json rl.onnx 384 ) > res/$k.fcn3_prep.log 2>&1 || { echo "$(date +%H:%M) $k fcn3 preparation failed" >> progress.log; exit 1; }
if [ -n "${FCN3_CS:-}" ]; then CS=$FCN3_CS; else CS="trt SF SU DF DU"; for i in 1 2 3 4; do [ -f ${SO[DK$i]} ] && CS="$CS DK$i"; done; fi
for b in 1 2 3; do for c in $CS; do pl=$W/e.plan; rm -f $pl
  if [ $c = trt ]; then so=${SO[SF]}; ( cd $W && timeout 3h $PY $G/be_cf.py m.onnx $pl > /dev/null 2>&1 ); else so=${SO[$c]}; ( cd $W && timeout 3h $PY $G/be_cf.py rl.onnx $pl $so > $W/build_$c.log 2>&1 ); fi
  [ -f $pl ] || { echo "{\"k\":\"$k\",\"c\":\"$c\",\"tile\":\"$t\",\"b\":$b,\"g\":null,\"why\":\"build failed\"}" >> $out; continue; }
  g=$(cd $W && timeout 2h $PY $G/rg4.py $pl $so g $W/o_${c}_$b.pt 2>>$ER | grep "^{" | tail -1)
  echo "{\"k\":\"$k\",\"c\":\"$c\",\"tile\":\"$t\",\"b\":$b,\"g\":${g:-null}}" >> $out; rm -f $pl; done
  $PY - $W $k $b >> $ER 2>&1 <<"P"
import sys,torch; W,k,b=sys.argv[1:4]
t=torch.load(f"{W}/o_trt_{b}.pt",weights_only=True)
for c in ("SF","SU","DF","DU","DK1","DK2","DK3","DK4"):
  try: o=torch.load(f"{W}/o_{c}_{b}.pt",weights_only=True)
  except Exception: print(k,c,b,"no output"); continue
  print(k,c,b,"vsTRT %.2e"%((o-t).norm()/t.norm()),"top1",(o.argmax(-1)==t.argmax(-1)).float().mean().item(),"nan",bool(o.isnan().any()))
P
  echo "$(date +%H:%M) $k fcn3 build $b done" >> progress.log; done
rm -rf $W; echo "$(date +%m-%d_%H:%M) $k fcn3 done" >> progress.log
