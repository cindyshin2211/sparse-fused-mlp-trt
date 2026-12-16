#!/bin/bash
# unfused_trt.sh <key> <timm name> <batch> — TensorRT 2:4 with GELU fusion broken, against the default TensorRT 2:4 engine and our kernel.
#   A = TensorRT 2:4 (GELU fused). B = same graph with the GELU subgraph replaced by GeluAsPlugin (a separate element-wise kernel),
#   which breaks the fusion without adding a network output. C = our sparse fc1 + fused GELU kernel (tile from grid.sh, or TILE=...).
#   CLEANB_SF=1: sequence-first graph (export.py SF=1 SFA=A; ours with SURG_PT=0), which removes the transposes at the plugin boundary. Result names get the suffix _sf.
#   CLEANB_CS="D E" selects variants (default "A B C"). D = graph of B with sparsity off (NOSPARSE=1), E = graph of A with sparsity off.
#   With CLEANB_CS set, results are appended to the existing jsonl.
#   Three interleaved builds per variant, timed with CUDA Graph (rg4.py). Build 1 also records the sparse candidates, the choices and the number of sparse kernels of A and B (SPJ).
#   The outputs of B and C are compared with A (relative error, top-1 agreement).
set -u; X=$(cd $(dirname $0) && pwd); G=$X/../bench; source $X/../env.sh; k=$1 tn=$2 B=$3; cd $X; mkdir -p res
case $tn in deit_small*|deit3_small*|cait_s24*) sz=S;; deit_base*|deit3_base*|beit_base*|vit_base*|mixer_b16*) sz=B;; vit_large*|deit3_large*|mixer_l16*) sz=L;; vit_huge*) sz=H;; *) exit 1;; esac
case $tn in *_384) T=577;; vit_huge_patch14*) T=257;; *) T=197;; esac; R=$((B*T)); NP=6000; [ $R -gt 6000 ] && NP=25600; [ $R -gt 25600 ] && NP=74000
PT=1; case $tn in mixer*) PT=0;; esac; SFX=""; [ "${CLEANB_SF:-0}" = 1 ] && { SFX=_sf; PT=0; }
t=${TILE:-$(cat $G/res/$k.sf.tile $G/res/$k.tile 2>/dev/null | head -1)}; v=RLW; case $t in *_256x128_s2) v=RLROTW;; esac; SF=$X/../kernel/so/rl/$sz/$t/${v}_np$NP/p.so
GS=$X/libgelu_as.so; [ -f $SF ] && [ -f $GS ] || { echo "$(date +%m-%d_%H:%M) $k cleanb missing so" >> progress.log; exit 1; }
eval "$ENVCMD" > /dev/null 2>&1; export LD_LIBRARY_PATH=$LP FUSED_FC2_SPLITK=1 PYTHONWARNINGS=ignore HF_HOME=${HFH:-/dev/shm/hf_cf1}
CKP=$(bash $G/warm.sh $k.cleanb); trap "kill $CKP 2>/dev/null" EXIT
W=$WROOT/cleanb$SFX/$k; mkdir -p $W/tmp; export TMPDIR=$W/tmp; out=$X/res/$k.cleanb$SFX.jsonl; ER=$X/res/$k.cleanb${SFX}_err.txt; CS="${CLEANB_CS:-A B C}"; [ -z "${CLEANB_CS:-}" ] && { : > $out; : > $ER; }
echo "$(date +%m-%d_%H:%M) $k cleanb$SFX start tile $t (GPU ${CUDA_VISIBLE_DEVICES:-?})" >> progress.log
( cd $W && { [ -f m.onnx ] || { if [ -n "$SFX" ]; then SF=1 SFA=A BATCH=$B $PY $G/export.py $tn m.onnx m.json; else BATCH=$B $PY $G/export.py $tn m.onnx m.json; fi; }; } && $PY $X/gelu_swap.py m.onnx mg.onnx && rm -rf data && SURG_PT=$PT SURG_LN1=1 $PY $G/surg_res3.py m.onnx m.json rl.onnx 384 ) > res/$k.cleanb${SFX}_prep.log 2>&1 || { echo "$(date +%H:%M) $k cleanb preparation failed" >> progress.log; exit 1; }
for b in 1 2 3; do for c in $CS; do pl=$W/e.plan; rm -f $pl; ns=0
  case $c in A) on=m.onnx; so=$GS;; B) on=mg.onnx; so=$GS;; C) on=rl.onnx; so=$SF;; D) on=mg.onnx; so=$GS; ns=1;; E) on=m.onnx; so=$GS; ns=1;; esac
  spj=""; [ $b = 1 ] && [ $c != C ] && spj=$X/res/$k.cleanb$SFX.$c.sp.json
  ( cd $W && NOSPARSE=$ns SPJ=$spj timeout 3h $PY $G/be_cf.py $on $pl $so > $W/build_$c.log 2>&1 ) || true
  [ -f $pl ] || { echo "{\"k\":\"$k\",\"c\":\"$c\",\"b\":$b,\"g\":null,\"why\":\"build failed\"}" >> $out; tail -3 $W/build_$c.log >> $ER; continue; }
  g=$(cd $W && timeout 2h $PY $G/rg4.py $pl $so g $W/o_${c}_$b.pt 2>>$ER | grep "^{" | tail -1)
  echo "{\"k\":\"$k\",\"c\":\"$c\",\"b\":$b,\"g\":${g:-null}}" >> $out; rm -f $pl; done
  $PY - $W $k $b >> $ER 2>&1 <<"P"
import torch,sys; W,k,b=sys.argv[1:4]
import os
if not os.path.exists(f"{W}/o_A_{b}.pt"): sys.exit(0)
a=torch.load(f"{W}/o_A_{b}.pt",weights_only=True)
for c in ("B","C","D","E"):
  try: o=torch.load(f"{W}/o_{c}_{b}.pt",weights_only=True)
  except Exception: print(k,c,b,"no output"); continue
  print(k,c,b,"vsA %.2e"%((o-a).norm()/a.norm()),"top1",(o.argmax(-1)==a.argmax(-1)).float().mean().item(),"nan",bool(o.isnan().any()))
P
  echo "$(date +%H:%M) $k cleanb$SFX build $b done" >> progress.log; done
rm -rf $W; echo "$(date +%m-%d_%H:%M) $k cleanb$SFX done" >> progress.log
