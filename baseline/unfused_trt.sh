#!/bin/bash
# unfused_trt.sh <key> <timm name> <batch> — A = TensorRT 2:4 (GELU fused), B = same graph with GELU as a standalone plugin (fusion broken, no extra output), C = our kernel.
#   CLEANB_SF=1 uses the sequence-first graph (as in the paper). CLEANB_CS="D E" adds the dense (sparsity off) versions of B and A.
#   (original development notes below, in Korean)
# cleanb.sh <키> <timm 이름> <batch> — 11/28 ISPASS RQ1 깨끗한 B 실측. fcn3.sh 와 같은 틀.
#   A = TRT 2:4 기본 (원본 그래프, GELU 융합). B = 같은 그래프에서 GELU 부분 그래프를 GeluAsPlugin (별도 원소별 커널) 으로 바꿔
#   추가 출력 없이 융합을 끊은 TRT 2:4. C = 우리 sparse + GELU 융합 (k5 SF, 그리드 1위 타일).
#   CLEANB_SF=1: seq-first 그래프 (export_sf.py SF=1 SFA=A, 우리 판은 SURG_PT=0) — 플러그인 경계 전치를 없앤 판 (빠른 TRT 기준과 같음). 결과 이름에 _sf.
#   CLEANB_CS="D" 처럼 판을 고를 수 있다 (기본 "A B C"). D = B 와 같은 그래프 (GELU 플러그인) 에서 sparse 를 끈 TRT dense (NOSPARSE=1). E = A 와 같은 그래프 (GELU 융합) 에서 sparse 를 끈 TRT dense. 결과는 같은 jsonl 에 덧붙인다 (CLEANB_CS 가 있으면 jsonl 을 비우지 않음).
#   세 판을 번갈아 3빌드 (Graph rg4). 빌드 1 은 A · B 의 sparse 후보 · 선택 · 엔진 sparse 커널 수 (SPJ). B · C 출력은 A 대비 오차 · top1 일치.
set -u; X=$(cd $(dirname $0) && pwd); G=$X/../bench; source $X/../env.sh; k=$1 tn=$2 B=$3; cd $X; mkdir -p res
case $tn in deit_small*|deit3_small*|cait_s24*) sz=S;; deit_base*|deit3_base*|beit_base*|vit_base*|mixer_b16*) sz=B;; vit_large*|deit3_large*|mixer_l16*) sz=L;; vit_huge*) sz=H;; *) exit 1;; esac
case $tn in *_384) T=577;; vit_huge_patch14*) T=257;; *) T=197;; esac; R=$((B*T)); NP=6000; [ $R -gt 6000 ] && NP=25600; [ $R -gt 25600 ] && NP=74000
PT=1; case $tn in mixer*) PT=0;; esac; SFX=""; [ "${CLEANB_SF:-0}" = 1 ] && { SFX=_sf; PT=0; }
t=${TILE:-$(cat $G/res/$k.sf.tile $G/res/$k.tile 2>/dev/null | head -1)}; v=RLW; case $t in *_256x128_s2) v=RLROTW;; esac; SF=$X/../kernel/so/rl/$sz/$t/${v}_np$NP/p.so
GS=$X/libgelu_as.so; [ -f $SF ] && [ -f $GS ] || { echo "$(date +%m-%d_%H:%M) $k cleanb so 없음" >> progress.log; exit 1; }
eval "$ENVCMD" > /dev/null 2>&1; export LD_LIBRARY_PATH=$LP FUSED_FC2_SPLITK=1 PYTHONWARNINGS=ignore HF_HOME=${HFH:-/dev/shm/hf_cf1}
CKP=$(bash $G/warm.sh $k.cleanb); trap "kill $CKP 2>/dev/null" EXIT
W=$WROOT/cleanb$SFX/$k; mkdir -p $W/tmp; export TMPDIR=$W/tmp; out=$X/res/$k.cleanb$SFX.jsonl; ER=$X/res/$k.cleanb${SFX}_err.txt; CS="${CLEANB_CS:-A B C}"; [ -z "${CLEANB_CS:-}" ] && { : > $out; : > $ER; }
echo "$(date +%m-%d_%H:%M) $k cleanb$SFX 시작 타일 $t (GPU ${CUDA_VISIBLE_DEVICES:-?})" >> progress.log
( cd $W && { [ -f m.onnx ] || { if [ -n "$SFX" ]; then SF=1 SFA=A BATCH=$B $PY $G/export.py $tn m.onnx m.json; else BATCH=$B $PY $G/export.py $tn m.onnx m.json; fi; }; } && $PY $X/gelu_swap.py m.onnx mg.onnx && rm -rf data && SURG_PT=$PT SURG_LN1=1 $PY $G/surg_res3.py m.onnx m.json rl.onnx 384 ) > res/$k.cleanb${SFX}_prep.log 2>&1 || { echo "$(date +%H:%M) $k cleanb 준비 실패" >> progress.log; exit 1; }
for b in 1 2 3; do for c in $CS; do pl=$W/e.plan; rm -f $pl; ns=0
  case $c in A) on=m.onnx; so=$GS;; B) on=mg.onnx; so=$GS;; C) on=rl.onnx; so=$SF;; D) on=mg.onnx; so=$GS; ns=1;; E) on=m.onnx; so=$GS; ns=1;; esac
  spj=""; [ $b = 1 ] && [ $c != C ] && spj=$X/res/$k.cleanb$SFX.$c.sp.json
  ( cd $W && NOSPARSE=$ns SPJ=$spj timeout 3h $PY $G/be_cf.py $on $pl $so > $W/build_$c.log 2>&1 ) || true
  [ -f $pl ] || { echo "{\"k\":\"$k\",\"c\":\"$c\",\"b\":$b,\"g\":null,\"why\":\"빌드 실패\"}" >> $out; tail -3 $W/build_$c.log >> $ER; continue; }
  g=$(cd $W && timeout 2h $PY $G/rg4.py $pl $so g $W/o_${c}_$b.pt 2>>$ER | grep "^{" | tail -1)
  echo "{\"k\":\"$k\",\"c\":\"$c\",\"b\":$b,\"g\":${g:-null}}" >> $out; rm -f $pl; done
  $PY - $W $k $b >> $ER 2>&1 <<"P"
import torch,sys; W,k,b=sys.argv[1:4]
import os
if not os.path.exists(f"{W}/o_A_{b}.pt"): sys.exit(0)
a=torch.load(f"{W}/o_A_{b}.pt",weights_only=True)
for c in ("B","C","D","E"):
  try: o=torch.load(f"{W}/o_{c}_{b}.pt",weights_only=True)
  except Exception: print(k,c,b,"출력 없음"); continue
  print(k,c,b,"vsA %.2e"%((o-a).norm()/a.norm()),"top1",(o.argmax(-1)==a.argmax(-1)).float().mean().item(),"nan",bool(o.isnan().any()))
P
  echo "$(date +%H:%M) $k cleanb$SFX 빌드 $b 끝" >> progress.log; done
rm -rf $W; echo "$(date +%m-%d_%H:%M) $k cleanb$SFX 끝" >> progress.log
