#!/bin/bash
# ablation_2x2.sh <key> <timm name> <batch> — 2x2 ablation (sparse/dense fc1 x fused/unfused GELU) plus TensorRT 2:4 and four fair-dense candidates.
#   Uses the tile in res/<key>.sf.tile (or TILE=...). FCN3_CS="SF DF DU" restricts the variants. Output: res/<key>.fcn3.jsonl.
#   (original development notes below, in Korean)
# fcn3.sh <키> <timm 이름> <batch> — 11/24 (ISPASS RQ2, 계획서 실험 2): 최종 k5 커널로 2×2 (sparse S × GELU 융합 F) 재측정. fcn.sh 와 같은 틀.
#   칸의 그리드 1위 타일 (res/<키>.tile, 없으면 같은 모델 b1) 하나로 다섯 판을 같은 회차에 번갈아 3빌드:
#     trt = TRT 2:4 (fc1 은 TRT 가 dense + GELU 융합)
#     SF  = k5 rl (sparse + GELU 에필로그)                              kernel/so/rl/<크기>/<타일>/<v>_np<NP>/p.so
#     SU  = SF 에 -DFC1_UNFUSED (bias 에필로그 + 별도 gelu_as_inplace)  …_uf
#     DF  = SF 에 -DFC1_DENSE2 (fc1 메인 루프만 dense, 같은 타일 · stage · 에필로그)  …_dn
#     DU  = -DFC1_DENSE2 -DFC1_UNFUSED                                  …_dnuf
#     DK1–DK4 = 공정 dense 후보: fc1 만 dense + K 타일 32 (-DFC1_DENSE2 -DTB1_K=32 -DWP1_K=32), fc1 타일 128x64 st4 · 128x64 st5 · 128x128 st4 · 64x64 st4, fc2 는 그리드 타일 그대로
#              (11/20 커널 단위 측정에서 dense 최적이 대부분 K32 였다. 공정 sparse 몫 = SF ÷ min(DF, DK*))
#   모든 판이 같은 k5 소스 (md5 3f9283cc) 에서 K5X 플래그만 다르다. fc2 는 모두 sparse. 3빌드 Graph 중앙값 (rg4). nsys 는 재지 않는다 (디스크).
#   11/26: FCN3_CS="SF SU DF DU" 를 주면 그 판만 재고 DK 빌드를 건너뛴다 (sparse 이득 예측 모델의 사전 등록 검증용). 기본 동작은 같다.
#   결과 res/<키>.fcn3.jsonl (k,c,tile,b,g) · res/<키>.fcn3_err.txt (trt 대비 rel · top1 · nan)
set -u; G=$(cd $(dirname $0) && pwd); source $G/../env.sh; k=$1 tn=$2 B=$3; cd $G; mkdir -p res
case $tn in deit_small*|deit3_small*|cait_s24*) sz=S;; deit_base*|deit3_base*|beit_base*|vit_base*|mixer_b16*) sz=B;; vit_large*|deit3_large*|mixer_l16*) sz=L;; vit_huge*) sz=H;; *) echo "크기 모름 $tn"; exit 1;; esac
case $tn in *_384) T=577;; vit_huge_patch14*) T=257;; *) T=197;; esac; R=$((B*T)); NP=6000; [ $R -gt 6000 ] && NP=25600; [ $R -gt 25600 ] && NP=74000
PT=1; case $tn in mixer*) PT=0;; esac
t=${TILE:-$(cat res/$k.sf.tile res/$k.tile 2>/dev/null | head -1)}; [ -n "$t" ] || t=$(cat res/${k%_b*}_b1.sf.tile res/${k%_b*}_b1.tile 2>/dev/null | head -1); [ -n "$t" ] || { echo "$(date +%m-%d_%H:%M) $k fcn3 타일 없음" >> progress.log; exit 1; }
v=RLW; case $t in *_256x128_s2) v=RLROTW;; esac; K5=$G/../kernel; D=$K5/so/rl/$sz/$t/${v}_np$NP
declare -A SO=([SF]=$D/p.so [SU]=${D}_uf/p.so [DF]=${D}_dn/p.so [DU]=${D}_dnuf/p.so)
f2=${t#*_}; DKT=(128x64s4_$f2 128x64s5_$f2 128x128s4_$f2 64x64s4_$f2); i=1
[ -n "${FCN3_CS:-}" ] && DKT=(); for x in ${DKT[@]}; do vx=RLW; case $x in *_256x128_s2) vx=RLROTW;; esac; SO[DK$i]=$K5/so/rl/$sz/$x/${vx}_np${NP}_dk32/p.so
  [ -f ${SO[DK$i]} ] || K5X="-DFC1_DENSE2 -DTB1_K=32 -DWP1_K=32" K5TAG=dk32 bash $K5/build.sh rl:$sz:$NP $x; i=$((i+1)); done
exec 9>$K5/.lockfcn3; flock 9   # 11/26: 같은 칩의 두 대기열이 같은 .so 를 동시에 빌드하지 않게
[ -f ${SO[SF]} ] || bash $K5/build.sh rl:$sz:$NP $t
[ -f ${SO[SU]} ] || K5X=-DFC1_UNFUSED K5TAG=uf bash $K5/build.sh rl:$sz:$NP $t
[ -f ${SO[DF]} ] || K5X=-DFC1_DENSE2 K5TAG=dn bash $K5/build.sh rl:$sz:$NP $t
[ -f ${SO[DU]} ] || K5X="-DFC1_DENSE2 -DFC1_UNFUSED" K5TAG=dnuf bash $K5/build.sh rl:$sz:$NP $t
flock -u 9; exec 9>&-
for c in SF SU DF DU; do [ -f ${SO[$c]} ] || { echo "$(date +%m-%d_%H:%M) $k fcn3 so 없음 $c ($t)" >> progress.log; exit 1; }; done
eval "$ENVCMD" > /dev/null 2>&1; export LD_LIBRARY_PATH=$LP FUSED_FC2_SPLITK=1 PYTHONWARNINGS=ignore HF_HOME=${HFH:-/dev/shm/hf_cf1}
CKP=$(bash $G/warm.sh $k.fcn3); trap "kill $CKP 2>/dev/null" EXIT
W=$WROOT/fcn3/$k; mkdir -p $W/tmp; export TMPDIR=$W/tmp; out=$G/res/$k.fcn3.jsonl; : > $out; ER=$G/res/$k.fcn3_err.txt; : > $ER
echo "$(date +%m-%d_%H:%M) $k fcn3 시작 타일 $t NP $NP (GPU ${CUDA_VISIBLE_DEVICES:-?})" >> progress.log
( cd $W && { [ -f m.onnx ] || BATCH=$B $PY $G/export.py $tn m.onnx m.json; } && rm -rf data && SURG_PT=$PT SURG_LN1=1 $PY $G/surg_res3.py m.onnx m.json rl.onnx 384 ) > res/$k.fcn3_prep.log 2>&1 || { echo "$(date +%H:%M) $k fcn3 준비 실패" >> progress.log; exit 1; }
if [ -n "${FCN3_CS:-}" ]; then CS=$FCN3_CS; else CS="trt SF SU DF DU"; for i in 1 2 3 4; do [ -f ${SO[DK$i]} ] && CS="$CS DK$i"; done; fi
for b in 1 2 3; do for c in $CS; do pl=$W/e.plan; rm -f $pl
  if [ $c = trt ]; then so=${SO[SF]}; ( cd $W && timeout 3h $PY $G/be_cf.py m.onnx $pl > /dev/null 2>&1 ); else so=${SO[$c]}; ( cd $W && timeout 3h $PY $G/be_cf.py rl.onnx $pl $so > $W/build_$c.log 2>&1 ); fi
  [ -f $pl ] || { echo "{\"k\":\"$k\",\"c\":\"$c\",\"tile\":\"$t\",\"b\":$b,\"g\":null,\"why\":\"빌드 실패\"}" >> $out; continue; }
  g=$(cd $W && timeout 2h $PY $G/rg4.py $pl $so g $W/o_${c}_$b.pt 2>>$ER | grep "^{" | tail -1)
  echo "{\"k\":\"$k\",\"c\":\"$c\",\"tile\":\"$t\",\"b\":$b,\"g\":${g:-null}}" >> $out; rm -f $pl; done
  $PY - $W $k $b >> $ER 2>&1 <<"P"
import sys,torch; W,k,b=sys.argv[1:4]
t=torch.load(f"{W}/o_trt_{b}.pt",weights_only=True)
for c in ("SF","SU","DF","DU","DK1","DK2","DK3","DK4"):
  try: o=torch.load(f"{W}/o_{c}_{b}.pt",weights_only=True)
  except Exception: print(k,c,b,"출력 없음"); continue
  print(k,c,b,"vsTRT %.2e"%((o-t).norm()/t.norm()),"top1",(o.argmax(-1)==t.argmax(-1)).float().mean().item(),"nan",bool(o.isnan().any()))
P
  echo "$(date +%H:%M) $k fcn3 빌드 $b 끝" >> progress.log; done
rm -rf $W; echo "$(date +%m-%d_%H:%M) $k fcn3 끝" >> progress.log
