#!/bin/bash
# grid.sh <key> <timm name> <batch> — our kernel vs TensorRT 2:4 on the sequence-first graph, with tile search.
#   Builds every tile in tiles19.txt (or TILES="..."), measures each once, re-measures the best three twice.
#   Output: res/<key>.sf.cfc.jsonl (one line per build), res/<key>.sf.tile (fastest tile).
#   (original development notes below, in Korean)
# cfc_sf.sh (11/22: transpose 제거판 — export_sf.py SF=1 SFA=3 seq-first, SURG_PT=0. VisionTransformer 계열만. 결과 res/<키>.sf.*) ← cfc.sh <키> <timm 이름> <batch> — 11/21 grid: 우리 커널 (RL, src/k4) 칸. 타일 탐색 후 3빌드 최소. 칩 설정은 chip.env.
#   크기 (S|B|L|H) 와 행 상한 NP (6000 · 25600 · 74000 중 batch x 토큰 이상인 가장 작은 값) 는 모델에서 정한다.
#   1) export (batch 하네스 export.py) → surg_res3.py (SURG_LN1=1, Mixer 는 SURG_PT=0, 나머지 1) → rl.onnx
#   2) scr: trt 1빌드 + tiles19 각 1빌드 (Graph, rg4). trt 대비 rel>5e-2 · top1 불일치 > max(1장, 10%) (11/21 b8 랜덤 입력 1장 동률로 전부 탈락해 바꿈) · nan 이면 탈락. (11/22: top1 불일치는 rel>1e-2 일 때만 셈 — mixerB_b16 rel 3.6e-3 인데 동률 2장으로 탈락)
#   3) ver: 상위 3타일 + trt 를 2빌드 더. 결과 res/<키>.cfc.jsonl (k,c,b,g) · .cfc_err.txt · .tile (3빌드 최소가 가장 빠른 타일) · .surg.txt
set -u; G=$(cd $(dirname $0) && pwd); source $G/../env.sh; k=$1 tn=$2 B=$3; cd $G; mkdir -p res
case $tn in deit_small*|deit3_small*|cait_s24*) sz=S;; deit_base*|deit3_base*|beit_base*|vit_base*|mixer_b16*) sz=B;; vit_large*|deit3_large*|mixer_l16*) sz=L;; vit_huge*) sz=H;; *) echo "크기 모름 $tn"; exit 1;; esac
case $tn in *_384) T=577;; vit_huge_patch14*) T=257;; *) T=197;; esac; R=$((B*T)); NP=6000; [ $R -gt 6000 ] && NP=25600; [ $R -gt 25600 ] && NP=74000
PT=1; case $tn in mixer*) PT=0;; esac
K5=$G/../kernel; bash $K5/build.sh rl:$sz:$NP ${TILES:-$(cat $G/tiles19.txt)} ${TX:-}   # build every candidate tile (skips existing p.so)
eval "$ENVCMD" > /dev/null 2>&1; export LD_LIBRARY_PATH=$LP FUSED_FC2_SPLITK=1 PYTHONWARNINGS=ignore HF_HOME=${HFH:-/dev/shm/hf_cf1}
CKP=$(bash $G/warm.sh $k.sf); trap "kill $CKP 2>/dev/null" EXIT   # 11/21: 30 s 데우기 + 클럭 기록
W=$WROOT/cfc_sf/$k; mkdir -p $W; out=$G/res/$k.sf.cfc.jsonl; : > $out; E=$G/res/$k.sf.cfc.stderr.txt; : > $E; ER=$G/res/$k.sf.cfc_err.txt; : > $ER
echo "$(date +%m-%d_%H:%M) $k cfc_sf 시작 B=$B 크기 $sz NP $NP (GPU ${CUDA_VISIBLE_DEVICES:-?})" >> progress.log
( cd $W && { [ -f m.onnx ] || SF=1 SFA=${SFA:-A} BATCH=$B $PY $G/export.py $tn m.onnx m.json; } && rm -rf data && SURG_PT=0 SURG_LN1=1 $PY $G/surg_res3.py m.onnx m.json rl.onnx 384 ) > res/$k.sf.cfc_prep.log 2>&1 || { echo "$(date +%H:%M) $k cfc_sf 준비 실패" >> progress.log; exit 1; }
tail -1 res/$k.sf.cfc_prep.log > res/$k.sf.surg.txt
so_of(){ v=RLW; case $1 in *_256x128_s2) v=RLROTW;; esac; echo $K5/so/rl/$sz/$1/${v}_np$NP/p.so; }
CS="${TILES:-$(cat $G/tiles19.txt)} ${TX:-}"; TSO=$(so_of $(echo $CS | cut -d" " -f1))
one(){ c=$1 b=$2; pl=$W/e.plan; rm -f $pl
  if [ $c = trt ]; then so=$TSO; ( cd $W && timeout 3h $PY $G/be_cf.py m.onnx $pl > /dev/null 2>&1 )
  else so=$(so_of $c); [ -f $so ] || { echo "{\"k\":\"$k\",\"c\":\"$c\",\"b\":$b,\"g\":null,\"why\":\"so 없음\"}" >> $out; return; }
    ( cd $W && timeout 3h $PY $G/be_cf.py rl.onnx $pl $so > $W/build_$c.log 2>&1 ); fi
  [ -f $pl ] || { echo "{\"k\":\"$k\",\"c\":\"$c\",\"b\":$b,\"g\":null,\"why\":\"빌드 실패\"}" >> $out; return; }
  g=$(cd $W && timeout 2h $PY $G/rg4.py $pl $so g $W/o_${c}_$b.pt 2>>$E | grep "^{" | tail -1)
  echo "{\"k\":\"$k\",\"c\":\"$c\",\"b\":$b,\"g\":${g:-null}}" >> $out; rm -f $pl; }
cmp(){ $PY - $W $k "$@" >> $ER 2>&1 <<"P"
import sys,torch; W,k=sys.argv[1:3]
for cb in sys.argv[3:]:
  c,b=cb.rsplit(":",1)
  try: t=torch.load(f"{W}/o_trt_{b}.pt",weights_only=True); o=torch.load(f"{W}/o_{c}_{b}.pt",weights_only=True)
  except Exception: print(k,c,b,"출력 없음"); continue
  print(k,c,b,"vsTRT %.2e"%((o-t).norm()/t.norm()),"top1",(o.argmax(-1)==t.argmax(-1)).float().mean().item(),"nan",bool(o.isnan().any()))
P
}
one trt 1; for c in $CS; do one $c 1; done; cmp $(for c in $CS; do echo $c:1; done)
echo "$(date +%H:%M) $k cfc_sf scr 끝" >> progress.log
top=$($PY - $G/res/$k.sf $B <<"P"
import sys,json; p=sys.argv[1]; B=int(sys.argv[2]); bad=set()
for l in open(p+".cfc_err.txt"):
  m=l.split()
  if len(m)<9 or float(m[4])>5e-2 or (float(m[4])>1e-2 and round((1-float(m[6]))*B)>max(1,0.1*B)) or m[8]=="True": bad.add(m[1])
r=sorted((x["g"]["med"],x["c"]) for x in map(json.loads,open(p+".cfc.jsonl")) if x["c"]!="trt" and x["g"] and x["c"] not in bad)
print(" ".join(c for _,c in r[:3]))
P
)
[ -n "$top" ] || { echo "$(date +%H:%M) $k cfc_sf 정상 후보 없음" >> progress.log; rm -rf $W; exit 1; }
for b in 2 3; do one trt $b; for c in $top; do one $c $b; done; cmp $(for c in $top; do echo $c:$b; done); done
best=$($PY - $G/res/$k.sf "$top" <<"P"
import sys,json,collections; p,top=sys.argv[1],sys.argv[2].split(); t=collections.defaultdict(list)
for x in map(json.loads,open(p+".cfc.jsonl")):
  if x["c"] in top and x["g"]: t[x["c"]].append(x["g"]["med"])
r=sorted((min(v),c) for c,v in t.items() if len(v)==3); print(r[0][1] if r else "")
P
)
echo "$best" > $G/res/$k.sf.tile; rm -rf $W; echo "$(date +%m-%d_%H:%M) $k cfc_sf 끝 타일 ${best:-없음} (상위 $top)" >> progress.log
