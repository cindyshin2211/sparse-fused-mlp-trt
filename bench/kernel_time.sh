#!/bin/bash
# kernel_time.sh <key> <timm name> <batch> — per-kernel GPU time (nsys) of the TensorRT 2:4 engine (A) and of the engine with GELU fusion broken by an extra output (B).
#   (original development notes below, in Korean)
# cfd.sh <키> <timm 이름> <batch> — 11/24 (ISPASS RQ1 분해): TRT 기본 엔진 (A) 과 GELU 융합 차단 엔진 (B, BREAK=1) 의 커널을 nsys 로 이름별 합산.
#   cf1.sh 와 같은 빌드 (be_cf.py, 같은 ONNX). 각 엔진 1빌드, rg4n.py eager 100회 (WARM 2 s). 결과 res/<키>.cfd.<A|B>.json (커널 이름 · 회당 개수 · 회당 µs · grid) 와 엔진 inspector res/<키>.cfd.<A|B>.layers.json.
#   sqlite 는 /dev/shm 에서 집계 후 지운다.
set -u; G=$(cd $(dirname $0) && pwd); source $G/../env.sh; k=$1 tn=$2 B=$3; cd $G; mkdir -p res
eval "$ENVCMD" > /dev/null 2>&1; export LD_LIBRARY_PATH=$LP PYTHONWARNINGS=ignore HF_HOME=${HFH:-/dev/shm/hf_cf1}
W=$WROOT/cfd/$k; mkdir -p $W/tmp; export TMPDIR=$W/tmp; NS=$(command -v nsys || echo /usr/local/bin/nsys)
echo "$(date +%m-%d_%H:%M) $k cfd 시작 (GPU ${CUDA_VISIBLE_DEVICES:-?})" >> progress.log
( cd $W && { [ -f m.onnx ] || BATCH=$B $PY $G/export.py $tn m.onnx m.json; } ) > res/$k.cfd_prep.log 2>&1 || { echo "$(date +%H:%M) $k cfd 준비 실패" >> progress.log; exit 1; }
so=$(ls $G/../kernel/so/rl/*/*/RLW_np6000/p.so 2>/dev/null | head -1)   # rg4n 이 so 를 하나 요구한다 (TRT 엔진에는 쓰이지 않음)
for c in A B; do pl=$W/$c.plan; brk=0; [ $c = B ] && brk=1
  ( cd $W && BREAK=$brk SPJ=$G/res/$k.cfd.$c.sp.json timeout 3h $PY $G/be_cf.py m.onnx $pl > $W/be_$c.log 2>&1 )
  [ -f $pl ] || { echo "$(date +%H:%M) $k cfd $c 빌드 실패" >> progress.log; continue; }
  $PY - $pl $G/res/$k.cfd.$c.layers.json <<'Q'
import sys,tensorrt as trt; lg=trt.Logger(trt.Logger.ERROR); e=trt.Runtime(lg).deserialize_cuda_engine(open(sys.argv[1],'rb').read())
open(sys.argv[2],'w').write(e.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))
Q
  ( cd $W && WARM=2 RG_N=100 timeout 1800 $NS profile -o $W/ns -f true -t cuda,nvtx $PY $G/rg4n.py $pl $so $W/on.pt > /dev/null 2>&1 )
  $NS export -t sqlite -o $W/ns.sqlite -f true $W/ns.nsys-rep > /dev/null 2>&1 && $PY $G/ksum.py $W/ns.sqlite 100 $G/res/$k.cfd.$c.json
  rm -f $W/ns.* $pl; done
rm -rf $W; echo "$(date +%m-%d_%H:%M) $k cfd 끝" >> progress.log
