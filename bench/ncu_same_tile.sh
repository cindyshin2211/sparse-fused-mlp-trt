#!/bin/bash
# ncu_same_tile.sh <key> <timm name> <batch> — Nsight Compute counters of sparse fc1 (SF) and of dense fc1 with the same tile and epilogue (DF, -DFC1_DENSE2).
#   Uses the kernels built by ablation_2x2.sh (run it first).
#   Metrics: duration, tensor pipe utilization, L2 read sectors, long-scoreboard stall, SM active cycles. Output: res/<key>.ncst.<SF|DF>.csv
set -u; G=$(cd $(dirname $0) && pwd); source $G/../env.sh; k=$1 tn=$2 B=$3; cd $G; mkdir -p res
case $tn in deit_small*|deit3_small*|cait_s24*) sz=S;; deit_base*|deit3_base*|beit_base*|vit_base*|mixer_b16*) sz=B;; vit_large*|deit3_large*|mixer_l16*) sz=L;; vit_huge*) sz=H;; *) exit 1;; esac
case $tn in *_384) T=577;; vit_huge_patch14*) T=257;; *) T=197;; esac; R=$((B*T)); NP=6000; [ $R -gt 6000 ] && NP=25600; [ $R -gt 25600 ] && NP=74000
PT=1; case $tn in mixer*) PT=0;; esac
t=${TILE:-$(cat res/$k.sf.tile res/$k.tile 2>/dev/null | head -1)}; [ -n "$t" ] || { echo "$(date +%m-%d_%H:%M) $k ncst no tile" >> progress.log; exit 1; }
v=RLW; case $t in *_256x128_s2) v=RLROTW;; esac; D=$G/../kernel/so/rl/$sz/$t/${v}_np$NP
declare -A SO=([SF]=$D/p.so [DF]=${D}_dn/p.so)
for c in SF DF; do [ -f ${SO[$c]} ] || { echo "$(date +%m-%d_%H:%M) $k ncst missing so $c" >> progress.log; exit 1; }; done
NCU=$(ls -d /opt/nvidia/nsight-compute/*/ncu 2>/dev/null | sort -V | tail -1); [ -n "$NCU" ] || NCU=$(command -v ncu)
eval "$ENVCMD" > /dev/null 2>&1; export LD_LIBRARY_PATH=$LP FUSED_FC2_SPLITK=1 PYTHONWARNINGS=ignore HF_HOME=${HFH:-/dev/shm/hf_cf1}
W=$WROOT/ncst/$k; mkdir -p $W/tmp; export TMPDIR=$W/tmp
echo "$(date +%m-%d_%H:%M) $k ncst start tile $t ($NCU, GPU ${CUDA_VISIBLE_DEVICES:-?})" >> progress.log
( cd $W && { [ -f m.onnx ] || BATCH=$B $PY $G/export.py $tn m.onnx m.json; } && rm -rf data && SURG_PT=$PT SURG_LN1=1 $PY $G/surg_res3.py m.onnx m.json rl.onnx 384 ) > res/$k.ncst_prep.log 2>&1 || { echo "$(date +%H:%M) $k ncst preparation failed" >> progress.log; exit 1; }
M=gpu__time_duration.sum,launch__grid_size,sm__cycles_active.avg,sm__cycles_elapsed.avg,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,sm__inst_executed_pipe_tensor.sum,lts__t_sectors_srcunit_tex_op_read.sum,dram__bytes_read.sum,smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,smsp__warp_issue_stalled_barrier_per_warp_active.pct,smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct,smsp__inst_executed.sum
for c in SF DF; do pl=$W/e.plan; rm -f $pl
  ( cd $W && timeout 3h $PY $G/be_cf.py rl.onnx $pl ${SO[$c]} > /dev/null 2>&1 )
  [ -f $pl ] || { echo "$(date +%H:%M) $k ncst $c build failed" >> progress.log; continue; }
  ( cd $W && WARM=0 RG_N=2 timeout 3h $NCU --clock-control none --cache-control none --kernel-name "regex:gemm|Kernel" --metrics $M --csv --page raw $PY $G/rg4n.py $pl ${SO[$c]} $W/o.pt > $G/res/$k.ncst.$c.csv 2> $W/ncu_$c.err ) || tail -3 $W/ncu_$c.err >> progress.log
  rm -f $pl; done
rm -rf $W; echo "$(date +%m-%d_%H:%M) $k ncst done" >> progress.log
