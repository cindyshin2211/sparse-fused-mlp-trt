#!/bin/bash
# warm.sh <key> — heat the GPU for 30 s, then log the SM clock once per second to res/<key>.clk.csv in the background (prints the logger pid).
#   (original development notes below, in Korean)
# warm.sh <키> — 11/21 grid: 칸 시작 전 GPU 를 30 s matmul 로 데우고, 측정 동안 SM 클럭을 res/<키>.clk.csv 에 1 s 마다 남긴다 (백그라운드, pid 를 출력).
#   Orin 은 nvidia-smi 가 없어 devfreq cur_freq (Hz) 를 남긴다. 끝낼 때 kill <pid>.
G=$(cd $(dirname $0) && pwd); source $G/../env.sh; eval "$ENVCMD" > /dev/null 2>&1; k=$1
$PY -c "import torch,time;a=torch.randn(4096,4096,device='cuda',dtype=torch.half);t=time.time()
while time.time()-t<30: a@a
torch.cuda.synchronize()" > /dev/null 2>&1
if command -v nvidia-smi > /dev/null && [ "$CHIP" != orin ]; then
  nvidia-smi -i ${CUDA_VISIBLE_DEVICES:-0} --query-gpu=timestamp,clocks.sm,utilization.gpu,power.draw,temperature.gpu,clocks_throttle_reasons.active --format=csv,noheader,nounits -l 1 >> $G/res/$k.clk.csv 2>/dev/null < /dev/null &
else
  F=$(ls /sys/devices/platform/bus@0/17000000.gpu/devfreq/17000000.gpu/cur_freq 2>/dev/null || find /sys -name cur_freq -path "*gpu*" 2>/dev/null | head -1)
  ( while true; do echo "$(date +%H:%M:%S), $(cat $F)" >> $G/res/$k.clk.csv; sleep 1; done ) > /dev/null 2>&1 &
fi
echo $!
