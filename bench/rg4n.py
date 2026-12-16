#!/usr/bin/env python3
# rg4n.py <plan> <plugin.so> <out.pt> — fixed-iteration runner used under nsys / ncu (RG_N iterations, WARM seconds of warm-up).
#   (original development notes below, in Korean)
# rg4n.py <plan> <so> <out.pt> — 11/22 nsys 용. eager 로 정확히 RG_N 회 (기본 200) 실행 (WARM 초 데우기 후). 커널 수를 회당으로 나누려고 반복 수를 고정한다.
import ctypes,sys,os,time,torch,tensorrt as trt
plan,so,out=sys.argv[1:4]; N=int(os.environ.get("RG_N","200"))
lg=trt.Logger(trt.Logger.ERROR); ctypes.CDLL(so); trt.init_libnvinfer_plugins(lg,"")
eng=trt.Runtime(lg).deserialize_cuda_engine(open(plan,"rb").read()); ctx=eng.create_execution_context(); outs={}
for i in range(eng.num_io_tensors):
    n=eng.get_tensor_name(i); s=tuple(eng.get_tensor_shape(n)); dt=torch.float16 if eng.get_tensor_dtype(n)==trt.DataType.HALF else torch.float32
    x=(torch.randn(*s,generator=torch.Generator().manual_seed(0)) if eng.get_tensor_mode(n)==trt.TensorIOMode.INPUT else torch.zeros(*s)).to("cuda",dtype=dt)
    outs[n]=x; ctx.set_tensor_address(n,int(x.data_ptr()))
S=torch.cuda.Stream(); WM=float(os.environ.get("WARM","1"))
import torch.cuda.nvtx as nv
with torch.cuda.stream(S):
    t0=time.perf_counter()
    while time.perf_counter()-t0<WM: ctx.execute_async_v3(S.cuda_stream); S.synchronize()
    nv.range_push("MEASURE")
    for _ in range(N): ctx.execute_async_v3(S.cuda_stream)
    S.synchronize(); nv.range_pop()
