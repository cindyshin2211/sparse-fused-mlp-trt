#!/usr/bin/env python3
# rg4.py <plan> <plugin.so> <s|g> <out.pt> — time one engine (g = CUDA Graph replay, s = plain execute). Prints JSON with the median latency in ms and saves the output tensor.
#   (original development notes below, in Korean)
# rg4.py <plan> <so> <s|g> <out.pt> — 11/21 rg3.py 와 같다. 다만 반복 수를 시간에 맞춘다 (큰 batch · Orin 에서 800회가 수십 분 걸리는 문제).
#   워밍업: 50회 이상 그리고 WARM 초 이상 (기본 5 s, 11/21 클럭 · 열 안정), 최대 60 s → 추정 1회 시간 t 로 n = clamp(10 s / t, 60, 800) 회 재고 앞 3/8 을 버린다 (rg3 는 800 중 300 버림). 출력 키에 n 을 더했다.
import ctypes,json,sys,time,statistics as st
import tensorrt as trt,torch
plan,so,mode,out=sys.argv[1:5]
lg=trt.Logger(trt.Logger.ERROR); ctypes.CDLL(so); trt.init_libnvinfer_plugins(lg,"")
rt=trt.Runtime(lg); eng=rt.deserialize_cuda_engine(open(plan,"rb").read()); ctx=eng.create_execution_context()
ins={};outs={}
for i in range(eng.num_io_tensors):
    n=eng.get_tensor_name(i); s=tuple(eng.get_tensor_shape(n)); dt=torch.float16 if eng.get_tensor_dtype(n)==trt.DataType.HALF else torch.float32
    if eng.get_tensor_mode(n)==trt.TensorIOMode.INPUT:
        ins[n]=torch.randn(*s,generator=torch.Generator().manual_seed(0)).to("cuda",dtype=dt); ctx.set_tensor_address(n,int(ins[n].data_ptr()))
    else:
        outs[n]=torch.zeros(*s,device="cuda",dtype=dt); ctx.set_tensor_address(n,int(outs[n].data_ptr()))
S=torch.cuda.Stream(); ts=[]
with torch.cuda.stream(S):
    t0=time.perf_counter(); w=0
    WM=float(__import__('os').environ.get('WARM','5'))
    while (w<50 or time.perf_counter()-t0<WM) and (w<5 or time.perf_counter()-t0<60): ctx.execute_async_v3(S.cuda_stream); S.synchronize(); w+=1
    if mode=="g":
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        f=lambda:(g.replay(),S.synchronize())
    else:
        f=lambda:(ctx.execute_async_v3(S.cuda_stream),S.synchronize())
    t=time.perf_counter()
    for _ in range(5): f()
    one=(time.perf_counter()-t)/5; N=int(min(800,max(60,10.0/one))); skip=N*3//8
    for i in range(N):
        t=time.perf_counter(); f(); d=time.perf_counter()-t
        if i>=skip: ts.append(d*1e3)
o=[v for k,v in outs.items() if k in ("output","logits")] or list(outs.values())
torch.save(o[0].float().cpu(),out)
ts.sort(); print(json.dumps(dict(med=round(st.median(ts),4),mean=round(st.fmean(ts),4),p10=round(ts[len(ts)//10],4),n=N)))
