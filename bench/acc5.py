#!/usr/bin/env python3
# acc5.py <plan> <plugin.so or -> <timm name> <ImageNet val dir> <out prefix> — top-1 / top-5 accuracy of an engine.
#   (original development notes below, in Korean)
# acc5.py <plan> <so|-> <timm 이름> <val 폴더> <out 접두> — 11/24 (ISPASS 정확도 · k5 커널): ImageNet val top-1 / top-5.
#   paper_experiments/accuracy_impact/eval_trt.py 와 같은 전처리 (timm resolve_data_config + create_transform) · 라벨 (ImageFolder 폴더 순서) 인데
#   pycuda 대신 torch 버퍼를 쓴다 (그리드 환경). 마지막 묶음은 0 으로 채우고 결과에서 뺀다. 예측 top-5 를 npy 로 남긴다.
import sys,json,time,ctypes,numpy as np,tensorrt as trt,timm,torch
from torchvision.datasets import ImageFolder
torch.multiprocessing.set_sharing_strategy('file_system')
plan,so,name,val,out=sys.argv[1:6]
lg=trt.Logger(trt.Logger.ERROR)
if so!="-": ctypes.CDLL(so)
trt.init_libnvinfer_plugins(lg,"")
eng=trt.Runtime(lg).deserialize_cuda_engine(open(plan,"rb").read()); ctx=eng.create_execution_context()
io={};inn=None;onn=None
for i in range(eng.num_io_tensors):
    n=eng.get_tensor_name(i); s=tuple(eng.get_tensor_shape(n)); dt=torch.float16 if eng.get_tensor_dtype(n)==trt.DataType.HALF else torch.float32
    io[n]=torch.zeros(*s,device="cuda",dtype=dt); ctx.set_tensor_address(n,int(io[n].data_ptr()))
    if eng.get_tensor_mode(n)==trt.TensorIOMode.INPUT: inn=n
    elif onn is None or n=="output": onn=n
B=io[inn].shape[0]
cfg=timm.data.resolve_data_config({},model=timm.create_model(name,pretrained=False))
ds=ImageFolder(val,transform=timm.data.create_transform(**cfg))
dl=torch.utils.data.DataLoader(ds,batch_size=B,num_workers=8,shuffle=False)
S=torch.cuda.Stream(); top5=[];lab=[];t0=time.time()
for x,y in dl:
    n=x.shape[0]; io[inn].zero_(); io[inn][:n].copy_(x.to("cuda",dtype=io[inn].dtype))
    torch.cuda.synchronize(); ctx.execute_async_v3(S.cuda_stream); S.synchronize()
    o=io[onn][:n].float(); top5.append(o.topk(5,dim=1).indices.cpu().numpy()); lab.append(y.numpy())
top5=np.concatenate(top5); lab=np.concatenate(lab); np.save(out+"_top5.npy",top5); np.save(out+"_labels.npy",lab)
print(json.dumps(dict(plan=plan,so=so,model=name,n=int(len(lab)),batch=int(B),top1=float((top5[:,0]==lab).mean()),top5=float((top5==lab[:,None]).any(1).mean()),sec=round(time.time()-t0,1))))
