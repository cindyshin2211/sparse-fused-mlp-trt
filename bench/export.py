#!/usr/bin/env python3
# export.py <timm name> <out.onnx> <out.json> [img size] — load pretrained weights, prune MLP fc1/fc2 to 2:4, export ONNX.
#   BATCH=<n> fixes the batch size. SF=1 SFA=A exports the sequence-first graph ([N,B,D] residual stream).
#   (original development notes below, in Korean)
# export.py <timm이름> <out.onnx> <out.json> [img] — 사전학습 가중치(없으면 무작위) → MLP fc1 · fc2 2:4 프루닝 → ONNX.
# BATCH=<n> (기본 1) 이면 입력 batch 를 n 으로 고정해 내보낸다 (선택기 batch 축). 플러그인은 batch × 토큰 행을 한 GEMM 으로 푼다.
import sys,json,os,torch,timm,torch.nn as nn
name,out,js=sys.argv[1:4]; kw={}
if len(sys.argv)>4: kw["img_size"]=int(sys.argv[4])
try: m=timm.create_model(name,pretrained=True,**kw).eval(); pre=True
except Exception as e:
    print("pretrained 실패",str(e)[:100]); torch.manual_seed(0); m=timm.create_model(name,pretrained=False,**kw).eval(); pre=False

# 11/22 SF=1: 토큰 순서를 [N,B,D] (seq-first) 로 바꿔 내보낸다. TRT myelin 이 안에서 쓰는 순서와 같아 플러그인 경계 transpose 를 없애려는 것.
#   VisionTransformer 계열: Attention 의 reshape/permute 만 바꾸고, 블록 앞 · 마지막 norm 뒤에 transpose 한 번씩. (11/23 BEiT · CaiT 분기 추가 — 아래)
import timm.models.vision_transformer as _V, timm.models.beit as _BE, timm.models.cait as _CA
if os.environ.get("SF")=="1" and isinstance(m,(_BE.Beit,_CA.Cait)):
    # 11/23 BEiT · CaiT seq-first (VisionTransformer 경로와 같은 생각: 잔차 흐름 [N,B,D], attention 만 [B*H,N,dh] bmm). SFA=A: b1 은 원 attention 을 transpose 로 감쌈 (SF2), b>=2 는 bmm (SF4 식).
    import types,torch.nn.functional as F
    b1=os.environ.get("SFA","A")=="A" and int(os.environ.get("BATCH","1"))==1
    def _qkv_beit(self,x):
        if self.q_bias is None: return self.qkv(x)
        qb=torch.cat((self.q_bias,self.k_bias,self.v_bias))
        return self.qkv(x)+qb if self.qkv_bias_separate else F.linear(x,weight=self.qkv.weight,bias=qb)
    def baf(self,x,shared_rel_pos_bias=None):
        N,B,C=x.shape; H=self.num_heads; q,k,v=_qkv_beit(self,x).chunk(3,dim=-1); dh=q.shape[-1]//H
        q=q.reshape(N,B*H,dh).transpose(0,1); k=k.reshape(N,B*H,dh).transpose(0,1); v=v.reshape(N,B*H,dh).transpose(0,1)
        a=torch.bmm(q*self.scale,k.transpose(1,2))
        rb=None
        if self.relative_position_bias_table is not None: rb=self._get_rel_pos_bias()
        if shared_rel_pos_bias is not None: rb=shared_rel_pos_bias if rb is None else rb+shared_rel_pos_bias
        if rb is not None: a=(a.reshape(B,H,N,N)+rb).reshape(B*H,N,N)
        o=torch.bmm(a.softmax(dim=-1),v).transpose(0,1).reshape(N,B,H*dh); return self.proj_drop(self.proj(o))
    def caf(self,x):
        N,B,C=x.shape; H=self.num_heads; dh=C//H; q,k,v=self.qkv(x).chunk(3,dim=-1)
        q=q.reshape(N,B*H,dh).transpose(0,1); k=k.reshape(N,B*H,dh).transpose(0,1); v=v.reshape(N,B*H,dh).transpose(0,1)
        a=torch.bmm(q*self.scale,k.transpose(1,2)).reshape(B,H,N,N)
        a=self.proj_l(a.permute(0,2,3,1)).permute(0,3,1,2).softmax(dim=-1); a=self.proj_w(a.permute(0,2,3,1)).permute(0,3,1,2)
        o=torch.bmm(a.reshape(B*H,N,N),v).transpose(0,1).reshape(N,B,C); return self.proj_drop(self.proj(o))
    if b1:
        o_b=_BE.Attention.forward; o_c=_CA.TalkingHeadAttn.forward
        def baf(self,x,shared_rel_pos_bias=None): return o_b(self,x.transpose(0,1),shared_rel_pos_bias=shared_rel_pos_bias).transpose(0,1)
        def caf(self,x): return o_c(self,x.transpose(0,1)).transpose(0,1)
    def bff(self,x):
        x=self.patch_embed(x); x=torch.cat((self.cls_token.expand(x.shape[0],-1,-1),x),dim=1)
        if self.pos_embed is not None: x=x+self.pos_embed
        x=self.pos_drop(x); rb=self.rel_pos_bias() if self.rel_pos_bias is not None else None
        x=x.transpose(0,1)
        for blk in self.blocks: x=blk(x,shared_rel_pos_bias=rb)
        return self.norm(x).transpose(0,1)
    def cff(self,x):
        x=self.patch_embed(x); x=x+self.pos_embed; x=self.pos_drop(x)
        x=self.blocks(x.transpose(0,1)).transpose(0,1)   # LayerScaleBlock (patch 토큰) 만 seq-first, class-attention 블록은 원래대로
        c=self.cls_token.expand(x.shape[0],-1,-1)
        for blk in self.blocks_token_only: c=blk(x,c)
        return self.norm(torch.cat((c,x),dim=1))
    xt=torch.randn(2,*timm.data.resolve_model_data_config(m)["input_size"])
    with torch.no_grad(): r0=m(xt)
    for mod in m.modules():
        if isinstance(mod,_BE.Attention): mod.forward=types.MethodType(baf,mod)
        if isinstance(mod,_CA.TalkingHeadAttn): mod.forward=types.MethodType(caf,mod)
    m.forward_features=types.MethodType(bff if isinstance(m,_BE.Beit) else cff,m)
    with torch.no_grad(): r1=m(xt)
    print("SF(BEiT/CaiT) 확인 max|d|",(r0-r1).abs().max().item(),"rel",((r0-r1).norm()/r0.norm()).item())
elif os.environ.get("SF")=="1":
    import types,torch.nn.functional as F, timm.models.vision_transformer as V
    assert isinstance(m,V.VisionTransformer),type(m)
    def af(self,x,attn_mask=None,is_causal=False):
        N,B,C=x.shape; assert getattr(self,"gate",None) is None
        qkv=self.qkv(x).reshape(N,B,3,self.num_heads,self.head_dim).permute(2,1,3,0,4); q,k,v=qkv.unbind(0); q,k=self.q_norm(q),self.k_norm(k)
        if self.fused_attn: x=F.scaled_dot_product_attention(q,k,v)
        else:
            q=q*self.scale; a=(q@k.transpose(-2,-1)).softmax(dim=-1); x=a@v
        x=x.permute(2,0,1,3).reshape(N,B,self.attn_dim); x=self.norm(x); x=self.proj(x); return self.proj_drop(x)

    # SFA=A (11/22 통합판): b1 은 SF2 (원래 attention 을 transpose 로 감쌈, b1 에선 transpose 가 reshape 라 원본 그래프와 같은 qkv 융합), b>=2 는 SF4
    if os.environ.get("SFA")=="A": os.environ["SFA"]="1" if int(os.environ.get("BATCH","1"))==1 else "3"
    if os.environ.get("SFA")=="1":
        # SF2: attention 안은 원래 [B,N,D] 그대로 (myelin mha 패턴 유지), 앞뒤에서 transpose 만 — myelin 이 자기 내부 [N,B,D] 와 상쇄하길 기대
        o_af=V.Attention.forward
        def af(self,x,attn_mask=None,is_causal=False): return o_af(self,x.transpose(0,1)).transpose(0,1)

    if os.environ.get("SFA")=="2":
        # SF3: qkv · proj GEMM 은 [N,B] 행 그대로, transpose 는 qkv 출력 직후 · proj 입력 직전 (attention reshape 쪽) 에만.
        def af(self,x,attn_mask=None,is_causal=False):
            N,B,C=x.shape; assert getattr(self,"gate",None) is None
            qkv=self.qkv(x).transpose(0,1).reshape(B,N,3,self.num_heads,self.head_dim).permute(2,0,3,1,4); q,k,v=qkv.unbind(0); q,k=self.q_norm(q),self.k_norm(k)
            if self.fused_attn: x=F.scaled_dot_product_attention(q,k,v)
            else:
                q=q*self.scale; a=(q@k.transpose(-2,-1)).softmax(dim=-1); x=a@v
            x=x.transpose(1,2).reshape(B,N,self.attn_dim); x=self.norm(x); x=x.transpose(0,1); x=self.proj(x); return self.proj_drop(x)

    if os.environ.get("SFA") in ("3","4"):
        # SF4/5: nn.MultiheadAttention (batch_first=False) 식 seq-first. 3: [B*H,N,dh] bmm + softmax (손으로), 4: sdpa 에 [B,H,N,dh] (reshape(N,B,H,dh).permute(1,2,0,3))
        mode=os.environ.get("SFA")
        def af(self,x,attn_mask=None,is_causal=False):
            N,B,C=x.shape; H=self.num_heads; dh=self.head_dim; assert getattr(self,"gate",None) is None
            q,k,v=self.qkv(x).chunk(3,dim=-1)
            if mode=="3":
                q=q.reshape(N,B*H,dh).transpose(0,1); k=k.reshape(N,B*H,dh).transpose(0,1); v=v.reshape(N,B*H,dh).transpose(0,1)
                q,k=self.q_norm(q),self.k_norm(k)
                a=torch.bmm(q*self.scale,k.transpose(1,2)).softmax(dim=-1); o=torch.bmm(a,v)
                o=o.transpose(0,1).reshape(N,B,C)
            else:
                q=q.reshape(N,B,H,dh).permute(1,2,0,3); k=k.reshape(N,B,H,dh).permute(1,2,0,3); v=v.reshape(N,B,H,dh).permute(1,2,0,3)
                q,k=self.q_norm(q),self.k_norm(k)
                o=F.scaled_dot_product_attention(q,k,v).permute(2,0,1,3).reshape(N,B,C)
            o=self.norm(o); o=self.proj(o); return self.proj_drop(o)
    def ff(self,x,attn_mask=None,is_causal=False):
        x=self.patch_embed(x); x=self._pos_embed(x); x=self.patch_drop(x); x=self.norm_pre(x)
        x=x.transpose(0,1); x=self.blocks(x); x=self.norm(x); return x.transpose(0,1)
    xt=torch.randn(2,*timm.data.resolve_model_data_config(m)["input_size"])
    with torch.no_grad(): r0=m(xt)
    for mod in m.modules():
        if isinstance(mod,V.Attention): mod.forward=types.MethodType(af,mod)
    m.forward_features=types.MethodType(ff,m)
    with torch.no_grad(): r1=m(xt)
    print("SF 확인 max|d|",(r0-r1).abs().max().item(),"rel",((r0-r1).norm()/r0.norm()).item())
def prune(w):
    o,K=w.shape; g=w.detach().reshape(o,K//4,4); i=g.abs().argsort(-1,descending=True)[...,2:]; k=torch.ones_like(g); k.scatter_(-1,i,0.0); return (g*k).reshape(o,K)
S=[]; H=[]
def hk(n):
    def f(mod,inp): S.append((n,list(inp[0].shape)))
    return f
for n,x in m.named_modules():
    if n.split(".")[-1] in ("mlp","mlp_channels") and isinstance(getattr(x,"fc1",None),nn.Linear) and isinstance(getattr(x,"fc2",None),nn.Linear) and isinstance(getattr(x,"act",None),nn.GELU):
        for fc in (x.fc1,x.fc2):
            if fc.weight.shape[1]%4==0:
                with torch.no_grad(): fc.weight.copy_(prune(fc.weight))
        H.append(x.register_forward_pre_hook(hk(n)))
c=timm.data.resolve_model_data_config(m); sz=c["input_size"]; x=torch.randn(1,*sz)
with torch.no_grad(): m(x)
x=torch.randn(int(os.environ.get("BATCH","1")),*sz)
for h in H: h.remove()
import contextlib
with (torch.no_grad() if os.environ.get("EXPNG") else contextlib.nullcontext()):   # 11/22: vitL384 b128 는 grad 켜진 추적이 122.6G 로 OOM
    torch.onnx.export(m,x,out,input_names=["input"],output_names=["output"],opset_version=17,do_constant_folding=True,dynamo=False)
json.dump(dict(name=name,pretrained=pre,img=sz,batch=int(os.environ.get("BATCH","1")),params=sum(p.numel() for p in m.parameters()),mlps=[dict(n=a,shape=b) for a,b in S]),open(js,"w"))
print(name,"pretrained",pre,"mlp",len(S),"onnx",os.path.getsize(out)//10**6,"MB")
