#!/usr/bin/env python3
# surg_res3.py <in.onnx> <in.json> <out.onnx> <min dim> — replace each transformer block tail (residual add, LayerNorm, MLP, residual add) with the plugin node and write the packed 2:4 weights to ./data.
#   (original development notes below, in Korean)
# surg_res3.py — 11/21 surg_res2.py + layer scale (DeiT3 ls2 · BEiT · CaiT gamma_2) 를 fc2 가중치 · bias 행에 곱해 넣는다 (행 스케일이라 2:4 유지).
#   다음 LN 이 하나가 아니거나 (BEiT 마지막 블록 → fc_norm 평균, CaiT 마지막 trunk → token 블록 Concat) 잔차 구조가 다르면 (CaiT token 블록) 그 블록은 TRT 에 둔다.
# surg_res2.py — 11/21 surg_res.py 복사본. Mixer 도 받도록 일반화: MLP 이름 mlp | mlp_channels, 앞 가지(p) 는 attn/proj/Add 대신 "블록 Add 의 입력 중 norm1 입력(=잔차 x) 이 아닌 것".
# surg_res.py <in.onnx> <in.json> <out.onnx> <minDim> [접두] — 11/19 경계 비용 제거 실험.
#   surg.py (11/14 fair) 와 같은 가중치 추출에, 블록의 residual add · norm2 (LN) · MLP · residual add 를 플러그인 하나로 바꾼다.
#   플러그인 입력: p = attn/proj/Add 출력, x = 블록 입력 residual. 출력 = x + p + MLP(LN2(x + p)) (= Add_1 출력).
#   LN 가중치는 data/allblk/<접두>_bNN_ln2_{w,b}.bin (fp16), eps 는 _ln2_eps.bin (f32).
import os,sys,re,json,numpy as np,onnx,onnx_graphsurgeon as gs
src,js,dst,minD=sys.argv[1:5]; minD=int(minD); P=sys.argv[5] if len(sys.argv)>5 else "mx"; J=json.load(open(js))
def pack(W):
    M,K=W.shape; g=W.reshape(M,K//4,4); nz=g!=0; assert (nz.sum(-1)<=2).all(); ar=np.arange(4); o=np.argsort(np.where(nz,ar,ar+4),axis=-1); s=np.sort(o[...,:2],axis=-1); i0,i1=s[...,0].astype(np.int64),s[...,1].astype(np.int64)
    v0=np.take_along_axis(g,i0[...,None],-1)[...,0]; v1=np.take_along_axis(g,i1[...,None],-1)[...,0]
    p=np.stack([v0,v1],-1).reshape(M,K//2).astype(np.float16); nib=((i0&3)|((i1&3)<<2)).astype(np.uint16); me=(nib.reshape(M,K//16,4)<<np.array([0,4,8,12],dtype=np.uint16)).sum(-1)
    return p,me.astype(np.uint16)
m=onnx.load(src); g=gs.import_onnx(m)
for _ in range(4):
    f=0
    for n in [x for x in g.nodes if x.op=="Identity"]:
        s,d=n.inputs[0],n.outputs[0]
        if not isinstance(s,gs.Constant): continue
        c=gs.Constant(d.name,s.values)
        for k in list(d.outputs): k.inputs=[c if t is d else t for t in k.inputs]
        n.outputs.clear(); f+=1
    g.cleanup().toposort()
    if not f: break
N={n.name:n for n in g.nodes}
def co(n):
    for t in n.inputs:
        if isinstance(t,gs.Constant): return t.values
    raise KeyError(n.name)
F=[n for n in g.nodes if re.search(r"/(mlp|mlp_channels)/fc1/MatMul$",n.name)]
assert len(F)==len(J["mlps"]),(len(F),len(J["mlps"]))
assert os.environ.get("SURG_LN1")=="1"   # 건너뛴 블록 판정이 LN1 흡수를 전제로 한다
# 잔차 x 는 norm1 입력이다. 앞 블록 처리(SURG_LN1)가 다음 norm1 을 지우므로 먼저 모아 둔다.
X1={n.name.rsplit("/",2)[0]:n.inputs[0] for n in g.nodes if n.op=="LayerNormalization" and n.name.endswith("/norm1/LayerNormalization")}
os.makedirs("data/allblk",exist_ok=True); b=0; L=[]; SK=[]; NG=0
for n in F:
    pre=n.name[:-len("/fc1/MatMul")]; blk=pre.rsplit("/",1)[0]   # /blocks/blocks.i (ViT · DeiT) 또는 /stem.. 아닌 /blocks/blocks.i (Mixer)
    W1=co(n).T.astype(np.float16).copy(); W2=co(N[pre+"/fc2/MatMul"]).T.astype(np.float16).copy(); h,d=W1.shape
    if d<minD or d%8 or W2.shape!=(d,h): continue
    try:
        A0=N[blk+"/Add"]; LN=N[blk+"/norm2/LayerNormalization"]; A1=N[blk+"/Add_1"]; F2=N[pre+"/fc2/Add"]
        x_t=X1[blk]; p_t=[t for t in A0.inputs if t is not x_t]; assert len(p_t)==1 and x_t in A0.inputs; p_t=p_t[0]
        assert LN.inputs[0] is A0.outputs[0] and A0.outputs[0] in A1.inputs
        gam=None; f2o=F2.outputs[0]
        if f2o not in A1.inputs:   # layer scale: fc2/Add → Mul(γ) → Add_1
            Ms=[c for c in f2o.outputs if c.op=="Mul"]; assert len(Ms)==1 and len(f2o.outputs)==1; Mu=Ms[0]
            cs=[t for t in Mu.inputs if isinstance(t,gs.Constant)]; assert len(cs)==1 and Mu.outputs[0] in A1.inputs
            gam=cs[0].values.astype(np.float32).reshape(-1); assert gam.shape==(d,)
        if os.environ.get("SURG_LN1")=="1": assert len([c for c in A1.outputs[0].outputs if c.op=="LayerNormalization"])==1
    except (KeyError,AssertionError) as e:
        SK.append(blk); continue
    if gam is not None: W2=(co(N[pre+"/fc2/MatMul"]).T.astype(np.float32)*gam[:,None]).astype(np.float16).copy(); NG+=1
    tag=f"data/allblk/{P}_b{b:02d}"
    p1,m1=pack(W1); p2,m2=pack(W2)
    p1.tofile(tag+"_fc1_packed.bin"); m1.tofile(tag+"_fc1_meta.bin"); co(N[pre+"/fc1/Add"]).astype(np.float16).tofile(tag+"_fc1_bias.bin")
    p2.tofile(tag+"_fc2_packed.bin"); m2.tofile(tag+"_fc2_meta.bin"); (co(F2).astype(np.float32)*(gam if gam is not None else 1.0)).astype(np.float16).tofile(tag+"_fc2_bias.bin")
    LN.inputs[1].values.astype(np.float16).tofile(tag+"_ln2_w.bin"); LN.inputs[2].values.astype(np.float16).tofile(tag+"_ln2_b.bin")
    np.array([LN.attrs.get("epsilon",1e-5)],dtype=np.float32).tofile(tag+"_ln2_eps.bin")
    Y=A1.outputs[0]; A1.outputs.clear()
    A=dict(M1=int(h),K1=int(d),M2=int(d),K2=int(h),block=b,plugin_version="1",plugin_namespace="")
    pin=p_t
    if os.environ.get("SURG_PT")=="1" and J.get("batch",1)>1:
        # 11/19 R2: proj 출력은 myelin 안에서 [N,B,D] 순서다. 그래프에 Transpose 를 넣어 플러그인이 [N,B,D] 로 받게 하면 myelin 의 ResTra 와 상쇄되길 기대한다.
        pin=gs.Variable(f"b{b}_pt",dtype=np.float32); g.nodes.append(gs.Node(op="Transpose",name=f"b{b}_ptr",attrs=dict(perm=[1,0,2]),inputs=[p_t],outputs=[pin]))
    outs=[Y]
    if os.environ.get("SURG_LN1")=="1":
        # 11/19 RL: Y 를 받는 다음 LayerNormalization (다음 블록 norm1 또는 마지막 norm) 을 플러그인 두 번째 출력으로 흡수한다.
        LNs=[c for c in Y.outputs if c.op=="LayerNormalization"]; assert len(LNs)==1,[c.name for c in Y.outputs]; Ln=LNs[0]
        Ln.inputs[1].values.astype(np.float16).tofile(tag+"_ln1n_w.bin"); Ln.inputs[2].values.astype(np.float16).tofile(tag+"_ln1n_b.bin")
        np.array([Ln.attrs.get("epsilon",1e-5)],dtype=np.float32).tofile(tag+"_ln1n_eps.bin")
        Z=Ln.outputs[0]; Ln.outputs.clear(); Ln.inputs.clear()
        # 11/19: [N,B,D] 로 쓰면 (SURG_ZT=1) myelin 이 QKV GEMM 을 batched 128x128 로 바꾸고 ResTraRes 3개를 넣어 블록당 +50 µs 나빠졌다. 기본은 [B,N,D].
        if os.environ.get("SURG_ZT")=="1" and "/norm1/" in Ln.name and J.get("batch",1)>1:
            # QKV 입력은 myelin 안에서 [N,B,D] 순서다. 플러그인이 [N,B,D] 로 쓰고 그래프에서 되돌린다 (myelin 의 Tra 와 상쇄 기대).
            Zt=gs.Variable(f"b{b}_zt",dtype=np.float32); A["zt"]=1
            g.nodes.append(gs.Node(op="Transpose",name=f"b{b}_ztr",attrs=dict(perm=[1,0,2]),inputs=[Zt],outputs=[Z])); outs.append(Zt)
        else: A["zt"]=0; outs.append(Z)
    g.nodes.append(gs.Node(op="FusedMlpR",name=f"block{b}_fused_mlp_res",attrs=A,inputs=[pin,x_t],outputs=outs))
    L.append(int(d)); b+=1
g.cleanup().toposort(); o=gs.export_onnx(g); big=sum(i.ByteSize() if hasattr(i,"ByteSize") else 0 for i in o.graph.initializer)>1.8e9
onnx.save(o,dst,save_as_external_data=big,all_tensors_to_one_file=True,location=os.path.basename(dst)+".data")
print("교체",b,"블록 (residual+LN2+MLP+residual)", "layer scale 곱함",NG,"TRT 에 둠",len(SK),SK)
