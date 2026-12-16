#!/usr/bin/env python3
# surg_res3.py <in.onnx> <in.json> <out.onnx> <min dim> [prefix] — replace the tail of each transformer block (residual add, norm2 LayerNorm, MLP, residual add)
#   with one plugin node and write the packed 2:4 weights to ./data/allblk.
#   Plugin inputs: p = attention branch output, x = block input (residual). Output = x + p + MLP(LN2(x + p)).
#   Mixer blocks are supported (MLP name mlp | mlp_channels; p is the block Add input that is not the norm1 input).
#   Layer scale (DeiT3 ls2, BEiT / CaiT gamma_2) is folded into the fc2 weight and bias rows; a row scale keeps the 2:4 pattern.
#   A block stays in TensorRT if the next LayerNorm is not unique (last BEiT block, last CaiT trunk block) or its residual structure differs (CaiT class-attention blocks).
#   LayerNorm weights go to data/allblk/<prefix>_bNN_ln2_{w,b}.bin (fp16), eps to _ln2_eps.bin (f32).
#   SURG_LN1=1 (required) also absorbs the next LayerNorm as a second plugin output. SURG_PT=1 passes [N,B,D] tensors through explicit Transpose nodes.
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
assert os.environ.get("SURG_LN1")=="1"   # the skipped-block test assumes LN1 absorption
# The residual x is the norm1 input. Collect these first, because absorbing LN1 removes the next norm1.
X1={n.name.rsplit("/",2)[0]:n.inputs[0] for n in g.nodes if n.op=="LayerNormalization" and n.name.endswith("/norm1/LayerNormalization")}
os.makedirs("data/allblk",exist_ok=True); b=0; L=[]; SK=[]; NG=0
for n in F:
    pre=n.name[:-len("/fc1/MatMul")]; blk=pre.rsplit("/",1)[0]   # /blocks/blocks.i (ViT, DeiT, Mixer)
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
        # The proj output is in [N,B,D] order inside TensorRT. A Transpose in the graph lets the plugin take [N,B,D] and can cancel against the internal transpose.
        pin=gs.Variable(f"b{b}_pt",dtype=np.float32); g.nodes.append(gs.Node(op="Transpose",name=f"b{b}_ptr",attrs=dict(perm=[1,0,2]),inputs=[p_t],outputs=[pin]))
    outs=[Y]
    if os.environ.get("SURG_LN1")=="1":
        # Absorb the next LayerNormalization that consumes Y (norm1 of the next block or the final norm) as the second plugin output.
        LNs=[c for c in Y.outputs if c.op=="LayerNormalization"]; assert len(LNs)==1,[c.name for c in Y.outputs]; Ln=LNs[0]
        Ln.inputs[1].values.astype(np.float16).tofile(tag+"_ln1n_w.bin"); Ln.inputs[2].values.astype(np.float16).tofile(tag+"_ln1n_b.bin")
        np.array([Ln.attrs.get("epsilon",1e-5)],dtype=np.float32).tofile(tag+"_ln1n_eps.bin")
        Z=Ln.outputs[0]; Ln.outputs.clear(); Ln.inputs.clear()
        # SURG_ZT=1 writes [N,B,D]; this made TensorRT pick a batched QKV GEMM with extra reshapes (slower), so the default is [B,N,D].
        if os.environ.get("SURG_ZT")=="1" and "/norm1/" in Ln.name and J.get("batch",1)>1:
            # The QKV input is in [N,B,D] order inside TensorRT. The plugin writes [N,B,D] and the graph transposes it back.
            Zt=gs.Variable(f"b{b}_zt",dtype=np.float32); A["zt"]=1
            g.nodes.append(gs.Node(op="Transpose",name=f"b{b}_ztr",attrs=dict(perm=[1,0,2]),inputs=[Zt],outputs=[Z])); outs.append(Zt)
        else: A["zt"]=0; outs.append(Z)
    g.nodes.append(gs.Node(op="FusedMlpR",name=f"block{b}_fused_mlp_res",attrs=A,inputs=[pin,x_t],outputs=outs))
    L.append(int(d)); b+=1
g.cleanup().toposort(); o=gs.export_onnx(g); big=sum(i.ByteSize() if hasattr(i,"ByteSize") else 0 for i in o.graph.initializer)>1.8e9
onnx.save(o,dst,save_as_external_data=big,all_tensors_to_one_file=True,location=os.path.basename(dst)+".data")
print("replaced",b,"blocks (residual+LN2+MLP+residual)", "layer scale folded",NG,"left in TRT",len(SK),SK)
