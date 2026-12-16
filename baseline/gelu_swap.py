#!/usr/bin/env python3
# gelu_swap.py <in.onnx> <out.onnx> — replace the erf GELU subgraph after each mlp fc1 with the GeluAsPlugin node.
#   (original development notes below, in Korean)
# gelu_swap.py <in.onnx> <out.onnx> — 11/28 깨끗한 B: mlp fc1 뒤 erf GELU 부분 그래프 (Div · Erf · Add · Mul · Mul) 를 GeluAsPlugin 노드 하나로 바꾼다.
#   x → Div(√2) → Erf → Add(1) → Mul(x, ·) → Mul(0.5) 의 순서 변형 (Mul 0.5 먼저 등) 을 모두 찾는다: Erf 노드에서 출발해 x 와 마지막 Mul 출력을 찾는다.
import onnx,sys
from onnx import helper
src,dst=sys.argv[1:3]; m=onnx.load(src,load_external_data=True); g=m.graph
prod={o:n for n in g.node for o in n.output}; cons={}
for n in g.node:
    for i in n.input: cons.setdefault(i,[]).append(n)
rm=set(); new=[]; cnt=0
for e in [n for n in g.node if n.op_type=='Erf']:
    d=prod.get(e.input[0])
    if d is None or d.op_type not in ('Div','Mul'): continue
    x=d.input[0]                                    # GELU 입력 (fc1 출력)
    if 'mlp' not in x and 'mlp' not in d.name: continue   # MLP 의 GELU 만 (fc1 뒤)
    sub={d.name,e.name}; cur=e.output[0]; last=None
    for _ in range(4):                              # Erf 뒤 Add(1) · Mul(x) · Mul(0.5) 를 따라간다
        nx=cons.get(cur,[])
        if len(nx)!=1 or nx[0].op_type not in ('Add','Mul'): break
        sub.add(nx[0].name); cur=nx[0].output[0]; last=nx[0]
    # x 를 직접 곱하는 Mul(0.5) 가 따로 갈라진 변형: x → Mul(0.5) → ... 를 포함
    for c_ in cons.get(x,[]):
        if c_.op_type=='Mul' and c_.name not in sub and any(c2.name in sub for c2 in cons.get(c_.output[0],[])): sub.add(c_.name)
    if last is None: continue
    rm|=sub; cnt+=1
    new.append((min(i for i,n in enumerate(g.node) if n.name in sub), helper.make_node('GeluAsPlugin',[x],[cur],name=f'{d.name}_gelu_plugin',domain='')))
keep=[n for n in g.node if n.name not in rm]
for pos,node in sorted(new,key=lambda z:z[0]):
    # 바뀐 노드는 입력 x 를 만드는 노드 뒤에 둔다 (위상 순서 유지)
    xi=node.input[0]; idx=max([i for i,n in enumerate(keep) if xi in n.output] or [-1])+1; keep.insert(idx,node)
del g.node[:]; g.node.extend(keep)
big=sum(t.ByteSize() for t in g.initializer)>1.8e9
onnx.save(m,dst,save_as_external_data=big,location=(dst.split('/')[-1]+'.data') if big else None)
print(f'GELU 부분 그래프 {cnt}개를 GeluAsPlugin 으로 바꿈, 지운 노드 {len(rm)}개')
