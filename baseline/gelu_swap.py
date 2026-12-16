#!/usr/bin/env python3
# gelu_swap.py <in.onnx> <out.onnx> — replace the erf GELU subgraph after each MLP fc1 (Div, Erf, Add, Mul, Mul) with one GeluAsPlugin node.
#   All orderings of x -> Div(sqrt 2) -> Erf -> Add(1) -> Mul(x, .) -> Mul(0.5) are matched (for example Mul 0.5 first): start at the Erf node and find x and the last Mul output.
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
    x=d.input[0]                                    # GELU input (fc1 output)
    if 'mlp' not in x and 'mlp' not in d.name: continue   # only the GELU of the MLP (after fc1)
    sub={d.name,e.name}; cur=e.output[0]; last=None
    for _ in range(4):                              # follow Add(1), Mul(x), Mul(0.5) after Erf
        nx=cons.get(cur,[])
        if len(nx)!=1 or nx[0].op_type not in ('Add','Mul'): break
        sub.add(nx[0].name); cur=nx[0].output[0]; last=nx[0]
    # variant where the Mul(0.5) that multiplies x is a separate branch: x -> Mul(0.5) -> ...
    for c_ in cons.get(x,[]):
        if c_.op_type=='Mul' and c_.name not in sub and any(c2.name in sub for c2 in cons.get(c_.output[0],[])): sub.add(c_.name)
    if last is None: continue
    rm|=sub; cnt+=1
    new.append((min(i for i,n in enumerate(g.node) if n.name in sub), helper.make_node('GeluAsPlugin',[x],[cur],name=f'{d.name}_gelu_plugin',domain='')))
keep=[n for n in g.node if n.name not in rm]
for pos,node in sorted(new,key=lambda z:z[0]):
    # place the new node after the producer of x (keeps topological order)
    xi=node.input[0]; idx=max([i for i,n in enumerate(keep) if xi in n.output] or [-1])+1; keep.insert(idx,node)
del g.node[:]; g.node.extend(keep)
big=sum(t.ByteSize() for t in g.initializer)>1.8e9
onnx.save(m,dst,save_as_external_data=big,location=(dst.split('/')[-1]+'.data') if big else None)
print(f'replaced {cnt} GELU subgraphs with GeluAsPlugin, removed {len(rm)} nodes')
