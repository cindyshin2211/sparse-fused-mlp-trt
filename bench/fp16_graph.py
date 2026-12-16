#!/usr/bin/env python3
# fp16_graph.py <in.onnx> <out.onnx> — convert an ONNX graph with custom ops to FP16 (needed for TensorRT 11, which has no FP16 builder flag).
"""Convert all FLOAT weights and constants to FLOAT16 and insert Casts after the inputs and before the outputs,
so that the network inputs and outputs stay FP32. Usage: fp16_graph.py <in.onnx> <out.onnx>"""
import sys, numpy as np, onnx
from onnx import TensorProto as T, helper as H, numpy_helper as N
m = onnx.load(sys.argv[1]); g = m.graph
def down(t):
    if t.data_type == T.FLOAT:
        t.CopyFrom(N.from_array(N.to_array(t).astype(np.float16), t.name))
for t in g.initializer: down(t)
for n in g.node:
    for a in n.attribute:
        if a.type == onnx.AttributeProto.TENSOR: down(a.t)
        if n.op_type == "Cast" and a.name == "to" and a.i == T.FLOAT: a.i = T.FLOAT16   # the Shape -> Cast(FLOAT) -> Sqrt path in attention
i, o = g.input[0].name, g.output[0].name
for n in g.node:
    for lst in (n.input, n.output):
        for k, s in enumerate(lst):
            if s == i: lst[k] = i + "_h"
            elif s == o: lst[k] = o + "_h"
cast_in = H.make_node("Cast", [i], [i + "_h"], to=T.FLOAT16, name="in_cast")
cast_out = H.make_node("Cast", [o + "_h"], [o], to=T.FLOAT, name="out_cast")
nodes = [cast_in] + list(g.node) + [cast_out]
g.ClearField("node"); g.node.extend(nodes); g.ClearField("value_info")
big = m.ByteSize() > 1900000000 if False else sum(len(t.raw_data) for t in g.initializer) > 1500000000
onnx.save(m, sys.argv[2], save_as_external_data=big, all_tensors_to_one_file=True, location=sys.argv[2].split("/")[-1] + ".data"); print("ok", sys.argv[2])
